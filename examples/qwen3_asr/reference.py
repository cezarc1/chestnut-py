from dataclasses import dataclass
from typing import Any, cast

import torch
import torch.nn.functional as F  # noqa: N812 - PyTorch convention
from torch import nn
from typing_extensions import override


@dataclass(frozen=True, slots=True)
class DecoderConfig:
    """Decoder shape. The defaults are Qwen3-ASR-1.7B's text decoder (its config.json)."""

    layers: int = 28
    hidden: int = 2048
    intermediate: int = 6144
    heads: int = 16
    kv_heads: int = 8
    head_dim: int = 128
    vocab: int = 151_936
    slots: int = 512
    rope_theta: float = 1_000_000.0
    norm_eps: float = 1e-6

    def __post_init__(self) -> None:
        if self.heads % self.kv_heads != 0:
            msg = f"{self.heads} query heads cannot share {self.kv_heads} KV heads evenly"
            raise ValueError(msg)
        if self.head_dim % 2 != 0:
            msg = f"rotary embedding needs an even head size, got {self.head_dim}"
            raise ValueError(msg)


@dataclass(slots=True)
class DecodeState:
    """Everything one decode step reads and writes, on the decoder's device.

    Mutable by design: the step updates the tensors in place, so a captured graph that
    replays the step advances the same state. ``host_position`` mirrors ``position`` for
    eager steps only; replays of a captured step advance the device copy alone.
    """

    token: torch.Tensor  # (1,) int64: the token the next step consumes
    position: torch.Tensor  # (1,) int64: the slot that token's key and value go to
    count: torch.Tensor  # (1,) int64: how many tokens the steps have written to outputs
    outputs: torch.Tensor  # (slots,) int64: each step's argmax, in order
    keys: tuple[torch.Tensor, ...]  # per layer (slots, kv_heads, head_dim), slot axis first
    values: tuple[torch.Tensor, ...]  # per layer (slots, kv_heads, head_dim)
    mask: torch.Tensor  # (slots,) additive: 0 for filled slots, the dtype's minimum otherwise
    cos: torch.Tensor  # (slots, head_dim) rotary table, one row per position
    sin: torch.Tensor  # (slots, head_dim)
    zero: torch.Tensor  # (1,) in the model's dtype: written into mask to open a slot
    host_position: int


def rope_tables(
    config: DecoderConfig, count: int, dtype: torch.dtype, device: torch.device | str
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotary cos and sin for positions ``0..count-1``, computed in FP32 like Qwen3."""
    exponents = torch.arange(0, config.head_dim, 2, dtype=torch.float32) / config.head_dim
    inv_freq = 1.0 / (config.rope_theta**exponents)
    freqs = torch.arange(count).float()[:, None] * inv_freq[None, :]
    angles = torch.cat((freqs, freqs), dim=-1)
    return angles.cos().to(dtype).to(device), angles.sin().to(dtype).to(device)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


class RMSNorm(nn.Module):
    def __init__(self, size: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(size))
        self.eps = eps

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Normalize in FP32, round back to the input dtype, then scale: Qwen3RMSNorm's casts.
        x32 = x.to(torch.float32)
        normed = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * normed.to(x.dtype)


class Attention(nn.Module):
    def __init__(self, config: DecoderConfig) -> None:
        super().__init__()
        self.config = config
        width = config.heads * config.head_dim
        kv_width = config.kv_heads * config.head_dim
        self.q_proj = nn.Linear(config.hidden, width, bias=False)
        self.k_proj = nn.Linear(config.hidden, kv_width, bias=False)
        self.v_proj = nn.Linear(config.hidden, kv_width, bias=False)
        self.o_proj = nn.Linear(width, config.hidden, bias=False)
        self.q_norm = RMSNorm(config.head_dim, config.norm_eps)
        self.k_norm = RMSNorm(config.head_dim, config.norm_eps)

    def project(
        self, h: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return rotated queries (n, heads, head_dim), keys and values (n, kv_heads, head_dim).

        ``cos`` and ``sin`` are (n, 1, head_dim), one row per token.
        """
        n, size = h.shape[0], self.config.head_dim
        q = self.q_norm(self.q_proj(h).view(n, self.config.heads, size))
        k = self.k_norm(self.k_proj(h).view(n, self.config.kv_heads, size))
        v = self.v_proj(h).view(n, self.config.kv_heads, size)
        q = q * cos + rotate_half(q) * sin
        k = k * cos + rotate_half(k) * sin
        return cast("torch.Tensor", q), cast("torch.Tensor", k), cast("torch.Tensor", v)

    def attend(
        self, q: torch.Tensor, keys: torch.Tensor, values: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        """Attention of (n, heads, head_dim) queries over (s, kv_heads, head_dim) keys.

        ``mask`` is additive, (n, s). Query head ``j`` reads KV head ``j // (heads //
        kv_heads)``, as transformers' ``repeat_kv`` arranges them.
        """
        n, s = q.shape[0], keys.shape[0]
        heads, kv_heads, size = self.config.heads, self.config.kv_heads, self.config.head_dim
        group = heads // kv_heads

        def per_query_head(cache: torch.Tensor) -> torch.Tensor:
            by_head = cache.permute(1, 0, 2)[:, None]  # (kv_heads, 1, s, head_dim)
            return by_head.expand(kv_heads, group, s, size).reshape(1, heads, s, size)

        out = F.scaled_dot_product_attention(
            q.transpose(0, 1)[None],
            per_query_head(keys),
            per_query_head(values),
            attn_mask=mask[None, None],
        )
        return cast("torch.Tensor", self.o_proj(out[0].transpose(0, 1).reshape(n, heads * size)))


class MLP(nn.Module):
    def __init__(self, config: DecoderConfig) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden, config.intermediate, bias=False)
        self.up_proj = nn.Linear(config.hidden, config.intermediate, bias=False)
        self.down_proj = nn.Linear(config.intermediate, config.hidden, bias=False)

    @override
    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return cast("torch.Tensor", self.down_proj(F.silu(self.gate_proj(h)) * self.up_proj(h)))


class DecoderLayer(nn.Module):
    def __init__(self, config: DecoderConfig) -> None:
        super().__init__()
        self.input_layernorm = RMSNorm(config.hidden, config.norm_eps)
        self.self_attn = Attention(config)
        self.post_attention_layernorm = RMSNorm(config.hidden, config.norm_eps)
        self.mlp = MLP(config)


class ReferenceDecoder(nn.Module):
    """Plain-PyTorch Qwen3 text decoder with a head tied to the embedding.

    Every faster decode path is judged against this module, so it is written to be read:
    the same operations and casts as transformers' Qwen3 implementation, and a fixed-shape
    one-token ``step`` whose whole state lives on the device so it can be captured.

    Parameter names match transformers' ``Qwen3Model``, so its state dict loads as is.
    """

    def __init__(self, config: DecoderConfig) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab, config.hidden)
        self.layers = nn.ModuleList(DecoderLayer(config) for _ in range(config.layers))
        self.norm = RMSNorm(config.hidden, config.norm_eps)

    def _layer(self, index: int) -> DecoderLayer:
        return cast("DecoderLayer", self.layers[index])

    def head(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(self.norm(x), self.embed_tokens.weight)

    def _run(
        self, tokens: torch.Tensor
    ) -> tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor]]:
        """Return a causal pass's final hidden states (n, hidden) and every layer's keys, values."""
        n = tokens.shape[0]
        weight = self.embed_tokens.weight
        cos, sin = rope_tables(self.config, n, weight.dtype, weight.device)
        causal = torch.full((n, n), torch.finfo(weight.dtype).min, dtype=weight.dtype).triu(1)
        mask = causal.to(weight.device)
        return self.run_embeddings(F.embedding(tokens, weight), cos, sin, mask)

    def run_embeddings(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, mask: torch.Tensor
    ) -> tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor]]:
        """Run ``_run``'s causal pass from embeddings ``x`` (n, hidden), its constants given.

        ``cos`` and ``sin`` are ``rope_tables`` for positions ``0..n-1`` (n, head_dim) and
        ``mask`` is the additive causal mask (n, n). Built by the caller, they can be on the
        device before a graph capture starts.
        """
        h = x  # the residual stream
        keys: list[torch.Tensor] = []
        values: list[torch.Tensor] = []
        for index in range(self.config.layers):
            layer = self._layer(index)
            q, k, v = layer.self_attn.project(layer.input_layernorm(h), cos[:, None], sin[:, None])
            keys.append(k)
            values.append(v)
            h = h + layer.self_attn.attend(q, k, v, mask)
            h = h + layer.mlp(layer.post_attention_layernorm(h))
        return cast("torch.Tensor", h), keys, values

    @override
    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """Return causal logits (n, vocab) for a 1-D sequence of token ids."""
        x, _, _ = self._run(tokens)
        return self.head(x)

    def new_state(self) -> DecodeState:
        """Return an empty state on the weights' device, as if the prompt were the token 0."""
        config = self.config
        weight = self.embed_tokens.weight
        dtype, device = weight.dtype, weight.device
        cos, sin = rope_tables(config, config.slots, dtype, device)
        cache_shape = (config.slots, config.kv_heads, config.head_dim)

        def counter() -> torch.Tensor:
            return torch.zeros(1, dtype=torch.long, device=device)

        return DecodeState(
            token=counter(),
            position=counter(),
            count=counter(),
            outputs=torch.zeros(config.slots, dtype=torch.long, device=device),
            keys=tuple(torch.zeros(cache_shape, dtype=dtype, device=device) for _ in self.layers),
            values=tuple(torch.zeros(cache_shape, dtype=dtype, device=device) for _ in self.layers),
            mask=torch.full((config.slots,), torch.finfo(dtype).min, dtype=dtype, device=device),
            cos=cos,
            sin=sin,
            zero=torch.zeros(1, dtype=dtype, device=device),
            host_position=0,
        )

    def load_prompt(self, state: DecodeState, tokens: torch.Tensor) -> None:
        """Fill the cache with all prompt tokens but the last; the next step consumes that one.

        The first step therefore returns the logits that pick the first new token.
        """
        slots = self.config.slots
        count = tokens.shape[0]
        if not 1 <= count <= slots:
            msg = f"a prompt of {count} tokens does not fit {slots} slots (1 to {slots})"
            raise ValueError(msg)
        tokens = tokens.to(state.token.device)
        prefix = count - 1
        state.mask.fill_(torch.finfo(state.mask.dtype).min)
        for cache in (*state.keys, *state.values):
            cache.zero_()
        if prefix > 0:
            _, keys, values = self._run(tokens[:prefix])
            for cache, k in zip(state.keys, keys, strict=True):
                cache[:prefix].copy_(k)
            for cache, v in zip(state.values, values, strict=True):
                cache[:prefix].copy_(v)
            state.mask[:prefix].zero_()
        state.token.copy_(tokens[prefix:])
        state.position.fill_(prefix)
        state.count.zero_()
        state.outputs.zero_()
        state.host_position = prefix

    def step(self, state: DecodeState) -> torch.Tensor:
        """Consume ``state.token`` at ``state.position``; return its logits (1, vocab).

        Fixed shapes, no host reads and index writes on dimension 0 only, so the step can be
        captured by ``torch.accelerator.Graph``. The slot check below uses the host mirror
        and runs only when the step is called from Python; a replayed graph does not check.
        """
        slots = self.config.slots
        if state.host_position >= slots:
            msg = f"decode state is full: all {slots} slots are used, no slot for another step"
            raise ValueError(msg)
        x = self.embed_tokens.weight.index_select(0, state.token)  # (1, hidden)
        cos = state.cos.index_select(0, state.position)[:, None]  # (1, 1, head_dim)
        sin = state.sin.index_select(0, state.position)[:, None]
        state.mask.index_copy_(0, state.position, state.zero)
        mask = state.mask.view(1, slots)
        for index in range(self.config.layers):
            layer = self._layer(index)
            q, k, v = layer.self_attn.project(layer.input_layernorm(x), cos, sin)
            state.keys[index].index_copy_(0, state.position, k)
            state.values[index].index_copy_(0, state.position, v)
            x = x + layer.self_attn.attend(q, state.keys[index], state.values[index], mask)
            x = x + layer.mlp(layer.post_attention_layernorm(x))
        logits = self.head(x)
        token = logits.view(-1).argmax(0, keepdim=True)
        state.outputs.index_copy_(0, state.count, token)
        state.token.copy_(token)
        state.position.add_(1)
        state.count.add_(1)
        state.host_position += 1
        return logits


def randomize_(decoder: ReferenceDecoder, seed: int) -> None:
    """Fill every weight from a seeded CPU generator, one tensor at a time.

    Matrices, the embedding included, get standard deviation ``1 / sqrt(columns)``, so
    projections and logits stay near unit scale; norm weights are ``1 + 0.1 * N(0, 1)``.
    The values depend only on the seed and the shapes, so a CPU and a device copy built
    from one seed hold the same weights (rounded to their dtype). Only one FP32 tensor is on
    the host at a time.
    """
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for param in decoder.parameters():
            values = torch.randn(param.shape, generator=generator)
            if param.dim() == 1:
                values = 1.0 + 0.1 * values
            else:
                values /= param.shape[1] ** 0.5
            param.copy_(values.to(param.dtype))


def from_qwen3(language_model: nn.Module, lm_head: nn.Module, slots: int = 512) -> ReferenceDecoder:
    """Build a reference decoder sharing the weight tensors of transformers' Qwen3 decoder.

    ``language_model`` is ``model.model.language_model`` and ``lm_head`` is ``model.lm_head``
    of ``Qwen3ASRForConditionalGeneration``. Nothing is copied.
    """
    hf: Any = language_model.config  # transformers' Qwen3Config, untyped here
    unsupported = {
        "attention_bias": hf.attention_bias,
        "hidden_act": hf.hidden_act,
        "rope_type": hf.rope_parameters["rope_type"],
    }
    if unsupported != {"attention_bias": False, "hidden_act": "silu", "rope_type": "default"}:
        msg = f"the reference decoder does not model this Qwen3 variant: {unsupported}"
        raise ValueError(msg)
    embedding = language_model.get_parameter("embed_tokens.weight")
    if lm_head.get_parameter("weight").data_ptr() != embedding.data_ptr():
        msg = "the reference decoder needs the head tied to the token embedding"
        raise ValueError(msg)
    config = DecoderConfig(
        layers=hf.num_hidden_layers,
        hidden=hf.hidden_size,
        intermediate=hf.intermediate_size,
        heads=hf.num_attention_heads,
        kv_heads=hf.num_key_value_heads,
        head_dim=hf.head_dim,
        vocab=hf.vocab_size,
        slots=slots,
        rope_theta=float(hf.rope_parameters["rope_theta"]),
        norm_eps=hf.rms_norm_eps,
    )
    with torch.device("meta"):
        decoder = ReferenceDecoder(config)
    decoder.load_state_dict(language_model.state_dict(keep_vars=True), strict=True, assign=True)
    return decoder
