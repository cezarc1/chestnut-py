import math
from dataclasses import dataclass
from typing import Any, cast

import torch
import torch.nn.functional as F  # noqa: N812 - PyTorch convention
from torch import nn
from typing_extensions import override


def _convolved(length: int) -> int:
    """Length after one 3-wide, stride-2, padding-1 convolution."""
    return (length - 1) // 2 + 1


@dataclass(frozen=True, slots=True)
class AudioConfig:
    """Audio encoder shape. The defaults are Qwen3-ASR-1.7B's audio encoder (its config.json).

    ``chunk_frames`` is the config's ``n_window * 2``. ``norm_eps`` is not in the config:
    transformers builds every audio LayerNorm with ``nn.LayerNorm``'s default, 1e-5.
    """

    mel_bins: int = 128
    chunk_frames: int = 100
    channels: int = 480
    d_model: int = 1024
    layers: int = 24
    heads: int = 16
    ffn: int = 4096
    n_window_infer: int = 800
    positions: int = 13
    output_size: int = 2048
    norm_eps: float = 1e-5

    def __post_init__(self) -> None:
        if self.d_model % self.heads != 0:
            msg = f"d_model {self.d_model} does not split evenly into {self.heads} heads"
            raise ValueError(msg)
        if self.d_model % 2 != 0:
            msg = f"the sinusoidal positions need an even d_model, got {self.d_model}"
            raise ValueError(msg)
        if self.chunk_frames <= 0 or self.chunk_frames % 2 != 0:
            msg = f"chunk_frames is n_window * 2, so positive and even, got {self.chunk_frames}"
            raise ValueError(msg)
        if self.n_window_infer < self.chunk_frames:
            msg = (
                f"an attention window of {self.n_window_infer} frames holds no whole "
                f"{self.chunk_frames}-frame chunk"
            )
            raise ValueError(msg)
        if self.positions < self.chunk_tokens:
            msg = (
                f"{self.positions} positional rows cannot cover a chunk's "
                f"{self.chunk_tokens} tokens"
            )
            raise ValueError(msg)

    @property
    def chunk_tokens(self) -> int:
        """Tokens one chunk leaves after the three stride-2 convolutions (13 for 100 frames)."""
        return _convolved(_convolved(_convolved(self.chunk_frames)))

    @property
    def conv_freqs(self) -> int:
        """Mel bins left after the three convolutions (16 for 128)."""
        return _convolved(_convolved(_convolved(self.mel_bins)))


def _chunks(config: AudioConfig, frames: int) -> int:
    if frames <= 0 or frames % config.chunk_frames != 0:
        msg = (
            f"the reference audio encoder takes a positive multiple of {config.chunk_frames} "
            f"frames, all of them real; got {frames}"
        )
        raise ValueError(msg)
    return frames // config.chunk_frames


def audio_tokens(config: AudioConfig, frames: int) -> int:
    """Tokens the encoder returns for ``frames`` valid frames.

    transformers' ``_get_feat_extract_output_lengths`` for a whole number of chunks: the
    partial-chunk term is zero and every chunk gives ``chunk_tokens``.
    """
    return _chunks(config, frames) * config.chunk_tokens


def window_lengths(config: AudioConfig, frames: int) -> tuple[int, ...]:
    """Return the attention windows, in tokens, for ``frames`` valid frames.

    transformers' ``get_audio_cu_seqlens`` for one fully valid clip: windows of
    ``n_window_infer // chunk_frames`` whole chunks, then whatever remains.
    """
    tokens = audio_tokens(config, frames)
    window = config.chunk_tokens * (config.n_window_infer // config.chunk_frames)
    full, remainder = divmod(tokens, window)
    return (window,) * full + ((remainder,) if remainder else ())


def valid_tokens(config: AudioConfig, valid_frames: int, frames: int) -> int:
    """Tokens transformers keeps from a clip of ``valid_frames`` real frames in ``frames``.

    The processor's audio placeholder count (``_get_audio_token_length``): ``chunk_tokens``
    per whole chunk, plus what the three convolutions leave of the last chunk's real frames
    (``_post_cnn_length``). The real frames come first, so the kept tokens are a prefix of
    the ``audio_tokens(config, frames)`` the fixed-shape encoder computes.
    """
    audio_tokens(config, frames)  # refuses a bucket that is not whole chunks
    if not 1 <= valid_frames <= frames:
        msg = f"valid frames must be in [1, {frames}] (the bucket's frames), got {valid_frames}"
        raise ValueError(msg)
    full, remainder = divmod(valid_frames, config.chunk_frames)
    partial = _convolved(_convolved(_convolved(remainder))) if remainder else 0
    return full * config.chunk_tokens + partial


def key_mask(
    config: AudioConfig, valid_frames: int, frames: int, dtype: torch.dtype
) -> torch.Tensor:
    """Return the additive key mask, (audio_tokens,) on the host, for a clip in a bucket.

    The fixed windows (``window_lengths(config, frames)``) start at the first token, as
    transformers' windows over the kept tokens do, so they group the valid tokens exactly
    as the model does. Only the window holding both valid and invalid tokens needs a mask:
    its invalid keys get the dtype's minimum, so its valid queries read the valid keys alone
    (and its invalid queries read them too, staying finite). Wholly invalid windows are left
    unmasked: a row with every key at the minimum could turn into NaN, and they only ever
    read each other. When a clip has one partial chunk and nothing else, transformers' window
    is narrower, but it is still one window holding every kept token, as here.
    """
    valid = valid_tokens(config, valid_frames, frames)
    mask = torch.zeros(audio_tokens(config, frames), dtype=dtype)
    start = 0
    for length in window_lengths(config, frames):
        end = start + length
        if start < valid < end:
            mask[valid:end] = torch.finfo(dtype).min
        start = end
    return mask


class SinusoidsPositionEmbedding(nn.Module):
    """The fixed positional table, computed as transformers computes it (FP32)."""

    def __init__(self, length: int, channels: int, max_timescale: float = 10_000.0) -> None:
        super().__init__()
        log_increment = math.log(max_timescale) / (channels // 2 - 1)
        inv_timescales = torch.exp(-log_increment * torch.arange(channels // 2).float())
        scaled_time = torch.arange(length)[:, None] * inv_timescales[None, :]
        table = torch.cat((torch.sin(scaled_time), torch.cos(scaled_time)), dim=1)
        self.positional_embedding = nn.Buffer(table, persistent=False)


class AudioAttention(nn.Module):
    def __init__(self, config: AudioConfig) -> None:
        super().__init__()
        self.heads = config.heads
        self.scaling = (config.d_model // config.heads) ** -0.5
        self.k_proj = nn.Linear(config.d_model, config.d_model)
        self.v_proj = nn.Linear(config.d_model, config.d_model)
        self.q_proj = nn.Linear(config.d_model, config.d_model)
        self.out_proj = nn.Linear(config.d_model, config.d_model)

    @override
    def forward(
        self, h: torch.Tensor, windows: tuple[int, ...], key_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Attention of (n, d_model) tokens, each reading only the tokens of its own window.

        ``windows`` are consecutive lengths summing to ``n``: plain ints, so the split needs
        no host read. One attention call per window, as transformers' SDPA path runs them.
        ``key_mask``, if given, is (n,) in ``h``'s dtype and added to every query's score of
        each key (the module function ``key_mask`` builds it); each window reads its slice.
        """
        n = h.shape[0]

        def by_head(x: torch.Tensor) -> torch.Tensor:
            return x.reshape(n, self.heads, -1).transpose(0, 1)[None]  # (1, heads, n, size)

        q, k, v = by_head(self.q_proj(h)), by_head(self.k_proj(h)), by_head(self.v_proj(h))
        masks: list[torch.Tensor | None] = [None] * len(windows)
        if key_mask is not None:
            masks = [cast("torch.Tensor", m).view(1, 1, 1, -1) for m in key_mask.split(windows)]
        outputs = [
            F.scaled_dot_product_attention(
                q_w, k_w, v_w, attn_mask=m_w, scale=self.scaling
            ).transpose(1, 2)
            for q_w, k_w, v_w, m_w in zip(
                q.split(windows, dim=2),
                k.split(windows, dim=2),
                v.split(windows, dim=2),
                masks,
                strict=True,
            )
        ]
        out = torch.cat(outputs, dim=1).reshape(n, -1)  # (1, n, heads, size) -> (n, d_model)
        return cast("torch.Tensor", self.out_proj(out))


class AudioEncoderLayer(nn.Module):
    def __init__(self, config: AudioConfig) -> None:
        super().__init__()
        self.self_attn = AudioAttention(config)
        self.self_attn_layer_norm = nn.LayerNorm(config.d_model, eps=config.norm_eps)
        self.fc1 = nn.Linear(config.d_model, config.ffn)
        self.fc2 = nn.Linear(config.ffn, config.d_model)
        self.final_layer_norm = nn.LayerNorm(config.d_model, eps=config.norm_eps)

    @override
    def forward(
        self, h: torch.Tensor, windows: tuple[int, ...], key_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        attended = self.self_attn(self.self_attn_layer_norm(h), windows, key_mask)
        h = h + cast("torch.Tensor", attended)
        h = h + cast("torch.Tensor", self.fc2(F.gelu(self.fc1(self.final_layer_norm(h)))))
        if h.dtype == torch.float16:
            # transformers keeps FP16 activations finite this way; other dtypes skip it.
            limit = torch.finfo(torch.float16).max - 1000
            h = torch.clamp(h, min=-limit, max=limit)
        return h


class ReferenceAudioEncoder(nn.Module):
    """Plain-PyTorch Qwen3-ASR audio encoder over a fixed number of whole chunks.

    The math of transformers' ``Qwen3ASREncoder.forward`` when every frame is real and the
    clip is a whole number of chunks: then no frame needs selecting and the attention
    windows follow from the frame count alone. Those are host ints, so ``forward`` reads
    nothing back from the device and can be captured by ``torch.accelerator.Graph``.

    A shorter clip whose features fill the first frames, zeros after (as the processor pads
    its last chunk), runs at the same shape with ``key_mask(config, valid_frames, frames)``:
    chunks never see each other in the convolutions, so the first ``valid_tokens`` rows
    are then what transformers computes on the clip as it is, and the rest are finite
    garbage.

    Parameter and buffer names match transformers' ``Qwen3ASREncoder``, so its state dict
    loads as is.
    """

    def __init__(self, config: AudioConfig) -> None:
        super().__init__()
        self.config = config
        self.positional_embedding = SinusoidsPositionEmbedding(config.positions, config.d_model)
        self.layers = nn.ModuleList(AudioEncoderLayer(config) for _ in range(config.layers))
        self.ln_post = nn.LayerNorm(config.d_model, eps=config.norm_eps)
        self.conv2d1 = nn.Conv2d(1, config.channels, 3, 2, padding=1)
        self.conv2d2 = nn.Conv2d(config.channels, config.channels, 3, 2, padding=1)
        self.conv2d3 = nn.Conv2d(config.channels, config.channels, 3, 2, padding=1)
        self.conv_out = nn.Linear(config.channels * config.conv_freqs, config.d_model, bias=False)

    @override
    def forward(self, features: torch.Tensor, key_mask: torch.Tensor | None = None) -> torch.Tensor:
        """Return (audio_tokens, d_model) for log-mel ``features`` of shape (mel_bins, frames).

        ``key_mask``, (audio_tokens,) in the encoder's dtype, is the additive key mask the
        module function ``key_mask`` builds for a shorter clip; None (every frame real) masks
        nothing.
        """
        config = self.config
        mel_bins, frames = features.shape
        if mel_bins != config.mel_bins:
            msg = f"the encoder takes {config.mel_bins} mel bins, got {mel_bins}"
            raise ValueError(msg)
        windows = window_lengths(config, frames)
        chunks = frames // config.chunk_frames
        if key_mask is not None and tuple(key_mask.shape) != (sum(windows),):
            msg = f"the key mask must have shape ({sum(windows)},), got {tuple(key_mask.shape)}"
            raise ValueError(msg)

        # Each chunk is a one-channel (mel_bins, chunk_frames) image.
        x = features.view(mel_bins, chunks, config.chunk_frames).permute(1, 0, 2)
        x = x.reshape(chunks, 1, mel_bins, config.chunk_frames)
        x = F.gelu(self.conv2d1(x))
        x = F.gelu(self.conv2d2(x))
        x = F.gelu(self.conv2d3(x))
        _, channels, freqs, steps = x.shape
        x = self.conv_out(x.permute(0, 3, 1, 2).contiguous().view(chunks, steps, channels * freqs))
        x = x + self.positional_embedding.positional_embedding[:steps].to(x.dtype)

        h = x.reshape(chunks * steps, config.d_model)  # every token is valid: no selection
        for layer in self.layers:
            h = layer(h, windows, key_mask)
        return cast("torch.Tensor", self.ln_post(h))


class ReferenceProjector(nn.Module):
    """transformers' ``Qwen3ASRMultiModalProjector``: audio tokens to the decoder's width."""

    def __init__(self, config: AudioConfig) -> None:
        super().__init__()
        self.linear_1 = nn.Linear(config.d_model, config.d_model)
        self.linear_2 = nn.Linear(config.d_model, config.output_size)

    @override
    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return cast("torch.Tensor", self.linear_2(F.gelu(self.linear_1(h))))


def randomize_(module: nn.Module, seed: int) -> None:
    """Fill every parameter from a seeded CPU generator, one tensor at a time.

    Weights get standard deviation ``1 / sqrt(fan_in)``, so activations stay near unit
    scale; biases get ``0.1 * N(0, 1)`` and LayerNorm weights ``1 + 0.1 * N(0, 1)``. The
    values depend only on the seed and the shapes, so a CPU and a device copy built from
    one seed hold the same weights (rounded to their dtype). The positional table is a
    fixed buffer and keeps its values.
    """
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, param in module.named_parameters():
            values = torch.randn(param.shape, generator=generator)
            if name.endswith("bias"):
                values *= 0.1
            elif param.dim() == 1:
                values = 1.0 + 0.1 * values
            else:
                values /= param[0].numel() ** 0.5
            param.copy_(values.to(param.dtype))


def share_weights(
    config: AudioConfig, audio_tower: nn.Module, projector: nn.Module
) -> tuple[ReferenceAudioEncoder, ReferenceProjector]:
    """Build the reference modules on the tensors of modules with the same names. No copies."""
    with torch.device("meta"):
        encoder = ReferenceAudioEncoder(config)
        reference_projector = ReferenceProjector(config)
    encoder.load_state_dict(audio_tower.state_dict(keep_vars=True), strict=True, assign=True)
    # The positional table is not in a state dict (it is not persistent): share it directly.
    encoder.positional_embedding.register_buffer(
        "positional_embedding",
        audio_tower.get_buffer("positional_embedding.positional_embedding"),
        persistent=False,
    )
    reference_projector.load_state_dict(
        projector.state_dict(keep_vars=True), strict=True, assign=True
    )
    return encoder, reference_projector


def from_qwen3(
    audio_tower: nn.Module, projector: nn.Module
) -> tuple[ReferenceAudioEncoder, ReferenceProjector]:
    """Build the reference encoder and projector on transformers' Qwen3-ASR tensors.

    ``audio_tower`` is ``model.model.audio_tower`` and ``projector`` is
    ``model.model.multi_modal_projector`` of ``Qwen3ASRForConditionalGeneration``.
    """
    hf: Any = audio_tower.config  # transformers' Qwen3ASREncoderConfig, untyped here
    unsupported = {"activation_function": hf.activation_function}
    if unsupported != {"activation_function": "gelu"}:
        msg = f"the reference audio encoder does not model this Qwen3-ASR variant: {unsupported}"
        raise ValueError(msg)
    ln_post: Any = audio_tower.get_submodule("ln_post")  # nn.LayerNorm: its eps is not in config
    config = AudioConfig(
        mel_bins=hf.num_mel_bins,
        chunk_frames=hf.n_window * 2,
        channels=hf.downsample_hidden_size,
        d_model=hf.d_model,
        layers=hf.encoder_layers,
        heads=hf.encoder_attention_heads,
        ffn=hf.encoder_ffn_dim,
        n_window_infer=hf.n_window_infer,
        positions=hf.max_position_embeddings,
        output_size=hf.output_dim,
        norm_eps=ln_post.eps,
    )
    return share_weights(config, audio_tower, projector)
