"""A decode engine for Qwen3-ASR's decoder built from the fused kernels in ``decode_kernels.py``.

It decodes up to ``MAX_STREAMS`` streams at once (several clips side by side, each its own
token, position and cache), so one read of the weights serves every stream. One step is
``7 * layers + 4`` launches: ``embed``, then per layer ``attn_norm``, ``attn_in``,
``attend``, ``attn_out``, ``mlp_norm``, ``mlp_in`` and ``mlp_out``, then ``final_norm``,
``head`` and ``finish``. Everything that changes from token to token (each stream's token,
cache position, output count and whether it has picked an end token) lives in the device
buffer ``state``, so the launches are built once, captured once in a
``torch.accelerator.Graph`` and replayed for every token. The host reads back every
stream's state every ``read_every`` steps, and the new tokens once a decode is over. The
device stops each stream at its end token: that stream writes nothing more. Once every
stream has ended, the first step replayed after it writes only the done word and reads no
weight matrix; the steps after that read no weight and write nothing.

A stream not in use is idle: its done flag is set, so it writes nothing and its rows cost
only their share of the weight multiplies. Every stream starts idle; ``begin`` starts one,
``idle`` stops one.

The prefill writes one prompt at a time to the staging cache (``DecodeBuffers.staging``);
``place`` copies its slots into one stream's slots, in one device copy.

Read it top to bottom: the weights (``DecoderWeights``), the buffers (``DecodeBuffers``),
the capture and the decode loop (``DecodeEngine``).
"""

import importlib.util
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from types import ModuleType
from typing import Any

import torch
from torch import nn

from chestnut_py import current_context
from chestnut_runtime import AmdCustomLaunchSpec


def _load(name: str) -> ModuleType:
    """Load a sibling file by path: the example directory is deliberately not a package."""
    path = Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(f"_qwen3_{name}", path)
    if spec is None or spec.loader is None:
        msg = f"cannot load {path}"
        raise RuntimeError(msg)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


kernels = _load("decode_kernels")
reference = _load("reference")
# Decode steps between host reads of every stream's state; the tokens are read once, at the end.
READ_EVERY = 8


@dataclass(frozen=True, slots=True)
class LayerWeights:
    """One decoder layer's tensors as the kernels read them: BF16 on the device."""

    input_gain: torch.Tensor  # [hidden], input_layernorm
    w_q: torch.Tensor  # [heads * head_dim, hidden]
    w_k: torch.Tensor  # [kv_heads * head_dim, hidden]
    w_v: torch.Tensor  # [kv_heads * head_dim, hidden]
    q_gain: torch.Tensor  # [head_dim], q_norm
    k_gain: torch.Tensor  # [head_dim], k_norm
    w_o: torch.Tensor  # [hidden, heads * head_dim]
    post_gain: torch.Tensor  # [hidden], post_attention_layernorm
    w_gate: torch.Tensor  # [intermediate, hidden]
    w_up: torch.Tensor  # [intermediate, hidden]
    w_down: torch.Tensor  # [hidden, intermediate]


@dataclass(frozen=True, slots=True)
class DecoderWeights:
    """Every tensor one decode step reads. The head is tied: it reads ``embedding``."""

    embedding: torch.Tensor  # [vocab, hidden]
    layers: tuple[LayerWeights, ...]
    final_gain: torch.Tensor  # [hidden], the final norm

    @classmethod
    def from_reference(cls, decoder: nn.Module) -> "DecoderWeights":
        """Take the tensors of a ``reference.ReferenceDecoder`` (BF16, on chestnut). No copies."""

        def weight(name: str) -> torch.Tensor:
            return decoder.get_parameter(f"{name}.weight").detach()

        def layer(index: int) -> LayerWeights:
            p = f"layers.{index}."
            return LayerWeights(
                input_gain=weight(p + "input_layernorm"),
                w_q=weight(p + "self_attn.q_proj"),
                w_k=weight(p + "self_attn.k_proj"),
                w_v=weight(p + "self_attn.v_proj"),
                q_gain=weight(p + "self_attn.q_norm"),
                k_gain=weight(p + "self_attn.k_norm"),
                w_o=weight(p + "self_attn.o_proj"),
                post_gain=weight(p + "post_attention_layernorm"),
                w_gate=weight(p + "mlp.gate_proj"),
                w_up=weight(p + "mlp.up_proj"),
                w_down=weight(p + "mlp.down_proj"),
            )

        count = len(list(decoder.get_submodule("layers").children()))
        return cls(
            embedding=weight("embed_tokens"),
            layers=tuple(layer(index) for index in range(count)),
            final_gain=weight("norm"),
        )


@dataclass(frozen=True, slots=True)
class DecodeBuffers:
    """The buffers one step reads and writes besides the weights (layouts: decode_kernels.py).

    Every buffer but the shared tables has a leading stream axis. The caches of every layer
    and stream are one tensor, ``caches``, so a stream's slots in every layer are one view.
    """

    state: torch.Tensor  # int32 [streams, STATE_SIZE]: token, position, count, done
    all_done: torch.Tensor  # int32 [1]: nonzero once every stream is done (embed keeps it)
    out: torch.Tensor  # int32 [streams, max_new]: the token each step picked, in order
    end_tokens: torch.Tensor  # int32 [FINISH_MAX_END_TOKENS]: the ids that end a stream
    x: torch.Tensor  # FP32 [streams, hidden]: the residual stream
    h: torch.Tensor  # BF16 [streams, hidden]: the normed residual, the next multiply's operand
    qkv: torch.Tensor  # FP32 [streams, (heads + 2 kv_heads) * head_dim]: raw q, k, v
    o: torch.Tensor  # BF16 [streams, heads * head_dim]: attention output before o_proj
    act: torch.Tensor  # BF16 [streams, intermediate]: silu(gate) * up
    logits: torch.Tensor  # FP32 [streams, vocab]: the last step's logits
    caches: torch.Tensor  # BF16 [2, layers, streams, slots, kv_heads, head_dim]: keys, values
    keys: tuple[torch.Tensor, ...]  # per layer caches[0, layer]: [streams, slots, kv, head_dim]
    values: tuple[torch.Tensor, ...]  # per layer caches[1, layer]
    staging: torch.Tensor  # BF16 [2, layers, slots, kv_heads, head_dim]: one prompt's cache
    staging_keys: tuple[torch.Tensor, ...]  # per layer staging[0, layer]: [slots, kv, head_dim]
    staging_values: tuple[torch.Tensor, ...]  # per layer staging[1, layer]
    cos: torch.Tensor  # FP32 [slots, head_dim]
    sin: torch.Tensor  # FP32 [slots, head_dim]


def _allocate(
    config: Any,  # noqa: ANN401 - reference.DecoderConfig, loaded by path
    max_new: int,
    end_tokens: Sequence[int],
    streams: int,
) -> DecodeBuffers:
    def zeros(*shape: int, dtype: torch.dtype) -> torch.Tensor:
        return torch.zeros(shape, dtype=dtype, device="chestnut")

    # Zeroed, so slots past a position never hold stale or non-finite values.
    cache = (config.slots, config.kv_heads, config.head_dim)
    caches = zeros(2, config.layers, streams, *cache, dtype=torch.bfloat16)
    staging = zeros(2, config.layers, *cache, dtype=torch.bfloat16)
    cos, sin = reference.rope_tables(config, config.slots, torch.float32, "chestnut")
    end = torch.zeros(kernels.FINISH_MAX_END_TOKENS, dtype=torch.int32)
    end[: len(end_tokens)] = torch.tensor(end_tokens, dtype=torch.int32)
    state = torch.zeros(streams, kernels.STATE_SIZE, dtype=torch.int32)
    state[:, kernels.StateField.DONE] = 1  # every stream starts idle
    width = (config.heads + 2 * config.kv_heads) * config.head_dim
    return DecodeBuffers(
        state=state.to("chestnut"),
        all_done=zeros(1, dtype=torch.int32),
        out=zeros(streams, max_new, dtype=torch.int32),
        end_tokens=end.to("chestnut"),
        x=zeros(streams, config.hidden, dtype=torch.float32),
        h=zeros(streams, config.hidden, dtype=torch.bfloat16),
        qkv=zeros(streams, width, dtype=torch.float32),
        o=zeros(streams, config.heads * config.head_dim, dtype=torch.bfloat16),
        act=zeros(streams, config.intermediate, dtype=torch.bfloat16),
        logits=zeros(streams, config.vocab, dtype=torch.float32),
        caches=caches,
        keys=tuple(caches[0].unbind(0)),
        values=tuple(caches[1].unbind(0)),
        staging=staging,
        staging_keys=tuple(staging[0].unbind(0)),
        staging_values=tuple(staging[1].unbind(0)),
        cos=cos,
        sin=sin,
    )


def _step_launches(
    compiled: Any,  # noqa: ANN401 - kernels.DecodeKernels, loaded by path
    weights: DecoderWeights,
    buffers: DecodeBuffers,
    eps: float,
    end_count: int,
) -> tuple[AmdCustomLaunchSpec, ...]:
    """One step's launches, in order: embed, seven per layer, final norm, head, finish."""
    b = buffers
    s, done = b.state, b.all_done
    Norm = kernels.Norm  # noqa: N806 - the enum, loaded by path
    launches: list[AmdCustomLaunchSpec] = [kernels.embed(compiled, s, done, weights.embedding, b.x)]
    for layer, k_cache, v_cache in zip(weights.layers, b.keys, b.values, strict=True):
        projections = (layer.w_q, layer.w_k, layer.w_v)
        gains = (layer.q_gain, layer.k_gain)
        launches += [
            kernels.norm(compiled, s, b.x, layer.input_gain, b.h, eps=eps, label=Norm.ATTN),
            kernels.attn_in(compiled, s, done, b.h, *projections, b.qkv),
            kernels.attend(
                compiled, b.qkv, *gains, b.cos, b.sin, s, k_cache, v_cache, b.o, eps=eps
            ),
            kernels.attn_out(compiled, s, done, b.o, layer.w_o, b.x),
            kernels.norm(compiled, s, b.x, layer.post_gain, b.h, eps=eps, label=Norm.MLP),
            kernels.mlp_in(compiled, s, done, b.h, layer.w_gate, layer.w_up, b.act),
            kernels.mlp_out(compiled, s, done, b.act, layer.w_down, b.x),
        ]
    launches += [
        kernels.norm(compiled, s, b.x, weights.final_gain, b.h, eps=eps, label=Norm.FINAL),
        kernels.head(compiled, s, done, b.h, weights.embedding, b.logits),
        kernels.finish(compiled, b.logits, s, b.out, b.end_tokens, end_count=end_count),
    ]
    return tuple(launches)


@dataclass(frozen=True, slots=True)
class PromptCaches:
    """One prompt's per-layer caches, each [slots, kv_heads, head_dim]: a prefill's target."""

    keys: tuple[torch.Tensor, ...]
    values: tuple[torch.Tensor, ...]


class StreamPhase(StrEnum):
    """Where a stream is, as the host knows it."""

    IDLE = "idle"  # its done flag set by the host: it writes nothing (every stream at first)
    LIVE = "live"  # begun, or stopped by its step budget exactly: decode continues it
    ENDED = "ended"  # it picked an end token: the device stopped it
    OVERRUN = "overrun"  # replayed past its budget for a longer stream: begin or idle it


@dataclass(slots=True)
class _Stream:
    """The host's mirror of one stream's state row."""

    phase: StreamPhase = StreamPhase.IDLE
    position: int = 0
    count: int = 0


class DecodeEngine:
    """Greedy decode of 1 to ``MAX_STREAMS`` streams: one captured step, replayed per token.

    ``end_tokens`` (at most ``FINISH_MAX_END_TOKENS`` ids; none means never stop) are the
    model's end tokens. They are fixed here, because they belong to the model: they go to
    the device once, before the capture, and cost nothing per token. Once a stream's step
    picks one, the device writes nothing more for that stream until it is begun again.

    The host mirrors each stream's position and output count so that it can refuse, before
    any replay, a budget that would run a stream past the cache slots or past ``max_new``
    outputs: the host bounds the number of replays. The kernels guard themselves too
    (``attend`` writes nothing at a position past the slots, ``finish`` writes nothing once
    ``max_new`` tokens are out, a done stream writes nothing), and those in-kernel guards
    bound every write of a stream that ``decode`` replays past its budget for a longer one.
    """

    def __init__(
        self,
        weights: DecoderWeights,
        config: Any,  # noqa: ANN401 - reference.DecoderConfig, loaded by path
        max_new: int,
        end_tokens: Sequence[int] = (),
        streams: int = 1,
    ) -> None:
        if len(weights.layers) != config.layers:
            msg = f"the weights have {len(weights.layers)} layers, the config {config.layers}"
            raise ValueError(msg)
        if max_new < 1:
            msg = f"max_new must be at least 1, got {max_new}"
            raise ValueError(msg)
        if not 1 <= streams <= kernels.MAX_STREAMS:
            msg = f"streams must be in [1, {kernels.MAX_STREAMS}], got {streams}"
            raise ValueError(msg)
        if len(end_tokens) > kernels.FINISH_MAX_END_TOKENS:
            msg = f"at most {kernels.FINISH_MAX_END_TOKENS} end tokens, got {len(end_tokens)}"
            raise ValueError(msg)
        if any(not 0 <= token < config.vocab for token in end_tokens):
            msg = f"every end token must be in [0, {config.vocab}), got {tuple(end_tokens)}"
            raise ValueError(msg)
        context = current_context()
        if context is None:
            msg = "the decode engine needs a registered chestnut context"
            raise RuntimeError(msg)
        self.config = config
        self.max_new = max_new
        self.streams = streams
        self.end_tokens = frozenset(end_tokens)
        self.buffers = _allocate(config, max_new, end_tokens, streams)
        self.launches = _step_launches(
            kernels.compile_decode_kernels(),
            weights,
            self.buffers,
            config.norm_eps,
            len(end_tokens),
        )
        self._weights = weights  # the graph reads them: keep them alive as long as it lives
        self._graph = torch.accelerator.Graph()
        with self._graph:
            for spec in self.launches:
                context.run_amd_custom_kernel(spec)
        self._streams = [_Stream() for _ in range(streams)]

    @property
    def staging(self) -> PromptCaches:
        """The staging cache, per layer: where a prefill writes the prompt ``place`` copies."""
        return PromptCaches(self.buffers.staging_keys, self.buffers.staging_values)

    def phase(self, stream: int) -> StreamPhase:
        """Where ``stream`` is, as of the last ``begin``, ``idle`` or ``decode``."""
        self._check_stream(stream)
        return self._streams[stream].phase

    def place(self, stream: int, length: int) -> None:
        """Copy slots ``0..length-1`` of the staging cache to ``stream``'s, every layer at once.

        One device-to-device copy of a strided view: no host read, no host write. The
        stream's slots from ``length`` on keep whatever they held: no step reads a slot
        before writing it. Then ``begin(stream, ..., length)`` starts its decode.
        """
        self._check_stream(stream)
        self._check_length(length)
        if length > 0:
            b = self.buffers
            b.caches[:, :, stream, :length].copy_(b.staging[:, :, :length])

    def load_prompt(
        self,
        stream: int,
        keys: Sequence[torch.Tensor],
        values: Sequence[torch.Tensor],
        first_token: int,
        length: int,
    ) -> None:
        """Copy a prompt's cache into ``stream``'s slots, then ``begin`` it.

        ``keys`` and ``values`` hold one BF16 tensor per layer, each of shape exactly
        ``[length, kv_heads, head_dim]`` (slot axis first, on any device): the rotated keys
        and the values of the prompt's first ``length`` tokens, in slots ``0..length-1``.
        For ``reference.load_prompt`` of an ``n``-token prompt that is ``length = n - 1``
        and ``first_token = tokens[n - 1]``. One copy per layer and cache: for tests and
        benchmarks; the prefill uses the staging cache and ``place``.
        """
        config = self.config
        self._check_stream(stream)
        if not (len(keys) == len(values) == config.layers):
            msg = f"need one key and one value cache for each of {config.layers} layers"
            raise ValueError(msg)
        self._check_start(first_token, length)
        shape = (length, config.kv_heads, config.head_dim)
        for cache in (*keys, *values):
            if cache.dtype != torch.bfloat16:
                msg = f"prompt caches must be torch.bfloat16, got {cache.dtype}"
                raise ValueError(msg)
            if tuple(cache.shape) != shape:
                msg = f"prompt caches must have shape {shape}, got {tuple(cache.shape)}"
                raise ValueError(msg)
        if length > 0:
            b = self.buffers
            for target, cache in zip(b.keys + b.values, (*keys, *values), strict=True):
                target[stream, :length].copy_(cache)
        self.begin(stream, first_token, length)

    def begin(self, stream: int, first_token: int, length: int) -> None:
        """Start ``stream`` from slots ``0..length-1`` of its cache, already written.

        ``length`` is in ``[0, slots)``: the first step consumes ``first_token`` (in
        ``[0, vocab)``) at slot ``length``. The stream's output count restarts at 0 and its
        done flag is cleared; no other stream's state changes.
        """
        self._check_stream(stream)
        self._check_start(first_token, length)
        row = torch.tensor([first_token, length, 0, 0], dtype=torch.int32)
        self.buffers.state[stream].copy_(row)
        self._streams[stream] = _Stream(StreamPhase.LIVE, length, 0)

    def idle(self, stream: int) -> None:
        """Set ``stream``'s done flag: it writes nothing until it is begun again."""
        self._check_stream(stream)
        self.buffers.state[stream].copy_(torch.tensor([0, 0, 0, 1], dtype=torch.int32))
        self._streams[stream] = _Stream()

    def _check_stream(self, stream: int) -> None:
        if not 0 <= stream < self.streams:
            msg = f"stream must be in [0, {self.streams}), got {stream}"
            raise ValueError(msg)

    def _check_length(self, length: int) -> None:
        slots = self.config.slots
        if not 0 <= length < slots:
            msg = f"length must be in [0, {slots}) to leave a slot, got {length}"
            raise ValueError(msg)

    def _check_start(self, first_token: int, length: int) -> None:
        self._check_length(length)
        if not 0 <= first_token < self.config.vocab:
            msg = f"first_token must be in [0, {self.config.vocab}), got {first_token}"
            raise ValueError(msg)

    def _budgets(self, max_new: int | Sequence[int]) -> tuple[int, ...]:
        """Return each stream's step budget: ``max_new`` for live streams, 0 for the others.

        Refuses, before any replay, a budget for a stream that is not live, none for one
        that is, a stream overrun by the last decode, and a budget that would run a stream
        past the cache slots or past ``max_new`` outputs.
        """
        streams = self._streams
        overrun = [s for s, stream in enumerate(streams) if stream.phase is StreamPhase.OVERRUN]
        if overrun:
            msg = (
                f"streams {overrun} were replayed past their budget by the last decode: "
                "call begin or idle on each before decoding again"
            )
            raise ValueError(msg)
        live = [stream.phase is StreamPhase.LIVE for stream in streams]
        if not any(live):
            ended = any(stream.phase is StreamPhase.ENDED for stream in streams)
            reason = "every stream ended at an end token or is idle" if ended else "no stream"
            msg = f"{reason}: call begin to start one before decode"
            raise ValueError(msg)
        if isinstance(max_new, int):
            budgets = tuple(max_new if is_live else 0 for is_live in live)
        else:
            budgets = tuple(max_new)
            if len(budgets) != self.streams:
                msg = f"need one budget for each of {self.streams} streams, got {len(budgets)}"
                raise ValueError(msg)
        for s, (budget, stream) in enumerate(zip(budgets, streams, strict=True)):
            self._check_budget(s, stream, budget)
        return budgets

    def _check_budget(self, s: int, stream: _Stream, budget: int) -> None:
        if stream.phase is not StreamPhase.LIVE:
            if budget != 0:
                msg = f"stream {s} is {stream.phase}: its budget must be 0, got {budget}"
                raise ValueError(msg)
            return
        if budget < 1:
            msg = f"max_new must be at least 1 for live stream {s}, got {budget}"
            raise ValueError(msg)
        if stream.position + budget > self.config.slots:
            msg = (
                f"{budget} steps of stream {s} from position {stream.position} would run "
                f"past {self.config.slots} slots"
            )
            raise ValueError(msg)
        if stream.count + budget > self.max_new:
            msg = (
                f"{budget} more tokens of stream {s} after {stream.count} would run past "
                f"max_new {self.max_new}"
            )
            raise ValueError(msg)

    def decode(
        self, max_new: int | Sequence[int], read_every: int = READ_EVERY
    ) -> tuple[tuple[int, ...], ...]:
        """Decode every live stream greedily; return each stream's new tokens, in stream order.

        ``max_new`` is each live stream's budget of steps: one int for every live stream, or
        one per stream (0 for a stream that is not live). A stream's tokens stop at its first
        end token, which is returned last, or at its budget. Idle and ended streams return
        ``()``. Each step is one replay. Every ``read_every`` replays the host reads every
        stream's state (one read) and stops once every live stream has ended or reached its
        budget, so a decode costs its longest stream; then it reads the tokens (one read).

        A stream that reached its budget while a longer one went on was replayed past it on
        the device: it is ``OVERRUN`` and must be begun or idled before the next decode. One
        whose budget was the longest is ``LIVE`` and a later decode continues it.
        """
        if read_every < 1:
            msg = f"read_every must be at least 1, got {read_every}"
            raise ValueError(msg)
        budgets = self._budgets(max_new)
        streams = self._streams
        live = [s for s, budget in enumerate(budgets) if budget > 0]
        b = self.buffers
        replayed, longest = 0, max(budgets)
        while True:
            for _ in range(min(read_every, longest - replayed)):
                self._graph.replay()
                replayed += 1
            state = b.state.cpu()  # every stream's token, position, count and done flag
            unfinished = [
                budgets[s]
                for s in live
                if not state[s, kernels.StateField.DONE]
                and int(state[s, kernels.StateField.COUNT]) - streams[s].count < budgets[s]
            ]
            longest = max(unfinished, default=0)  # the budget of the longest stream still going
            if replayed >= longest:
                break
        last = max(streams[s].count + budgets[s] for s in live)
        out = b.out[:, :last].cpu()
        tokens: list[tuple[int, ...]] = [() for _ in streams]
        for s in live:
            stream, budget = streams[s], budgets[s]
            produced = int(state[s, kernels.StateField.COUNT]) - stream.count
            done = bool(state[s, kernels.StateField.DONE])
            if produced < budget and not done:
                msg = f"stream {s} delivered {produced} of {budget} tokens without an end token"
                raise RuntimeError(msg)
            taken = min(produced, budget)
            tokens[s] = tuple(out[s, stream.count : stream.count + taken].tolist())
            # Past its budget on the device: steps it delivered beyond it, or (live) replays.
            if produced > taken or (not done and replayed > taken):
                stream.phase = StreamPhase.OVERRUN
            elif done:
                stream.phase = StreamPhase.ENDED
            stream.position += taken
            stream.count += taken
        return tuple(tokens)
