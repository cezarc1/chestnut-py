"""Qwen3-ASR's prefill, the part before the first token, as one captured graph per bucket.

A bucket is a capture shape: a fixed number of feature frames, so a fixed number of audio
tokens and prompt rows. Its graph runs the audio encoder and projector, puts the prompt's
embeddings and the audio rows in order, and runs the reference decoder's causal pass over
them. A clip shorter than its bucket is computed as the unmodified model computes it on
the clip as it is, with no padding the model would hear:

- its features fill the bucket's first frames, zeros after, and a key mask in the
  encoder's windows hides the audio tokens past the clip's (``reference_audio.key_mask``);
- one ``index_select`` orders the decoder's rows as ``[text before, valid audio, text
  after, invalid audio]``, so the causal mask keeps every real row from the invalid ones
  and the real rows sit at their true positions.

The features, the key mask and the row index are device buffers that each clip overwrites
before the replay. Each layer's rotated keys and values of every row go to the caches the
prefill was built with: the decode engine's staging cache, from which ``DecodeEngine.place``
copies slots ``0..length-1`` (the clip's true prompt but its last token) into one stream's.
The slots after are garbage that no decode step reads before writing. The first decode step
then consumes the last prompt token at slot ``length``, as after
``reference.ReferenceDecoder.load_prompt``. There is no head: the last prompt token is a
constant of the bucket.

Read it top to bottom: the prompt's layout (``PromptLayout``), the eager fixed-shape
forward (``PrefillForward``), its capture (``PrefillGraph``) and the one graph kept alive
across buckets (``Prefill``). Nothing here imports transformers: the caller builds the
layouts (from the processor's prompt for the real model).
"""

import importlib.util
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any, cast

import torch
import torch.nn.functional as F  # noqa: N812 - PyTorch convention
from torch import nn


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


reference = _load("reference")
reference_audio = _load("reference_audio")


@dataclass(frozen=True, slots=True)
class PromptLayout:
    """One bucket's prompt: its token ids and where the audio rows go.

    ``audio_first`` and ``audio_last`` are the half-open span of the audio placeholder
    positions in ``tokens``; ``frames`` is the bucket's feature frames. The span must not
    hold the last position: the first decode step consumes that token. Whether the span's
    size is the encoder's token count for ``frames`` depends on the encoder's config, so
    ``check`` tests it.
    """

    tokens: tuple[int, ...]
    audio_first: int
    audio_last: int
    frames: int

    def __post_init__(self) -> None:
        n = len(self.tokens)
        if not 0 <= self.audio_first <= self.audio_last <= n:
            msg = (
                f"the audio span [{self.audio_first}, {self.audio_last}) is not inside the "
                f"prompt of {n} tokens"
            )
            raise ValueError(msg)
        if self.audio_last == n:
            msg = (
                f"the audio span [{self.audio_first}, {self.audio_last}) holds the prompt's last "
                "position, which the first decode step consumes as a token"
            )
            raise ValueError(msg)

    def check(self, config: Any) -> None:  # noqa: ANN401 - reference_audio.AudioConfig, loaded by path
        """Refuse a span whose size is not the encoder's token count for ``frames``."""
        expected = reference_audio.audio_tokens(config, self.frames)
        size = self.audio_last - self.audio_first
        if size != expected:
            msg = f"{self.frames} frames give {expected} audio tokens, the span holds {size}"
            raise ValueError(msg)

    def tokens_for(self, audio_tokens: int) -> tuple[int, ...]:
        """Return the prompt of a clip with ``audio_tokens`` placeholders: the same text."""
        size = self.audio_last - self.audio_first
        if not 1 <= audio_tokens <= size:
            msg = f"a clip in this bucket has 1 to {size} audio tokens, not {audio_tokens}"
            raise ValueError(msg)
        tokens, first = self.tokens, self.audio_first
        return tokens[: first + audio_tokens] + tokens[self.audio_last :]


_CACHE_AXES = ("slot", "kv_head", "head_dim")  # DecodeBuffers.keys and .values


@dataclass(frozen=True, slots=True)
class PrefillModules:
    """The reference modules a prefill runs, all on one device."""

    encoder: nn.Module  # reference_audio.ReferenceAudioEncoder
    projector: nn.Module  # reference_audio.ReferenceProjector
    decoder: nn.Module  # reference.ReferenceDecoder


def _check_caches(
    config: Any,  # noqa: ANN401 - reference.DecoderConfig, loaded by path
    keys: Sequence[torch.Tensor],
    values: Sequence[torch.Tensor],
    length: int,
    weight: torch.Tensor,
) -> None:
    if not len(keys) == len(values) == config.layers:
        msg = f"need one key and one value cache for each of {config.layers} layers"
        raise ValueError(msg)
    for cache in (*keys, *values):
        axes_ok = cache.dim() == len(_CACHE_AXES)
        if not axes_ok or tuple(cache.shape[1:]) != (config.kv_heads, config.head_dim):
            msg = (
                f"caches must have shape [slots, {config.kv_heads}, {config.head_dim}], "
                f"got {tuple(cache.shape)}"
            )
            raise ValueError(msg)
        if cache.dtype != weight.dtype or cache.device != weight.device:
            msg = (
                f"caches must have the decoder's dtype {weight.dtype} and device "
                f"{weight.device}, got {cache.dtype} on {cache.device}"
            )
            raise ValueError(msg)
        if cache.shape[0] <= length:
            msg = (
                f"a cache of {cache.shape[0]} slots leaves no slot for the first step after "
                f"{length} prompt tokens"
            )
            raise ValueError(msg)


class PrefillForward:
    """One bucket's prefill, eager, with every constant already on the decoder's device.

    ``set_clip`` copies a clip's log-mel features, its key mask and its row order into
    their buffers; ``run`` computes the prefill from those buffers and writes the keys and
    values of every row (``rows``). ``run`` reads nothing back to the host and writes
    nothing from it, so ``PrefillGraph`` captures it. Until ``set_clip`` is called the
    buffers describe a clip of all-zero features filling the bucket.
    """

    def __init__(
        self,
        modules: PrefillModules,
        layout: PromptLayout,
        keys: Sequence[torch.Tensor],
        values: Sequence[torch.Tensor],
    ) -> None:
        encoder, decoder = modules.encoder, modules.decoder
        audio: Any = encoder.config  # reference_audio.AudioConfig
        config: Any = decoder.config  # reference.DecoderConfig
        layout.check(audio)
        weight = decoder.get_parameter("embed_tokens.weight")
        dtype, device = weight.dtype, weight.device
        if audio.output_size != config.hidden:
            msg = f"the projector gives {audio.output_size} values, the decoder {config.hidden}"
            raise ValueError(msg)
        audio_weight = encoder.get_parameter("conv_out.weight")
        if audio_weight.device != device:
            msg = f"the audio encoder is on {audio_weight.device}, the decoder on {device}"
            raise ValueError(msg)
        if any(not 0 <= token < config.vocab for token in layout.tokens):
            msg = f"every prompt token must be in the vocabulary [0, {config.vocab})"
            raise ValueError(msg)
        self.layout = layout
        self.rows = len(layout.tokens) - 1  # rows the decoder runs, slots the prefill writes
        self.last_token = layout.tokens[-1]
        _check_caches(config, keys, values, self.rows, weight)
        self._modules = modules
        self._audio = audio
        self._caches = (*keys, *values)
        self._dtype = dtype

        n = self.rows
        with torch.no_grad():
            text = F.embedding(torch.tensor(layout.tokens[:n]).to(device), weight)
        # Empty pieces are left out, so the capture holds no zero-size operation.
        self._before = (text[: layout.audio_first],) if layout.audio_first > 0 else ()
        self._after = (text[layout.audio_last :],) if layout.audio_last < n else ()
        self._cos, self._sin = reference.rope_tables(config, n, dtype, device)
        causal = torch.full((n, n), torch.finfo(dtype).min, dtype=dtype).triu(1)
        self._mask = causal.to(device)
        # The inputs each clip overwrites, as for a clip of all-zero features filling the bucket.
        frames, audio_dtype = layout.frames, audio_weight.dtype
        self.features = torch.zeros((audio.mel_bins, frames), dtype=audio_dtype, device=device)
        self.key_mask = reference_audio.key_mask(audio, frames, frames, audio_dtype).to(device)
        self.row_index = self._row_index(layout.audio_last - layout.audio_first).to(device)

    def _row_index(self, audio_tokens: int) -> torch.Tensor:
        """Return the host row order for a clip's ``audio_tokens``.

        From the rows ``[text before, audio, text after]`` to ``[text before, valid audio,
        text after, invalid audio]``.
        """
        last = self.layout.audio_last
        valid = self.layout.audio_first + audio_tokens
        return torch.cat(
            (torch.arange(valid), torch.arange(last, self.rows), torch.arange(valid, last))
        )

    def set_clip(self, features: torch.Tensor, valid_frames: int) -> int:
        """Copy one clip's inputs to the buffers; return its cache length (prompt tokens - 1).

        ``features`` are the processor's for the clip as it is, (mel_bins, frames) with at
        most the bucket's frames, from any device: the buffer gets them in its first frames
        and zeros after. ``valid_frames`` are the clip's real frames (the processor's feature
        mask summed), all within ``features``.
        """
        layout = self.layout
        mel_bins, frames = features.shape
        if mel_bins != self.features.shape[0] or frames > layout.frames:
            msg = (
                f"features must have shape ({self.features.shape[0]}, at most "
                f"{layout.frames}), got {tuple(features.shape)}"
            )
            raise ValueError(msg)
        if not 1 <= valid_frames <= frames:
            msg = (
                f"valid frames must be in [1, {frames}] (the features' frames), got {valid_frames}"
            )
            raise ValueError(msg)
        audio = self._audio
        audio_tokens = reference_audio.valid_tokens(audio, valid_frames, layout.frames)
        mask = reference_audio.key_mask(audio, valid_frames, layout.frames, self.key_mask.dtype)
        padded = F.pad(features.to(self.features.dtype), (0, layout.frames - frames))
        self.features.copy_(padded)
        self.key_mask.copy_(mask)
        self.row_index.copy_(self._row_index(audio_tokens))
        return len(layout.tokens_for(audio_tokens)) - 1

    def run(self) -> None:
        """Compute the prefill of the buffers into slots ``0..rows-1``."""
        with torch.no_grad():
            modules = self._modules
            encoded = modules.encoder(self.features, self.key_mask)
            audio = modules.projector(encoded).to(self._dtype)
            x = torch.cat((*self._before, cast("torch.Tensor", audio), *self._after))
            x = x.index_select(0, self.row_index)
            run_embeddings = cast("Any", modules.decoder).run_embeddings
            _, keys, values = run_embeddings(x, self._cos, self._sin, self._mask)
            for cache, computed in zip(self._caches, (*keys, *values), strict=True):
                cache[: self.rows].copy_(computed)


class PrefillGraph:
    """One bucket's prefill captured once in a ``torch.accelerator.Graph``, replayed per clip.

    A build is two parts: every constant and input buffer to the device, then one run of
    the forward under capture, which compiles any kernel not compiled yet. There is no eager
    run before it: on the real model it took about as long as the captured run (1.2 to 1.4 s
    a bucket) and the capture needs nothing it leaves behind. The captured run executes, so
    construction overwrites the caches' slots ``0..rows-1`` (with the prefill of all-zero
    features) and the first replay needs no warm-up. ``build_seconds`` is the whole
    construction, synchronised. ``run`` copies a clip's features, key mask and row order
    into the buffers and replays; the keys and values land in the caches given here.
    ``reset`` releases the graph; a reset graph refuses to run.
    """

    def __init__(
        self,
        modules: PrefillModules,
        layout: PromptLayout,
        keys: Sequence[torch.Tensor],
        values: Sequence[torch.Tensor],
    ) -> None:
        started = time.perf_counter()
        self._forward = PrefillForward(modules, layout, keys, values)
        self.layout = layout
        self.rows: int = self._forward.rows  # cache slots each replay writes
        self.last_token: int = self._forward.last_token
        self._graph: torch.accelerator.Graph | None = torch.accelerator.Graph()
        try:
            with self._graph:
                self._forward.run()
            torch.accelerator.synchronize()
        except BaseException:
            self.reset()  # a half-captured graph holds memory: release it, then re-raise
            raise
        self.build_seconds = time.perf_counter() - started  # constants and the captured run

    def run(self, features: torch.Tensor, valid_frames: int) -> int:
        """Prefill one clip into the caches by one replay; return its cache length.

        As ``PrefillForward.set_clip``: the processor's ``features`` for the clip as it is
        and its ``valid_frames``. The length is the clip's prompt tokens minus one, the slot
        the first decode step writes: ``begin(last_token, length)``.
        """
        if self._graph is None:
            msg = f"the prefill graph of the {self.layout.frames}-frame bucket was reset"
            raise ValueError(msg)
        length = self._forward.set_clip(features, valid_frames)
        self._graph.replay()
        return length

    def reset(self) -> None:
        """Release the graph and the memory it holds. Idempotent."""
        if self._graph is not None:
            self._graph.reset()
            self._graph = None


class Prefill:
    """The prefill of every bucket, with at most one captured graph alive.

    A captured prefill holds its intermediates for as long as it lives (0.6 GB for the real
    model's 10 s bucket, 1.7 GB for 30 s), so asking for another bucket resets the current
    graph before capturing the next. ``layouts`` maps each bucket's frames to its layout.
    """

    def __init__(
        self,
        modules: PrefillModules,
        layouts: Mapping[int, PromptLayout],
        keys: Sequence[torch.Tensor],
        values: Sequence[torch.Tensor],
    ) -> None:
        if not layouts:
            msg = "the prefill needs at least one bucket layout"
            raise ValueError(msg)
        audio: Any = modules.encoder.config  # reference_audio.AudioConfig
        for frames, layout in layouts.items():
            if layout.frames != frames:
                msg = f"the layout for the {frames}-frame bucket is for {layout.frames} frames"
                raise ValueError(msg)
            layout.check(audio)
        self._modules = modules
        self._layouts = dict(layouts)
        self._keys, self._values = tuple(keys), tuple(values)
        self._current: PrefillGraph | None = None

    @property
    def current(self) -> PrefillGraph | None:
        """The graph alive, if any: ``graph_for`` of another bucket would reset it."""
        return self._current

    def graph_for(self, frames: int) -> PrefillGraph:
        """Return the bucket's graph, capturing it (after resetting another) if not alive."""
        layout = self._layouts.get(frames)
        if layout is None:
            msg = f"no bucket of {frames} frames; the buckets are {sorted(self._layouts)}"
            raise ValueError(msg)
        if self._current is not None and self._current.layout.frames == frames:
            return self._current
        self.reset()
        self._current = PrefillGraph(self._modules, layout, self._keys, self._values)
        return self._current

    def reset(self) -> None:
        """Release the graph alive, if any."""
        if self._current is not None:
            self._current.reset()
            self._current = None
