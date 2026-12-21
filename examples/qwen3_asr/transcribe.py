r"""Transcribe audio files with Qwen3-ASR-1.7B on the card: a replayed prefill, then decoding.

A bucket is a capture shape, not padding: an audio length (``--buckets``, 10, 20 and 30 s by
default) whose prefill (the audio encoder, the projector and the decoder's pass over the
prompt, ``prefill.py``) is captured once at that length and replayed per clip. A clip goes to
the smallest bucket that holds the processor's features for it as it is; the replay
computes what the unmodified model computes on the clip, not on a padded one, and writes the
keys and values of its true prompt to the decode engine's staging cache, from which one
device copy places them in the clip's stream. Only one bucket's graph is alive at a time, so
the files are transcribed in order of audio length and each bucket is captured once. The
unmodified ``transformers`` forward is not on this path: the model supplies its weights, and
its processor the prompt and the log-mel features. The prefill's modules are checked against
``transformers`` by ``check_reference.py`` (the audio encoder and projector, the decoder,
and the prefill's cache and first token on clips shorter than their bucket and filling it)
and on the device by ``tests/e2e/hardware/test_qwen3_prefill.py``.

Clips are decoded ``--streams`` at a time (16 by default), in order of audio length: a
batch's clips are prefilled one after another, each into its own stream, then the batch
decodes together, one replay of a captured step per token for every stream at once, so one
read of the weights serves them all. A stream's tokens depend only on its own prompt.
Every new token, the first one included, comes from the decode engine. ``--engine fused``
(the default) is ``engine.DecodeEngine``, seven fused kernels and 200 launches a step;
``--engine reference`` replays the reference decoder's step in unmodified PyTorch, one
stream only (``--streams 1``), for comparison. Both read the same weight tensors.

``transformers`` and ``librosa`` are not dependencies of this repository; supply them for
the run (the model must already be in the local Hugging Face cache)::

    HF_HUB_OFFLINE=1 uv run --no-sync --with 'transformers>=5.13' --with accelerate \
        --with librosa python examples/qwen3_asr/transcribe.py clip.wav
"""

import argparse
import importlib
import importlib.util
import itertools
import sys
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from types import ModuleType
from typing import Any, Protocol, cast

import torch

from chestnut_py import current_context
from chestnut_runtime import MemoryContext

MODEL_ID = "Qwen/Qwen3-ASR-1.7B-hf"
SAMPLE_RATE = 16_000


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


engine = _load("engine")
prefill = _load("prefill")
# Decode steps between host reads of every stream's state; the tokens are read once, at the end.
READ_EVERY = engine.READ_EVERY
DEFAULT_BUCKETS = (10, 20, 30)  # seconds of audio


class EngineName(StrEnum):
    FUSED = "fused"  # engine.DecodeEngine: the fused kernels, one captured step
    REFERENCE = "reference"  # reference.ReferenceDecoder.step: unmodified PyTorch, captured


class ClipStatus(StrEnum):
    ENDED = "ended"  # an end token
    MAX_NEW = "max_new"  # --max-new tokens and no end token yet
    SLOTS_FULL = "slots_full"  # the cache slots ran out before an end token
    AUDIO_TOO_LONG = "audio_too_long"  # longer than the largest bucket: not transcribed


DEFAULT_STREAMS = 16
MAX_STREAMS = engine.kernels.MAX_STREAMS


@dataclass(frozen=True, slots=True)
class Arguments:
    audio: tuple[Path, ...]
    engine: EngineName
    slots: int  # cache slots: the prompt and every new token but the last must fit
    max_new: int  # the most new tokens per clip, the first one included
    buckets: tuple[int, ...] = DEFAULT_BUCKETS  # seconds of audio, increasing
    streams: int = DEFAULT_STREAMS  # clips decoded side by side


@dataclass(frozen=True, slots=True)
class Batch:
    """One decode of up to ``--streams`` clips side by side, and what it cost.

    The counters cover the decode loop only; the prefill, copy and capture seconds are its
    clips' summed. Every stream of a batch starts at its first step, so the batch replays
    as many steps as its longest stream needs, rounded up to the host's read interval.
    """

    index: int  # in the order the batches ran
    clips: int  # streams decoded
    steps: int  # replays; each one a step of every stream at once
    longest: int  # the most new tokens one of its streams delivered
    decode_seconds: float  # the decode loop alone, up to its read of the tokens
    prefill_seconds: float
    copy_seconds: float
    capture_seconds: float
    launches: int
    usb_reads: int
    usb_writes: int

    @property
    def steps_past_end(self) -> int:
        """Steps replayed after the longest stream's last token, in its read interval."""
        return self.steps - self.longest

    @property
    def ms_per_step(self) -> float | None:
        """Decode time over the steps replayed, those past the end included."""
        return _ratio(self.decode_seconds * 1e3, self.steps)

    @property
    def launches_per_step(self) -> float | None:
        return _ratio(self.launches, self.steps)

    @property
    def usb_reads_per_step(self) -> float | None:
        return _ratio(self.usb_reads, self.steps)

    @property
    def usb_writes_per_step(self) -> float | None:
        return _ratio(self.usb_writes, self.steps)


@dataclass(frozen=True, slots=True)
class Clip:
    """One clip's transcript and what it cost. Its decode is its batch's, shared."""

    status: ClipStatus
    audio_seconds: float
    bucket_seconds: int | None = None  # None: longer than every bucket
    prompt_tokens: int = 0  # the clip's own prompt, its audio placeholders included
    text: str = ""
    tokens: tuple[int, ...] = ()  # the new tokens, every one from a decode step
    prefill_seconds: float | None = None  # features, upload and replay, synchronised
    capture_seconds: float = 0.0  # building the bucket's graph, if this clip needed it
    copy_seconds: float = 0.0  # the device copy from the staging cache to its stream, synced
    batch: Batch | None = None  # None: not transcribed
    stream: int | None = None

    @property
    def transcribed(self) -> bool:
        return self.status is not ClipStatus.AUDIO_TOO_LONG

    @property
    def ended_at_step(self) -> int | None:
        """The batch step that gave this clip's last token; None if not transcribed.

        Its token count: every stream of a batch starts at the batch's first step.
        """
        return len(self.tokens) if self.batch is not None else None


def _ratio(total: float, count: int) -> float | None:
    return total / count if count else None


class Caches(Protocol):
    """Per layer key and value caches, each [slots, kv_heads, head_dim]: the prefill's target."""

    @property
    def keys(self) -> tuple[torch.Tensor, ...]: ...

    @property
    def values(self) -> tuple[torch.Tensor, ...]: ...


class StepEngine(Protocol):
    """A decode engine as the transcriber drives it (``engine.DecodeEngine``'s interface)."""

    @property
    def streams(self) -> int: ...

    @property
    def staging(self) -> Caches: ...

    def place(self, stream: int, length: int) -> None: ...

    def begin(self, stream: int, first_token: int, length: int) -> None: ...

    def idle(self, stream: int) -> None: ...

    def decode(
        self, max_new: int | Sequence[int], read_every: int = READ_EVERY
    ) -> tuple[tuple[int, ...], ...]: ...


class ReplayedReference:
    """The reference decoder's own step, unmodified PyTorch, captured once and replayed.

    ``engine.DecodeEngine``'s interface for one stream, so the two can be compared on one
    clip. Its staging cache is the stream's own cache, so ``place`` copies nothing. Unlike
    the fused engine, the device does not stop at an end token: the host does, when it
    reads one.
    """

    streams = 1

    def __init__(self, decoder: Any, end_tokens: Iterable[int]) -> None:  # noqa: ANN401 - reference.ReferenceDecoder, loaded by path
        self._decoder = decoder
        self._end = frozenset(end_tokens)
        self._state = decoder.new_state()
        decoder.step(self._state)  # one eager step compiles every kernel before the capture
        self._graph = torch.accelerator.Graph()
        with self._graph:
            decoder.step(self._state)
        self._position: int | None = None  # None: idle

    @property
    def staging(self) -> Caches:
        """The decode state, whose ``keys`` and ``values`` are the stream's caches."""
        return cast("Caches", self._state)

    def _check(self, stream: int, length: int) -> None:
        slots = self._decoder.config.slots
        if stream != 0:
            msg = f"the reference engine decodes one stream, 0, not {stream}"
            raise ValueError(msg)
        if not 0 <= length < slots:
            msg = f"length must be in [0, {slots}) to leave a slot, got {length}"
            raise ValueError(msg)

    def place(self, stream: int, length: int) -> None:
        """Nothing to copy: the prefill wrote the stream's own cache."""
        self._check(stream, length)

    def begin(self, stream: int, first_token: int, length: int) -> None:
        """Start a decode from slots ``0..length-1``, already written; as ``DecodeEngine.begin``.

        The state ``reference.ReferenceDecoder.load_prompt`` leaves, without its forward: the
        first step consumes ``first_token`` at slot ``length``.
        """
        self._check(stream, length)
        config = self._decoder.config
        if not 0 <= first_token < config.vocab:
            msg = f"first_token must be in [0, {config.vocab}), got {first_token}"
            raise ValueError(msg)
        state = self._state
        state.mask.fill_(torch.finfo(state.mask.dtype).min)
        state.mask[:length].zero_()
        state.token.fill_(first_token)
        state.position.fill_(length)
        state.count.zero_()
        state.host_position = self._position = length

    def idle(self, stream: int) -> None:
        self._check(stream, 0)
        self._position = None

    def decode(
        self, max_new: int | Sequence[int], read_every: int = READ_EVERY
    ) -> tuple[tuple[int, ...], ...]:
        (steps,) = (max_new,) if isinstance(max_new, int) else tuple(max_new)
        slots = self._decoder.config.slots
        if self._position is None or steps < 1 or self._position + steps > slots:
            msg = f"{steps} steps from position {self._position} do not fit {slots} slots"
            raise ValueError(msg)
        tokens: list[int] = []
        count = 0
        for done in range(0, steps, read_every):
            chunk = min(read_every, steps - done)
            for _ in range(chunk):
                self._graph.replay()
            first, count = count, count + chunk
            for token in self._state.outputs[first:count].cpu().tolist():
                tokens.append(token)
                if token in self._end:
                    self._position = None
                    return (tuple(tokens),)
        self._position = None
        return (tuple(tokens),)


def end_tokens(model: Any) -> frozenset[int]:  # noqa: ANN401 - a transformers model
    """Return the model's end tokens, from its generation config."""
    end = model.generation_config.eos_token_id
    return frozenset(end if isinstance(end, list) else [end])


@dataclass(frozen=True, slots=True)
class Bucket:
    """A capture shape: an audio length, and the prompt of a clip that long."""

    seconds: int
    layout: Any  # prefill.PromptLayout, loaded by path


def bucket_for(frames: int, buckets: Sequence[Bucket]) -> Bucket | None:
    """Return the smallest bucket whose frames hold ``frames``; None if none does."""
    fitting = [bucket for bucket in buckets if frames <= bucket.layout.frames]
    return min(fitting, key=lambda bucket: bucket.layout.frames, default=None)


def audio_span(ids: Sequence[int], audio_token: int) -> tuple[int, int]:
    """Return the half-open span of a prompt's audio placeholders; refuse none or a split run."""
    positions = [index for index, token in enumerate(ids) if token == audio_token]
    if not positions:
        msg = "the processor's prompt holds no audio placeholder: there is no audio to transcribe"
        raise ValueError(msg)
    first, last = positions[0], positions[-1] + 1
    if last - first != len(positions):
        msg = "the processor's audio placeholders are not one contiguous run"
        raise ValueError(msg)
    return first, last


def check_slots(slots: int, buckets: Sequence[Bucket]) -> None:
    """Refuse cache slots that cannot hold the largest bucket's prompt and one new token."""
    largest = max(buckets, key=lambda bucket: len(bucket.layout.tokens))
    prompt = len(largest.layout.tokens)
    if slots < prompt + 1:
        msg = (
            f"--slots {slots} cannot hold the {largest.seconds} s bucket's prompt of {prompt} "
            f"tokens and one new token: give at least {prompt + 1}, or smaller --buckets"
        )
        raise ValueError(msg)


def bucket_layout(processor: Any, audio_token: int, seconds: int) -> Any:  # noqa: ANN401 - transformers' processor; returns a prefill.PromptLayout
    """Build a bucket's prompt layout from the processor's request on silence that long."""
    silence = torch.zeros(seconds * SAMPLE_RATE).numpy()
    prompt = processor.apply_transcription_request(audio=[silence], language=["English"])
    if not bool(prompt["input_features_mask"].all()):
        msg = f"the processor padded the {seconds} s bucket: its feature mask is not all ones"
        raise RuntimeError(msg)
    ids = tuple(prompt["input_ids"][0].tolist())
    first, last = audio_span(ids, audio_token)
    return prefill.PromptLayout(
        tokens=ids,
        audio_first=first,
        audio_last=last,
        frames=int(prompt["input_features"].shape[-1]),
    )


@dataclass(frozen=True, slots=True)
class Transcriber:
    model: Any  # transformers' Qwen3ASRForConditionalGeneration, BF16 on chestnut: the weights
    processor: Any
    engine: StepEngine
    prefill: Any  # prefill.Prefill, writing the engine's staging cache
    buckets: tuple[Bucket, ...]  # increasing
    end: frozenset[int]  # the model's end tokens
    audio_token: int  # the prompt's audio placeholder
    context: MemoryContext


def load(
    name: EngineName,
    slots: int,
    max_new: int,
    buckets: Sequence[int],
    streams: int = DEFAULT_STREAMS,
) -> Transcriber:
    """Load the cached model onto the card; build the decode engine and the bucket prefills.

    Refuses, before anything goes to the card, ``slots`` that cannot hold the largest
    bucket's prompt and one new token, and more than one stream for the reference engine.
    """
    if name is EngineName.REFERENCE and streams != 1:
        msg = f"--engine reference decodes one stream: give --streams 1, not {streams}"
        raise ValueError(msg)
    transformers = importlib.import_module("transformers")  # not a dependency of this repo
    processor = transformers.AutoProcessor.from_pretrained(MODEL_ID, local_files_only=True)
    model = transformers.AutoModelForMultimodalLM.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, local_files_only=True
    )
    audio_token = model.config.audio_token_id
    layouts = tuple(Bucket(s, bucket_layout(processor, audio_token, s)) for s in buckets)
    check_slots(slots, layouts)
    model = model.eval().to("chestnut")
    context = current_context()
    if not isinstance(context, MemoryContext):
        msg = "no chestnut context: the model is not on the card"
        raise TypeError(msg)
    decoder = engine.reference.from_qwen3(model.model.language_model, model.lm_head, slots)
    end = end_tokens(model)
    match name:
        case EngineName.FUSED:
            weights = engine.DecoderWeights.from_reference(decoder)
            fused = engine.DecodeEngine(weights, decoder.config, max_new, sorted(end), streams)
            step_engine = cast("StepEngine", fused)
        case EngineName.REFERENCE:
            step_engine = ReplayedReference(decoder, sorted(end))
    encoder, projector = prefill.reference_audio.from_qwen3(
        model.model.audio_tower, model.model.multi_modal_projector
    )
    modules = prefill.PrefillModules(encoder, projector, decoder)
    staging = step_engine.staging
    layout_of = {bucket.layout.frames: bucket.layout for bucket in layouts}
    bucket_prefill = prefill.Prefill(modules, layout_of, staging.keys, staging.values)
    return Transcriber(
        model=model,
        processor=processor,
        engine=step_engine,
        prefill=bucket_prefill,
        buckets=layouts,
        end=end,
        audio_token=audio_token,
        context=context,
    )


@dataclass(frozen=True, slots=True)
class _Request:
    """One clip after the processor: what its prefill needs."""

    audio_seconds: float
    processor_seconds: float
    bucket: Bucket | None  # None: longer than every bucket
    features: torch.Tensor | None = None
    valid_frames: int = 0
    ids: tuple[int, ...] = ()
    placeholders: int = 0


def _request(transcriber: Transcriber, audio: Any) -> _Request:  # noqa: ANN401 - a 16 kHz clip
    """Run the processor on the clip as it is; its feature frames pick the bucket.

    Refuses a prompt without audio placeholders, or one that is not the bucket's text
    around the clip's placeholders.
    """
    started = time.perf_counter()
    audio_seconds = len(audio) / SAMPLE_RATE
    request = transcriber.processor.apply_transcription_request(audio=[audio], language=["English"])
    processor_seconds = time.perf_counter() - started
    features = request["input_features"][0]
    bucket = bucket_for(features.shape[-1], transcriber.buckets)
    if bucket is None:  # runs nothing on the card
        return _Request(audio_seconds, processor_seconds, None)
    ids = tuple(request["input_ids"][0].tolist())
    first, last = audio_span(ids, transcriber.audio_token)
    if ids != bucket.layout.tokens_for(last - first):
        msg = f"the clip's prompt is not the {bucket.seconds} s bucket's text around its audio"
        raise RuntimeError(msg)
    valid_frames = int(request["input_features_mask"][0].sum())
    return _Request(
        audio_seconds, processor_seconds, bucket, features, valid_frames, ids, last - first
    )


@dataclass(frozen=True, slots=True)
class _Placed:
    """A clip prefilled into its stream and begun."""

    request: _Request
    stream: int
    length: int  # its cached prompt tokens: the first step writes slot ``length``
    prefill_seconds: float
    capture_seconds: float
    copy_seconds: float


def _prefill_into(
    transcriber: Transcriber, request: _Request, stream: int, bucket: Bucket
) -> _Placed:
    """Replay the clip's bucket into the staging cache, copy it to ``stream``, begin it."""
    bucket_prefill, step_engine = transcriber.prefill, transcriber.engine
    context = transcriber.context
    # The order is fixed: building a bucket's graph overwrites the staging cache's slots
    # 0..rows-1 with the prefill of silence, so graph_for comes first, then this clip's
    # replay and at once its copy into its stream. Nothing may call graph_for between a
    # clip's replay and its copy. A capture touches only the staging cache, so the streams
    # placed before it keep their prompts.
    alive = bucket_prefill.current
    capture_started = time.perf_counter()
    graph = bucket_prefill.graph_for(bucket.layout.frames)
    capture_seconds = time.perf_counter() - capture_started if graph is not alive else 0.0
    replay_started = time.perf_counter()
    length = graph.run(request.features, request.valid_frames)
    context.synchronize()
    prefill_seconds = request.processor_seconds + time.perf_counter() - replay_started
    if length != len(request.ids) - 1:
        kept = length + 1 - (len(request.ids) - request.placeholders)
        msg = (
            f"the processor gave {request.placeholders} audio placeholders, the encoder keeps "
            f"{kept} tokens of {request.valid_frames} frames"
        )
        raise RuntimeError(msg)
    copy_started = time.perf_counter()
    step_engine.place(stream, length)
    context.synchronize()
    copy_seconds = time.perf_counter() - copy_started
    # Every new token comes from the engine: the first step consumes the prompt's last
    # token at slot length, after the clip's true prompt the replay cached. The slots after
    # it hold whatever the stream held: each step writes its own slot before it attends, and
    # no step reads a slot after its own (the fused attend stops at its position; the
    # reference step's slot mask gives them zero weight).
    step_engine.begin(stream, graph.last_token, length)
    return _Placed(request, stream, length, prefill_seconds, capture_seconds, copy_seconds)


def _status(tokens: tuple[int, ...], end: frozenset[int], max_new: int) -> ClipStatus:
    if tokens and tokens[-1] in end:
        return ClipStatus.ENDED
    return ClipStatus.MAX_NEW if len(tokens) == max_new else ClipStatus.SLOTS_FULL


def transcribe_batch(  # noqa: PLR0913 - the transcriber, the clips and the sizes
    transcriber: Transcriber,
    audio: Sequence[Any],
    *,
    index: int,
    slots: int,
    max_new: int,
    read_every: int = READ_EVERY,
) -> tuple[Clip, ...]:
    """Transcribe up to ``engine.streams`` clips as one batch; return them in the order given.

    Each clip goes through the processor as it is. The clips that fit a bucket take the
    streams in order, 0 first: each is prefilled (one replay, switching bucket graphs where
    the bucket changes) and copied into its stream. Every other stream is idled, so nothing
    left from an earlier batch runs. Then the batch decodes, each stream up to
    ``min(max_new, slots - length)`` tokens, until every stream has ended or reached that.
    """
    step_engine, context = transcriber.engine, transcriber.context
    if len(audio) > step_engine.streams:
        msg = f"a batch of {len(audio)} clips for {step_engine.streams} streams"
        raise ValueError(msg)
    requests = [_request(transcriber, clip) for clip in audio]
    placed: dict[int, _Placed] = {}  # by the clip's place in ``audio``
    with torch.inference_mode():
        for position, request in enumerate(requests):
            if request.bucket is not None:  # the next stream: the one place streams are given
                stream = len(placed)
                placed[position] = _prefill_into(transcriber, request, stream, request.bucket)
        if not placed:
            return tuple(Clip(ClipStatus.AUDIO_TOO_LONG, r.audio_seconds) for r in requests)
        for stream in range(len(placed), step_engine.streams):
            step_engine.idle(stream)
        budgets = [0] * step_engine.streams
        for clip in placed.values():
            budgets[clip.stream] = min(max_new, slots - clip.length)
        before = context.stream_counters()
        decode_started = time.perf_counter()
        tokens = step_engine.decode(budgets, read_every)
        decode_seconds = time.perf_counter() - decode_started
        delta = context.stream_counters().diff(before)
    batch = Batch(
        index=index,
        clips=len(placed),
        steps=delta.graph_replays,
        longest=max(len(t) for t in tokens),
        decode_seconds=decode_seconds,
        prefill_seconds=sum(clip.prefill_seconds for clip in placed.values()),
        copy_seconds=sum(clip.copy_seconds for clip in placed.values()),
        capture_seconds=sum(clip.capture_seconds for clip in placed.values()),
        launches=delta.launches + delta.graph_launches,
        usb_reads=delta.usb_reads,
        usb_writes=delta.usb_writes,
    )
    clips: list[Clip] = []
    for position, request in enumerate(requests):
        clip = placed.get(position)
        if clip is None or request.bucket is None:
            clips.append(Clip(ClipStatus.AUDIO_TOO_LONG, request.audio_seconds))
            continue
        new = tokens[clip.stream]
        text = transcriber.processor.decode(torch.tensor([new]), return_format="transcription_only")
        clips.append(
            Clip(
                status=_status(new, transcriber.end, max_new),
                audio_seconds=request.audio_seconds,
                bucket_seconds=request.bucket.seconds,
                prompt_tokens=len(request.ids),
                text=text[0],
                tokens=new,
                prefill_seconds=clip.prefill_seconds,
                capture_seconds=clip.capture_seconds,
                copy_seconds=clip.copy_seconds,
                batch=batch,
                stream=clip.stream,
            )
        )
    return tuple(clips)


def transcribe_clip(
    transcriber: Transcriber,
    audio: Any,  # noqa: ANN401 - one 16 kHz mono clip: an array the processor accepts
    *,
    slots: int,
    max_new: int,
    read_every: int = READ_EVERY,
) -> Clip:
    """Transcribe one clip as it is: a batch of one, in stream 0, the other streams idle."""
    sizes = {"slots": slots, "max_new": max_new, "read_every": read_every}
    (clip,) = transcribe_batch(transcriber, [audio], index=0, **sizes)
    return clip


def transcribe_all(
    transcriber: Transcriber,
    audio: Sequence[Any],
    *,
    slots: int,
    max_new: int,
    read_every: int = READ_EVERY,
) -> tuple[Clip, ...]:
    """Transcribe the clips in order of length, ``engine.streams`` at a time.

    In length order each bucket is captured once at most, and a batch's clips are close in
    length, so its streams end close together. Returns them in the order given.
    """
    order = sorted(range(len(audio)), key=lambda index: len(audio[index]))
    streams = transcriber.engine.streams
    sizes = {"slots": slots, "max_new": max_new, "read_every": read_every}
    clips: dict[int, Clip] = {}
    for index, first in enumerate(range(0, len(order), streams)):
        batch = order[first : first + streams]
        done = transcribe_batch(transcriber, [audio[i] for i in batch], index=index, **sizes)
        clips.update(zip(batch, done, strict=True))
    return tuple(clips[index] for index in range(len(audio)))


def timing_line(clip: Clip) -> str:
    """One line on what a clip cost: its prefill and copy, then its batch's shared decode."""
    batch = clip.batch
    if clip.bucket_seconds is None or batch is None:
        reason = "longer than the largest bucket (add a larger one to --buckets)"
        return f"{clip.audio_seconds:.1f} s of audio: not transcribed, {reason}"
    count = len(clip.tokens)
    line = (
        f"{clip.audio_seconds:.1f} s of audio in the {clip.bucket_seconds} s bucket, "
        f"{clip.prompt_tokens} prompt tokens, {count} new token{'' if count == 1 else 's'} "
        f"({clip.status}); prefill {clip.prefill_seconds or 0:.2f} s"
    )
    if clip.capture_seconds:
        line += f", after capturing the bucket's graph in {clip.capture_seconds:.2f} s"
    line += f"; copy to stream {clip.stream} {clip.copy_seconds * 1e3:.1f} ms"
    return (
        f"{line}; batch {batch.index} ({batch.clips} clip{'' if batch.clips == 1 else 's'}), "
        f"decoded together: {batch.steps} steps replayed, {batch.steps_past_end} past its "
        f"longest stream, in {batch.decode_seconds:.2f} s; per step: "
        f"{batch.ms_per_step or 0:.2f} ms, {batch.launches_per_step or 0:.0f} launches, "
        f"{batch.usb_reads_per_step or 0:.1f} USB reads, "
        f"{batch.usb_writes_per_step or 0:.1f} USB writes"
    )


def _positive(text: str) -> int:
    value = int(text)
    if value < 1:
        msg = f"must be at least 1, got {value}"
        raise argparse.ArgumentTypeError(msg)
    return value


def add_buckets_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--buckets",
        type=_positive,
        nargs="+",
        default=DEFAULT_BUCKETS,
        help="capture lengths in seconds, increasing; each clip runs in the smallest that holds it",
    )


def checked_buckets(parser: argparse.ArgumentParser, buckets: Sequence[int]) -> tuple[int, ...]:
    """Return the buckets as a tuple; exit through the parser unless they strictly increase."""
    if any(a >= b for a, b in itertools.pairwise(buckets)):
        parser.error(f"--buckets must strictly increase, got {' '.join(map(str, buckets))}")
    return tuple(buckets)


def add_streams_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--streams",
        type=_positive,
        default=DEFAULT_STREAMS,
        help=f"clips decoded side by side, 1 to {MAX_STREAMS}; --engine reference takes 1",
    )


def checked_streams(parser: argparse.ArgumentParser, engine_name: EngineName, streams: int) -> int:
    """Return ``streams``; exit through the parser if out of range or more than 1 for reference."""
    if streams > MAX_STREAMS:
        parser.error(f"--streams must be at most {MAX_STREAMS}, got {streams}")
    if engine_name is EngineName.REFERENCE and streams != 1:
        parser.error(f"--engine reference decodes one stream: give --streams 1, not {streams}")
    return streams


def parse_arguments(argv: Sequence[str]) -> Arguments:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0] if __doc__ else None)
    parser.add_argument("audio", type=Path, nargs="+", help="audio files, any rate, read mono")
    parser.add_argument("--engine", type=EngineName, choices=list(EngineName), default="fused")
    parser.add_argument("--slots", type=_positive, default=512, help="cache slots")
    parser.add_argument("--max-new", type=_positive, default=256, help="new tokens per clip")
    add_buckets_argument(parser)
    add_streams_argument(parser)
    args = parser.parse_args(argv)
    buckets = checked_buckets(parser, args.buckets)
    engine_name = EngineName(args.engine)
    streams = checked_streams(parser, engine_name, args.streams)
    return Arguments(tuple(args.audio), engine_name, args.slots, args.max_new, buckets, streams)


def main() -> int:
    arguments = parse_arguments(sys.argv[1:])
    librosa = importlib.import_module("librosa")  # not a dependency of this repo
    audio = [librosa.load(path, sr=SAMPLE_RATE, mono=True)[0] for path in arguments.audio]
    transcriber = load(
        arguments.engine,
        arguments.slots,
        arguments.max_new,
        arguments.buckets,
        arguments.streams,
    )
    sizes = {"slots": arguments.slots, "max_new": arguments.max_new}
    try:
        clips = transcribe_all(transcriber, audio, **sizes)
    finally:
        transcriber.prefill.reset()  # a clip that raised must not leave a graph alive
    for path, clip in zip(arguments.audio, clips, strict=True):
        print(f"{path}: {timing_line(clip)}")
        print(f"    {clip.text}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
