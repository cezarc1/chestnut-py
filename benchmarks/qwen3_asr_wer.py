r"""Word error rate and speed of Qwen3-ASR-1.7B on the card, on the cached LibriSpeech dummy set.

The clips go through ``examples/qwen3_asr/transcribe.py``'s ``transcribe_all``: in order of
audio length, ``--streams`` at a time (16 by default), each clip's captured prefill of the
smallest audio-length bucket that holds it replayed on the clip as it is (a bucket is a
capture shape, not padding) and copied into its stream, then the batch decoded together by
``--engine fused`` (or ``--engine reference``, one stream) for every new token. Each
bucket's graph is captured once, and the clips are reported in dataset order. The word
error rate is computed exactly as the Mac baseline was scored, so the two are comparable
(``NORMALISATION``).
Needs packages this repository does not depend on, and the model and dataset cached::

    HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 uv run --no-sync --with 'transformers>=5.13' \
        --with accelerate --with 'datasets<4' --with soundfile --with librosa --with jiwer \
        python benchmarks/qwen3_asr_wer.py --output wer.json
"""

import argparse
import dataclasses
import importlib
import importlib.util
import json
import platform
import re
import statistics
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from types import ModuleType
from typing import Any

import torch

_ROOT = Path(__file__).resolve().parents[1]
_DATASET = ("hf-internal-testing/librispeech_asr_dummy", "clean", "validation")
_DATASET_CLIPS = 73
_PACKAGES = ("chestnut-py", "chestnut-runtime", "chestnut-pci", "transformers")
RATES_RULE = (
    "ms_per_token: every batch's decode seconds summed, over every clip's new tokens "
    "summed (the first included: each comes from a decode step), a total over a total; "
    "a batch decodes its streams together, so a clip has no decode time of its own. "
    "ms_per_decode_step: the same seconds over the decode steps replayed summed, each a "
    "step of every stream of its batch at once, those after its longest stream's last "
    "token included (on the fused engine they return early, except while an overrun "
    "stream is in the batch: then they are full steps)"
)
PREFILL_RULE = (
    "prefill_seconds: the processor call on the clip as it is, then the upload and the "
    "replay of its bucket's graph synchronised, a capture excluded; copy_seconds: the "
    "device copy of its prompt's keys and values from the staging cache to its stream, "
    "synchronised; capture_seconds: building a bucket's graph (resetting the graph alive, "
    "its constants to the device and one run of the forward under capture, no eager run), "
    "paid by the first clip of each bucket in length order"
)
NORMALISATION = (
    're.sub(r"[^a-z\' ]+", " ", text.lower()).split(), joined by single spaces; '
    "then jiwer.wer(references, hypotheses) over the whole set"
)


def _load(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        msg = f"cannot load {path}"
        raise RuntimeError(msg)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


transcribe = _load("_qwen3_transcribe", _ROOT / "examples/qwen3_asr/transcribe.py")
benchmark_records = _load("_benchmark_records", _ROOT / "benchmarks/_records.py")


def normalise(text: str) -> str:
    """Lower case, every run of characters other than a-z, ' and space becomes one space."""
    return " ".join(re.sub(r"[^a-z' ]+", " ", text.lower()).split())


def wer_texts(
    references: Sequence[str],
    clips: Sequence[Any],  # transcribe.Clip, loaded by path
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Normalised references and transcripts. A clip not transcribed has the empty text."""
    if len(references) != len(clips):
        msg = f"{len(references)} references for {len(clips)} clips"
        raise ValueError(msg)
    return tuple(map(normalise, references)), tuple(normalise(c.text) for c in clips)


@dataclass(frozen=True, slots=True)
class ClipCounts:
    clips: int
    not_transcribed: int  # longer than the largest bucket: its words all count as missed
    cut_short: int  # stopped by --max-new or the cache slots before an end token

    @classmethod
    def of(cls, clips: Sequence[Any]) -> "ClipCounts":  # transcribe.Clip, loaded by path
        status = transcribe.ClipStatus
        return cls(
            clips=len(clips),
            not_transcribed=sum(not c.transcribed for c in clips),
            cut_short=sum(c.status in {status.MAX_NEW, status.SLOTS_FULL} for c in clips),
        )


def batches_of(clips: Sequence[Any]) -> tuple[Any, ...]:  # transcribe.Clip and .Batch
    """Every batch the clips were decoded in, once each, in the order they ran."""
    batches = {c.batch.index: c.batch for c in clips if c.batch is not None}
    return tuple(batches[index] for index in sorted(batches))


@dataclass(frozen=True, slots=True)
class DecodeTotals:
    """Every batch's decode loop summed. Each rate is a total over a total, not a mean of means."""

    batches: int
    steps: int  # decode steps replayed, each a step of every stream of its batch
    tokens: int  # new tokens those steps delivered, over every clip
    steps_past_end: int  # steps replayed after each batch's longest stream's last token
    seconds: float
    launches: int
    usb_reads: int
    usb_writes: int

    @classmethod
    def of(cls, clips: Sequence[Any]) -> "DecodeTotals":  # transcribe.Clip, loaded by path
        batches = batches_of(clips)
        return cls(
            batches=len(batches),
            steps=sum(b.steps for b in batches),
            tokens=sum(len(c.tokens) for c in clips),
            steps_past_end=sum(b.steps_past_end for b in batches),
            seconds=sum(b.decode_seconds for b in batches),
            launches=sum(b.launches for b in batches),
            usb_reads=sum(b.usb_reads for b in batches),
            usb_writes=sum(b.usb_writes for b in batches),
        )

    @property
    def ms_per_decode_step(self) -> float | None:
        return self.seconds * 1e3 / self.steps if self.steps else None

    @property
    def ms_per_token(self) -> float | None:
        return self.seconds * 1e3 / self.tokens if self.tokens else None

    @property
    def steps_past_end_per_batch(self) -> float | None:
        return self.steps_past_end / self.batches if self.batches else None

    @property
    def launches_per_decode_step(self) -> float | None:
        return self.launches / self.steps if self.steps else None

    @property
    def usb_reads_per_decode_step(self) -> float | None:
        return self.usb_reads / self.steps if self.steps else None

    @property
    def usb_writes_per_decode_step(self) -> float | None:
        return self.usb_writes / self.steps if self.steps else None


@dataclass(frozen=True, slots=True)
class BucketCount:
    seconds: int
    clips: int  # clips run in this bucket's graph
    capture_seconds: float  # building its graph, summed over the clips that did


@dataclass(frozen=True, slots=True)
class PrefillTotals:
    """The prefill per bucket and over the clips transcribed (``PREFILL_RULE``)."""

    buckets: tuple[BucketCount, ...]
    prefill_seconds_median: float | None  # None when no clip was transcribed
    prefill_seconds_mean: float | None
    copy_seconds_median: float | None
    copy_seconds: float  # every clip's
    capture_seconds: float  # every bucket's

    @classmethod
    def of(cls, buckets: Sequence[int], clips: Sequence[Any]) -> "PrefillTotals":  # transcribe.Clip
        counts = tuple(
            BucketCount(
                seconds=seconds,
                clips=sum(c.bucket_seconds == seconds for c in clips),
                capture_seconds=sum(
                    c.capture_seconds for c in clips if c.bucket_seconds == seconds
                ),
            )
            for seconds in buckets
        )
        prefills = [c.prefill_seconds for c in clips if c.prefill_seconds is not None]
        copies = [c.copy_seconds for c in clips if c.transcribed]
        return cls(
            buckets=counts,
            prefill_seconds_median=statistics.median(prefills) if prefills else None,
            prefill_seconds_mean=statistics.mean(prefills) if prefills else None,
            copy_seconds_median=statistics.median(copies) if copies else None,
            copy_seconds=sum(copies),
            capture_seconds=sum(count.capture_seconds for count in counts),
        )


def _clip_row(reference: str, clip: Any) -> dict[str, object]:  # noqa: ANN401 - transcribe.Clip
    return {
        "reference": reference,
        "transcript": clip.text,
        "status": str(clip.status),
        "transcribed": clip.transcribed,
        "audio_seconds": clip.audio_seconds,
        "bucket_seconds": clip.bucket_seconds,
        "prompt_tokens": clip.prompt_tokens,
        "new_tokens": len(clip.tokens),
        "tokens": list(clip.tokens),
        "batch": clip.batch.index if clip.batch is not None else None,
        "stream": clip.stream,
        "ended_at_step": clip.ended_at_step,
        "prefill_seconds": clip.prefill_seconds,
        "copy_seconds": clip.copy_seconds,
        "capture_seconds": clip.capture_seconds,
    }


def _batch_row(batch: Any) -> dict[str, object]:  # noqa: ANN401 - transcribe.Batch
    return {
        "index": batch.index,
        "clips": batch.clips,
        "steps": batch.steps,
        "longest_stream_tokens": batch.longest,
        "steps_past_end": batch.steps_past_end,
        "decode_seconds": batch.decode_seconds,
        "prefill_seconds": batch.prefill_seconds,
        "copy_seconds": batch.copy_seconds,
        "capture_seconds": batch.capture_seconds,
        "ms_per_step": batch.ms_per_step,
        "launches_per_step": batch.launches_per_step,
        "usb_reads_per_step": batch.usb_reads_per_step,
        "usb_writes_per_step": batch.usb_writes_per_step,
    }


def parse_arguments(argv: Sequence[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0] if __doc__ else None)
    parser.add_argument("--engine", choices=list(transcribe.EngineName), default="fused")
    parser.add_argument(
        "--clips", type=int, default=_DATASET_CLIPS, help="the first N clips of the set"
    )
    parser.add_argument("--slots", type=int, default=512, help="cache slots")
    parser.add_argument("--max-new", type=int, default=256, help="new tokens per clip")
    parser.add_argument(
        "--read-every",
        type=int,
        default=transcribe.READ_EVERY,
        help=(
            "decode steps between host reads of every stream's state; the new tokens are read "
            "once, at the end of each batch's decode"
        ),
    )
    transcribe.add_buckets_argument(parser)
    transcribe.add_streams_argument(parser)
    parser.add_argument("--output", type=Path, required=True, help="JSON record to write")
    args = parser.parse_args(argv)
    args.buckets = transcribe.checked_buckets(parser, args.buckets)
    engine = transcribe.EngineName(args.engine)
    args.streams = transcribe.checked_streams(parser, engine, args.streams)
    if not 1 <= args.clips <= _DATASET_CLIPS:
        parser.error(f"--clips must be in [1, {_DATASET_CLIPS}]")
    if args.slots < 1 or args.max_new < 1 or args.read_every < 1:
        parser.error("--slots, --max-new and --read-every must be at least 1")
    return args


def main() -> int:
    args = parse_arguments(sys.argv[1:])
    datasets = importlib.import_module("datasets")  # not dependencies of this repo
    jiwer = importlib.import_module("jiwer")
    numpy = importlib.import_module("numpy")
    rows = datasets.load_dataset(*_DATASET[:2], split=_DATASET[2])
    rows = [rows[i] for i in range(args.clips)]
    audio = [numpy.asarray(row["audio"]["array"], dtype=numpy.float32) for row in rows]
    references = [row["text"] for row in rows]
    if any(row["audio"]["sampling_rate"] != transcribe.SAMPLE_RATE for row in rows):
        msg = f"every clip must be sampled at {transcribe.SAMPLE_RATE} Hz"
        raise ValueError(msg)

    engine = transcribe.EngineName(args.engine)
    sizes = {"slots": args.slots, "max_new": args.max_new}
    started = time.perf_counter()
    transcriber = transcribe.load(engine, **sizes, buckets=args.buckets, streams=args.streams)
    load_seconds = time.perf_counter() - started
    context = transcriber.context
    telemetry_before = context.read_telemetry().to_dict()
    read_every = args.read_every
    try:
        transcribe.transcribe_clip(transcriber, audio[0], **sizes, read_every=read_every)  # warm-up
        transcriber.prefill.reset()  # so the timed clips capture every bucket they use
        started = time.perf_counter()
        clips = transcribe.transcribe_all(transcriber, audio, **sizes, read_every=read_every)
        wall_seconds = time.perf_counter() - started
        telemetry_after = context.read_telemetry().to_dict()
    finally:
        transcriber.prefill.reset()  # a clip that raised must not leave a graph alive

    normalised_references, hypotheses = wer_texts(references, clips)
    word_error_rate = jiwer.wer(list(normalised_references), list(hypotheses))
    audio_seconds = sum(c.audio_seconds for c in clips)
    counts = ClipCounts.of(clips)
    totals = DecodeTotals.of(clips)
    prefill = PrefillTotals.of(args.buckets, clips)
    without_captures = wall_seconds - prefill.capture_seconds
    summary: dict[str, object] = {
        "engine": str(engine),
        "dtype": "bfloat16",
        "model": transcribe.MODEL_ID,
        "dataset": "/".join(_DATASET),
        **dataclasses.asdict(counts),
        **sizes,
        "streams": args.streams,
        "read_every": read_every,
        "buckets": list(args.buckets),
        "word_error_rate": word_error_rate,
        "normalisation": NORMALISATION,
        "not_transcribed_rule": "a clip not transcribed counts with the empty transcript",
        "order": "transcribed in order of audio length, reported in dataset order",
        "audio_seconds": audio_seconds,
        "wall_seconds": wall_seconds,
        "wall_seconds_without_captures": without_captures,
        "times_realtime": audio_seconds / wall_seconds,
        "times_realtime_without_captures": audio_seconds / without_captures,
        "wall_rule": "every clip from the first in length order to the last text, captures "
        "included; without_captures subtracts capture_seconds_total",
        "prefill_seconds_median": prefill.prefill_seconds_median,
        "prefill_seconds_mean": prefill.prefill_seconds_mean,
        "copy_seconds_median": prefill.copy_seconds_median,
        "copy_seconds_total": prefill.copy_seconds,
        "capture_seconds_total": prefill.capture_seconds,
        "per_bucket": [dataclasses.asdict(count) for count in prefill.buckets],
        "prefill_rule": PREFILL_RULE,
        "ms_per_token": totals.ms_per_token,
        "ms_per_decode_step": totals.ms_per_decode_step,
        "per_token_rule": RATES_RULE,
        "steps_past_end_per_batch": totals.steps_past_end_per_batch,
        "launches_per_decode_step": totals.launches_per_decode_step,
        "usb_reads_per_decode_step": totals.usb_reads_per_decode_step,
        "usb_writes_per_decode_step": totals.usb_writes_per_decode_step,
        "decode_totals": dataclasses.asdict(totals),
        "batch_rule": "clips in order of audio length, --streams at a time; a batch's clips "
        "are prefilled one after another, then decoded together until every stream has "
        "ended or reached min(max_new, slots - its cached prompt); a clip's batch, stream "
        "and ended_at_step (its token count: every stream starts at its batch's first step) "
        "are in its row",
        "batches": [_batch_row(batch) for batch in batches_of(clips)],
        "warmup": "clip 0 transcribed once before the timed clips, then the prefill graph "
        "reset, so the timed clips capture each bucket they use",
        "load_seconds": load_seconds,
        "telemetry_before": benchmark_records.without_serials(telemetry_before),
        "telemetry_after": benchmark_records.without_serials(telemetry_after),
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            **{name: version(name) for name in _PACKAGES},
        },
    }
    record = {
        "benchmark": "qwen3_asr_wer",
        "summary": summary,
        "clips": [_clip_row(r, c) for r, c in zip(references, clips, strict=True)],
    }
    args.output.write_text(json.dumps(record, indent=2, default=str) + "\n")
    print(
        f"{engine}: WER {word_error_rate:.4f} over {counts.clips} clips "
        f"({counts.not_transcribed} not transcribed, {counts.cut_short} cut short), "
        f"{audio_seconds:.1f} s of audio in {wall_seconds:.1f} s "
        f"({prefill.capture_seconds:.1f} s of it capturing); "
        f"prefill median {prefill.prefill_seconds_median or 0:.3f} s, "
        f"copies {prefill.copy_seconds:.3f} s; {totals.batches} batches of up to "
        f"{args.streams} streams decoded in {totals.seconds:.1f} s: "
        f"{totals.steps} steps, {totals.steps_past_end} past each batch's longest stream, "
        f"{totals.ms_per_decode_step or 0:.2f} ms per step, "
        f"{totals.ms_per_token or 0:.2f} ms per token (total over total)"
    )
    for clip in clips:
        print(f"  {transcribe.timing_line(clip)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
