r"""Word error rate and speed of Qwen3-ASR-1.7B on the Mac's own GPU, the card's comparison.

The unmodified ``transformers`` model in FP16 on ``mps``, greedy ``generate``, on the same
cached LibriSpeech dummy set, ``--max-new`` and scoring as ``benchmarks/qwen3_asr_wer.py``
(its ``normalise``, ``wer_texts`` and ``NORMALISATION``, loaded by path). The clips run in
order of audio length, ``--batch`` at a time through the processor's own batching, and are
reported in dataset order. The processor pads each batch's prompts on the left, so a row's
new tokens are the columns after the prompt; each row's transcript is decoded from its own
new tokens up to its first end token, the padding ``generate`` adds after it dropped.

Run with ``CHESTNUT_AUTOLOAD=0 TORCH_DEVICE_BACKEND_AUTOLOAD=0`` so the dock is never
opened, and with packages this repository does not depend on, the model and dataset cached::

    CHESTNUT_AUTOLOAD=0 TORCH_DEVICE_BACKEND_AUTOLOAD=0 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
        uv run --no-sync --with 'transformers>=5.13' --with accelerate --with 'datasets<4' \
        --with soundfile --with librosa --with jiwer \
        python benchmarks/qwen3_asr_mac.py --batch 16 --output mac.json
"""

import argparse
import importlib
import importlib.util
import json
import platform
import statistics
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from importlib.metadata import version
from pathlib import Path
from types import ModuleType
from typing import Any

import torch

_ROOT = Path(__file__).resolve().parents[1]
_DEVICE = "mps"
_DTYPE = torch.float16
_LANGUAGE = "English"
WALL_RULE = (
    "from the first timed batch's processor call to the last batch's decoded text, "
    "synchronised; model load and the warm-up clip excluded"
)


def _load(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        msg = f"cannot load {path}"
        raise RuntimeError(msg)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


wer_benchmark = _load("_qwen3_asr_wer", _ROOT / "benchmarks/qwen3_asr_wer.py")
_DATASET = wer_benchmark._DATASET  # noqa: SLF001 - the card's set, so the two runs match
_DATASET_CLIPS = wer_benchmark._DATASET_CLIPS  # noqa: SLF001


class ClipStatus(StrEnum):
    ENDED = "ended"  # an end token
    MAX_NEW = "max_new"  # --max-new tokens and no end token yet


@dataclass(frozen=True, slots=True)
class RunSettings:
    batch: int
    max_new: int
    clips: int


@dataclass(frozen=True, slots=True)
class Measured:
    word_error_rate: float
    wall_seconds: float  # WALL_RULE
    load_seconds: float  # the processor and the model, to the GPU


@dataclass(frozen=True, slots=True)
class LoadedModel:
    model: Any  # a transformers model on the GPU
    processor: Any  # its processor
    end: frozenset[int]  # its end tokens


@dataclass(frozen=True, slots=True)
class MacClip:
    index: int  # in the dataset
    audio_seconds: float
    prompt_tokens: int  # the clip's own prompt, without the batch's padding
    tokens: tuple[int, ...]  # the new tokens, up to and including the first end token
    status: ClipStatus
    text: str
    batch: int  # which batch, in the order they ran


@dataclass(frozen=True, slots=True)
class BatchResult:
    clips: tuple[MacClip, ...]
    seconds: float  # processor call to decoded text, synchronised
    prompt_tokens: int  # the padded prompt width every row of the batch ran at


def length_batches(lengths: Sequence[int], batch: int) -> tuple[tuple[int, ...], ...]:
    """Clip indices in order of length, ties in dataset order, ``batch`` at a time."""
    order = sorted(range(len(lengths)), key=lambda index: lengths[index])
    return tuple(tuple(order[start : start + batch]) for start in range(0, len(order), batch))


def row_tokens(row: Sequence[int], end: frozenset[int]) -> tuple[tuple[int, ...], ClipStatus]:
    """One row's new tokens up to and including its first end token, and how it stopped."""
    for position, token in enumerate(row):
        if token in end:
            return tuple(row[: position + 1]), ClipStatus.ENDED
    return tuple(row), ClipStatus.MAX_NEW


def text_tokens(tokens: tuple[int, ...], status: ClipStatus) -> tuple[int, ...]:
    """Return the new tokens a transcript is decoded from: the end token dropped."""
    return tokens[:-1] if status is ClipStatus.ENDED else tokens


def transcribe_batch(
    loaded: LoadedModel,
    audio: Sequence[Any],
    indices: Sequence[int],
    *,
    batch: int,
    max_new: int,
) -> BatchResult:
    """Transcribe the clips ``indices`` in one ``generate``, timed from the processor call."""
    processor = loaded.processor
    torch.mps.synchronize()
    started = time.perf_counter()
    clips = [audio[index] for index in indices]
    request = processor.apply_transcription_request(
        audio=clips, language=[_LANGUAGE] * len(clips)
    ).to(_DEVICE, _DTYPE)
    mask = request["attention_mask"]
    if not bool(mask[:, -1].all()):
        msg = "the processor padded a prompt on the right: new tokens would not follow it"
        raise RuntimeError(msg)
    width = mask.shape[1]
    with torch.inference_mode():
        generated = loaded.model.generate(**request, max_new_tokens=max_new, do_sample=False)
    torch.mps.synchronize()
    rows = generated[:, width:].tolist()
    prompt_tokens = mask.sum(dim=1).tolist()
    results = []
    for index, row, prompt in zip(indices, rows, prompt_tokens, strict=True):
        tokens, status = row_tokens(row, loaded.end)
        text = processor.decode(
            torch.tensor([text_tokens(tokens, status)], dtype=torch.long),
            return_format="transcription_only",
        )[0]
        results.append(
            MacClip(
                index=index,
                audio_seconds=len(audio[index]) / wer_benchmark.transcribe.SAMPLE_RATE,
                prompt_tokens=int(prompt),
                tokens=tokens,
                status=status,
                text=text,
                batch=batch,
            )
        )
    return BatchResult(
        clips=tuple(results), seconds=time.perf_counter() - started, prompt_tokens=width
    )


def environment(versions: Mapping[str, str]) -> dict[str, str]:
    """Return the machine, macOS and software versions: no host name, no paths."""
    return {
        "machine": platform.machine(),
        "macos": platform.mac_ver()[0],
        "python": platform.python_version(),
        **versions,
    }


def assemble_record(
    settings: RunSettings,
    *,
    references: Sequence[str],
    batches: Sequence[BatchResult],
    measured: Measured,
    environment: Mapping[str, str],
) -> dict[str, Any]:
    """Return the JSON record: the summary, then every clip in dataset order."""
    ran = {clip.index: (clip, result) for result in batches for clip in result.clips}
    if sorted(ran) != list(range(len(references))) or sum(
        len(result.clips) for result in batches
    ) != len(references):
        msg = f"the batches hold clips {sorted(ran)}, not each of {len(references)} clips once"
        raise ValueError(msg)
    clips = [ran[index][0] for index in range(len(references))]
    seconds = [result.seconds for result in batches]
    audio_seconds = sum(clip.audio_seconds for clip in clips)
    details = dict(environment)
    machine, macos = details.pop("machine", None), details.pop("macos", None)
    summary: dict[str, object] = {
        "device": _DEVICE,
        "dtype": "float16",
        "model": wer_benchmark.transcribe.MODEL_ID,
        "dataset": "/".join(_DATASET),
        "batch": settings.batch,
        "max_new": settings.max_new,
        "clips": settings.clips,
        "cut_short": sum(clip.status is ClipStatus.MAX_NEW for clip in clips),
        "word_error_rate": measured.word_error_rate,
        "normalisation": wer_benchmark.NORMALISATION,
        "order": "transcribed in order of audio length, --batch at a time through the "
        "processor's own batching (prompts padded on the left), reported in dataset order",
        "decoding": "greedy generate; each row's text decoded from its own new tokens up to "
        "its first end token, padding dropped",
        "audio_seconds": audio_seconds,
        "wall_seconds": measured.wall_seconds,
        "times_realtime": audio_seconds / measured.wall_seconds,
        "wall_rule": WALL_RULE,
        "warmup": "clip 0 transcribed once alone before the timed batches, not counted",
        "new_tokens": sum(len(clip.tokens) for clip in clips),
        "new_tokens_rule": "every clip's new tokens up to and including its end token",
        "batches": len(batches),
        "batch_seconds": seconds,
        "batch_seconds_min": min(seconds),
        "batch_seconds_median": statistics.median(seconds),
        "batch_seconds_mean": statistics.mean(seconds),
        "batch_seconds_max": max(seconds),
        "load_seconds": measured.load_seconds,
        "machine": machine,
        "macos": macos,
        "versions": details,
    }
    return {
        "benchmark": "qwen3_asr_mac",
        "summary": summary,
        "clips": [_clip_row(reference, *ran[index]) for index, reference in enumerate(references)],
    }


def _clip_row(reference: str, clip: MacClip, result: BatchResult) -> dict[str, object]:
    return {
        "reference": reference,
        "transcript": clip.text,
        "normalised": wer_benchmark.normalise(clip.text),
        "status": str(clip.status),
        "audio_seconds": clip.audio_seconds,
        "batch": clip.batch,
        "batch_rows": len(result.clips),
        "prompt_tokens": clip.prompt_tokens,
        "batch_prompt_tokens": result.prompt_tokens,
        "new_tokens": len(clip.tokens),
        "tokens": list(clip.tokens),
    }


def parse_arguments(argv: Sequence[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0] if __doc__ else None)
    parser.add_argument(
        "--clips", type=int, default=_DATASET_CLIPS, help="the first N clips of the set"
    )
    parser.add_argument("--batch", type=int, default=1, help="clips per generate call")
    parser.add_argument("--max-new", type=int, default=256, help="new tokens per clip")
    parser.add_argument("--output", type=Path, required=True, help="JSON record to write")
    args = parser.parse_args(argv)
    if not 1 <= args.clips <= _DATASET_CLIPS:
        parser.error(f"--clips must be in [1, {_DATASET_CLIPS}]")
    if args.batch < 1 or args.max_new < 1:
        parser.error("--batch and --max-new must be at least 1")
    return args


def main() -> int:
    args = parse_arguments(sys.argv[1:])
    datasets = importlib.import_module("datasets")  # not dependencies of this repo
    jiwer = importlib.import_module("jiwer")
    numpy = importlib.import_module("numpy")
    transformers = importlib.import_module("transformers")
    rows = datasets.load_dataset(*_DATASET[:2], split=_DATASET[2])
    rows = [rows[i] for i in range(args.clips)]
    audio = [numpy.asarray(row["audio"]["array"], dtype=numpy.float32) for row in rows]
    references = [row["text"] for row in rows]
    sample_rate = wer_benchmark.transcribe.SAMPLE_RATE
    if any(row["audio"]["sampling_rate"] != sample_rate for row in rows):
        msg = f"every clip must be sampled at {sample_rate} Hz"
        raise ValueError(msg)

    model_id = wer_benchmark.transcribe.MODEL_ID
    started = time.perf_counter()
    processor = transformers.AutoProcessor.from_pretrained(model_id, local_files_only=True)
    model = transformers.AutoModelForMultimodalLM.from_pretrained(
        model_id, dtype=_DTYPE, local_files_only=True
    ).to(_DEVICE)
    model.eval()
    load_seconds = time.perf_counter() - started
    loaded = LoadedModel(model, processor, wer_benchmark.transcribe.end_tokens(model))
    transcribe_batch(loaded, audio, [0], batch=0, max_new=args.max_new)  # warm-up, not counted

    order = length_batches([len(clip) for clip in audio], args.batch)
    torch.mps.synchronize()
    started = time.perf_counter()
    batches = tuple(
        transcribe_batch(loaded, audio, indices, batch=number, max_new=args.max_new)
        for number, indices in enumerate(order)
    )
    wall_seconds = time.perf_counter() - started

    clips = sorted((clip for result in batches for clip in result.clips), key=lambda c: c.index)
    normalised_references, hypotheses = wer_benchmark.wer_texts(references, clips)
    word_error_rate = jiwer.wer(list(normalised_references), list(hypotheses))
    settings = RunSettings(batch=args.batch, max_new=args.max_new, clips=args.clips)
    versions = {"torch": torch.__version__, "transformers": version("transformers")}
    record = assemble_record(
        settings,
        references=references,
        batches=batches,
        measured=Measured(word_error_rate, wall_seconds, load_seconds),
        environment=environment(versions),
    )
    args.output.write_text(json.dumps(record, indent=2) + "\n")
    summary = record["summary"]
    print(
        f"mps batch {args.batch}: WER {word_error_rate:.4f} over {args.clips} clips "
        f"({summary['cut_short']} cut short), {summary['audio_seconds']:.1f} s of audio in "
        f"{wall_seconds:.1f} s ({summary['times_realtime']:.1f}x realtime), "
        f"{summary['new_tokens']} new tokens, {len(batches)} batches: "
        f"{summary['batch_seconds_min']:.2f} / {summary['batch_seconds_median']:.2f} / "
        f"{summary['batch_seconds_max']:.2f} s min / median / max"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
