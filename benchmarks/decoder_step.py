import argparse
import collections
import dataclasses
import importlib.util
import json
import platform
import statistics
import sys
import time
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F  # noqa: N812 - PyTorch convention

from chestnut_py import register_device
from chestnut_runtime import MemoryContext, StreamOptions
from chestnut_runtime.amd_wmma import GPU_CLOCK_TICKS_PER_MICROSECOND
from chestnut_runtime.stream_stats import StreamCounters
from chestnut_runtime.stream_trace import LaunchRecord

if TYPE_CHECKING:
    from collections.abc import Sequence
    from types import ModuleType

_ROOT = Path(__file__).resolve().parents[1]
_EXAMPLE = _ROOT / "examples/qwen3_asr"
_FUSED_TRIALS = 5  # decodes of --steps steps each, timed whole
_COUNTED = ("usb_reads", "usb_writes", "usb_read_seconds", "usb_write_seconds")
_COUNTED += ("launches", "graph_replays", "graph_launches")
_WEIGHT_SEED = 20261218
_PROMPT_SEED = 20261219
_REPLAY_LABEL = "graph.replay"
TOKENS_RULE = (
    "tokens: stream 0's tokens from the last timed decode (every stream decodes the same "
    "prompt; --engine reference decodes one stream)"
)
_DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16}
_PACKAGES = ("chestnut-py", "chestnut-runtime", "chestnut-pci")


def _load(name: str, path: Path) -> "ModuleType":
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        msg = f"cannot load {path}"
        raise RuntimeError(msg)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


engine_module = _load("_qwen3_engine", _EXAMPLE / "engine.py")
benchmark_records = _load("_benchmark_records", _ROOT / "benchmarks/_records.py")
reference = engine_module.reference
_DONE = engine_module.kernels.StateField.DONE
_MAX_STREAMS = engine_module.kernels.MAX_STREAMS


def _random_decoder(config: Any, dtype: torch.dtype, device: str) -> Any:  # noqa: ANN401 - module loaded by path
    # Shapes only on the meta device, then one seeded host tensor at a time into real memory.
    with torch.device("meta"):
        decoder = reference.ReferenceDecoder(config).to(dtype)
    decoder = decoder.to_empty(device=device).requires_grad_(requires_grad=False)
    reference.randomize_(decoder, _WEIGHT_SEED)
    return decoder


def _matrices(decoder: Any) -> list[torch.Tensor]:  # noqa: ANN401 - module loaded by path
    """Every weight one decode step multiplies by: each ``*_proj``, then the tied head."""
    projections = [p for name, p in decoder.named_parameters() if name.endswith("_proj.weight")]
    return [*projections, decoder.embed_tokens.weight]


def _multiply_weights(matrices: list[torch.Tensor], rows: dict[int, torch.Tensor]) -> None:
    for matrix in matrices:
        F.linear(rows[matrix.shape[1]], matrix)


def _weight_rows(widths: set[int], rows: int, dtype: torch.dtype) -> dict[int, torch.Tensor]:
    """Return the weights-only graph's operand for each weight width: ``[rows, width]``.

    ``rows`` is the step's stream count, so the graph multiplies as many rows as the step
    does and ``F.linear`` takes the kernel the step's multiplies use: the one-row kernel for
    one row, the few-row kernel for 2 to 32. One generator, seeded the same for every count.
    """
    generator = torch.Generator().manual_seed(_PROMPT_SEED + 1)
    return {w: torch.randn(rows, w, generator=generator).to(dtype) for w in widths}


def _weights_only_timing(rows: int) -> str:
    kernel = "the one-row kernel" if rows == 1 else "the few-row kernel"
    return (
        f"every weight matrix of the step multiplied by {rows} operand row(s) per width "
        f"([{rows}, width], one per stream), with plain F.linear ({kernel} for {rows} "
        "row(s)), captured in one graph; --steps replays, each timed alone with a "
        "synchronize after it"
    )


def _weights_only_record(
    rows: int,
    walls: "Sequence[float]",
    weight_bytes: int,
    matrices: int,
    delta: "StreamCounters",
) -> dict[str, object]:
    """Return the weights-only graph's figures: what it multiplied and its replays' times."""
    weight_ms = statistics.median(walls) * 1e3
    return {
        "rows": rows,
        "timing": _weights_only_timing(rows),
        "ms_median": weight_ms,
        "wall_ms": [w * 1e3 for w in walls],
        "bytes": weight_bytes,
        "gb_per_s": weight_bytes / (weight_ms / 1e3) / 1e9,
        "matrices": matrices,
        "launches_per_replay": delta.graph_launches / delta.graph_replays,
        **_usb_per(delta, len(walls), "replay"),
    }


def _time_replays(
    context: MemoryContext, graph: torch.accelerator.Graph, count: int
) -> tuple[list[float], "StreamCounters"]:
    walls: list[float] = []
    before = context.stream_counters()
    for _ in range(count):
        started = time.perf_counter()
        graph.replay()
        context.synchronize()
        walls.append(time.perf_counter() - started)
    return walls, context.stream_counters().diff(before)


def _records(context: MemoryContext) -> "tuple[LaunchRecord, ...]":
    trace = context.stream_trace()
    return () if trace is None else trace.records()


def _gpu_ms(record: "LaunchRecord") -> float | None:
    if record.gpu_start_ticks is None or record.gpu_end_ticks is None:
        return None
    return (record.gpu_end_ticks - record.gpu_start_ticks) / GPU_CLOCK_TICKS_PER_MICROSECOND / 1e3


def _replay_gpu_ms(records: "tuple[LaunchRecord, ...]") -> list[float]:
    times = [_gpu_ms(r) for r in records if r.label == _REPLAY_LABEL]
    return [t for t in times if t is not None]


def _gpu_ms_by_label(records: "tuple[LaunchRecord, ...]") -> dict[str, dict[str, float]]:
    launches: collections.Counter[str] = collections.Counter()
    gpu_ms: dict[str, float] = collections.defaultdict(float)
    for record in records:
        launches[record.label] += 1
        gpu_ms[record.label] += _gpu_ms(record) or 0.0
    ordered = sorted(gpu_ms.items(), key=lambda item: item[1], reverse=True)
    return {label: {"launches": launches[label], "gpu_ms": round(ms, 4)} for label, ms in ordered}


def _usb_per(delta: "StreamCounters", count: int, unit: str) -> dict[str, float]:
    """USB transfers and their seconds over ``count`` replays, named per ``unit``."""
    return {
        f"usb_reads_per_{unit}": delta.usb_reads / count,
        f"usb_writes_per_{unit}": delta.usb_writes / count,
        f"usb_read_seconds_per_{unit}": delta.usb_read_seconds / count,
        f"usb_write_seconds_per_{unit}": delta.usb_write_seconds / count,
    }


def _cpu_check(
    config: Any,  # noqa: ANN401 - module loaded by path
    dtype: torch.dtype,
    prompt: torch.Tensor,
    device_tokens: torch.Tensor,
    device_first_logits: torch.Tensor,
) -> dict[str, object]:
    decoder = _random_decoder(config, dtype, "cpu")
    state = decoder.new_state()
    decoder.load_prompt(state, prompt)
    first_logits = decoder.step(state).float()
    for _ in range(len(device_tokens) - 1):
        decoder.step(state)
    tokens = state.outputs[: len(device_tokens)]
    agree = torch.equal(tokens, device_tokens)
    difference = (device_first_logits - first_logits).abs().max().item()
    print(f"check: tokens agree with CPU {agree}, first-step max |logit diff| {difference:.4g}")
    return {
        "tokens_agree": agree,
        "first_mismatch": None if agree else int((tokens != device_tokens).nonzero()[0, 0]),
        "first_step_max_abs_logit_difference": difference,
    }


def parse_arguments(argv: "Sequence[str]") -> argparse.Namespace:
    defaults = reference.DecoderConfig()
    parser = argparse.ArgumentParser(
        description=(
            "Time one decode engine's one-token step on the Chestnut device, beside a "
            "captured graph of only the decoder's weight multiplies, with random weights."
        )
    )
    parser.add_argument("--layers", type=int, default=defaults.layers)
    parser.add_argument("--hidden", type=int, default=defaults.hidden)
    parser.add_argument("--intermediate", type=int, default=defaults.intermediate)
    parser.add_argument("--heads", type=int, default=defaults.heads)
    parser.add_argument("--kv-heads", type=int, default=defaults.kv_heads)
    parser.add_argument("--vocab", type=int, default=defaults.vocab)
    parser.add_argument("--slots", type=int, default=defaults.slots)
    parser.add_argument("--dtype", choices=sorted(_DTYPES), default="bfloat16")
    parser.add_argument(
        "--engine",
        choices=("reference", "fused"),
        default="reference",
        help="reference: the reference decoder's step, captured; fused: engine.DecodeEngine",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=50,
        help="--engine reference: timed replays of the captured step; --engine fused: steps "
        f"in each of the {_FUSED_TRIALS} timed decodes, and replays of the step timed alone "
        "from the prompt and after the end token; both: timed replays of the weights-only graph",
    )
    parser.add_argument(
        "--read-every",
        type=int,
        default=engine_module.READ_EVERY,
        help=(
            "--engine fused: decode steps between host reads of every stream's state; the "
            "new tokens are read once, at the end of each decode"
        ),
    )
    parser.add_argument(
        "--prompt",
        type=int,
        default=200,
        help="prompt tokens before decoding: the timed steps write cache positions "
        "prompt - 1 to prompt + steps - 2",
    )
    parser.add_argument(
        "--streams",
        type=int,
        default=1,
        help=f"--engine fused: streams decoded side by side, 1 to {_MAX_STREAMS}, each from "
        "the same prompt; a step then delivers one token per stream",
    )
    parser.add_argument(
        "--trace",
        action="store_true",
        help="record GPU time per replay and per kernel label (wall times then include "
        "reading the timestamps back after every replay)",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="--engine reference: rerun the prompt and steps on CPU and compare",
    )
    parser.add_argument("--output", type=Path, required=True, help="JSON record to write")
    args = parser.parse_args(argv)
    if args.steps < 1 or args.prompt < 1 or args.read_every < 1:
        parser.error("--steps, --prompt and --read-every must be at least 1")
    if not 1 <= args.streams <= _MAX_STREAMS:
        parser.error(f"--streams must be in [1, {_MAX_STREAMS}]")
    if args.engine == "reference" and args.streams != 1:
        parser.error("--engine reference decodes one stream: --streams 1")
    if args.engine == "fused" and args.dtype != "bfloat16":
        parser.error("--engine fused runs bfloat16 only")
    if args.engine == "fused" and args.check:
        parser.error(
            "--engine fused takes no --check: --check compares against a BF16 CPU step, and "
            "the fused step keeps FP32 between kernels, so tokens can differ at near ties; "
            "the fused engine is checked against the reference decoder in "
            "tests/e2e/hardware/test_qwen3_engine.py"
        )
    if args.prompt - 1 + args.steps > args.slots:
        parser.error(f"--prompt {args.prompt} and --steps {args.steps} need more than --slots")
    return args


@dataclass(frozen=True, slots=True)
class _AfterEnd:
    """The fused step replayed alone, from a loaded prompt and with the done flag set."""

    normal_walls: tuple[float, ...]  # seconds per replay, each with a synchronize after it
    after_end_walls: tuple[float, ...]
    normal_gpu_ms: tuple[float, ...]  # per replay, with --trace
    after_end_gpu_ms: tuple[float, ...]
    after_end_delta: StreamCounters
    eager_records: tuple[LaunchRecord, ...]  # one step launched eagerly after the end, --trace


@dataclass(frozen=True, slots=True)
class _StepRun:
    """One engine's timed decode steps on the random decoder."""

    walls: tuple[float, ...]  # seconds per step: per replay, or per step of a whole decode
    delta: StreamCounters  # over the timed steps only
    timed_steps: int  # replays: a step of every stream at once
    gpu_ms: tuple[float, ...]  # per replay, with --trace
    eager_records: tuple[LaunchRecord, ...]  # one step launched eagerly, with --trace
    tokens: torch.Tensor  # int64, the tokens of the last timed decode
    first_logits: torch.Tensor  # FP32, the first step's logits
    timing: str
    after_end: _AfterEnd | None = None  # --engine fused only


def _reference_step(
    context: MemoryContext,
    decoder: Any,  # noqa: ANN401 - reference.ReferenceDecoder, loaded by path
    prompt: torch.Tensor,
    steps: int,
) -> _StepRun:
    state = decoder.new_state()
    # One eager step compiles every kernel; with --trace it also gives GPU time per label.
    decoder.load_prompt(state, prompt)
    context.synchronize()
    eager_from = len(_records(context))
    first_logits = decoder.step(state).float().cpu()
    context.synchronize()
    eager_records = _records(context)[eager_from:]

    step_graph = torch.accelerator.Graph()
    with step_graph:
        decoder.step(state)
    decoder.load_prompt(state, prompt)
    context.synchronize()
    replay_from = len(_records(context))
    walls, delta = _time_replays(context, step_graph, steps)
    gpu_ms = _replay_gpu_ms(_records(context)[replay_from:])
    tokens = state.outputs[:steps].cpu()
    step_graph.reset()
    return _StepRun(
        walls=tuple(walls),
        delta=delta,
        timed_steps=steps,
        gpu_ms=tuple(gpu_ms),
        eager_records=eager_records,
        tokens=tokens,
        first_logits=first_logits,
        timing="each replay of the captured step timed alone, with a synchronize after it",
    )


def _load_every_stream(
    engine: Any,  # noqa: ANN401 - engine.DecodeEngine, loaded by path
    prompt: tuple[list[torch.Tensor], list[torch.Tensor], int, int],
) -> None:
    for stream in range(engine.streams):
        engine.load_prompt(stream, *prompt)


def _after_end(
    context: MemoryContext,
    engine: Any,  # noqa: ANN401 - engine.DecodeEngine, loaded by path
    prompt: tuple[list[torch.Tensor], list[torch.Tensor], int, int],
    steps: int,
) -> _AfterEnd:
    """Time the engine's launches captured again, replayed with the done flag clear and set.

    A graph of its own, so each replay can be timed alone, and every stream's flag set by
    hand, so every replay is a step after the end whatever the random weights pick.
    """
    graph = torch.accelerator.Graph()
    with graph:
        for spec in engine.launches:
            context.run_amd_custom_kernel(spec)
    runs = {}
    for done in (0, 1):
        _load_every_stream(engine, prompt)
        engine.buffers.state[:, _DONE].fill_(done)
        context.synchronize()
        replay_from = len(_records(context))
        walls, delta = _time_replays(context, graph, steps)
        runs[done] = (walls, _replay_gpu_ms(_records(context)[replay_from:]), delta)
    eager_from = len(_records(context))
    for spec in engine.launches:
        context.run_amd_custom_kernel(spec)
    context.synchronize()
    eager_records = _records(context)[eager_from:]
    graph.reset()
    return _AfterEnd(
        normal_walls=tuple(runs[0][0]),
        after_end_walls=tuple(runs[1][0]),
        normal_gpu_ms=tuple(runs[0][1]),
        after_end_gpu_ms=tuple(runs[1][1]),
        after_end_delta=runs[1][2],
        eager_records=eager_records,
    )


def _fused_step(  # noqa: PLR0913 - the device, the model, the prompt and the sizes
    context: MemoryContext,
    decoder: Any,  # noqa: ANN401 - reference.ReferenceDecoder, loaded by path
    prompt: torch.Tensor,
    steps: int,
    *,
    read_every: int,
    streams: int,
) -> _StepRun:
    # The reference decoder's eager prefill gives the prompt's cache; the engine decodes on,
    # every stream from the same prompt.
    state = decoder.new_state()
    decoder.load_prompt(state, prompt)
    prefix = len(prompt) - 1
    keys = [cache[:prefix] for cache in state.keys]
    values = [cache[:prefix] for cache in state.values]
    first_token = int(prompt[-1])
    weights = engine_module.DecoderWeights.from_reference(decoder)
    engine = engine_module.DecodeEngine(weights, decoder.config, steps, streams=streams)

    # A graph replay is one trace record, so GPU time per kernel label comes from the same
    # launches run once eagerly. That step's logits are the first step's.
    _load_every_stream(engine, (keys, values, first_token, prefix))
    context.synchronize()
    eager_from = len(_records(context))
    for spec in engine.launches:
        context.run_amd_custom_kernel(spec)
    context.synchronize()
    eager_records = _records(context)[eager_from:]
    first_logits = engine.buffers.logits[0].float().cpu()

    walls: list[float] = []
    deltas: list[StreamCounters] = []
    replay_from = len(_records(context))
    tokens: list[int] = []
    for _ in range(_FUSED_TRIALS):
        _load_every_stream(engine, (keys, values, first_token, prefix))
        context.synchronize()
        before = context.stream_counters()
        started = time.perf_counter()
        tokens = list(engine.decode(steps, read_every=read_every)[0])
        walls.append((time.perf_counter() - started) / steps)
        deltas.append(context.stream_counters().diff(before))
    gpu_ms = _replay_gpu_ms(_records(context)[replay_from:])
    after_end = _after_end(context, engine, (keys, values, first_token, prefix), steps)
    del engine, weights, state, keys, values
    return _StepRun(
        walls=tuple(walls),
        delta=_total(deltas),
        timed_steps=steps * _FUSED_TRIALS,
        gpu_ms=tuple(gpu_ms),
        eager_records=eager_records,
        tokens=torch.tensor(tokens, dtype=torch.long),
        first_logits=first_logits,
        timing=(
            f"{_FUSED_TRIALS} decodes of --steps steps of {streams} stream(s), each timed "
            f"whole and divided by --steps; the host reads every stream's state every "
            f"{read_every} replays and the new tokens once at the end"
        ),
        after_end=after_end,
    )


def _after_end_record(after_end: _AfterEnd | None, args: argparse.Namespace) -> dict[str, object]:
    """Return the fused engine's read interval and its step after the end token, if any."""
    if after_end is None:
        return {}
    normal_ms = statistics.median(after_end.normal_walls) * 1e3
    after_end_ms = statistics.median(after_end.after_end_walls) * 1e3
    delta = after_end.after_end_delta
    print(f"one replay timed alone: {normal_ms:.2f} ms, after the end token {after_end_ms:.2f} ms")
    after = {
        "timing": (
            "the fused step's launches captured again and replayed --steps times, each "
            "replay timed alone with a synchronize after it: from the loaded prompt "
            "(normal), and from the same state with the done flag set (after_end)"
        ),
        "normal_ms_median": normal_ms,
        "after_end_ms_median": after_end_ms,
        "normal_wall_ms": [w * 1e3 for w in after_end.normal_walls],
        "after_end_wall_ms": [w * 1e3 for w in after_end.after_end_walls],
        "launches_per_replay": delta.graph_launches / delta.graph_replays,
        **_usb_per(delta, args.steps, "replay"),
    }
    return {"read_every": args.read_every, "after_end": after}


def _after_end_gpu(after_end: _AfterEnd | None) -> dict[str, object]:
    if after_end is None:
        return {}
    normal_ms = statistics.median(after_end.normal_gpu_ms)
    after_end_ms = statistics.median(after_end.after_end_gpu_ms)
    print(f"GPU: one replay alone {normal_ms:.3f} ms, after the end token {after_end_ms:.3f} ms")
    return {
        "normal_step_alone_ms_median": normal_ms,
        "after_end_step_ms_median": after_end_ms,
        "after_end_step_ms": list(after_end.after_end_gpu_ms),
        "after_end_eager_step_by_label": _gpu_ms_by_label(after_end.eager_records),
    }


def _step_record(run: _StepRun, streams: int) -> dict[str, object]:
    """Return the step's figures, per step (one replay serves every stream).

    The wall time is also given per token: each step delivers one token per stream.
    """
    step_ms = statistics.median(run.walls) * 1e3
    return {
        "timing": run.timing,
        "ms_per_step_median": step_ms,
        "ms_per_token_median": step_ms / streams,
        "wall_ms": [w * 1e3 for w in run.walls],
        "launches_per_step": run.delta.graph_launches / run.delta.graph_replays,
        **_usb_per(run.delta, run.timed_steps, "step"),
    }


def _total(deltas: list[StreamCounters]) -> StreamCounters:
    total = StreamCounters()
    for name in _COUNTED:
        setattr(total, name, sum(getattr(delta, name) for delta in deltas))
    return total


def main() -> int:
    args = parse_arguments(sys.argv[1:])
    dtype = _DTYPES[args.dtype]
    config = reference.DecoderConfig(
        layers=args.layers,
        hidden=args.hidden,
        intermediate=args.intermediate,
        heads=args.heads,
        kv_heads=args.kv_heads,
        vocab=args.vocab,
        slots=args.slots,
    )
    prompt_generator = torch.Generator().manual_seed(_PROMPT_SEED)
    prompt = torch.randint(0, config.vocab, (args.prompt,), generator=prompt_generator)
    widths = {config.hidden, config.heads * config.head_dim, config.intermediate}
    host_rows = _weight_rows(widths, args.streams, dtype)
    options = dataclasses.replace(StreamOptions.from_environment(), trace=args.trace)
    with MemoryContext.open(stream_options=options) as context, torch.inference_mode():
        telemetry_before = context.read_telemetry().to_dict()
        register_device(context)
        started = time.perf_counter()
        decoder = _random_decoder(config, dtype, "chestnut")
        context.synchronize()
        print(f"weights on the device in {time.perf_counter() - started:.1f} s")
        if args.engine == "fused":
            run = _fused_step(
                context,
                decoder,
                prompt,
                args.steps,
                read_every=args.read_every,
                streams=args.streams,
            )
        else:
            run = _reference_step(context, decoder, prompt, args.steps)

        matrices = _matrices(decoder)
        rows = {width: row.to("chestnut") for width, row in host_rows.items()}
        _multiply_weights(matrices, rows)
        weights_graph = torch.accelerator.Graph()
        with weights_graph:
            _multiply_weights(matrices, rows)
        context.synchronize()
        replay_from = len(_records(context))
        weight_walls, weight_delta = _time_replays(context, weights_graph, args.steps)
        weight_gpu_ms = _replay_gpu_ms(_records(context)[replay_from:])
        weight_bytes = sum(m.numel() * m.element_size() for m in matrices)
        matrix_count = len(matrices)
        telemetry_after = context.read_telemetry().to_dict()
        weights_graph.reset()
        del decoder, matrices, rows

    step_ms = statistics.median(run.walls) * 1e3
    weight_ms = statistics.median(weight_walls) * 1e3
    record: dict[str, object] = {
        "benchmark": "decoder_step",
        "engine": args.engine,
        "config": dataclasses.asdict(config),
        "dtype": args.dtype,
        "prompt_tokens": args.prompt,
        "positions": [args.prompt - 1, args.prompt + args.steps - 2],
        "streams": args.streams,
        "steps": args.steps,
        "trace": args.trace,
        "weight_seed": _WEIGHT_SEED,
        "prompt_seed": _PROMPT_SEED,
        "step": _step_record(run, args.streams),
        "weights_only": _weights_only_record(
            args.streams, weight_walls, weight_bytes, matrix_count, weight_delta
        ),
        **_after_end_record(run.after_end, args),
        "tokens": run.tokens.tolist(),
        "tokens_rule": TOKENS_RULE,
        "telemetry_before": benchmark_records.without_serials(telemetry_before),
        "telemetry_after": benchmark_records.without_serials(telemetry_after),
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            **{name: version(name) for name in _PACKAGES},
        },
    }
    print(
        f"step: {step_ms:.2f} ms per step of {args.streams} stream(s), "
        f"{step_ms / args.streams:.2f} ms per token (wall, median of {len(run.walls)}), "
        f"{run.delta.graph_launches / run.delta.graph_replays:.0f} launches per step; "
        f"cache positions {args.prompt - 1} to "
        f"{args.prompt + args.steps - 2}"
    )
    print(
        f"weights only, {args.streams} row(s): {weight_ms:.2f} ms, {weight_bytes / 1e9:.3f} GB, "
        f"{weight_bytes / (weight_ms / 1e3) / 1e9:.1f} GB/s"
    )
    if args.trace:
        record["gpu"] = {
            "step_ms_median": statistics.median(run.gpu_ms),
            "step_ms": list(run.gpu_ms),
            "weights_only_ms_median": statistics.median(weight_gpu_ms),
            "weights_only_ms": weight_gpu_ms,
            "weights_only_gb_per_s": weight_bytes / statistics.median(weight_gpu_ms) / 1e6,
            "eager_step_by_label": _gpu_ms_by_label(run.eager_records),
            **_after_end_gpu(run.after_end),
        }
        print(
            f"GPU: step {statistics.median(run.gpu_ms):.2f} ms, "
            f"weights only {statistics.median(weight_gpu_ms):.2f} ms"
        )
    if args.check:
        record["check"] = _cpu_check(config, dtype, prompt, run.tokens, run.first_logits)
    args.output.write_text(json.dumps(record, indent=2, default=str) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
