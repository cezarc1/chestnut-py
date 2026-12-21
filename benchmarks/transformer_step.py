import argparse
import dataclasses
import importlib.util
import json
import statistics
import sys
import time
from copy import deepcopy
from pathlib import Path
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F  # noqa: N812 - PyTorch convention

from chestnut_py import register_device
from chestnut_runtime import MemoryContext, StreamOptions

if TYPE_CHECKING:
    from collections.abc import Callable
    from types import ModuleType

_ROOT = Path(__file__).resolve().parents[1]
_MODEL_FILE = _ROOT / "tests/e2e/hardware/test_transformer_training.py"
_RTOL = 1e-4
_ATOL = 1e-5


def _load_model_module() -> "ModuleType":
    spec = importlib.util.spec_from_file_location("_transformer_model", _MODEL_FILE)
    if spec is None or spec.loader is None:
        msg = f"cannot load {_MODEL_FILE}"
        raise RuntimeError(msg)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _step(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    tokens: torch.Tensor,
    targets: torch.Tensor,
    forward: "Callable[[torch.nn.Module, torch.Tensor], torch.Tensor]",
) -> torch.Tensor:
    loss = F.cross_entropy(forward(model, tokens).flatten(0, 1), targets.flatten())
    loss.backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return loss.detach()


def _capture(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    tokens: torch.Tensor,
    targets: torch.Tensor,
    forward: "Callable[[torch.nn.Module, torch.Tensor], torch.Tensor]",
) -> tuple[torch.accelerator.Graph, torch.Tensor]:
    graph = torch.accelerator.Graph()
    with graph:
        static_loss = _step(model, optimizer, tokens, targets, forward)
    return graph, static_loss


def _replay(
    graph: torch.accelerator.Graph,
    static_loss: torch.Tensor,
    static_inputs: tuple[torch.Tensor, ...],
    inputs: tuple[torch.Tensor, ...],
) -> float:
    for static, value in zip(static_inputs, inputs, strict=True):
        static.copy_(value)
    graph.replay()
    return float(static_loss.item())


def _write_record(
    label: str,
    *,
    mode: str,
    walls: list[float],
    steps: list[dict[str, object]],
    telemetry: tuple[dict[str, object], dict[str, object]],
) -> None:
    median = statistics.median(walls)
    print(f"{label}: {mode} warm median {median * 1e3:.2f} ms over {len(walls)} steps")
    output = _ROOT / f"artifacts/v0.1/stream-benchmark-{label}.json"
    record = {
        "label": label,
        "mode": mode,
        "warm_median_s": median,
        "torch": torch.__version__,
        "telemetry_before": telemetry[0],
        "telemetry_after": telemetry[1],
        "steps": steps,
    }
    output.write_text(json.dumps(record, indent=2, default=str) + "\n")


def main() -> int:  # noqa: PLR0915 - single benchmark loop with CPU check, counters, graph, trace
    parser = argparse.ArgumentParser(
        description=(
            "Time warm tiny-transformer AdamW steps on the Chestnut device, with stream counters."
        )
    )
    parser.add_argument("--label", required=True)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--trace", type=Path, help="write a Chrome/Perfetto trace here")
    parser.add_argument(
        "--graph",
        action="store_true",
        help="after warmup, capture one step with torch.accelerator.Graph and time replays "
        "(each copies the inputs in, replays, and reads the loss)",
    )
    args = parser.parse_args()
    if args.graph and args.warmup < 1:
        parser.error("--graph needs at least one eager warmup step to create optimizer state")

    module = _load_model_module()
    block, forward = module._block, module._forward  # noqa: SLF001 - shared test model
    torch.manual_seed(20261102)
    cpu_model = block()
    generator = torch.Generator().manual_seed(20261102)
    tokens = torch.randint(0, 32, (2, 8), generator=generator)
    targets = torch.randint(0, 32, (2, 8), generator=generator)
    cpu_optimizer = torch.optim.AdamW(cpu_model.parameters(), lr=1e-2)

    walls: list[float] = []
    steps: list[dict[str, object]] = []
    options = StreamOptions.from_environment()
    if args.trace is not None:
        options = dataclasses.replace(options, trace=True)
    with MemoryContext.open(stream_options=options) as context:
        # Link, power and temperature on either side of the run, outside the timed steps.
        telemetry_before = context.read_telemetry().to_dict()
        register_device(context)
        model = deepcopy(cpu_model).to("chestnut")
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2, capturable=args.graph)
        device_tokens, device_targets = tokens.to("chestnut"), targets.to("chestnut")
        graph = static_loss = None
        for index in range(args.warmup + args.steps):
            if args.graph and index == args.warmup:
                graph, static_loss = _capture(
                    model, optimizer, device_tokens, device_targets, forward
                )
            expected = _step(cpu_model, cpu_optimizer, tokens, targets, forward).item()
            before = context.stream_counters()
            started = time.perf_counter()
            if graph is not None and static_loss is not None:
                loss = _replay(
                    graph, static_loss, (device_tokens, device_targets), (tokens, targets)
                )
            else:
                loss = _step(model, optimizer, device_tokens, device_targets, forward).item()
            wall = time.perf_counter() - started
            delta = context.stream_counters().diff(before)
            if abs(loss - expected) > _ATOL + _RTOL * abs(expected):
                msg = f"step {index}: device loss {loss} differs from CPU {expected}"
                raise AssertionError(msg)
            record = {"step": index, "wall_s": wall, "loss": loss, **dataclasses.asdict(delta)}
            steps.append(record)
            if index >= args.warmup:
                walls.append(wall)
            launches = delta.launches + delta.graph_launches
            print(
                f"step {index}: {wall * 1e3:.2f} ms loss {loss:.4f} launches {launches} "
                f"usb w/r {delta.usb_writes}/{delta.usb_reads} "
                f"in {delta.usb_write_seconds * 1e3:.1f}/{delta.usb_read_seconds * 1e3:.1f} ms "
                f"flushes {delta.host_flushes} "
                f"syncs {dict(delta.sync_waits)}"
            )
        telemetry_after = context.read_telemetry().to_dict()
        if graph is not None:
            graph.reset()
        del model, optimizer, device_tokens, device_targets, static_loss
        trace = context.stream_trace()
        if args.trace is not None and trace is not None:
            context.synchronize()
            trace.to_chrome_trace(args.trace)
            print(f"trace: {len(trace.records())} launches -> {args.trace}")

    _write_record(
        args.label,
        mode="graph" if args.graph else "eager",
        walls=walls,
        steps=steps,
        telemetry=(telemetry_before, telemetry_after),
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
