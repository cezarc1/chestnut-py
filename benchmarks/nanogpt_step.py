# Benchmarks Andrej Karpathy's vendored nanoGPT model (examples/nanogpt/model.py, MIT).


import argparse
import dataclasses
import importlib.util
import json
import statistics
import sys
import time
from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import torch

from chestnut_py import register_device
from chestnut_runtime import MemoryContext, open_card_context

if TYPE_CHECKING:
    from contextlib import AbstractContextManager
    from types import ModuleType

_ROOT = Path(__file__).resolve().parents[1]
_MODEL_FILE = _ROOT / "examples/nanogpt/model.py"
_VOCAB = 65
_DECAY_MIN_DIM = 2
# Each size is layers, heads, width, context and batch.
_SIZES: dict[str, tuple[int, int, int, int, int]] = {
    "laptop": (4, 4, 128, 64, 12),
    "full": (6, 6, 384, 256, 64),
}
# Training drifts apart slowly in FP32; the per-step loss check allows for it.
_RTOL = 1e-3
_ATOL = 1e-4
# BF16 autocast keeps 8 significant bits, so the device and CPU roundings differ per step.
_BF16_RTOL = 2e-2


def _load_model_module() -> "ModuleType":
    spec = importlib.util.spec_from_file_location("_nanogpt_model", _MODEL_FILE)
    if spec is None or spec.loader is None:
        msg = f"cannot load {_MODEL_FILE}"
        raise RuntimeError(msg)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _optimizer(model: torch.nn.Module, *, capturable: bool) -> torch.optim.AdamW:
    params = [p for p in model.parameters() if p.requires_grad]
    groups = [
        {"params": [p for p in params if p.dim() >= _DECAY_MIN_DIM], "weight_decay": 0.1},
        {"params": [p for p in params if p.dim() < _DECAY_MIN_DIM], "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=1e-3, betas=(0.9, 0.99), capturable=capturable)


def _autocast(
    device_type: str, *, bfloat16: bool, cache_enabled: bool = True
) -> "AbstractContextManager[Any]":
    if not bfloat16:
        return nullcontext()
    return torch.autocast(device_type, dtype=torch.bfloat16, cache_enabled=cache_enabled)


def _step(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    x: torch.Tensor,
    y: torch.Tensor,
    autocast: "AbstractContextManager[Any] | None" = None,
) -> torch.Tensor:
    with autocast if autocast is not None else nullcontext():
        _, loss = model(x, y)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return cast("torch.Tensor", loss.detach())


def _batches(count: int, batch: int, context: int) -> list[tuple[torch.Tensor, torch.Tensor]]:
    generator = torch.Generator().manual_seed(1337)
    tokens = torch.randint(0, _VOCAB, (count, batch, context + 1), generator=generator)
    return [(row[:, :-1].contiguous(), row[:, 1:].contiguous()) for row in tokens]


def main() -> int:  # noqa: PLR0915 - single benchmark loop with CPU check, counters, and graph
    parser = argparse.ArgumentParser(
        description=(
            "Time warm nanoGPT training steps on the Chestnut device, eager or as a replayed graph."
        )
    )
    parser.add_argument("--label", required=True)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--graph", action="store_true", help="capture one step and replay it")
    parser.add_argument("--size", choices=sorted(_SIZES), default="laptop")
    parser.add_argument("--dtype", choices=["float32", "bfloat16"], default="float32")
    parser.add_argument(
        "--timeout",
        type=float,
        default=1.0,
        help=(
            "seconds to wait for queued GPU work; on the RTX 4090, a launch that runs longer "
            "leaves the context refusing every call until close and a fresh boot (about 23 s)"
        ),
    )
    parser.add_argument(
        "--no-pin",
        action="store_true",
        help="open with high_performance=False: leave the SMU clocks as they are",
    )
    args = parser.parse_args()
    if args.graph and args.warmup < 1:
        parser.error("--graph needs an eager warmup step to create optimizer state")

    bfloat16 = args.dtype == "bfloat16"
    rtol = _BF16_RTOL if bfloat16 else _RTOL
    module = _load_model_module()
    layers, heads, width, block, batch = _SIZES[args.size]
    torch.manual_seed(1337)
    config = module.GPTConfig(
        block_size=block,
        vocab_size=_VOCAB,
        n_layer=layers,
        n_head=heads,
        n_embd=width,
        dropout=0.0,
        bias=False,  # train.py's default
    )
    cpu_model = module.GPT(config)
    cpu_optimizer = _optimizer(cpu_model, capturable=False)
    batches = _batches(args.warmup + args.steps, batch, block)
    walls: list[float] = []
    cpu_walls: list[float] = []
    steps: list[dict[str, object]] = []
    worst = 0.0
    with open_card_context(timeout=args.timeout, high_performance=not args.no_pin) as context:
        # Clocks and stream counters are the AMD context's; the RTX 4090's has neither.
        amd = context if isinstance(context, MemoryContext) else None
        clocks = {} if amd is None else {e.clock.value: e.megahertz for e in amd.clock_frequencies}
        telemetry_before = context.read_telemetry().to_dict()
        register_device(context)
        model = deepcopy(cpu_model).to("chestnut")
        optimizer = _optimizer(model, capturable=args.graph)
        static_x = torch.empty((batch, block), dtype=torch.long, device="chestnut")
        static_y = torch.empty_like(static_x)
        graph = static_loss = None
        for index, (x, y) in enumerate(batches):
            if args.graph and index == args.warmup:
                graph = torch.accelerator.Graph()
                with graph:
                    static_loss = _step(
                        model,
                        optimizer,
                        static_x,
                        static_y,
                        _autocast("chestnut", bfloat16=bfloat16, cache_enabled=False),
                    )
            cpu_started = time.perf_counter()
            expected = _step(
                cpu_model, cpu_optimizer, x, y, _autocast("cpu", bfloat16=bfloat16)
            ).item()
            cpu_wall = time.perf_counter() - cpu_started
            # The AMD context and its counters before the step; None on the RTX 4090.
            before = None if amd is None else (amd, amd.stream_counters())
            started = time.perf_counter()
            static_x.copy_(x)
            static_y.copy_(y)
            if graph is not None and static_loss is not None:
                graph.replay()
                loss = float(static_loss.item())
            else:
                loss = _step(
                    model,
                    optimizer,
                    static_x,
                    static_y,
                    _autocast("chestnut", bfloat16=bfloat16, cache_enabled=not args.graph),
                ).item()
            wall = time.perf_counter() - started
            delta = None if before is None else before[0].stream_counters().diff(before[1])
            worst = max(worst, abs(loss - expected))
            if abs(loss - expected) > _ATOL + rtol * abs(expected):
                msg = f"step {index}: device loss {loss} differs from CPU {expected}"
                raise AssertionError(msg)
            steps.append(
                {
                    "step": index,
                    "wall_s": wall,
                    "cpu_wall_s": cpu_wall,
                    "loss": loss,
                    "cpu_loss": expected,
                    **({} if delta is None else dataclasses.asdict(delta)),
                }
            )
            if index >= args.warmup:
                walls.append(wall)
                cpu_walls.append(cpu_wall)
            counted = (
                ""
                if delta is None
                else (
                    f" launches {delta.launches + delta.graph_launches} usb w/r "
                    f"{delta.usb_writes}/{delta.usb_reads} in {delta.usb_write_seconds * 1e3:.1f}/"
                    f"{delta.usb_read_seconds * 1e3:.1f} ms"
                )
            )
            print(
                f"step {index}: {wall * 1e3:.2f} ms (cpu {cpu_wall * 1e3:.2f} ms) "
                f"loss {loss:.4f} (cpu {expected:.4f}){counted}"
            )
        telemetry_after = context.read_telemetry().to_dict()
        if graph is not None:
            graph.reset()
        del model, optimizer, static_x, static_y, static_loss

    median = statistics.median(walls)
    cpu_median = statistics.median(cpu_walls)
    mode = "graph" if args.graph else "eager"
    print(
        f"{args.label}: {args.size} {args.dtype} {mode} warm median {median * 1e3:.2f} ms "
        f"(cpu {cpu_median * 1e3:.2f} ms) over {len(walls)} steps, max |loss - cpu| {worst:.2e}"
    )
    record = {
        "label": args.label,
        "size": args.size,
        "config": {"n_layer": layers, "n_head": heads, "n_embd": width, "block_size": block},
        "batch": batch,
        "mode": mode,
        "dtype": args.dtype,
        "warm_median_s": median,
        "cpu_warm_median_s": cpu_median,
        "cpu_threads": torch.get_num_threads(),
        "timeout_s": args.timeout,
        "max_abs_loss_diff": worst,
        "torch": torch.__version__,
        "clocks": clocks,
        "telemetry_before": telemetry_before,
        "telemetry_after": telemetry_after,
        "steps": steps,
    }
    output = _ROOT / f"artifacts/v0.1/{args.label}.json"
    output.write_text(json.dumps(record, indent=2, default=str) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
