import argparse
import collections
import dataclasses
import importlib.util
import json
import re
import statistics
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F  # noqa: N812 - PyTorch convention

if TYPE_CHECKING:
    from collections.abc import Callable
    from types import ModuleType

    from chestnut_runtime import MemoryContext
    from chestnut_runtime.stream_trace import LaunchRecord

_ROOT = Path(__file__).resolve().parents[1]
_OUT = _ROOT / "artifacts/programming-models"
_ABC_SIZE = 1 << 20
_BLOCK_SHAPE = (4, 256, 384)
_HIDDEN = 1536
_RTOL = 1e-4
_ATOL = 1e-5
# Parallel compensated FP32 reductions match FP64 within 1e-6 relative error,
# matching CPU's pairwise accuracy even on the 393,216-element scalar loss.
_SCALAR_RTOL = 1e-5
_WARMUP = 2
_STEPS = 5


def _abc_inputs() -> tuple[torch.Tensor, ...]:
    generator = torch.Generator().manual_seed(1)
    return tuple(torch.randn(_ABC_SIZE, generator=generator) for _ in range(3))


def _abc(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    return a * b + c


def _block_inputs() -> tuple[torch.Tensor, ...]:
    generator = torch.Generator().manual_seed(2)
    width = _BLOCK_SHAPE[-1]
    x = torch.randn(_BLOCK_SHAPE, generator=generator)
    ln = 1.0 + 0.1 * torch.randn(width, generator=generator)
    fc = 0.02 * torch.randn(_HIDDEN, width, generator=generator)
    proj = 0.02 * torch.randn(width, _HIDDEN, generator=generator)
    return x, ln, fc, proj


def _block_loss(
    x: torch.Tensor, ln: torch.Tensor, fc: torch.Tensor, proj: torch.Tensor
) -> torch.Tensor:
    h = F.layer_norm(x, (x.shape[-1],), ln, None, 1e-5)
    y = x + F.linear(F.gelu(F.linear(h, fc)), proj)
    return y.square().mean()


def _block_grads(
    x: torch.Tensor, ln: torch.Tensor, fc: torch.Tensor, proj: torch.Tensor
) -> tuple[torch.Tensor, ...]:
    loss = _block_loss(x, ln, fc, proj)
    return (loss.detach(), *torch.autograd.grad(loss, (ln, fc, proj)))


def _close(actual: torch.Tensor, expected: torch.Tensor, what: str) -> None:
    rtol = _SCALAR_RTOL if expected.dim() == 0 else _RTOL
    torch.testing.assert_close(
        actual.cpu(), expected, rtol=rtol, atol=_ATOL, msg=lambda m: f"{what}: {m}"
    )


@dataclasses.dataclass
class _Workload:
    name: str
    inputs: "Callable[[], tuple[torch.Tensor, ...]]"
    run: "Callable[..., Any]"
    grad_inputs: tuple[int, ...] = ()


_WORKLOADS = (
    _Workload("abc", _abc_inputs, _abc),
    _Workload("block", _block_inputs, _block_grads, grad_inputs=(1, 2, 3)),
)


def _as_tuple(value: torch.Tensor | tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
    return (value,) if isinstance(value, torch.Tensor) else value


def _with_grad(tensors: tuple[torch.Tensor, ...], workload: _Workload) -> tuple[torch.Tensor, ...]:
    return tuple(t.requires_grad_(i in workload.grad_inputs) for i, t in enumerate(tensors))


def _check(
    outputs: tuple[torch.Tensor, ...], expected: tuple[torch.Tensor, ...], what: str
) -> None:
    for out, ref in zip(outputs, expected, strict=True):
        _close(out, ref, what)


def _records(context: "MemoryContext") -> "tuple[LaunchRecord, ...]":
    trace = context.stream_trace()
    return () if trace is None else trace.records()


def _kernel_times(
    records: "tuple[LaunchRecord, ...]",
) -> tuple[dict[str, int], dict[str, float]]:
    from chestnut_runtime.amd_wmma import GPU_CLOCK_TICKS_PER_MICROSECOND  # noqa: PLC0415

    counts: collections.Counter[str] = collections.Counter()
    gpu_us: dict[str, float] = collections.defaultdict(float)
    for record in records:
        counts[record.kernel] += 1
        if record.gpu_start_ticks is not None and record.gpu_end_ticks is not None:
            ticks = record.gpu_end_ticks - record.gpu_start_ticks
            gpu_us[record.kernel] += ticks / GPU_CLOCK_TICKS_PER_MICROSECOND
    sorted_gpu_us = sorted(gpu_us.items(), key=lambda item: item[1], reverse=True)
    return dict(counts.most_common()), {k: round(v, 1) for k, v in sorted_gpu_us}


def _measure(  # noqa: PLR0913 - workload, data,expected, and mode/trace switches
    context: "MemoryContext",
    workload: _Workload,
    inputs: tuple[torch.Tensor, ...],
    expected: tuple[torch.Tensor, ...],
    *,
    graphed: bool,
    trace: bool,
) -> dict[str, Any]:
    mode = "graph" if graphed else "eager"
    graph = None
    static: tuple[torch.Tensor, ...] = ()
    if graphed:
        workload.run(*inputs)  # compile the kernel images before capture
        graph = torch.accelerator.Graph()
        with graph:
            static = _as_tuple(workload.run(*inputs))
    walls: list[float] = []
    launches: list[int] = []
    traced = (0, 0)
    for index in range(_WARMUP + _STEPS):
        first = len(_records(context))
        before = context.stream_counters()
        started = time.perf_counter()
        if graph is not None:
            graph.replay()
            outputs = static
        else:
            outputs = _as_tuple(workload.run(*inputs))
        context.synchronize()
        wall = time.perf_counter() - started
        delta = context.stream_counters().diff(before)
        _check(outputs, expected, f"{workload.name} {mode} step {index}")
        if index >= _WARMUP:
            walls.append(wall)
            launches.append(delta.launches + delta.graph_launches)
        if index == _WARMUP:
            traced = (first, len(_records(context)))
    if graph is not None:
        graph.reset()
    row: dict[str, Any] = {
        "launches_per_run": launches,
        "warm_median_ms": statistics.median(walls) * 1e3,
    }
    if trace and not graphed:
        context.synchronize()  # GPU times are attached once the work completes
        row["kernels"], row["gpu_us_by_kernel"] = _kernel_times(
            _records(context)[traced[0] : traced[1]]
        )
    print(
        f"chestnut {workload.name} {mode}: launches {launches[-1]}, "
        f"median {row['warm_median_ms']:.2f} ms"
    )
    return row


def _chestnut(*, trace: bool) -> dict[str, Any]:
    from chestnut_py import register_device  # noqa: PLC0415 - needs the device
    from chestnut_runtime import MemoryContext, StreamOptions  # noqa: PLC0415

    options = dataclasses.replace(StreamOptions.from_environment(), trace=trace)
    results: dict[str, Any] = {}
    with MemoryContext.open(stream_options=options) as context:
        register_device(context)
        for workload in _WORKLOADS:
            cpu_inputs = workload.inputs()
            expected = _as_tuple(workload.run(*_with_grad(cpu_inputs, workload)))
            inputs = _with_grad(tuple(t.detach().to("chestnut") for t in cpu_inputs), workload)
            results[workload.name] = {
                mode: _measure(
                    context, workload, inputs, expected, graphed=mode == "graph", trace=trace
                )
                for mode in ("eager", "graph")
            }
            del inputs  # the context closes only once no device tensor is left
    return results


# Inductor's CPU wrapper calls each fused kernel as ``cpp_fused_<name>(...)`` and each
# library kernel as ``extern_kernels.<op>(...)``; aten fallbacks appear as ``torch.ops.aten``.
_FUSED_CALL = re.compile(r"^\s+(cpp_fused_\w+)\(", re.MULTILINE)
_EXTERN_CALL = re.compile(r"\b(extern_kernels\.\w+)\(")
_ATEN_CALL = re.compile(r"\b(torch\.ops\.aten\.\w+)(?:\.\w+)?\(")


def _count_calls(sources: list[str]) -> dict[str, Any]:
    fused = [m for code in sources for m in _FUSED_CALL.findall(code)]
    extern = [m for code in sources for m in _EXTERN_CALL.findall(code)]
    aten = [m for code in sources for m in _ATEN_CALL.findall(code)]
    return {
        "graphs": len(sources),
        "fused_kernel_calls": len(fused),
        "library_calls": dict(collections.Counter(extern + aten).most_common()),
        "total_calls": len(fused) + len(extern) + len(aten),
    }


def _load_nanogpt_step() -> "ModuleType":
    path = _ROOT / "benchmarks/nanogpt_step.py"
    spec = importlib.util.spec_from_file_location("_nanogpt_step", path)
    if spec is None or spec.loader is None:
        msg = f"cannot load {path}"
        raise RuntimeError(msg)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _inductor() -> dict[str, Any]:
    from torch._inductor.utils import run_and_get_code  # noqa: PLC0415 - private, CPU only

    torch._dynamo.reset()  # noqa: SLF001 - reset Dynamo cache before measurement
    results: dict[str, Any] = {}
    sources_by_name: dict[str, list[str]] = {}
    for workload in _WORKLOADS:
        inputs = tuple(
            t.requires_grad_(i in workload.grad_inputs) for i, t in enumerate(workload.inputs())
        )
        expected = _as_tuple(workload.run(*inputs))
        if workload.name == "block":
            # Dynamo cannot trace autograd.grad, so compile the forward; AOTAutograd
            # then compiles its backward, which runs on the first backward call.
            compiled_loss = torch.compile(_block_loss)

            def run(
                *args: torch.Tensor,
                loss_fn: "Callable[..., torch.Tensor]" = compiled_loss,
            ) -> tuple[torch.Tensor, ...]:
                loss = loss_fn(*args)
                return (loss.detach(), *torch.autograd.grad(loss, args[1:]))

        else:
            run = torch.compile(workload.run)
        outputs, sources = run_and_get_code(run, *inputs)
        for out, ref in zip(_as_tuple(outputs), expected, strict=True):
            _close(out, ref, f"inductor {workload.name}")
        results[workload.name] = _count_calls(sources)
        sources_by_name[workload.name] = sources
        print(f"inductor {workload.name}: {results[workload.name]}")

    step = _load_nanogpt_step()
    layers, heads, width, block, batch = step._SIZES["laptop"]  # noqa: SLF001
    gpt = step._load_model_module()  # noqa: SLF001
    torch.manual_seed(1337)
    model = gpt.GPT(
        gpt.GPTConfig(
            block_size=block,
            vocab_size=step._VOCAB,  # noqa: SLF001
            n_layer=layers,
            n_head=heads,
            n_embd=width,
            dropout=0.0,
            bias=False,
        )
    )
    optimizer = step._optimizer(model, capturable=False)  # noqa: SLF001
    batches = step._batches(2, batch, block)  # noqa: SLF001

    def update() -> None:
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

    def train_step(
        forward: "Callable[..., tuple[object, torch.Tensor]]",
        apply: "Callable[[], None]",
        x: torch.Tensor,
        y: torch.Tensor,
    ) -> None:
        _, loss = forward(x, y)
        loss.backward()
        apply()
        optimizer.zero_grad(set_to_none=True)

    # One eager step creates the optimizer state, so the compiled step below is the
    # steady-state step and compiles once; its generated code is the whole step's.
    train_step(model, update, *batches[0])
    _, sources = run_and_get_code(
        train_step, torch.compile(model), torch.compile(update), *batches[1]
    )
    results["nanogpt"] = _count_calls(sources)
    sources_by_name["nanogpt"] = sources
    print(f"inductor nanogpt: {results['nanogpt']}")
    _OUT.mkdir(parents=True, exist_ok=True)
    (_OUT / "inductor-abc-code.txt").write_text("\n\n".join(sources_by_name["abc"]))
    return results


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Count kernel launches for eager and compiled PyTorch workloads "
            "on Chestnut and Inductor."
        )
    )
    parser.add_argument("backend", choices=("chestnut", "inductor"))
    parser.add_argument("--trace", action="store_true", help="record each launch's kernel")
    args = parser.parse_args()
    if args.backend == "chestnut":
        results = _chestnut(trace=args.trace)
        label = "chestnut-trace" if args.trace else "chestnut"
    else:
        results = _inductor()
        label = "inductor"
    _OUT.mkdir(parents=True, exist_ok=True)
    record = {"backend": label, "torch": torch.__version__, "results": results}
    (_OUT / f"{label}.json").write_text(json.dumps(record, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
