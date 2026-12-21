import contextlib
import hashlib
import json
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import chestnut_runtime.memory_context as memory_context_module
from chestnut_runtime import MemoryContext
from chestnut_runtime.amd_vector import (
    AmdConvSpec,
    AmdElementwiseDType,
    AmdElementwiseOperation,
    AmdMatmulSpec,
    AmdRandomSpec,
    _elementwise_global_threads,
    _elementwise_kernel_source,
    _validate_elementwise_arguments,
)
from chestnut_runtime.amd_vm import VIRTUAL_ADDRESS_BASE

if TYPE_CHECKING:
    from collections.abc import Callable

    import pytest

_GOLDEN = Path(__file__).parent / "golden" / "elementwise_operations.json"
_A = VIRTUAL_ADDRESS_BASE
_B = VIRTUAL_ADDRESS_BASE + 0x10_0000
_OUT = VIRTUAL_ADDRESS_BASE + 0x20_0000

_MATMUL = AmdMatmulSpec(2, 3, 4, 3, 1, 4, 1)
_MATMUL_STRIDED = AmdMatmulSpec(2, 3, 4, 5, 1, 1, 4)
_CONV = AmdConvSpec(1, 2, 3, 5, 5, 3, 3, 1, 1, 1, 1)
_POOL = AmdConvSpec(1, 2, 2, 4, 4, 2, 2, 2, 2, 0, 0)
_RANDOM = AmdRandomSpec(7, 11)
_SPECS: dict[str, object] = {
    "none": None,
    "matmul": _MATMUL,
    "matmul_strided": _MATMUL_STRIDED,
    "matmul_bad": AmdMatmulSpec(0, 1, 1, 1, 1, 1, 1),
    "conv": _CONV,
    "pool": _POOL,
    "conv_bad": AmdConvSpec(1, 1, 1, 2, 2, 3, 3, 1, 1, 0, 0),
    "random": _RANDOM,
    "random_bad": AmdRandomSpec(-1, 0),
    "tuple": (1, 2, 3),
}


_MESSAGES: dict[str, str] = {}


def _digest(text: str, length: int = 12) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:length]


def _outcome(call: "Callable[[], object]") -> object:
    try:
        value = call()
    except Exception as error:  # noqa: BLE001 - the snapshot records every failure mode
        message = str(error)
        _MESSAGES[_digest(message)] = message
        return f"{type(error).__name__}#{_digest(message)}"
    if isinstance(value, str):
        return {"sha256": _digest(value, 64)}
    return {"ok": value}


def _spec_kwargs(spec: object) -> dict[str, Any]:
    if isinstance(spec, AmdMatmulSpec):
        return {"matmul_spec": spec}
    if isinstance(spec, AmdConvSpec):
        return {"conv_spec": spec}
    if isinstance(spec, AmdRandomSpec):
        return {"random_spec": spec}
    if spec is None:
        return {}
    return {"matmul_spec": spec, "conv_spec": spec, "random_spec": spec}


def _counts(spec: object) -> tuple[int, ...]:
    natural = {16}
    if isinstance(spec, AmdMatmulSpec) and spec.m:
        natural |= {spec.output_element_count, spec.n}
    if isinstance(spec, AmdConvSpec) and spec.output_height > 0:
        natural.add(spec.output_element_count)
    return (0, *sorted(natural), max(natural) + 1)


def _layouts() -> dict[str, tuple[int, int | None, int]]:
    return {
        "disjoint": (_A, _B, _OUT),
        "b_none": (_A, None, _OUT),
        "out_eq_a": (_A, _B, _A),
        "out_eq_a_b_none": (_A, None, _A),
        "out_eq_b": (_A, _B, _B),
        "out_partial_a": (_A, _B, _A + 4),
        "out_partial_b": (_A, _B, _B + 4),
        "unaligned_a": (_A + 1, _B, _OUT),
        "out_outside_vm": (_A, _B, 0x1000),
    }


def _validate(
    operation: AmdElementwiseOperation,
    dtype: AmdElementwiseDType,
    spec: object,
    count: int,
    layout: tuple[int, int | None, int],
) -> object:
    a, b, out = layout
    return _outcome(
        lambda: _validate_elementwise_arguments(
            operation, a, b, out, count, dtype=dtype, **_spec_kwargs(spec)
        )
    )


def _validator_cases() -> dict[str, object]:
    layouts = _layouts()
    probes = {name: layouts[name] for name in ("disjoint", "b_none", "out_eq_a_b_none")}
    cases: dict[str, object] = {}
    for operation in AmdElementwiseOperation:
        for dtype in AmdElementwiseDType:
            for spec_name, spec in _SPECS.items():
                grid = {
                    (count, name): _validate(operation, dtype, spec, count, layout)
                    for count in _counts(spec)
                    for name, layout in probes.items()
                }
                if any(isinstance(outcome, dict) for outcome in grid.values()):
                    grid |= {
                        (count, name): _validate(operation, dtype, spec, count, layout)
                        for count in _counts(spec)
                        for name, layout in layouts.items()
                    }
                for (count, name), outcome in grid.items():
                    cases[f"{operation}|{dtype}|{spec_name}|{count}|{name}"] = outcome
                for count in _counts(spec):
                    unary = isinstance(grid[count, "b_none"], dict)
                    if unary or isinstance(grid[count, "disjoint"], dict):
                        key = f"{operation}|{dtype}|{spec_name}|{count}|extents"
                        cases[key] = _extents(operation, dtype, spec, count, unary=unary)
    return cases


def _smallest_gap(accepts: "Callable[[int], bool]", step: int) -> int | None:
    low, high = 0, 1 << 19
    if not accepts(high):
        return None
    while high - low > step:
        middle = (low + high) // 2 // step * step
        if accepts(middle):
            high = middle
        else:
            low = middle
    return high


def _extents(
    operation: AmdElementwiseOperation,
    dtype: AmdElementwiseDType,
    spec: object,
    count: int,
    *,
    unary: bool,
) -> dict[str, int | None]:
    far = _A + 0x1000_0000
    b = None if unary else _B

    def accepts(layout: tuple[int, int | None, int]) -> bool:
        return isinstance(_validate(operation, dtype, spec, count, layout), dict)

    step = dtype.element_size
    extents = {
        "a": _smallest_gap(lambda gap: accepts((_A, b, _A + gap)), step),
        "out": _smallest_gap(lambda gap: accepts((_OUT + gap, b and far, _OUT)), step),
    }
    if b is not None:
        extents["b"] = _smallest_gap(lambda gap: accepts((far, _B, _B + gap)), step)
    return extents


def _source_cases() -> dict[str, object]:
    cases: dict[str, object] = {}
    for operation in AmdElementwiseOperation:
        for dtype in AmdElementwiseDType:
            for spec_name, spec in _SPECS.items():
                kwargs = _spec_kwargs(spec)
                kwargs.pop("random_spec", None)
                cases[f"{operation}|{dtype}|{spec_name}"] = _outcome(
                    lambda o=operation, d=dtype, k=kwargs: _elementwise_kernel_source(
                        o, dtype=d, **k
                    )
                )
        cases[f"{operation}|threads"] = [
            _elementwise_global_threads(operation, count) for count in (1, 64, 65, 1000)
        ]
    return cases


_DISPATCH_KWARGS = ("alpha", "dtype", "matmul_spec", "conv_spec", "random_spec", "wait")


class _Recorder:
    def __init__(self) -> None:
        self.events: list[object] = []

    def access(self, va: int, nbytes: int) -> None:
        self.events.append(["access", va - _A, nbytes])

    def dispatch(
        self, _session: object, _discovery: object, *args: object, **kwargs: object
    ) -> None:
        operation, input_a, input_b, output, count = args
        rendered = {key: repr(kwargs[key]) for key in _DISPATCH_KWARGS}
        offsets = [
            None if va is None else cast("int", va) - _A for va in (input_a, input_b, output)
        ]
        self.events.append(["dispatch", str(operation), *offsets, count, rendered])


def _context_cases(monkeypatch: "pytest.MonkeyPatch") -> dict[str, object]:
    context = object.__new__(MemoryContext)
    recorder = _Recorder()
    monkeypatch.setattr(context, "_lock", memory_context_module.threading.RLock(), raising=False)
    monkeypatch.setattr(context, "_ensure_usable", lambda: None, raising=False)
    monkeypatch.setattr(context, "_access", recorder.access, raising=False)
    for name in ("_session", "_discovery", "_bars", "_physical_allocator", "_carve_out"):
        monkeypatch.setattr(context, name, None, raising=False)
    monkeypatch.setattr(context, "_timeout", 1.0, raising=False)
    monkeypatch.setattr(context, "_capture", None, raising=False)
    monkeypatch.setattr(context, "_vector_controller", lambda: None, raising=False)
    monkeypatch.setattr(context, "_dispatch_guard", contextlib.nullcontext, raising=False)
    monkeypatch.setattr(memory_context_module, "run_amd_elementwise", recorder.dispatch)
    op = AmdElementwiseOperation
    fp16 = AmdElementwiseDType.FP16
    calls: dict[str, Callable[[], object]] = {}
    for operation in op:
        for dtype in AmdElementwiseDType:
            for b in (_B, None):
                calls[f"elementwise|{operation}|{dtype}|b={b is not None}"] = (
                    lambda o=operation, b=b, d=dtype: context.run_amd_elementwise(
                        o, _A, b, _OUT, 16, 2.5, d
                    )
                )
        calls[f"random|{operation}"] = lambda o=operation: context.run_amd_random(
            o, _OUT, 16, _RANDOM
        )
    calls |= {
        "elementwise|fp16_scalar_mul": lambda: context.run_amd_elementwise(
            op.SCALAR_MUL, _A, _B, _OUT, 16, 1.0, fp16
        ),
        "random|bad_spec_type": lambda: context.run_amd_random(
            op.RANDOM_UNIFORM, _OUT, 16, cast("AmdRandomSpec", cast("object", (1, 2)))
        ),
        "random|bad_spec_value": lambda: context.run_amd_random(
            op.RANDOM_NORMAL, _OUT, 16, AmdRandomSpec(1 << 64, 0)
        ),
        "matmul": lambda: context.run_amd_matmul(_A, _B, _OUT, _MATMUL_STRIDED),
        "matmul|bad": lambda: context.run_amd_matmul(
            _A, _B, _OUT, cast("Any", _SPECS["matmul_bad"])
        ),
        "row_add": lambda: context.run_amd_row_add(_A, _B, _OUT, _MATMUL, 0.5),
        "row_add|default_alpha": lambda: context.run_amd_row_add(_A, _B, _OUT, _MATMUL_STRIDED),
        "column_sum": lambda: context.run_amd_column_sum(_A, _OUT, _MATMUL_STRIDED),
        "conv2d": lambda: context.run_amd_conv2d(_A, _B, _OUT, _CONV),
        "conv2d|bad": lambda: context.run_amd_conv2d(_A, _B, _OUT, cast("Any", _SPECS["conv_bad"])),
        "max_pool": lambda: context.run_amd_max_pool(_A, _OUT, _POOL),
        "avg_pool": lambda: context.run_amd_avg_pool(_A, _OUT, _POOL),
        "avg_pool|bad": lambda: context.run_amd_avg_pool(_A, _OUT, cast("Any", _SPECS["conv_bad"])),
        "max_pool_with_indices": lambda: context.run_amd_max_pool_with_indices(_A, _OUT, _B, _POOL),
        "batch_norm": lambda: context.run_amd_batch_norm(_A, _B, _OUT, _CONV, 1e-5),
        "batch_norm|zero_eps": lambda: context.run_amd_batch_norm(_A, _B, _OUT, _CONV, 0.0),
        "batch_norm|nan_eps": lambda: context.run_amd_batch_norm(_A, _B, _OUT, _CONV, float("nan")),
    }
    spec_calls = {
        "conv2d_backward_input": (_B, _CONV),
        "conv2d_backward_weight": (_B, _CONV),
        "max_pool_backward": (_B, _POOL),
        "batch_norm_stats": (None, _CONV),
        "batch_norm_backward_reduce": (_B, _CONV),
        "channel_affine": (_B, _CONV),
        "plane_broadcast": (None, _POOL),
        "matmul": (_B, _MATMUL_STRIDED),
        "add": (_B, _CONV),
        "column_sum": (None, _CONV),
    }
    for name, (b, spec) in spec_calls.items():
        calls[f"spec|{name}"] = lambda o=name, b=b, spec=spec: context.run_amd_spec_operation(
            op(o), _A, b, _OUT, spec, 0.5
        )
    calls["spec|bad_spec_value"] = lambda: context.run_amd_spec_operation(
        op.CHANNEL_AFFINE, _A, _B, _OUT, cast("Any", _SPECS["conv_bad"])
    )
    cases: dict[str, object] = {}
    for name, call in calls.items():
        recorder.events = []
        outcome = _outcome(call)
        cases[name] = {"outcome": outcome, "events": recorder.events}
    return cases


def test_elementwise_operation_contracts_match_golden(monkeypatch: "pytest.MonkeyPatch") -> None:
    _MESSAGES.clear()
    actual = {
        "validator": _validator_cases(),
        "source": _source_cases(),
        "context": _context_cases(monkeypatch),
    }
    actual["messages"] = dict(_MESSAGES)
    rendered = json.dumps(actual, indent=0, sort_keys=True) + "\n"
    if os.environ.get("CHESTNUT_UPDATE_GOLDEN") == "1":
        _GOLDEN.parent.mkdir(exist_ok=True)
        _GOLDEN.write_text(rendered)
    expected = json.loads(_GOLDEN.read_text())
    actual = json.loads(rendered)
    for section in ("messages", "validator", "source", "context"):
        assert sorted(actual[section]) == sorted(expected[section]), section
        mismatches = [
            key for key in expected[section] if actual[section][key] != expected[section][key]
        ]
        first = mismatches[0] if mismatches else None
        assert not mismatches, (
            f"{section}: {len(mismatches)} cases changed, first: {first}\n"
            f"expected {expected[section][first]}\nactual   {actual[section][first]}"
        )
