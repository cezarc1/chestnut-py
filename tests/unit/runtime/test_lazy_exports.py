import dataclasses
import json
import subprocess
import sys

import pytest

import chestnut_runtime
from chestnut_runtime import (
    AmdConvSpec,
    AmdElementwiseDType,
    AmdFp32MatmulSpec,
    AmdGenericOperand,
    AmdGenericOperation,
    AmdGenericSpec,
    AmdMatmulOperand,
    AmdMatmulSpec,
    AmdRandomSpec,
    AmdReduceOperation,
    AmdReduceSpec,
    AmdWmmaMatmulSpec,
)


def test_import_chestnut_runtime_is_lazy_in_fresh_subprocess() -> None:
    script = """
import json
import sys
import chestnut_runtime

initial = sorted(
    name for name in sys.modules
    if name.startswith("chestnut_runtime.")
)
err = chestnut_runtime.ChestnutError
after_errors = sorted(
    name for name in sys.modules
    if name.startswith("chestnut_runtime.")
)
transport = chestnut_runtime.PciTransport
after_transport = sorted(
    name for name in sys.modules
    if name.startswith("chestnut_runtime.")
)
print(json.dumps({
    "initial": initial,
    "after_errors": after_errors,
    "after_transport": after_transport,
    "cached_error": "ChestnutError" in vars(chestnut_runtime),
    "cached_transport": "PciTransport" in vars(chestnut_runtime),
    "err_name": err.__name__,
    "transport_name": transport.__name__,
}))
"""
    completed = subprocess.run(  # noqa: S603 - fixed local python -c probe
        [sys.executable, "-c", script],
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(completed.stdout)
    assert payload["initial"] == []
    assert payload["after_errors"] == ["chestnut_runtime.errors"]
    assert not any(
        name.startswith("chestnut_runtime.amd_") or name == "chestnut_runtime.memory_context"
        for name in payload["after_transport"]
    )
    assert "chestnut_runtime.usb_session" in payload["after_transport"]
    assert payload["cached_error"] is True
    assert payload["cached_transport"] is True
    assert payload["err_name"] == "ChestnutError"
    assert payload["transport_name"] == "PciTransport"


def test_every_public_export_resolves_and_caches() -> None:
    all_names = chestnut_runtime.__all__
    assert len(all_names) == len(set(all_names))
    assert "PciTransport" in all_names
    assert "__version__" in all_names
    assert chestnut_runtime.__version__ == "0.1.0.dev0"
    assert set(all_names) == set(chestnut_runtime._EXPORTS)

    available = set(dir(chestnut_runtime))
    for name in all_names:
        assert name in available
        first = getattr(chestnut_runtime, name)
        second = getattr(chestnut_runtime, name)
        assert first is second
        assert name in vars(chestnut_runtime)

    with pytest.raises(AttributeError, match="no_such_chestnut_symbol"):
        _ = chestnut_runtime.no_such_chestnut_symbol


def test_kernel_specs_are_frozen_slotted_dataclasses() -> None:
    va = 0x7000_0000_0000
    gen_op = AmdGenericOperand(va, AmdElementwiseDType.FP32, (1,))
    mm_op = AmdMatmulOperand(va, (16, 4, 1))
    instances: tuple[tuple[object, str, object], ...] = (
        (AmdRandomSpec(1, 2), "seed", 9),
        (AmdMatmulSpec(2, 3, 4, 3, 1, 4, 1), "k", 8),
        (AmdConvSpec(1, 2, 3, 5, 5, 3, 3, 1, 1, 1, 1), "batch", 2),
        (gen_op, "va", va + 64),
        (AmdGenericSpec(AmdGenericOperation.COPY, (4,), gen_op, (gen_op,)), "sizes", (2, 2)),
        (AmdReduceSpec(AmdReduceOperation.SUM, (4,), gen_op, gen_op, 4, 1), "extent", 8),
        (mm_op, "va", va + 64),
        (
            AmdWmmaMatmulSpec(AmdElementwiseDType.BF16, 1, 4, 4, 4, mm_op, mm_op, mm_op),
            "m",
            8,
        ),
        (AmdFp32MatmulSpec(1, 4, 4, 4, mm_op, mm_op, mm_op), "n", 8),
    )
    for instance, field_name, new_value in instances:
        cls = type(instance)
        assert dataclasses.is_dataclass(cls)
        assert not issubclass(cls, tuple)
        assert not hasattr(instance, "__dict__")
        updated = dataclasses.replace(instance, **{field_name: new_value})
        assert getattr(updated, field_name) == new_value
        with pytest.raises(dataclasses.FrozenInstanceError):
            setattr(instance, field_name, new_value)
