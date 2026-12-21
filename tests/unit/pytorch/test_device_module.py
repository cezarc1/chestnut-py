import ast
import os
import subprocess
import sys
import textwrap
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, cast

import pytest
import torch
from typing_extensions import override

import chestnut_py
from chestnut_pci.errors import ChestnutError
from chestnut_pci.usb import UsbDeviceInfo
from chestnut_pci.usb_session import CARD_SEATED_ADVICE, PcieLinkError, _open_byte_view
from chestnut_py import _autoload, _compat
from chestnut_runtime import AmdElementwiseDType
from chestnut_runtime.gpu_telemetry import amd_smu_to_gpu_telemetry
from chestnut_runtime.memory_context import MemoryContextLiveAllocationsError
from chestnut_runtime.stream_options import StreamOptions
from tests.unit.runtime.telemetry_samples import sample_device, sample_metrics

if TYPE_CHECKING:
    from chestnut_runtime import (
        AmdCompactSpec,
        AmdConvSpec,
        AmdCustomLaunchSpec,
        AmdElementwiseOperation,
        AmdIm2ColAnySpec,
        AmdMatmulSpec,
        AmdRandomSpec,
        AmdScanSpec,
        AmdScatterSpec,
        AmdSortSpec,
        ReadableBuffer,
        WritableBuffer,
    )
    from chestnut_runtime import (
        MemoryContext as RealMemoryContext,
    )
    from chestnut_runtime.gpu_telemetry import DeviceTelemetry

_DIRECT_SEED = 42
_CUSTOM_TIMEOUT = 12.5


def _sample_usb_info(*, product: str = "ASM2464PD") -> UsbDeviceInfo:
    return UsbDeviceInfo(
        vendor_id=0x174C,
        product_id=0x2463,
        bus_number=1,
        device_address=2,
        product=product,
    )


@dataclass(slots=True)
class _FakeMemoryContext:
    closed: bool = False
    empty_cache_calls: int = 0
    sync_calls: int = 0
    live_allocations: dict[int, bytearray] = field(default_factory=dict)
    next_va: int = 0x7000_0000_1000
    fail_close_when_live: bool = True
    telemetry: "DeviceTelemetry | None" = None

    def allocate(self, nbytes: int) -> int:
        va = self.next_va
        self.next_va += max(4096, (nbytes + 4095) & -4096)
        self.live_allocations[va] = bytearray(nbytes)
        return va

    def free(self, va: int) -> None:
        self.live_allocations.pop(va, None)

    def write_va(self, va: int, data: "ReadableBuffer") -> None:
        with _open_byte_view(data, writable=False) as view:
            buf = self.live_allocations[va]
            buf[: view.nbytes] = view

    def read_va(self, va: int, nbytes: int) -> bytes:
        return bytes(self.live_allocations[va][:nbytes])

    def read_va_into(self, va: int, buffer: "WritableBuffer") -> int:
        with _open_byte_view(buffer, writable=True) as view:
            nbytes = view.nbytes
            view[:] = self.live_allocations[va][:nbytes]
            return nbytes

    def record_event(self) -> int:
        return 0

    def is_capturing(self) -> bool:
        return False

    def refuse_in_capture(self, call: str) -> None:
        del call

    def capture_error_word(self) -> object | None:
        return None

    def set_capture_error_word(self, va: int, owner: object) -> None:
        del va, owner

    def empty_cache(self) -> None:
        self.empty_cache_calls += 1

    def read_telemetry(self) -> "DeviceTelemetry":
        assert self.telemetry is not None
        return self.telemetry

    def event_query(self, token: int) -> bool:
        del token
        return True

    def event_wait(self, token: int) -> None:
        del token

    def synchronize(self) -> None:
        self.sync_calls += 1

    def query(self) -> bool:
        return True

    def close(self) -> None:
        if self.fail_close_when_live and self.live_allocations:
            raise MemoryContextLiveAllocationsError(len(self.live_allocations))
        self.closed = True

    def run_amd_elementwise(  # noqa: PLR0913, PLR0917
        self,
        operation: "AmdElementwiseOperation",
        input_a_va: int,
        input_b_va: int | None,
        output_va: int,
        element_count: int,
        alpha: float = 1.0,
        dtype: AmdElementwiseDType = AmdElementwiseDType.FP32,
    ) -> object:
        del operation, input_a_va, input_b_va, output_va, element_count, alpha, dtype
        return None

    def run_amd_random(
        self,
        operation: "AmdElementwiseOperation",
        output_va: int,
        element_count: int,
        spec: "AmdRandomSpec",
    ) -> None:
        del operation, output_va, element_count, spec

    def run_amd_matmul(
        self,
        input_a_va: int,
        input_b_va: int,
        output_va: int,
        spec: "AmdMatmulSpec",
    ) -> object:
        del input_a_va, input_b_va, output_va, spec
        return None

    def run_amd_row_add(
        self,
        input_a_va: int,
        input_b_va: int,
        output_va: int,
        spec: "AmdMatmulSpec",
        alpha: float = 1.0,
    ) -> object:
        del input_a_va, input_b_va, output_va, spec, alpha
        return None

    def run_amd_column_sum(
        self,
        input_a_va: int,
        output_va: int,
        spec: "AmdMatmulSpec",
    ) -> object:
        del input_a_va, output_va, spec
        return None

    def run_amd_conv2d(
        self,
        input_va: int,
        weight_va: int,
        output_va: int,
        spec: "AmdConvSpec",
    ) -> object:
        del input_va, weight_va, output_va, spec
        return None

    def run_amd_max_pool(self, input_va: int, output_va: int, spec: "AmdConvSpec") -> object:
        del input_va, output_va, spec
        return None

    def run_amd_max_pool_with_indices(
        self,
        input_va: int,
        output_va: int,
        indices_va: int,
        spec: "AmdConvSpec",
    ) -> object:
        del input_va, output_va, indices_va, spec
        return None

    def run_amd_avg_pool(self, input_va: int, output_va: int, spec: "AmdConvSpec") -> object:
        del input_va, output_va, spec
        return None

    def run_amd_generic(  # noqa: PLR0913, PLR0917
        self,
        operation: int,
        sizes: tuple[int, ...],
        output: tuple[int, AmdElementwiseDType, tuple[int, ...]],
        inputs: tuple[tuple[int, AmdElementwiseDType, tuple[int, ...]] | None, ...],
        scalars: tuple[int | float, int | float] = (1, 0),
        extras: tuple[int, int, int, int] = (0, 0, 0, -1),
    ) -> object:
        del operation, sizes, output, inputs, scalars, extras
        return None

    def run_amd_wmma_matmul(  # noqa: PLR0913
        self,
        dtype: AmdElementwiseDType,
        sizes: tuple[int, int, int, int],
        a: tuple[int, tuple[int, int, int]],
        b: tuple[int, tuple[int, int, int]],
        c: tuple[int, tuple[int, int, int]],
        *,
        out_dtype: AmdElementwiseDType | None = None,
    ) -> object:
        del dtype, sizes, a, b, c, out_dtype
        return None

    def run_amd_gemv(  # noqa: PLR0913
        self,
        dtype: AmdElementwiseDType,
        sizes: tuple[int, int],
        w_va: int,
        x_va: int,
        y_va: int,
        *,
        out_dtype: AmdElementwiseDType | None = None,
    ) -> object:
        del dtype, sizes, w_va, x_va, y_va, out_dtype
        return None

    def run_amd_rows_matmul(  # noqa: PLR0913
        self,
        dtype: AmdElementwiseDType,
        sizes: tuple[int, int, int],
        x_va: int,
        w_va: int,
        y_va: int,
        *,
        out_dtype: AmdElementwiseDType | None = None,
    ) -> object:
        del dtype, sizes, x_va, w_va, y_va, out_dtype
        return None

    def run_amd_fp32_matmul(  # noqa: PLR0913
        self,
        sizes: tuple[int, int, int, int],
        a: tuple[int, tuple[int, int, int]],
        b: tuple[int, tuple[int, int, int]],
        c: tuple[int, tuple[int, int, int]],
        *,
        bias_va: int = 0,
        bias_stride: int = 1,
    ) -> object:
        del sizes, a, b, c, bias_va, bias_stride
        return None

    def run_amd_reduce(  # noqa: PLR0913, PLR0917
        self,
        operation: int,
        sizes: tuple[int, ...],
        output: tuple[int, AmdElementwiseDType, tuple[int, ...]],
        source: tuple[int, AmdElementwiseDType, tuple[int, ...]],
        extent: int,
        stride: int,
        *,
        splits: int = 1,
        out_aux_va: int = 0,
        in1_va: int = 0,
    ) -> object:
        del operation, sizes, output, source, extent, stride, splits, out_aux_va, in1_va
        return None

    def run_amd_scan(self, spec: "AmdScanSpec") -> object:
        del spec
        return None

    def run_amd_compact(self, spec: "AmdCompactSpec") -> object:
        del spec
        return None

    def run_amd_sort(self, spec: "AmdSortSpec") -> object:
        del spec
        return None

    def run_amd_scatter(self, spec: "AmdScatterSpec") -> object:
        del spec
        return None

    def run_amd_im2col(self, spec: "AmdIm2ColAnySpec") -> object:
        del spec
        return None

    def run_amd_custom_kernel(self, spec: "AmdCustomLaunchSpec") -> None:
        del spec

    def run_amd_spec_operation(  # noqa: PLR0913, PLR0917
        self,
        operation: "AmdElementwiseOperation",
        input_a_va: int,
        input_b_va: int | None,
        output_va: int,
        spec: "AmdMatmulSpec | AmdConvSpec",
        alpha: float = 1.0,
    ) -> object:
        del operation, input_a_va, input_b_va, output_va, spec, alpha
        return None

    def run_amd_batch_norm(
        self,
        input_va: int,
        packed_va: int,
        output_va: int,
        spec: "AmdConvSpec",
        epsilon: float,
    ) -> object:
        del input_va, packed_va, output_va, spec, epsilon
        return None


@dataclass(slots=True)
class _FakeNativeExtension:
    context: chestnut_py.MemoryContext | None = None
    last_seed: int | None = None
    rng_state: torch.Tensor = field(
        default_factory=lambda: torch.zeros(16, dtype=torch.uint8),
    )
    set_device_calls: list[int] = field(default_factory=list)
    owner_pid: int = 0

    def set_context(self, context: chestnut_py.MemoryContext) -> None:
        self.context = context
        self.owner_pid = os.getpid()

    def clear_context(self) -> None:
        self.context = None
        self.owner_pid = 0

    def has_current_process_context(self) -> bool:
        return self.context is not None and self.owner_pid == os.getpid()

    def tensor_context(self, tensor: torch.Tensor) -> chestnut_py.MemoryContext:
        del tensor
        assert self.context is not None
        return self.context

    def is_available(self) -> bool:
        return self.context is not None

    def device_count(self) -> int:
        return 1 if self.context is not None else 0

    def current_device(self) -> int:
        return 0

    def set_device(self, device: int) -> None:
        self.set_device_calls.append(device)

    def synchronize(self) -> None:
        assert self.context is not None
        self.context.synchronize()

    def manual_seed_all(self, seed: int) -> None:
        self.last_seed = seed

    def get_rng_state(self) -> torch.Tensor:
        return self.rng_state.clone()

    def set_rng_state(self, state: torch.Tensor) -> None:
        self.rng_state = state.clone()

    def reserve_rng_state(self, count: int) -> tuple[int, int]:
        del count
        return (0, 0)


@pytest.fixture
def isolated_state(
    monkeypatch: pytest.MonkeyPatch,
) -> chestnut_py._RegistrationState:
    fresh = chestnut_py._RegistrationState()
    fresh.methods_generated = chestnut_py._state.methods_generated
    monkeypatch.setattr(chestnut_py, "_state", fresh)
    return fresh


def test_bad_fork_hook_tracks_backend_process_identity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = getattr(torch, "chestnut")  # noqa: B009 - dynamically registered module
    assert not backend._is_in_bad_fork()
    monkeypatch.setattr(chestnut_py.os, "getpid", lambda: -1)
    assert backend._is_in_bad_fork()


_FORBIDDEN_PRIVATE_ATTRS = frozenset(
    {
        "_C",
        "_ops",
        "_pytree",
        "_register_device_module",
        "_get_privateuse1_backend_name",
        "_getframe",
    }
)


def _is_private_segment(segment: str) -> bool:
    return segment.startswith("_") and not segment.startswith("__")


def _root_name(node: ast.expr) -> str | None:
    current = node
    while isinstance(current, ast.Attribute):
        current = current.value
    return current.id if isinstance(current, ast.Name) else None


_GETATTR_MIN_ARGS = 2


def _call_private_violations(rel: Path, node: ast.Call) -> list[str]:
    func_name = (
        node.func.id
        if isinstance(node.func, ast.Name)
        else (node.func.attr if isinstance(node.func, ast.Attribute) else None)
    )
    if func_name == "import_module" and node.args:
        arg0 = node.args[0]
        if isinstance(arg0, ast.Constant) and isinstance(arg0.value, str):
            mod = arg0.value
            if mod.startswith("torch") and any(_is_private_segment(p) for p in mod.split(".")):
                return [f"{rel}:{node.lineno}: import_module({mod!r})"]
    if func_name == "getattr" and len(node.args) >= _GETATTR_MIN_ARGS:
        root = _root_name(node.args[0])
        arg1 = node.args[1]
        if (
            root in {"torch", "cpp_extension", "sys"}
            and isinstance(arg1, ast.Constant)
            and isinstance(arg1.value, str)
            and (_is_private_segment(arg1.value) or arg1.value in _FORBIDDEN_PRIVATE_ATTRS)
        ):
            return [f"{rel}:{node.lineno}: getattr({root}, {arg1.value!r})"]
    return []


def _node_private_violations(rel: Path, node: ast.AST) -> list[str]:
    if (
        isinstance(node, ast.ImportFrom)
        and node.module is not None
        and node.module.startswith("torch")
    ):
        found = [
            f"{rel}:{node.lineno}: from {node.module} import {alias.name}"
            for alias in node.names
            if _is_private_segment(alias.name)
        ]
        if any(_is_private_segment(part) for part in node.module.split(".")):
            found.append(f"{rel}:{node.lineno}: from {node.module}")
        return found
    if isinstance(node, ast.Import):
        return [
            f"{rel}:{node.lineno}: import {alias.name}"
            for alias in node.names
            if alias.name.startswith("torch")
            and any(_is_private_segment(part) for part in alias.name.split("."))
        ]
    if isinstance(node, ast.Attribute):
        if node.attr in _FORBIDDEN_PRIVATE_ATTRS:
            return [f"{rel}:{node.lineno}: .{node.attr}"]
        root = _root_name(node.value)
        if root in {"torch", "cpp_extension", "sys"} and _is_private_segment(node.attr):
            return [f"{rel}:{node.lineno}: {root}..{node.attr}"]
    if isinstance(node, ast.Call):
        return _call_private_violations(rel, node)
    return []


def test_compat_wrappers_and_init_private_api_isolation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert _compat.get_privateuse1_backend_name() == "chestnut"
    assert _compat.OpOverload is torch._ops.OpOverload

    leaves, _spec = _compat.tree_flatten(([1, 2], {"x": 3}))
    assert leaves == [1, 2, 3]
    assert not _compat.called_from_torch_random()
    assert not _compat.in_torch_backend_autoload()

    build_dir = _compat.default_cpp_extension_build_directory("_chestnut_test_ext")
    assert isinstance(build_dir, Path)
    assert build_dir.name == "_chestnut_test_ext"

    recorded: list[tuple[str, ModuleType]] = []
    monkeypatch.setattr(
        torch,
        "_register_device_module",
        lambda name, mod: recorded.append((name, mod)),
    )
    dummy_mod = ModuleType("chestnut_dummy")
    _compat.register_device_module("chestnut_dummy", dummy_mod)
    assert recorded == [("chestnut_dummy", dummy_mod)]

    package_root = Path(chestnut_py.__file__).parent
    py_files = [p for p in sorted(package_root.rglob("*.py")) if p.name != "_compat.py"]
    assert len(py_files) >= 11
    violations: list[str] = []
    for py_path in py_files:
        rel = py_path.relative_to(package_root)
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        for node in ast.walk(tree):
            violations.extend(_node_private_violations(rel, node))
    assert violations == []


def test_operator_modules_are_acyclic_and_avoid_cross_module_private_access() -> None:
    package_root = Path(chestnut_py.__file__).parent
    op_modules = ("_op_common.py", "_generic.py", "_coverage.py", "_attention.py")
    for mod_name in op_modules:
        source_text = (package_root / mod_name).read_text(encoding="utf-8")
        assert "SLF001" not in source_text, f"unexpected SLF001 suppression in {mod_name}"
        tree = ast.parse(source_text, filename=mod_name)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module is not None:
                if mod_name == "_op_common.py":
                    assert node.module not in {
                        "chestnut_py._generic",
                        "chestnut_py._coverage",
                        "chestnut_py._attention",
                    }
                if mod_name == "_generic.py":
                    assert node.module != "chestnut_py._coverage"
                    assert all(alias.name != "_coverage" for alias in node.names)
                if node.module in {
                    "chestnut_py._op_common",
                    "chestnut_py._generic",
                    "chestnut_py._coverage",
                    "chestnut_py._attention",
                }:
                    private_imports = [
                        alias.name for alias in node.names if _is_private_segment(alias.name)
                    ]
                    assert private_imports == [], (
                        f"{mod_name} imports private names {private_imports} from {node.module}"
                    )


def test_autoload_honors_opt_out_and_default_enable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CHESTNUT_AUTOLOAD", "0")
    monkeypatch.delitem(sys.modules, "chestnut_py", raising=False)
    _autoload.autoload()
    assert "chestnut_py" not in sys.modules

    monkeypatch.setenv("CHESTNUT_AUTOLOAD", "1")
    _autoload.autoload()
    assert "chestnut_py" in sys.modules
    assert hasattr(torch, "chestnut")
    assert callable(chestnut_py._autoload)


def test_passive_is_available_and_device_count_do_not_compile_or_open_hardware(
    monkeypatch: pytest.MonkeyPatch,
    isolated_state: chestnut_py._RegistrationState,
) -> None:
    backend = getattr(torch, "chestnut")  # noqa: B009
    monkeypatch.setattr(
        chestnut_py,
        "_load_extension",
        lambda: pytest.fail("_load_extension must not run during passive availability checks"),
    )
    monkeypatch.setattr(
        "chestnut_pci.usb_session.open_usb_session",
        lambda *_args, **_kwargs: pytest.fail("open_usb_session must not run"),
    )

    monkeypatch.setattr("chestnut_pci.usb.discover_usb_devices", lambda: ())
    assert not chestnut_py.is_available()
    assert not backend.is_available()
    assert backend.device_count() == 0
    assert isolated_state.extension is None

    monkeypatch.setattr(
        "chestnut_pci.usb.discover_usb_devices",
        lambda: (_sample_usb_info(), _sample_usb_info()),
    )
    assert chestnut_py.is_available()
    assert backend.is_available()
    assert backend.device_count() == 1
    assert isolated_state.extension is None

    def raise_usb_error() -> tuple[UsbDeviceInfo, ...]:
        msg = "IOKit query failed"
        raise ChestnutError(msg)

    monkeypatch.setattr("chestnut_pci.usb.discover_usb_devices", raise_usb_error)
    assert not chestnut_py.is_available()
    assert not backend.is_available()
    assert backend.device_count() == 0

    # Once initialized with a context (e.g. FakeContext), availability is True even with 0 USB devs.
    isolated_state.initialized = True
    isolated_state.context = _FakeMemoryContext()
    assert chestnut_py.is_available()
    assert backend.is_available()
    assert backend.device_count() == 1


def test_lazy_init_env_options_idempotency_reentrancy_and_cleanup(
    monkeypatch: pytest.MonkeyPatch,
    isolated_state: chestnut_py._RegistrationState,
) -> None:
    backend = getattr(torch, "chestnut")  # noqa: B009
    fake_ext = _FakeNativeExtension()
    isolated_state.extension = fake_ext
    monkeypatch.setattr("chestnut_py._generic.register", lambda: None)
    monkeypatch.setattr("chestnut_py._coverage.register", lambda: None)
    monkeypatch.setattr("chestnut_py._attention.register", lambda: None)
    monkeypatch.setattr("chestnut_py._decompositions.install", lambda: None)

    opened_calls: list[tuple[float, bool]] = []
    created_contexts: list[_FakeMemoryContext] = []

    def fake_open(*, timeout: float, high_performance: bool) -> "RealMemoryContext":
        opened_calls.append((timeout, high_performance))
        # Simulate PyTorch re-entering _lazy_init while opening/registering.
        backend._lazy_init()
        ctx = _FakeMemoryContext()
        created_contexts.append(ctx)
        return cast("RealMemoryContext", ctx)

    monkeypatch.setattr("chestnut_runtime.MemoryContext.open", fake_open)
    monkeypatch.delenv("CHESTNUT_TIMEOUT", raising=False)
    monkeypatch.delenv("CHESTNUT_HIGH_PERFORMANCE", raising=False)

    backend._lazy_init()
    assert opened_calls == [(60.0, True)]
    assert backend.is_initialized()
    assert chestnut_py.current_context() is created_contexts[0]
    assert backend.current_context() is created_contexts[0]

    backend._lazy_init()
    assert len(opened_calls) == 1

    isolated_state.initialized = False
    isolated_state.context = None
    isolated_state.auto_context = None
    monkeypatch.setenv("CHESTNUT_TIMEOUT", str(_CUSTOM_TIMEOUT))
    monkeypatch.setenv("CHESTNUT_HIGH_PERFORMANCE", "0")
    backend._lazy_init()
    assert opened_calls[-1] == (_CUSTOM_TIMEOUT, False)

    isolated_state.initialized = False
    isolated_state.context = None
    isolated_state.auto_context = None

    def failing_register(_ctx: chestnut_py.MemoryContext) -> None:
        msg = "registration boom"
        raise RuntimeError(msg)

    monkeypatch.setattr(chestnut_py, "register_device", failing_register)
    with pytest.raises(RuntimeError, match="registration boom"):
        backend._lazy_init()
    assert created_contexts[-1].closed
    assert isolated_state.auto_context is None
    assert not isolated_state.lazy_initializing

    monkeypatch.setattr(chestnut_py.os, "getpid", lambda: -1)
    with pytest.raises(RuntimeError, match="fork"):
        backend._lazy_init()


def test_first_use_with_no_card_in_the_slot_raises_the_link_error_with_its_advice(
    monkeypatch: pytest.MonkeyPatch,
    isolated_state: chestnut_py._RegistrationState,
) -> None:
    backend = getattr(torch, "chestnut")  # noqa: B009
    isolated_state.extension = _FakeNativeExtension()

    def link_down(**_kwargs: object) -> object:
        raise PcieLinkError(0x00)

    monkeypatch.setattr("chestnut_runtime.MemoryContext.open", link_down)
    with pytest.raises(PcieLinkError) as caught:
        backend._lazy_init()
    assert caught.value.__notes__ == [CARD_SEATED_ADVICE]
    assert not backend.is_initialized()


def test_first_use_with_an_unsupported_card_raises_the_refusal_itself(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    isolated_state: chestnut_py._RegistrationState,
) -> None:
    import chestnut_runtime.memory_context as memory_context_module  # noqa: PLC0415
    from chestnut_runtime import UnsupportedCardError  # noqa: PLC0415
    from tests.unit.pci.fabric_sim import nvidia_rtx4090_dock_session  # noqa: PLC0415

    backend = getattr(torch, "chestnut")  # noqa: B009
    isolated_state.extension = _FakeNativeExtension()
    monkeypatch.setenv("CHESTNUT_LOCK_DIR", str(tmp_path / "locks"))
    # An NVIDIA card older than Ampere (the RTX 4090 is opened as NvMemoryContext:
    # tests/unit/runtime/test_card_context.py, tests/unit/pytorch/test_nv_device.py).
    session = nvidia_rtx4090_dock_session(device_id=0x1E07)
    from chestnut_pci import debug_uart, usb, usb_session  # noqa: PLC0415

    def no_usb() -> object:
        msg = "a unit test reached libusb (the dock)"
        raise AssertionError(msg)

    for module in (usb, usb_session, debug_uart):
        monkeypatch.setattr(module, "_load_libusb", no_usb)  # nothing here may reach the dock
    device = UsbDeviceInfo(0xADD1, 0x0001, 1, 2, "Chestnut Fake", serial_number="fake0001")
    monkeypatch.setattr(memory_context_module, "discover_usb_devices", lambda: (device,))
    monkeypatch.setattr(memory_context_module, "open_usb_session", lambda _device: session)

    # The real open path, so what PyTorch raises is what the runtime raised, not a wrapper.
    with pytest.raises(UnsupportedCardError) as caught:
        backend._lazy_init()
    assert type(caught.value) is UnsupportedCardError
    assert caught.value.identity.vendor_id == 0x10DE
    assert "an AMD card (RDNA3 or later)" in str(caught.value)
    assert "which Chestnut does not support" in str(caught.value)
    assert CARD_SEATED_ADVICE not in str(caught.value)
    assert getattr(caught.value, "__notes__", []) == []
    assert [write for write in session.writes if write[0] == 2] == []
    assert not backend.is_initialized()


def test_device_module_conveniences_and_lazy_seed_trigger(
    monkeypatch: pytest.MonkeyPatch,
    isolated_state: chestnut_py._RegistrationState,
) -> None:
    backend = getattr(torch, "chestnut")  # noqa: B009
    fake_ext = _FakeNativeExtension()
    isolated_state.extension = fake_ext
    monkeypatch.setattr("chestnut_py._generic.register", lambda: None)
    monkeypatch.setattr("chestnut_py._coverage.register", lambda: None)
    monkeypatch.setattr("chestnut_py._attention.register", lambda: None)
    monkeypatch.setattr("chestnut_py._decompositions.install", lambda: None)

    opened_contexts: list[_FakeMemoryContext] = []

    def fake_open(*, timeout: float, high_performance: bool) -> "RealMemoryContext":
        del timeout, high_performance
        ctx = _FakeMemoryContext()
        opened_contexts.append(ctx)
        return cast("RealMemoryContext", ctx)

    monkeypatch.setattr("chestnut_runtime.MemoryContext.open", fake_open)

    # Uninitialized empty_cache is a no-op; current_device/set_device do not trigger _lazy_init.
    backend.empty_cache()
    assert not backend.is_initialized()
    assert backend.current_device() == 0
    for valid_dev in (0, "chestnut", "chestnut:0", torch.device("chestnut", 0)):
        backend.set_device(valid_dev)
    assert opened_contexts == []

    with pytest.raises(ValueError, match="Expected a chestnut device"):
        backend.set_device("cpu")
    with pytest.raises(RuntimeError, match="index 0"):
        backend.set_device(1)

    # Global torch.manual_seed on CPU stashes pending seed without opening hardware.
    saved_cpu_rng = torch.get_rng_state()
    try:
        torch.manual_seed(1234)
    finally:
        torch.set_rng_state(saved_cpu_rng)
    assert not backend.is_initialized()
    assert opened_contexts == []

    # CPU fork_rng with a passively visible USB dock does not open hardware or crash.
    monkeypatch.setattr(
        "chestnut_pci.usb.discover_usb_devices",
        lambda: (
            UsbDeviceInfo(
                vendor_id=0xADD1,
                product_id=0x0001,
                bus_number=1,
                device_address=2,
                product="Chestnut Dock",
            ),
        ),
    )
    with torch.random.fork_rng():
        pass
    assert not backend.is_initialized()
    assert opened_contexts == []

    with backend.device(0):
        pass
    with backend.device(None):
        pass
    with pytest.raises(RuntimeError, match="index 0"), backend.device(1):
        pass

    # Direct torch.chestnut.manual_seed_all triggers _lazy_init when uninitialized.
    backend.manual_seed_all(_DIRECT_SEED)
    assert backend.is_initialized()
    assert len(opened_contexts) == 1
    assert fake_ext.last_seed == _DIRECT_SEED

    backend.empty_cache()
    assert opened_contexts[0].empty_cache_calls == 1
    backend.synchronize()
    assert opened_contexts[0].sync_calls == 1


def _device_telemetry(*, with_gpu: bool = True) -> "DeviceTelemetry":
    if with_gpu:
        return sample_device(gpu=amd_smu_to_gpu_telemetry(sample_metrics("load")))
    return sample_device(gpu_unavailable_reason="SMU driver interface 0x34 is not verified")


def _telemetry_backend(
    monkeypatch: pytest.MonkeyPatch,
    isolated_state: chestnut_py._RegistrationState,
    snapshot: "DeviceTelemetry | None",
) -> tuple[ModuleType, list[_FakeMemoryContext]]:
    backend = cast("ModuleType", getattr(torch, "chestnut"))  # noqa: B009
    isolated_state.extension = _FakeNativeExtension()
    monkeypatch.setattr("chestnut_py._generic.register", lambda: None)
    monkeypatch.setattr("chestnut_py._coverage.register", lambda: None)
    monkeypatch.setattr("chestnut_py._attention.register", lambda: None)
    monkeypatch.setattr("chestnut_py._decompositions.install", lambda: None)
    opened_contexts: list[_FakeMemoryContext] = []

    def fake_open(*, timeout: float, high_performance: bool) -> "RealMemoryContext":
        del timeout, high_performance
        ctx = _FakeMemoryContext(telemetry=snapshot)
        opened_contexts.append(ctx)
        return cast("RealMemoryContext", ctx)

    monkeypatch.setattr("chestnut_runtime.MemoryContext.open", fake_open)
    return backend, opened_contexts


def test_telemetry_getters_use_torch_cuda_units_and_agree_with_the_snapshot(
    monkeypatch: pytest.MonkeyPatch,
    isolated_state: chestnut_py._RegistrationState,
) -> None:
    snapshot = _device_telemetry()
    backend, opened_contexts = _telemetry_backend(monkeypatch, isolated_state, snapshot)
    assert not backend.is_initialized()

    # Like a first tensor, a first reading opens the device.
    hotspot = backend.temperature()

    assert backend.is_initialized()
    assert len(opened_contexts) == 1
    assert backend.telemetry() is snapshot
    assert snapshot.gpu is not None
    # Degrees C at the junction, the sensor torch.cuda reads on AMD cards; not the 45 C edge.
    assert hotspot == snapshot.gpu.hotspot_temperature_c == 63
    # Milliwatts, as torch.cuda.power_draw documents.
    assert backend.power_draw() == 131_000
    assert backend.utilization() == snapshot.gpu.utilization_percent == 93
    # Percent of time memory was busy, not bytes: torch.cuda.memory_usage's meaning.
    assert backend.memory_usage() == snapshot.gpu.memory_utilization_percent == 38
    assert backend.clock_rate() == snapshot.gpu.clock_mhz == 2421
    readings = (
        hotspot,
        backend.power_draw(),
        backend.utilization(),
        backend.memory_usage(),
        backend.clock_rate(),
    )
    assert all(type(reading) is int for reading in readings)
    for selected in (0, "chestnut", "chestnut:0", torch.device("chestnut", 0)):
        assert backend.temperature(selected) == hotspot
        assert backend.telemetry(selected) is snapshot


def test_telemetry_getters_raise_with_the_reason_when_gpu_metrics_are_unavailable(
    monkeypatch: pytest.MonkeyPatch,
    isolated_state: chestnut_py._RegistrationState,
) -> None:
    snapshot = _device_telemetry(with_gpu=False)
    backend, _opened = _telemetry_backend(monkeypatch, isolated_state, snapshot)

    # The dock half is still worth having, so the snapshot itself does not raise.
    assert backend.telemetry() is snapshot
    for getter in (
        backend.temperature,
        backend.power_draw,
        backend.utilization,
        backend.memory_usage,
        backend.clock_rate,
    ):
        with pytest.raises(RuntimeError, match="0x34 is not verified"):
            getter()


def test_telemetry_rejects_other_devices_and_contexts_that_cannot_report(
    monkeypatch: pytest.MonkeyPatch,
    isolated_state: chestnut_py._RegistrationState,
) -> None:
    backend, opened_contexts = _telemetry_backend(monkeypatch, isolated_state, _device_telemetry())

    with pytest.raises(ValueError, match="index 0"):
        backend.telemetry(1)
    with pytest.raises(ValueError, match="Expected a chestnut device"):
        backend.power_draw("cpu")
    # A rejected argument must not open the device as a side effect.
    assert opened_contexts == []

    class _SilentContext:
        closed = False

    backend.telemetry()
    monkeypatch.setattr(isolated_state, "context", _SilentContext())
    with pytest.raises(RuntimeError, match="does not report telemetry"):
        backend.telemetry()


def test_init_and_register_device_replace_unused_auto_context(
    monkeypatch: pytest.MonkeyPatch,
    isolated_state: chestnut_py._RegistrationState,
) -> None:
    backend = getattr(torch, "chestnut")  # noqa: B009
    fake_ext = _FakeNativeExtension()
    isolated_state.extension = fake_ext
    monkeypatch.setattr("chestnut_py._generic.register", lambda: None)
    monkeypatch.setattr("chestnut_py._coverage.register", lambda: None)
    monkeypatch.setattr("chestnut_py._attention.register", lambda: None)
    monkeypatch.setattr("chestnut_py._decompositions.install", lambda: None)

    open_kwargs: list[dict[str, object]] = []

    def fake_open(
        *,
        timeout: float = 1.0,
        high_performance: bool = True,
        stream_options: StreamOptions | None = None,
    ) -> "RealMemoryContext":
        open_kwargs.append(
            {
                "timeout": timeout,
                "high_performance": high_performance,
                "stream_options": stream_options,
            }
        )
        return cast("RealMemoryContext", _FakeMemoryContext())

    monkeypatch.setattr("chestnut_runtime.MemoryContext.open", fake_open)

    first_ctx = cast("_FakeMemoryContext", chestnut_py.init())
    assert not first_ctx.closed
    assert chestnut_py.current_context() is first_ctx

    custom_opts = StreamOptions(synchronous=True)
    second_ctx = backend.init(timeout=15.0, high_performance=False, stream_options=custom_opts)
    assert first_ctx.closed
    assert chestnut_py.current_context() is second_ctx
    assert open_kwargs[-1] == {
        "timeout": 15.0,
        "high_performance": False,
        "stream_options": custom_opts,
    }

    second_fake = cast("_FakeMemoryContext", second_ctx)
    live_va = second_fake.allocate(64)
    manual_ctx = _FakeMemoryContext()
    with pytest.raises(MemoryContextLiveAllocationsError):
        chestnut_py.register_device(manual_ctx)
    with pytest.raises(MemoryContextLiveAllocationsError):
        chestnut_py.init()
    assert chestnut_py.current_context() is second_fake
    assert backend.is_initialized()
    second_fake.free(live_va)
    chestnut_py.register_device(manual_ctx)
    assert second_fake.closed
    assert chestnut_py.current_context() is manual_ctx

    class _CloseFailureContext(_FakeMemoryContext):
        @override
        def close(self) -> None:
            self.closed = True
            msg = "teardown fault after close"
            raise RuntimeError(msg)

    faulty_auto = _CloseFailureContext()
    fake_ext.set_context(faulty_auto)
    isolated_state.auto_context = cast("RealMemoryContext", faulty_auto)
    isolated_state.context = faulty_auto
    isolated_state.initialized = True
    with pytest.raises(RuntimeError, match="teardown fault after close"):
        chestnut_py.init()
    assert isolated_state.auto_context is None
    assert isolated_state.context is None
    assert not isolated_state.initialized
    assert fake_ext.context is None
    assert not fake_ext.has_current_process_context()

    backend._lazy_init()
    assert backend.is_initialized()
    assert chestnut_py.current_context() is not None
    assert chestnut_py.current_context() is not faulty_auto


def test_set_rng_state_validates_and_normalizes_contiguity_when_initialized(
    monkeypatch: pytest.MonkeyPatch,
    isolated_state: chestnut_py._RegistrationState,
) -> None:
    backend = getattr(torch, "chestnut")  # noqa: B009
    monkeypatch.setattr(
        backend,
        "_lazy_init",
        lambda: pytest.fail("_lazy_init must not run when set_rng_state receives invalid state"),
    )
    with pytest.raises(RuntimeError, match="uint8"):
        backend.set_rng_state(torch.zeros(16, dtype=torch.int32))
    with pytest.raises(RuntimeError, match="16 bytes"):
        backend.set_rng_state(torch.zeros(15, dtype=torch.uint8))

    received_states: list[torch.Tensor] = []

    class _StrictContiguousExtension(_FakeNativeExtension):
        @override
        def set_rng_state(self, state: torch.Tensor) -> None:
            assert state.is_contiguous()
            received_states.append(state)
            self.rng_state = state.clone()

    strict_ext = _StrictContiguousExtension()
    isolated_state.extension = strict_ext
    isolated_state.context = _FakeMemoryContext()
    isolated_state.initialized = True

    interleaved = torch.arange(32, dtype=torch.uint8)[::2]
    assert not interleaved.is_contiguous()
    backend.set_rng_state(interleaved)
    assert len(received_states) == 1
    assert received_states[0].is_contiguous()
    assert received_states[0].tolist() == interleaved.tolist()
    with pytest.raises(RuntimeError, match="16 bytes"):
        backend.set_rng_state(torch.zeros(8, dtype=torch.uint8))


def test_get_device_name_valid_and_invalid_arguments(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = getattr(torch, "chestnut")  # noqa: B009
    monkeypatch.setattr(
        "chestnut_pci.usb.discover_usb_devices",
        lambda: (_sample_usb_info(product="ASM2464PD"),),
    )
    valid_targets = (
        None,
        0,
        "chestnut",
        "chestnut:0",
        torch.device("chestnut"),
        torch.device("chestnut", 0),
    )
    for valid in valid_targets:
        assert backend.get_device_name(valid) == "ASM2464PD (AMD gfx1200)"

    monkeypatch.setattr(
        "chestnut_pci.usb.discover_usb_devices",
        lambda: (_sample_usb_info(product="  "),),
    )
    assert backend.get_device_name() == "Chestnut AMD gfx1200"

    monkeypatch.setattr("chestnut_pci.usb.discover_usb_devices", lambda: ())
    assert backend.get_device_name(0) == "Chestnut AMD gfx1200"

    invalid_targets = (
        1,
        -1,
        "cpu",
        "chestnut:1",
        "chestnut:-1",
        torch.device("cpu"),
        torch.device("chestnut", 1),
    )
    for invalid in invalid_targets:
        with pytest.raises(ValueError, match=r"(chestnut|index|negative)"):
            backend.get_device_name(invalid)
    with pytest.raises(TypeError, match="Expected a chestnut device"):
        backend.get_device_name(True)


def test_extension_fingerprint_and_warm_prebuilt_loader(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    isolated_state: chestnut_py._RegistrationState,
) -> None:
    source = tmp_path / "chestnut_device.cpp"
    source.write_text("// version 1\n", encoding="utf-8")

    base_digest = chestnut_py._extension_fingerprint(source, "")
    source.write_text("// version 2\n", encoding="utf-8")
    changed_source_digest = chestnut_py._extension_fingerprint(source, "")
    assert changed_source_digest != base_digest

    sibling_header = tmp_path / "context_bridge.hpp"
    sibling_header.write_text("#pragma once\n// header v1\n", encoding="utf-8")
    with_header_digest = chestnut_py._extension_fingerprint(source, "")
    sibling_header.write_text("#pragma once\n// header v2\n", encoding="utf-8")
    changed_header_digest = chestnut_py._extension_fingerprint(source, "")
    sibling_header.rename(tmp_path / "allocator.hpp")
    renamed_header_digest = chestnut_py._extension_fingerprint(source, "")
    assert (
        len(
            {
                changed_source_digest,
                with_header_digest,
                changed_header_digest,
                renamed_header_digest,
            }
        )
        == 4
    )

    monkeypatch.setattr(torch, "__version__", f"{torch.__version__}+custom")
    changed_torch_digest = chestnut_py._extension_fingerprint(source, "")
    assert changed_torch_digest != renamed_header_digest

    monkeypatch.setenv("CXX", "/custom/clang++-99")
    changed_cxx_digest = chestnut_py._extension_fingerprint(source, "")
    assert changed_cxx_digest != changed_torch_digest

    assert chestnut_py._NATIVE_EXTRA_CFLAGS == (
        "-std=c++20",
        "-fvisibility=hidden",
    )
    fake_compiler = tmp_path / "clang++"
    fake_compiler.write_bytes(b"#!/bin/sh\nexit 0\n")
    fake_compiler.chmod(0o755)
    monkeypatch.setenv("CXX", str(fake_compiler))
    stat_digest_v1 = chestnut_py._extension_fingerprint(source, str(tmp_path))
    fake_compiler.write_bytes(b"#!/bin/sh\n# upgraded toolchain\nexit 0\n")
    stat_digest_v2 = chestnut_py._extension_fingerprint(source, str(tmp_path))
    assert stat_digest_v2 != stat_digest_v1
    stat_now = fake_compiler.stat()
    os.utime(fake_compiler, ns=(stat_now.st_atime_ns, stat_now.st_mtime_ns + 1_000_000))
    stat_digest_v3 = chestnut_py._extension_fingerprint(source, str(tmp_path))
    assert stat_digest_v3 != stat_digest_v2

    real_source = Path(chestnut_py.__file__).parent / "native" / "chestnut_device.cpp"
    ext_name = chestnut_py._native_extension_name()
    build_path = chestnut_py._native_build_path()
    expected_digest = chestnut_py._extension_fingerprint(
        real_source,
        build_path,
    )

    fake_so = tmp_path / f"{ext_name}.so"
    fake_so.write_bytes(b"placeholder")
    stamp = tmp_path / f"{ext_name}.sha256"
    stamp.write_text(f"{expected_digest}\n", encoding="utf-8")

    fake_ext = _FakeNativeExtension()
    monkeypatch.setattr(_compat, "default_cpp_extension_build_directory", lambda _name: tmp_path)
    monkeypatch.setattr(
        chestnut_py,
        "_load_prebuilt_extension",
        lambda name, candidate: fake_ext if (name == ext_name and candidate == fake_so) else None,
    )
    monkeypatch.setattr(
        chestnut_py,
        "_check_native_compiler",
        lambda _bp: pytest.fail("_check_native_compiler must not run on warm load"),
    )
    monkeypatch.setattr(
        "torch.utils.cpp_extension.load",
        lambda **_kwargs: pytest.fail("cpp_extension.load must not run on warm load"),
    )

    loaded = chestnut_py._load_extension()
    assert loaded is fake_ext
    assert isolated_state.extension is fake_ext


def test_pytorch_cpp_lazy_init_warm_so_and_clean_exit_in_subprocess() -> None:
    chestnut_py._load_extension()

    script = textwrap.dedent(
        """
        import os
        import torch
        from torch.utils import cpp_extension
        import chestnut_py
        import chestnut_runtime
        from tests.unit.pytorch.test_device_module import _FakeMemoryContext

        def forbid_cold_build(*args, **kwargs):
            raise AssertionError("cpp_extension.load must not run when .sha256 stamp matches")

        cpp_extension.load = forbid_cold_build
        original_path = os.environ.get("PATH")
        opened = []

        def fake_open(*, timeout: float, high_performance: bool):
            ctx = _FakeMemoryContext(fail_close_when_live=False)
            opened.append((ctx, timeout, high_performance))
            return ctx

        chestnut_runtime.MemoryContext.open = fake_open
        torch.manual_seed(77)
        assert opened == [], "CPU manual_seed must not eagerly open hardware"

        moved = torch.tensor([1.0, 2.0]).chestnut()
        assert os.environ.get("PATH") == original_path
        assert len(opened) == 1
        assert opened[0][1] == 60.0
        assert opened[0][2] is True
        assert moved.device == torch.device("chestnut", 0)
        assert moved.cpu().tolist() == [1.0, 2.0]
        with torch.device("chestnut"):
            created = torch.empty((2,), dtype=torch.float32)
        assert created.device == torch.device("chestnut", 0)
        gen = torch.Generator(device="chestnut")
        assert gen.device == torch.device("chestnut", 0)
        evt = torch.chestnut.Event()
        evt.record()
        assert evt.query()
        assert torch.chestnut.is_initialized()
        """
    )
    result = subprocess.run(  # noqa: S603 - fixed inline Python script under sys.executable
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, f"stdout={result.stdout}\nstderr={result.stderr}"
    assert "Exception ignored in:" not in result.stderr


def test_autoload_opt_out_via_entry_point_simulation_in_subprocess() -> None:
    script = textwrap.dedent(
        """
        import importlib
        import os
        import sys
        import torch

        os.environ["CHESTNUT_AUTOLOAD"] = "0"

        def _import_device_backends():
            mod = importlib.import_module("chestnut_py._autoload")
            mod.autoload()

        _import_device_backends()
        assert "chestnut_py" not in sys.modules
        assert "chestnut_py._autoload" not in sys.modules
        assert not hasattr(torch, "chestnut")
        assert torch._C._get_privateuse1_backend_name() == "privateuseone"
        """
    )
    result = subprocess.run(  # noqa: S603 - fixed inline Python script under sys.executable
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        text=True,
        env={**os.environ, "CHESTNUT_AUTOLOAD": "0"},
    )
    assert result.returncode == 0, f"stdout={result.stdout}\nstderr={result.stderr}"


@pytest.mark.skipif(not hasattr(os, "fork"), reason="requires os.fork")
def test_fork_after_passive_import_vs_initialized_parent_in_subprocess() -> None:
    script = textwrap.dedent(
        """
        import os
        import sys
        import torch
        import chestnut_py

        class MiniFakeContext:
            def allocate(self, nbytes): return 0x10000
            def free(self, va): pass
            def read_va(self, va, nbytes): return b"\\x00" * nbytes
            def write_va(self, va, data): pass
            def record_event(self): return 0
            def is_capturing(self): return False
            def refuse_in_capture(self, call): pass
            def capture_error_word(self): return None
            def set_capture_error_word(self, va, owner): pass
            def empty_cache(self): pass
            def event_query(self, token): return True
            def event_wait(self, token): pass
            def synchronize(self): pass
            def query(self): return True
            def __getattr__(self, name): return lambda *a, **kw: None

        assert not torch.chestnut.is_initialized()
        pid = os.fork()
        if pid == 0:
            try:
                assert not torch.chestnut._is_in_bad_fork()
                chestnut_py.register_device(MiniFakeContext())
                assert torch.chestnut.is_initialized()
                with torch.random.fork_rng():
                    torch.chestnut.manual_seed_all(77)
                os._exit(0)
            except BaseException:
                import traceback
                traceback.print_exc()
                os._exit(1)
        _, status = os.waitpid(pid, 0)
        assert os.waitstatus_to_exitcode(status) == 0

        chestnut_py.register_device(MiniFakeContext())
        assert torch.chestnut.is_initialized()
        pid2 = os.fork()
        if pid2 == 0:
            try:
                assert torch.chestnut._is_in_bad_fork()
                assert not torch.chestnut.is_initialized()
                try:
                    torch.chestnut._lazy_init()
                except RuntimeError as exc:
                    assert "fork" in str(exc)
                else:
                    raise AssertionError("expected fork RuntimeError from _lazy_init")
                chestnut_py.register_device(MiniFakeContext())
                assert not torch.chestnut._is_in_bad_fork()
                assert torch.chestnut.is_initialized()
                t = torch.empty(2, device="chestnut")
                assert t.device.type == "chestnut"
                os._exit(0)
            except BaseException:
                import traceback
                traceback.print_exc()
                os._exit(1)
        _, status2 = os.waitpid(pid2, 0)
        assert os.waitstatus_to_exitcode(status2) == 0
        """
    )
    result = subprocess.run(  # noqa: S603 - fixed inline Python script under sys.executable
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, f"stdout={result.stdout}\nstderr={result.stderr}"
