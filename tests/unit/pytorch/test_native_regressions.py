import concurrent.futures
import os
import shlex
import shutil
import subprocess
import sys
import sysconfig
import textwrap
from pathlib import Path

import pytest
from torch.utils import cpp_extension

_FAKE_CONTEXT = """
from __future__ import annotations

import struct
from collections.abc import Callable

import pytest
import torch

from chestnut_py import register_device
from chestnut_runtime import AmdElementwiseDType, AmdElementwiseOperation
from chestnut_runtime.amd_vm import VIRTUAL_ADDRESS_BASE
from tests.fakes.generic_reference import GenericReference


class FakeContext:
    def __init__(self) -> None:
        self.storage: dict[int, bytearray] = {}
        self.read_calls: list[tuple[int, int]] = []
        self.write_calls: list[tuple[int, int]] = []
        self.elementwise_calls: list[tuple[AmdElementwiseOperation, int, int | None, int, int]] = []
        self._next_va = VIRTUAL_ADDRESS_BASE
        self.generic = GenericReference(self._load, self._store)

    def allocate(self, nbytes: int) -> int:
        va = self._next_va
        self._next_va += max(256, (nbytes + 255) & ~255)
        self.storage[va] = bytearray(nbytes)
        return va

    def free(self, va: int) -> None:
        self.storage.pop(va, None)

    def _find_storage(self, va: int, nbytes: int) -> tuple[bytearray, int]:
        for base, storage in self.storage.items():
            offset = va - base
            if 0 <= offset and offset + nbytes <= len(storage):
                return storage, offset
        raise KeyError(f"unknown fake allocation at {va:#x} for {nbytes} bytes")

    def _load(self, va: int, nbytes: int) -> bytes:
        storage, offset = self._find_storage(va, nbytes)
        return bytes(storage[offset : offset + nbytes])

    def _store(self, va: int, data: bytes) -> None:
        storage, offset = self._find_storage(va, len(data))
        storage[offset : offset + len(data)] = data

    def run_amd_generic(self, *args: object, **kwargs: object) -> None:
        self.generic.run(*args, **kwargs)

    def run_amd_reduce(self, *args: object, **kwargs: object) -> None:
        self.generic.run_reduce(*args, **kwargs)

    def read_va(self, va: int, nbytes: int) -> bytes:
        self.read_calls.append((va, nbytes))
        storage, offset = self._find_storage(va, nbytes)
        return bytes(storage[offset : offset + nbytes])

    def write_va(self, va: int, data: bytes) -> None:
        self.write_calls.append((va, len(data)))
        storage, offset = self._find_storage(va, len(data))
        storage[offset : offset + len(data)] = data

    def run_amd_elementwise(
        self,
        operation: AmdElementwiseOperation,
        input_a_va: int,
        input_b_va: int | None,
        output_va: int,
        element_count: int,
        alpha: float = 1.0,
        dtype: AmdElementwiseDType = AmdElementwiseDType.FP32,
    ) -> None:
        assert dtype in {AmdElementwiseDType.FP32, AmdElementwiseDType.FP16}
        self.elementwise_calls.append(
            (operation, input_a_va, input_b_va, output_va, element_count)
        )
        elem_size = 4 if dtype is AmdElementwiseDType.FP32 else 2
        code = "f" if dtype is AmdElementwiseDType.FP32 else "e"
        fmt = f"<{element_count}{code}"
        input_a = struct.unpack(fmt, self._load(input_a_va, element_count * elem_size))
        if operation is AmdElementwiseOperation.RELU:
            values = [0.0 if a < 0.0 else a for a in input_a]
        elif operation is AmdElementwiseOperation.SCALAR_MUL:
            assert input_b_va is not None
            (scalar,) = struct.unpack(f"<{code}", self._load(input_b_va, elem_size))
            values = [a * scalar for a in input_a]
        else:
            assert input_b_va is not None
            input_b = struct.unpack(fmt, self._load(input_b_va, element_count * elem_size))
            if operation is AmdElementwiseOperation.ADD:
                values = [a + alpha * b for a, b in zip(input_a, input_b, strict=True)]
            elif operation is AmdElementwiseOperation.MUL:
                values = [a * b for a, b in zip(input_a, input_b, strict=True)]
            elif operation is AmdElementwiseOperation.THRESHOLD_BACKWARD:
                values = [0.0 if b <= 0.0 else a for a, b in zip(input_a, input_b, strict=True)]
            else:
                raise AssertionError(f"unsupported fake elementwise op: {operation}")
        self._store(output_va, struct.pack(fmt, *values))

    def __getattr__(self, name: str) -> Callable[..., object]:
        def unsupported(*args: object, **kwargs: object) -> object:
            raise AssertionError(f"unexpected fake-context call: {name}")

        return unsupported


context = FakeContext()
register_device(context)
"""


def _run_in_subprocess(source: str) -> None:
    result = subprocess.run(  # noqa: S603 - fixed interpreter and test-owned source
        [sys.executable, "-c", _FAKE_CONTEXT + textwrap.dedent(source)],
        check=False,
        capture_output=True,
        text=True,
        timeout=180,
        cwd=Path(__file__).resolve().parents[3],
    )
    assert result.returncode == 0, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"


def test_copy_same_data_pointer_checks_view_metadata() -> None:
    _run_in_subprocess(
        """
        cpu = torch.arange(4.0).reshape(2, 2)
        x = cpu.to("chestnut")
        original = x.cpu()
        overlap = "refer to a single memory location"
        cpu_copy = cpu.clone()
        with pytest.raises(RuntimeError, match=overlap):
            cpu_copy.copy_(cpu_copy.t())  # CPU contract, mirrored below
        with pytest.raises(RuntimeError, match=overlap):
            x.copy_(x.t())
        torch.testing.assert_close(x.cpu(), original, rtol=0, atol=0)

        uint32_view = x.view(torch.uint32)
        assert uint32_view.data_ptr() == x.data_ptr()
        assert uint32_view.storage_offset() == x.storage_offset()
        with pytest.raises(NotImplementedError, match="dtype torch.uint32"):
            x.copy_(uint32_view)
        torch.testing.assert_close(x.cpu(), original, rtol=0, atol=0)

        read_count = len(context.read_calls)
        write_count = len(context.write_calls)
        x.copy_(x)
        assert len(context.read_calls) == read_count
        assert len(context.write_calls) == write_count

        overlapped = torch.arange(8.0).to("chestnut")
        with pytest.raises(RuntimeError, match=overlap):
            overlapped[1:].copy_(overlapped[:-1])

        # Interleaved views share a byte range but no elements; CPU copies them.
        cpu_interleaved = torch.arange(8.0)
        cpu_interleaved[0::2].copy_(cpu_interleaved[1::2])
        interleaved = torch.arange(8.0).to("chestnut")
        interleaved[0::2].copy_(interleaved[1::2])
        torch.testing.assert_close(interleaved.cpu(), cpu_interleaved, rtol=0, atol=0)

        strided = torch.zeros(3, 4).to("chestnut")
        strided.t().copy_(torch.arange(12.0).reshape(4, 3).to("chestnut"))
        expected = torch.zeros(3, 4)
        expected.t().copy_(torch.arange(12.0).reshape(4, 3))
        torch.testing.assert_close(strided.cpu(), expected, rtol=0, atol=0)
        with pytest.raises(RuntimeError, match="cannot broadcast"):
            strided.copy_(torch.zeros(4, 3).to("chestnut"))
        """
    )


def test_inplace_overlap_assertions_match_cpu() -> None:
    _run_in_subprocess(
        """
        cpu = torch.arange(8.0)
        with pytest.raises(RuntimeError) as cpu_error:
            cpu[1:].add_(cpu[:-1])

        y = torch.arange(8.0).to("chestnut")
        with pytest.raises(RuntimeError) as device_error:
            y[1:].add_(y[:-1])
        assert str(device_error.value) == str(cpu_error.value)
        assert context.elementwise_calls == []

        y.add_(y)
        torch.testing.assert_close(y.cpu(), torch.arange(8.0) * 2, rtol=0, atol=0)
        assert len(context.elementwise_calls) == 1
        """
    )


def test_mean_dtypes_route_to_supported_kernels() -> None:
    _run_in_subprocess(
        """
        x = torch.ones(1, 2, 3, 3).to("chestnut")
        with pytest.raises(NotImplementedError, match="dtype torch.float64"):
            torch.mean(x, dim=(2, 3), keepdim=True, dtype=torch.float64)

        # float16 output and non-spatial dimensions run on the generic kernels.
        cpu = torch.arange(18.0).reshape(1, 2, 3, 3)
        device = cpu.to("chestnut")
        half = torch.mean(device, dim=(2, 3), keepdim=True, dtype=torch.float16)
        assert half.dtype is torch.float16
        torch.testing.assert_close(
            half.cpu(), torch.mean(cpu, dim=(2, 3), keepdim=True, dtype=torch.float16)
        )
        torch.testing.assert_close(torch.mean(device, dim=1).cpu(), torch.mean(cpu, dim=1))

        # float32 spatial means with keepdim also route through parallel Neumaier reduction.
        for kwargs in ({"dtype": torch.float32}, {}):
            spatial_mean = torch.mean(device, dim=(2, 3), keepdim=True, **kwargs)
            assert spatial_mean.dtype is torch.float32
            torch.testing.assert_close(
                spatial_mean.cpu(), torch.mean(cpu, dim=(2, 3), keepdim=True, **kwargs)
            )
        """
    )


def test_conv_pool_and_batch_norm_reject_non_float32_dtypes() -> None:
    _run_in_subprocess(
        """
        for dtype in (torch.float16, torch.bfloat16, torch.int64):
            x = torch.ones(1, 2, 6, 6).to(dtype).to("chestnut")
            per_channel = torch.ones(2).to(dtype).to("chestnut")
            calls = {
                "max_pool2d": lambda: torch.nn.functional.max_pool2d(x, 2),
                "batch_norm eval": lambda: torch.nn.functional.batch_norm(
                    x, per_channel, per_channel, per_channel, per_channel, False
                ),
                "batch_norm train": lambda: torch.nn.functional.batch_norm(
                    x, None, None, per_channel, per_channel, True
                ),
            }
            for call in calls.values():
                with pytest.raises(RuntimeError, match="only contiguous 4D float32"):
                    call()
        for int_dt in (torch.int64, torch.int32):
            xi = torch.ones(1, 2, 6, 6, dtype=int_dt).to("chestnut")
            wi = torch.ones(3, 2, 3, 3, dtype=int_dt).to("chestnut")
            with pytest.raises(RuntimeError, match="float32, bfloat16, or float16"):
                torch.nn.functional.conv2d(xi, wi, padding=1)
        # Global average pooling is not a pooling kernel call for these dtypes: it runs as a
        # mean on the generic kernels (FP16 and BF16), and int64 has no mean.
        for dtype in (torch.float16, torch.bfloat16):
            cpu = torch.randn(2, 3, 5, 4).to(dtype)
            pooled = torch.nn.functional.adaptive_avg_pool2d(cpu.to("chestnut"), 1)
            expected = torch.nn.functional.adaptive_avg_pool2d(cpu, 1)
            torch.testing.assert_close(pooled.cpu(), expected, rtol=1e-2, atol=1e-2)
        with pytest.raises(RuntimeError, match="int64"):
            torch.nn.functional.adaptive_avg_pool2d(torch.ones(1, 2, 3, 3).long().to("chestnut"), 1)
        """
    )


def test_fork_rejects_inherited_native_context() -> None:
    _run_in_subprocess(
        """
        import faulthandler
        import os
        import traceback

        import chestnut_py

        faulthandler.dump_traceback_later(20, exit=True)
        report_read, report_write = os.pipe()
        release_read, release_write = os.pipe()
        pid = os.fork()
        if pid == 0:
            status = 0
            try:
                os.close(report_read)
                os.close(release_write)
                try:
                    torch.ones(2, device="chestnut")
                except RuntimeError as error:
                    assert "cannot be inherited across a fork" in str(error)
                else:
                    raise AssertionError("inherited native context was accepted in the child")

                child_context = FakeContext()
                chestnut_py._load_extension().set_context(child_context)
                fresh = torch.ones(2, device="chestnut")
                torch.testing.assert_close(fresh.cpu(), torch.ones(2), rtol=0, atol=0)
                os.write(report_write, b"R")
                assert os.read(release_read, 1) == b"G"
            except BaseException:
                traceback.print_exc()
                status = 1
            finally:
                os.close(report_write)
                os.close(release_read)
                os._exit(status)

        os.close(report_write)
        os.close(release_read)
        try:
            assert os.read(report_read, 1) == b"R"
            parent_value = torch.ones(2, device="chestnut")
            torch.testing.assert_close(parent_value.cpu(), torch.ones(2), rtol=0, atol=0)
        finally:
            os.close(report_read)
            os.write(release_write, b"G")
            os.close(release_write)
            _, wait_status = os.waitpid(pid, 0)
        assert os.waitstatus_to_exitcode(wait_status) == 0
        faulthandler.cancel_dump_traceback_later()
        """
    )


def _resolve_clang_cxx() -> list[str] | None:
    raw_cxx = os.environ.get("CXX", "").strip()
    if raw_cxx:
        parts = shlex.split(raw_cxx)
        if parts and "clang" in Path(parts[0]).name:
            resolved = shutil.which(parts[0])
            if resolved is not None:
                return [resolved, *parts[1:]]
    clang = shutil.which("clang++")
    return [clang] if clang is not None else None


def test_native_cpp_passes_strict_clang_warnings() -> None:
    compiler = _resolve_clang_cxx()
    if compiler is None:
        pytest.skip("clang++ is not available on this host")
    repo_root = Path(__file__).resolve().parents[3]
    native_dir = repo_root / "src" / "chestnut_py" / "native"
    source = native_dir / "chestnut_device.cpp"
    headers = sorted(native_dir.glob("*.hpp"))
    assert {header.name for header in headers} == {
        "allocator.hpp",
        "aten_ops.hpp",
        "context_bridge.hpp",
        "copy_ops.hpp",
        "generator.hpp",
        "graph.hpp",
        "guard_events.hpp",
        "sdpa_autocast.hpp",
    }
    base_flags = [
        "-std=c++20",
        "-fsyntax-only",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-Wshadow",
        "-Wconversion",
        "-Wsign-conversion",
        "-Wcast-qual",
        "-Wpedantic",
        "-fvisibility=hidden",
    ]
    python_include = sysconfig.get_path("include")
    include_dirs = [*cpp_extension.include_paths()]
    if python_include:
        include_dirs.append(python_include)
    include_flags: list[str] = []
    for include_dir in include_dirs:
        include_flags.extend(["-isystem", include_dir])

    targets = [source, *headers]

    def check_target(target: Path) -> None:
        lang = "c++-header" if target.suffix == ".hpp" else "c++"
        command = [*compiler, "-x", lang, *base_flags, *include_flags, str(target)]
        result = subprocess.run(  # noqa: S603 - fixed clang++ syntax check over repo source
            command,
            check=False,
            capture_output=True,
            text=True,
            timeout=120,
            cwd=repo_root,
        )
        assert result.returncode == 0, (
            f"{target.name} failed:\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}"
        )
        assert result.stderr.strip() == "", (
            f"{target.name} emitted compiler diagnostics:\n{result.stderr}"
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
        list(executor.map(check_target, targets))


def test_set_context_missing_method_and_graph_debug_mode_gil_safety() -> None:
    _run_in_subprocess(
        """
        import chestnut_py

        ext = chestnut_py._load_extension()
        with pytest.raises(
            RuntimeError, match="Chestnut memory context must provide a callable allocate method"
        ):
            ext.set_context(object())

        # Existing context remains active after rejected replacement.
        probe = torch.ones(2, device="chestnut")
        torch.testing.assert_close(probe.cpu(), torch.ones(2), rtol=0, atol=0)

        graph = torch.accelerator.Graph()
        graph.enable_debug_mode()
        """
    )


def test_threshold_backward_dtypes_strides_broadcast_nan_and_nonzero_threshold() -> None:
    _run_in_subprocess(
        """
        import torch.nn.functional as F

        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            tol = {"rtol": 0, "atol": 0}
            raw = torch.tensor(
                [[-2.0, 0.0, 1.0], [1.5, 2.5, float("nan")]], dtype=dtype
            )
            grad = torch.tensor([[3.0, -4.0, 5.0], [-6.0, 7.0, 8.0]], dtype=dtype)

            cpu_x = raw.clone().requires_grad_(True)
            torch.relu(cpu_x).backward(grad)
            dev_x = raw.to("chestnut").requires_grad_(True)
            torch.relu(dev_x).backward(grad.to("chestnut"))
            assert cpu_x.grad is not None and dev_x.grad is not None
            torch.testing.assert_close(dev_x.grad.cpu(), cpu_x.grad, equal_nan=True, **tol)

            # Transposed / non-contiguous relu + nonzero F.threshold backward.
            cpu_xt = raw.clone().t().requires_grad_(True)
            F.threshold(cpu_xt, 1.5, 0.0).backward(grad.t())
            dev_xt = raw.to("chestnut").t().requires_grad_(True)
            F.threshold(dev_xt, 1.5, 0.0).backward(grad.to("chestnut").t())
            assert cpu_xt.grad is not None and dev_xt.grad is not None
            torch.testing.assert_close(dev_xt.grad.cpu(), cpu_xt.grad, equal_nan=True, **tol)

            # Broadcasted grad_output directly on aten.threshold_backward.
            bcast_grad = torch.tensor([2.0, -3.0, 4.0], dtype=dtype)
            for thr in (0, 1.5):
                expected = torch.ops.aten.threshold_backward(bcast_grad, raw, thr)
                actual = torch.ops.aten.threshold_backward(
                    bcast_grad.to("chestnut"), raw.to("chestnut"), thr
                )
                torch.testing.assert_close(actual.cpu(), expected, equal_nan=True, **tol)
        """
    )


def test_div_scalar_exact_ieee754_and_zero_divisor() -> None:
    _run_in_subprocess(
        """
        cpu_vals = torch.tensor([49.0, 98.0, -7.0, 21.0, 1.0, -3.0], dtype=torch.float32)
        dev_vals = cpu_vals.to("chestnut")
        for divisor in (7.0, 3.0, 49.0, -11.0):
            torch.testing.assert_close(
                (dev_vals / divisor).cpu(), cpu_vals / divisor, rtol=0, atol=0
            )

        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            special = torch.tensor([1.0, -2.5, 0.0, float("nan")], dtype=dtype)
            dev_special = special.to("chestnut")
            for zero in (0.0, -0.0):
                expected = special / zero
                actual = (dev_special / zero).cpu()
                assert torch.equal(actual.isnan(), expected.isnan())
                assert torch.equal(actual.isinf(), expected.isinf())
                torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)
        """
    )


def test_mse_loss_dtypes_strides_broadcast_and_empty() -> None:
    _run_in_subprocess(
        """
        import warnings
        import torch.nn.functional as F

        gen = torch.Generator().manual_seed(123)
        tolerances = {
            torch.float32: (1e-5, 1e-6),
            torch.float16: (5e-3, 5e-3),
            torch.bfloat16: (2e-2, 2e-2),
        }
        for dtype, (rtol, atol) in tolerances.items():
            base_pred = torch.randn(4, 3, generator=gen).to(dtype)
            base_target = torch.randn(4, 3, generator=gen).to(dtype)
            bcast_target = torch.randn(3, 1, generator=gen).to(dtype)

            for reduction in ("none", "mean", "sum"):
                # Transposed strided inputs.
                cpu_p = base_pred.clone().t().requires_grad_(True)
                cpu_t = base_target.clone().t()
                cpu_loss = F.mse_loss(cpu_p, cpu_t, reduction=reduction)
                seed_grad = (
                    torch.randn(4, 3, generator=gen).to(dtype).t()
                    if reduction == "none"
                    else torch.tensor(1.25, dtype=dtype)
                )
                cpu_loss.backward(seed_grad)

                dev_p = base_pred.to("chestnut").t().requires_grad_(True)
                dev_t = base_target.to("chestnut").t()
                dev_loss = F.mse_loss(dev_p, dev_t, reduction=reduction)
                dev_loss.backward(seed_grad.to("chestnut"))

                torch.testing.assert_close(
                    dev_loss.detach().cpu(), cpu_loss.detach(), rtol=rtol, atol=atol
                )
                assert cpu_p.grad is not None and dev_p.grad is not None
                torch.testing.assert_close(dev_p.grad.cpu(), cpu_p.grad, rtol=rtol, atol=atol)

                # Broadcasted target (3, 1) against (3, 4).
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
                    cpu_bp = base_pred.t().contiguous().requires_grad_(True)
                    cpu_bloss = F.mse_loss(cpu_bp, bcast_target, reduction=reduction)
                    b_seed = (
                        torch.ones_like(cpu_bloss)
                        if reduction == "none"
                        else torch.tensor(0.75, dtype=dtype)
                    )
                    cpu_bloss.backward(b_seed)

                    dev_bp = base_pred.t().contiguous().to("chestnut").requires_grad_(True)
                    dev_bloss = F.mse_loss(dev_bp, bcast_target.to("chestnut"), reduction=reduction)
                    dev_bloss.backward(b_seed.to("chestnut"))

                torch.testing.assert_close(
                    dev_bloss.detach().cpu(), cpu_bloss.detach(), rtol=rtol, atol=atol
                )
                assert cpu_bp.grad is not None and dev_bp.grad is not None
                torch.testing.assert_close(dev_bp.grad.cpu(), cpu_bp.grad, rtol=rtol, atol=atol)

        # Empty numel == 0: mean is NaN (not inf), sum is 0, backward returns empty grad.
        empty_p = torch.empty((0, 4), dtype=torch.float32, device="chestnut", requires_grad=True)
        empty_t = torch.empty((0, 4), dtype=torch.float32, device="chestnut")
        mean_empty = F.mse_loss(empty_p, empty_t, reduction="mean")
        assert bool(mean_empty.cpu().isnan().item())
        mean_empty.backward()
        assert empty_p.grad is not None and empty_p.grad.shape == (0, 4)
        sum_empty = F.mse_loss(empty_p.detach(), empty_t, reduction="sum")
        torch.testing.assert_close(sum_empty.cpu(), torch.tensor(0.0), rtol=0, atol=0)
        """
    )


def test_max_pool2d_rejects_oversized_kernel_and_excess_padding() -> None:
    _run_in_subprocess(
        """
        import torch.nn.functional as F

        # H=2, pad=0, kernel=3, stride=2: (-1) / 2 truncates to 0 in C++ unless checked first.
        small = torch.ones((1, 1, 2, 2), dtype=torch.float32, device="chestnut")
        with pytest.raises(RuntimeError, match="exceeds the padded input"):
            F.max_pool2d(small, kernel_size=3, stride=2, padding=0)

        padded = torch.ones((1, 1, 4, 4), dtype=torch.float32, device="chestnut")
        with pytest.raises(RuntimeError, match="at most half of kernel size"):
            F.max_pool2d(padded, kernel_size=2, stride=1, padding=2)
        with pytest.raises(RuntimeError, match="at most half of kernel size"):
            F.max_pool2d(padded, kernel_size=(3, 2), stride=1, padding=(1, 2))
        """
    )


def test_ones_like_preserves_memory_format() -> None:
    _run_in_subprocess(
        """
        cpu_cl = torch.zeros(2, 3, 4, 5).to(memory_format=torch.channels_last)
        dev_cl = torch.empty_strided(
            cpu_cl.shape, cpu_cl.stride(), dtype=torch.float32, device="chestnut"
        ).zero_()
        assert dev_cl.is_contiguous(memory_format=torch.channels_last)

        for mf in (None, torch.preserve_format):
            out = (
                torch.ones_like(dev_cl)
                if mf is None
                else torch.ones_like(dev_cl, memory_format=mf)
            )
            expected = (
                torch.ones_like(cpu_cl) if mf is None else torch.ones_like(cpu_cl, memory_format=mf)
            )
            assert out.stride() == expected.stride()
            assert out.is_contiguous(memory_format=torch.channels_last)
            torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)

        contig_out = torch.ones_like(dev_cl, memory_format=torch.contiguous_format)
        assert contig_out.is_contiguous()
        torch.testing.assert_close(contig_out.cpu(), torch.ones(2, 3, 4, 5), rtol=0, atol=0)

        dev_t = torch.zeros(3, 5, device="chestnut").t()
        out_t = torch.ones_like(dev_t)
        assert out_t.stride() == torch.ones_like(torch.zeros(3, 5).t()).stride()
        torch.testing.assert_close(out_t.cpu(), torch.ones(5, 3), rtol=0, atol=0)
        """
    )


def test_copy_broadcast_strided_upload_and_unaligned_untyped_storage() -> None:
    _run_in_subprocess(
        """
        # CPU scalar (including float64) and 1D row broadcast into Chestnut without host expansion.
        dst = torch.zeros((3, 4), dtype=torch.float32, device="chestnut")
        writes_before = len(context.write_calls)
        dst.copy_(torch.tensor(3.5, dtype=torch.float64))
        assert context.write_calls[-1][1] == 4
        assert len(context.write_calls) == writes_before + 1
        torch.testing.assert_close(dst.cpu(), torch.full((3, 4), 3.5), rtol=0, atol=0)

        row = torch.tensor([1.0, -2.0, 3.0, -4.0], dtype=torch.float32)
        dst.copy_(row)
        assert context.write_calls[-1][1] == 16
        torch.testing.assert_close(dst.cpu(), row.expand(3, 4), rtol=0, atol=0)

        with pytest.raises(RuntimeError, match="cannot broadcast"):
            dst.copy_(torch.ones(3))

        # 13-byte UntypedStorage (not divisible by float32's 4-byte element size).
        storage = torch.UntypedStorage(13, device="chestnut")
        raw_u8 = torch.empty(0, dtype=torch.uint8, device="chestnut").set_(storage, 0, (13,), (1,))
        raw_u8.copy_(torch.arange(13, dtype=torch.uint8))

        strided_f32 = torch.empty(0, dtype=torch.float32, device="chestnut").set_(
            storage, 0, (2,), (2,)
        )
        reads_before = len(context.read_calls)
        writes_before = len(context.write_calls)
        strided_f32.copy_(torch.tensor([12.5, -3.25], dtype=torch.float32))
        # Must NOT download and re-upload the 13-byte backing storage.
        assert len(context.read_calls) == reads_before
        assert len(context.write_calls) == writes_before + 1
        assert context.write_calls[-1][1] == 8

        # Neighboring gap bytes [4..8] and trailing odd byte [12] remain untouched.
        u8_after = raw_u8.cpu()
        assert u8_after[4:8].tolist() == [4, 5, 6, 7]
        assert int(u8_after[12].item()) == 12

        # Chestnut -> CPU strided read and broadcast/dtype cast from 13-byte UntypedStorage.
        torch.testing.assert_close(
            strided_f32.cpu(), torch.tensor([12.5, -3.25], dtype=torch.float32), rtol=0, atol=0
        )
        cpu_bcast = torch.empty((3, 2), dtype=torch.float64)
        cpu_bcast.copy_(strided_f32)
        torch.testing.assert_close(
            cpu_bcast,
            torch.tensor([12.5, -3.25], dtype=torch.float64).expand(3, 2),
            rtol=0,
            atol=0,
        )

        # Strided non-compute dtype (float64) on odd 25-byte UntypedStorage transfers cleanly.
        storage_25 = torch.UntypedStorage(25, device="chestnut")
        strided_f64 = torch.empty(0, dtype=torch.float64, device="chestnut").set_(
            storage_25, 0, (2,), (2,)
        )
        strided_f64.copy_(torch.tensor([1.25, -4.5], dtype=torch.float64))
        torch.testing.assert_close(
            strided_f64.cpu(), torch.tensor([1.25, -4.5], dtype=torch.float64), rtol=0, atol=0
        )
        """
    )


def test_legacy_fake_context_without_read_va_into() -> None:
    _run_in_subprocess(
        """
        # Default FakeContext in _FAKE_CONTEXT raises AssertionError inside __getattr__,
        # proving PyObject_GenericGetAttr probes read_va_into without invoking __getattr__.
        observed_views: list[tuple[bool, str, int, int]] = []
        orig_write = context.write_va

        def check_write_view(va: int, data: object) -> None:
            assert isinstance(data, memoryview)
            observed_views.append((data.readonly, data.format, data.ndim, len(data.obj)))
            orig_write(va, data)

        context.write_va = check_write_view
        reads_before = len(context.read_calls)
        src = torch.tensor([1.5, -2.25, 3.75], dtype=torch.float32)
        dev = src.to("chestnut")
        assert observed_views == [(True, "B", 1, 12)]
        roundtrip = dev.cpu()
        assert len(context.read_calls) == reads_before + 1
        torch.testing.assert_close(roundtrip, src, rtol=0, atol=0)

        # MiniFakeContext returns lambda *a, **kw: None from __getattr__; py::getattr would
        # call that lambda for read_va_into and receive None instead of falling back to read_va.
        class MiniFakeContext:
            def __init__(self) -> None:
                self.bufs: dict[int, bytearray] = {}
                self.next_va = VIRTUAL_ADDRESS_BASE
                self.read_va_calls = 0

            def allocate(self, nbytes: int) -> int:
                va = self.next_va
                self.next_va += 4096
                self.bufs[va] = bytearray(nbytes)
                return va

            def free(self, va: int) -> None:
                self.bufs.pop(va, None)

            def read_va(self, va: int, nbytes: int) -> bytes:
                self.read_va_calls += 1
                return bytes(self.bufs[va][:nbytes])

            def write_va(self, va: int, data: memoryview) -> None:
                self.bufs[va][: len(data)] = data

            def __getattr__(self, name: str):
                return lambda *a, **kw: None

        mini = MiniFakeContext()
        register_device(mini)
        mini_dev = torch.tensor([9.0, -4.0], dtype=torch.float32).to("chestnut")
        torch.testing.assert_close(mini_dev.cpu(), torch.tensor([9.0, -4.0]), rtol=0, atol=0)
        assert mini.read_va_calls == 1
        """
    )


def test_zero_copy_read_va_into_dispatch_buffer_protocol_and_count_validation() -> None:
    _run_in_subprocess(
        """
        import ctypes

        class ZeroCopyContext(FakeContext):
            def __init__(self) -> None:
                super().__init__()
                self.read_into_calls: list[tuple[int, int]] = []
                self.exporters: list[object] = []
                self.override_return: object | None = None

            def read_va(self, va: int, nbytes: int) -> bytes:
                raise AssertionError("legacy read_va must not run when read_va_into is defined")

            def write_va(self, va: int, data: object) -> None:
                assert isinstance(data, memoryview)
                assert data.readonly is True
                assert data.format == "B"
                assert data.ndim == 1
                exporter = data.obj
                assert exporter is not None
                assert len(exporter) == len(data)
                with pytest.raises((BufferError, TypeError)):
                    (ctypes.c_ubyte * max(1, len(data))).from_buffer(exporter)
                self.exporters.append(exporter)
                super().write_va(va, data)

            def read_va_into(self, va: int, buffer: object) -> object:
                assert isinstance(buffer, memoryview)
                assert buffer.readonly is False
                assert buffer.format == "B"
                assert buffer.ndim == 1
                exporter = buffer.obj
                assert exporter is not None
                assert len(exporter) == len(buffer)
                self.exporters.append(exporter)
                nbytes = len(buffer)
                self.read_into_calls.append((va, nbytes))
                storage, offset = self._find_storage(va, nbytes)
                buffer[:] = storage[offset : offset + nbytes]
                if self.override_return is not None:
                    return self.override_return
                return nbytes

        zc = ZeroCopyContext()
        register_device(zc)

        # Sliced CPU source & sliced CPU destination with nonzero storage_offset.
        cpu_src_full = torch.tensor([-99.0, 1.25, 2.5, 3.75, -88.0], dtype=torch.float32)
        dev_slice_test = cpu_src_full[1:4].to("chestnut")
        cpu_dst_full = torch.full((6,), 77.0, dtype=torch.float32)
        cpu_dst_full[2:5].copy_(dev_slice_test)
        torch.testing.assert_close(
            cpu_dst_full,
            torch.tensor([77.0, 77.0, 1.25, 2.5, 3.75, 77.0], dtype=torch.float32),
            rtol=0,
            atol=0,
        )

        # Non-contiguous / dtype-cast D2H + strided non-compute float64 H2D & D2H.
        cpu_strided = torch.zeros((2, 3), dtype=torch.float64)
        cpu_strided[:, ::2].copy_(torch.tensor([[1.0, 2.0], [3.0, 4.0]], device="chestnut"))
        torch.testing.assert_close(
            cpu_strided,
            torch.tensor([[1.0, 0.0, 2.0], [3.0, 0.0, 4.0]], dtype=torch.float64),
            rtol=0,
            atol=0,
        )

        storage_f64 = torch.UntypedStorage(32, device="chestnut")
        strided_f64 = torch.empty(0, dtype=torch.float64, device="chestnut").set_(
            storage_f64, 0, (2,), (2,)
        )
        strided_f64.copy_(torch.tensor([6.5, -7.25], dtype=torch.float64))
        torch.testing.assert_close(
            strided_f64.cpu(), torch.tensor([6.5, -7.25], dtype=torch.float64), rtol=0, atol=0
        )

        # Every ScopedStorageBufferObject exporter is closed once copy_ returns.
        assert len(zc.exporters) >= 4
        for exporter in zc.exporters:
            with pytest.raises(BufferError):
                len(exporter)
            with pytest.raises(BufferError):
                memoryview(exporter)

        for bad_return in (11, 13, True, "12"):
            zc.override_return = bad_return
            with pytest.raises(RuntimeError, match="read_va_into"):
                _ = dev_slice_test.cpu()
        zc.override_return = None
        torch.testing.assert_close(
            dev_slice_test.cpu(), torch.tensor([1.25, 2.5, 3.75]), rtol=0, atol=0
        )
        """
    )


def test_copy_rejects_retained_memoryview_and_retained_subslice_without_uaf() -> None:
    _run_in_subprocess(
        """
        import gc
        import struct

        expected_first_word = struct.pack("<f", 42.5)

        class RetainingContext(FakeContext):
            def __init__(self) -> None:
                super().__init__()
                self.mode = "normal"
                self.saved: list[memoryview] = []

            def write_va(self, va: int, data: memoryview) -> None:
                super().write_va(va, data)
                if self.mode == "retain_view":
                    self.saved.append(data)
                elif self.mode == "retain_subslice":
                    self.saved.append(data[:4])
                elif self.mode == "exception_with_subslice":
                    sub = data[:4]
                    assert bytes(sub) == expected_first_word
                    raise ValueError("injected write_va failure")

            def read_va_into(self, va: int, buffer: memoryview) -> int:
                nbytes = len(buffer)
                storage, offset = self._find_storage(va, nbytes)
                buffer[:] = storage[offset : offset + nbytes]
                if self.mode == "retain_read_view":
                    self.saved.append(buffer)
                elif self.mode == "retain_read_subslice":
                    self.saved.append(buffer[:4])
                elif self.mode == "exception_with_read_subslice":
                    sub = buffer[:4]
                    assert bytes(sub) == expected_first_word
                    raise ValueError("injected read_va_into failure")
                return nbytes

        rc = RetainingContext()
        register_device(rc)
        seeded_dev = torch.tensor([42.5, -1.0, 2.0, 3.0], dtype=torch.float32).to("chestnut")

        # 1. Retained top-level memoryview on write_va and read_va_into.
        rc.mode = "retain_view"
        with pytest.raises(RuntimeError, match="retained a memoryview after returning"):
            _ = torch.tensor([42.5, 1.0, 2.0, 3.0], dtype=torch.float32).to("chestnut")
        assert len(rc.saved) == 1
        with pytest.raises(ValueError):
            _ = rc.saved[0][0]
        rc.saved.clear()

        rc.mode = "retain_read_view"
        with pytest.raises(RuntimeError, match="retained a memoryview after returning"):
            _ = seeded_dev.cpu()
        assert len(rc.saved) == 1
        with pytest.raises(ValueError):
            _ = rc.saved[0][0]
        rc.saved.clear()

        # 2. Retained subslice (data[:4]): deterministic RuntimeError AND c10::Storage stays pinned.
        rc.mode = "retain_subslice"
        with pytest.raises(RuntimeError, match="retained a memoryview after returning"):
            _ = torch.tensor([42.5, 5.0, 6.0, 7.0], dtype=torch.float32).to("chestnut")
        gc.collect()
        _ = [bytearray(4096) for _ in range(32)]
        assert bytes(rc.saved[0]) == expected_first_word
        rc.saved[0].release()
        rc.saved.clear()
        gc.collect()

        rc.mode = "retain_read_subslice"
        with pytest.raises(RuntimeError, match="retained a memoryview after returning"):
            _ = seeded_dev.cpu()
        gc.collect()
        _ = [bytearray(4096) for _ in range(32)]
        assert bytes(rc.saved[0]) == expected_first_word
        rc.saved[0].release()
        rc.saved.clear()
        gc.collect()

        # 3. Exception traceback holding local subslice outliving C++ copy_ stack frame.
        rc.mode = "exception_with_subslice"
        with pytest.raises(ValueError, match="injected write_va failure") as write_exc:
            _ = torch.tensor([42.5, 9.0, 10.0, 11.0], dtype=torch.float32).to("chestnut")
        gc.collect()
        tb = write_exc.tb
        while tb is not None and "sub" not in tb.tb_frame.f_locals:
            tb = tb.tb_next
        assert tb is not None
        assert bytes(tb.tb_frame.f_locals["sub"]) == expected_first_word
        tb.tb_frame.f_locals["sub"].release()
        del tb, write_exc

        rc.mode = "exception_with_read_subslice"
        with pytest.raises(ValueError, match="injected read_va_into failure") as read_exc:
            _ = seeded_dev.cpu()
        gc.collect()
        tb = read_exc.tb
        while tb is not None and "sub" not in tb.tb_frame.f_locals:
            tb = tb.tb_next
        assert tb is not None
        assert bytes(tb.tb_frame.f_locals["sub"]) == expected_first_word
        tb.tb_frame.f_locals["sub"].release()
        del tb, read_exc

        rc.mode = "normal"
        torch.testing.assert_close(
            seeded_dev.cpu(), torch.tensor([42.5, -1.0, 2.0, 3.0]), rtol=0, atol=0
        )
        """
    )
