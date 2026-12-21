import struct
from typing import TYPE_CHECKING

import torch

from chestnut_pci.usb_session import _open_byte_view
from chestnut_runtime import (
    AMD_CUSTOM_MAX_IMAGE_BYTES,
    AllocationNotFoundError,
    AmdCustomLaunchSpec,
    AmdElementwiseDType,
    AmdElementwiseOperation,
    MemoryAccessBoundsError,
    StreamCaptureError,
    validate_custom_launch_spec,
)
from chestnut_runtime.amd_gemv import AmdGemvSpec, gemv_output_dtype, validate_gemv_spec
from chestnut_runtime.amd_matmul import (
    AmdFp32MatmulSpec,
    AmdMatmulOperand,
    AmdWmmaMatmulSpec,
    validate_fp32_matmul_spec,
    validate_wmma_matmul_spec,
    wmma_output_dtype,
)
from chestnut_runtime.amd_rows_matmul import (
    AmdRowsMatmulSpec,
    rows_matmul_output_dtype,
    validate_rows_matmul_spec,
)
from chestnut_runtime.amd_vm import VIRTUAL_ADDRESS_BASE
from tests.fakes.coverage_reference import CoverageReference
from tests.fakes.generic_reference import GenericReference

if TYPE_CHECKING:
    from collections.abc import Callable

    from chestnut_runtime import (
        AmdCompactSpec,
        AmdIm2ColAnySpec,
        AmdMatmulSpec,
        AmdScanSpec,
        AmdScatterSpec,
        AmdSortSpec,
        ReadableBuffer,
        WritableBuffer,
    )


_TORCH_DTYPES = {
    AmdElementwiseDType.BF16: torch.bfloat16,
    AmdElementwiseDType.FP16: torch.float16,
    AmdElementwiseDType.FP32: torch.float32,
}


class FakeMemoryContext:
    def __init__(self) -> None:
        self.storage: dict[int, bytearray] = {}
        self.elementwise_calls: list[AmdElementwiseOperation] = []
        self.wmma_calls: list[AmdWmmaMatmulSpec] = []
        self.fp32_matmul_calls: list[AmdFp32MatmulSpec] = []
        self.gemv_calls: list[AmdGemvSpec] = []
        self.rows_matmul_calls: list[AmdRowsMatmulSpec] = []
        self.custom_launches: list[AmdCustomLaunchSpec] = []
        self.captured_custom_launches: list[AmdCustomLaunchSpec] = []
        self._next_va = VIRTUAL_ADDRESS_BASE
        self.generic = GenericReference(self._load, self._store)
        self.coverage = CoverageReference(self._load, self._store)

    def allocate(self, nbytes: int) -> int:
        va = self._next_va
        self._next_va += max(256, (nbytes + 255) & ~255)
        self.storage[va] = bytearray(nbytes)
        return va

    def free(self, va: int) -> None:
        self.storage.pop(va, None)

    def _find(self, va: int, nbytes: int) -> tuple[bytearray, int]:
        for base, storage in self.storage.items():
            offset = va - base
            if offset >= 0 and offset + nbytes <= len(storage):
                return storage, offset
        msg = f"unknown fake allocation at {va:#x} for {nbytes} bytes"
        raise KeyError(msg)

    def _check_span(self, va: int, nbytes: int) -> None:
        for base, storage in self.storage.items():
            offset = va - base
            if 0 <= offset < len(storage):
                if nbytes > len(storage) - offset:
                    raise MemoryAccessBoundsError(va, nbytes, len(storage) - offset)
                return
        raise AllocationNotFoundError(va)

    def _load(self, va: int, nbytes: int) -> bytes:
        storage, offset = self._find(va, nbytes)
        return bytes(storage[offset : offset + nbytes])

    def _store(self, va: int, data: "ReadableBuffer") -> None:
        with _open_byte_view(data, writable=False) as view:
            nbytes = view.nbytes
            storage, offset = self._find(va, nbytes)
            if nbytes:
                storage[offset : offset + nbytes] = view

    def read_va(self, va: int, nbytes: int) -> bytes:
        return self._load(va, nbytes)

    def read_va_into(self, va: int, buffer: "WritableBuffer") -> int:
        with _open_byte_view(buffer, writable=True) as view:
            nbytes = view.nbytes
            payload = self.read_va(va, nbytes)
            if nbytes:
                view[:] = payload
            return nbytes

    def write_va(self, va: int, data: "ReadableBuffer") -> None:
        self._store(va, data)

    def synchronize(self) -> None:
        pass

    def query(self) -> bool:
        return True

    def record_event(self) -> int:
        return 0

    def event_query(self, token: int) -> bool:
        del token
        return True

    def event_wait(self, token: int) -> None:
        del token

    def is_capturing(self) -> bool:
        return False

    def refuse_in_capture(self, call: str) -> None:
        if self.is_capturing():
            msg = f"{call} is not allowed while capturing a graph"
            raise StreamCaptureError(msg)

    def run_amd_generic(self, *args: object, **kwargs: object) -> None:
        self.generic.run(*args, **kwargs)  # ty: ignore[invalid-argument-type]

    def run_amd_reduce(self, *args: object, **kwargs: object) -> None:
        self.generic.run_reduce(*args, **kwargs)  # ty: ignore[invalid-argument-type]

    def run_amd_scan(self, spec: "AmdScanSpec") -> None:
        self.coverage.run_scan(spec)

    def run_amd_compact(self, spec: "AmdCompactSpec") -> None:
        self.coverage.run_compact(spec)

    def run_amd_sort(self, spec: "AmdSortSpec") -> None:
        self.coverage.run_sort(spec)

    def run_amd_scatter(self, spec: "AmdScatterSpec") -> None:
        self.coverage.run_scatter(spec)

    def run_amd_im2col(self, spec: "AmdIm2ColAnySpec") -> None:
        self.coverage.run_im2col(spec)

    def run_amd_custom_kernel(
        self,
        spec: AmdCustomLaunchSpec,
        *,
        evaluator: "Callable[[], None] | None" = None,
    ) -> None:
        max_image_bytes = None if self.is_capturing() else AMD_CUSTOM_MAX_IMAGE_BYTES
        spans = validate_custom_launch_spec(spec, max_image_bytes=max_image_bytes)
        for va, nbytes in spans:
            self._check_span(va, nbytes)
        self.custom_launches.append(spec)
        if self.is_capturing():
            self.captured_custom_launches.append(spec)
            return
        if evaluator is not None:
            evaluator()

    def run_amd_elementwise(  # noqa: PLR0913, PLR0917 - mirrors MemoryContext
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
        self.elementwise_calls.append(operation)
        size = dtype.element_size
        fmt = f"<{element_count}{'f' if dtype is AmdElementwiseDType.FP32 else 'e'}"
        left = struct.unpack(fmt, self._load(input_a_va, size * element_count))
        right = (
            left
            if input_b_va is None
            else struct.unpack(fmt, self._load(input_b_va, size * element_count))
        )
        if operation is AmdElementwiseOperation.SUM:
            self._store(output_va, struct.pack("<f", sum(left)))
            return
        kernels: dict[AmdElementwiseOperation, Callable[[float, float], float]] = {
            AmdElementwiseOperation.ADD: lambda a, b: a + alpha * b,
            AmdElementwiseOperation.MUL: lambda a, b: a * b,
            AmdElementwiseOperation.RELU: lambda a, _b: max(a, 0.0),
        }
        values = [kernels[operation](a, b) for a, b in zip(left, right, strict=True)]
        self._store(output_va, struct.pack(fmt, *values))

    def run_amd_matmul(
        self, input_a_va: int, input_b_va: int, output_va: int, spec: "AmdMatmulSpec"
    ) -> None:
        a_count, b_count = spec.input_a_element_count, spec.input_b_element_count
        left = struct.unpack(f"<{a_count}f", self._load(input_a_va, 4 * a_count))
        right = struct.unpack(f"<{b_count}f", self._load(input_b_va, 4 * b_count))
        values = [
            sum(
                left[row * spec.a_stride0 + k * spec.a_stride1]
                * right[k * spec.b_stride0 + column * spec.b_stride1]
                for k in range(spec.k)
            )
            for row in range(spec.m)
            for column in range(spec.n)
        ]
        self._store(output_va, struct.pack(f"<{spec.m * spec.n}f", *values))

    def run_amd_wmma_matmul(  # noqa: PLR0913 - three operands plus the output dtype
        self,
        dtype: AmdElementwiseDType,
        sizes: tuple[int, int, int, int],
        a: tuple[int, tuple[int, int, int]],
        b: tuple[int, tuple[int, int, int]],
        c: tuple[int, tuple[int, int, int]],
        *,
        out_dtype: AmdElementwiseDType | None = None,
    ) -> None:
        batch, m, n, k = sizes
        operands = (AmdMatmulOperand(va, tuple(strides)) for va, strides in (a, b, c))
        spec = AmdWmmaMatmulSpec(dtype, batch, m, n, k, *operands, out_dtype)
        spans = validate_wmma_matmul_spec(spec)
        self.wmma_calls.append(spec)
        torch_dtype = _TORCH_DTYPES[dtype]

        def view(
            span: tuple[int, int], operand: AmdMatmulOperand, shape: tuple[int, ...]
        ) -> torch.Tensor:
            raw = torch.frombuffer(bytearray(self._load(*span)), dtype=torch_dtype)
            return raw.as_strided(shape, operand.strides)

        left = view(spans[0], spec.a, (batch, m, k)).float()
        right = view(spans[1], spec.b, (batch, k, n)).float()
        out_torch_dtype = _TORCH_DTYPES[wmma_output_dtype(spec)]
        output_raw = torch.frombuffer(bytearray(self._load(*spans[2])), dtype=out_torch_dtype)
        output_raw.as_strided((batch, m, n), spec.c.strides).copy_(
            (left @ right).to(out_torch_dtype)
        )
        self._store(spec.c.va, output_raw.view(torch.uint8).numpy().tobytes())

    def run_amd_gemv(  # noqa: PLR0913 - mirrors MemoryContext
        self,
        dtype: AmdElementwiseDType,
        sizes: tuple[int, int],
        w_va: int,
        x_va: int,
        y_va: int,
        *,
        out_dtype: AmdElementwiseDType | None = None,
    ) -> None:
        # The kernel's contract: FP32 products and sums, one rounding to the output dtype.
        n, k = sizes
        spec = AmdGemvSpec(dtype, n, k, w_va, x_va, y_va, out_dtype)
        w_span, x_span, y_span = validate_gemv_spec(spec)
        self.gemv_calls.append(spec)
        torch_dtype = _TORCH_DTYPES[dtype]
        weights = torch.frombuffer(bytearray(self._load(*w_span)), dtype=torch_dtype)
        x = torch.frombuffer(bytearray(self._load(*x_span)), dtype=torch_dtype)
        product = weights.float().reshape(n, k) @ x.float()
        output = product.to(_TORCH_DTYPES[gemv_output_dtype(spec)])
        self._store(y_span[0], output.view(torch.uint8).numpy().tobytes())

    def run_amd_rows_matmul(  # noqa: PLR0913 - mirrors MemoryContext
        self,
        dtype: AmdElementwiseDType,
        sizes: tuple[int, int, int],
        x_va: int,
        w_va: int,
        y_va: int,
        *,
        out_dtype: AmdElementwiseDType | None = None,
    ) -> None:
        # The kernel's contract: 16-bit operands, FP32 products and sums, one rounding to the
        # output dtype.
        m, n, k = sizes
        spec = AmdRowsMatmulSpec(dtype, m, n, k, x_va, w_va, y_va, out_dtype)
        x_span, w_span, y_span = validate_rows_matmul_spec(spec)
        self.rows_matmul_calls.append(spec)
        torch_dtype = _TORCH_DTYPES[dtype]
        x = torch.frombuffer(bytearray(self._load(*x_span)), dtype=torch_dtype)
        weights = torch.frombuffer(bytearray(self._load(*w_span)), dtype=torch_dtype)
        product = x.float().reshape(m, k) @ weights.float().reshape(n, k).T
        output = product.to(_TORCH_DTYPES[rows_matmul_output_dtype(spec)])
        self._store(y_span[0], output.contiguous().view(torch.uint8).numpy().tobytes())

    def run_amd_fp32_matmul(  # noqa: PLR0913 - three operands plus optional 1D bias
        self,
        sizes: tuple[int, int, int, int],
        a: tuple[int, tuple[int, int, int]],
        b: tuple[int, tuple[int, int, int]],
        c: tuple[int, tuple[int, int, int]],
        *,
        bias_va: int = 0,
        bias_stride: int = 1,
    ) -> None:
        batch, m, n, k = sizes
        operands = (AmdMatmulOperand(va, tuple(strides)) for va, strides in (a, b, c))
        spec = AmdFp32MatmulSpec(
            batch, m, n, k, *operands, bias_va=int(bias_va), bias_stride=int(bias_stride)
        )
        spans = validate_fp32_matmul_spec(spec)
        self.fp32_matmul_calls.append(spec)

        def view(
            span: tuple[int, int], operand: AmdMatmulOperand, shape: tuple[int, ...]
        ) -> torch.Tensor:
            raw = torch.frombuffer(bytearray(self._load(*span)), dtype=torch.float32)
            return raw.as_strided(shape, operand.strides)

        left = view(spans[1], spec.a, (batch, m, k))
        right = view(spans[2], spec.b, (batch, k, n))
        product = left @ right
        if spec.bias_va != 0:
            bias_raw = torch.frombuffer(bytearray(self._load(*spans[3])), dtype=torch.float32)
            bias_view = bias_raw.as_strided((n,), (spec.bias_stride,))
            product = product + bias_view.reshape(1, 1, n)
        output_raw = torch.frombuffer(bytearray(self._load(*spans[0])), dtype=torch.float32)
        output_raw.as_strided((batch, m, n), spec.c.strides).copy_(product)
        self._store(spec.c.va, output_raw.view(torch.uint8).numpy().tobytes())

    def run_amd_column_sum(self, input_va: int, output_va: int, spec: "AmdMatmulSpec") -> None:
        count = (spec.m - 1) * spec.a_stride0 + (spec.n - 1) * spec.a_stride1 + 1
        values = struct.unpack(f"<{count}f", self._load(input_va, 4 * count))
        sums = [
            sum(values[row * spec.a_stride0 + column * spec.a_stride1] for row in range(spec.m))
            for column in range(spec.n)
        ]
        self._store(output_va, struct.pack(f"<{spec.n}f", *sums))

    def __getattr__(self, name: str) -> "Callable[..., object]":

        def unsupported(*args: object, **kwargs: object) -> object:
            del args, kwargs
            msg = f"unexpected fake-context call: {name}"
            raise AssertionError(msg)

        return unsupported
