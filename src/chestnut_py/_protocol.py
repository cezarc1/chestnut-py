from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    import torch

    from chestnut_runtime import (
        AmdCompactSpec,
        AmdConvSpec,
        AmdCustomLaunchSpec,
        AmdElementwiseDType,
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
    from chestnut_runtime.gpu_telemetry import DeviceTelemetry


class MemoryContext(Protocol):
    def allocate(self, nbytes: int) -> int: ...

    def free(self, va: int) -> None: ...

    def write_va(self, va: int, data: "ReadableBuffer") -> None: ...

    def read_va(self, va: int, nbytes: int) -> bytes: ...

    def read_va_into(self, va: int, buffer: "WritableBuffer") -> int: ...

    def record_event(self) -> int: ...

    def is_capturing(self) -> bool: ...

    def refuse_in_capture(self, call: str) -> None: ...

    def capture_error_word(self) -> object | None: ...

    def set_capture_error_word(self, va: int, owner: object) -> None: ...

    def empty_cache(self) -> None: ...

    def read_telemetry(self) -> "DeviceTelemetry": ...

    def event_query(self, token: int) -> bool: ...

    def event_wait(self, token: int) -> None: ...

    def synchronize(self) -> None: ...

    def query(self) -> bool: ...

    def run_amd_elementwise(  # noqa: PLR0913, PLR0917 - explicit native dispatch contract
        self,
        operation: "AmdElementwiseOperation",
        input_a_va: int,
        input_b_va: int | None,
        output_va: int,
        element_count: int,
        alpha: float = 1.0,
        dtype: "AmdElementwiseDType" = ...,
    ) -> object: ...

    def run_amd_random(
        self,
        operation: "AmdElementwiseOperation",
        output_va: int,
        element_count: int,
        spec: "AmdRandomSpec",
    ) -> None: ...

    def run_amd_matmul(
        self,
        input_a_va: int,
        input_b_va: int,
        output_va: int,
        spec: "AmdMatmulSpec",
    ) -> object: ...

    def run_amd_row_add(
        self,
        input_a_va: int,
        input_b_va: int,
        output_va: int,
        spec: "AmdMatmulSpec",
        alpha: float = 1.0,
    ) -> object: ...

    def run_amd_column_sum(
        self,
        input_a_va: int,
        output_va: int,
        spec: "AmdMatmulSpec",
    ) -> object: ...

    def run_amd_conv2d(
        self,
        input_va: int,
        weight_va: int,
        output_va: int,
        spec: "AmdConvSpec",
    ) -> object: ...

    def run_amd_max_pool(self, input_va: int, output_va: int, spec: "AmdConvSpec") -> object: ...

    def run_amd_max_pool_with_indices(
        self,
        input_va: int,
        output_va: int,
        indices_va: int,
        spec: "AmdConvSpec",
    ) -> object: ...

    def run_amd_avg_pool(self, input_va: int, output_va: int, spec: "AmdConvSpec") -> object: ...

    def run_amd_generic(  # noqa: PLR0913, PLR0917 - explicit native dispatch contract
        self,
        operation: int,
        sizes: tuple[int, ...],
        output: "tuple[int, AmdElementwiseDType, tuple[int, ...]]",
        inputs: "tuple[tuple[int, AmdElementwiseDType, tuple[int, ...]] | None, ...]",
        scalars: tuple[int | float, int | float] = (1, 0),
        extras: tuple[int, int, int, int] = (0, 0, 0, -1),
    ) -> object: ...

    def run_amd_wmma_matmul(  # noqa: PLR0913 - three operands plus the output dtype
        self,
        dtype: "AmdElementwiseDType",
        sizes: tuple[int, int, int, int],
        a: tuple[int, tuple[int, int, int]],
        b: tuple[int, tuple[int, int, int]],
        c: tuple[int, tuple[int, int, int]],
        *,
        out_dtype: "AmdElementwiseDType | None" = None,
    ) -> object: ...

    def run_amd_gemv(  # noqa: PLR0913 - dtype, sizes and three buffers
        self,
        dtype: "AmdElementwiseDType",
        sizes: tuple[int, int],
        w_va: int,
        x_va: int,
        y_va: int,
        *,
        out_dtype: "AmdElementwiseDType | None" = None,
    ) -> object: ...

    def run_amd_rows_matmul(  # noqa: PLR0913 - dtype, sizes and three buffers
        self,
        dtype: "AmdElementwiseDType",
        sizes: tuple[int, int, int],
        x_va: int,
        w_va: int,
        y_va: int,
        *,
        out_dtype: "AmdElementwiseDType | None" = None,
    ) -> object: ...

    def run_amd_fp32_matmul(  # noqa: PLR0913 - three operands plus optional 1D bias
        self,
        sizes: tuple[int, int, int, int],
        a: tuple[int, tuple[int, int, int]],
        b: tuple[int, tuple[int, int, int]],
        c: tuple[int, tuple[int, int, int]],
        *,
        bias_va: int = 0,
        bias_stride: int = 1,
    ) -> object: ...

    def run_amd_reduce(  # noqa: PLR0913, PLR0917 - explicit native dispatch contract
        self,
        operation: int,
        sizes: tuple[int, ...],
        output: "tuple[int, AmdElementwiseDType, tuple[int, ...]]",
        source: "tuple[int, AmdElementwiseDType, tuple[int, ...]]",
        extent: int,
        stride: int,
        *,
        splits: int = 1,
        out_aux_va: int = 0,
        in1_va: int = 0,
    ) -> object: ...

    def run_amd_scan(self, spec: "AmdScanSpec") -> object: ...

    def run_amd_compact(self, spec: "AmdCompactSpec") -> object: ...

    def run_amd_sort(self, spec: "AmdSortSpec") -> object: ...

    def run_amd_scatter(self, spec: "AmdScatterSpec") -> object: ...

    def run_amd_im2col(self, spec: "AmdIm2ColAnySpec") -> object: ...

    def run_amd_custom_kernel(self, spec: "AmdCustomLaunchSpec") -> None: ...

    def run_amd_spec_operation(  # noqa: PLR0913, PLR0917 - explicit native dispatch contract
        self,
        operation: "AmdElementwiseOperation",
        input_a_va: int,
        input_b_va: int | None,
        output_va: int,
        spec: "AmdMatmulSpec | AmdConvSpec",
        alpha: float = 1.0,
    ) -> object: ...

    def run_amd_batch_norm(
        self,
        input_va: int,
        packed_va: int,
        output_va: int,
        spec: "AmdConvSpec",
        epsilon: float,
    ) -> object: ...


class _NativeExtension(Protocol):
    def set_context(self, context: MemoryContext) -> None: ...

    def clear_context(self) -> None: ...

    def has_current_process_context(self) -> bool: ...

    def tensor_context(self, tensor: "torch.Tensor") -> MemoryContext: ...

    def is_available(self) -> bool: ...

    def device_count(self) -> int: ...

    def current_device(self) -> int: ...

    def set_device(self, device: int) -> None: ...

    def synchronize(self) -> None: ...

    def manual_seed_all(self, seed: int) -> None: ...

    def get_rng_state(self) -> "torch.Tensor": ...

    def set_rng_state(self, state: "torch.Tensor") -> None: ...

    def reserve_rng_state(self, count: int) -> tuple[int, int]: ...


__all__ = ["MemoryContext", "_NativeExtension"]
