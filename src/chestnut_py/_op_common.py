import functools
from typing import TYPE_CHECKING, TypeAlias, TypeGuard

import torch

from chestnut_py import _tensor_context
from chestnut_runtime import AmdElementwiseDType, AmdGenericOperation
from chestnut_runtime.stream_trace import launch_label

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from chestnut_py import MemoryContext

Scalar: TypeAlias = bool | int | float
Operand: TypeAlias = tuple[int, AmdElementwiseDType, tuple[int, ...]]

RUNTIME_DTYPES: dict[torch.dtype, AmdElementwiseDType] = {
    torch.float32: AmdElementwiseDType.FP32,
    torch.float16: AmdElementwiseDType.FP16,
    torch.bfloat16: AmdElementwiseDType.BF16,
    torch.int64: AmdElementwiseDType.INT64,
    torch.int32: AmdElementwiseDType.INT32,
    torch.uint8: AmdElementwiseDType.UINT8,
    torch.bool: AmdElementwiseDType.BOOL,
}
SCALAR_UNPACK_FORMATS: dict[torch.dtype, str] = {
    torch.float32: "<f",
    torch.float16: "<e",
    torch.bfloat16: "<H",
    torch.int64: "<q",
    torch.int32: "<i",
    torch.uint8: "<B",
    torch.bool: "<?",
}
REDUCED_FLOATS: tuple[torch.dtype, torch.dtype] = (torch.float16, torch.bfloat16)


def is_chestnut_tensor(value: object) -> TypeGuard[torch.Tensor]:
    return isinstance(value, torch.Tensor) and value.device.type == "chestnut"


def check_chestnut(*operands: object) -> None:
    if not any(is_chestnut_tensor(item) for item in operands):
        msg = "chestnut binary operations need a Chestnut tensor operand"
        raise TypeError(msg)


def context_for(tensor: torch.Tensor) -> "MemoryContext":
    return _tensor_context(tensor)


def dtype_to_runtime(tensor: torch.Tensor) -> AmdElementwiseDType:
    try:
        return RUNTIME_DTYPES[tensor.dtype]
    except KeyError:
        msg = f"chestnut generic kernels do not support dtype {tensor.dtype}"
        raise NotImplementedError(msg) from None


def operand(tensor: torch.Tensor, strides: "Sequence[int]") -> Operand:
    return tensor.data_ptr(), dtype_to_runtime(tensor), tuple(strides)


def broadcast_strides(tensor: torch.Tensor, sizes: "Sequence[int]") -> tuple[int, ...]:
    lead = len(sizes) - tensor.dim()
    strides = [0] * len(sizes)
    for dim in range(tensor.dim()):
        if tensor.size(dim) != 1 or sizes[lead + dim] == 1:
            strides[lead + dim] = tensor.stride(dim)
    return tuple(strides)


def is_host_scalar(value: object) -> bool:
    if isinstance(value, torch.Tensor):
        return value.device.type == "cpu" and value.dim() == 0
    return isinstance(value, (bool, int, float))


def scalar_value(value: object) -> Scalar:
    if isinstance(value, torch.Tensor):
        return value.item()
    if isinstance(value, (bool, int, float)):
        return value
    msg = f"chestnut expected a scalar, got {type(value).__name__}"
    raise TypeError(msg)


def clean_scalar(value: object) -> int | float:
    scalar = scalar_value(value)
    return int(scalar) if isinstance(scalar, bool) else scalar


def run_generic(
    op: AmdGenericOperation,
    output: torch.Tensor,
    inputs: "Sequence[Operand | None]",
    scalars: tuple[int | float, int | float] = (1, 0),
    extras: tuple[int, int, int, int] = (0, 0, 0, -1),
) -> torch.Tensor:
    if output.numel() == 0:
        return output
    context_for(output).run_amd_generic(
        int(op),
        tuple(output.shape),
        operand(output, output.stride()),
        tuple(inputs),
        (clean_scalar(scalars[0]), clean_scalar(scalars[1])),
        extras,
    )
    return output


def fill_(self: torch.Tensor, value: object) -> torch.Tensor:
    return run_generic(AmdGenericOperation.FILL, self, (), (clean_scalar(value), 0))


def device_tensor(
    value: object, device: torch.device, dtype: torch.dtype | None = None
) -> torch.Tensor:
    if is_chestnut_tensor(value):
        return value
    if isinstance(value, torch.Tensor) and value.dim() != 0:
        msg = f"chestnut operands must be Chestnut tensors, got a {value.device} tensor"
        raise RuntimeError(msg)
    host = value if isinstance(value, torch.Tensor) else torch.tensor(value)
    if dtype is None:
        dtype = (
            host.dtype
            if host.dtype in RUNTIME_DTYPES
            else (torch.get_default_dtype() if host.is_floating_point() else torch.int64)
        )
    # FILL keeps 0-D host scalars off the host-write path so graph capture can record them.
    return fill_(torch.empty((), dtype=dtype, device=device), host.item())


def allocate_out(
    out: torch.Tensor | None,
    sizes: "Sequence[int]",
    dtype: torch.dtype,
    device: torch.device,
    computed: torch.dtype,
) -> torch.Tensor:
    if out is None:
        return torch.empty(tuple(sizes), dtype=dtype, device=device)
    if tuple(out.shape) != tuple(sizes):
        msg = f"output with shape {list(out.shape)} doesn't match the broadcast shape {list(sizes)}"
        raise RuntimeError(msg)
    if not torch.can_cast(computed, out.dtype):
        msg = f"result type {computed} can't be cast to the desired output type {out.dtype}"
        raise RuntimeError(msg)
    return out


def byte_range(tensor: torch.Tensor) -> tuple[int, int]:
    span = 1 + sum(
        (size - 1) * stride for size, stride in zip(tensor.shape, tensor.stride(), strict=True)
    )
    start = tensor.data_ptr()
    return start, start + (span if tensor.numel() else 0) * tensor.element_size()


def is_dense(tensor: torch.Tensor) -> bool:
    expected = 1
    for size, stride in sorted(zip(tensor.shape, tensor.stride(), strict=True), key=lambda p: p[1]):
        if size == 1:
            continue
        if stride != expected:
            return False
        expected *= size
    return True


def promoted_binary_dtype(self: object, other: object) -> torch.dtype:
    check_chestnut(self, other)
    if isinstance(self, torch.Tensor) and isinstance(other, torch.Tensor):
        return torch.result_type(self, other)
    if isinstance(self, torch.Tensor):
        return torch.result_type(self, scalar_value(other))
    if isinstance(other, torch.Tensor):
        return torch.result_type(scalar_value(self), other)
    msg = "chestnut binary operations need a Chestnut tensor operand"
    raise TypeError(msg)


def labelled(name: str, kernel: "Callable[..., object]") -> "Callable[..., object]":
    label = f"aten.{name}"

    @functools.wraps(kernel)
    def run(*args: object, **kwargs: object) -> object:
        with launch_label(label):
            return kernel(*args, **kwargs)

    return run
