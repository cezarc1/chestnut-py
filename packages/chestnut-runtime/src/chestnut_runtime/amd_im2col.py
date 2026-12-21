import functools
import struct
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, TypeAlias

from chestnut_runtime.amd_compiler import comgr_version, compile_hip, load_hsaco
from chestnut_runtime.amd_queue import _U32_MAX
from chestnut_runtime.amd_vector import AmdElementwiseDType, _validate_buffer_range
from chestnut_runtime.memory import MemorySpan

if TYPE_CHECKING:
    from chestnut_runtime.amd_compiler import AmdKernelImage

AMD_IM2COL_LOCAL_THREADS = 256
AMD_IM2COL_LDS_BYTES = 0

_KERNARG_FORMAT = "<4Q4q2q18I"
AMD_IM2COL_KERNARG_SIZE = struct.calcsize(_KERNARG_FORMAT)

_I32_MIN = -(1 << 31)
_I32_MAX = (1 << 31) - 1
_STRIDE_RANK = 4

_SUPPORTED_DTYPES: tuple[AmdElementwiseDType, ...] = (
    AmdElementwiseDType.FP32,
    AmdElementwiseDType.BF16,
    AmdElementwiseDType.FP16,
)


class AmdIm2ColOperation(StrEnum):
    IM2COL = "im2col"
    COL2IM = "col2im"
    GCNL_TO_NCHW = "gcnl_to_nchw"
    NCHW_TO_GCNL = "nchw_to_gcnl"
    AVG_POOL2D_FORWARD = "avg_pool2d_forward"
    AVG_POOL2D_BACKWARD = "avg_pool2d_backward"
    ADAPTIVE_AVG_POOL2D_FORWARD = "adaptive_avg_pool2d_forward"
    ADAPTIVE_AVG_POOL2D_BACKWARD = "adaptive_avg_pool2d_backward"


@dataclass(frozen=True, slots=True)
class AmdIm2ColSignature:
    operation: AmdIm2ColOperation
    dtype: AmdElementwiseDType
    in_dtype: AmdElementwiseDType


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _contiguous_nchw_strides(n: int, c: int, h: int, w: int) -> tuple[int, int, int, int]:
    _ = n
    return (c * h * w, h * w, w, 1)


def _span_4d(
    sizes: tuple[int, int, int, int],
    strides: tuple[int, int, int, int],
) -> int:
    return 1 + sum((s - 1) * st for s, st in zip(sizes, strides, strict=True))


def conv2d_output_size(  # noqa: PLR0913, PLR0917
    in_h: int,
    in_w: int,
    kh: int,
    kw: int,
    sh: int = 1,
    sw: int = 1,
    ph: int = 0,
    pw: int = 0,
    dh: int = 1,
    dw: int = 1,
) -> tuple[int, int]:
    pos_vals = (in_h, in_w, kh, kw, sh, sw, dh, dw)
    if not all(_is_int(v) and 0 < v <= _U32_MAX for v in pos_vals):
        msg = f"conv2d positive spatial parameters must be positive u32 ints, got {pos_vals!r}"
        raise ValueError(msg)
    if not (_is_int(ph) and 0 <= ph <= _U32_MAX and _is_int(pw) and 0 <= pw <= _U32_MAX):
        msg = f"conv2d padding must be nonnegative u32 ints, got {(ph, pw)!r}"
        raise ValueError(msg)
    eff_kh = dh * (kh - 1) + 1
    eff_kw = dw * (kw - 1) + 1
    padded_h = in_h + 2 * ph
    padded_w = in_w + 2 * pw
    if padded_h < eff_kh or padded_w < eff_kw:
        msg = (
            f"conv2d dilated kernel ({eff_kh}, {eff_kw}) exceeds padded input "
            f"({padded_h}, {padded_w})"
        )
        raise ValueError(msg)
    out_h = (padded_h - eff_kh) // sh + 1
    out_w = (padded_w - eff_kw) // sw + 1
    if out_h > _U32_MAX or out_w > _U32_MAX:
        msg = f"conv2d output spatial size ({out_h}, {out_w}) exceeds u32"
        raise ValueError(msg)
    return out_h, out_w


def avg_pool2d_output_size(  # noqa: PLR0913, PLR0917
    in_h: int,
    in_w: int,
    kh: int,
    kw: int,
    sh: int,
    sw: int,
    ph: int = 0,
    pw: int = 0,
    ceil_mode: bool = False,  # noqa: FBT001, FBT002
) -> tuple[int, int]:
    pos_vals = (in_h, in_w, kh, kw, sh, sw)
    if not all(_is_int(v) and 0 < v <= _U32_MAX for v in pos_vals):
        msg = f"avg_pool2d dimensions/strides must be positive u32 ints, got {pos_vals!r}"
        raise ValueError(msg)
    if not (_is_int(ph) and 0 <= ph <= _U32_MAX and _is_int(pw) and 0 <= pw <= _U32_MAX):
        msg = f"avg_pool2d padding must be nonnegative u32 ints, got {(ph, pw)!r}"
        raise ValueError(msg)
    if not isinstance(ceil_mode, bool):
        msg = f"avg_pool2d ceil_mode must be a bool, got {ceil_mode!r}"
        raise TypeError(msg)
    if 2 * ph > kh or 2 * pw > kw:
        msg = f"avg_pool2d pad ({ph}, {pw}) must be at most half of kernel ({kh}, {kw})"
        raise ValueError(msg)

    num_h = in_h + 2 * ph - kh + (sh - 1 if ceil_mode else 0)
    num_w = in_w + 2 * pw - kw + (sw - 1 if ceil_mode else 0)
    if num_h < 0 or num_w < 0:
        msg = f"avg_pool2d output size is non-positive for input ({in_h}, {in_w})"
        raise ValueError(msg)
    oh = num_h // sh + 1
    ow = num_w // sw + 1
    if ceil_mode and (oh - 1) * sh >= in_h + ph:
        oh -= 1
    if ceil_mode and (ow - 1) * sw >= in_w + pw:
        ow -= 1
    if oh <= 0 or ow <= 0 or oh > _U32_MAX or ow > _U32_MAX:
        msg = f"avg_pool2d output spatial size ({oh}, {ow}) is out of range"
        raise ValueError(msg)
    return oh, ow


@dataclass(frozen=True, slots=True)
class AmdIm2ColSpec:
    operation: AmdIm2ColOperation
    dtype: AmdElementwiseDType
    in_va: int
    out_va: int
    batch: int
    channels: int
    in_h: int
    in_w: int
    kernel_h: int
    kernel_w: int
    groups: int = 1
    stride_h: int = 1
    stride_w: int = 1
    pad_h: int = 0
    pad_w: int = 0
    dilation_h: int = 1
    dilation_w: int = 1
    in_strides: tuple[int, int, int, int] | None = None

    @property
    def output_spatial(self) -> tuple[int, int]:
        return conv2d_output_size(
            self.in_h,
            self.in_w,
            self.kernel_h,
            self.kernel_w,
            self.stride_h,
            self.stride_w,
            self.pad_h,
            self.pad_w,
            self.dilation_h,
            self.dilation_w,
        )

    @property
    def col_elements(self) -> int:
        out_h, out_w = self.output_spatial
        c_per_g = self.channels // self.groups
        return (
            self.groups * (c_per_g * self.kernel_h * self.kernel_w) * (self.batch * out_h * out_w)
        )

    @property
    def image_elements(self) -> int:
        return self.batch * self.channels * self.in_h * self.in_w

    @property
    def output_elements(self) -> int:
        if self.operation is AmdIm2ColOperation.IM2COL:
            return self.col_elements
        return self.image_elements


@dataclass(frozen=True, slots=True)
class AmdConvLayoutSpec:
    operation: AmdIm2ColOperation
    dtype: AmdElementwiseDType
    in_va: int
    out_va: int
    batch: int
    channels: int
    out_h: int
    out_w: int
    groups: int = 1
    in_strides: tuple[int, int, int, int] | None = None
    bias_va: int = 0
    bias_stride: int = 1
    in_dtype: AmdElementwiseDType | None = None

    @property
    def effective_in_dtype(self) -> AmdElementwiseDType:
        return self.dtype if self.in_dtype is None else self.in_dtype

    @property
    def output_elements(self) -> int:
        return self.batch * self.channels * self.out_h * self.out_w


@dataclass(frozen=True, slots=True)
class AmdPool2dSpec:
    operation: AmdIm2ColOperation
    dtype: AmdElementwiseDType
    in_va: int
    out_va: int
    batch: int
    channels: int
    in_h: int
    in_w: int
    out_h: int
    out_w: int
    kernel_h: int = 1
    kernel_w: int = 1
    stride_h: int = 1
    stride_w: int = 1
    pad_h: int = 0
    pad_w: int = 0
    count_include_pad: bool = True
    divisor_override: int = 0
    in_strides: tuple[int, int, int, int] | None = None

    @property
    def output_elements(self) -> int:
        if self.operation in {
            AmdIm2ColOperation.AVG_POOL2D_FORWARD,
            AmdIm2ColOperation.ADAPTIVE_AVG_POOL2D_FORWARD,
        }:
            return self.batch * self.channels * self.out_h * self.out_w
        return self.batch * self.channels * self.in_h * self.in_w


AmdIm2ColAnySpec: TypeAlias = AmdIm2ColSpec | AmdConvLayoutSpec | AmdPool2dSpec


def _check_dtype(dtype: object) -> AmdElementwiseDType:
    if not isinstance(dtype, AmdElementwiseDType):
        msg = f"conv/pool dtype must be an AmdElementwiseDType, got {dtype!r}"
        raise TypeError(msg)
    if dtype not in _SUPPORTED_DTYPES:
        msg = f"conv/pool dtype must be FP32, BF16, or FP16, got {dtype!r}"
        raise ValueError(msg)
    return dtype


def _check_4d_strides(
    name: str,
    strides: tuple[int, int, int, int] | None,
    sizes: tuple[int, int, int, int],
) -> tuple[int, int, int, int]:
    if strides is None:
        return _contiguous_nchw_strides(*sizes)
    if (
        not isinstance(strides, tuple)
        or len(strides) != _STRIDE_RANK
        or not all(_is_int(st) and 0 <= st <= _U32_MAX for st in strides)
    ):
        msg = f"{name} in_strides must be 4 nonnegative u32 ints, got {strides!r}"
        raise ValueError(msg)
    return strides


def _check_launch_limit(name: str, total_elements: int) -> None:
    workgroups = -(-total_elements // AMD_IM2COL_LOCAL_THREADS)
    if workgroups <= 0 or workgroups * AMD_IM2COL_LOCAL_THREADS > _U32_MAX:
        msg = f"{name} needs {workgroups} workgroups; exceeds single-dispatch u32 thread limit"
        raise ValueError(msg)


def _reject_overlap(
    name_a: str,
    span_a: MemorySpan,
    name_b: str,
    span_b: MemorySpan,
) -> None:
    if span_a.overlaps(span_b):
        msg = f"{name_a} must not overlap {name_b}"
        raise ValueError(msg)


def _validate_unfold_fold(spec: AmdIm2ColSpec) -> tuple[MemorySpan, ...]:
    if spec.operation not in {AmdIm2ColOperation.IM2COL, AmdIm2ColOperation.COL2IM}:
        msg = f"AmdIm2ColSpec requires IM2COL or COL2IM, got {spec.operation!r}"
        raise ValueError(msg)
    dtype = _check_dtype(spec.dtype)
    pos = (spec.batch, spec.channels, spec.groups)
    if not all(_is_int(v) and 0 < v <= _U32_MAX for v in pos):
        msg = f"{spec.operation.name} batch, channels, and groups must be positive u32, got {pos!r}"
        raise ValueError(msg)
    if spec.channels % spec.groups != 0:
        msg = f"channels {spec.channels} must be divisible by groups {spec.groups}"
        raise ValueError(msg)
    _ = spec.output_spatial  # validates spatial/kernel/stride/pad/dilation bounds
    elem_bytes = dtype.element_size
    col_elems = spec.col_elements

    if spec.operation is AmdIm2ColOperation.IM2COL:
        strides = _check_4d_strides(
            "IM2COL", spec.in_strides, (spec.batch, spec.channels, spec.in_h, spec.in_w)
        )
        in_elems = _span_4d((spec.batch, spec.channels, spec.in_h, spec.in_w), strides)
        out_elems = col_elems
    else:
        if spec.in_strides is not None:
            msg = "COL2IM reads contiguous col buffers and requires in_strides=None"
            raise ValueError(msg)
        in_elems = col_elems
        out_elems = spec.image_elements

    _check_launch_limit(spec.operation.name, out_elems)
    _validate_buffer_range(f"{spec.operation.name} input", spec.in_va, in_elems, elem_bytes)
    _validate_buffer_range(f"{spec.operation.name} output", spec.out_va, out_elems, elem_bytes)
    out_span = MemorySpan(spec.out_va, out_elems * elem_bytes)
    in_span = MemorySpan(spec.in_va, in_elems * elem_bytes)
    _reject_overlap(f"{spec.operation.name} output", out_span, "input", in_span)
    return (out_span, in_span)


def _validate_gcnl_to_nchw(
    spec: AmdConvLayoutSpec,
    dtype: AmdElementwiseDType,
    out_elems: int,
    out_span: MemorySpan,
) -> tuple[MemorySpan, ...]:
    if spec.in_strides is not None:
        msg = "GCNL_TO_NCHW reads contiguous GCNL buffers and requires in_strides=None"
        raise ValueError(msg)
    in_dt = spec.effective_in_dtype
    if not isinstance(in_dt, AmdElementwiseDType) or in_dt not in {
        dtype,
        AmdElementwiseDType.FP32,
    }:
        msg = f"GCNL_TO_NCHW in_dtype must be {dtype} or FP32, got {spec.in_dtype!r}"
        raise ValueError(msg)
    _validate_buffer_range("GCNL_TO_NCHW input", spec.in_va, out_elems, in_dt.element_size)
    in_span = MemorySpan(spec.in_va, out_elems * in_dt.element_size)
    _reject_overlap("GCNL_TO_NCHW output", out_span, "input", in_span)
    if spec.bias_va != 0:
        bias_elems = 1 + (spec.channels - 1) * spec.bias_stride
        _validate_buffer_range("GCNL_TO_NCHW bias", spec.bias_va, bias_elems, dtype.element_size)
        bias_span = MemorySpan(spec.bias_va, bias_elems * dtype.element_size)
        _reject_overlap("GCNL_TO_NCHW output", out_span, "bias", bias_span)
        return (out_span, in_span, bias_span)
    return (out_span, in_span)


def _validate_conv_layout(spec: AmdConvLayoutSpec) -> tuple[MemorySpan, ...]:
    if spec.operation not in {AmdIm2ColOperation.GCNL_TO_NCHW, AmdIm2ColOperation.NCHW_TO_GCNL}:
        msg = f"AmdConvLayoutSpec requires GCNL_TO_NCHW or NCHW_TO_GCNL, got {spec.operation!r}"
        raise ValueError(msg)
    dtype = _check_dtype(spec.dtype)
    pos = (spec.batch, spec.channels, spec.out_h, spec.out_w, spec.groups)
    if not all(_is_int(v) and 0 < v <= _U32_MAX for v in pos):
        msg = f"{spec.operation.name} dimensions must be positive u32 ints, got {pos!r}"
        raise ValueError(msg)
    if spec.channels % spec.groups != 0:
        msg = f"channels {spec.channels} must be divisible by groups {spec.groups}"
        raise ValueError(msg)
    if not _is_int(spec.bias_va) or not _is_int(spec.bias_stride):
        msg = "bias_va and bias_stride must be integers"
        raise TypeError(msg)
    if not 0 <= spec.bias_stride <= _U32_MAX:
        msg = f"bias_stride must be a nonnegative u32 int, got {spec.bias_stride!r}"
        raise ValueError(msg)

    out_elems = spec.output_elements
    _check_launch_limit(spec.operation.name, out_elems)
    out_bytes = dtype.element_size
    _validate_buffer_range(f"{spec.operation.name} output", spec.out_va, out_elems, out_bytes)
    out_span = MemorySpan(spec.out_va, out_elems * out_bytes)

    if spec.operation is AmdIm2ColOperation.GCNL_TO_NCHW:
        return _validate_gcnl_to_nchw(spec, dtype, out_elems, out_span)

    if spec.bias_va != 0:
        msg = "NCHW_TO_GCNL does not accept bias_va"
        raise ValueError(msg)
    if spec.in_dtype is not None and spec.in_dtype is not dtype:
        msg = f"NCHW_TO_GCNL in_dtype must match dtype {dtype}, got {spec.in_dtype!r}"
        raise ValueError(msg)
    strides = _check_4d_strides(
        "NCHW_TO_GCNL", spec.in_strides, (spec.batch, spec.channels, spec.out_h, spec.out_w)
    )
    in_elems = _span_4d((spec.batch, spec.channels, spec.out_h, spec.out_w), strides)
    _validate_buffer_range("NCHW_TO_GCNL input", spec.in_va, in_elems, out_bytes)
    in_span = MemorySpan(spec.in_va, in_elems * out_bytes)
    _reject_overlap("NCHW_TO_GCNL output", out_span, "input", in_span)
    return (out_span, in_span)


def _validate_pool2d(spec: AmdPool2dSpec) -> tuple[MemorySpan, ...]:
    pool_ops = {
        AmdIm2ColOperation.AVG_POOL2D_FORWARD,
        AmdIm2ColOperation.AVG_POOL2D_BACKWARD,
        AmdIm2ColOperation.ADAPTIVE_AVG_POOL2D_FORWARD,
        AmdIm2ColOperation.ADAPTIVE_AVG_POOL2D_BACKWARD,
    }
    if spec.operation not in pool_ops:
        msg = f"AmdPool2dSpec requires a pooling operation, got {spec.operation!r}"
        raise ValueError(msg)
    dtype = _check_dtype(spec.dtype)
    pos = (spec.batch, spec.channels, spec.in_h, spec.in_w, spec.out_h, spec.out_w)
    if not all(_is_int(v) and 0 < v <= _U32_MAX for v in pos):
        msg = f"{spec.operation.name} spatial/batch/channel dims must be positive u32, got {pos!r}"
        raise ValueError(msg)
    if not isinstance(spec.count_include_pad, bool):
        msg = f"count_include_pad must be a bool, got {spec.count_include_pad!r}"
        raise TypeError(msg)
    if not _is_int(spec.divisor_override) or not _I32_MIN <= spec.divisor_override <= _I32_MAX:
        msg = f"divisor_override must be a signed 32-bit int, got {spec.divisor_override!r}"
        raise ValueError(msg)

    if spec.operation in {
        AmdIm2ColOperation.AVG_POOL2D_FORWARD,
        AmdIm2ColOperation.AVG_POOL2D_BACKWARD,
    }:
        ks = (spec.kernel_h, spec.kernel_w, spec.stride_h, spec.stride_w)
        if not all(_is_int(v) and 0 < v <= _U32_MAX for v in ks):
            msg = f"avg_pool2d kernel/stride must be positive u32 ints, got {ks!r}"
            raise ValueError(msg)
        if not (
            _is_int(spec.pad_h)
            and 0 <= spec.pad_h <= _U32_MAX
            and _is_int(spec.pad_w)
            and 0 <= spec.pad_w <= _U32_MAX
        ):
            msg = (
                f"avg_pool2d padding must be nonnegative u32 ints, got {(spec.pad_h, spec.pad_w)!r}"
            )
            raise ValueError(msg)
        if 2 * spec.pad_h > spec.kernel_h or 2 * spec.pad_w > spec.kernel_w:
            msg = (
                f"avg_pool2d pad ({spec.pad_h}, {spec.pad_w}) exceeds half of "
                f"kernel ({spec.kernel_h}, {spec.kernel_w})"
            )
            raise ValueError(msg)
        if (spec.out_h - 1) * spec.stride_h >= spec.in_h + spec.pad_h or (
            spec.out_w - 1
        ) * spec.stride_w >= spec.in_w + spec.pad_w:
            msg = (
                f"avg_pool2d output ({spec.out_h}, {spec.out_w}) starts outside "
                f"input ({spec.in_h}, {spec.in_w}) + pad ({spec.pad_h}, {spec.pad_w})"
            )
            raise ValueError(msg)

    is_fwd = spec.operation in {
        AmdIm2ColOperation.AVG_POOL2D_FORWARD,
        AmdIm2ColOperation.ADAPTIVE_AVG_POOL2D_FORWARD,
    }
    in_shape = (
        (spec.batch, spec.channels, spec.in_h, spec.in_w)
        if is_fwd
        else (spec.batch, spec.channels, spec.out_h, spec.out_w)
    )
    strides = _check_4d_strides(spec.operation.name, spec.in_strides, in_shape)
    in_elems = _span_4d(in_shape, strides)
    out_elems = spec.output_elements
    _check_launch_limit(spec.operation.name, out_elems)

    elem_bytes = dtype.element_size
    _validate_buffer_range(f"{spec.operation.name} input", spec.in_va, in_elems, elem_bytes)
    _validate_buffer_range(f"{spec.operation.name} output", spec.out_va, out_elems, elem_bytes)
    out_span = MemorySpan(spec.out_va, out_elems * elem_bytes)
    in_span = MemorySpan(spec.in_va, in_elems * elem_bytes)
    _reject_overlap(f"{spec.operation.name} output", out_span, "input", in_span)
    return (out_span, in_span)


def validate_im2col_spec(spec: AmdIm2ColAnySpec) -> tuple[MemorySpan, ...]:
    if isinstance(spec, AmdIm2ColSpec):
        return _validate_unfold_fold(spec)
    if isinstance(spec, AmdConvLayoutSpec):
        return _validate_conv_layout(spec)
    if isinstance(spec, AmdPool2dSpec):
        return _validate_pool2d(spec)
    msg = f"Unsupported conv/pool spec: {spec!r}"
    raise TypeError(msg)


def im2col_signature(spec: AmdIm2ColAnySpec) -> AmdIm2ColSignature:
    if isinstance(spec, AmdConvLayoutSpec):
        return AmdIm2ColSignature(spec.operation, spec.dtype, spec.effective_in_dtype)
    if isinstance(spec, (AmdIm2ColSpec, AmdPool2dSpec)):
        return AmdIm2ColSignature(spec.operation, spec.dtype, spec.dtype)
    msg = f"Unsupported conv/pool spec: {spec!r}"
    raise TypeError(msg)


def all_im2col_signatures() -> tuple[AmdIm2ColSignature, ...]:
    sigs: list[AmdIm2ColSignature] = []
    for op in AmdIm2ColOperation:
        for dt in _SUPPORTED_DTYPES:
            sigs.append(AmdIm2ColSignature(op, dt, dt))
            if op is AmdIm2ColOperation.GCNL_TO_NCHW and dt is not AmdElementwiseDType.FP32:
                sigs.append(AmdIm2ColSignature(op, dt, AmdElementwiseDType.FP32))
    return tuple(sigs)


_IM2COL_HEADER = r"""
#define AMD_IM2COL_BLOCK 256U

struct ChestnutIm2ColArgs {
  unsigned long long in_va;
  unsigned long long out_va;
  unsigned long long bias_va;
  unsigned long long total_elements;
  long long in_strides[4];
  long long bias_stride;
  long long divisor_override;
  unsigned int n;
  unsigned int c_in;
  unsigned int c_out;
  unsigned int groups;
  unsigned int h_in;
  unsigned int w_in;
  unsigned int h_out;
  unsigned int w_out;
  unsigned int k_h;
  unsigned int k_w;
  unsigned int stride_h;
  unsigned int stride_w;
  unsigned int pad_h;
  unsigned int pad_w;
  unsigned int dilation_h;
  unsigned int dilation_w;
  unsigned int count_include_pad;
  unsigned int reserved;
};

typedef AMD_IM2COL_IN_TYPE in_t;
typedef AMD_IM2COL_OUT_TYPE out_t;

static __attribute__((device, always_inline, unused)) inline unsigned int safe_div_u32(
    unsigned int num, unsigned int den) {
  return (den > 0U) ? (num / den) : 0U;
}

static __attribute__((device, always_inline, unused)) inline unsigned int safe_mod_u32(
    unsigned int num, unsigned int den) {
  return (den > 0U) ? (num % den) : 0U;
}

static __attribute__((device, always_inline, unused)) inline long long safe_div_pos(
    long long num, long long den) {
  return (den > 0LL) ? (num / den) : 0LL;
}

static __attribute__((device, always_inline, unused)) inline long long safe_mod_pos(
    long long num, long long den) {
  return (den > 0LL) ? (num % den) : 0LL;
}

static __attribute__((device, always_inline)) inline unsigned long long linear_thread_id() {
  const unsigned int tid = static_cast<unsigned int>(__builtin_amdgcn_workitem_id_x());
  const unsigned int wg = static_cast<unsigned int>(__builtin_amdgcn_workgroup_id_x());
  return static_cast<unsigned long long>(wg) * static_cast<unsigned long long>(AMD_IM2COL_BLOCK) +
         static_cast<unsigned long long>(tid);
}
"""

_KERNEL_BODIES: dict[AmdIm2ColOperation, str] = {
    AmdIm2ColOperation.IM2COL: r"""
extern "C" __attribute__((global, amdgpu_flat_work_group_size(AMD_IM2COL_BLOCK, AMD_IM2COL_BLOCK)))
void im2col_kernel(ChestnutIm2ColArgs args) {
  const unsigned long long gid = linear_thread_id();
  if (gid >= args.total_elements) return;
  const unsigned int idx = static_cast<unsigned int>(gid);

  const unsigned int c_in_g = safe_div_u32(args.c_in, args.groups);
  const unsigned int k_col_sz = c_in_g * args.k_h * args.k_w;
  const unsigned int m_col_sz = args.n * args.h_out * args.w_out;

  const unsigned int m_col = safe_mod_u32(idx, m_col_sz);
  const unsigned int gk = safe_div_u32(idx, m_col_sz);
  const unsigned int k_col = safe_mod_u32(gk, k_col_sz);
  const unsigned int g = safe_div_u32(gk, k_col_sz);

  const unsigned int ow = safe_mod_u32(m_col, args.w_out);
  const unsigned int nh = safe_div_u32(m_col, args.w_out);
  const unsigned int oh = safe_mod_u32(nh, args.h_out);
  const unsigned int nb = safe_div_u32(nh, args.h_out);

  const unsigned int kw = safe_mod_u32(k_col, args.k_w);
  const unsigned int ckh = safe_div_u32(k_col, args.k_w);
  const unsigned int kh = safe_mod_u32(ckh, args.k_h);
  const unsigned int ci_g = safe_div_u32(ckh, args.k_h);

  const long long ci = static_cast<long long>(g * c_in_g + ci_g);
  const long long ih = static_cast<long long>(oh) * static_cast<long long>(args.stride_h) -
                       static_cast<long long>(args.pad_h) +
                       static_cast<long long>(kh) * static_cast<long long>(args.dilation_h);
  const long long iw = static_cast<long long>(ow) * static_cast<long long>(args.stride_w) -
                       static_cast<long long>(args.pad_w) +
                       static_cast<long long>(kw) * static_cast<long long>(args.dilation_w);

  const in_t* __restrict__ in_ptr = reinterpret_cast<const in_t*>(args.in_va);
  out_t* __restrict__ out_ptr = reinterpret_cast<out_t*>(args.out_va);
  out_t val = static_cast<out_t>(0);
  if (ih >= 0LL && ih < static_cast<long long>(args.h_in) &&
      iw >= 0LL && iw < static_cast<long long>(args.w_in)) {
    const long long in_off = static_cast<long long>(nb) * args.in_strides[0] +
                             ci * args.in_strides[1] + ih * args.in_strides[2] +
                             iw * args.in_strides[3];
    val = static_cast<out_t>(in_ptr[in_off]);
  }
  out_ptr[idx] = val;
}
""",
    AmdIm2ColOperation.COL2IM: r"""
extern "C" __attribute__((global, amdgpu_flat_work_group_size(AMD_IM2COL_BLOCK, AMD_IM2COL_BLOCK)))
void col2im_kernel(ChestnutIm2ColArgs args) {
  const unsigned long long gid = linear_thread_id();
  if (gid >= args.total_elements) return;
  const unsigned int idx = static_cast<unsigned int>(gid);

  const unsigned int iw_u = safe_mod_u32(idx, args.w_in);
  const unsigned int t0 = safe_div_u32(idx, args.w_in);
  const unsigned int ih_u = safe_mod_u32(t0, args.h_in);
  const unsigned int t1 = safe_div_u32(t0, args.h_in);
  const unsigned int ci_u = safe_mod_u32(t1, args.c_in);
  const unsigned int nb_u = safe_div_u32(t1, args.c_in);

  const unsigned int c_in_g_u = safe_div_u32(args.c_in, args.groups);
  const unsigned int g_u = safe_div_u32(ci_u, c_in_g_u);
  const unsigned int ci_g_u = safe_mod_u32(ci_u, c_in_g_u);

  const long long n_batch = static_cast<long long>(args.n);
  const long long h_out = static_cast<long long>(args.h_out);
  const long long w_out = static_cast<long long>(args.w_out);
  const long long k_h = static_cast<long long>(args.k_h);
  const long long k_w = static_cast<long long>(args.k_w);
  const long long sh = static_cast<long long>(args.stride_h);
  const long long sw = static_cast<long long>(args.stride_w);
  const long long ph = static_cast<long long>(args.pad_h);
  const long long pw = static_cast<long long>(args.pad_w);
  const long long dh = static_cast<long long>(args.dilation_h);
  const long long dw = static_cast<long long>(args.dilation_w);

  const long long ih = static_cast<long long>(ih_u);
  const long long iw = static_cast<long long>(iw_u);
  const long long c_in_g = static_cast<long long>(c_in_g_u);
  const long long g = static_cast<long long>(g_u);
  const long long ci_g = static_cast<long long>(ci_g_u);
  const long long nb = static_cast<long long>(nb_u);

  const long long k_col_sz = c_in_g * k_h * k_w;
  const long long m_col_sz = n_batch * h_out * w_out;
  const long long g_base = (g * k_col_sz) * m_col_sz;
  const long long n_base = nb * h_out * w_out;
  const in_t* __restrict__ col_ptr = reinterpret_cast<const in_t*>(args.in_va);
  out_t* __restrict__ out_ptr = reinterpret_cast<out_t*>(args.out_va);

  float acc = 0.0f;
  for (long long kh = 0LL; kh < k_h; ++kh) {
    const long long tmp_h = ih + ph - kh * dh;
    if (tmp_h >= 0LL && safe_mod_pos(tmp_h, sh) == 0LL) {
      const long long oh = safe_div_pos(tmp_h, sh);
      if (oh < h_out) {
        const long long kh_row = (ci_g * k_h + kh) * k_w;
        const long long oh_off = n_base + oh * w_out;
        for (long long kw = 0LL; kw < k_w; ++kw) {
          const long long tmp_w = iw + pw - kw * dw;
          if (tmp_w >= 0LL && safe_mod_pos(tmp_w, sw) == 0LL) {
            const long long ow = safe_div_pos(tmp_w, sw);
            if (ow < w_out) {
              const long long col_off = g_base + (kh_row + kw) * m_col_sz + oh_off + ow;
              acc += static_cast<float>(col_ptr[col_off]);
            }
          }
        }
      }
    }
  }
  out_ptr[idx] = static_cast<out_t>(acc);
}
""",
    AmdIm2ColOperation.GCNL_TO_NCHW: r"""
extern "C" __attribute__((global, amdgpu_flat_work_group_size(AMD_IM2COL_BLOCK, AMD_IM2COL_BLOCK)))
void gcnl_to_nchw_kernel(ChestnutIm2ColArgs args) {
  const unsigned long long gid = linear_thread_id();
  if (gid >= args.total_elements) return;
  const unsigned int idx = static_cast<unsigned int>(gid);

  const unsigned int l_size = args.h_out * args.w_out;
  const unsigned int l = safe_mod_u32(idx, l_size);
  const unsigned int nc = safe_div_u32(idx, l_size);
  const unsigned int co = safe_mod_u32(nc, args.c_out);
  const unsigned int nb = safe_div_u32(nc, args.c_out);
  const unsigned int src_off = (co * args.n + nb) * l_size + l;

  const in_t* __restrict__ in_ptr = reinterpret_cast<const in_t*>(args.in_va);
  out_t* __restrict__ out_ptr = reinterpret_cast<out_t*>(args.out_va);
#if AMD_IM2COL_SAME_DTYPE
  if (args.bias_va == 0ULL) {
    out_ptr[idx] = in_ptr[src_off];
    return;
  }
#endif
  float val = static_cast<float>(in_ptr[src_off]);
  if (args.bias_va != 0ULL) {
    const out_t* __restrict__ bias_ptr = reinterpret_cast<const out_t*>(args.bias_va);
    val += static_cast<float>(bias_ptr[static_cast<long long>(co) * args.bias_stride]);
  }
  out_ptr[idx] = static_cast<out_t>(val);
}
""",
    AmdIm2ColOperation.NCHW_TO_GCNL: r"""
extern "C" __attribute__((global, amdgpu_flat_work_group_size(AMD_IM2COL_BLOCK, AMD_IM2COL_BLOCK)))
void nchw_to_gcnl_kernel(ChestnutIm2ColArgs args) {
  const unsigned long long gid = linear_thread_id();
  if (gid >= args.total_elements) return;
  const unsigned int idx = static_cast<unsigned int>(gid);

  const unsigned int l_size = args.h_out * args.w_out;
  const unsigned int nl_size = args.n * l_size;

  const unsigned int nl = safe_mod_u32(idx, nl_size);
  const unsigned int co = safe_div_u32(idx, nl_size);
  const unsigned int l = safe_mod_u32(nl, l_size);
  const unsigned int nb = safe_div_u32(nl, l_size);
  const unsigned int ow = safe_mod_u32(l, args.w_out);
  const unsigned int oh = safe_div_u32(l, args.w_out);

  const long long src_off = static_cast<long long>(nb) * args.in_strides[0] +
                            static_cast<long long>(co) * args.in_strides[1] +
                            static_cast<long long>(oh) * args.in_strides[2] +
                            static_cast<long long>(ow) * args.in_strides[3];
  const in_t* __restrict__ in_ptr = reinterpret_cast<const in_t*>(args.in_va);
  out_t* __restrict__ out_ptr = reinterpret_cast<out_t*>(args.out_va);
  out_ptr[idx] = static_cast<out_t>(in_ptr[src_off]);
}
""",
    AmdIm2ColOperation.AVG_POOL2D_FORWARD: r"""
extern "C" __attribute__((global, amdgpu_flat_work_group_size(AMD_IM2COL_BLOCK, AMD_IM2COL_BLOCK)))
void avg_pool2d_forward_kernel(ChestnutIm2ColArgs args) {
  const unsigned long long gid = linear_thread_id();
  if (gid >= args.total_elements) return;
  const unsigned int idx = static_cast<unsigned int>(gid);

  const unsigned int ow_u = safe_mod_u32(idx, args.w_out);
  const unsigned int t0 = safe_div_u32(idx, args.w_out);
  const unsigned int oh_u = safe_mod_u32(t0, args.h_out);
  const unsigned int t1 = safe_div_u32(t0, args.h_out);
  const unsigned int ch_u = safe_mod_u32(t1, args.c_in);
  const unsigned int nb_u = safe_div_u32(t1, args.c_in);

  const long long h_in = static_cast<long long>(args.h_in);
  const long long w_in = static_cast<long long>(args.w_in);
  const long long k_h = static_cast<long long>(args.k_h);
  const long long k_w = static_cast<long long>(args.k_w);
  const long long sh = static_cast<long long>(args.stride_h);
  const long long sw = static_cast<long long>(args.stride_w);
  const long long ph = static_cast<long long>(args.pad_h);
  const long long pw = static_cast<long long>(args.pad_w);

  const long long hs = static_cast<long long>(oh_u) * sh - ph;
  const long long ws = static_cast<long long>(ow_u) * sw - pw;
  long long he = hs + k_h;
  if (he > h_in + ph) he = h_in + ph;
  long long we = ws + k_w;
  if (we > w_in + pw) we = w_in + pw;

  const long long hsc = (hs > 0LL) ? hs : 0LL;
  const long long wsc = (ws > 0LL) ? ws : 0LL;
  const long long hec = (he < h_in) ? he : h_in;
  const long long wec = (we < w_in) ? we : w_in;

  const long long pad_area = (he - hs) * (we - ws);
  const long long valid_area = (hec - hsc) * (wec - wsc);
  const long long div_i =
      (args.divisor_override != 0LL)
          ? args.divisor_override
          : ((args.count_include_pad != 0U) ? pad_area : valid_area);

  const in_t* __restrict__ in_ptr = reinterpret_cast<const in_t*>(args.in_va);
  out_t* __restrict__ out_ptr = reinterpret_cast<out_t*>(args.out_va);
  const long long nc_base = static_cast<long long>(nb_u) * args.in_strides[0] +
                            static_cast<long long>(ch_u) * args.in_strides[1];
  float acc = 0.0f;
  for (long long ih = hsc; ih < hec; ++ih) {
    const long long row_off = nc_base + ih * args.in_strides[2];
    for (long long iw = wsc; iw < wec; ++iw) {
      acc += static_cast<float>(in_ptr[row_off + iw * args.in_strides[3]]);
    }
  }
  const float mean = (div_i != 0LL) ? (acc / static_cast<float>(div_i)) : 0.0f;
  out_ptr[idx] = static_cast<out_t>(mean);
}
""",
    AmdIm2ColOperation.AVG_POOL2D_BACKWARD: r"""
extern "C" __attribute__((global, amdgpu_flat_work_group_size(AMD_IM2COL_BLOCK, AMD_IM2COL_BLOCK)))
void avg_pool2d_backward_kernel(ChestnutIm2ColArgs args) {
  const unsigned long long gid = linear_thread_id();
  if (gid >= args.total_elements) return;
  const unsigned int idx = static_cast<unsigned int>(gid);

  const unsigned int iw_u = safe_mod_u32(idx, args.w_in);
  const unsigned int t0 = safe_div_u32(idx, args.w_in);
  const unsigned int ih_u = safe_mod_u32(t0, args.h_in);
  const unsigned int t1 = safe_div_u32(t0, args.h_in);
  const unsigned int ch_u = safe_mod_u32(t1, args.c_in);
  const unsigned int nb_u = safe_div_u32(t1, args.c_in);

  const long long h_in = static_cast<long long>(args.h_in);
  const long long w_in = static_cast<long long>(args.w_in);
  const long long h_out = static_cast<long long>(args.h_out);
  const long long w_out = static_cast<long long>(args.w_out);
  const long long k_h = static_cast<long long>(args.k_h);
  const long long k_w = static_cast<long long>(args.k_w);
  const long long sh = static_cast<long long>(args.stride_h);
  const long long sw = static_cast<long long>(args.stride_w);
  const long long ph = static_cast<long long>(args.pad_h);
  const long long pw = static_cast<long long>(args.pad_w);
  const long long ih = static_cast<long long>(ih_u);
  const long long iw = static_cast<long long>(iw_u);

  const long long oh_start =
      (ih + ph < k_h) ? 0LL : (safe_div_pos(ih + ph - k_h, sh) + 1LL);
  long long oh_end = safe_div_pos(ih + ph, sh) + 1LL;
  if (oh_end > h_out) oh_end = h_out;

  const long long ow_start =
      (iw + pw < k_w) ? 0LL : (safe_div_pos(iw + pw - k_w, sw) + 1LL);
  long long ow_end = safe_div_pos(iw + pw, sw) + 1LL;
  if (ow_end > w_out) ow_end = w_out;

  const in_t* __restrict__ grad_out = reinterpret_cast<const in_t*>(args.in_va);
  out_t* __restrict__ out_ptr = reinterpret_cast<out_t*>(args.out_va);
  const long long nc_base = static_cast<long long>(nb_u) * args.in_strides[0] +
                            static_cast<long long>(ch_u) * args.in_strides[1];
  float acc = 0.0f;

  for (long long oh = oh_start; oh < oh_end; ++oh) {
    const long long hs = oh * sh - ph;
    long long he = hs + k_h;
    if (he > h_in + ph) he = h_in + ph;
    const long long hsc = (hs > 0LL) ? hs : 0LL;
    const long long hec = (he < h_in) ? he : h_in;
    const long long dh_pad = he - hs;
    const long long dh_valid = hec - hsc;
    const long long row_off = nc_base + oh * args.in_strides[2];

    for (long long ow = ow_start; ow < ow_end; ++ow) {
      const long long ws = ow * sw - pw;
      long long we = ws + k_w;
      if (we > w_in + pw) we = w_in + pw;
      const long long wsc = (ws > 0LL) ? ws : 0LL;
      const long long wec = (we < w_in) ? we : w_in;
      const long long div_i =
          (args.divisor_override != 0LL)
              ? args.divisor_override
              : ((args.count_include_pad != 0U) ? (dh_pad * (we - ws))
                                                : (dh_valid * (wec - wsc)));
      if (div_i != 0LL) {
        const float go = static_cast<float>(grad_out[row_off + ow * args.in_strides[3]]);
        acc += go / static_cast<float>(div_i);
      }
    }
  }
  out_ptr[idx] = static_cast<out_t>(acc);
}
""",
    AmdIm2ColOperation.ADAPTIVE_AVG_POOL2D_FORWARD: r"""
extern "C" __attribute__((global, amdgpu_flat_work_group_size(AMD_IM2COL_BLOCK, AMD_IM2COL_BLOCK)))
void adaptive_avg_pool2d_forward_kernel(ChestnutIm2ColArgs args) {
  const unsigned long long gid = linear_thread_id();
  if (gid >= args.total_elements) return;
  const unsigned int idx = static_cast<unsigned int>(gid);

  const unsigned int ow_u = safe_mod_u32(idx, args.w_out);
  const unsigned int t0 = safe_div_u32(idx, args.w_out);
  const unsigned int oh_u = safe_mod_u32(t0, args.h_out);
  const unsigned int t1 = safe_div_u32(t0, args.h_out);
  const unsigned int ch_u = safe_mod_u32(t1, args.c_in);
  const unsigned int nb_u = safe_div_u32(t1, args.c_in);

  const long long h_in = static_cast<long long>(args.h_in);
  const long long w_in = static_cast<long long>(args.w_in);
  const long long h_out = static_cast<long long>(args.h_out);
  const long long w_out = static_cast<long long>(args.w_out);
  const long long oh = static_cast<long long>(oh_u);
  const long long ow = static_cast<long long>(ow_u);

  const long long ih0 = safe_div_pos(oh * h_in, h_out);
  const long long ih1 = safe_div_pos((oh + 1LL) * h_in + h_out - 1LL, h_out);
  const long long iw0 = safe_div_pos(ow * w_in, w_out);
  const long long iw1 = safe_div_pos((ow + 1LL) * w_in + w_out - 1LL, w_out);
  const long long area = (ih1 - ih0) * (iw1 - iw0);

  const in_t* __restrict__ in_ptr = reinterpret_cast<const in_t*>(args.in_va);
  out_t* __restrict__ out_ptr = reinterpret_cast<out_t*>(args.out_va);
  const long long nc_base = static_cast<long long>(nb_u) * args.in_strides[0] +
                            static_cast<long long>(ch_u) * args.in_strides[1];
  float acc = 0.0f;
  for (long long ih = ih0; ih < ih1; ++ih) {
    const long long row_off = nc_base + ih * args.in_strides[2];
    for (long long iw = iw0; iw < iw1; ++iw) {
      acc += static_cast<float>(in_ptr[row_off + iw * args.in_strides[3]]);
    }
  }
  const float mean = (area > 0LL) ? (acc / static_cast<float>(area)) : 0.0f;
  out_ptr[idx] = static_cast<out_t>(mean);
}
""",
    AmdIm2ColOperation.ADAPTIVE_AVG_POOL2D_BACKWARD: r"""
extern "C" __attribute__((global, amdgpu_flat_work_group_size(AMD_IM2COL_BLOCK, AMD_IM2COL_BLOCK)))
void adaptive_avg_pool2d_backward_kernel(ChestnutIm2ColArgs args) {
  const unsigned long long gid = linear_thread_id();
  if (gid >= args.total_elements) return;
  const unsigned int idx = static_cast<unsigned int>(gid);

  const unsigned int iw_u = safe_mod_u32(idx, args.w_in);
  const unsigned int t0 = safe_div_u32(idx, args.w_in);
  const unsigned int ih_u = safe_mod_u32(t0, args.h_in);
  const unsigned int t1 = safe_div_u32(t0, args.h_in);
  const unsigned int ch_u = safe_mod_u32(t1, args.c_in);
  const unsigned int nb_u = safe_div_u32(t1, args.c_in);

  const long long h_in = static_cast<long long>(args.h_in);
  const long long w_in = static_cast<long long>(args.w_in);
  const long long h_out = static_cast<long long>(args.h_out);
  const long long w_out = static_cast<long long>(args.w_out);
  const long long ih = static_cast<long long>(ih_u);
  const long long iw = static_cast<long long>(iw_u);

  const long long oh0 = safe_div_pos(ih * h_out, h_in);
  const long long oh1 = safe_div_pos((ih + 1LL) * h_out + h_in - 1LL, h_in);
  const long long ow0 = safe_div_pos(iw * w_out, w_in);
  const long long ow1 = safe_div_pos((iw + 1LL) * w_out + w_in - 1LL, w_in);

  const in_t* __restrict__ grad_out = reinterpret_cast<const in_t*>(args.in_va);
  out_t* __restrict__ out_ptr = reinterpret_cast<out_t*>(args.out_va);
  const long long nc_base = static_cast<long long>(nb_u) * args.in_strides[0] +
                            static_cast<long long>(ch_u) * args.in_strides[1];
  float acc = 0.0f;

  for (long long oh = oh0; oh < oh1; ++oh) {
    const long long ih0 = safe_div_pos(oh * h_in, h_out);
    const long long ih1 = safe_div_pos((oh + 1LL) * h_in + h_out - 1LL, h_out);
    const long long dh = ih1 - ih0;
    const long long row_off = nc_base + oh * args.in_strides[2];
    for (long long ow = ow0; ow < ow1; ++ow) {
      const long long iw0 = safe_div_pos(ow * w_in, w_out);
      const long long iw1 = safe_div_pos((ow + 1LL) * w_in + w_out - 1LL, w_out);
      const long long area = dh * (iw1 - iw0);
      if (area > 0LL) {
        const float go = static_cast<float>(grad_out[row_off + ow * args.in_strides[3]]);
        acc += go / static_cast<float>(area);
      }
    }
  }
  out_ptr[idx] = static_cast<out_t>(acc);
}
""",
}


def im2col_kernel_source(signature: AmdIm2ColSignature) -> str:
    if not isinstance(signature, AmdIm2ColSignature) or not isinstance(
        signature.operation, AmdIm2ColOperation
    ):
        msg = f"Invalid conv/pool signature: {signature!r}"
        raise TypeError(msg)
    _check_dtype(signature.dtype)
    _check_dtype(signature.in_dtype)
    if signature.in_dtype is not signature.dtype and (
        signature.operation is not AmdIm2ColOperation.GCNL_TO_NCHW
        or signature.in_dtype is not AmdElementwiseDType.FP32
    ):
        msg = f"Unsupported conv/pool dtype combination: {signature!r}"
        raise ValueError(msg)

    same_dt = int(signature.in_dtype is signature.dtype)
    return (
        f"#define AMD_IM2COL_IN_TYPE {signature.in_dtype.source_type}\n"
        f"#define AMD_IM2COL_OUT_TYPE {signature.dtype.source_type}\n"
        f"#define AMD_IM2COL_SAME_DTYPE {same_dt}\n"
        + _IM2COL_HEADER
        + _KERNEL_BODIES[signature.operation]
    )


@functools.lru_cache(maxsize=64)
def _compile_im2col_kernel(
    signature: AmdIm2ColSignature,
    arch: str,
    _comgr_version: tuple[int, int],
) -> "AmdKernelImage":
    return load_hsaco(compile_hip(im2col_kernel_source(signature), arch=arch))


def im2col_kernel(signature: AmdIm2ColSignature, arch: str = "gfx1200") -> "AmdKernelImage":
    return _compile_im2col_kernel(signature, arch, comgr_version())


def im2col_kernargs(kernel: "AmdKernelImage", spec: AmdIm2ColAnySpec) -> bytes:
    if kernel.kernarg_segment_size < AMD_IM2COL_KERNARG_SIZE:
        msg = (
            f"conv/pool kernel kernarg segment {kernel.kernarg_segment_size} is smaller "
            f"than {AMD_IM2COL_KERNARG_SIZE}"
        )
        raise ValueError(msg)

    if isinstance(spec, AmdIm2ColSpec):
        out_h, out_w = spec.output_spatial
        strides = _check_4d_strides(
            spec.operation.name,
            spec.in_strides,
            (spec.batch, spec.channels, spec.in_h, spec.in_w),
        )
        raw = struct.pack(
            _KERNARG_FORMAT,
            spec.in_va,
            spec.out_va,
            0,
            spec.output_elements,
            *strides,
            1,
            0,
            spec.batch,
            spec.channels,
            spec.channels,
            spec.groups,
            spec.in_h,
            spec.in_w,
            out_h,
            out_w,
            spec.kernel_h,
            spec.kernel_w,
            spec.stride_h,
            spec.stride_w,
            spec.pad_h,
            spec.pad_w,
            spec.dilation_h,
            spec.dilation_w,
            0,
            0,
        )
        return raw.ljust(kernel.kernarg_segment_size, b"\0")

    if isinstance(spec, AmdConvLayoutSpec):
        strides = _check_4d_strides(
            spec.operation.name,
            spec.in_strides,
            (spec.batch, spec.channels, spec.out_h, spec.out_w),
        )
        raw = struct.pack(
            _KERNARG_FORMAT,
            spec.in_va,
            spec.out_va,
            spec.bias_va,
            spec.output_elements,
            *strides,
            spec.bias_stride,
            0,
            spec.batch,
            spec.channels,
            spec.channels,
            spec.groups,
            spec.out_h,
            spec.out_w,
            spec.out_h,
            spec.out_w,
            1,
            1,
            1,
            1,
            0,
            0,
            1,
            1,
            0,
            0,
        )
        return raw.ljust(kernel.kernarg_segment_size, b"\0")

    if isinstance(spec, AmdPool2dSpec):
        is_fwd = spec.operation in {
            AmdIm2ColOperation.AVG_POOL2D_FORWARD,
            AmdIm2ColOperation.ADAPTIVE_AVG_POOL2D_FORWARD,
        }
        in_shape = (
            (spec.batch, spec.channels, spec.in_h, spec.in_w)
            if is_fwd
            else (spec.batch, spec.channels, spec.out_h, spec.out_w)
        )
        strides = _check_4d_strides(spec.operation.name, spec.in_strides, in_shape)
        raw = struct.pack(
            _KERNARG_FORMAT,
            spec.in_va,
            spec.out_va,
            0,
            spec.output_elements,
            *strides,
            1,
            spec.divisor_override,
            spec.batch,
            spec.channels,
            spec.channels,
            1,
            spec.in_h,
            spec.in_w,
            spec.out_h,
            spec.out_w,
            spec.kernel_h,
            spec.kernel_w,
            spec.stride_h,
            spec.stride_w,
            spec.pad_h,
            spec.pad_w,
            1,
            1,
            int(spec.count_include_pad),
            0,
        )
        return raw.ljust(kernel.kernarg_segment_size, b"\0")

    msg = f"Unsupported conv/pool spec: {spec!r}"
    raise TypeError(msg)


def im2col_launch(spec: AmdIm2ColAnySpec) -> tuple[int, int]:
    workgroups = -(-spec.output_elements // AMD_IM2COL_LOCAL_THREADS)
    return workgroups * AMD_IM2COL_LOCAL_THREADS, AMD_IM2COL_LOCAL_THREADS


__all__ = [
    "AMD_IM2COL_KERNARG_SIZE",
    "AMD_IM2COL_LDS_BYTES",
    "AMD_IM2COL_LOCAL_THREADS",
    "AmdConvLayoutSpec",
    "AmdIm2ColAnySpec",
    "AmdIm2ColOperation",
    "AmdIm2ColSignature",
    "AmdIm2ColSpec",
    "AmdPool2dSpec",
    "all_im2col_signatures",
    "avg_pool2d_output_size",
    "conv2d_output_size",
    "im2col_kernargs",
    "im2col_kernel",
    "im2col_kernel_source",
    "im2col_launch",
    "im2col_signature",
    "validate_im2col_spec",
]
