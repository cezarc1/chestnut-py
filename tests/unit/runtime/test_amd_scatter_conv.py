import math
import struct
from typing import Final

import pytest
import torch
import torch.nn.functional as F  # noqa: N812 - standard PyTorch functional alias
from hypothesis import given, settings
from hypothesis import strategies as st

from chestnut_runtime.amd_generic import AmdGenericOperand
from chestnut_runtime.amd_im2col import (
    AMD_IM2COL_KERNARG_SIZE,
    AMD_IM2COL_LOCAL_THREADS,
    AmdConvLayoutSpec,
    AmdIm2ColAnySpec,
    AmdIm2ColOperation,
    AmdIm2ColSignature,
    AmdIm2ColSpec,
    AmdPool2dSpec,
    all_im2col_signatures,
    avg_pool2d_output_size,
    conv2d_output_size,
    im2col_kernargs,
    im2col_kernel,
    im2col_kernel_source,
    im2col_launch,
    im2col_signature,
    validate_im2col_spec,
)
from chestnut_runtime.amd_kernel_lint import (
    DEFAULT_MAX_IMAGE_BYTES,
    DEFAULT_MAX_KERNARG_BYTES,
    DEFAULT_MAX_LDS_BYTES,
    lint_hip_kernel,
)
from chestnut_runtime.amd_scatter import (
    AMD_SCATTER_KERNARG_SIZE,
    AMD_SCATTER_MAX_LDS_BYTES,
    AMD_SCATTER_REDUCE_LOCAL_THREADS,
    AMD_SCATTER_SRC_LOCAL_THREADS,
    AmdScatterOperation,
    AmdScatterSignature,
    AmdScatterSpec,
    all_scatter_signatures,
    scatter_compute_dtype,
    scatter_kernargs,
    scatter_kernel,
    scatter_kernel_source,
    scatter_launch,
    scatter_signature,
    scatter_workspace_sizes,
    validate_scatter_spec,
)
from chestnut_runtime.amd_vector import AmdElementwiseDType

_BASE_VA: Final = 0x7000_0000_0000
_ARENA_STEP: Final = 0x0000_1000_0000

_TORCH_TO_AMD_DTYPE: Final[dict[torch.dtype, AmdElementwiseDType]] = {
    torch.float32: AmdElementwiseDType.FP32,
    torch.bfloat16: AmdElementwiseDType.BF16,
    torch.float16: AmdElementwiseDType.FP16,
    torch.int64: AmdElementwiseDType.INT64,
    torch.int32: AmdElementwiseDType.INT32,
    torch.uint8: AmdElementwiseDType.UINT8,
    torch.bool: AmdElementwiseDType.BOOL,
}

_AMD_TO_TORCH_DTYPE: Final[dict[AmdElementwiseDType, torch.dtype]] = {
    v: k for k, v in _TORCH_TO_AMD_DTYPE.items()
}

_SCATTER_UNPACK_FMT: Final = "<6Q5q15q5I5I"
_IM2COL_UNPACK_FMT: Final = "<4Q4q2q18I"


class _FakeArena:
    def __init__(self) -> None:
        self._next_va = _BASE_VA
        self._buffers: dict[int, bytearray] = {}

    def alloc(self, nbytes: int, fill: int = 0) -> int:
        va = self._next_va
        self._next_va += _ARENA_STEP
        self._buffers[va] = bytearray([fill]) * max(nbytes, 16)
        return va

    def alloc_tensor(self, tensor: torch.Tensor) -> tuple[int, AmdGenericOperand]:
        amd_dt = _TORCH_TO_AMD_DTYPE[tensor.dtype]
        storage_t = tensor.detach().cpu()
        base_offset = int(storage_t.storage_offset())
        raw_u8 = storage_t.untyped_storage()
        raw_bytes = bytes(raw_u8)
        start_byte = base_offset * amd_dt.element_size
        sliced = raw_bytes[start_byte:] if start_byte < len(raw_bytes) else b""
        va = self.alloc(max(len(sliced), 16))
        self.write(va, sliced)
        strides = tuple(int(s) for s in storage_t.stride())
        return va, AmdGenericOperand(va, amd_dt, strides)

    def read(self, va: int, nbytes: int) -> bytes:
        for base, buf in self._buffers.items():
            if base <= va <= base + len(buf) and va + nbytes <= base + len(buf):
                off = va - base
                return bytes(buf[off : off + nbytes])
        msg = f"unmapped read at 0x{va:X} ({nbytes} bytes)"
        raise KeyError(msg)

    def write(self, va: int, data: bytes) -> None:
        if not data:
            return
        for base, buf in self._buffers.items():
            if base <= va <= base + len(buf) and va + len(data) <= base + len(buf):
                off = va - base
                buf[off : off + len(data)] = data
                return
        msg = f"unmapped write at 0x{va:X} ({len(data)} bytes)"
        raise KeyError(msg)

    def read_tensor(
        self,
        va: int,
        sizes: tuple[int, ...],
        dtype: torch.dtype,
        strides: tuple[int, ...] | None = None,
    ) -> torch.Tensor:
        amd_dt = _TORCH_TO_AMD_DTYPE[dtype]
        if any(s == 0 for s in sizes):
            return torch.empty(sizes, dtype=dtype)
        if strides is None:
            elems = math.prod(sizes)
            raw = self.read(va, elems * amd_dt.element_size)
            if not raw:
                return torch.empty(sizes, dtype=dtype)
            return torch.frombuffer(bytearray(raw), dtype=dtype).clone().reshape(sizes)
        span = 1 + sum((s - 1) * st for s, st in zip(sizes, strides, strict=True))
        raw = self.read(va, span * amd_dt.element_size)
        flat = torch.frombuffer(bytearray(raw), dtype=dtype).clone()
        return torch.as_strided(flat, sizes, strides)


def _read_scalar(arena: _FakeArena, va: int, index: int, dtype: AmdElementwiseDType) -> float | int:
    raw = arena.read(va + index * dtype.element_size, dtype.element_size)
    if dtype is AmdElementwiseDType.FP32:
        return float(struct.unpack("<f", raw)[0])
    if dtype is AmdElementwiseDType.FP16:
        return float(struct.unpack("<e", raw)[0])
    if dtype is AmdElementwiseDType.BF16:
        return float(struct.unpack("<f", b"\x00\x00" + raw)[0])
    if dtype is AmdElementwiseDType.INT64:
        return int(struct.unpack("<q", raw)[0])
    if dtype is AmdElementwiseDType.INT32:
        return int(struct.unpack("<i", raw)[0])
    return int(struct.unpack("<B", raw)[0])


def _write_scalar(
    arena: _FakeArena,
    va: int,
    index: int,
    dtype: AmdElementwiseDType,
    value: float,
) -> None:
    off = va + index * dtype.element_size
    if dtype is AmdElementwiseDType.FP32:
        arena.write(off, struct.pack("<f", float(value)))
    elif dtype is AmdElementwiseDType.FP16:
        rounded = torch.tensor([float(value)], dtype=torch.float32).to(torch.float16)
        arena.write(off, rounded.view(torch.uint8).numpy().tobytes())
    elif dtype is AmdElementwiseDType.BF16:
        rounded = torch.tensor([float(value)], dtype=torch.float32).to(torch.bfloat16)
        arena.write(off, rounded.view(torch.uint8).numpy().tobytes())
    elif dtype is AmdElementwiseDType.INT64:
        masked = int(value) & 0xFFFFFFFFFFFFFFFF
        if masked >= (1 << 63):
            masked -= 1 << 64
        arena.write(off, struct.pack("<q", masked))
    elif dtype is AmdElementwiseDType.INT32:
        masked = int(value) & 0xFFFFFFFF
        if masked >= (1 << 31):
            masked -= 1 << 32
        arena.write(off, struct.pack("<i", masked))
    elif dtype is AmdElementwiseDType.UINT8:
        arena.write(off, struct.pack("<B", int(value) & 0xFF))
    else:
        arena.write(off, struct.pack("<B", 1 if int(value) != 0 else 0))


def _f32(x: float) -> float:
    if math.isnan(x) or math.isinf(x):
        return x
    try:
        return float(struct.unpack("<f", struct.pack("<f", x))[0])
    except OverflowError:
        return math.copysign(math.inf, x)


def _combine_float(a: float, b: float, opcode: int) -> float:
    if opcode == 3:
        return _f32(a * b)
    if opcode in {4, 5}:
        if math.isnan(a):
            return a
        if math.isnan(b):
            return b
        return max(a, b) if opcode == 4 else min(a, b)
    return _f32(a + b)


def _i64_wrap(val: int) -> int:
    masked = val & 0xFFFFFFFFFFFFFFFF
    return masked - (1 << 64) if masked >= (1 << 63) else masked


def _i32_wrap(val: int) -> int:
    masked = val & 0xFFFFFFFF
    return masked - (1 << 32) if masked >= (1 << 31) else masked


def _combine_int(a: int, b: int, opcode: int) -> int:
    if opcode == 3:
        return _i64_wrap(a * b)
    if opcode == 4:
        return max(a, b)
    if opcode == 5:
        return min(a, b)
    return _i64_wrap(a + b)


def _decompose_scatter_outer(
    wg: int,
    outer_rank: int,
    outer_sizes: tuple[int, ...],
    outer_strides: tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]],
) -> tuple[int, int, int]:
    out_outer, idx_outer, src_outer = outer_strides
    rem = wg
    out_b = 0
    idx_b = 0
    src_b = 0
    for d in range(4, -1, -1):
        if d < outer_rank:
            sz = outer_sizes[d]
            coord = (rem % sz) if sz > 0 else 0
            rem = (rem // sz) if sz > 0 else 0
            out_b += coord * out_outer[d]
            idx_b += coord * idx_outer[d]
            src_b += coord * src_outer[d]
    return out_b, idx_b, src_b


def _eval_scatter(  # noqa: C901, PLR0912, PLR0915 - faithful byte-level GPU scatter simulator
    arena: _FakeArena,
    spec: AmdScatterSpec,
) -> None:
    validate_scatter_spec(spec)
    sig = scatter_signature(spec)
    img = scatter_kernel(sig)
    packed = scatter_kernargs(img, spec)
    fields = struct.unpack(_SCATTER_UNPACK_FMT, packed[:AMD_SCATTER_KERNARG_SIZE])

    out_va, idx_va, src_va, acc_va, count_va, error_va = fields[:6]
    dim_size, idx_dim_size, out_d_st, idx_d_st, src_d_st = fields[6:11]
    outer_strides = (fields[11:16], fields[16:21], fields[21:26])
    outer_sizes = fields[26:31]
    outer_elements, outer_rank, opcode, include_self, _ = fields[31:36]

    global_threads, local_threads = scatter_launch(spec)
    workgroups = global_threads // local_threads
    dt = spec.output.dtype
    is_float = scatter_compute_dtype(dt) is AmdElementwiseDType.FP32

    for wg in range(workgroups):
        if wg >= outer_elements or idx_dim_size <= 0:
            continue
        out_b, idx_b, src_b = _decompose_scatter_outer(wg, outer_rank, outer_sizes, outer_strides)
        if opcode == 0:
            for k in range(idx_dim_size):
                idx_val = int(
                    _read_scalar(arena, idx_va, idx_b + k * idx_d_st, AmdElementwiseDType.INT64)
                )
                if idx_val < 0 or idx_val >= dim_size:
                    if error_va != 0:
                        arena.write(error_va, struct.pack("<I", 1))
                else:
                    raw = _read_scalar(arena, src_va, src_b + k * src_d_st, dt)
                    if dt is AmdElementwiseDType.BOOL:
                        raw = 1 if int(raw) != 0 else 0
                    _write_scalar(arena, out_va, out_b + idx_val * out_d_st, dt, raw)
            continue

        acc_dt = scatter_compute_dtype(dt)
        fiber_base = wg * dim_size
        for d in range(dim_size):
            _write_scalar(arena, acc_va, fiber_base + d, acc_dt, 0.0 if is_float else 0)
            arena.write(count_va + (fiber_base + d) * 4, struct.pack("<I", 0))

        for k in range(idx_dim_size):
            idx_val = int(
                _read_scalar(arena, idx_va, idx_b + k * idx_d_st, AmdElementwiseDType.INT64)
            )
            if idx_val < 0 or idx_val >= dim_size:
                if error_va != 0:
                    arena.write(error_va, struct.pack("<I", 1))
                continue
            src_val = _read_scalar(arena, src_va, src_b + k * src_d_st, dt)
            cnt_off = count_va + (fiber_base + idx_val) * 4
            prev_cnt = struct.unpack("<I", arena.read(cnt_off, 4))[0]
            if is_float:
                fval = float(src_val)
                cur = (
                    fval
                    if prev_cnt == 0
                    else _combine_float(
                        float(_read_scalar(arena, acc_va, fiber_base + idx_val, acc_dt)),
                        fval,
                        opcode,
                    )
                )
                _write_scalar(arena, acc_va, fiber_base + idx_val, acc_dt, cur)
            else:
                ival = int(src_val)
                cur_i = (
                    ival
                    if prev_cnt == 0
                    else _combine_int(
                        int(_read_scalar(arena, acc_va, fiber_base + idx_val, acc_dt)),
                        ival,
                        opcode,
                    )
                )
                _write_scalar(arena, acc_va, fiber_base + idx_val, acc_dt, cur_i)
            arena.write(cnt_off, struct.pack("<I", prev_cnt + 1))

        for d in range(dim_size):
            cnt = struct.unpack("<I", arena.read(count_va + (fiber_base + d) * 4, 4))[0]
            if cnt == 0:
                continue
            out_pos = out_b + d * out_d_st
            if is_float:
                fv = float(_read_scalar(arena, acc_va, fiber_base + d, acc_dt))
                if include_self != 0:
                    self_f = float(_read_scalar(arena, out_va, out_pos, dt))
                    fv = _combine_float(self_f, fv, opcode)
                if opcode == 6:
                    denom_f = float(cnt + (1 if include_self != 0 else 0))
                    fv = _f32(fv / denom_f)
                _write_scalar(arena, out_va, out_pos, dt, fv)
            else:
                iv = int(_read_scalar(arena, acc_va, fiber_base + d, acc_dt))
                if include_self != 0:
                    self_i = int(_read_scalar(arena, out_va, out_pos, dt))
                    iv = _combine_int(self_i, iv, opcode)
                if opcode == 6:
                    if dt.element_size == 4:
                        iv = _i32_wrap(iv)
                    denom_i = cnt + (1 if include_self != 0 else 0)
                    q = math.trunc(iv / denom_i)
                    r = iv - q * denom_i
                    if r < 0:
                        q -= 1
                    iv = q
                _write_scalar(arena, out_va, out_pos, dt, iv)


def _eval_im2col_op(  # noqa: C901, PLR0912, PLR0915 - faithful host model of all 8 kernels
    arena: _FakeArena,
    spec: AmdIm2ColAnySpec,
) -> None:
    validate_im2col_spec(spec)
    sig = im2col_signature(spec)
    img = im2col_kernel(sig)
    packed = im2col_kernargs(img, spec)
    fields = struct.unpack(_IM2COL_UNPACK_FMT, packed[:AMD_IM2COL_KERNARG_SIZE])

    in_va, out_va, bias_va, total_elements = fields[:4]
    s0, s1, s2, s3 = fields[4:8]
    bias_stride, divisor_override = fields[8:10]
    (
        n_b,
        c_in,
        c_out,
        groups,
        h_in,
        w_in,
        h_out,
        w_out,
        k_h,
        k_w,
        sh,
        sw,
        ph,
        pw,
        dh,
        dw,
        count_include_pad,
        _,
    ) = fields[10:28]

    op = sig.operation
    in_dt = sig.in_dtype
    out_dt = sig.dtype

    if op is AmdIm2ColOperation.IM2COL:
        c_in_g = c_in // groups
        k_col_sz = c_in_g * k_h * k_w
        m_col_sz = n_b * h_out * w_out
        for idx in range(total_elements):
            m_col = idx % m_col_sz
            gk = idx // m_col_sz
            k_col = gk % k_col_sz
            g = gk // k_col_sz
            ow = m_col % w_out
            nh = m_col // w_out
            oh = nh % h_out
            nb = nh // h_out
            kw = k_col % k_w
            ckh = k_col // k_w
            kh = ckh % k_h
            ci_g = ckh // k_h
            ci = g * c_in_g + ci_g
            ih = oh * sh - ph + kh * dh
            iw = ow * sw - pw + kw * dw
            if 0 <= ih < h_in and 0 <= iw < w_in:
                val = _read_scalar(arena, in_va, nb * s0 + ci * s1 + ih * s2 + iw * s3, out_dt)
            else:
                val = 0.0
            _write_scalar(arena, out_va, idx, out_dt, val)
        return

    if op is AmdIm2ColOperation.COL2IM:
        c_in_g = c_in // groups
        k_col_sz = c_in_g * k_h * k_w
        m_col_sz = n_b * h_out * w_out
        for idx in range(total_elements):
            iw = idx % w_in
            t0 = idx // w_in
            ih = t0 % h_in
            t1 = t0 // h_in
            ci = t1 % c_in
            nb = t1 // c_in
            g = ci // c_in_g
            ci_g = ci % c_in_g
            g_base = (g * k_col_sz) * m_col_sz
            n_base = nb * h_out * w_out
            acc = 0.0
            for kh in range(k_h):
                tmp_h = ih + ph - kh * dh
                if tmp_h >= 0 and tmp_h % sh == 0:
                    oh = tmp_h // sh
                    if oh < h_out:
                        kh_row = (ci_g * k_h + kh) * k_w
                        oh_off = n_base + oh * w_out
                        for kw in range(k_w):
                            tmp_w = iw + pw - kw * dw
                            if tmp_w >= 0 and tmp_w % sw == 0:
                                ow = tmp_w // sw
                                if ow < w_out:
                                    col_off = g_base + (kh_row + kw) * m_col_sz + oh_off + ow
                                    acc = _f32(
                                        acc + float(_read_scalar(arena, in_va, col_off, in_dt))
                                    )
            _write_scalar(arena, out_va, idx, out_dt, acc)
        return

    if op is AmdIm2ColOperation.GCNL_TO_NCHW:
        l_sz = h_out * w_out
        for idx in range(total_elements):
            l_idx = idx % l_sz
            nc = idx // l_sz
            co = nc % c_out
            nb = nc // c_out
            src_off = (co * n_b + nb) * l_sz + l_idx
            val_f = float(_read_scalar(arena, in_va, src_off, in_dt))
            if bias_va != 0:
                val_f = _f32(val_f + float(_read_scalar(arena, bias_va, co * bias_stride, out_dt)))
            _write_scalar(arena, out_va, idx, out_dt, val_f)
        return

    if op is AmdIm2ColOperation.NCHW_TO_GCNL:
        l_sz = h_out * w_out
        nl_sz = n_b * l_sz
        for idx in range(total_elements):
            nl = idx % nl_sz
            co = idx // nl_sz
            l_idx = nl % l_sz
            nb = nl // l_sz
            ow = l_idx % w_out
            oh = l_idx // w_out
            src_off = nb * s0 + co * s1 + oh * s2 + ow * s3
            _write_scalar(arena, out_va, idx, out_dt, _read_scalar(arena, in_va, src_off, in_dt))
        return

    if op is AmdIm2ColOperation.AVG_POOL2D_FORWARD:
        for idx in range(total_elements):
            ow = idx % w_out
            t0 = idx // w_out
            oh = t0 % h_out
            t1 = t0 // h_out
            ch = t1 % c_in
            nb = t1 // c_in
            hs = oh * sh - ph
            ws = ow * sw - pw
            he = min(hs + k_h, h_in + ph)
            we = min(ws + k_w, w_in + pw)
            hsc = max(hs, 0)
            wsc = max(ws, 0)
            hec = min(he, h_in)
            wec = min(we, w_in)
            div_i = (
                divisor_override
                if divisor_override != 0
                else (
                    (he - hs) * (we - ws) if count_include_pad != 0 else (hec - hsc) * (wec - wsc)
                )
            )
            acc = 0.0
            nc_base = nb * s0 + ch * s1
            for ih in range(hsc, hec):
                for iw in range(wsc, wec):
                    acc = _f32(
                        acc + float(_read_scalar(arena, in_va, nc_base + ih * s2 + iw * s3, in_dt))
                    )
            _write_scalar(arena, out_va, idx, out_dt, _f32(acc / float(div_i)))
        return

    if op is AmdIm2ColOperation.AVG_POOL2D_BACKWARD:
        for idx in range(total_elements):
            iw = idx % w_in
            t0 = idx // w_in
            ih = t0 % h_in
            t1 = t0 // h_in
            ch = t1 % c_in
            nb = t1 // c_in
            oh_start = 0 if ih + ph < k_h else (ih + ph - k_h) // sh + 1
            oh_end = min((ih + ph) // sh + 1, h_out)
            ow_start = 0 if iw + pw < k_w else (iw + pw - k_w) // sw + 1
            ow_end = min((iw + pw) // sw + 1, w_out)
            nc_base = nb * s0 + ch * s1
            acc = 0.0
            for oh in range(oh_start, oh_end):
                hs = oh * sh - ph
                he = min(hs + k_h, h_in + ph)
                hsc = max(hs, 0)
                hec = min(he, h_in)
                for ow in range(ow_start, ow_end):
                    ws = ow * sw - pw
                    we = min(ws + k_w, w_in + pw)
                    wsc = max(ws, 0)
                    wec = min(we, w_in)
                    div_i = (
                        divisor_override
                        if divisor_override != 0
                        else (
                            (he - hs) * (we - ws)
                            if count_include_pad != 0
                            else (hec - hsc) * (wec - wsc)
                        )
                    )
                    go = float(_read_scalar(arena, in_va, nc_base + oh * s2 + ow * s3, in_dt))
                    acc = _f32(acc + _f32(go / float(div_i)))
            _write_scalar(arena, out_va, idx, out_dt, acc)
        return

    if op is AmdIm2ColOperation.ADAPTIVE_AVG_POOL2D_FORWARD:
        for idx in range(total_elements):
            ow = idx % w_out
            t0 = idx // w_out
            oh = t0 % h_out
            t1 = t0 // h_out
            ch = t1 % c_in
            nb = t1 // c_in
            ih0 = (oh * h_in) // h_out
            ih1 = ((oh + 1) * h_in + h_out - 1) // h_out
            iw0 = (ow * w_in) // w_out
            iw1 = ((ow + 1) * w_in + w_out - 1) // w_out
            area = (ih1 - ih0) * (iw1 - iw0)
            nc_base = nb * s0 + ch * s1
            acc = 0.0
            for ih in range(ih0, ih1):
                for iw in range(iw0, iw1):
                    acc = _f32(
                        acc + float(_read_scalar(arena, in_va, nc_base + ih * s2 + iw * s3, in_dt))
                    )
            _write_scalar(arena, out_va, idx, out_dt, _f32(acc / float(area)))
        return

    for idx in range(total_elements):
        iw = idx % w_in
        t0 = idx // w_in
        ih = t0 % h_in
        t1 = t0 // h_in
        ch = t1 % c_in
        nb = t1 // c_in
        oh0 = (ih * h_out) // h_in
        oh1 = ((ih + 1) * h_out + h_in - 1) // h_in
        ow0 = (iw * w_out) // w_in
        ow1 = ((iw + 1) * w_out + w_in - 1) // w_in
        nc_base = nb * s0 + ch * s1
        acc = 0.0
        for oh in range(oh0, oh1):
            ih0 = (oh * h_in) // h_out
            ih1 = ((oh + 1) * h_in + h_out - 1) // h_out
            for ow in range(ow0, ow1):
                iw0 = (ow * w_in) // w_out
                iw1 = ((ow + 1) * w_in + w_out - 1) // w_out
                area = (ih1 - ih0) * (iw1 - iw0)
                go = float(_read_scalar(arena, in_va, nc_base + oh * s2 + ow * s3, in_dt))
                acc = _f32(acc + _f32(go / float(area)))
        _write_scalar(arena, out_va, idx, out_dt, acc)


def _run_host_scatter(  # noqa: PLR0913 - mirrors PyTorch scatter/scatter_reduce signature
    self_t: torch.Tensor,
    dim: int,
    index_t: torch.Tensor,
    src_t: torch.Tensor,
    operation: AmdScatterOperation,
    *,
    include_self: bool = True,
    with_error_flag: bool = True,
) -> tuple[torch.Tensor, int]:
    arena = _FakeArena()
    out_clone = self_t.clone()
    out_va, out_op = arena.alloc_tensor(out_clone)
    _, idx_op = arena.alloc_tensor(index_t)
    _, src_op = arena.alloc_tensor(src_t)

    draft = AmdScatterSpec(
        operation=operation,
        dim=dim,
        out_sizes=tuple(out_clone.shape),
        idx_sizes=tuple(index_t.shape),
        output=out_op,
        index=idx_op,
        src=src_op,
        include_self=include_self,
    )
    acc_bytes, count_bytes = scatter_workspace_sizes(draft)
    acc_va = arena.alloc(acc_bytes) if acc_bytes > 0 else 0
    count_va = arena.alloc(count_bytes) if count_bytes > 0 else 0
    err_va = arena.alloc(4) if with_error_flag else 0

    spec = AmdScatterSpec(
        operation=operation,
        dim=dim,
        out_sizes=tuple(out_clone.shape),
        idx_sizes=tuple(index_t.shape),
        output=out_op,
        index=idx_op,
        src=src_op,
        include_self=include_self,
        acc_va=acc_va,
        count_va=count_va,
        error_va=err_va,
    )
    _eval_scatter(arena, spec)
    flag = struct.unpack("<I", arena.read(err_va, 4))[0] if err_va != 0 else 0
    result = arena.read_tensor(
        out_va, tuple(out_clone.shape), out_clone.dtype, tuple(out_clone.stride())
    )
    return result, flag


@pytest.mark.parametrize("sig", all_scatter_signatures())
def test_audit_all_scatter_kernel_variants(sig: AmdScatterSignature) -> None:
    kind = "reduce" if sig.is_reduce else "src"
    report = lint_hip_kernel(
        scatter_kernel_source(sig),
        kernel_name=f"scatter_{kind}_{sig.dtype.value}",
    )
    assert report.wave32 is True
    assert report.private_segment_bytes == 0
    assert report.enable_private_segment_sgpr == 0
    assert report.vgpr_spill_count == 0
    assert report.sgpr_spill_count == 0
    assert report.kernarg_bytes <= DEFAULT_MAX_KERNARG_BYTES
    assert report.lds_bytes <= AMD_SCATTER_MAX_LDS_BYTES
    assert report.lds_bytes <= DEFAULT_MAX_LDS_BYTES
    assert report.image_bytes <= DEFAULT_MAX_IMAGE_BYTES

    cached = scatter_kernel(sig)
    assert cached.private_segment_size == 0
    assert cached.kernarg_segment_size == report.kernarg_bytes


@pytest.mark.parametrize("sig", all_im2col_signatures())
def test_audit_all_im2col_and_pool2d_kernel_variants(sig: AmdIm2ColSignature) -> None:
    suffix = (
        sig.dtype.value
        if sig.in_dtype is sig.dtype
        else f"{sig.in_dtype.value}_to_{sig.dtype.value}"
    )
    report = lint_hip_kernel(
        im2col_kernel_source(sig),
        kernel_name=f"{sig.operation.value}_{suffix}",
    )
    assert report.wave32 is True
    assert report.private_segment_bytes == 0
    assert report.enable_private_segment_sgpr == 0
    assert report.vgpr_spill_count == 0
    assert report.sgpr_spill_count == 0
    assert report.kernarg_bytes <= DEFAULT_MAX_KERNARG_BYTES
    assert report.lds_bytes == 0
    assert report.image_bytes <= DEFAULT_MAX_IMAGE_BYTES

    cached = im2col_kernel(sig)
    assert cached.private_segment_size == 0
    assert cached.kernarg_segment_size == report.kernarg_bytes


def test_scatter_validation_rejects_invalid_specs() -> None:
    out_op = AmdGenericOperand(_BASE_VA, AmdElementwiseDType.FP32, (4, 1))
    idx_op = AmdGenericOperand(_BASE_VA + _ARENA_STEP, AmdElementwiseDType.INT64, (2, 1))
    src_op = AmdGenericOperand(_BASE_VA + 2 * _ARENA_STEP, AmdElementwiseDType.FP32, (2, 1))
    acc_va = _BASE_VA + 3 * _ARENA_STEP
    cnt_va = _BASE_VA + 4 * _ARENA_STEP

    valid_src = AmdScatterSpec(
        AmdScatterOperation.SCATTER_SRC, 1, (3, 4), (2, 2), out_op, idx_op, src_op
    )
    assert scatter_launch(valid_src) == (
        2 * AMD_SCATTER_SRC_LOCAL_THREADS,
        AMD_SCATTER_SRC_LOCAL_THREADS,
    )
    validate_scatter_spec(valid_src)

    bad_outer = AmdScatterSpec(
        AmdScatterOperation.SCATTER_SRC, 1, (2, 4), (3, 2), out_op, idx_op, src_op
    )
    with pytest.raises(ValueError, match="exceeds"):
        validate_scatter_spec(bad_outer)

    bad_inc = AmdScatterSpec(
        AmdScatterOperation.SCATTER_ADD,
        1,
        (3, 4),
        (2, 2),
        out_op,
        idx_op,
        src_op,
        include_self=False,
        acc_va=acc_va,
        count_va=cnt_va,
    )
    with pytest.raises(ValueError, match="include_self=True"):
        validate_scatter_spec(bad_inc)

    bool_out = AmdGenericOperand(_BASE_VA, AmdElementwiseDType.BOOL, (4, 1))
    bool_src = AmdGenericOperand(_BASE_VA + 2 * _ARENA_STEP, AmdElementwiseDType.BOOL, (2, 1))
    bad_bool = AmdScatterSpec(
        AmdScatterOperation.SCATTER_ADD,
        1,
        (3, 4),
        (2, 2),
        bool_out,
        idx_op,
        bool_src,
        acc_va=acc_va,
        count_va=cnt_va,
    )
    with pytest.raises(ValueError, match="not supported"):
        validate_scatter_spec(bad_bool)

    overlap = AmdScatterSpec(
        AmdScatterOperation.SCATTER_SRC, 1, (3, 4), (2, 2), out_op, idx_op, out_op
    )
    with pytest.raises(ValueError, match="overlap"):
        validate_scatter_spec(overlap)

    i64_out = AmdGenericOperand(_BASE_VA, AmdElementwiseDType.INT64, (4, 1))
    same_idx_src = AmdScatterSpec(
        AmdScatterOperation.SCATTER_SRC, 1, (3, 4), (2, 2), i64_out, idx_op, idx_op
    )
    validate_scatter_spec(same_idx_src)

    valid_red = AmdScatterSpec(
        AmdScatterOperation.REDUCE_MEAN,
        1,
        (3, 4),
        (2, 2),
        out_op,
        idx_op,
        src_op,
        include_self=False,
        acc_va=acc_va,
        count_va=cnt_va,
    )
    assert scatter_launch(valid_red) == (
        2 * AMD_SCATTER_REDUCE_LOCAL_THREADS,
        AMD_SCATTER_REDUCE_LOCAL_THREADS,
    )
    validate_scatter_spec(valid_red)


def test_im2col_and_pool2d_validation_rejects_invalid_specs() -> None:
    va0 = _BASE_VA
    va1 = _BASE_VA + _ARENA_STEP

    with pytest.raises(ValueError, match="divisible by groups"):
        validate_im2col_spec(
            AmdIm2ColSpec(
                AmdIm2ColOperation.IM2COL,
                AmdElementwiseDType.FP32,
                va0,
                va1,
                1,
                5,
                8,
                8,
                3,
                3,
                groups=2,
            )
        )

    with pytest.raises(ValueError, match="exceeds padded input"):
        conv2d_output_size(4, 4, 3, 3, dh=2, dw=2)

    with pytest.raises(ValueError, match="at most half of kernel"):
        avg_pool2d_output_size(8, 8, 3, 3, 1, 1, ph=2, pw=0)

    with pytest.raises(ValueError, match="overlap"):
        validate_im2col_spec(
            AmdPool2dSpec(
                AmdIm2ColOperation.ADAPTIVE_AVG_POOL2D_FORWARD,
                AmdElementwiseDType.FP32,
                va0,
                va0,
                1,
                2,
                4,
                4,
                2,
                2,
            )
        )

    good = AmdPool2dSpec(
        AmdIm2ColOperation.ADAPTIVE_AVG_POOL2D_FORWARD,
        AmdElementwiseDType.BF16,
        va0,
        va1,
        2,
        4,
        7,
        7,
        3,
        5,
    )
    assert im2col_launch(good) == (AMD_IM2COL_LOCAL_THREADS, AMD_IM2COL_LOCAL_THREADS)


@pytest.mark.parametrize(
    "dtype",
    [
        torch.float32,
        torch.bfloat16,
        torch.float16,
        torch.int64,
        torch.int32,
        torch.uint8,
        torch.bool,
    ],
)
def test_scatter_src_all_dtypes_duplicates_strided_and_empty(dtype: torch.dtype) -> None:
    gen = torch.Generator().manual_seed(1234)
    if dtype is torch.bool:
        base = torch.randint(0, 2, (3, 5, 4), generator=gen, dtype=torch.uint8).bool()
        src_full = torch.randint(0, 2, (4, 8, 6), generator=gen, dtype=torch.uint8).bool()
    elif dtype.is_floating_point:
        base = torch.randn((3, 5, 4), generator=gen, dtype=torch.float32).to(dtype)
        src_full = torch.randn((4, 8, 6), generator=gen, dtype=torch.float32).to(dtype)
    else:
        base = torch.randint(0, 50, (3, 5, 4), generator=gen, dtype=dtype)
        src_full = torch.randint(0, 50, (4, 8, 6), generator=gen, dtype=dtype)

    idx = torch.randint(0, 5, (2, 7, 3), generator=gen, dtype=torch.int64)
    src_strided = src_full[:2, :7, ::2]

    got, err = _run_host_scatter(base, 1, idx, src_strided, AmdScatterOperation.SCATTER_SRC)
    expected = base.scatter(1, idx, src_strided)
    assert err == 0
    assert torch.equal(got, expected)

    empty_idx = torch.zeros((2, 0, 3), dtype=torch.int64)
    empty_src = src_full[:2, :0, :3]
    got_empty, err_empty = _run_host_scatter(
        base, 1, empty_idx, empty_src, AmdScatterOperation.SCATTER_SRC
    )
    assert err_empty == 0
    assert torch.equal(got_empty, base)


def test_scatter_oob_flags_error_va_and_skips_bad_writes() -> None:
    for op in (
        AmdScatterOperation.SCATTER_SRC,
        AmdScatterOperation.SCATTER_ADD,
        AmdScatterOperation.REDUCE_SUM,
    ):
        base = torch.tensor([[10.0, 20.0, 30.0], [40.0, 50.0, 60.0]], dtype=torch.float32)
        idx = torch.tensor([[-1, 1, 3], [0, 99, 2]], dtype=torch.int64)
        src = torch.tensor([[999.0, 5.0, 888.0], [7.0, 777.0, 9.0]], dtype=torch.float32)
        got, flag = _run_host_scatter(base, 1, idx, src, op)
        assert flag == 1
        if op is AmdScatterOperation.SCATTER_SRC:
            assert torch.equal(got, torch.tensor([[10.0, 5.0, 30.0], [7.0, 50.0, 9.0]]))
        else:
            assert torch.equal(got, torch.tensor([[10.0, 25.0, 30.0], [47.0, 50.0, 69.0]]))


@pytest.mark.parametrize(
    ("mode_str", "op"),
    [
        ("sum", AmdScatterOperation.REDUCE_SUM),
        ("prod", AmdScatterOperation.REDUCE_PROD),
        ("amax", AmdScatterOperation.REDUCE_AMAX),
        ("amin", AmdScatterOperation.REDUCE_AMIN),
        ("mean", AmdScatterOperation.REDUCE_MEAN),
    ],
)
@pytest.mark.parametrize("include_self", [True, False])
@pytest.mark.parametrize(
    "dtype",
    [torch.float32, torch.bfloat16, torch.float16, torch.int64, torch.int32],
)
def test_scatter_reduce_all_modes_include_self_and_dtypes(
    mode_str: str,
    op: AmdScatterOperation,
    *,
    include_self: bool,
    dtype: torch.dtype,
) -> None:
    gen = torch.Generator().manual_seed(42)
    if dtype.is_floating_point:
        base = (torch.randn((3, 6, 4), generator=gen, dtype=torch.float32) * 1.5).to(dtype)
        src = (torch.randn((2, 8, 3), generator=gen, dtype=torch.float32) * 1.5).to(dtype)
    else:
        base = torch.randint(-6, 7, (3, 6, 4), generator=gen, dtype=dtype)
        src = torch.randint(-5, 6, (2, 8, 3), generator=gen, dtype=dtype)

    allowed_indices = torch.tensor([0, 1, 3, 5], dtype=torch.int64)
    idx = allowed_indices[torch.randint(0, 4, (2, 8, 3), generator=gen)]

    got, flag = _run_host_scatter(base, 1, idx, src, op, include_self=include_self)
    assert flag == 0

    if dtype in {torch.bfloat16, torch.float16}:
        # GPU accumulates in FP32 and rounds once, matching FP32 oracle rounded to dtype.
        ref_fp32 = torch.scatter_reduce(
            base.float(), 1, idx, src.float(), reduce=mode_str, include_self=include_self
        ).to(dtype)
        tol = 2e-2 if dtype is torch.bfloat16 else 3e-3
        torch.testing.assert_close(got, ref_fp32, rtol=tol, atol=tol)
    elif dtype is torch.float32:
        ref = torch.scatter_reduce(base, 1, idx, src, reduce=mode_str, include_self=include_self)
        torch.testing.assert_close(got, ref, rtol=1e-5, atol=1e-6)
    else:
        ref = torch.scatter_reduce(base, 1, idx, src, reduce=mode_str, include_self=include_self)
        assert torch.equal(got, ref)


def test_scatter_reduce_nan_propagation_and_untouched_nan_rules() -> None:
    for op, mode in (
        (AmdScatterOperation.REDUCE_AMAX, "amax"),
        (AmdScatterOperation.REDUCE_AMIN, "amin"),
    ):
        # Position 0 has self=NaN and IS targeted; position 1 has self=NaN and is UNTOUCHED;
        # position 2 has finite self=5.0 and receives src=[2.0, NaN].
        base = torch.tensor([math.nan, math.nan, 5.0, -3.0], dtype=torch.float32)
        idx = torch.tensor([0, 0, 2, 2], dtype=torch.int64)
        src = torch.tensor([1.0, 4.0, 2.0, math.nan], dtype=torch.float32)

        for inc in (True, False):
            got, flag = _run_host_scatter(base, 0, idx, src, op, include_self=inc)
            ref = torch.scatter_reduce(base, 0, idx, src, reduce=mode, include_self=inc)
            assert flag == 0
            assert torch.equal(torch.isnan(got), torch.isnan(ref))
            finite_mask = ~torch.isnan(ref)
            assert torch.equal(got[finite_mask], ref[finite_mask])


@settings(max_examples=35, deadline=None)
@given(
    rank=st.integers(min_value=1, max_value=5),
    seed=st.integers(min_value=0, max_value=100_000),
    op_choice=st.sampled_from(list(AmdScatterOperation)),
    include_self=st.booleans(),
    dtype=st.sampled_from([torch.float32, torch.bfloat16, torch.int64, torch.int32]),
)
def test_hypothesis_scatter_family_matches_pytorch(
    rank: int,
    seed: int,
    op_choice: AmdScatterOperation,
    *,
    include_self: bool,
    dtype: torch.dtype,
) -> None:
    if op_choice in {AmdScatterOperation.SCATTER_SRC, AmdScatterOperation.SCATTER_ADD}:
        include_self = True
    gen = torch.Generator().manual_seed(seed)
    dim = int(torch.randint(0, rank, (1,), generator=gen).item())
    out_sizes = [int(torch.randint(2, 6, (1,), generator=gen).item()) for _ in range(rank)]
    idx_sizes = [
        int(torch.randint(1, out_sizes[d] + 1, (1,), generator=gen).item())
        if d != dim
        else int(torch.randint(0, out_sizes[d] + 3, (1,), generator=gen).item())
        for d in range(rank)
    ]

    if dtype.is_floating_point:
        base = torch.randn(out_sizes, generator=gen, dtype=torch.float32).to(dtype)
        src = torch.randn(idx_sizes, generator=gen, dtype=torch.float32).to(dtype)
    else:
        base = torch.randint(-4, 5, out_sizes, generator=gen, dtype=dtype)
        src = torch.randint(-3, 4, idx_sizes, generator=gen, dtype=dtype)
    idx = torch.randint(0, out_sizes[dim], idx_sizes, generator=gen, dtype=torch.int64)

    got, flag = _run_host_scatter(base, dim, idx, src, op_choice, include_self=include_self)
    assert flag == 0

    if op_choice is AmdScatterOperation.SCATTER_SRC:
        assert torch.equal(got, base.scatter(dim, idx, src))
    elif op_choice is AmdScatterOperation.SCATTER_ADD:
        if dtype is torch.bfloat16:
            ref = base.float().scatter_add(dim, idx, src.float()).to(dtype)
            torch.testing.assert_close(got, ref, rtol=2e-2, atol=2e-2)
        elif dtype is torch.float32:
            torch.testing.assert_close(got, base.scatter_add(dim, idx, src), rtol=1e-5, atol=1e-6)
        else:
            assert torch.equal(got, base.scatter_add(dim, idx, src))
    else:
        mode = op_choice.value.removeprefix("reduce_")
        if dtype is torch.bfloat16:
            ref = torch.scatter_reduce(
                base.float(), dim, idx, src.float(), reduce=mode, include_self=include_self
            ).to(dtype)
            torch.testing.assert_close(got, ref, rtol=2e-2, atol=2e-2)
        elif dtype is torch.float32:
            ref = torch.scatter_reduce(base, dim, idx, src, reduce=mode, include_self=include_self)
            torch.testing.assert_close(got, ref, rtol=1e-5, atol=1e-5)
        else:
            ref = torch.scatter_reduce(base, dim, idx, src, reduce=mode, include_self=include_self)
            assert torch.equal(got, ref)


def _run_conv2d_pipeline(  # noqa: PLR0913 - full forward + backward conv2d test harness
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    grad_out: torch.Tensor,
    *,
    stride: tuple[int, int],
    padding: tuple[int, int],
    dilation: tuple[int, int],
    groups: int,
    fp32_gemm_accum: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    arena = _FakeArena()
    dtype = x.dtype
    amd_dt = _TORCH_TO_AMD_DTYPE[dtype]
    n_b, c_in, h_in, w_in = x.shape
    c_out, c_in_g, k_h, k_w = weight.shape
    sh, sw = stride
    ph, pw = padding
    dh, dw = dilation
    h_out, w_out = conv2d_output_size(h_in, w_in, k_h, k_w, sh, sw, ph, pw, dh, dw)

    x_va, x_op = arena.alloc_tensor(x)
    k_col = c_in_g * k_h * k_w
    m_col = n_b * h_out * w_out
    col_va = arena.alloc(groups * k_col * m_col * amd_dt.element_size)

    im2col_sp = AmdIm2ColSpec(
        operation=AmdIm2ColOperation.IM2COL,
        dtype=amd_dt,
        in_va=x_va,
        out_va=col_va,
        batch=n_b,
        channels=c_in,
        in_h=h_in,
        in_w=w_in,
        kernel_h=k_h,
        kernel_w=k_w,
        groups=groups,
        stride_h=sh,
        stride_w=sw,
        pad_h=ph,
        pad_w=pw,
        dilation_h=dh,
        dilation_w=dw,
        in_strides=(
            int(x_op.strides[0]),
            int(x_op.strides[1]),
            int(x_op.strides[2]),
            int(x_op.strides[3]),
        ),
    )
    _eval_im2col_op(arena, im2col_sp)
    col_t = arena.read_tensor(col_va, (groups, k_col, m_col), dtype)

    c_out_g = c_out // groups
    w_3d = weight.contiguous().view(groups, c_out_g, k_col)
    gcnl_f32 = torch.bmm(w_3d.float(), col_t.float())
    use_f32_in = fp32_gemm_accum and dtype is not torch.float32
    gcnl_t = gcnl_f32 if use_f32_in else gcnl_f32.to(dtype)
    gcnl_va, _ = arena.alloc_tensor(gcnl_t.contiguous())

    bias_va = 0
    bias_st = 1
    if bias is not None:
        bias_va, bias_op = arena.alloc_tensor(bias)
        bias_st = int(bias_op.strides[0])

    y_va = arena.alloc(n_b * c_out * h_out * w_out * amd_dt.element_size)
    pack_sp = AmdConvLayoutSpec(
        operation=AmdIm2ColOperation.GCNL_TO_NCHW,
        dtype=amd_dt,
        in_va=gcnl_va,
        out_va=y_va,
        batch=n_b,
        channels=c_out,
        out_h=h_out,
        out_w=w_out,
        groups=groups,
        bias_va=bias_va,
        bias_stride=bias_st,
        in_dtype=AmdElementwiseDType.FP32 if use_f32_in else None,
    )
    _eval_im2col_op(arena, pack_sp)
    y_out = arena.read_tensor(y_va, (n_b, c_out, h_out, w_out), dtype)

    go_va, go_op = arena.alloc_tensor(grad_out)
    grad_gcnl_va = arena.alloc(groups * c_out_g * m_col * amd_dt.element_size)
    unpack_sp = AmdConvLayoutSpec(
        operation=AmdIm2ColOperation.NCHW_TO_GCNL,
        dtype=amd_dt,
        in_va=go_va,
        out_va=grad_gcnl_va,
        batch=n_b,
        channels=c_out,
        out_h=h_out,
        out_w=w_out,
        groups=groups,
        in_strides=(
            int(go_op.strides[0]),
            int(go_op.strides[1]),
            int(go_op.strides[2]),
            int(go_op.strides[3]),
        ),
    )
    _eval_im2col_op(arena, unpack_sp)
    grad_gcnl = arena.read_tensor(grad_gcnl_va, (groups, c_out_g, m_col), dtype)

    grad_w = (
        torch.bmm(grad_gcnl.float(), col_t.float().transpose(1, 2))
        .to(dtype)
        .view(c_out, c_in_g, k_h, k_w)
    )
    grad_col = torch.bmm(w_3d.float().transpose(1, 2), grad_gcnl.float()).to(dtype).contiguous()
    grad_col_va, _ = arena.alloc_tensor(grad_col)
    gx_va = arena.alloc(n_b * c_in * h_in * w_in * amd_dt.element_size)

    col2im_sp = AmdIm2ColSpec(
        operation=AmdIm2ColOperation.COL2IM,
        dtype=amd_dt,
        in_va=grad_col_va,
        out_va=gx_va,
        batch=n_b,
        channels=c_in,
        in_h=h_in,
        in_w=w_in,
        kernel_h=k_h,
        kernel_w=k_w,
        groups=groups,
        stride_h=sh,
        stride_w=sw,
        pad_h=ph,
        pad_w=pw,
        dilation_h=dh,
        dilation_w=dw,
    )
    _eval_im2col_op(arena, col2im_sp)
    grad_x = arena.read_tensor(gx_va, (n_b, c_in, h_in, w_in), dtype)
    grad_b = grad_out.float().sum(dim=(0, 2, 3)).to(dtype) if bias is not None else None
    return y_out, grad_x, grad_w, grad_b


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("groups", [1, 2, 4])
@pytest.mark.parametrize("dilation", [(1, 1), (2, 2), (1, 2)])
@pytest.mark.parametrize("with_bias", [True, False])
def test_conv2d_forward_and_backward_groups_dilation_strided(
    dtype: torch.dtype,
    groups: int,
    dilation: tuple[int, int],
    *,
    with_bias: bool,
) -> None:
    gen = torch.Generator().manual_seed(777)
    n_b, c_in, c_out = 2, 4, 8
    h_in, w_in = 7, 8
    k_h, k_w = 3, 2
    stride = (2, 1)
    padding = (1, 1)

    x_base = (
        torch.randn((n_b, c_in, h_in, w_in), generator=gen, dtype=torch.float32)
        .to(dtype)
        .contiguous(memory_format=torch.channels_last)
        .detach()
        .requires_grad_()
    )
    w_base = (
        torch.randn((c_out, c_in // groups, k_h, k_w), generator=gen, dtype=torch.float32)
        .to(dtype)
        .detach()
        .requires_grad_()
    )
    b_base = (
        torch.randn((c_out,), generator=gen, dtype=torch.float32)
        .to(dtype)
        .detach()
        .requires_grad_()
        if with_bias
        else None
    )

    y_ref = F.conv2d(
        x_base.float(),
        w_base.float(),
        b_base.float() if b_base is not None else None,
        stride=stride,
        padding=padding,
        dilation=dilation,
        groups=groups,
    )
    go_raw = (
        torch.randn(y_ref.shape, generator=gen, dtype=torch.float32)
        .to(dtype)
        .contiguous(memory_format=torch.channels_last)
    )
    y_ref.backward(go_raw.float())

    y_got, gx_got, gw_got, gb_got = _run_conv2d_pipeline(
        x_base,
        w_base,
        b_base,
        go_raw,
        stride=stride,
        padding=padding,
        dilation=dilation,
        groups=groups,
        fp32_gemm_accum=True,
    )

    tol = {torch.float32: 1e-5, torch.float16: 5e-3, torch.bfloat16: 3e-2}[dtype]
    torch.testing.assert_close(y_got, y_ref.detach().to(dtype), rtol=tol, atol=tol)
    assert x_base.grad is not None
    assert w_base.grad is not None
    torch.testing.assert_close(gx_got, x_base.grad.to(dtype), rtol=tol, atol=tol)
    torch.testing.assert_close(gw_got, w_base.grad.to(dtype), rtol=tol, atol=tol)
    if with_bias:
        assert b_base is not None
        assert b_base.grad is not None
        assert gb_got is not None
        torch.testing.assert_close(gb_got, b_base.grad.to(dtype), rtol=tol, atol=tol)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("ceil_mode", [False, True])
@pytest.mark.parametrize("count_include_pad", [False, True])
@pytest.mark.parametrize("divisor_override", [None, 5, -3])
def test_avg_pool2d_forward_and_backward_all_flags(
    dtype: torch.dtype,
    *,
    ceil_mode: bool,
    count_include_pad: bool,
    divisor_override: int | None,
) -> None:
    gen = torch.Generator().manual_seed(909)
    n_b, c_cnt, h_in, w_in = 2, 3, 7, 8
    kh, kw, sh, sw, ph, pw = 3, 2, 2, 3, 1, 1
    out_h, out_w = avg_pool2d_output_size(h_in, w_in, kh, kw, sh, sw, ph, pw, ceil_mode=ceil_mode)

    x = (
        torch.randn((n_b, c_cnt, h_in, w_in), generator=gen, dtype=torch.float32)
        .to(dtype)
        .contiguous(memory_format=torch.channels_last)
    )
    x_ref = x.float().detach().requires_grad_()
    y_ref = F.avg_pool2d(
        x_ref,
        (kh, kw),
        (sh, sw),
        (ph, pw),
        ceil_mode=ceil_mode,
        count_include_pad=count_include_pad,
        divisor_override=divisor_override,
    )
    assert y_ref.shape == (n_b, c_cnt, out_h, out_w)
    go = torch.randn_like(y_ref).to(dtype).contiguous(memory_format=torch.channels_last)
    y_ref.backward(go.float())
    assert x_ref.grad is not None

    arena = _FakeArena()
    amd_dt = _TORCH_TO_AMD_DTYPE[dtype]
    x_va, x_op = arena.alloc_tensor(x)
    y_va = arena.alloc(n_b * c_cnt * out_h * out_w * amd_dt.element_size)

    fwd_sp = AmdPool2dSpec(
        operation=AmdIm2ColOperation.AVG_POOL2D_FORWARD,
        dtype=amd_dt,
        in_va=x_va,
        out_va=y_va,
        batch=n_b,
        channels=c_cnt,
        in_h=h_in,
        in_w=w_in,
        out_h=out_h,
        out_w=out_w,
        kernel_h=kh,
        kernel_w=kw,
        stride_h=sh,
        stride_w=sw,
        pad_h=ph,
        pad_w=pw,
        count_include_pad=count_include_pad,
        divisor_override=0 if divisor_override is None else divisor_override,
        in_strides=(
            int(x_op.strides[0]),
            int(x_op.strides[1]),
            int(x_op.strides[2]),
            int(x_op.strides[3]),
        ),
    )
    _eval_im2col_op(arena, fwd_sp)
    y_got = arena.read_tensor(y_va, (n_b, c_cnt, out_h, out_w), dtype)

    go_va, go_op = arena.alloc_tensor(go)
    gx_va = arena.alloc(n_b * c_cnt * h_in * w_in * amd_dt.element_size)
    bwd_sp = AmdPool2dSpec(
        operation=AmdIm2ColOperation.AVG_POOL2D_BACKWARD,
        dtype=amd_dt,
        in_va=go_va,
        out_va=gx_va,
        batch=n_b,
        channels=c_cnt,
        in_h=h_in,
        in_w=w_in,
        out_h=out_h,
        out_w=out_w,
        kernel_h=kh,
        kernel_w=kw,
        stride_h=sh,
        stride_w=sw,
        pad_h=ph,
        pad_w=pw,
        count_include_pad=count_include_pad,
        divisor_override=0 if divisor_override is None else divisor_override,
        in_strides=(
            int(go_op.strides[0]),
            int(go_op.strides[1]),
            int(go_op.strides[2]),
            int(go_op.strides[3]),
        ),
    )
    _eval_im2col_op(arena, bwd_sp)
    gx_got = arena.read_tensor(gx_va, (n_b, c_cnt, h_in, w_in), dtype)

    tol = {torch.float32: 1e-5, torch.float16: 3e-3, torch.bfloat16: 2e-2}[dtype]
    torch.testing.assert_close(y_got, y_ref.detach().to(dtype), rtol=tol, atol=tol)
    torch.testing.assert_close(gx_got, x_ref.grad.to(dtype), rtol=tol, atol=tol)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("out_size", [(1, 1), (3, 5), (7, 7), (8, 4)])
def test_adaptive_avg_pool2d_forward_and_backward_down_and_upsample(
    dtype: torch.dtype,
    out_size: tuple[int, int],
) -> None:
    gen = torch.Generator().manual_seed(2026)
    n_b, c_cnt, h_in, w_in = 2, 3, 5, 6
    out_h, out_w = out_size

    x = (
        torch.randn((n_b, c_cnt, h_in, w_in), generator=gen, dtype=torch.float32)
        .to(dtype)
        .contiguous(memory_format=torch.channels_last)
    )
    x_ref = x.float().detach().requires_grad_()
    y_ref = F.adaptive_avg_pool2d(x_ref, out_size)
    go = torch.randn_like(y_ref).to(dtype).contiguous(memory_format=torch.channels_last)
    y_ref.backward(go.float())
    assert x_ref.grad is not None

    arena = _FakeArena()
    amd_dt = _TORCH_TO_AMD_DTYPE[dtype]
    x_va, x_op = arena.alloc_tensor(x)
    y_va = arena.alloc(n_b * c_cnt * out_h * out_w * amd_dt.element_size)

    fwd_sp = AmdPool2dSpec(
        operation=AmdIm2ColOperation.ADAPTIVE_AVG_POOL2D_FORWARD,
        dtype=amd_dt,
        in_va=x_va,
        out_va=y_va,
        batch=n_b,
        channels=c_cnt,
        in_h=h_in,
        in_w=w_in,
        out_h=out_h,
        out_w=out_w,
        in_strides=(
            int(x_op.strides[0]),
            int(x_op.strides[1]),
            int(x_op.strides[2]),
            int(x_op.strides[3]),
        ),
    )
    _eval_im2col_op(arena, fwd_sp)
    y_got = arena.read_tensor(y_va, (n_b, c_cnt, out_h, out_w), dtype)

    go_va, go_op = arena.alloc_tensor(go)
    gx_va = arena.alloc(n_b * c_cnt * h_in * w_in * amd_dt.element_size)
    bwd_sp = AmdPool2dSpec(
        operation=AmdIm2ColOperation.ADAPTIVE_AVG_POOL2D_BACKWARD,
        dtype=amd_dt,
        in_va=go_va,
        out_va=gx_va,
        batch=n_b,
        channels=c_cnt,
        in_h=h_in,
        in_w=w_in,
        out_h=out_h,
        out_w=out_w,
        in_strides=(
            int(go_op.strides[0]),
            int(go_op.strides[1]),
            int(go_op.strides[2]),
            int(go_op.strides[3]),
        ),
    )
    _eval_im2col_op(arena, bwd_sp)
    gx_got = arena.read_tensor(gx_va, (n_b, c_cnt, h_in, w_in), dtype)

    tol = {torch.float32: 1e-5, torch.float16: 3e-3, torch.bfloat16: 2e-2}[dtype]
    torch.testing.assert_close(y_got, y_ref.detach().to(dtype), rtol=tol, atol=tol)
    torch.testing.assert_close(gx_got, x_ref.grad.to(dtype), rtol=tol, atol=tol)


@settings(max_examples=25, deadline=None)
@given(
    h_in=st.integers(min_value=4, max_value=10),
    w_in=st.integers(min_value=4, max_value=10),
    kh=st.integers(min_value=1, max_value=4),
    kw=st.integers(min_value=1, max_value=4),
    sh=st.integers(min_value=1, max_value=3),
    sw=st.integers(min_value=1, max_value=3),
    ceil_mode=st.booleans(),
    count_include_pad=st.booleans(),
    seed=st.integers(min_value=0, max_value=50_000),
)
def test_hypothesis_avg_pool2d_and_adaptive_pool2d_match_pytorch(  # noqa: PLR0913 - Hypothesis dimensions
    *,
    h_in: int,
    w_in: int,
    kh: int,
    kw: int,
    sh: int,
    sw: int,
    ceil_mode: bool,
    count_include_pad: bool,
    seed: int,
) -> None:
    gen = torch.Generator().manual_seed(seed)
    ph = int(torch.randint(0, kh // 2 + 1, (1,), generator=gen).item())
    pw = int(torch.randint(0, kw // 2 + 1, (1,), generator=gen).item())
    out_h, out_w = avg_pool2d_output_size(h_in, w_in, kh, kw, sh, sw, ph, pw, ceil_mode=ceil_mode)

    x = torch.randn((1, 2, h_in, w_in), generator=gen, dtype=torch.float32)
    x_ref = x.clone().requires_grad_()
    y_ref = F.avg_pool2d(
        x_ref,
        (kh, kw),
        (sh, sw),
        (ph, pw),
        ceil_mode=ceil_mode,
        count_include_pad=count_include_pad,
    )
    go = torch.randn_like(y_ref)
    y_ref.backward(go)
    assert x_ref.grad is not None

    arena = _FakeArena()
    x_va, _ = arena.alloc_tensor(x)
    y_va = arena.alloc(2 * out_h * out_w * 4)
    _eval_im2col_op(
        arena,
        AmdPool2dSpec(
            AmdIm2ColOperation.AVG_POOL2D_FORWARD,
            AmdElementwiseDType.FP32,
            x_va,
            y_va,
            1,
            2,
            h_in,
            w_in,
            out_h,
            out_w,
            kh,
            kw,
            sh,
            sw,
            ph,
            pw,
            count_include_pad=count_include_pad,
        ),
    )
    torch.testing.assert_close(
        arena.read_tensor(y_va, (1, 2, out_h, out_w), torch.float32),
        y_ref.detach(),
        rtol=1e-5,
        atol=1e-6,
    )

    go_va, _ = arena.alloc_tensor(go)
    gx_va = arena.alloc(2 * h_in * w_in * 4)
    _eval_im2col_op(
        arena,
        AmdPool2dSpec(
            AmdIm2ColOperation.AVG_POOL2D_BACKWARD,
            AmdElementwiseDType.FP32,
            go_va,
            gx_va,
            1,
            2,
            h_in,
            w_in,
            out_h,
            out_w,
            kh,
            kw,
            sh,
            sw,
            ph,
            pw,
            count_include_pad=count_include_pad,
        ),
    )
    torch.testing.assert_close(
        arena.read_tensor(gx_va, (1, 2, h_in, w_in), torch.float32),
        x_ref.grad,
        rtol=1e-5,
        atol=1e-6,
    )


@settings(max_examples=20, deadline=None)
@given(
    h_in=st.integers(min_value=1, max_value=9),
    w_in=st.integers(min_value=1, max_value=9),
    out_h=st.integers(min_value=1, max_value=9),
    out_w=st.integers(min_value=1, max_value=9),
    seed=st.integers(min_value=0, max_value=50_000),
)
def test_hypothesis_adaptive_avg_pool2d_matches_pytorch(
    *,
    h_in: int,
    w_in: int,
    out_h: int,
    out_w: int,
    seed: int,
) -> None:
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn((1, 2, h_in, w_in), generator=gen, dtype=torch.float32)
    x_ref = x.clone().requires_grad_()
    y_ref = F.adaptive_avg_pool2d(x_ref, (out_h, out_w))
    go = torch.randn_like(y_ref)
    y_ref.backward(go)
    assert x_ref.grad is not None

    arena = _FakeArena()
    x_va, _ = arena.alloc_tensor(x)
    y_va = arena.alloc(2 * out_h * out_w * 4)
    _eval_im2col_op(
        arena,
        AmdPool2dSpec(
            AmdIm2ColOperation.ADAPTIVE_AVG_POOL2D_FORWARD,
            AmdElementwiseDType.FP32,
            x_va,
            y_va,
            1,
            2,
            h_in,
            w_in,
            out_h,
            out_w,
        ),
    )
    torch.testing.assert_close(
        arena.read_tensor(y_va, (1, 2, out_h, out_w), torch.float32),
        y_ref.detach(),
        rtol=1e-5,
        atol=1e-6,
    )

    go_va, _ = arena.alloc_tensor(go)
    gx_va = arena.alloc(2 * h_in * w_in * 4)
    _eval_im2col_op(
        arena,
        AmdPool2dSpec(
            AmdIm2ColOperation.ADAPTIVE_AVG_POOL2D_BACKWARD,
            AmdElementwiseDType.FP32,
            go_va,
            gx_va,
            1,
            2,
            h_in,
            w_in,
            out_h,
            out_w,
        ),
    )
    torch.testing.assert_close(
        arena.read_tensor(gx_va, (1, 2, h_in, w_in), torch.float32),
        x_ref.grad,
        rtol=1e-5,
        atol=1e-6,
    )


@settings(max_examples=20, deadline=None)
@given(
    groups=st.sampled_from([1, 2]),
    kh=st.integers(min_value=1, max_value=3),
    kw=st.integers(min_value=1, max_value=3),
    sh=st.integers(min_value=1, max_value=2),
    sw=st.integers(min_value=1, max_value=2),
    ph=st.integers(min_value=0, max_value=2),
    pw=st.integers(min_value=0, max_value=2),
    dh=st.integers(min_value=1, max_value=2),
    dw=st.integers(min_value=1, max_value=2),
    with_bias=st.booleans(),
    seed=st.integers(min_value=0, max_value=50_000),
)
def test_hypothesis_conv2d_pipeline_matches_pytorch(  # noqa: PLR0913 - Hypothesis dimensions
    *,
    groups: int,
    kh: int,
    kw: int,
    sh: int,
    sw: int,
    ph: int,
    pw: int,
    dh: int,
    dw: int,
    with_bias: bool,
    seed: int,
) -> None:
    h_in = dh * (kh - 1) + 1 + 3
    w_in = dw * (kw - 1) + 1 + 4
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn((2, 4, h_in, w_in), generator=gen, dtype=torch.float32).requires_grad_()
    w = torch.randn((4, 4 // groups, kh, kw), generator=gen, dtype=torch.float32).requires_grad_()
    b = (
        torch.randn((4,), generator=gen, dtype=torch.float32).requires_grad_()
        if with_bias
        else None
    )
    y_ref = F.conv2d(x, w, b, stride=(sh, sw), padding=(ph, pw), dilation=(dh, dw), groups=groups)
    go = torch.randn_like(y_ref)
    y_ref.backward(go)
    assert x.grad is not None
    assert w.grad is not None

    y_got, gx_got, gw_got, gb_got = _run_conv2d_pipeline(
        x.detach(),
        w.detach(),
        b.detach() if b is not None else None,
        go,
        stride=(sh, sw),
        padding=(ph, pw),
        dilation=(dh, dw),
        groups=groups,
    )
    torch.testing.assert_close(y_got, y_ref.detach(), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(gx_got, x.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(gw_got, w.grad, rtol=1e-5, atol=1e-5)
    if with_bias:
        assert b is not None
        assert b.grad is not None
        assert gb_got is not None
        torch.testing.assert_close(gb_got, b.grad, rtol=1e-5, atol=1e-5)
