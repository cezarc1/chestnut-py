import math
import struct
from typing import cast

import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from chestnut_runtime.amd_compiler import AmdKernelImage
from chestnut_runtime.amd_generic import AmdGenericOperand
from chestnut_runtime.amd_kernel_lint import (
    DEFAULT_MAX_IMAGE_BYTES,
    DEFAULT_MAX_KERNARG_BYTES,
    DEFAULT_MAX_LDS_BYTES,
    lint_hip_kernel,
)
from chestnut_runtime.amd_reduce import (
    AMD_REDUCE_KERNARG_SIZE,
    AMD_REDUCE_LDS_BYTES,
    AMD_REDUCE_LOCAL_THREADS,
    AmdReduceOperation,
    AmdReduceSpec,
    _ReduceSignature,
    coalesce_reduce_spec,
    recommend_reduce_splits,
    reduce_compute_dtype,
    reduce_kernargs,
    reduce_kernel,
    reduce_kernel_source,
    reduce_launch,
    reduce_signature,
    validate_reduce_spec,
)
from chestnut_runtime.amd_scan import (
    AMD_COMPACT_KERNARG_SIZE,
    AMD_COMPACT_LOCAL_THREADS,
    AMD_SCAN_ITEMS_PER_THREAD,
    AMD_SCAN_KERNARG_SIZE,
    AMD_SCAN_LDS_BYTES,
    AMD_SCAN_LOCAL_THREADS,
    AMD_SCAN_TILE_ELEMENTS,
    AmdCompactOperation,
    AmdCompactSpec,
    AmdScanOperation,
    AmdScanSpec,
    CompactSignature,
    ScanSignature,
    coalesce_scan_spec,
    compact_kernargs,
    compact_kernel,
    compact_kernel_source,
    compact_launch,
    compact_signature,
    plan_scan_dispatches,
    plan_scan_workspace,
    scan_compute_dtype,
    scan_kernargs,
    scan_kernel,
    scan_kernel_source,
    scan_launch,
    scan_signature,
    validate_compact_spec,
    validate_scan_spec,
)
from chestnut_runtime.amd_vector import AmdElementwiseDType

_VA_OUT = 0x7000_0000_0000
_VA_IN0 = 0x7000_0400_0000
_VA_WORK = 0x7000_0800_0000
_VA_MASK = 0x7000_0C00_0000
_VA_PREFIX = 0x7000_1000_0000
_VA_AUX = 0x7000_1400_0000

_FLOATING_DTYPES = frozenset(
    {AmdElementwiseDType.FP32, AmdElementwiseDType.FP16, AmdElementwiseDType.BF16}
)
_TORCH_TO_AMD: dict[torch.dtype, AmdElementwiseDType] = {
    torch.float32: AmdElementwiseDType.FP32,
    torch.float16: AmdElementwiseDType.FP16,
    torch.bfloat16: AmdElementwiseDType.BF16,
    torch.int64: AmdElementwiseDType.INT64,
    torch.int32: AmdElementwiseDType.INT32,
    torch.uint8: AmdElementwiseDType.UINT8,
    torch.bool: AmdElementwiseDType.BOOL,
}
_AMD_TO_TORCH: dict[AmdElementwiseDType, torch.dtype] = {v: k for k, v in _TORCH_TO_AMD.items()}
_U64_MASK = 0xFFFFFFFFFFFFFFFF
_I64_SIGN = 1 << 63
_U32_MASK = 0xFFFFFFFF
_I32_SIGN = 1 << 31

_SYNTHETIC_SCAN_KERNEL = AmdKernelImage(
    image=b"\x00" * 256,
    descriptor_offset=0,
    entry_point=64,
    rsrc1=0xC00F0003,
    rsrc2=0x84,
    rsrc3=0x10,
    wave32=True,
    private_segment_size=0,
    group_segment_size=AMD_SCAN_LDS_BYTES,
    kernarg_segment_size=AMD_SCAN_KERNARG_SIZE,
    enable_dispatch_ptr=0,
    enable_private_segment_sgpr=0,
)
_SYNTHETIC_REDUCE_KERNEL = AmdKernelImage(
    image=b"\x00" * 256,
    descriptor_offset=0,
    entry_point=64,
    rsrc1=0xC00F0001,
    rsrc2=0x84,
    rsrc3=0x10,
    wave32=True,
    private_segment_size=0,
    group_segment_size=AMD_REDUCE_LDS_BYTES,
    kernarg_segment_size=AMD_REDUCE_KERNARG_SIZE,
    enable_dispatch_ptr=0,
    enable_private_segment_sgpr=0,
)
_SYNTHETIC_COMPACT_KERNEL = AmdKernelImage(
    image=b"\x00" * 256,
    descriptor_offset=0,
    entry_point=64,
    rsrc1=0xC00F0001,
    rsrc2=0x84,
    rsrc3=0x10,
    wave32=True,
    private_segment_size=0,
    group_segment_size=0,
    kernarg_segment_size=AMD_COMPACT_KERNARG_SIZE,
    enable_dispatch_ptr=0,
    enable_private_segment_sgpr=0,
)


def _f32(val: float) -> float:
    return cast("float", struct.unpack("<f", struct.pack("<f", val))[0])


def _i64_add(a: int, b: int) -> int:
    u = (a + b) & _U64_MASK
    return u - (1 << 64) if (u & _I64_SIGN) else u


def _i64_mul(a: int, b: int) -> int:
    u = (a * b) & _U64_MASK
    return u - (1 << 64) if (u & _I64_SIGN) else u


def _neumaier_add(s: float, c: float, x: float) -> tuple[float, float]:
    t = _f32(s + x)
    if math.isfinite(t):
        diff = _f32(_f32(s - t) + x) if abs(s) >= abs(x) else _f32(_f32(x - t) + s)
        c = _f32(c + diff)
    return t, c


def _neumaier_combine(s0: float, c0: float, s1: float, c1: float) -> tuple[float, float]:
    s0, c0 = _neumaier_add(s0, c0, s1)
    s0, c0 = _neumaier_add(s0, c0, c1)
    return s0, c0


def _float_to_uint8_c(val: float) -> int:
    if math.isnan(val):
        return 0
    if val >= 9223372036854775808.0:
        return 255
    if val <= -9223372036854775808.0:
        return 0
    return int(val) & 0xFF


def _float_to_int32_c(val: float) -> int:
    if math.isnan(val):
        return 0
    if val >= 2147483648.0:
        return 2147483647
    if val <= -2147483648.0:
        return -2147483648
    return int(val)


def _float_to_int64_c(val: float) -> int:
    if math.isnan(val):
        return 0
    if val >= 9223372036854775808.0:
        return 9223372036854775807
    if val <= -9223372036854775808.0:
        return -9223372036854775808
    return int(val)


class FakeGpuMemory:
    def __init__(self) -> None:
        self._regions: list[tuple[int, bytearray]] = []

    def alloc(self, va: int, nbytes: int) -> int:
        buf = bytearray(max(nbytes, 16))
        self._regions.append((va, buf))
        return va

    def write_bytes(self, va: int, data: bytes) -> None:
        if not data:
            return
        for base, buf in self._regions:
            if base <= va and va + len(data) <= base + len(buf):
                off = va - base
                buf[off : off + len(data)] = data
                return
        msg = f"Unmapped write at 0x{va:X} ({len(data)} bytes)"
        raise KeyError(msg)

    def read_bytes(self, va: int, nbytes: int) -> bytes:
        if nbytes == 0:
            return b""
        for base, buf in self._regions:
            if base <= va and va + nbytes <= base + len(buf):
                off = va - base
                return bytes(buf[off : off + nbytes])
        msg = f"Unmapped read at 0x{va:X} ({nbytes} bytes)"
        raise KeyError(msg)

    def write_tensor_storage(self, va: int, tensor: torch.Tensor) -> None:
        storage_u8 = tensor.untyped_storage()
        raw = bytes(storage_u8)
        self.write_bytes(va, raw)

    def read_scalar(self, va: int, dtype: AmdElementwiseDType, elem_offset: int) -> float:
        addr = va + elem_offset * dtype.element_size
        raw = self.read_bytes(addr, dtype.element_size)
        if dtype is AmdElementwiseDType.FP32:
            return cast("float", struct.unpack("<f", raw)[0])
        if dtype is AmdElementwiseDType.FP16:
            return cast("float", struct.unpack("<e", raw)[0])
        if dtype is AmdElementwiseDType.BF16:
            return cast("float", struct.unpack("<f", b"\x00\x00" + raw)[0])
        if dtype is AmdElementwiseDType.INT64:
            return struct.unpack("<q", raw)[0]
        if dtype is AmdElementwiseDType.INT32:
            return struct.unpack("<i", raw)[0]
        return struct.unpack("<B", raw)[0]

    def write_from_float(
        self, va: int, dtype: AmdElementwiseDType, offset: int, val: float
    ) -> None:
        addr = va + offset * dtype.element_size
        if dtype is AmdElementwiseDType.BOOL:
            data = struct.pack("<B", 1 if val != 0.0 else 0)
        elif dtype is AmdElementwiseDType.UINT8:
            data = struct.pack("<B", _float_to_uint8_c(val))
        elif dtype is AmdElementwiseDType.INT32:
            data = struct.pack("<i", _float_to_int32_c(val))
        elif dtype is AmdElementwiseDType.INT64:
            data = struct.pack("<q", _float_to_int64_c(val))
        elif dtype is AmdElementwiseDType.FP32:
            data = struct.pack("<f", _f32(val))
        elif dtype is AmdElementwiseDType.FP16:
            t16 = torch.tensor(_f32(val), dtype=torch.float32).to(torch.float16)
            data = bytes(t16.untyped_storage())
        else:
            tbf = torch.tensor(_f32(val), dtype=torch.float32).to(torch.bfloat16)
            data = bytes(tbf.untyped_storage())
        self.write_bytes(addr, data)

    def write_from_int64(self, va: int, dtype: AmdElementwiseDType, offset: int, val: int) -> None:
        addr = va + offset * dtype.element_size
        if dtype is AmdElementwiseDType.BOOL:
            data = struct.pack("<B", 1 if val != 0 else 0)
        elif dtype is AmdElementwiseDType.UINT8:
            data = struct.pack("<B", val & 0xFF)
        elif dtype is AmdElementwiseDType.INT32:
            u32 = val & _U32_MASK
            i32 = u32 - (1 << 32) if (u32 & _I32_SIGN) else u32
            data = struct.pack("<i", i32)
        else:
            data = struct.pack("<q", val)
        self.write_bytes(addr, data)


def _decompose_outer(
    outer_idx: int,
    rank: int,
    sizes: tuple[int, ...],
    out_strides: tuple[int, ...],
    in_strides: tuple[int, ...],
) -> tuple[int, int]:
    rem = outer_idx
    out_base = 0
    in_base = 0
    for d in range(5, -1, -1):
        if d < rank:
            sz = sizes[d]
            coord = rem % sz
            rem //= sz
            out_base += coord * out_strides[d]
            in_base += coord * in_strides[d]
    return out_base, in_base


def _hillis_steele_float_pairs(
    lds_s: list[float],
    lds_c: list[float],
) -> tuple[list[float], list[float]]:
    cur_s = list(lds_s)
    cur_c = list(lds_c)
    offset = 1
    while offset < AMD_SCAN_LOCAL_THREADS:
        nxt_s = list(cur_s)
        nxt_c = list(cur_c)
        for tid in range(offset, AMD_SCAN_LOCAL_THREADS):
            nxt_s[tid], nxt_c[tid] = _neumaier_combine(
                cur_s[tid - offset],
                cur_c[tid - offset],
                cur_s[tid],
                cur_c[tid],
            )
        cur_s, cur_c = nxt_s, nxt_c
        offset <<= 1
    return cur_s, cur_c


def _hillis_steele_float_prod(lds_p: list[float]) -> list[float]:
    cur = list(lds_p)
    offset = 1
    while offset < AMD_SCAN_LOCAL_THREADS:
        nxt = list(cur)
        for tid in range(offset, AMD_SCAN_LOCAL_THREADS):
            nxt[tid] = _f32(cur[tid - offset] * cur[tid])
        cur = nxt
        offset <<= 1
    return cur


def _hillis_steele_int64(lds_v: list[int], *, is_prod: bool) -> list[int]:
    cur = list(lds_v)
    offset = 1
    while offset < AMD_SCAN_LOCAL_THREADS:
        nxt = list(cur)
        for tid in range(offset, AMD_SCAN_LOCAL_THREADS):
            nxt[tid] = (
                _i64_mul(cur[tid - offset], cur[tid])
                if is_prod
                else _i64_add(cur[tid - offset], cur[tid])
            )
        cur = nxt
        offset <<= 1
    return cur


def simulate_scan_dispatch(mem: FakeGpuMemory, spec: AmdScanSpec) -> None:  # noqa: C901, PLR0912, PLR0915
    validate_scan_spec(spec)
    packed = scan_kernargs(_SYNTHETIC_SCAN_KERNEL, spec)
    global_threads, local_threads = scan_launch(spec)
    assert local_threads == AMD_SCAN_LOCAL_THREADS
    assert global_threads == spec.workgroups * AMD_SCAN_LOCAL_THREADS

    unpacked = struct.unpack("<4Q3q4I6I6q6q", packed[:AMD_SCAN_KERNARG_SIZE])
    out_va, in0_va, tile_totals_va, comp_va = unpacked[:4]
    extent, out_step, in_step = unpacked[4:7]
    outer_elements, num_tiles, rank, opcode = unpacked[7:11]
    sizes = unpacked[11:17]
    out_strides = unpacked[17:23]
    in_strides = unpacked[23:29]

    compute_dt = scan_compute_dtype(spec)
    is_float = compute_dt is AmdElementwiseDType.FP32
    out_dt = spec.output.dtype
    in_dt = spec.source.dtype

    for wg in range(global_threads // local_threads):
        outer_idx = wg // num_tiles
        tile_idx = wg % num_tiles
        if outer_idx >= outer_elements:
            continue
        out_base, in_base = _decompose_outer(outer_idx, rank, sizes, out_strides, in_strides)
        tile_start = tile_idx * AMD_SCAN_TILE_ELEMENTS

        if opcode in (0, 1):
            if is_float:
                xs: list[list[float]] = []
                lds_s = [0.0] * AMD_SCAN_LOCAL_THREADS
                lds_c = [0.0] * AMD_SCAN_LOCAL_THREADS
                for tid in range(AMD_SCAN_LOCAL_THREADS):
                    row: list[float] = []
                    ts, tc = 0.0, 0.0
                    for j in range(AMD_SCAN_ITEMS_PER_THREAD):
                        k = tile_start + tid * AMD_SCAN_ITEMS_PER_THREAD + j
                        if k < extent:
                            v = _f32(float(mem.read_scalar(in0_va, in_dt, in_base + k * in_step)))
                            row.append(v)
                            ts, tc = _neumaier_add(ts, tc, v)
                        else:
                            row.append(0.0)
                    xs.append(row)
                    lds_s[tid], lds_c[tid] = ts, tc
                lds_s, lds_c = _hillis_steele_float_pairs(lds_s, lds_c)
                write_comp = opcode == 1 and comp_va != 0
                comp_row = outer_idx * extent
                for tid in range(AMD_SCAN_LOCAL_THREADS):
                    ps = lds_s[tid - 1] if tid > 0 else 0.0
                    pc = lds_c[tid - 1] if tid > 0 else 0.0
                    for j in range(AMD_SCAN_ITEMS_PER_THREAD):
                        k = tile_start + tid * AMD_SCAN_ITEMS_PER_THREAD + j
                        if k < extent:
                            ps, pc = _neumaier_add(ps, pc, xs[tid][j])
                            if write_comp:
                                mem.write_from_float(out_va, out_dt, out_base + k * out_step, ps)
                                mem.write_from_float(
                                    comp_va, AmdElementwiseDType.FP32, comp_row + k, pc
                                )
                            else:
                                total = _f32(ps + pc) if math.isfinite(ps) else ps
                                mem.write_from_float(out_va, out_dt, out_base + k * out_step, total)
                if opcode == 1:
                    t_off = (outer_idx * num_tiles + tile_idx) * 2
                    mem.write_from_float(tile_totals_va, AmdElementwiseDType.FP32, t_off, lds_s[-1])
                    mem.write_from_float(
                        tile_totals_va, AmdElementwiseDType.FP32, t_off + 1, lds_c[-1]
                    )
            else:
                xi: list[list[int]] = []
                lds_v = [0] * AMD_SCAN_LOCAL_THREADS
                for tid in range(AMD_SCAN_LOCAL_THREADS):
                    row_i: list[int] = []
                    tv = 0
                    for j in range(AMD_SCAN_ITEMS_PER_THREAD):
                        k = tile_start + tid * AMD_SCAN_ITEMS_PER_THREAD + j
                        if k < extent:
                            vi = int(mem.read_scalar(in0_va, in_dt, in_base + k * in_step))
                            row_i.append(vi)
                            tv = _i64_add(tv, vi)
                        else:
                            row_i.append(0)
                    xi.append(row_i)
                    lds_v[tid] = tv
                lds_v = _hillis_steele_int64(lds_v, is_prod=False)
                for tid in range(AMD_SCAN_LOCAL_THREADS):
                    pv = lds_v[tid - 1] if tid > 0 else 0
                    for j in range(AMD_SCAN_ITEMS_PER_THREAD):
                        k = tile_start + tid * AMD_SCAN_ITEMS_PER_THREAD + j
                        if k < extent:
                            pv = _i64_add(pv, xi[tid][j])
                            mem.write_from_int64(out_va, out_dt, out_base + k * out_step, pv)
                if opcode == 1:
                    t_off = outer_idx * num_tiles + tile_idx
                    mem.write_from_int64(
                        tile_totals_va, AmdElementwiseDType.INT64, t_off, lds_v[-1]
                    )
        elif opcode == 2:
            pairs_x: list[list[tuple[float, float]]] = []
            lds_s = [0.0] * AMD_SCAN_LOCAL_THREADS
            lds_c = [0.0] * AMD_SCAN_LOCAL_THREADS
            for tid in range(AMD_SCAN_LOCAL_THREADS):
                prow: list[tuple[float, float]] = []
                ts, tc = 0.0, 0.0
                for j in range(AMD_SCAN_ITEMS_PER_THREAD):
                    k = tile_start + tid * AMD_SCAN_ITEMS_PER_THREAD + j
                    if k < extent:
                        pin = in_base + k * in_step
                        sv = float(mem.read_scalar(in0_va, AmdElementwiseDType.FP32, pin))
                        cv = float(mem.read_scalar(in0_va, AmdElementwiseDType.FP32, pin + 1))
                        prow.append((sv, cv))
                        ts, tc = _neumaier_combine(ts, tc, sv, cv)
                    else:
                        prow.append((0.0, 0.0))
                pairs_x.append(prow)
                lds_s[tid], lds_c[tid] = ts, tc
            lds_s, lds_c = _hillis_steele_float_pairs(lds_s, lds_c)
            for tid in range(AMD_SCAN_LOCAL_THREADS):
                ps = lds_s[tid - 1] if tid > 0 else 0.0
                pc = lds_c[tid - 1] if tid > 0 else 0.0
                for j in range(AMD_SCAN_ITEMS_PER_THREAD):
                    k = tile_start + tid * AMD_SCAN_ITEMS_PER_THREAD + j
                    if k < extent:
                        sx, cx = pairs_x[tid][j]
                        ps, pc = _neumaier_combine(ps, pc, sx, cx)
                        pout = out_base + k * out_step
                        mem.write_from_float(out_va, AmdElementwiseDType.FP32, pout, ps)
                        mem.write_from_float(out_va, AmdElementwiseDType.FP32, pout + 1, pc)
            if tile_totals_va != 0:
                t_off = (outer_idx * num_tiles + tile_idx) * 2
                mem.write_from_float(tile_totals_va, AmdElementwiseDType.FP32, t_off, lds_s[-1])
                mem.write_from_float(tile_totals_va, AmdElementwiseDType.FP32, t_off + 1, lds_c[-1])
        elif opcode == 3:
            if tile_idx == 0 and in0_va == out_va:
                continue
            s_base, c_base = 0.0, 0.0
            if tile_idx > 0:
                t_off = (outer_idx * num_tiles + (tile_idx - 1)) * 2
                s_base = float(mem.read_scalar(tile_totals_va, AmdElementwiseDType.FP32, t_off))
                c_base = float(mem.read_scalar(tile_totals_va, AmdElementwiseDType.FP32, t_off + 1))
            for tid in range(AMD_SCAN_LOCAL_THREADS):
                for j in range(AMD_SCAN_ITEMS_PER_THREAD):
                    k = tile_start + tid * AMD_SCAN_ITEMS_PER_THREAD + j
                    if k < extent:
                        pin = in_base + k * in_step
                        pout = out_base + k * out_step
                        sl = float(mem.read_scalar(in0_va, AmdElementwiseDType.FP32, pin))
                        cl = float(mem.read_scalar(in0_va, AmdElementwiseDType.FP32, pin + 1))
                        s, c = _neumaier_combine(s_base, c_base, sl, cl)
                        mem.write_from_float(out_va, AmdElementwiseDType.FP32, pout, s)
                        mem.write_from_float(out_va, AmdElementwiseDType.FP32, pout + 1, c)
        elif opcode == 4:
            if is_float:
                if tile_idx == 0 and in0_va == out_va and comp_va == 0:
                    continue
                s_base, c_base = 0.0, 0.0
                if tile_idx > 0:
                    t_off = (outer_idx * num_tiles + (tile_idx - 1)) * 2
                    s_base = float(mem.read_scalar(tile_totals_va, AmdElementwiseDType.FP32, t_off))
                    c_base = float(
                        mem.read_scalar(tile_totals_va, AmdElementwiseDType.FP32, t_off + 1)
                    )
                comp_row = outer_idx * extent
                for tid in range(AMD_SCAN_LOCAL_THREADS):
                    for j in range(AMD_SCAN_ITEMS_PER_THREAD):
                        k = tile_start + tid * AMD_SCAN_ITEMS_PER_THREAD + j
                        if k < extent:
                            sl = _f32(float(mem.read_scalar(in0_va, in_dt, in_base + k * in_step)))
                            if comp_va != 0:
                                cl = float(
                                    mem.read_scalar(comp_va, AmdElementwiseDType.FP32, comp_row + k)
                                )
                                s, c = _neumaier_combine(s_base, c_base, sl, cl)
                            else:
                                s, c = _neumaier_add(s_base, c_base, sl)
                            total = _f32(s + c) if math.isfinite(s) else s
                            mem.write_from_float(out_va, out_dt, out_base + k * out_step, total)
            else:
                if tile_idx == 0 and in0_va == out_va:
                    continue
                base_i = 0
                if tile_idx > 0:
                    t_off = outer_idx * num_tiles + (tile_idx - 1)
                    base_i = int(mem.read_scalar(tile_totals_va, AmdElementwiseDType.INT64, t_off))
                for tid in range(AMD_SCAN_LOCAL_THREADS):
                    for j in range(AMD_SCAN_ITEMS_PER_THREAD):
                        k = tile_start + tid * AMD_SCAN_ITEMS_PER_THREAD + j
                        if k < extent:
                            vl = int(mem.read_scalar(in0_va, in_dt, in_base + k * in_step))
                            mem.write_from_int64(
                                out_va, out_dt, out_base + k * out_step, _i64_add(base_i, vl)
                            )
        elif opcode in (5, 6):
            if is_float:
                xp: list[list[float]] = []
                lds_p = [1.0] * AMD_SCAN_LOCAL_THREADS
                for tid in range(AMD_SCAN_LOCAL_THREADS):
                    row_p: list[float] = []
                    tp = 1.0
                    for j in range(AMD_SCAN_ITEMS_PER_THREAD):
                        k = tile_start + tid * AMD_SCAN_ITEMS_PER_THREAD + j
                        if k < extent:
                            vp = _f32(float(mem.read_scalar(in0_va, in_dt, in_base + k * in_step)))
                            row_p.append(vp)
                            tp = _f32(tp * vp)
                        else:
                            row_p.append(1.0)
                    xp.append(row_p)
                    lds_p[tid] = tp
                lds_p = _hillis_steele_float_prod(lds_p)
                for tid in range(AMD_SCAN_LOCAL_THREADS):
                    pp = lds_p[tid - 1] if tid > 0 else 1.0
                    for j in range(AMD_SCAN_ITEMS_PER_THREAD):
                        k = tile_start + tid * AMD_SCAN_ITEMS_PER_THREAD + j
                        if k < extent:
                            pp = _f32(pp * xp[tid][j])
                            mem.write_from_float(out_va, out_dt, out_base + k * out_step, pp)
                if opcode == 6:
                    t_off = outer_idx * num_tiles + tile_idx
                    mem.write_from_float(tile_totals_va, AmdElementwiseDType.FP32, t_off, lds_p[-1])
            else:
                xpi: list[list[int]] = []
                lds_vi = [1] * AMD_SCAN_LOCAL_THREADS
                for tid in range(AMD_SCAN_LOCAL_THREADS):
                    row_pi: list[int] = []
                    tpi = 1
                    for j in range(AMD_SCAN_ITEMS_PER_THREAD):
                        k = tile_start + tid * AMD_SCAN_ITEMS_PER_THREAD + j
                        if k < extent:
                            vpi = int(mem.read_scalar(in0_va, in_dt, in_base + k * in_step))
                            row_pi.append(vpi)
                            tpi = _i64_mul(tpi, vpi)
                        else:
                            row_pi.append(1)
                    xpi.append(row_pi)
                    lds_vi[tid] = tpi
                lds_vi = _hillis_steele_int64(lds_vi, is_prod=True)
                for tid in range(AMD_SCAN_LOCAL_THREADS):
                    ppi = lds_vi[tid - 1] if tid > 0 else 1
                    for j in range(AMD_SCAN_ITEMS_PER_THREAD):
                        k = tile_start + tid * AMD_SCAN_ITEMS_PER_THREAD + j
                        if k < extent:
                            ppi = _i64_mul(ppi, xpi[tid][j])
                            mem.write_from_int64(out_va, out_dt, out_base + k * out_step, ppi)
                if opcode == 6:
                    t_off = outer_idx * num_tiles + tile_idx
                    mem.write_from_int64(
                        tile_totals_va, AmdElementwiseDType.INT64, t_off, lds_vi[-1]
                    )
        elif opcode == 7:
            if tile_idx == 0 and in0_va == out_va:
                continue
            if is_float:
                base_f = 1.0
                if tile_idx > 0:
                    t_off = outer_idx * num_tiles + (tile_idx - 1)
                    base_f = float(mem.read_scalar(tile_totals_va, AmdElementwiseDType.FP32, t_off))
                for tid in range(AMD_SCAN_LOCAL_THREADS):
                    for j in range(AMD_SCAN_ITEMS_PER_THREAD):
                        k = tile_start + tid * AMD_SCAN_ITEMS_PER_THREAD + j
                        if k < extent:
                            vl_f = _f32(
                                float(mem.read_scalar(in0_va, in_dt, in_base + k * in_step))
                            )
                            mem.write_from_float(
                                out_va, out_dt, out_base + k * out_step, _f32(base_f * vl_f)
                            )
            else:
                base_p = 1
                if tile_idx > 0:
                    t_off = outer_idx * num_tiles + (tile_idx - 1)
                    base_p = int(mem.read_scalar(tile_totals_va, AmdElementwiseDType.INT64, t_off))
                for tid in range(AMD_SCAN_LOCAL_THREADS):
                    for j in range(AMD_SCAN_ITEMS_PER_THREAD):
                        k = tile_start + tid * AMD_SCAN_ITEMS_PER_THREAD + j
                        if k < extent:
                            vl_i = int(mem.read_scalar(in0_va, in_dt, in_base + k * in_step))
                            mem.write_from_int64(
                                out_va, out_dt, out_base + k * out_step, _i64_mul(base_p, vl_i)
                            )


def _tree_reduce_float_prod(
    mem: FakeGpuMemory,
    source: AmdGenericOperand,
    in_offset: int,
    stride: int,
    bounds: tuple[int, int],
) -> float:
    start, end = bounds
    lds_f = [1.0] * AMD_REDUCE_LOCAL_THREADS
    for tid in range(AMD_REDUCE_LOCAL_THREADS):
        p = 1.0
        for k in range(start + tid, end, AMD_REDUCE_LOCAL_THREADS):
            v = _f32(float(mem.read_scalar(source.va, source.dtype, in_offset + k * stride)))
            p = _f32(p * v)
        lds_f[tid] = p
    step = AMD_REDUCE_LOCAL_THREADS >> 1
    while step > 0:
        for tid in range(step):
            lds_f[tid] = _f32(lds_f[tid] * lds_f[tid + step])
        step >>= 1
    return lds_f[0]


def _tree_reduce_int64_prod(
    mem: FakeGpuMemory,
    source: AmdGenericOperand,
    in_offset: int,
    stride: int,
    bounds: tuple[int, int],
) -> int:
    start, end = bounds
    lds_i = [1] * AMD_REDUCE_LOCAL_THREADS
    for tid in range(AMD_REDUCE_LOCAL_THREADS):
        pi = 1
        for k in range(start + tid, end, AMD_REDUCE_LOCAL_THREADS):
            vi = int(mem.read_scalar(source.va, source.dtype, in_offset + k * stride))
            pi = _i64_mul(pi, vi)
        lds_i[tid] = pi
    step = AMD_REDUCE_LOCAL_THREADS >> 1
    while step > 0:
        for tid in range(step):
            lds_i[tid] = _i64_mul(lds_i[tid], lds_i[tid + step])
        step >>= 1
    return lds_i[0]


def simulate_reduce_prod_dispatch(mem: FakeGpuMemory, spec: AmdReduceSpec) -> None:
    assert spec.operation is AmdReduceOperation.PROD
    validate_reduce_spec(spec)
    coalesced = coalesce_reduce_spec(spec)
    validate_reduce_spec(coalesced)
    assert reduce_signature(coalesced).compute is reduce_compute_dtype(coalesced)
    packed = reduce_kernargs(_SYNTHETIC_REDUCE_KERNEL, coalesced)
    global_threads, local_threads = reduce_launch(coalesced)
    assert local_threads == AMD_REDUCE_LOCAL_THREADS

    unpacked = struct.unpack("<4Q2q4I6I6q6q", packed[:AMD_REDUCE_KERNARG_SIZE])
    out_va, _out_aux, in0_va, _in1_va = unpacked[:4]
    extent, stride = unpacked[4:6]
    out_elements, splits, rank, opcode = unpacked[6:10]
    assert opcode == int(AmdReduceOperation.PROD)
    sizes = unpacked[10:16]
    out_strides = unpacked[16:22]
    in_strides = unpacked[22:28]

    is_float = reduce_compute_dtype(coalesced) is AmdElementwiseDType.FP32
    out_dt = coalesced.output.dtype
    src_op = AmdGenericOperand(in0_va, coalesced.source.dtype, ())
    chunk = (extent + splits - 1) // splits

    for wg in range(global_threads // local_threads):
        out_idx = wg // splits
        split_idx = wg % splits
        if out_idx >= out_elements:
            continue
        out_offset, in_offset = _decompose_outer(out_idx, rank, sizes, out_strides, in_strides)
        bounds = (split_idx * chunk, min(extent, (split_idx + 1) * chunk))
        dst = (out_idx * splits + split_idx) if splits > 1 else out_offset

        if is_float:
            res_f = _tree_reduce_float_prod(mem, src_op, in_offset, stride, bounds)
            mem.write_from_float(out_va, out_dt, dst, res_f)
        else:
            res_i = _tree_reduce_int64_prod(mem, src_op, in_offset, stride, bounds)
            mem.write_from_int64(out_va, out_dt, dst, res_i)


def _decompose_compact_coords(
    linear: int,
    rank: int,
    sizes: tuple[int, ...],
    src_strides: tuple[int, ...],
    mask_strides: tuple[int, ...],
) -> tuple[int, int, list[int]]:
    rem = linear
    src_offset = 0
    mask_offset = 0
    coords = [0] * 6
    for d in range(5, -1, -1):
        if d < rank:
            sz = sizes[d]
            c = rem % sz
            rem //= sz
            coords[d] = c
            src_offset += c * src_strides[d]
            mask_offset += c * mask_strides[d]
    return src_offset, mask_offset, coords


def _is_scalar_nonzero(val: float, dt: AmdElementwiseDType) -> bool:
    return (_f32(float(val)) != 0.0) if dt in _FLOATING_DTYPES else (val != 0)


def simulate_compact_dispatch(mem: FakeGpuMemory, spec: AmdCompactSpec) -> None:
    validate_compact_spec(spec)
    packed = compact_kernargs(_SYNTHETIC_COMPACT_KERNEL, spec)
    global_threads, local_threads = compact_launch(spec)
    assert local_threads == AMD_COMPACT_LOCAL_THREADS
    assert global_threads >= spec.element_count

    unpacked = struct.unpack("<5Q4I6I6q6q", packed[:AMD_COMPACT_KERNARG_SIZE])
    out_va, src_va, mask_va, prefix_va, max_rows = unpacked[:5]
    n_elems, rank, opcode, _reserved = unpacked[5:9]
    sizes = unpacked[9:15]
    src_strides = unpacked[15:21]
    mask_strides = unpacked[21:27]

    src_dt = spec.source.dtype
    mask_dt = AmdElementwiseDType.BOOL if spec.mask is None else spec.mask.dtype

    for i in range(min(global_threads, n_elems)):
        src_offset, mask_offset, coords = _decompose_compact_coords(
            i, rank, sizes, src_strides, mask_strides
        )
        if opcode == 0:
            if _is_scalar_nonzero(mem.read_scalar(mask_va, mask_dt, mask_offset), mask_dt):
                row = int(mem.read_scalar(prefix_va, AmdElementwiseDType.INT64, i)) - 1
                if 0 <= row < max_rows:
                    raw = mem.read_bytes(
                        src_va + src_offset * src_dt.element_size,
                        src_dt.element_size,
                    )
                    mem.write_bytes(out_va + row * src_dt.element_size, raw)
        elif opcode == 1 and _is_scalar_nonzero(
            mem.read_scalar(src_va, src_dt, src_offset), src_dt
        ):
            row = int(mem.read_scalar(prefix_va, AmdElementwiseDType.INT64, i)) - 1
            if 0 <= row < max_rows:
                base = row * rank
                for d in range(rank):
                    mem.write_from_int64(out_va, AmdElementwiseDType.INT64, base + d, coords[d])


def _run_tensor_scan(  # noqa: PLR0913 - test harness execution options
    src: torch.Tensor,
    *,
    dim: int,
    op: AmdScanOperation,
    out_dtype: torch.dtype | None = None,
    in_place: bool = False,
    use_comp_buffer: bool = False,
) -> torch.Tensor:
    resolved_dim = dim % src.ndim
    target_dtype = src.dtype if out_dtype is None else out_dtype
    amd_in_dt = _TORCH_TO_AMD[src.dtype]
    amd_out_dt = _TORCH_TO_AMD[target_dtype]

    outer_sizes = tuple(s for axis, s in enumerate(src.shape) if axis != resolved_dim)
    in_outer_strides = tuple(st_i for axis, st_i in enumerate(src.stride()) if axis != resolved_dim)
    in_scan_stride = src.stride(resolved_dim)
    scan_extent = src.size(resolved_dim)

    mem = FakeGpuMemory()
    in_storage_bytes = src.untyped_storage().nbytes()
    in_elem_offset = int(src.storage_offset())
    mem.alloc(_VA_IN0, in_storage_bytes + 64)
    mem.write_tensor_storage(_VA_IN0, src)
    in_va = _VA_IN0 + in_elem_offset * amd_in_dt.element_size

    if in_place:
        assert target_dtype is src.dtype
        out_va = in_va
        out_outer_strides = in_outer_strides
        out_scan_stride = in_scan_stride
        out_template = src.clone()
    else:
        out_template = torch.empty(src.shape, dtype=target_dtype)
        out_outer_strides = tuple(
            st_o for axis, st_o in enumerate(out_template.stride()) if axis != resolved_dim
        )
        out_scan_stride = out_template.stride(resolved_dim)
        mem.alloc(_VA_OUT, out_template.numel() * amd_out_dt.element_size + 64)
        out_va = _VA_OUT

    request = AmdScanSpec(
        operation=op,
        sizes=outer_sizes,
        output=AmdGenericOperand(out_va, amd_out_dt, out_outer_strides),
        source=AmdGenericOperand(in_va, amd_in_dt, in_outer_strides),
        scan_extent=scan_extent,
        out_scan_stride=out_scan_stride,
        in_scan_stride=in_scan_stride,
    )
    ws = plan_scan_workspace(request, use_comp_buffer=use_comp_buffer)
    ws_va = mem.alloc(_VA_WORK, ws.total_bytes + 64) if ws.total_bytes > 0 else 0
    dispatches = plan_scan_dispatches(request, ws_va, use_comp_buffer=use_comp_buffer)
    for step in dispatches:
        simulate_scan_dispatch(mem, step)

    if in_place:
        raw_out = mem.read_bytes(_VA_IN0, in_storage_bytes)
        rebuilt = torch.frombuffer(bytearray(raw_out), dtype=target_dtype)
        return torch.as_strided(rebuilt, src.shape, src.stride(), src.storage_offset()).clone()

    raw_out = mem.read_bytes(_VA_OUT, out_template.numel() * amd_out_dt.element_size)
    return torch.frombuffer(bytearray(raw_out), dtype=target_dtype).reshape(src.shape).clone()


def _run_tensor_prod(
    src: torch.Tensor,
    *,
    dim: int,
    out_dtype: torch.dtype | None = None,
    force_splits: int | None = None,
) -> torch.Tensor:
    resolved_dim = dim % src.ndim
    target_dtype = src.dtype if out_dtype is None else out_dtype
    amd_in_dt = _TORCH_TO_AMD[src.dtype]
    amd_out_dt = _TORCH_TO_AMD[target_dtype]

    outer_sizes = tuple(s for axis, s in enumerate(src.shape) if axis != resolved_dim)
    in_outer_strides = tuple(st_i for axis, st_i in enumerate(src.stride()) if axis != resolved_dim)
    in_stride = src.stride(resolved_dim)
    extent = src.size(resolved_dim)

    out_tensor = torch.empty(outer_sizes, dtype=target_dtype)
    out_strides = out_tensor.stride()

    mem = FakeGpuMemory()
    in_storage_bytes = max(src.untyped_storage().nbytes(), amd_in_dt.element_size)
    mem.alloc(_VA_IN0, in_storage_bytes + 64)
    if src.untyped_storage().nbytes() > 0:
        mem.write_tensor_storage(_VA_IN0, src)
    in_va = _VA_IN0 + int(src.storage_offset()) * amd_in_dt.element_size

    out_bytes = max(out_tensor.numel(), 1) * amd_out_dt.element_size
    mem.alloc(_VA_OUT, out_bytes + 64)

    out_elems = math.prod(outer_sizes) if outer_sizes else 1
    splits = recommend_reduce_splits(out_elems, extent) if force_splits is None else force_splits
    if splits == 1:
        spec = AmdReduceSpec(
            operation=AmdReduceOperation.PROD,
            sizes=outer_sizes,
            output=AmdGenericOperand(_VA_OUT, amd_out_dt, out_strides),
            source=AmdGenericOperand(in_va, amd_in_dt, in_outer_strides),
            extent=extent,
            stride=in_stride,
            splits=1,
        )
        simulate_reduce_prod_dispatch(mem, spec)
    else:
        part_dt = (
            AmdElementwiseDType.FP32
            if (amd_in_dt in _FLOATING_DTYPES or amd_out_dt in _FLOATING_DTYPES)
            else AmdElementwiseDType.INT64
        )
        mem.alloc(_VA_AUX, out_elems * splits * part_dt.element_size + 64)
        stage1 = AmdReduceSpec(
            operation=AmdReduceOperation.PROD,
            sizes=outer_sizes,
            output=AmdGenericOperand(_VA_AUX, part_dt, out_strides),
            source=AmdGenericOperand(in_va, amd_in_dt, in_outer_strides),
            extent=extent,
            stride=in_stride,
            splits=splits,
        )
        simulate_reduce_prod_dispatch(mem, stage1)

        part_strides: list[int] = []
        running = splits
        for sz in reversed(outer_sizes):
            part_strides.append(running)
            running *= sz
        part_outer_strides = tuple(reversed(part_strides))

        stage2 = AmdReduceSpec(
            operation=AmdReduceOperation.PROD,
            sizes=outer_sizes,
            output=AmdGenericOperand(_VA_OUT, amd_out_dt, out_strides),
            source=AmdGenericOperand(_VA_AUX, part_dt, part_outer_strides),
            extent=splits,
            stride=1,
            splits=1,
        )
        simulate_reduce_prod_dispatch(mem, stage2)

    raw_out = mem.read_bytes(_VA_OUT, out_bytes)
    return torch.frombuffer(bytearray(raw_out), dtype=target_dtype).reshape(outer_sizes).clone()


def _run_gpu_masked_select(src: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    b_src, b_mask = torch.broadcast_tensors(src, mask)
    sizes = tuple(b_src.shape)
    n_elems = math.prod(sizes) if sizes else 1
    if n_elems == 0:
        return torch.empty((0,), dtype=src.dtype)

    flat_mask_bool = b_mask.contiguous().reshape(n_elems).to(torch.bool)
    prefix_1d = _run_tensor_scan(
        flat_mask_bool,
        dim=0,
        op=AmdScanOperation.CUMSUM,
        out_dtype=torch.int64,
    )
    nnz = int(prefix_1d[-1].item())

    amd_src_dt = _TORCH_TO_AMD[src.dtype]
    amd_mask_dt = _TORCH_TO_AMD[mask.dtype]
    mem = FakeGpuMemory()
    mem.alloc(_VA_IN0, max(b_src.untyped_storage().nbytes(), amd_src_dt.element_size) + 64)
    mem.write_tensor_storage(_VA_IN0, b_src)
    mem.alloc(_VA_MASK, max(b_mask.untyped_storage().nbytes(), amd_mask_dt.element_size) + 64)
    mem.write_tensor_storage(_VA_MASK, b_mask)
    mem.alloc(_VA_PREFIX, n_elems * 8 + 64)
    mem.write_tensor_storage(_VA_PREFIX, prefix_1d)
    mem.alloc(_VA_OUT, max(nnz, 1) * amd_src_dt.element_size + 64)

    spec = AmdCompactSpec(
        operation=AmdCompactOperation.COMPACT_VALUES,
        sizes=sizes,
        out_va=_VA_OUT,
        out_dtype=amd_src_dt,
        source=AmdGenericOperand(
            _VA_IN0 + int(b_src.storage_offset()) * amd_src_dt.element_size,
            amd_src_dt,
            tuple(b_src.stride()),
        ),
        prefix_va=_VA_PREFIX,
        mask=AmdGenericOperand(
            _VA_MASK + int(b_mask.storage_offset()) * amd_mask_dt.element_size,
            amd_mask_dt,
            tuple(b_mask.stride()),
        ),
        max_rows=nnz,
    )
    simulate_compact_dispatch(mem, spec)
    if nnz == 0:
        return torch.empty((0,), dtype=src.dtype)
    raw = mem.read_bytes(_VA_OUT, nnz * amd_src_dt.element_size)
    return torch.frombuffer(bytearray(raw), dtype=src.dtype).clone()


def _run_gpu_nonzero(src: torch.Tensor) -> torch.Tensor:
    sizes = tuple(src.shape)
    rank = len(sizes)
    n_elems = math.prod(sizes) if sizes else 1
    if n_elems == 0:
        return torch.empty((0, rank), dtype=torch.int64)

    nz_mask_1d = (src != 0).contiguous().reshape(n_elems)
    prefix_1d = _run_tensor_scan(
        nz_mask_1d,
        dim=0,
        op=AmdScanOperation.CUMSUM,
        out_dtype=torch.int64,
    )
    nnz = int(prefix_1d[-1].item())

    amd_src_dt = _TORCH_TO_AMD[src.dtype]
    mem = FakeGpuMemory()
    mem.alloc(_VA_IN0, max(src.untyped_storage().nbytes(), amd_src_dt.element_size) + 64)
    mem.write_tensor_storage(_VA_IN0, src)
    mem.alloc(_VA_PREFIX, n_elems * 8 + 64)
    mem.write_tensor_storage(_VA_PREFIX, prefix_1d)
    mem.alloc(_VA_OUT, max(nnz * rank, 1) * 8 + 64)

    spec = AmdCompactSpec(
        operation=AmdCompactOperation.NONZERO_INDICES,
        sizes=sizes,
        out_va=_VA_OUT,
        out_dtype=AmdElementwiseDType.INT64,
        source=AmdGenericOperand(
            _VA_IN0 + int(src.storage_offset()) * amd_src_dt.element_size,
            amd_src_dt,
            tuple(src.stride()),
        ),
        prefix_va=_VA_PREFIX,
        max_rows=nnz,
    )
    simulate_compact_dispatch(mem, spec)
    if nnz * rank == 0:
        return torch.empty((nnz, rank), dtype=torch.int64)
    raw = mem.read_bytes(_VA_OUT, nnz * rank * 8)
    return torch.frombuffer(bytearray(raw), dtype=torch.int64).reshape(nnz, rank).clone()


@pytest.fixture(scope="module")
def _comgr() -> None:
    try:
        lint_hip_kernel(
            'extern "C" __attribute__((global)) void nop(unsigned int x) { (void)x; }',
            include_isa=False,
        )
    except Exception as error:  # noqa: BLE001 - skip only when COMGR/device-libs are absent
        pytest.skip(f"COMGR cannot compile gfx1200 kernels here: {error}")


@pytest.mark.usefixtures("_comgr")
def test_lint_all_reduce_scan_and_compact_kernel_variants() -> None:
    for out_dt in AmdElementwiseDType:
        for in_dt in AmdElementwiseDType:
            comp = (
                AmdElementwiseDType.FP32
                if (out_dt in _FLOATING_DTYPES or in_dt in _FLOATING_DTYPES)
                else AmdElementwiseDType.INT64
            )
            red_sig = _ReduceSignature(out_dt, in_dt, comp)
            red_rep = lint_hip_kernel(
                reduce_kernel_source(red_sig),
                include_isa=(out_dt is in_dt),
            )
            assert red_rep.wave32 is True
            assert red_rep.private_segment_bytes == 0
            assert red_rep.enable_private_segment_sgpr == 0
            assert red_rep.vgpr_spill_count == 0
            assert red_rep.sgpr_spill_count == 0
            assert red_rep.kernarg_bytes <= DEFAULT_MAX_KERNARG_BYTES
            assert red_rep.lds_bytes == AMD_REDUCE_LDS_BYTES <= DEFAULT_MAX_LDS_BYTES
            assert red_rep.image_bytes <= DEFAULT_MAX_IMAGE_BYTES
            if out_dt is in_dt:
                img = reduce_kernel(red_sig)
                assert img.group_segment_size == AMD_REDUCE_LDS_BYTES

            sc_sig = ScanSignature(out_dt, in_dt, comp)
            sc_rep = lint_hip_kernel(
                scan_kernel_source(sc_sig),
                include_isa=(out_dt is in_dt),
            )
            assert sc_rep.wave32 is True
            assert sc_rep.private_segment_bytes == 0
            assert sc_rep.enable_private_segment_sgpr == 0
            assert sc_rep.vgpr_spill_count == 0
            assert sc_rep.sgpr_spill_count == 0
            assert sc_rep.kernarg_bytes <= DEFAULT_MAX_KERNARG_BYTES
            assert sc_rep.lds_bytes == AMD_SCAN_LDS_BYTES <= DEFAULT_MAX_LDS_BYTES
            assert sc_rep.image_bytes <= DEFAULT_MAX_IMAGE_BYTES
            if out_dt is in_dt:
                assert "s_barrier" in sc_rep.isa_text
                assert "ds_" in sc_rep.isa_text
                sc_img = scan_kernel(sc_sig)
                assert sc_img.group_segment_size == AMD_SCAN_LDS_BYTES

    compact_sigs: set[CompactSignature] = set()
    for src_dt in AmdElementwiseDType:
        for mask_dt in AmdElementwiseDType:
            compact_sigs.add(CompactSignature(src_dt, src_dt, mask_dt))
        compact_sigs.add(
            CompactSignature(AmdElementwiseDType.INT64, src_dt, AmdElementwiseDType.BOOL)
        )

    for cp_sig in sorted(
        compact_sigs, key=lambda s: (s.output.value, s.source.value, s.mask.value)
    ):
        check_isa = cp_sig.mask is AmdElementwiseDType.BOOL
        cp_rep = lint_hip_kernel(compact_kernel_source(cp_sig), include_isa=check_isa)
        assert cp_rep.wave32 is True
        assert cp_rep.private_segment_bytes == 0
        assert cp_rep.enable_private_segment_sgpr == 0
        assert cp_rep.vgpr_spill_count == 0
        assert cp_rep.sgpr_spill_count == 0
        assert cp_rep.kernarg_bytes <= DEFAULT_MAX_KERNARG_BYTES
        assert cp_rep.lds_bytes == 0
        assert cp_rep.image_bytes <= DEFAULT_MAX_IMAGE_BYTES
        if check_isa:
            cp_img = compact_kernel(cp_sig)
            assert cp_img.private_segment_size == 0


def test_validate_and_coalesce_scan_and_compact_specs() -> None:
    out_op = AmdGenericOperand(_VA_OUT, AmdElementwiseDType.FP32, (8,))
    in_op = AmdGenericOperand(_VA_IN0, AmdElementwiseDType.FP32, (8,))
    good_scan = AmdScanSpec(
        operation=AmdScanOperation.CUMSUM,
        sizes=(4,),
        output=out_op,
        source=in_op,
        scan_extent=8,
        out_scan_stride=1,
        in_scan_stride=1,
    )
    assert validate_scan_spec(good_scan) == ((_VA_OUT, 128), (_VA_IN0, 128))
    assert scan_signature(good_scan) == ScanSignature(
        AmdElementwiseDType.FP32,
        AmdElementwiseDType.FP32,
        AmdElementwiseDType.FP32,
    )

    in_place = AmdScanSpec(
        operation=AmdScanOperation.CUMSUM,
        sizes=(4,),
        output=out_op,
        source=out_op,
        scan_extent=8,
        out_scan_stride=1,
        in_scan_stride=1,
    )
    assert validate_scan_spec(in_place) == ((_VA_OUT, 128), (_VA_OUT, 128))

    bad_dtype_in_place = AmdScanSpec(
        operation=AmdScanOperation.CUMSUM,
        sizes=(4,),
        output=AmdGenericOperand(_VA_OUT, AmdElementwiseDType.FP32, (8,)),
        source=AmdGenericOperand(_VA_OUT, AmdElementwiseDType.BF16, (8,)),
        scan_extent=8,
        out_scan_stride=1,
        in_scan_stride=1,
    )
    with pytest.raises(ValueError, match="exact in-place"):
        validate_scan_spec(bad_dtype_in_place)

    with pytest.raises(ValueError, match="plan_scan_dispatches"):
        validate_scan_spec(
            AmdScanSpec(
                operation=AmdScanOperation.CUMSUM,
                sizes=(),
                output=AmdGenericOperand(_VA_OUT, AmdElementwiseDType.FP32, ()),
                source=AmdGenericOperand(_VA_IN0, AmdElementwiseDType.FP32, ()),
                scan_extent=1025,
                out_scan_stride=1,
                in_scan_stride=1,
            )
        )

    with pytest.raises(ValueError, match="zero stride"):
        validate_scan_spec(
            AmdScanSpec(
                operation=AmdScanOperation.CUMSUM,
                sizes=(4,),
                output=AmdGenericOperand(_VA_OUT, AmdElementwiseDType.FP32, (0,)),
                source=in_op,
                scan_extent=8,
                out_scan_stride=1,
                in_scan_stride=1,
            )
        )
    with pytest.raises(ValueError, match="overlaps itself"):
        validate_scan_spec(
            AmdScanSpec(
                operation=AmdScanOperation.CUMSUM,
                sizes=(4,),
                output=AmdGenericOperand(_VA_OUT, AmdElementwiseDType.FP32, (4,)),
                source=in_op,
                scan_extent=8,
                out_scan_stride=1,
                in_scan_stride=1,
            )
        )

    unmerged = AmdScanSpec(
        operation=AmdScanOperation.CUMSUM,
        sizes=(2, 1, 3, 4),
        output=AmdGenericOperand(_VA_OUT, AmdElementwiseDType.FP32, (120, 120, 40, 10)),
        source=AmdGenericOperand(_VA_IN0, AmdElementwiseDType.FP32, (120, 120, 40, 10)),
        scan_extent=10,
        out_scan_stride=1,
        in_scan_stride=1,
    )
    merged = coalesce_scan_spec(unmerged)
    assert merged.sizes == (24,)
    assert merged.output.strides == (10,)
    assert merged.source.strides == (10,)

    good_compact = AmdCompactSpec(
        operation=AmdCompactOperation.COMPACT_VALUES,
        sizes=(4, 4),
        out_va=_VA_OUT,
        out_dtype=AmdElementwiseDType.FP32,
        source=AmdGenericOperand(_VA_IN0, AmdElementwiseDType.FP32, (4, 1)),
        prefix_va=_VA_PREFIX,
        mask=AmdGenericOperand(_VA_MASK, AmdElementwiseDType.BOOL, (4, 1)),
        max_rows=5,
    )
    assert validate_compact_spec(good_compact) == (
        (_VA_OUT, 20),
        (_VA_IN0, 64),
        (_VA_PREFIX, 128),
        (_VA_MASK, 16),
    )
    assert compact_signature(good_compact) == CompactSignature(
        AmdElementwiseDType.FP32,
        AmdElementwiseDType.FP32,
        AmdElementwiseDType.BOOL,
    )

    with pytest.raises(ValueError, match="requires a mask"):
        validate_compact_spec(
            AmdCompactSpec(
                operation=AmdCompactOperation.COMPACT_VALUES,
                sizes=(4,),
                out_va=_VA_OUT,
                out_dtype=AmdElementwiseDType.FP32,
                source=AmdGenericOperand(_VA_IN0, AmdElementwiseDType.FP32, (1,)),
                prefix_va=_VA_PREFIX,
            )
        )
    with pytest.raises(ValueError, match="INT64 output"):
        validate_compact_spec(
            AmdCompactSpec(
                operation=AmdCompactOperation.NONZERO_INDICES,
                sizes=(4,),
                out_va=_VA_OUT,
                out_dtype=AmdElementwiseDType.INT32,
                source=AmdGenericOperand(_VA_IN0, AmdElementwiseDType.FP32, (1,)),
                prefix_va=_VA_PREFIX,
            )
        )
    with pytest.raises(ValueError, match="must not overlap"):
        validate_compact_spec(
            AmdCompactSpec(
                operation=AmdCompactOperation.NONZERO_INDICES,
                sizes=(4,),
                out_va=_VA_IN0,
                out_dtype=AmdElementwiseDType.INT64,
                source=AmdGenericOperand(_VA_IN0, AmdElementwiseDType.INT64, (1,)),
                prefix_va=_VA_PREFIX,
                max_rows=2,
            )
        )
    with pytest.raises(ValueError, match="compute dtype"):
        scan_kernel_source(
            ScanSignature(
                AmdElementwiseDType.FP32,
                AmdElementwiseDType.FP32,
                AmdElementwiseDType.INT64,
            )
        )
    with pytest.raises(ValueError, match="compact signature"):
        compact_kernel_source(
            CompactSignature(
                AmdElementwiseDType.INT32,
                AmdElementwiseDType.FP32,
                AmdElementwiseDType.BOOL,
            )
        )


def test_plan_scan_dispatches_single_one_level_and_two_level_spines() -> None:
    single_req = AmdScanSpec(
        operation=AmdScanOperation.CUMSUM,
        sizes=(2,),
        output=AmdGenericOperand(_VA_OUT, AmdElementwiseDType.FP32, (1024,)),
        source=AmdGenericOperand(_VA_IN0, AmdElementwiseDType.FP32, (1024,)),
        scan_extent=1024,
        out_scan_stride=1,
        in_scan_stride=1,
    )
    assert plan_scan_workspace(single_req).total_bytes == 0
    assert len(plan_scan_dispatches(single_req)) == 1

    one_level_req = AmdScanSpec(
        operation=AmdScanOperation.CUMSUM,
        sizes=(2,),
        output=AmdGenericOperand(_VA_OUT, AmdElementwiseDType.BF16, (5000,)),
        source=AmdGenericOperand(_VA_IN0, AmdElementwiseDType.BF16, (5000,)),
        scan_extent=5000,
        out_scan_stride=1,
        in_scan_stride=1,
    )
    ws1 = plan_scan_workspace(one_level_req)
    assert ws1.work_bytes == 2 * 5000 * 4
    assert ws1.spine_level_bytes == (2 * 5 * 8,)
    plan1 = plan_scan_dispatches(one_level_req, _VA_WORK)
    assert [s.operation for s in plan1] == [
        AmdScanOperation.CUMSUM_PARTIAL,
        AmdScanOperation.CUMSUM_PAIRS,
        AmdScanOperation.CUMSUM_PROPAGATE,
    ]

    two_level_sum = AmdScanSpec(
        operation=AmdScanOperation.CUMSUM,
        sizes=(2,),
        output=AmdGenericOperand(_VA_OUT, AmdElementwiseDType.FP32, (2_500_000,)),
        source=AmdGenericOperand(_VA_IN0, AmdElementwiseDType.FP32, (2_500_000,)),
        scan_extent=2_500_000,
        out_scan_stride=1,
        in_scan_stride=1,
    )
    ws2 = plan_scan_workspace(two_level_sum)
    assert ws2.work_bytes == 0
    assert len(ws2.spine_level_bytes) == 2
    plan2 = plan_scan_dispatches(two_level_sum, _VA_WORK)
    assert [s.operation for s in plan2] == [
        AmdScanOperation.CUMSUM_PARTIAL,
        AmdScanOperation.CUMSUM_PAIRS,
        AmdScanOperation.CUMSUM_PAIRS,
        AmdScanOperation.CUMSUM_PAIRS_PROPAGATE,
        AmdScanOperation.CUMSUM_PROPAGATE,
    ]

    two_level_prod = AmdScanSpec(
        operation=AmdScanOperation.CUMPROD,
        sizes=(),
        output=AmdGenericOperand(_VA_OUT, AmdElementwiseDType.INT64, ()),
        source=AmdGenericOperand(_VA_IN0, AmdElementwiseDType.INT32, ()),
        scan_extent=2_500_000,
        out_scan_stride=1,
        in_scan_stride=1,
    )
    plan2_prod = plan_scan_dispatches(two_level_prod, _VA_WORK)
    assert [s.operation for s in plan2_prod] == [
        AmdScanOperation.CUMPROD_PARTIAL,
        AmdScanOperation.CUMPROD_PARTIAL,
        AmdScanOperation.CUMPROD,
        AmdScanOperation.CUMPROD_PROPAGATE,
        AmdScanOperation.CUMPROD_PROPAGATE,
    ]


_TORCH_FLOATING = (torch.float32, torch.float16, torch.bfloat16)


def _reference_scan(
    x: torch.Tensor, *, dim: int, op: AmdScanOperation, out_dt: torch.dtype
) -> torch.Tensor:
    if x.dtype in _TORCH_FLOATING or out_dt in _TORCH_FLOATING:
        res_f32 = (
            torch.cumsum(x.float(), dim=dim)
            if op is AmdScanOperation.CUMSUM
            else torch.cumprod(x.float(), dim=dim)
        )
        return res_f32.to(out_dt)
    return (
        torch.cumsum(x, dim=dim, dtype=out_dt)
        if op is AmdScanOperation.CUMSUM
        else torch.cumprod(x, dim=dim, dtype=out_dt)
    )


def _reference_prod(x: torch.Tensor, *, dim: int, out_dt: torch.dtype) -> torch.Tensor:
    if x.dtype in _TORCH_FLOATING or out_dt in _TORCH_FLOATING:
        return torch.prod(x.float(), dim=dim).to(out_dt)
    return torch.prod(x, dim=dim, dtype=out_dt)


def _assert_scan_close(
    got: torch.Tensor,
    expected: torch.Tensor,
    out_dt: torch.dtype,
    *,
    is_prod: bool,
) -> None:
    if out_dt in (torch.int64, torch.int32, torch.uint8):
        assert torch.equal(got, expected)
    elif out_dt is torch.float32:
        tol = 2e-4 if is_prod else 1e-5
        torch.testing.assert_close(got, expected, rtol=tol, atol=tol)
    elif out_dt is torch.float16:
        torch.testing.assert_close(got.float(), expected.float(), rtol=2e-3, atol=2e-3)
    else:
        torch.testing.assert_close(got.float(), expected.float(), rtol=8e-3, atol=8e-3)


def _sample_scan_input(extent: int, src_dt: torch.dtype) -> torch.Tensor:
    gen = torch.Generator().manual_seed(1000 + extent)
    if src_dt is torch.bool:
        return torch.randint(0, 2, (2, extent), generator=gen, dtype=torch.int64).to(torch.bool)
    if src_dt is torch.uint8:
        return torch.randint(0, 4, (2, extent), generator=gen, dtype=torch.int64).to(torch.uint8)
    if src_dt in (torch.int32, torch.int64):
        return torch.randint(-2, 3, (2, extent), generator=gen, dtype=torch.int64).to(src_dt)
    raw = torch.empty((2, extent), dtype=torch.float32).uniform_(0.98, 1.02, generator=gen)
    signs = torch.where(
        torch.randint(0, 8, (2, extent), generator=gen) == 0,
        torch.tensor(-1.0),
        torch.tensor(1.0),
    )
    raw[1, extent // 2] = 0.0
    return (raw * signs).to(src_dt)


@pytest.mark.parametrize("extent", [1, 7, 256, 1024, 1025, 4099])
@pytest.mark.parametrize(
    ("src_dt", "out_dt"),
    [
        (torch.float32, torch.float32),
        (torch.bfloat16, torch.bfloat16),
        (torch.float16, torch.float16),
        (torch.bfloat16, torch.float32),
        (torch.float32, torch.bfloat16),
        (torch.float16, torch.float32),
        (torch.float32, torch.float16),
        (torch.int64, torch.int64),
        (torch.int32, torch.int64),
        (torch.int32, torch.int32),
        (torch.uint8, torch.int64),
        (torch.uint8, torch.uint8),
        (torch.bool, torch.int64),
    ],
)
def test_cumsum_and_cumprod_extents_and_dtype_promotions(
    extent: int,
    src_dt: torch.dtype,
    out_dt: torch.dtype,
) -> None:
    x = _sample_scan_input(extent, src_dt)
    got_sum = _run_tensor_scan(x, dim=1, op=AmdScanOperation.CUMSUM, out_dtype=out_dt)
    _assert_scan_close(
        got_sum,
        _reference_scan(x, dim=1, op=AmdScanOperation.CUMSUM, out_dt=out_dt),
        out_dt,
        is_prod=False,
    )

    got_prod = _run_tensor_scan(x, dim=1, op=AmdScanOperation.CUMPROD, out_dtype=out_dt)
    _assert_scan_close(
        got_prod,
        _reference_scan(x, dim=1, op=AmdScanOperation.CUMPROD, out_dt=out_dt),
        out_dt,
        is_prod=True,
    )

    if src_dt is out_dt:
        got_inplace = _run_tensor_scan(x, dim=1, op=AmdScanOperation.CUMSUM, in_place=True)
        torch.testing.assert_close(got_inplace, got_sum, rtol=0.0, atol=0.0)


def test_neumaier_compensated_cumsum_on_large_cancelling_sequences() -> None:
    n = 100_003
    x = torch.cat(
        [
            torch.tensor([1e7], dtype=torch.float32),
            torch.full((50_000,), 0.1, dtype=torch.float32),
            torch.tensor([-1e7], dtype=torch.float32),
            torch.full((n - 50_002,), 0.1, dtype=torch.float32),
        ]
    )
    ref_fp64 = torch.cumsum(x.double(), dim=0).float()

    # Uncompensated sequential float32 sum loses almost every 0.1 increment (~5000 error).
    naive = 0.0
    for val in x.tolist():
        naive = _f32(naive + val)
    assert abs(naive - float(ref_fp64[-1].item())) > 4000.0

    # Default multi-tile spine-(s, c) scan recovers the final sum after cancellation to < 2e-3.
    got_default = _run_tensor_scan(x, dim=0, op=AmdScanOperation.CUMSUM)
    assert abs(float(got_default[-1].item()) - float(ref_fp64[-1].item())) < 2e-3
    torch.testing.assert_close(got_default[51_200:], ref_fp64[51_200:], rtol=1e-5, atol=2e-3)

    # Full (s, c) per-element compensation buffer keeps mid-tile cancellation <= 1 ULP.
    got_comp = _run_tensor_scan(x, dim=0, op=AmdScanOperation.CUMSUM, use_comp_buffer=True)
    assert float((got_comp[50_001:] - ref_fp64[50_001:]).abs().max().item()) <= 1e-3


def test_float_to_integer_output_casts_in_scan_and_reduce_prod() -> None:
    x = torch.tensor([-3.7, 2.0, -1.0, 260.0], dtype=torch.float32)
    got_u8 = _run_tensor_scan(x, dim=0, op=AmdScanOperation.CUMSUM, out_dtype=torch.uint8)
    expected_u8 = torch.cumsum(x, dim=0).to(torch.uint8)
    assert torch.equal(got_u8, expected_u8)

    got_bool = _run_tensor_scan(
        torch.tensor([1.0, -1.0, 0.0, 2.5], dtype=torch.float32),
        dim=0,
        op=AmdScanOperation.CUMSUM,
        out_dtype=torch.bool,
    )
    assert got_bool.tolist() == [True, False, False, True]

    prod_src = torch.tensor([[-3.0, 1.25], [0.0, 5.0]], dtype=torch.float32)
    got_prod_u8 = _run_tensor_prod(prod_src, dim=1, out_dtype=torch.uint8)
    expected_prod_u8 = torch.prod(prod_src, dim=1).to(torch.uint8)
    assert torch.equal(got_prod_u8, expected_prod_u8)


@pytest.mark.parametrize("extent", [0, 1, 7, 256, 1024, 4099])
@pytest.mark.parametrize(
    ("src_dt", "out_dt"),
    [
        (torch.float32, torch.float32),
        (torch.bfloat16, torch.bfloat16),
        (torch.float16, torch.float16),
        (torch.int64, torch.int64),
        (torch.int32, torch.int64),
        (torch.uint8, torch.int64),
        (torch.bool, torch.int64),
    ],
)
def test_reduce_prod_single_and_two_stage_splits(
    extent: int,
    src_dt: torch.dtype,
    out_dt: torch.dtype,
) -> None:
    gen = torch.Generator().manual_seed(2000 + extent)
    if extent == 0:
        x = torch.empty((3, 0), dtype=src_dt)
    elif src_dt is torch.bool:
        x = torch.ones((3, extent), dtype=torch.bool)
        x[1, extent // 2] = False
    elif src_dt is torch.uint8:
        x = torch.randint(1, 3, (3, extent), generator=gen, dtype=torch.int64).to(torch.uint8)
        x[2, 0] = 0
    elif src_dt in (torch.int32, torch.int64):
        x = torch.randint(-2, 3, (3, extent), generator=gen, dtype=torch.int64).to(src_dt)
    else:
        x = torch.empty((3, extent), dtype=torch.float32).uniform_(0.99, 1.01, generator=gen)
        x[0, extent // 3] = -x[0, extent // 3]
        x[2, extent // 2] = 0.0
        x = x.to(src_dt)

    expected = _reference_prod(x, dim=1, out_dt=out_dt)
    splits_choices = [1] if extent == 0 else [1, 4]
    for splits in splits_choices:
        got = _run_tensor_prod(x, dim=1, out_dtype=out_dt, force_splits=splits)
        _assert_scan_close(got, expected, out_dt, is_prod=True)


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
def test_compact_values_and_nonzero_indices_edge_cases(dtype: torch.dtype) -> None:
    if dtype in (torch.float32, torch.bfloat16, torch.float16):
        vals = torch.tensor(
            [
                [0.0, -0.0, float("nan"), 3.5],
                [float("inf"), -float("inf"), 0.0, -2.25],
                [1.0, 0.0, -0.0, 4.0],
            ],
            dtype=dtype,
        )
    elif dtype is torch.int64:
        vals = torch.tensor(
            [
                [0, (1 << 55) + 7, 0, -((1 << 60) + 13)],
                [42, 0, 9007199254740993, 0],
                [0, 0, -1, 7],
            ],
            dtype=torch.int64,
        )
    elif dtype is torch.bool:
        vals = torch.tensor(
            [[False, True, False, True], [True, False, True, False], [False, False, False, True]],
            dtype=torch.bool,
        )
    else:
        vals = torch.tensor(
            [[0, 5, 0, 12], [9, 0, 255 if dtype is torch.uint8 else -9, 0], [0, 0, 1, 3]],
            dtype=dtype,
        )

    strided_vals = vals.transpose(0, 1)
    mask_col = torch.tensor([[True, False, True]], dtype=torch.bool)

    got_ms = _run_gpu_masked_select(strided_vals, mask_col)
    expected_ms = torch.masked_select(strided_vals, mask_col)
    assert got_ms.dtype is expected_ms.dtype
    assert torch.equal(got_ms.isnan(), expected_ms.isnan())
    finite_mask = ~expected_ms.isnan()
    assert torch.equal(got_ms[finite_mask], expected_ms[finite_mask])

    got_nz = _run_gpu_nonzero(strided_vals)
    expected_nz = torch.nonzero(strided_vals)
    assert torch.equal(got_nz, expected_nz)

    all_zero = torch.zeros((3, 5), dtype=dtype)
    assert torch.equal(_run_gpu_nonzero(all_zero), torch.nonzero(all_zero))
    assert torch.equal(
        _run_gpu_masked_select(strided_vals, torch.zeros_like(strided_vals, dtype=torch.bool)),
        torch.empty((0,), dtype=dtype),
    )

    scalar_true = torch.tensor(1, dtype=dtype)
    scalar_false = torch.tensor(0, dtype=dtype)
    assert torch.equal(_run_gpu_nonzero(scalar_true), torch.nonzero(scalar_true))
    assert torch.equal(_run_gpu_nonzero(scalar_false), torch.nonzero(scalar_false))


@st.composite
def _strided_scan_cases(draw: st.DrawFn) -> tuple[torch.Tensor, int, torch.dtype, bool]:
    rank = draw(st.integers(min_value=1, max_value=3))
    dim = draw(st.integers(min_value=0, max_value=rank - 1))
    scan_len = draw(
        st.one_of(
            st.integers(min_value=1, max_value=64),
            st.integers(min_value=1020, max_value=1032),
            st.integers(min_value=2045, max_value=2055),
        )
    )
    shape = [
        scan_len if axis == dim else draw(st.integers(min_value=1, max_value=3))
        for axis in range(rank)
    ]
    dtype = draw(
        st.sampled_from(
            [torch.float32, torch.bfloat16, torch.int64, torch.int32, torch.uint8, torch.bool]
        )
    )
    seed = draw(st.integers(min_value=0, max_value=100_000))
    gen = torch.Generator().manual_seed(seed)
    if dtype is torch.bool:
        base = torch.randint(0, 2, shape, generator=gen, dtype=torch.int64).to(torch.bool)
        out_dt = torch.int64
    elif dtype in (torch.uint8, torch.int32, torch.int64):
        low = 0 if dtype is torch.uint8 else -2
        base = torch.randint(low, 3, shape, generator=gen, dtype=torch.int64).to(dtype)
        out_dt = torch.int64 if dtype is not torch.int64 and draw(st.booleans()) else dtype
    else:
        base = torch.empty(shape, dtype=torch.float32).uniform_(0.95, 1.05, generator=gen).to(dtype)
        out_dt = dtype

    if rank >= 2 and draw(st.booleans()):
        perm = draw(st.permutations(list(range(rank))))
        base = base.permute(perm)
    in_place = (out_dt is dtype) and draw(st.booleans())
    return base, dim, out_dt, in_place


@settings(max_examples=25, deadline=None)
@given(
    case=_strided_scan_cases(),
    op=st.sampled_from([AmdScanOperation.CUMSUM, AmdScanOperation.CUMPROD]),
)
def test_hypothesis_strided_scan_matches_torch(
    case: tuple[torch.Tensor, int, torch.dtype, bool],
    op: AmdScanOperation,
) -> None:
    tensor, dim, out_dt, in_place = case
    got = _run_tensor_scan(tensor, dim=dim, op=op, out_dtype=out_dt, in_place=in_place)
    expected = _reference_scan(tensor, dim=dim, op=op, out_dt=out_dt)
    _assert_scan_close(got, expected, out_dt, is_prod=(op is AmdScanOperation.CUMPROD))


@settings(max_examples=25, deadline=None)
@given(
    case=_strided_scan_cases(),
    splits=st.sampled_from([1, 3]),
)
def test_hypothesis_strided_reduce_prod_matches_torch(
    case: tuple[torch.Tensor, int, torch.dtype, bool],
    splits: int,
) -> None:
    tensor, dim, out_dt, _in_place = case
    got = _run_tensor_prod(tensor, dim=dim, out_dtype=out_dt, force_splits=splits)
    expected = _reference_prod(tensor, dim=dim, out_dt=out_dt)
    _assert_scan_close(got, expected, out_dt, is_prod=True)


@settings(max_examples=25, deadline=None)
@given(
    shape=st.lists(st.integers(min_value=1, max_value=6), min_size=1, max_size=4).map(tuple),
    dtype=st.sampled_from([torch.float32, torch.int64, torch.int32, torch.uint8, torch.bool]),
    transpose=st.booleans(),
    seed=st.integers(min_value=0, max_value=100_000),
)
def test_hypothesis_compact_masked_select_and_nonzero_match_torch(
    shape: tuple[int, ...],
    dtype: torch.dtype,
    *,
    transpose: bool,
    seed: int,
) -> None:
    gen = torch.Generator().manual_seed(seed)
    if dtype is torch.bool:
        src = torch.randint(0, 2, shape, generator=gen, dtype=torch.int64).to(torch.bool)
    elif dtype is torch.float32:
        src = torch.randint(-2, 3, shape, generator=gen, dtype=torch.int64).to(torch.float32)
        flat = src.view(-1)
        if flat.numel() >= 2:
            flat[0] = -0.0
            flat[-1] = float("nan")
    else:
        low = 0 if dtype is torch.uint8 else -3
        src = torch.randint(low, 4, shape, generator=gen, dtype=torch.int64).to(dtype)

    mask = torch.randint(0, 2, shape, generator=gen, dtype=torch.int64).to(torch.bool)
    if transpose and len(shape) >= 2:
        src = src.transpose(0, -1)
        mask = mask.transpose(0, -1)

    got_ms = _run_gpu_masked_select(src, mask)
    exp_ms = torch.masked_select(src, mask)
    assert torch.equal(got_ms.isnan(), exp_ms.isnan())
    assert torch.equal(got_ms[~exp_ms.isnan()], exp_ms[~exp_ms.isnan()])

    got_nz = _run_gpu_nonzero(src)
    exp_nz = torch.nonzero(src)
    assert torch.equal(got_nz, exp_nz)
