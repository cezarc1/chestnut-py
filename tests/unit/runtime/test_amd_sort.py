import math
import struct
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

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
from chestnut_runtime.amd_sort import (
    AMD_SORT_BLOCK_ELEMENTS,
    AMD_SORT_KERNARG_SIZE,
    AMD_SORT_LDS_BYTES,
    AMD_SORT_LOCAL_THREADS,
    AMD_SORT_MAX_RANK,
    AmdSortOperation,
    AmdSortSpec,
    coalesce_sort_spec,
    plan_sort_passes,
    sort_kernargs,
    sort_kernel,
    sort_kernel_source,
    sort_launch,
    validate_sort_spec,
)
from chestnut_runtime.amd_vector import AmdElementwiseDType

if TYPE_CHECKING:
    from collections.abc import Callable

_VA_SRC = 0x7000_0000_0000
_VA_OUT_VAL = 0x7000_0200_0000
_VA_OUT_IDX = 0x7000_0400_0000
_VA_KEYS_A = 0x7000_0600_0000
_VA_IDX_A = 0x7000_0800_0000
_VA_KEYS_B = 0x7000_0A00_0000
_VA_IDX_B = 0x7000_0C00_0000

_KERNARG_STRUCT = struct.Struct("<7Q6q6I6I6I6I6I")

_SYNTHETIC_KERNEL = AmdKernelImage(
    image=b"\x00" * 256,
    descriptor_offset=0,
    entry_point=64,
    rsrc1=0xC00F0002,
    rsrc2=0x84,
    rsrc3=0x10,
    wave32=True,
    private_segment_size=0,
    group_segment_size=6144,
    kernarg_segment_size=AMD_SORT_KERNARG_SIZE,
    enable_dispatch_ptr=0,
    enable_private_segment_sgpr=0,
)

_TORCH_DTYPES: dict[AmdElementwiseDType, torch.dtype] = {
    AmdElementwiseDType.FP32: torch.float32,
    AmdElementwiseDType.FP16: torch.float16,
    AmdElementwiseDType.BF16: torch.bfloat16,
    AmdElementwiseDType.INT64: torch.int64,
    AmdElementwiseDType.INT32: torch.int32,
    AmdElementwiseDType.UINT8: torch.uint8,
    AmdElementwiseDType.BOOL: torch.bool,
}

_RAW_VIEW_DTYPES: dict[AmdElementwiseDType, torch.dtype] = {
    AmdElementwiseDType.FP32: torch.uint32,
    AmdElementwiseDType.FP16: torch.uint16,
    AmdElementwiseDType.BF16: torch.uint16,
    AmdElementwiseDType.INT64: torch.int64,
    AmdElementwiseDType.INT32: torch.int32,
    AmdElementwiseDType.UINT8: torch.uint8,
    AmdElementwiseDType.BOOL: torch.uint8,
}

_MEM_FORMATS: dict[AmdElementwiseDType, str] = {
    AmdElementwiseDType.FP32: "<I",
    AmdElementwiseDType.FP16: "<H",
    AmdElementwiseDType.BF16: "<H",
    AmdElementwiseDType.INT64: "<q",
    AmdElementwiseDType.INT32: "<i",
    AmdElementwiseDType.UINT8: "<B",
    AmdElementwiseDType.BOOL: "<B",
}


def _build_bitonic_stages() -> tuple[
    tuple[tuple[int, ...], tuple[int, ...], tuple[bool, ...]], ...
]:
    stages: list[tuple[tuple[int, ...], tuple[int, ...], tuple[bool, ...]]] = []
    k = 2
    while k <= AMD_SORT_BLOCK_ELEMENTS:
        step = k >> 1
        while step > 0:
            i_list: list[int] = []
            j_list: list[int] = []
            dir_list: list[bool] = []
            for tid in range(AMD_SORT_LOCAL_THREADS):
                low = tid & (step - 1)
                idx_i = ((tid - low) << 1) + low
                idx_j = idx_i ^ step
                i_list.append(idx_i)
                j_list.append(idx_j)
                dir_list.append((idx_i & k) == 0)
            stages.append((tuple(i_list), tuple(j_list), tuple(dir_list)))
            step >>= 1
        k <<= 1
    return tuple(stages)


_BITONIC_512_STAGES = _build_bitonic_stages()


_FLOAT_MASKS: dict[AmdElementwiseDType, tuple[int, int, int]] = {
    AmdElementwiseDType.FP32: (31, 0x7FFFFFFF, 0x7F800000),
    AmdElementwiseDType.FP16: (15, 0x7FFF, 0x7C00),
    AmdElementwiseDType.BF16: (15, 0x7FFF, 0x7F80),
}


def _make_float_comparator(
    dtype: AmdElementwiseDType, *, descending: bool
) -> "Callable[[int, int, int, int], bool]":
    sign_shift, abs_mask, inf_bits = _FLOAT_MASKS[dtype]

    def cmp_float(va: int, ia: int, vb: int, ib: int) -> bool:
        if ib < 0:
            return ia >= 0
        if ia < 0:
            return False
        abs_a = va & abs_mask
        abs_b = vb & abs_mask
        na = abs_a > inf_bits
        nb = abs_b > inf_bits
        if na and nb:
            return ia < ib
        if na != nb:
            return na if descending else nb
        if (abs_a | abs_b) == 0 or va == vb:
            return ia < ib
        sa = (va >> sign_shift) & 1
        sb = (vb >> sign_shift) & 1
        if sa != sb:
            a_less_b = sa > sb
        elif sa == 0:
            a_less_b = abs_a < abs_b
        else:
            a_less_b = abs_a > abs_b
        return (not a_less_b) if descending else a_less_b

    return cmp_float


def _make_bool_comparator(*, descending: bool) -> "Callable[[int, int, int, int], bool]":
    def cmp_bool(va: int, ia: int, vb: int, ib: int) -> bool:
        if ib < 0:
            return ia >= 0
        if ia < 0:
            return False
        ba = va != 0
        bb = vb != 0
        if ba == bb:
            return ia < ib
        return ba if descending else bb

    return cmp_bool


def _make_int_comparator(*, descending: bool) -> "Callable[[int, int, int, int], bool]":
    def cmp_int(va: int, ia: int, vb: int, ib: int) -> bool:
        if ib < 0:
            return ia >= 0
        if ia < 0:
            return False
        if va == vb:
            return ia < ib
        return (va > vb) if descending else (va < vb)

    return cmp_int


def _make_comparator(
    dtype: AmdElementwiseDType, *, descending: bool
) -> "Callable[[int, int, int, int], bool]":
    if dtype in {
        AmdElementwiseDType.FP32,
        AmdElementwiseDType.FP16,
        AmdElementwiseDType.BF16,
    }:
        return _make_float_comparator(dtype, descending=descending)
    if dtype is AmdElementwiseDType.BOOL:
        return _make_bool_comparator(descending=descending)
    return _make_int_comparator(descending=descending)


@dataclass(frozen=True, slots=True)
class _UnpackedArgs:
    out_val: int
    out_idx: int
    src: int
    keys_src: int
    idx_src: int
    keys_dst: int
    idx_dst: int
    sort_extent: int
    output_k: int
    in_sort_stride: int
    out_val_sort_stride: int
    out_idx_sort_stride: int
    run_width: int
    outer_elements: int
    tiles_per_slice: int
    rank: int
    opcode: int
    descending: int
    sizes: tuple[int, ...]
    src_strides: tuple[int, ...]
    out_val_strides: tuple[int, ...]
    out_idx_strides: tuple[int, ...]


def _unpack_kernargs(packed: bytes) -> _UnpackedArgs:
    fields = _KERNARG_STRUCT.unpack_from(packed, 0)
    return _UnpackedArgs(
        out_val=fields[0],
        out_idx=fields[1],
        src=fields[2],
        keys_src=fields[3],
        idx_src=fields[4],
        keys_dst=fields[5],
        idx_dst=fields[6],
        sort_extent=fields[7],
        output_k=fields[8],
        in_sort_stride=fields[9],
        out_val_sort_stride=fields[10],
        out_idx_sort_stride=fields[11],
        run_width=fields[12],
        outer_elements=fields[13],
        tiles_per_slice=fields[14],
        rank=fields[15],
        opcode=fields[16],
        descending=fields[17],
        sizes=tuple(fields[19:25]),
        src_strides=tuple(fields[25:31]),
        out_val_strides=tuple(fields[31:37]),
        out_idx_strides=tuple(fields[37:43]),
    )


class SortSimulator:
    def __init__(self, memory: dict[int, bytearray]) -> None:
        self._memory = memory

    def _resolve(self, va: int, nbytes: int) -> tuple[bytearray, int]:
        for base, buf in self._memory.items():
            if base <= va and va + nbytes <= base + len(buf):
                return buf, va - base
        msg = f"Unmapped simulated VA range [0x{va:X}, 0x{va + nbytes:X})"
        raise KeyError(msg)

    def _read_key(self, base_va: int, elem_idx: int, dtype: AmdElementwiseDType) -> int:
        sz = dtype.element_size
        buf, off = self._resolve(base_va + elem_idx * sz, sz)
        return int(struct.unpack_from(_MEM_FORMATS[dtype], buf, off)[0])

    def _write_key(self, base_va: int, elem_idx: int, dtype: AmdElementwiseDType, val: int) -> None:
        sz = dtype.element_size
        buf, off = self._resolve(base_va + elem_idx * sz, sz)
        struct.pack_into(_MEM_FORMATS[dtype], buf, off, val)

    def _read_i64(self, base_va: int, elem_idx: int) -> int:
        buf, off = self._resolve(base_va + elem_idx * 8, 8)
        return int(struct.unpack_from("<q", buf, off)[0])

    def _write_i64(self, base_va: int, elem_idx: int, val: int) -> None:
        buf, off = self._resolve(base_va + elem_idx * 8, 8)
        struct.pack_into("<q", buf, off, val)

    @staticmethod
    def _bitonic_sort_512(
        lds_key: list[int],
        lds_idx: list[int],
        cmp_fn: "Callable[[int, int, int, int], bool]",
    ) -> None:
        for i_list, j_list, dir_list in _BITONIC_512_STAGES:
            for tid in range(AMD_SORT_LOCAL_THREADS):
                idx_i = i_list[tid]
                idx_j = j_list[tid]
                ki, ii = lds_key[idx_i], lds_idx[idx_i]
                kj, ij = lds_key[idx_j], lds_idx[idx_j]
                swap = cmp_fn(kj, ij, ki, ii) if dir_list[tid] else cmp_fn(ki, ii, kj, ij)
                if swap:
                    lds_key[idx_i], lds_idx[idx_i] = kj, ij
                    lds_key[idx_j], lds_idx[idx_j] = ki, ii

    def _merge_path_global(  # noqa: PLR0913
        self,
        *,
        ks_va: int,
        is_va: int,
        dtype: AmdElementwiseDType,
        a_base: int,
        len_a: int,
        b_base: int,
        len_b: int,
        diag: int,
        cmp_fn: "Callable[[int, int, int, int], bool]",
    ) -> int:
        lo = max(0, diag - len_b)
        hi = min(len_a, diag)
        while lo < hi:
            a_mid = lo + ((hi - lo) // 2)
            b_mid = diag - a_mid
            ka = self._read_key(ks_va, a_base + a_mid, dtype)
            ia = self._read_i64(is_va, a_base + a_mid)
            kb = self._read_key(ks_va, b_base + b_mid - 1, dtype)
            ib = self._read_i64(is_va, b_base + b_mid - 1)
            if not cmp_fn(kb, ib, ka, ia):
                lo = a_mid + 1
            else:
                hi = a_mid
        return lo

    @staticmethod
    def _merge_path_lds(  # noqa: PLR0913
        *,
        lds_key: list[int],
        lds_idx: list[int],
        sub_a: int,
        sub_b: int,
        diag: int,
        cmp_fn: "Callable[[int, int, int, int], bool]",
    ) -> int:
        lo = max(0, diag - sub_b)
        hi = min(sub_a, diag)
        while lo < hi:
            a_mid = lo + ((hi - lo) >> 1)
            b_mid = diag - a_mid
            b_slot = sub_a + b_mid - 1
            if not cmp_fn(lds_key[b_slot], lds_idx[b_slot], lds_key[a_mid], lds_idx[a_mid]):
                lo = a_mid + 1
            else:
                hi = a_mid
        return lo

    @staticmethod
    def _outer_bases(args: _UnpackedArgs, outer_idx: int) -> tuple[int, int, int]:
        rem = outer_idx
        src_base = 0
        out_val_base = 0
        out_idx_base = 0
        for d in range(AMD_SORT_MAX_RANK - 1, -1, -1):
            if d < args.rank:
                sz = args.sizes[d] if args.sizes[d] > 0 else 1
                coord = rem % sz
                rem //= sz
                src_base += coord * args.src_strides[d]
                out_val_base += coord * args.out_val_strides[d]
                out_idx_base += coord * args.out_idx_strides[d]
        return src_base, out_val_base, out_idx_base

    @staticmethod
    def _pick_lds_slot(  # noqa: PLR0913
        *,
        lds_key: list[int],
        lds_idx: list[int],
        sub_a: int,
        sub_b: int,
        s: int,
        cmp_fn: "Callable[[int, int, int, int], bool]",
    ) -> int:
        la = SortSimulator._merge_path_lds(
            lds_key=lds_key,
            lds_idx=lds_idx,
            sub_a=sub_a,
            sub_b=sub_b,
            diag=s,
            cmp_fn=cmp_fn,
        )
        lb = s - la
        if la >= sub_a:
            return sub_a + lb
        if lb >= sub_b:
            return la
        b_pos = sub_a + lb
        return b_pos if cmp_fn(lds_key[b_pos], lds_idx[b_pos], lds_key[la], lds_idx[la]) else la

    def _sim_merge_wg(  # noqa: PLR0913
        self,
        *,
        args: _UnpackedArgs,
        dtype: AmdElementwiseDType,
        cmp_fn: "Callable[[int, int, int, int], bool]",
        slice_offset: int,
        tile_idx: int,
        pending_keys: list[tuple[int, int, int]],
        pending_i64: list[tuple[int, int]],
    ) -> None:
        w = args.run_width
        pair_w = 2 * w
        out_pos0 = tile_idx * AMD_SORT_BLOCK_ELEMENTS
        if out_pos0 >= args.sort_extent:
            return
        out_pos1 = min(out_pos0 + AMD_SORT_BLOCK_ELEMENTS, args.sort_extent)
        run_start = (out_pos0 // pair_w) * pair_w
        mid = min(run_start + w, args.sort_extent)
        run_end = min(run_start + pair_w, args.sort_extent)
        len_a = mid - run_start
        len_b = run_end - mid
        diag0 = out_pos0 - run_start
        diag1 = out_pos1 - run_start
        tile_count = diag1 - diag0

        a0 = self._merge_path_global(
            ks_va=args.keys_src,
            is_va=args.idx_src,
            dtype=dtype,
            a_base=slice_offset + run_start,
            len_a=len_a,
            b_base=slice_offset + mid,
            len_b=len_b,
            diag=diag0,
            cmp_fn=cmp_fn,
        )
        a1 = self._merge_path_global(
            ks_va=args.keys_src,
            is_va=args.idx_src,
            dtype=dtype,
            a_base=slice_offset + run_start,
            len_a=len_a,
            b_base=slice_offset + mid,
            len_b=len_b,
            diag=diag1,
            cmp_fn=cmp_fn,
        )
        b0 = diag0 - a0
        sub_a = a1 - a0
        sub_b = tile_count - sub_a

        lds_key = [0] * AMD_SORT_BLOCK_ELEMENTS
        lds_idx = [-1] * AMD_SORT_BLOCK_ELEMENTS
        for s in range(tile_count):
            g = (
                slice_offset + run_start + a0 + s
                if s < sub_a
                else slice_offset + mid + b0 + (s - sub_a)
            )
            lds_key[s] = self._read_key(args.keys_src, g, dtype)
            lds_idx[s] = self._read_i64(args.idx_src, g)

        for s in range(tile_count):
            pick = self._pick_lds_slot(
                lds_key=lds_key,
                lds_idx=lds_idx,
                sub_a=sub_a,
                sub_b=sub_b,
                s=s,
                cmp_fn=cmp_fn,
            )
            dst_pos = slice_offset + out_pos0 + s
            pending_keys.append((args.keys_dst, dst_pos, lds_key[pick]))
            pending_i64.append((dst_pos, lds_idx[pick]))

    def _sim_bitonic_wg(  # noqa: PLR0913
        self,
        *,
        args: _UnpackedArgs,
        dtype: AmdElementwiseDType,
        cmp_fn: "Callable[[int, int, int, int], bool]",
        src_base: int,
        out_val_base: int,
        out_idx_base: int,
        slice_offset: int,
        tile_idx: int,
        pending_keys: list[tuple[int, int, int]],
        pending_i64: list[tuple[int, int]],
    ) -> None:
        lds_key = [0] * AMD_SORT_BLOCK_ELEMENTS
        lds_idx = [-1] * AMD_SORT_BLOCK_ELEMENTS
        tile_start = 0 if args.opcode == 0 else tile_idx * AMD_SORT_BLOCK_ELEMENTS
        for s in range(AMD_SORT_BLOCK_ELEMENTS):
            pos = tile_start + s
            if pos < args.sort_extent:
                lds_key[s] = self._read_key(args.src, src_base + pos * args.in_sort_stride, dtype)
                lds_idx[s] = pos
        self._bitonic_sort_512(lds_key, lds_idx, cmp_fn)

        if args.opcode == 0:
            for s in range(min(AMD_SORT_BLOCK_ELEMENTS, args.output_k)):
                if args.out_val != 0:
                    pending_keys.append(
                        (args.out_val, out_val_base + s * args.out_val_sort_stride, lds_key[s])
                    )
                if args.out_idx != 0:
                    pending_i64.append((out_idx_base + s * args.out_idx_sort_stride, lds_idx[s]))
        else:
            for s in range(AMD_SORT_BLOCK_ELEMENTS):
                pos = tile_start + s
                if pos < args.sort_extent:
                    pending_keys.append((args.keys_dst, slice_offset + pos, lds_key[s]))
                    pending_i64.append((slice_offset + pos, lds_idx[s]))

    def _sim_scatter_wg(  # noqa: PLR0913
        self,
        *,
        args: _UnpackedArgs,
        dtype: AmdElementwiseDType,
        out_val_base: int,
        out_idx_base: int,
        slice_offset: int,
        tile_idx: int,
        pending_keys: list[tuple[int, int, int]],
        pending_i64: list[tuple[int, int]],
    ) -> None:
        tile_start = tile_idx * AMD_SORT_BLOCK_ELEMENTS
        for s in range(AMD_SORT_BLOCK_ELEMENTS):
            pos = tile_start + s
            if pos < args.output_k:
                if args.out_val != 0:
                    val = self._read_key(args.keys_src, slice_offset + pos, dtype)
                    pending_keys.append(
                        (args.out_val, out_val_base + pos * args.out_val_sort_stride, val)
                    )
                if args.out_idx != 0:
                    idx_val = self._read_i64(args.idx_src, slice_offset + pos)
                    pending_i64.append((out_idx_base + pos * args.out_idx_sort_stride, idx_val))

    def dispatch(self, spec: AmdSortSpec) -> None:
        validate_sort_spec(spec)
        packed = sort_kernargs(_SYNTHETIC_KERNEL, spec)
        args = _unpack_kernargs(packed)
        global_threads, local_threads = sort_launch(spec)
        assert local_threads == AMD_SORT_LOCAL_THREADS
        workgroups = global_threads // local_threads

        dtype = spec.source.dtype
        cmp_fn = _make_comparator(dtype, descending=bool(args.descending))
        tiles = max(1, args.tiles_per_slice)

        pending_keys: list[tuple[int, int, int]] = []
        pending_i64: list[tuple[int, int]] = []

        for wg in range(workgroups):
            outer_idx = wg if args.opcode == 0 else (wg // tiles)
            tile_idx = 0 if args.opcode == 0 else (wg % tiles)
            if outer_idx >= args.outer_elements:
                continue

            src_base, out_val_base, out_idx_base = self._outer_bases(args, outer_idx)
            slice_offset = outer_idx * args.sort_extent

            if args.opcode == 2:
                self._sim_merge_wg(
                    args=args,
                    dtype=dtype,
                    cmp_fn=cmp_fn,
                    slice_offset=slice_offset,
                    tile_idx=tile_idx,
                    pending_keys=pending_keys,
                    pending_i64=pending_i64,
                )
            elif args.opcode == 3:
                self._sim_scatter_wg(
                    args=args,
                    dtype=dtype,
                    out_val_base=out_val_base,
                    out_idx_base=out_idx_base,
                    slice_offset=slice_offset,
                    tile_idx=tile_idx,
                    pending_keys=pending_keys,
                    pending_i64=pending_i64,
                )
            else:
                self._sim_bitonic_wg(
                    args=args,
                    dtype=dtype,
                    cmp_fn=cmp_fn,
                    src_base=src_base,
                    out_val_base=out_val_base,
                    out_idx_base=out_idx_base,
                    slice_offset=slice_offset,
                    tile_idx=tile_idx,
                    pending_keys=pending_keys,
                    pending_i64=pending_i64,
                )

        for va, elem_idx, val in pending_keys:
            self._write_key(va, elem_idx, dtype, val)
        idx_target_va = args.out_idx if args.opcode in {0, 3} else args.idx_dst
        for elem_idx, idx_val in pending_i64:
            self._write_i64(idx_target_va, elem_idx, idx_val)


def _bytes_to_tensor(
    buf: bytearray, shape: tuple[int, ...], dtype: AmdElementwiseDType
) -> torch.Tensor:
    torch_dt = _TORCH_DTYPES[dtype]
    nbytes = math.prod(shape) * dtype.element_size
    u8 = torch.frombuffer(memoryview(buf)[:nbytes], dtype=torch.uint8).clone()
    return u8.view(torch_dt).reshape(shape)


def _run_multipass_pipeline(
    sim: SortSimulator,
    base_spec: AmdSortSpec,
    *,
    want_values: bool,
    want_indices: bool,
) -> None:
    cur_keys, cur_idx = _VA_KEYS_A, _VA_IDX_A
    nxt_keys, nxt_idx = _VA_KEYS_B, _VA_IDX_B
    sim.dispatch(replace(base_spec, keys_dst_va=cur_keys, idx_dst_va=cur_idx))
    for width in plan_sort_passes(base_spec.sort_extent):
        sim.dispatch(
            replace(
                base_spec,
                operation=AmdSortOperation.SORT_MERGE_PASS,
                run_width=width,
                keys_src_va=cur_keys,
                idx_src_va=cur_idx,
                keys_dst_va=nxt_keys,
                idx_dst_va=nxt_idx,
            )
        )
        cur_keys, nxt_keys = nxt_keys, cur_keys
        cur_idx, nxt_idx = nxt_idx, cur_idx

    sim.dispatch(
        replace(
            base_spec,
            operation=AmdSortOperation.SORT_SCATTER_OUT,
            keys_src_va=cur_keys if want_values else 0,
            idx_src_va=cur_idx if want_indices else 0,
        )
    )


def _run_simulated_sort(  # noqa: PLR0913
    x: torch.Tensor,
    dtype: AmdElementwiseDType,
    *,
    dim: int = -1,
    descending: bool = False,
    output_k: int | None = None,
    want_values: bool = True,
    want_indices: bool = True,
    in_place: bool = False,
    coalesce: bool = True,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    ndim = x.ndim
    norm_dim = dim if dim >= 0 else ndim + dim
    sort_extent = x.shape[norm_dim]
    eff_k = sort_extent if output_k is None else output_k
    outer_sizes = (*x.shape[:norm_dim], *x.shape[norm_dim + 1 :])

    storage_bytes = bytearray(bytes(x.untyped_storage()))
    elem_sz = dtype.element_size
    src_va = _VA_SRC + int(x.storage_offset()) * elem_sz
    src_outer_strides = (*x.stride()[:norm_dim], *x.stride()[norm_dim + 1 :])
    in_sort_stride = x.stride()[norm_dim]

    out_shape = (*x.shape[:norm_dim], eff_k, *x.shape[norm_dim + 1 :])
    out_dummy = torch.empty(out_shape, dtype=_TORCH_DTYPES[dtype])
    out_outer_strides = (*out_dummy.stride()[:norm_dim], *out_dummy.stride()[norm_dim + 1 :])
    out_sort_stride = out_dummy.stride()[norm_dim]
    out_elems = max(1, math.prod(out_shape))

    mem: dict[int, bytearray] = {
        _VA_SRC: storage_bytes if len(storage_bytes) > 0 else bytearray(elem_sz),
        _VA_OUT_VAL: bytearray(out_elems * elem_sz),
        _VA_OUT_IDX: bytearray(out_elems * 8),
    }

    source_op = AmdGenericOperand(src_va, dtype, src_outer_strides)
    out_val_op = (
        None
        if not want_values
        else (source_op if in_place else AmdGenericOperand(_VA_OUT_VAL, dtype, out_outer_strides))
    )
    val_sort_stride = 0 if not want_values else (in_sort_stride if in_place else out_sort_stride)
    out_idx_op = (
        AmdGenericOperand(_VA_OUT_IDX, AmdElementwiseDType.INT64, out_outer_strides)
        if want_indices
        else None
    )

    op = (
        AmdSortOperation.SORT_LDS
        if sort_extent <= AMD_SORT_BLOCK_ELEMENTS
        else AmdSortOperation.SORT_BLOCK_INIT
    )
    spec = AmdSortSpec(
        op,
        outer_sizes,
        source_op,
        sort_extent,
        in_sort_stride,
        descending=descending,
        out_values=out_val_op,
        out_val_sort_stride=val_sort_stride,
        out_indices=out_idx_op,
        out_idx_sort_stride=out_sort_stride if want_indices else 0,
        output_k=eff_k,
    )
    if coalesce:
        spec = coalesce_sort_spec(spec)

    sim = SortSimulator(mem)
    if sort_extent <= AMD_SORT_BLOCK_ELEMENTS:
        sim.dispatch(spec)
    else:
        temp_elems = spec.outer_elements * sort_extent
        mem[_VA_KEYS_A] = bytearray(temp_elems * elem_sz)
        mem[_VA_IDX_A] = bytearray(temp_elems * 8)
        mem[_VA_KEYS_B] = bytearray(temp_elems * elem_sz)
        mem[_VA_IDX_B] = bytearray(temp_elems * 8)
        _run_multipass_pipeline(sim, spec, want_values=want_values, want_indices=want_indices)

    got_vals: torch.Tensor | None = None
    if want_values:
        if in_place:
            raw_storage = torch.frombuffer(memoryview(mem[_VA_SRC]), dtype=torch.uint8).clone()
            full_view = raw_storage.view(_TORCH_DTYPES[dtype]).as_strided(
                x.shape, x.stride(), x.storage_offset()
            )
            got_vals = full_view.narrow(norm_dim, 0, eff_k).clone()
        else:
            got_vals = _bytes_to_tensor(mem[_VA_OUT_VAL], out_shape, dtype)

    got_idx = (
        _bytes_to_tensor(mem[_VA_OUT_IDX], out_shape, AmdElementwiseDType.INT64)
        if want_indices
        else None
    )
    return got_vals, got_idx


def _assert_matches_torch_sort_and_topk(  # noqa: PLR0913
    x: torch.Tensor,
    dtype: AmdElementwiseDType,
    got_vals: torch.Tensor | None,
    got_idx: torch.Tensor | None,
    *,
    dim: int = -1,
    descending: bool = False,
    output_k: int | None = None,
) -> None:
    norm_dim = dim if dim >= 0 else x.ndim + dim
    eff_k = x.shape[norm_dim] if output_k is None else output_k

    ref_vals_full, ref_idx_full = torch.sort(x, dim=norm_dim, descending=descending, stable=True)
    ref_vals = ref_vals_full.narrow(norm_dim, 0, eff_k).contiguous()
    ref_idx = ref_idx_full.narrow(norm_dim, 0, eff_k).contiguous()

    raw_dt = _RAW_VIEW_DTYPES[dtype]
    if got_idx is not None:
        assert torch.equal(got_idx, ref_idx), f"idx mismatch: {got_idx} vs {ref_idx}"

    if got_vals is not None:
        got_contig = got_vals.contiguous()
        assert torch.equal(got_contig.view(raw_dt), ref_vals.view(raw_dt)), (
            f"bit-exact value mismatch for {dtype}: {got_contig} vs {ref_vals}"
        )
        if got_idx is not None:
            gathered = torch.gather(x, norm_dim, got_idx).contiguous()
            assert torch.equal(got_contig.view(raw_dt), gathered.view(raw_dt))

        if dtype is not AmdElementwiseDType.BOOL:
            tk_vals, _ = torch.topk(x, k=eff_k, dim=norm_dim, largest=descending, sorted=True)
            if dtype in {
                AmdElementwiseDType.FP32,
                AmdElementwiseDType.FP16,
                AmdElementwiseDType.BF16,
            }:
                assert torch.equal(torch.isnan(got_contig), torch.isnan(tk_vals))
                finite_mask = ~torch.isnan(got_contig)
                assert torch.equal(got_contig[finite_mask], tk_vals[finite_mask])
            else:
                assert torch.equal(got_contig, tk_vals)


@pytest.fixture(scope="module")
def _comgr() -> None:
    try:
        lint_hip_kernel(
            'extern "C" __attribute__((global)) void nop(unsigned int x) { (void)x; }',
            include_isa=False,
        )
    except Exception as error:  # noqa: BLE001 - skip only if COMGR is unavailable
        pytest.skip(f"COMGR cannot compile gfx1200 kernels here: {error}")


@pytest.mark.usefixtures("_comgr")
@pytest.mark.parametrize("dtype", list(AmdElementwiseDType))
def test_sort_kernel_lint_all_dtypes(dtype: AmdElementwiseDType) -> None:
    report = lint_hip_kernel(
        sort_kernel_source(dtype),
        kernel_name=f"sort_kernel[{dtype.name}]",
    )
    assert report.wave32 is True
    assert report.private_segment_bytes == 0
    assert report.enable_private_segment_sgpr == 0
    assert report.enable_dispatch_ptr == 0
    assert report.vgpr_spill_count == 0
    assert report.sgpr_spill_count == 0
    assert report.kernarg_bytes == AMD_SORT_KERNARG_SIZE <= DEFAULT_MAX_KERNARG_BYTES
    assert report.lds_bytes <= AMD_SORT_LDS_BYTES <= DEFAULT_MAX_LDS_BYTES
    assert report.image_bytes <= DEFAULT_MAX_IMAGE_BYTES
    assert "scratch_" not in report.isa_text
    assert "s_barrier" in report.isa_text
    assert "ds_" in report.isa_text

    cached = sort_kernel(dtype)
    assert len(cached.image) == report.image_bytes
    assert cached.kernarg_segment_size == AMD_SORT_KERNARG_SIZE
    assert cached.private_segment_size == 0
    assert cached.wave32 is True


def test_plan_sort_passes_and_spec_defaults() -> None:
    for small in (1, 2, 17, 511, 512):
        assert plan_sort_passes(small) == ()
    assert plan_sort_passes(513) == (512,)
    assert plan_sort_passes(1024) == (512,)
    assert plan_sort_passes(1025) == (512, 1024)
    assert plan_sort_passes(2050) == (512, 1024, 2048)
    assert plan_sort_passes(131_072) == (512, 1024, 2048, 4096, 8192, 16384, 32768, 65536)

    for bad_extent in (0, -1, 1 << 32):
        with pytest.raises(ValueError, match="sort_extent"):
            plan_sort_passes(bad_extent)
    bad_bool: int = True
    with pytest.raises(ValueError, match="sort_extent"):
        plan_sort_passes(bad_bool)

    src = AmdGenericOperand(_VA_SRC, AmdElementwiseDType.FP32, (2050,))
    out_v = AmdGenericOperand(_VA_OUT_VAL, AmdElementwiseDType.FP32, (10,))
    spec = AmdSortSpec(
        AmdSortOperation.SORT_SCATTER_OUT,
        (3,),
        src,
        sort_extent=2050,
        out_values=out_v,
        output_k=10,
        keys_src_va=_VA_KEYS_A,
    )
    assert spec.outer_elements == 3
    assert spec.tiles_per_slice == 5
    assert spec.scatter_tiles_per_slice == 1
    assert sort_launch(spec) == (3 * AMD_SORT_LOCAL_THREADS, AMD_SORT_LOCAL_THREADS)

    default_k_spec = AmdSortSpec(
        AmdSortOperation.SORT_LDS,
        (),
        AmdGenericOperand(_VA_SRC, AmdElementwiseDType.FP32, ()),
        sort_extent=17,
        out_indices=AmdGenericOperand(_VA_OUT_IDX, AmdElementwiseDType.INT64, ()),
    )
    assert default_k_spec.output_k == 17
    assert default_k_spec.outer_elements == 1
    assert sort_launch(default_k_spec) == (AMD_SORT_LOCAL_THREADS, AMD_SORT_LOCAL_THREADS)


def test_validate_sort_spec_rejects_invalid_configs_and_allows_in_place() -> None:
    src = AmdGenericOperand(_VA_SRC, AmdElementwiseDType.FP32, (8,))
    out_v = AmdGenericOperand(_VA_OUT_VAL, AmdElementwiseDType.FP32, (8,))
    out_i = AmdGenericOperand(_VA_OUT_IDX, AmdElementwiseDType.INT64, (8,))
    good = AmdSortSpec(
        AmdSortOperation.SORT_LDS,
        (4,),
        src,
        sort_extent=8,
        out_values=out_v,
        out_indices=out_i,
    )
    spans = validate_sort_spec(good)
    assert spans == ((_VA_OUT_VAL, 128), (_VA_OUT_IDX, 256), (_VA_SRC, 128))

    in_place = replace(good, out_values=src)
    assert validate_sort_spec(in_place) == ((_VA_SRC, 128), (_VA_OUT_IDX, 256), (_VA_SRC, 128))

    partial_overlap = replace(
        good, out_values=AmdGenericOperand(_VA_SRC + 16, AmdElementwiseDType.FP32, (8,))
    )
    with pytest.raises(ValueError, match="overlap"):
        validate_sort_spec(partial_overlap)

    with pytest.raises(ValueError, match="zero outer stride"):
        validate_sort_spec(
            replace(good, out_values=AmdGenericOperand(_VA_OUT_VAL, AmdElementwiseDType.FP32, (0,)))
        )
    with pytest.raises(ValueError, match="zero sort stride"):
        validate_sort_spec(replace(good, out_val_sort_stride=0))

    with pytest.raises(ValueError, match="out_values dtype"):
        validate_sort_spec(
            replace(good, out_values=AmdGenericOperand(_VA_OUT_VAL, AmdElementwiseDType.FP16, (8,)))
        )
    with pytest.raises(ValueError, match="INT64"):
        validate_sort_spec(
            replace(
                good, out_indices=AmdGenericOperand(_VA_OUT_IDX, AmdElementwiseDType.INT32, (8,))
            )
        )

    with pytest.raises(ValueError, match="SORT_LDS supports"):
        validate_sort_spec(replace(good, sort_extent=513, output_k=513))
    with pytest.raises(ValueError, match="output_k"):
        validate_sort_spec(replace(good, output_k=0))
    with pytest.raises(ValueError, match="output_k"):
        validate_sort_spec(replace(good, output_k=9))
    with pytest.raises(ValueError, match="at least one"):
        validate_sort_spec(replace(good, out_values=None, out_indices=None))

    bad_merge = AmdSortSpec(
        AmdSortOperation.SORT_MERGE_PASS,
        (2,),
        AmdGenericOperand(_VA_SRC, AmdElementwiseDType.FP32, (1024,)),
        sort_extent=1024,
        run_width=768,
        keys_src_va=_VA_KEYS_A,
        idx_src_va=_VA_IDX_A,
        keys_dst_va=_VA_KEYS_B,
        idx_dst_va=_VA_IDX_B,
    )
    with pytest.raises(ValueError, match="run_width"):
        validate_sort_spec(bad_merge)

    with pytest.raises(ValueError, match="overlap"):
        validate_sort_spec(replace(bad_merge, run_width=512, keys_dst_va=_VA_KEYS_A))


def test_coalesce_sort_spec_merges_outer_dims() -> None:
    spec = AmdSortSpec(
        AmdSortOperation.SORT_LDS,
        (2, 1, 4, 8),
        AmdGenericOperand(_VA_SRC, AmdElementwiseDType.FP32, (512, 512, 128, 16)),
        sort_extent=16,
        in_sort_stride=1,
        out_values=AmdGenericOperand(_VA_OUT_VAL, AmdElementwiseDType.FP32, (256, 256, 64, 8)),
        out_val_sort_stride=1,
        out_indices=AmdGenericOperand(_VA_OUT_IDX, AmdElementwiseDType.INT64, (256, 256, 64, 8)),
        out_idx_sort_stride=1,
        output_k=8,
    )
    merged = coalesce_sort_spec(spec)
    assert merged.sizes == (64,)
    assert merged.source.strides == (16,)
    assert merged.out_values is not None
    assert merged.out_values.strides == (8,)
    assert merged.out_indices is not None
    assert merged.out_indices.strides == (8,)

    transposed = replace(
        spec,
        source=AmdGenericOperand(_VA_SRC, AmdElementwiseDType.FP32, (16, 16, 128, 32)),
    )
    unmerged = coalesce_sort_spec(transposed)
    assert unmerged.sizes == (2, 4, 8)


@pytest.mark.parametrize(
    "dtype",
    [AmdElementwiseDType.FP32, AmdElementwiseDType.BF16, AmdElementwiseDType.FP16],
)
@pytest.mark.parametrize("descending", [False, True])
def test_exact_pytorch_total_order_special_floats(
    dtype: AmdElementwiseDType, *, descending: bool
) -> None:
    torch_dt = _TORCH_DTYPES[dtype]
    raw_dt = _RAW_VIEW_DTYPES[dtype]

    x = torch.tensor(
        [float("nan"), float("inf"), float("-inf"), -0.0, 0.0, 1.0, 1.0], dtype=torch_dt
    )
    got_vals, got_idx = _run_simulated_sort(x, dtype, descending=descending)
    assert got_vals is not None
    assert got_idx is not None
    expected_idx = [0, 1, 5, 6, 3, 4, 2] if descending else [2, 3, 4, 5, 6, 1, 0]
    assert got_idx.tolist() == expected_idx
    _assert_matches_torch_sort_and_topk(x, dtype, got_vals, got_idx, descending=descending)

    # Reverse signed zero order [+0.0, -0.0] + multiple custom NaN payloads & subnormals,
    # tiled past 512 elements to exercise multi-pass Merge-Path on identical edge cases.
    if dtype is AmdElementwiseDType.FP32:
        raw_specials = [
            0x00000000,  # +0.0
            0x80000000,  # -0.0
            0x7F800001,  # signaling-like NaN payload 1
            0xFFC00042,  # negative quiet NaN payload 0x42
            0x7FC00000,  # canonical quiet NaN
            0x7F800000,  # +Inf
            0xFF800000,  # -Inf
            0x00000001,  # +min subnormal
            0x80000001,  # -min subnormal
            0x80000000,  # second -0.0
            0x00000000,  # second +0.0
        ]
    elif dtype is AmdElementwiseDType.FP16:
        raw_specials = [
            0x0000,
            0x8000,
            0x7C01,
            0xFE2A,
            0x7E00,
            0x7C00,
            0xFC00,
            0x0001,
            0x8001,
            0x8000,
            0x0000,
        ]
    else:
        raw_specials = [
            0x0000,
            0x8000,
            0x7F81,
            0xFFC5,
            0x7FC0,
            0x7F80,
            0xFF80,
            0x0001,
            0x8001,
            0x8000,
            0x0000,
        ]

    repeated = (raw_specials * 50)[:550]
    x_multi = torch.tensor(repeated, dtype=raw_dt).view(torch_dt)
    mv, mi = _run_simulated_sort(x_multi, dtype, descending=descending)
    _assert_matches_torch_sort_and_topk(x_multi, dtype, mv, mi, descending=descending)


@pytest.mark.parametrize("dtype", list(AmdElementwiseDType))
@pytest.mark.parametrize("size", [1, 2, 17, 511, 512, 513, 1025, 2050])
@pytest.mark.parametrize("descending", [False, True])
def test_odd_sizes_all_dtypes_against_torch_sort(
    dtype: AmdElementwiseDType,
    size: int,
    *,
    descending: bool,
) -> None:
    gen = torch.Generator(device="cpu").manual_seed(10_000 + size * 31 + int(descending))
    torch_dt = _TORCH_DTYPES[dtype]

    if dtype in {
        AmdElementwiseDType.FP32,
        AmdElementwiseDType.FP16,
        AmdElementwiseDType.BF16,
    }:
        # Small discrete alphabet forces heavy duplicate runs + NaNs + signed zeros + infs.
        palette = torch.tensor(
            [
                float("nan"),
                float("-inf"),
                -3.5,
                -0.0,
                0.0,
                0.0,
                -0.0,
                1.25,
                1.25,
                float("inf"),
                float("nan"),
            ],
            dtype=torch_dt,
        )
        choices = torch.randint(0, len(palette), (size,), generator=gen)
        x = palette[choices]
    elif dtype is AmdElementwiseDType.INT64:
        palette = torch.tensor(
            [-(1 << 63), -100, -1, 0, 0, 1, 42, 42, (1 << 63) - 1], dtype=torch.int64
        )
        x = palette[torch.randint(0, len(palette), (size,), generator=gen)]
    elif dtype is AmdElementwiseDType.INT32:
        palette = torch.tensor([-(1 << 31), -17, 0, 0, 17, 17, (1 << 31) - 1], dtype=torch.int32)
        x = palette[torch.randint(0, len(palette), (size,), generator=gen)]
    elif dtype is AmdElementwiseDType.UINT8:
        x = torch.randint(0, 16, (size,), generator=gen, dtype=torch.uint8) * 17
    else:
        x = torch.randint(0, 2, (size,), generator=gen, dtype=torch.uint8).to(torch.bool)

    got_vals, got_idx = _run_simulated_sort(x, dtype, descending=descending)
    _assert_matches_torch_sort_and_topk(x, dtype, got_vals, got_idx, descending=descending)


@pytest.mark.parametrize("descending", [False, True])
def test_strided_outer_axes_in_place_argsort_and_topk(*, descending: bool) -> None:
    gen = torch.Generator(device="cpu").manual_seed(4242 + int(descending))

    base_3d = torch.randn((4, 19, 3), generator=gen, dtype=torch.float32)
    base_3d[0, 3, 1] = float("nan")
    base_3d[2, 7, 0] = -0.0
    base_3d[2, 11, 0] = 0.0
    transposed_3d = base_3d.permute(2, 0, 1)
    vals, idx = _run_simulated_sort(
        transposed_3d, AmdElementwiseDType.FP32, dim=2, descending=descending
    )
    _assert_matches_torch_sort_and_topk(
        transposed_3d, AmdElementwiseDType.FP32, vals, idx, dim=2, descending=descending
    )

    vals_mid, idx_mid = _run_simulated_sort(
        base_3d, AmdElementwiseDType.FP32, dim=1, descending=descending, output_k=7
    )
    _assert_matches_torch_sort_and_topk(
        base_3d,
        AmdElementwiseDType.FP32,
        vals_mid,
        idx_mid,
        dim=1,
        descending=descending,
        output_k=7,
    )

    big_2d = torch.randint(-20, 20, (525, 3), generator=gen, dtype=torch.int64)
    only_vals, only_idx = _run_simulated_sort(
        big_2d,
        AmdElementwiseDType.INT64,
        dim=0,
        descending=descending,
        want_values=False,
        want_indices=True,
    )
    assert only_vals is None
    assert only_idx is not None
    _assert_matches_torch_sort_and_topk(
        big_2d, AmdElementwiseDType.INT64, None, only_idx, dim=0, descending=descending
    )

    big_fp16 = torch.randn((2, 1030), generator=gen, dtype=torch.float16)
    big_fp16[0, 10] = float("nan")
    big_fp16[1, 999] = float("-inf")
    for k in (1, 11, 512, 515):
        tk_v, tk_i = _run_simulated_sort(
            big_fp16,
            AmdElementwiseDType.FP16,
            dim=1,
            descending=descending,
            output_k=k,
        )
        _assert_matches_torch_sort_and_topk(
            big_fp16,
            AmdElementwiseDType.FP16,
            tk_v,
            tk_i,
            dim=1,
            descending=descending,
            output_k=k,
        )

    for extent in (257, 1029):
        inp = torch.randn((2, extent), generator=gen, dtype=torch.bfloat16)
        ip_vals, ip_idx = _run_simulated_sort(
            inp.clone(),
            AmdElementwiseDType.BF16,
            dim=1,
            descending=descending,
            in_place=True,
        )
        _assert_matches_torch_sort_and_topk(
            inp, AmdElementwiseDType.BF16, ip_vals, ip_idx, dim=1, descending=descending
        )


@st.composite
def _lds_sort_cases(
    draw: st.DrawFn,
) -> tuple[torch.Tensor, AmdElementwiseDType, int, bool, int]:
    dtype = draw(st.sampled_from(list(AmdElementwiseDType)))
    rank = draw(st.integers(min_value=1, max_value=3))
    shape = [draw(st.integers(min_value=1, max_value=6)) for _ in range(rank)]
    dim = draw(st.integers(min_value=0, max_value=rank - 1))
    shape[dim] = draw(st.integers(min_value=1, max_value=40))
    descending = draw(st.booleans())
    output_k = draw(st.integers(min_value=1, max_value=shape[dim]))
    numel = math.prod(shape)

    torch_dt = _TORCH_DTYPES[dtype]
    if dtype in {
        AmdElementwiseDType.FP32,
        AmdElementwiseDType.FP16,
        AmdElementwiseDType.BF16,
    }:
        elems = draw(
            st.lists(
                st.sampled_from(
                    [
                        float("nan"),
                        float("-inf"),
                        float("inf"),
                        -0.0,
                        0.0,
                        -2.0,
                        -0.5,
                        0.5,
                        1.0,
                        3.25,
                    ]
                ),
                min_size=numel,
                max_size=numel,
            )
        )
        x = torch.tensor(elems, dtype=torch_dt).reshape(shape)
    elif dtype in {AmdElementwiseDType.INT64, AmdElementwiseDType.INT32}:
        limit = (1 << 63) - 1 if dtype is AmdElementwiseDType.INT64 else (1 << 31) - 1
        elems_i = draw(
            st.lists(
                st.sampled_from([-limit - 1, -5, -1, 0, 1, 5, limit]),
                min_size=numel,
                max_size=numel,
            )
        )
        x = torch.tensor(elems_i, dtype=torch_dt).reshape(shape)
    elif dtype is AmdElementwiseDType.UINT8:
        elems_u = draw(
            st.lists(st.integers(min_value=0, max_value=255), min_size=numel, max_size=numel)
        )
        x = torch.tensor(elems_u, dtype=torch.uint8).reshape(shape)
    else:
        elems_b = draw(st.lists(st.booleans(), min_size=numel, max_size=numel))
        x = torch.tensor(elems_b, dtype=torch.bool).reshape(shape)

    return x, dtype, dim, descending, output_k


@settings(max_examples=50, deadline=None)
@given(case=_lds_sort_cases())
def test_hypothesis_lds_sort_matches_torch(
    case: tuple[torch.Tensor, AmdElementwiseDType, int, bool, int],
) -> None:
    x, dtype, dim, descending, output_k = case
    got_vals, got_idx = _run_simulated_sort(
        x, dtype, dim=dim, descending=descending, output_k=output_k
    )
    _assert_matches_torch_sort_and_topk(
        x, dtype, got_vals, got_idx, dim=dim, descending=descending, output_k=output_k
    )


@settings(max_examples=12, deadline=None)
@given(
    dtype=st.sampled_from(list(AmdElementwiseDType)),
    extent=st.integers(min_value=513, max_value=1060),
    descending=st.booleans(),
    seed=st.integers(min_value=0, max_value=1_000_000),
)
def test_hypothesis_multipass_merge_path_matches_torch(
    dtype: AmdElementwiseDType,
    extent: int,
    *,
    descending: bool,
    seed: int,
) -> None:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    torch_dt = _TORCH_DTYPES[dtype]
    if dtype in {
        AmdElementwiseDType.FP32,
        AmdElementwiseDType.FP16,
        AmdElementwiseDType.BF16,
    }:
        palette = torch.tensor(
            [float("nan"), float("-inf"), -1.0, -0.0, 0.0, 1.0, 2.5, float("inf")],
            dtype=torch_dt,
        )
        x = palette[torch.randint(0, len(palette), (extent,), generator=gen)]
    elif dtype in {AmdElementwiseDType.INT64, AmdElementwiseDType.INT32}:
        x = torch.randint(-8, 9, (extent,), generator=gen, dtype=torch_dt)
    elif dtype is AmdElementwiseDType.UINT8:
        x = torch.randint(0, 12, (extent,), generator=gen, dtype=torch.uint8)
    else:
        x = torch.randint(0, 2, (extent,), generator=gen, dtype=torch.uint8).to(torch.bool)

    got_vals, got_idx = _run_simulated_sort(x, dtype, descending=descending)
    _assert_matches_torch_sort_and_topk(x, dtype, got_vals, got_idx, descending=descending)
