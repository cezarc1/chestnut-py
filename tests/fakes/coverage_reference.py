import math
import struct
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F  # noqa: N812 - PyTorch convention

from chestnut_runtime import (
    AMD_SCAN_TILE_ELEMENTS,
    AmdCompactOperation,
    AmdCompactSpec,
    AmdConvLayoutSpec,
    AmdElementwiseDType,
    AmdIm2ColAnySpec,
    AmdIm2ColOperation,
    AmdIm2ColSpec,
    AmdPool2dSpec,
    AmdScanOperation,
    AmdScanSpec,
    AmdScatterOperation,
    AmdScatterSpec,
    AmdSortOperation,
    AmdSortSpec,
)
from chestnut_runtime.amd_im2col import validate_im2col_spec
from chestnut_runtime.amd_scan import (
    coalesce_scan_spec,
    scan_compute_dtype,
    validate_compact_spec,
    validate_scan_spec,
)
from chestnut_runtime.amd_scatter import scatter_compute_dtype, validate_scatter_spec
from chestnut_runtime.amd_sort import coalesce_sort_spec, validate_sort_spec

if TYPE_CHECKING:
    from collections.abc import Callable

_TORCH_DTYPES = {
    AmdElementwiseDType.FP32: torch.float32,
    AmdElementwiseDType.FP16: torch.float16,
    AmdElementwiseDType.BF16: torch.bfloat16,
    AmdElementwiseDType.INT64: torch.int64,
    AmdElementwiseDType.INT32: torch.int32,
    AmdElementwiseDType.UINT8: torch.uint8,
    AmdElementwiseDType.BOOL: torch.bool,
}


def _coords(sizes: tuple[int, ...]) -> list[tuple[int, ...]]:
    if not sizes:
        return [()]
    total = math.prod(sizes)
    out: list[tuple[int, ...]] = []
    for linear in range(total):
        rem = linear
        c: list[int] = []
        for sz in reversed(sizes):
            c.append(rem % sz)
            rem //= sz
        out.append(tuple(reversed(c)))
    return out


def _offset(coord: tuple[int, ...], strides: tuple[int, ...]) -> int:
    return sum(c * s for c, s in zip(coord, strides, strict=True))


class CoverageReference:
    def __init__(
        self,
        load: "Callable[[int, int], bytes]",
        store: "Callable[[int, bytes], None]",
    ) -> None:
        self._load = load
        self._store = store

    def _read_scalar(self, va: int, dtype: AmdElementwiseDType, elem_offset: int) -> float | int:
        sz = dtype.element_size
        raw = self._load(va + elem_offset * sz, sz)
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
        self, va: int, dtype: AmdElementwiseDType, elem_offset: int, value: float
    ) -> None:
        sz = dtype.element_size
        if dtype is AmdElementwiseDType.FP32:
            raw = struct.pack("<f", float(value))
        elif dtype is AmdElementwiseDType.FP16:
            t = torch.tensor([float(value)], dtype=torch.float32).to(torch.float16)
            raw = bytes(t.view(torch.uint8).numpy().tobytes())
        elif dtype is AmdElementwiseDType.BF16:
            t = torch.tensor([float(value)], dtype=torch.float32).to(torch.bfloat16)
            raw = bytes(t.view(torch.uint8).numpy().tobytes())
        elif dtype is AmdElementwiseDType.INT64:
            u = int(value) & 0xFFFF_FFFF_FFFF_FFFF
            s = u - (1 << 64) if u >= (1 << 63) else u
            raw = struct.pack("<q", s)
        elif dtype is AmdElementwiseDType.INT32:
            u = int(value) & 0xFFFF_FFFF
            s = u - (1 << 32) if u >= (1 << 31) else u
            raw = struct.pack("<i", s)
        elif dtype is AmdElementwiseDType.UINT8:
            raw = struct.pack("<B", int(value) & 0xFF)
        else:
            raw = struct.pack(
                "<B", 0 if (isinstance(value, float) and math.isnan(value)) else int(value != 0)
            )
        self._store(va + elem_offset * sz, raw)

    def _read_tensor_4d(
        self,
        va: int,
        dtype: AmdElementwiseDType,
        sizes: tuple[int, int, int, int],
        strides: tuple[int, int, int, int] | None,
    ) -> torch.Tensor:
        tdt = _TORCH_DTYPES[dtype]
        if strides is None:
            elems = math.prod(sizes)
            raw = bytearray(self._load(va, elems * dtype.element_size))
            return torch.frombuffer(raw, dtype=tdt).reshape(sizes).clone()
        span = 1 + sum((s - 1) * st for s, st in zip(sizes, strides, strict=True))
        raw = bytearray(self._load(va, span * dtype.element_size))
        return torch.frombuffer(raw, dtype=tdt).as_strided(sizes, strides).clone()

    def _write_contiguous_tensor(self, va: int, tensor: torch.Tensor) -> None:
        contig = tensor.contiguous()
        self._store(va, bytes(contig.view(torch.uint8).numpy().tobytes()))

    def run_scan(self, spec: AmdScanSpec) -> None:  # noqa: C901, PLR0912, PLR0915
        validate_scan_spec(spec)
        if spec.operation in {AmdScanOperation.CUMSUM, AmdScanOperation.CUMPROD}:
            spec = coalesce_scan_spec(spec)
            validate_scan_spec(spec)
        op = spec.operation
        is_float = scan_compute_dtype(spec) is AmdElementwiseDType.FP32
        tile = AMD_SCAN_TILE_ELEMENTS
        num_tiles = spec.num_tiles

        for outer_idx, coord in enumerate(_coords(spec.sizes)):
            in_base = _offset(coord, spec.source.strides)
            out_base = _offset(coord, spec.output.strides)

            if op in {AmdScanOperation.CUMSUM, AmdScanOperation.CUMPROD}:
                acc: float | int = (
                    0.0
                    if (op is AmdScanOperation.CUMSUM and is_float)
                    else (0 if op is AmdScanOperation.CUMSUM else (1.0 if is_float else 1))
                )
                writes: list[tuple[int, float | int]] = []
                for pos in range(spec.scan_extent):
                    v = self._read_scalar(
                        spec.source.va, spec.source.dtype, in_base + pos * spec.in_scan_stride
                    )
                    if op is AmdScanOperation.CUMSUM:
                        acc = (
                            float(acc) + float(v)
                            if is_float
                            else ((int(acc) + int(v)) & 0xFFFF_FFFF_FFFF_FFFF)
                        )
                    else:
                        acc = (
                            float(acc) * float(v)
                            if is_float
                            else ((int(acc) * int(v)) & 0xFFFF_FFFF_FFFF_FFFF)
                        )
                    writes.append((out_base + pos * spec.out_scan_stride, acc))
                for dst, val in writes:
                    self._write_scalar(spec.output.va, spec.output.dtype, dst, val)
                continue

            if op in {AmdScanOperation.CUMSUM_PARTIAL, AmdScanOperation.CUMPROD_PARTIAL}:
                for t in range(num_tiles):
                    t_start = t * tile
                    t_end = min(spec.scan_extent, t_start + tile)
                    acc = (
                        0.0
                        if (op is AmdScanOperation.CUMSUM_PARTIAL and is_float)
                        else (
                            0 if op is AmdScanOperation.CUMSUM_PARTIAL else (1.0 if is_float else 1)
                        )
                    )
                    writes = []
                    for pos in range(t_start, t_end):
                        v = self._read_scalar(
                            spec.source.va, spec.source.dtype, in_base + pos * spec.in_scan_stride
                        )
                        if op is AmdScanOperation.CUMSUM_PARTIAL:
                            acc = float(acc) + float(v) if is_float else (int(acc) + int(v))
                        else:
                            acc = float(acc) * float(v) if is_float else (int(acc) * int(v))
                        writes.append((out_base + pos * spec.out_scan_stride, acc))
                    for dst, val in writes:
                        self._write_scalar(spec.output.va, spec.output.dtype, dst, val)
                    tt_idx = outer_idx * num_tiles + t
                    if op is AmdScanOperation.CUMSUM_PARTIAL and is_float:
                        s_f32 = float(struct.unpack("<f", struct.pack("<f", float(acc)))[0])
                        c_f32 = 0.0 if not math.isfinite(s_f32) else float(float(acc) - s_f32)
                        self._write_scalar(
                            spec.tile_totals_va, AmdElementwiseDType.FP32, tt_idx * 2, s_f32
                        )
                        self._write_scalar(
                            spec.tile_totals_va, AmdElementwiseDType.FP32, tt_idx * 2 + 1, c_f32
                        )
                    else:
                        dt_tt = AmdElementwiseDType.FP32 if is_float else AmdElementwiseDType.INT64
                        self._write_scalar(spec.tile_totals_va, dt_tt, tt_idx, acc)
                continue

            if op is AmdScanOperation.CUMSUM_PAIRS:
                for t in range(num_tiles):
                    t_start = t * tile
                    t_end = min(spec.scan_extent, t_start + tile)
                    acc_f = 0.0
                    pair_writes: list[tuple[int, float, float]] = []
                    for pos in range(t_start, t_end):
                        idx0 = in_base + pos * spec.in_scan_stride
                        s_in = float(
                            self._read_scalar(spec.source.va, AmdElementwiseDType.FP32, idx0)
                        )
                        c_in = float(
                            self._read_scalar(spec.source.va, AmdElementwiseDType.FP32, idx0 + 1)
                        )
                        acc_f += s_in + c_in
                        s_out = float(struct.unpack("<f", struct.pack("<f", acc_f))[0])
                        c_out = 0.0 if not math.isfinite(s_out) else float(acc_f - s_out)
                        pair_writes.append((out_base + pos * spec.out_scan_stride, s_out, c_out))
                    for dst, s_out, c_out in pair_writes:
                        self._write_scalar(spec.output.va, AmdElementwiseDType.FP32, dst, s_out)
                        self._write_scalar(spec.output.va, AmdElementwiseDType.FP32, dst + 1, c_out)
                    if spec.tile_totals_va != 0:
                        tt_idx = (outer_idx * num_tiles + t) * 2
                        s_tot = float(struct.unpack("<f", struct.pack("<f", acc_f))[0])
                        c_tot = 0.0 if not math.isfinite(s_tot) else float(acc_f - s_tot)
                        self._write_scalar(
                            spec.tile_totals_va, AmdElementwiseDType.FP32, tt_idx, s_tot
                        )
                        self._write_scalar(
                            spec.tile_totals_va, AmdElementwiseDType.FP32, tt_idx + 1, c_tot
                        )
                continue

            if op is AmdScanOperation.CUMSUM_PAIRS_PROPAGATE:
                for t in range(num_tiles):
                    prefix_f = 0.0
                    if t > 0:
                        tt_idx = (outer_idx * num_tiles + (t - 1)) * 2
                        ps = float(
                            self._read_scalar(spec.tile_totals_va, AmdElementwiseDType.FP32, tt_idx)
                        )
                        pc = float(
                            self._read_scalar(
                                spec.tile_totals_va, AmdElementwiseDType.FP32, tt_idx + 1
                            )
                        )
                        prefix_f = ps + pc
                    t_start = t * tile
                    t_end = min(spec.scan_extent, t_start + tile)
                    pair_writes = []
                    for pos in range(t_start, t_end):
                        idx0 = in_base + pos * spec.in_scan_stride
                        s_in = float(
                            self._read_scalar(spec.source.va, AmdElementwiseDType.FP32, idx0)
                        )
                        c_in = float(
                            self._read_scalar(spec.source.va, AmdElementwiseDType.FP32, idx0 + 1)
                        )
                        tot = prefix_f + s_in + c_in
                        s_out = float(struct.unpack("<f", struct.pack("<f", tot))[0])
                        c_out = 0.0 if not math.isfinite(s_out) else float(tot - s_out)
                        pair_writes.append((out_base + pos * spec.out_scan_stride, s_out, c_out))
                    for dst, s_out, c_out in pair_writes:
                        self._write_scalar(spec.output.va, AmdElementwiseDType.FP32, dst, s_out)
                        self._write_scalar(spec.output.va, AmdElementwiseDType.FP32, dst + 1, c_out)
                continue

            is_sum_prop = op is AmdScanOperation.CUMSUM_PROPAGATE
            for t in range(num_tiles):
                t_start = t * tile
                t_end = min(spec.scan_extent, t_start + tile)
                if t == 0:
                    pref: float | int = (
                        0.0
                        if (is_sum_prop and is_float)
                        else (0 if is_sum_prop else (1.0 if is_float else 1))
                    )
                elif is_sum_prop and is_float:
                    tt_idx = (outer_idx * num_tiles + (t - 1)) * 2
                    ps = float(
                        self._read_scalar(spec.tile_totals_va, AmdElementwiseDType.FP32, tt_idx)
                    )
                    pc = float(
                        self._read_scalar(spec.tile_totals_va, AmdElementwiseDType.FP32, tt_idx + 1)
                    )
                    pref = ps + pc
                else:
                    dt_tt = AmdElementwiseDType.FP32 if is_float else AmdElementwiseDType.INT64
                    pref = self._read_scalar(
                        spec.tile_totals_va, dt_tt, outer_idx * num_tiles + (t - 1)
                    )
                writes = []
                for pos in range(t_start, t_end):
                    v = self._read_scalar(
                        spec.source.va, spec.source.dtype, in_base + pos * spec.in_scan_stride
                    )
                    if is_sum_prop:
                        val = float(pref) + float(v) if is_float else (int(pref) + int(v))
                    else:
                        val = float(pref) * float(v) if is_float else (int(pref) * int(v))
                    writes.append((out_base + pos * spec.out_scan_stride, val))
                for dst, val in writes:
                    self._write_scalar(spec.output.va, spec.output.dtype, dst, val)

    def run_compact(self, spec: AmdCompactSpec) -> None:
        validate_compact_spec(spec)
        coords = _coords(spec.sizes)
        rank = len(spec.sizes)
        for idx, coord in enumerate(coords):
            cur_pref = int(self._read_scalar(spec.prefix_va, AmdElementwiseDType.INT64, idx))
            prev_pref = (
                0
                if idx == 0
                else int(self._read_scalar(spec.prefix_va, AmdElementwiseDType.INT64, idx - 1))
            )
            if spec.operation is AmdCompactOperation.COMPACT_VALUES:
                assert spec.mask is not None
                mv = self._read_scalar(
                    spec.mask.va, spec.mask.dtype, _offset(coord, spec.mask.strides)
                )
                selected = mv != 0
            else:
                sv = self._read_scalar(
                    spec.source.va, spec.source.dtype, _offset(coord, spec.source.strides)
                )
                selected = sv != 0
            if selected and cur_pref > prev_pref:
                row = cur_pref - 1
                if 0 <= row < spec.effective_max_rows:
                    if spec.operation is AmdCompactOperation.COMPACT_VALUES:
                        sv = self._read_scalar(
                            spec.source.va, spec.source.dtype, _offset(coord, spec.source.strides)
                        )
                        self._write_scalar(spec.out_va, spec.out_dtype, row, sv)
                    else:
                        for d in range(rank):
                            self._write_scalar(
                                spec.out_va, AmdElementwiseDType.INT64, row * rank + d, coord[d]
                            )

    def run_sort(self, spec: AmdSortSpec) -> None:  # noqa: C901, PLR0912
        validate_sort_spec(spec)
        if spec.operation is AmdSortOperation.SORT_LDS:
            spec = coalesce_sort_spec(spec)
            validate_sort_spec(spec)

        dt = spec.source.dtype
        op = spec.operation
        ext = spec.sort_extent

        def _sort_slice(
            vals: list[float | int], idxs: list[int]
        ) -> tuple[list[float | int], list[int]]:
            def key_fn(pos: int) -> tuple[int, float | int, int]:
                v = vals[pos]
                orig = idxs[pos]
                if isinstance(v, float) and math.isnan(v):
                    return (0 if spec.descending else 2, 0.0, orig)
                ordered: float | int = -v if spec.descending else v
                return (1, ordered, orig)

            order = sorted(range(len(vals)), key=key_fn)
            return [vals[p] for p in order], [idxs[p] for p in order]

        for outer_idx, coord in enumerate(_coords(spec.sizes)):
            src_base = _offset(coord, spec.source.strides)
            slice_off = outer_idx * ext
            if op is AmdSortOperation.SORT_LDS:
                vals = [
                    self._read_scalar(spec.source.va, dt, src_base + k * spec.in_sort_stride)
                    for k in range(ext)
                ]
                s_vals, s_idxs = _sort_slice(vals, list(range(ext)))
                if spec.out_values is not None:
                    vb = _offset(coord, spec.out_values.strides)
                    for k in range(spec.output_k):
                        self._write_scalar(
                            spec.out_values.va, dt, vb + k * spec.out_val_sort_stride, s_vals[k]
                        )
                if spec.out_indices is not None:
                    ib = _offset(coord, spec.out_indices.strides)
                    for k in range(spec.output_k):
                        self._write_scalar(
                            spec.out_indices.va,
                            AmdElementwiseDType.INT64,
                            ib + k * spec.out_idx_sort_stride,
                            s_idxs[k],
                        )
            elif op is AmdSortOperation.SORT_BLOCK_INIT:
                for start in range(0, ext, 512):
                    end = min(ext, start + 512)
                    vals = [
                        self._read_scalar(spec.source.va, dt, src_base + k * spec.in_sort_stride)
                        for k in range(start, end)
                    ]
                    s_vals, s_idxs = _sort_slice(vals, list(range(start, end)))
                    for j, (sv, si) in enumerate(zip(s_vals, s_idxs, strict=True)):
                        self._write_scalar(spec.keys_dst_va, dt, slice_off + start + j, sv)
                        self._write_scalar(
                            spec.idx_dst_va, AmdElementwiseDType.INT64, slice_off + start + j, si
                        )
            elif op is AmdSortOperation.SORT_MERGE_PASS:
                rw = spec.run_width
                for start in range(0, ext, 2 * rw):
                    end = min(ext, start + 2 * rw)
                    vals = [
                        self._read_scalar(spec.keys_src_va, dt, slice_off + k)
                        for k in range(start, end)
                    ]
                    idxs = [
                        int(
                            self._read_scalar(
                                spec.idx_src_va, AmdElementwiseDType.INT64, slice_off + k
                            )
                        )
                        for k in range(start, end)
                    ]
                    s_vals, s_idxs = _sort_slice(vals, idxs)
                    for j, (sv, si) in enumerate(zip(s_vals, s_idxs, strict=True)):
                        self._write_scalar(spec.keys_dst_va, dt, slice_off + start + j, sv)
                        self._write_scalar(
                            spec.idx_dst_va, AmdElementwiseDType.INT64, slice_off + start + j, si
                        )
            else:
                if spec.out_values is not None:
                    vb = _offset(coord, spec.out_values.strides)
                    for k in range(spec.output_k):
                        sv = self._read_scalar(spec.keys_src_va, dt, slice_off + k)
                        self._write_scalar(
                            spec.out_values.va, dt, vb + k * spec.out_val_sort_stride, sv
                        )
                if spec.out_indices is not None:
                    ib = _offset(coord, spec.out_indices.strides)
                    for k in range(spec.output_k):
                        si = int(
                            self._read_scalar(
                                spec.idx_src_va, AmdElementwiseDType.INT64, slice_off + k
                            )
                        )
                        self._write_scalar(
                            spec.out_indices.va,
                            AmdElementwiseDType.INT64,
                            ib + k * spec.out_idx_sort_stride,
                            si,
                        )

    def run_scatter(self, spec: AmdScatterSpec) -> None:  # noqa: C901, PLR0912, PLR0915
        validate_scatter_spec(spec)
        if spec.index_elements == 0 or spec.dim_size == 0:
            return
        dt = spec.output.dtype
        is_float = scatter_compute_dtype(dt) is AmdElementwiseDType.FP32
        outer_dims = [d for d in range(spec.rank) if d != spec.dim]
        outer_sizes = tuple(spec.idx_sizes[d] for d in outer_dims)
        out_outer_st = tuple(spec.output.strides[d] for d in outer_dims)
        idx_outer_st = tuple(spec.index.strides[d] for d in outer_dims)
        src_outer_st = tuple(spec.src.strides[d] for d in outer_dims)

        for ocoord in _coords(outer_sizes):
            ob = _offset(ocoord, out_outer_st)
            ib = _offset(ocoord, idx_outer_st)
            sb = _offset(ocoord, src_outer_st)
            if spec.operation is AmdScatterOperation.SCATTER_SRC:
                for k in range(spec.idx_dim_size):
                    idx = int(
                        self._read_scalar(
                            spec.index.va,
                            AmdElementwiseDType.INT64,
                            ib + k * spec.index.strides[spec.dim],
                        )
                    )
                    if 0 <= idx < spec.dim_size:
                        sv = self._read_scalar(spec.src.va, dt, sb + k * spec.src.strides[spec.dim])
                        self._write_scalar(
                            spec.output.va, dt, ob + idx * spec.output.strides[spec.dim], sv
                        )
                    elif spec.error_va != 0:
                        self._store(spec.error_va, struct.pack("<I", 1))
                continue

            acc: dict[int, float | int] = {}
            cnt: dict[int, int] = {}

            def _combine(a: float, b: float) -> float:
                op = spec.operation
                if op is AmdScatterOperation.REDUCE_PROD:
                    return (
                        float(a) * float(b)
                        if is_float
                        else ((int(a) * int(b)) & 0xFFFF_FFFF_FFFF_FFFF)
                    )
                if op is AmdScatterOperation.REDUCE_AMAX:
                    if is_float and (math.isnan(float(a)) or math.isnan(float(b))):
                        return math.nan
                    return max(a, b)
                if op is AmdScatterOperation.REDUCE_AMIN:
                    if is_float and (math.isnan(float(a)) or math.isnan(float(b))):
                        return math.nan
                    return min(a, b)
                return float(a) + float(b) if is_float else (int(a) + int(b))

            for k in range(spec.idx_dim_size):
                idx = int(
                    self._read_scalar(
                        spec.index.va,
                        AmdElementwiseDType.INT64,
                        ib + k * spec.index.strides[spec.dim],
                    )
                )
                if 0 <= idx < spec.dim_size:
                    sv = self._read_scalar(spec.src.va, dt, sb + k * spec.src.strides[spec.dim])
                    v: float | int = float(sv) if is_float else int(sv)
                    if idx not in cnt:
                        acc[idx] = v
                        cnt[idx] = 1
                    else:
                        acc[idx] = _combine(acc[idx], v)
                        cnt[idx] += 1
                elif spec.error_va != 0:
                    self._store(spec.error_va, struct.pack("<I", 1))

            for d, c_val in cnt.items():
                out_pos = ob + d * spec.output.strides[spec.dim]
                cur = acc[d]
                if spec.include_self:
                    self_v = self._read_scalar(spec.output.va, dt, out_pos)
                    cur = _combine(float(self_v) if is_float else int(self_v), cur)
                if spec.operation is AmdScatterOperation.REDUCE_MEAN:
                    denom = c_val + (1 if spec.include_self else 0)
                    if is_float:
                        cur = float(cur) / float(denom)
                    else:
                        iv = int(cur)
                        if dt is AmdElementwiseDType.INT32:
                            u32 = iv & 0xFFFF_FFFF
                            iv = u32 - (1 << 32) if u32 >= (1 << 31) else u32
                        else:
                            u64 = iv & 0xFFFF_FFFF_FFFF_FFFF
                            iv = u64 - (1 << 64) if u64 >= (1 << 63) else u64
                        cur = iv // denom if iv >= 0 else -((-iv + denom - 1) // denom)
                self._write_scalar(spec.output.va, dt, out_pos, cur)

    def run_im2col(self, spec: AmdIm2ColAnySpec) -> None:  # noqa: C901, PLR0912, PLR0915
        validate_im2col_spec(spec)
        if isinstance(spec, AmdIm2ColSpec):
            tdt = _TORCH_DTYPES[spec.dtype]
            out_h, out_w = spec.output_spatial
            c_per_g = spec.channels // spec.groups
            if spec.operation is AmdIm2ColOperation.IM2COL:
                x = self._read_tensor_4d(
                    spec.in_va,
                    spec.dtype,
                    (spec.batch, spec.channels, spec.in_h, spec.in_w),
                    spec.in_strides,
                )
                unf = F.unfold(
                    x.float(),
                    kernel_size=(spec.kernel_h, spec.kernel_w),
                    dilation=(spec.dilation_h, spec.dilation_w),
                    padding=(spec.pad_h, spec.pad_w),
                    stride=(spec.stride_h, spec.stride_w),
                ).to(tdt)
                k_col = c_per_g * spec.kernel_h * spec.kernel_w
                # unf is (N, G * K_col, H_out * W_out) -> (G, K_col, N * H_out * W_out)
                col = (
                    unf.reshape(spec.batch, spec.groups, k_col, out_h * out_w)
                    .permute(1, 2, 0, 3)
                    .reshape(spec.groups, k_col, spec.batch * out_h * out_w)
                )
                self._write_contiguous_tensor(spec.out_va, col)
            else:
                k_col = c_per_g * spec.kernel_h * spec.kernel_w
                l_sp = spec.batch * out_h * out_w
                raw = bytearray(self._load(spec.in_va, spec.col_elements * spec.dtype.element_size))
                col = torch.frombuffer(raw, dtype=tdt).reshape(spec.groups, k_col, l_sp).clone()
                unf = (
                    col.reshape(spec.groups, k_col, spec.batch, out_h * out_w)
                    .permute(2, 0, 1, 3)
                    .reshape(spec.batch, spec.groups * k_col, out_h * out_w)
                )
                folded = F.fold(
                    unf.float(),
                    output_size=(spec.in_h, spec.in_w),
                    kernel_size=(spec.kernel_h, spec.kernel_w),
                    dilation=(spec.dilation_h, spec.dilation_w),
                    padding=(spec.pad_h, spec.pad_w),
                    stride=(spec.stride_h, spec.stride_w),
                ).to(tdt)
                self._write_contiguous_tensor(spec.out_va, folded)
            return

        if isinstance(spec, AmdConvLayoutSpec):
            tdt = _TORCH_DTYPES[spec.dtype]
            c_per_g = spec.channels // spec.groups
            if spec.operation is AmdIm2ColOperation.GCNL_TO_NCHW:
                in_tdt = _TORCH_DTYPES[spec.effective_in_dtype]
                l_sp = spec.batch * spec.out_h * spec.out_w
                raw = bytearray(
                    self._load(
                        spec.in_va, spec.output_elements * spec.effective_in_dtype.element_size
                    )
                )
                gcnl = (
                    torch.frombuffer(raw, dtype=in_tdt).reshape(spec.groups, c_per_g, l_sp).clone()
                )
                nchw = (
                    gcnl.reshape(spec.groups, c_per_g, spec.batch, spec.out_h, spec.out_w)
                    .permute(2, 0, 1, 3, 4)
                    .reshape(spec.batch, spec.channels, spec.out_h, spec.out_w)
                )
                if spec.bias_va != 0:
                    bias_span = 1 + (spec.channels - 1) * spec.bias_stride
                    b_raw = bytearray(self._load(spec.bias_va, bias_span * spec.dtype.element_size))
                    bias = (
                        torch.frombuffer(b_raw, dtype=tdt)
                        .as_strided((spec.channels,), (spec.bias_stride,))
                        .clone()
                    )
                    nchw = (nchw.float() + bias.float().reshape(1, spec.channels, 1, 1)).to(tdt)
                else:
                    nchw = nchw.to(tdt)
                self._write_contiguous_tensor(spec.out_va, nchw)
            else:
                x = self._read_tensor_4d(
                    spec.in_va,
                    spec.dtype,
                    (spec.batch, spec.channels, spec.out_h, spec.out_w),
                    spec.in_strides,
                )
                gcnl = (
                    x.reshape(spec.batch, spec.groups, c_per_g, spec.out_h * spec.out_w)
                    .permute(1, 2, 0, 3)
                    .reshape(spec.groups, c_per_g, spec.batch * spec.out_h * spec.out_w)
                )
                self._write_contiguous_tensor(spec.out_va, gcnl)
            return

        assert isinstance(spec, AmdPool2dSpec)
        tdt = _TORCH_DTYPES[spec.dtype]
        div_ov = None if spec.divisor_override == 0 else spec.divisor_override
        if spec.operation is AmdIm2ColOperation.AVG_POOL2D_FORWARD:
            x = self._read_tensor_4d(
                spec.in_va,
                spec.dtype,
                (spec.batch, spec.channels, spec.in_h, spec.in_w),
                spec.in_strides,
            ).float()
            out = torch.zeros(
                (spec.batch, spec.channels, spec.out_h, spec.out_w), dtype=torch.float32
            )
            for oh in range(spec.out_h):
                h0 = oh * spec.stride_h - spec.pad_h
                h1 = min(h0 + spec.kernel_h, spec.in_h + spec.pad_h)
                ch0, ch1 = max(h0, 0), min(h1, spec.in_h)
                for ow in range(spec.out_w):
                    w0 = ow * spec.stride_w - spec.pad_w
                    w1 = min(w0 + spec.kernel_w, spec.in_w + spec.pad_w)
                    cw0, cw1 = max(w0, 0), min(w1, spec.in_w)
                    denom = (
                        div_ov
                        if div_ov is not None
                        else (
                            (h1 - h0) * (w1 - w0)
                            if spec.count_include_pad
                            else (ch1 - ch0) * (cw1 - cw0)
                        )
                    )
                    if ch1 > ch0 and cw1 > cw0 and denom != 0:
                        out[:, :, oh, ow] = x[:, :, ch0:ch1, cw0:cw1].sum(dim=(2, 3)) / float(denom)
            self._write_contiguous_tensor(spec.out_va, out.to(tdt))
        elif spec.operation is AmdIm2ColOperation.AVG_POOL2D_BACKWARD:
            go = self._read_tensor_4d(
                spec.in_va,
                spec.dtype,
                (spec.batch, spec.channels, spec.out_h, spec.out_w),
                spec.in_strides,
            ).float()
            gi = torch.zeros((spec.batch, spec.channels, spec.in_h, spec.in_w), dtype=torch.float32)
            for oh in range(spec.out_h):
                h0 = oh * spec.stride_h - spec.pad_h
                h1 = min(h0 + spec.kernel_h, spec.in_h + spec.pad_h)
                ch0, ch1 = max(h0, 0), min(h1, spec.in_h)
                for ow in range(spec.out_w):
                    w0 = ow * spec.stride_w - spec.pad_w
                    w1 = min(w0 + spec.kernel_w, spec.in_w + spec.pad_w)
                    cw0, cw1 = max(w0, 0), min(w1, spec.in_w)
                    denom = (
                        div_ov
                        if div_ov is not None
                        else (
                            (h1 - h0) * (w1 - w0)
                            if spec.count_include_pad
                            else (ch1 - ch0) * (cw1 - cw0)
                        )
                    )
                    if ch1 > ch0 and cw1 > cw0 and denom != 0:
                        gi[:, :, ch0:ch1, cw0:cw1] += go[:, :, oh : oh + 1, ow : ow + 1] / float(
                            denom
                        )
            self._write_contiguous_tensor(spec.out_va, gi.to(tdt))
        elif spec.operation is AmdIm2ColOperation.ADAPTIVE_AVG_POOL2D_FORWARD:
            x = self._read_tensor_4d(
                spec.in_va,
                spec.dtype,
                (spec.batch, spec.channels, spec.in_h, spec.in_w),
                spec.in_strides,
            )
            out = F.adaptive_avg_pool2d(x.float(), (spec.out_h, spec.out_w)).to(tdt)
            self._write_contiguous_tensor(spec.out_va, out)
        else:
            go = self._read_tensor_4d(
                spec.in_va,
                spec.dtype,
                (spec.batch, spec.channels, spec.out_h, spec.out_w),
                spec.in_strides,
            ).float()
            gi = torch.zeros((spec.batch, spec.channels, spec.in_h, spec.in_w), dtype=torch.float32)
            for oh in range(spec.out_h):
                ih0 = (oh * spec.in_h) // spec.out_h
                ih1 = ((oh + 1) * spec.in_h + spec.out_h - 1) // spec.out_h
                for ow in range(spec.out_w):
                    iw0 = (ow * spec.in_w) // spec.out_w
                    iw1 = ((ow + 1) * spec.in_w + spec.out_w - 1) // spec.out_w
                    area = (ih1 - ih0) * (iw1 - iw0)
                    if area > 0:
                        gi[:, :, ih0:ih1, iw0:iw1] += go[:, :, oh : oh + 1, ow : ow + 1] / float(
                            area
                        )
            self._write_contiguous_tensor(spec.out_va, gi.to(tdt))
