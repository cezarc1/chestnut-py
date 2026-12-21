import argparse
import dataclasses
import io
import json
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from chestnut_py import register_device
from chestnut_runtime import MemoryContext

if TYPE_CHECKING:
    from chestnut_runtime.stream_stats import StreamCounters

_ROOT = Path(__file__).resolve().parents[1]
_BASE_LAYERS = 18
_BASE_VOCAB = 65536
_HIDDEN = 1024
_ATTN_OUT = 768
_KV_OUT = 256
_MLP_INTERMEDIATE = 6656

_COMGR_SUBPROCESS_CODE = """\
import time
from chestnut_runtime.amd_generic import (
    AmdGenericOperand,
    AmdGenericOperation,
    AmdGenericSpec,
    generic_kernel,
    generic_signature,
)
from chestnut_runtime.amd_matmul import fp32_matmul_kernel, wmma_matmul_kernel
from chestnut_runtime.amd_reduce import (
    AmdReduceOperation,
    AmdReduceSpec,
    reduce_kernel,
    reduce_signature,
)
from chestnut_runtime.amd_scan import AmdScanOperation, AmdScanSpec, scan_kernel, scan_signature
from chestnut_runtime.amd_sort import sort_kernel
from chestnut_runtime.amd_vector import AmdElementwiseDType

BF16 = AmdElementwiseDType.BF16
FP32 = AmdElementwiseDType.FP32
I64 = AmdElementwiseDType.INT64
BOOL = AmdElementwiseDType.BOOL

def _gen(op, out_dt, *in_dts):
    out = AmdGenericOperand(0x1000, out_dt, (1,))
    ins = tuple(AmdGenericOperand(0x2000 + i * 0x1000, dt, (1,)) for i, dt in enumerate(in_dts))
    spec = AmdGenericSpec(op, (64,), out, ins, (1.0, 0.0), (0, 0, 0, -1))
    return generic_signature(spec)

t0 = time.perf_counter()
kernels = [
    fp32_matmul_kernel(),
    wmma_matmul_kernel(BF16),
    wmma_matmul_kernel(BF16, out_dtype=FP32),
    wmma_matmul_kernel(AmdElementwiseDType.FP16),
]
for sig in (
    _gen(AmdGenericOperation.COPY, BF16, FP32),
    _gen(AmdGenericOperation.COPY, FP32, BF16),
    _gen(AmdGenericOperation.COPY, FP32, I64),
    _gen(AmdGenericOperation.ADD, FP32, FP32, FP32),
    _gen(AmdGenericOperation.ADD, BF16, BF16, BF16),
    _gen(AmdGenericOperation.ADD, I64, I64, I64),
    _gen(AmdGenericOperation.ADD, BF16, BF16, FP32),
    _gen(AmdGenericOperation.COPY, I64, AmdElementwiseDType.INT32),
    _gen(AmdGenericOperation.COPY, BF16, BOOL),
    _gen(AmdGenericOperation.EQ, BOOL, I64, I64),
):
    kernels.append(generic_kernel(sig))
for r_op, dt in (
    (AmdReduceOperation.SUM, BF16),
    (AmdReduceOperation.AMAX, FP32),
):
    r_spec = AmdReduceSpec(
        r_op,
        (16,),
        AmdGenericOperand(0x1000, dt, (1,)),
        AmdGenericOperand(0x2000, dt, (64,)),
        64,
        1,
    )
    kernels.append(reduce_kernel(reduce_signature(r_spec)))
s_spec = AmdScanSpec(
    AmdScanOperation.CUMSUM,
    (1,),
    AmdGenericOperand(0x1000, I64, (64,)),
    AmdGenericOperand(0x2000, I64, (64,)),
    64,
    1,
    1,
)
kernels.append(scan_kernel(scan_signature(s_spec)))
kernels.append(sort_kernel(FP32))
distinct = len({id(k) for k in kernels})
assert distinct == 18, f"expected 18 distinct kernels, got {distinct}"
elapsed = time.perf_counter() - t0
print(f"{elapsed:.6f}")
"""


def _build_cpu_checkpoint(scale: float) -> dict[str, torch.Tensor]:
    if scale <= 0:
        msg = f"scale must be positive, got {scale}"
        raise ValueError(msg)
    layers = max(1, round(_BASE_LAYERS * scale))
    vocab = max(256, round(_BASE_VOCAB * min(1.0, scale))) if scale < 1.0 else _BASE_VOCAB
    gen = torch.Generator(device="cpu").manual_seed(1337)
    ckpt: dict[str, torch.Tensor] = {
        "embed_tokens.weight": torch.randn((vocab, _HIDDEN), dtype=torch.bfloat16, generator=gen),
    }
    for layer in range(layers):
        prefix = f"layers.{layer}"
        ckpt[f"{prefix}.input_layernorm.weight"] = torch.randn(
            (_HIDDEN,), dtype=torch.float32, generator=gen
        )
        ckpt[f"{prefix}.self_attn.q_proj.weight"] = torch.randn(
            (_ATTN_OUT, _HIDDEN), dtype=torch.bfloat16, generator=gen
        )
        ckpt[f"{prefix}.self_attn.k_proj.weight"] = torch.randn(
            (_KV_OUT, _HIDDEN), dtype=torch.bfloat16, generator=gen
        )
        ckpt[f"{prefix}.self_attn.v_proj.weight"] = torch.randn(
            (_KV_OUT, _HIDDEN), dtype=torch.bfloat16, generator=gen
        )
        ckpt[f"{prefix}.self_attn.o_proj.weight"] = torch.randn(
            (_HIDDEN, _ATTN_OUT), dtype=torch.bfloat16, generator=gen
        )
        ckpt[f"{prefix}.post_attention_layernorm.weight"] = torch.randn(
            (_HIDDEN,), dtype=torch.float32, generator=gen
        )
        ckpt[f"{prefix}.mlp.gate_proj.weight"] = torch.randn(
            (_MLP_INTERMEDIATE, _HIDDEN), dtype=torch.bfloat16, generator=gen
        )
        ckpt[f"{prefix}.mlp.up_proj.weight"] = torch.randn(
            (_MLP_INTERMEDIATE, _HIDDEN), dtype=torch.bfloat16, generator=gen
        )
        ckpt[f"{prefix}.mlp.down_proj.weight"] = torch.randn(
            (_HIDDEN, _MLP_INTERMEDIATE), dtype=torch.bfloat16, generator=gen
        )
    ckpt["norm.weight"] = torch.randn((_HIDDEN,), dtype=torch.float32, generator=gen)
    ckpt["lm_head.weight"] = torch.randn((vocab, _HIDDEN), dtype=torch.bfloat16, generator=gen)
    return ckpt


@dataclass(frozen=True, slots=True)
class _PhaseSummary:
    bytes: int
    mib: float
    wall_s: float
    mb_per_s: float
    mib_per_s: float
    counters: dict[str, object]


@dataclass(frozen=True, slots=True)
class _ComgrSummary:
    kernel_count: int
    cold_s: float
    warm_s: float
    speedup: float
    cached_files: int


def _phase_summary(nbytes: int, wall_s: float, delta: "StreamCounters") -> _PhaseSummary:
    return _PhaseSummary(
        bytes=nbytes,
        mib=nbytes / (1 << 20),
        wall_s=wall_s,
        mb_per_s=(nbytes / 1e6) / wall_s if wall_s > 0 else 0.0,
        mib_per_s=(nbytes / (1 << 20)) / wall_s if wall_s > 0 else 0.0,
        counters=dataclasses.asdict(delta),
    )


def _benchmark_comgr_subprocesses() -> _ComgrSummary:
    with tempfile.TemporaryDirectory(prefix="chestnut_comgr_bench_") as cache_dir:
        env = dict(os.environ)
        env["CHESTNUT_KERNEL_CACHE"] = "1"
        env["CHESTNUT_KERNEL_CACHE_DIR"] = str(Path(cache_dir) / "chestnut")
        env["AMD_COMGR_CACHE_DIR"] = str(Path(cache_dir) / "amd_comgr")
        cold_out = subprocess.run(  # noqa: S603
            [sys.executable, "-c", _COMGR_SUBPROCESS_CODE],
            check=True,
            capture_output=True,
            text=True,
            env=env,
        )
        warm_out = subprocess.run(  # noqa: S603
            [sys.executable, "-c", _COMGR_SUBPROCESS_CODE],
            check=True,
            capture_output=True,
            text=True,
            env=env,
        )
        chestnut_cache = Path(cache_dir) / "chestnut"
        cached_files = (
            sum(1 for p in chestnut_cache.rglob("*") if p.is_file())
            if chestnut_cache.exists()
            else 0
        )
    cold_s = float(cold_out.stdout.strip().splitlines()[-1])
    warm_s = float(warm_out.stdout.strip().splitlines()[-1])
    return _ComgrSummary(
        kernel_count=18,
        cold_s=cold_s,
        warm_s=warm_s,
        speedup=cold_s / warm_s if warm_s > 0 else 0.0,
        cached_files=cached_files,
    )


def _run_device_phases(
    cpu_ckpt: dict[str, torch.Tensor],
    *,
    total_bytes: int,
    full_reload: bool,
    timeout: float,
    high_performance: bool,
) -> dict[str, object]:
    open_t0 = time.perf_counter()
    with MemoryContext.open(timeout=timeout, high_performance=high_performance) as context:
        open_s = time.perf_counter() - open_t0
        clocks = {entry.clock.value: entry.megahertz for entry in context.clock_frequencies}
        telemetry_before = context.read_telemetry().to_dict()
        register_device(context)

        before_load = context.stream_counters()
        t0 = time.perf_counter()
        dev_ckpt = {name: tensor.to("chestnut") for name, tensor in cpu_ckpt.items()}
        context.synchronize()
        load_s = time.perf_counter() - t0
        load_delta = context.stream_counters().diff(before_load)
        cold_load = _phase_summary(total_bytes, load_s, load_delta)
        print(
            f"cold load (alloc + H2D): {load_s:.3f} s "
            f"({cold_load.mb_per_s:.2f} MB/s, {cold_load.mib_per_s:.2f} MiB/s) "
            f"usb w/r {load_delta.usb_writes}/{load_delta.usb_reads} "
            f"in {load_delta.usb_write_seconds:.3f}/{load_delta.usb_read_seconds:.3f} s"
        )

        reload_items = (
            list(cpu_ckpt.items())
            if full_reload
            else [("lm_head.weight", cpu_ckpt["lm_head.weight"])]
        )
        reload_bytes = sum(t.numel() * t.element_size() for _, t in reload_items)
        before_reload = context.stream_counters()
        t0 = time.perf_counter()
        for name, tensor in reload_items:
            dev_ckpt[name].copy_(tensor)
        context.synchronize()
        reload_s = time.perf_counter() - t0
        reload_delta = context.stream_counters().diff(before_reload)
        pure_h2d = _phase_summary(reload_bytes, reload_s, reload_delta)
        print(
            f"pre-mapped H2D ({reload_bytes / (1 << 20):.2f} MiB): {reload_s:.3f} s "
            f"({pure_h2d.mb_per_s:.2f} MB/s, {pure_h2d.mib_per_s:.2f} MiB/s) "
            f"usb w/r {reload_delta.usb_writes}/{reload_delta.usb_reads} "
            f"in {reload_delta.usb_write_seconds:.3f}/{reload_delta.usb_read_seconds:.3f} s"
        )

        before_d2h = context.stream_counters()
        t0 = time.perf_counter()
        extracted = {name: tensor.cpu() for name, tensor in dev_ckpt.items()}
        context.synchronize()
        d2h_s = time.perf_counter() - t0
        d2h_delta = context.stream_counters().diff(before_d2h)
        d2h = _phase_summary(total_bytes, d2h_s, d2h_delta)

        save_buf = io.BytesIO()
        t_save = time.perf_counter()
        torch.save(extracted, save_buf)
        save_s = time.perf_counter() - t_save
        extract_total = _phase_summary(total_bytes, d2h_s + save_s, d2h_delta)
        print(
            f"extract D2H: {d2h_s:.3f} s ({d2h.mb_per_s:.2f} MB/s, "
            f"{d2h.mib_per_s:.2f} MiB/s) + torch.save {save_s:.3f} s "
            f"= {d2h_s + save_s:.3f} s ({save_buf.tell():,} B) "
            f"usb w/r {d2h_delta.usb_writes}/{d2h_delta.usb_reads} "
            f"in {d2h_delta.usb_write_seconds:.3f}/{d2h_delta.usb_read_seconds:.3f} s"
        )

        for name, expected in cpu_ckpt.items():
            if not torch.equal(extracted[name], expected):
                msg = f"checkpoint round-trip mismatch on {name}"
                raise AssertionError(msg)

        telemetry_after = context.read_telemetry().to_dict()
        del dev_ckpt, extracted

    return {
        "context_open_s": open_s,
        "clocks": clocks,
        "telemetry_before": telemetry_before,
        "telemetry_after": telemetry_after,
        "cold_load_h2d": dataclasses.asdict(cold_load),
        "premapped_h2d": dataclasses.asdict(pure_h2d),
        "extract_d2h": dataclasses.asdict(d2h),
        "extract_d2h_plus_save": dataclasses.asdict(extract_total),
        "torch_save_s": save_s,
        "torch_save_bytes": save_buf.tell(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Benchmark multi-tensor LLM checkpoint load/extract and COMGR cold/warm cache."
    )
    parser.add_argument("--label", required=True)
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--full-reload", action="store_true")
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--no-pin", action="store_true")
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    comgr = _benchmark_comgr_subprocesses()
    print(
        f"comgr (18 kernels): cold {comgr.cold_s * 1e3:.1f} ms -> "
        f"warm {comgr.warm_s * 1e3:.2f} ms ({comgr.speedup:.1f}x, "
        f"files={comgr.cached_files})"
    )

    cpu_ckpt = _build_cpu_checkpoint(args.scale)
    total_bytes = sum(t.numel() * t.element_size() for t in cpu_ckpt.values())
    print(
        f"checkpoint: {len(cpu_ckpt)} tensors, {total_bytes:,} B "
        f"({total_bytes / (1 << 20):.2f} MiB / {total_bytes / (1 << 30):.4f} GiB)"
    )

    device_metrics = _run_device_phases(
        cpu_ckpt,
        total_bytes=total_bytes,
        full_reload=args.full_reload,
        timeout=args.timeout,
        high_performance=not args.no_pin,
    )
    record = {
        "label": args.label,
        "scale": args.scale,
        "full_reload": args.full_reload,
        "tensor_count": len(cpu_ckpt),
        "total_bytes": total_bytes,
        "torch": torch.__version__,
        "comgr": dataclasses.asdict(comgr),
        **device_metrics,
    }
    output = (
        args.json_out if args.json_out is not None else _ROOT / f"artifacts/v0.1/{args.label}.json"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(record, indent=2, default=str) + "\n")
    print(f"wrote {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
