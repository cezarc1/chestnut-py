import contextlib
import gc
import os
import struct
import subprocess
import sys
import traceback
from typing import TYPE_CHECKING

import pytest
import torch

from chestnut_py import register_device
from chestnut_runtime import (
    AmdCustomLaunchSpec,
    MemoryContext,
    audit_kernel_image,
    compile_hip_strict,
    lint_hip_kernel,
    load_hsaco,
)

if TYPE_CHECKING:
    from collections.abc import Callable

_CUSTOM_AXPY_INPLACE_HIP = """
extern "C" __attribute__((global, amdgpu_flat_work_group_size(256, 256)))
void custom_axpy_inplace(
    __attribute__((address_space(1))) float* __restrict__ y,
    const __attribute__((address_space(1))) float* __restrict__ x,
    float alpha,
    unsigned int n
) {
    unsigned int idx = __builtin_amdgcn_workgroup_id_x() * 256u + __builtin_amdgcn_workitem_id_x();
    if (idx < n) {
        y[idx] = y[idx] + alpha * x[idx];
    }
}
"""

_TILE_EXCHANGE_3D_512_HIP = """
extern "C" __attribute__((global, amdgpu_flat_work_group_size(512, 512)))
void tile_exchange_3d_512(
    __attribute__((address_space(1))) float* __restrict__ out,
    const __attribute__((address_space(1))) float* __restrict__ inp,
    float scale
) {
    __attribute__((shared, aligned(16))) float tile[512];
    const unsigned int lx = __builtin_amdgcn_workitem_id_x();
    const unsigned int ly = __builtin_amdgcn_workitem_id_y();
    const unsigned int lz = __builtin_amdgcn_workitem_id_z();
    const unsigned int wx = __builtin_amdgcn_workgroup_id_x();
    const unsigned int wy = __builtin_amdgcn_workgroup_id_y();
    const unsigned int wz = __builtin_amdgcn_workgroup_id_z();
    const unsigned int flat_tid = (lz * 16U + ly) * 16U + lx;
    const unsigned int gx = wx * 16U + lx;
    const unsigned int gy = wy * 16U + ly;
    const unsigned int gz = wz * 2U + lz;
    const unsigned int idx = (gz * 48U + gy) * 64U + gx;
    tile[flat_tid] = inp[idx];
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
    const float self_val = tile[flat_tid];
    const float mirror_val = tile[511U - flat_tid];
    out[idx] = out[idx] + scale * (0.75f * self_val - 0.25f * mirror_val);
}
"""

_TREE_REDUCE_3D_1024_HIP = """
extern "C" __attribute__((global, amdgpu_flat_work_group_size(1024, 1024)))
void tree_reduce_3d_1024(
    __attribute__((address_space(1))) float* __restrict__ out,
    const __attribute__((address_space(1))) float* __restrict__ inp
) {
    __attribute__((shared, aligned(16))) float sdata[1024];
    const unsigned int lx = __builtin_amdgcn_workitem_id_x();
    const unsigned int ly = __builtin_amdgcn_workitem_id_y();
    const unsigned int lz = __builtin_amdgcn_workitem_id_z();
    const unsigned int wx = __builtin_amdgcn_workgroup_id_x();
    const unsigned int wy = __builtin_amdgcn_workgroup_id_y();
    const unsigned int wz = __builtin_amdgcn_workgroup_id_z();
    const unsigned int flat_tid = (lz * 16U + ly) * 32U + lx;
    const unsigned int gx = wx * 32U + lx;
    const unsigned int gy = wy * 16U + ly;
    const unsigned int gz = wz * 2U + lz;
    const unsigned int idx = (gz * 32U + gy) * 96U + gx;
    const unsigned int wg_id = (wz * 2U + wy) * 3U + wx;
    sdata[flat_tid] = inp[idx];
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
    for (unsigned int stride = 512U; stride > 0U; stride >>= 1U) {
        if (flat_tid < stride) {
            sdata[flat_tid] += sdata[flat_tid + stride];
        }
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
        __builtin_amdgcn_s_barrier();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
    }
    if (flat_tid == 0U) {
        out[wg_id] = out[wg_id] + sdata[0];
    }
}
"""

_UNROLLED_STAGES = 16

_ZERO_PYTORCH_DECODE_SUBPROCESS_SCRIPT = r"""
import struct
import sys

assert "torch" not in sys.modules
from chestnut_runtime import AmdCustomLaunchSpec, MemoryContext, lint_hip_kernel
assert "torch" not in sys.modules

DECODE_KV_STEP_HIP = '''
extern "C" __attribute__((global, amdgpu_flat_work_group_size(256, 256)))
void decode_kv_step(
    __attribute__((address_space(1))) float* __restrict__ out,
    __attribute__((address_space(1))) float* __restrict__ kv_cache,
    const __attribute__((address_space(1))) float* __restrict__ token_embed,
    unsigned int step_pos,
    float scale,
    unsigned int dim
) {
    const unsigned int tid = __builtin_amdgcn_workitem_id_x();
    if (tid < dim) {
        const float v = token_embed[tid] * scale;
        kv_cache[step_pos * dim + tid] = v;
        float acc = 0.0f;
        for (unsigned int s = 0U; s <= step_pos; ++s) {
            acc += kv_cache[s * dim + tid];
        }
        out[tid] = out[tid] + acc;
    }
}
'''

audit = lint_hip_kernel(DECODE_KV_STEP_HIP, kernel_name="decode_kv_step")
assert audit.vgpr_spill_count == 0
assert audit.private_segment_bytes == 0

dim = 256
steps = 4
row_bytes = dim * 4
kv_bytes = steps * row_bytes
scales = (0.5, -0.25, 0.75, 1.5)
tokens = [
    [float(((step * 257 + tid * 13 + 7) % 64) - 32) * 0.25 for tid in range(dim)]
    for step in range(steps)
]

expected_kv = [
    [tokens[step][tid] * scales[step] for tid in range(dim)]
    for step in range(steps)
]
expected_out = [0.0] * dim
for step in range(steps):
    for tid in range(dim):
        prefix_sum = 0.0
        for s in range(step + 1):
            prefix_sum += expected_kv[s][tid]
        expected_out[tid] += prefix_sum

with MemoryContext.open() as ctx:
    allocated_vas: list[int] = []
    graph = None
    try:
        out_va = ctx.allocate(row_bytes)
        allocated_vas.append(out_va)
        kv_va = ctx.allocate(kv_bytes)
        allocated_vas.append(kv_va)
        tok_vas: list[int] = []
        for _ in range(steps):
            tok_va = ctx.allocate(row_bytes)
            allocated_vas.append(tok_va)
            tok_vas.append(tok_va)

        ctx.write_va(out_va, b"\x00" * row_bytes)
        ctx.write_va(kv_va, b"\x00" * kv_bytes)
        for step in range(steps):
            ctx.write_va(tok_vas[step], struct.pack(f"<{dim}f", *tokens[step]))

        init_kernargs = struct.pack("<QQQIfI", out_va, kv_va, tok_vas[0], 0, scales[0], dim)
        launch_spec = AmdCustomLaunchSpec(
            kernel=audit.image,
            kernargs=init_kernargs,
            global_threads=dim,
            local_threads=dim,
            read_spans=(
                (out_va, row_bytes),
                (kv_va, kv_bytes),
                *((va, row_bytes) for va in tok_vas),
            ),
            write_spans=((out_va, row_bytes), (kv_va, kv_bytes)),
            kernel_name="decode_kv_step",
            sizes=(dim,),
        )

        graph = ctx.graph_capture_begin()
        ctx.run_amd_custom_kernel(launch_spec)
        ctx.graph_capture_end(graph)

        for step in range(steps):
            patch = struct.pack("<QIf", tok_vas[step], step, scales[step])
            ctx.graph_update_kernargs(graph, 0, patch, offset=16)
            ctx.graph_replay(graph)

        out_buf = bytearray(row_bytes)
        kv_buf = bytearray(kv_bytes)
        assert ctx.read_va_into(out_va, out_buf) == row_bytes
        assert ctx.read_va_into(kv_va, kv_buf) == kv_bytes
        assert "torch" not in sys.modules

        actual_out = list(struct.unpack(f"<{dim}f", out_buf))
        actual_kv = [
            list(struct.unpack_from(f"<{dim}f", kv_buf, step * row_bytes))
            for step in range(steps)
        ]
        assert actual_kv == expected_kv
        assert actual_out == expected_out
    finally:
        if graph is not None:
            ctx.graph_reset(graph)
        if not ctx._poisoned:
            for va in reversed(allocated_vas):
                ctx.free(va)

assert "torch" not in sys.modules
"""


def _build_unrolled_megakernel_hip(kernel_name: str, nops_per_stage: int) -> str:
    # Keep the conditional store after the inline-asm body so no branch spans >128 KiB (simm16).
    stages = "\n".join(
        f'    __asm__ volatile(".rept {nops_per_stage}\\n\\tv_nop\\n\\t.endr" : "+v"(acc));\n'
        f"    acc = acc + x * {0.0625 * (stage + 1):.6f}f;"
        for stage in range(_UNROLLED_STAGES)
    )
    return f"""
extern "C" __attribute__((global, amdgpu_flat_work_group_size(256, 256)))
void {kernel_name}(
    __attribute__((address_space(1))) float* __restrict__ y,
    const __attribute__((address_space(1))) float* __restrict__ inp,
    unsigned int n
) {{
    const unsigned int idx =
        __builtin_amdgcn_workgroup_id_x() * 256U + __builtin_amdgcn_workitem_id_x();
    const float x = (idx < n) ? inp[idx] : 0.0f;
    float acc = (idx < n) ? y[idx] : 0.0f;
{stages}
    if (idx < n) {{
        y[idx] = acc;
    }}
}}
"""


def _apply_unrolled_stages_cpu(
    y0: torch.Tensor,
    inp: torch.Tensor,
    *,
    iterations: int,
) -> torch.Tensor:
    acc = y0.clone()
    for _ in range(iterations):
        for stage in range(_UNROLLED_STAGES):
            acc = acc + inp * (0.0625 * (stage + 1))
    return acc


def _with_fresh_context(
    body: "Callable[[MemoryContext], tuple[torch.Tensor, ...]]",
) -> tuple[torch.Tensor, ...]:
    context = MemoryContext.open()
    try:
        register_device(context)
        outputs = body(context)
    except BaseException as err:
        if err.__traceback__ is not None:
            traceback.clear_frames(err.__traceback__)
        gc.collect()
        with contextlib.suppress(Exception):
            context.close()
        raise
    gc.collect()
    context.close()
    return outputs


def test_custom_kernel_eager_and_stream_graph_replay_on_device() -> None:
    audit = lint_hip_kernel(_CUSTOM_AXPY_INPLACE_HIP, kernel_name="custom_axpy_inplace")
    assert audit.vgpr_spill_count == 0
    assert audit.private_segment_bytes == 0

    def run(context: MemoryContext) -> tuple[torch.Tensor, ...]:
        n = 1031
        gen = torch.Generator(device="cpu").manual_seed(20261215)
        y0_cpu = torch.randn(n, generator=gen, dtype=torch.float32)
        x_cpu = torch.randn(n, generator=gen, dtype=torch.float32)
        alpha = 0.375

        y = y0_cpu.to("chestnut")
        x = x_cpu.to("chestnut")
        nbytes = n * 4
        global_threads = ((n + 255) // 256) * 256
        kernargs = struct.pack("<QQfI", y.data_ptr(), x.data_ptr(), alpha, n)
        launch_spec = AmdCustomLaunchSpec(
            kernel=audit.image,
            kernargs=kernargs,
            global_threads=global_threads,
            local_threads=256,
            read_spans=((y.data_ptr(), nbytes), (x.data_ptr(), nbytes)),
            write_spans=((y.data_ptr(), nbytes),),
            kernel_name="custom_axpy_inplace",
            sizes=(n,),
        )

        context.run_amd_custom_kernel(launch_spec)
        eager_out = y.cpu()

        graph = torch.accelerator.Graph()
        with graph:
            context.run_amd_custom_kernel(launch_spec)
        for _ in range(3):
            graph.replay()
        replayed_out = y.cpu()

        del graph, y, x
        return eager_out, replayed_out, y0_cpu, x_cpu

    eager_out, replayed_out, y0_cpu, x_cpu = _with_fresh_context(run)
    torch.testing.assert_close(eager_out, y0_cpu + 0.375 * x_cpu, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(replayed_out, y0_cpu + 4.0 * 0.375 * x_cpu, rtol=1e-5, atol=1e-6)


def test_custom_kernel_3d_grid_and_512_1024_thread_lds_reductions_on_device() -> None:
    audit_512 = lint_hip_kernel(_TILE_EXCHANGE_3D_512_HIP, kernel_name="tile_exchange_3d_512")
    assert audit_512.vgpr_spill_count == 0
    assert audit_512.private_segment_bytes == 0
    assert audit_512.image.max_flat_workgroup_size == 512

    audit_1024 = lint_hip_kernel(_TREE_REDUCE_3D_1024_HIP, kernel_name="tree_reduce_3d_1024")
    assert audit_1024.vgpr_spill_count == 0
    assert audit_1024.private_segment_bytes == 0
    assert audit_1024.image.max_flat_workgroup_size == 1024

    def run(context: MemoryContext) -> tuple[torch.Tensor, ...]:
        gen = torch.Generator(device="cpu").manual_seed(20261216)
        out0_512_cpu = torch.randn((6, 48, 64), generator=gen, dtype=torch.float32)
        inp_512_cpu = torch.randn((6, 48, 64), generator=gen, dtype=torch.float32)
        scale = 0.5

        out_512 = out0_512_cpu.to("chestnut")
        inp_512 = inp_512_cpu.to("chestnut")
        nbytes_512 = inp_512_cpu.numel() * 4
        spec_512 = AmdCustomLaunchSpec(
            kernel=audit_512.image,
            kernargs=struct.pack("<QQf", out_512.data_ptr(), inp_512.data_ptr(), scale),
            global_size=(64, 48, 6),
            local_size=(16, 16, 2),
            read_spans=((out_512.data_ptr(), nbytes_512), (inp_512.data_ptr(), nbytes_512)),
            write_spans=((out_512.data_ptr(), nbytes_512),),
            kernel_name="tile_exchange_3d_512",
            sizes=(6, 48, 64),
        )
        context.run_amd_custom_kernel(spec_512)
        eager_512 = out_512.cpu()

        graph_512 = torch.accelerator.Graph()
        with graph_512:
            context.run_amd_custom_kernel(spec_512)
        for _ in range(3):
            graph_512.replay()
        replayed_512 = out_512.cpu()

        out0_1024_cpu = torch.randn(12, generator=gen, dtype=torch.float32)
        inp_1024_cpu = torch.randn((4, 32, 96), generator=gen, dtype=torch.float32)
        out_1024 = out0_1024_cpu.to("chestnut")
        inp_1024 = inp_1024_cpu.to("chestnut")
        out_1024_bytes = out0_1024_cpu.numel() * 4
        inp_1024_bytes = inp_1024_cpu.numel() * 4
        spec_1024 = AmdCustomLaunchSpec(
            kernel=audit_1024.image,
            kernargs=struct.pack("<QQ", out_1024.data_ptr(), inp_1024.data_ptr()),
            global_size=(96, 32, 4),
            local_size=(32, 16, 2),
            read_spans=(
                (out_1024.data_ptr(), out_1024_bytes),
                (inp_1024.data_ptr(), inp_1024_bytes),
            ),
            write_spans=((out_1024.data_ptr(), out_1024_bytes),),
            kernel_name="tree_reduce_3d_1024",
            sizes=(4, 32, 96),
        )
        context.run_amd_custom_kernel(spec_1024)
        eager_1024 = out_1024.cpu()

        graph_1024 = torch.accelerator.Graph()
        with graph_1024:
            context.run_amd_custom_kernel(spec_1024)
        for _ in range(3):
            graph_1024.replay()
        replayed_1024 = out_1024.cpu()

        del graph_1024, graph_512, out_1024, inp_1024, out_512, inp_512
        return (
            eager_512,
            replayed_512,
            out0_512_cpu,
            inp_512_cpu,
            eager_1024,
            replayed_1024,
            out0_1024_cpu,
            inp_1024_cpu,
        )

    (
        eager_512,
        replayed_512,
        out0_512_cpu,
        inp_512_cpu,
        eager_1024,
        replayed_1024,
        out0_1024_cpu,
        inp_1024_cpu,
    ) = _with_fresh_context(run)

    mirror_512_cpu = inp_512_cpu.reshape(3, 2, 3, 16, 4, 16).flip((1, 3, 5)).reshape(6, 48, 64)
    delta_512_cpu = 0.5 * (0.75 * inp_512_cpu - 0.25 * mirror_512_cpu)
    torch.testing.assert_close(eager_512, out0_512_cpu + delta_512_cpu, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(
        replayed_512, out0_512_cpu + 4.0 * delta_512_cpu, rtol=1e-5, atol=1e-6
    )

    block_sums_1024_cpu = (
        inp_1024_cpu.reshape(2, 2, 2, 16, 3, 32)
        .permute(0, 2, 4, 1, 3, 5)
        .reshape(12, 1024)
        .sum(dim=1)
    )
    torch.testing.assert_close(
        eager_1024, out0_1024_cpu + block_sums_1024_cpu, rtol=1e-4, atol=1e-4
    )
    torch.testing.assert_close(
        replayed_1024, out0_1024_cpu + 4.0 * block_sums_1024_cpu, rtol=1e-4, atol=1e-4
    )


def test_custom_kernel_64kib_eager_and_160kib_stream_graph_megakernel_on_device() -> None:
    src_64k = _build_unrolled_megakernel_hip("unrolled_64k", nops_per_stage=1000)
    audit_64k = lint_hip_kernel(
        src_64k,
        kernel_name="unrolled_64k",
        max_image_bytes=128 * 1024,
    )
    assert 40_000 <= len(audit_64k.image.image) <= 100_000
    assert audit_64k.vgpr_spill_count == 0
    assert audit_64k.private_segment_bytes == 0

    src_160k = _build_unrolled_megakernel_hip("unrolled_160k", nops_per_stage=2500)
    hsaco_160k, isa_160k = compile_hip_strict(src_160k)
    image_160k = load_hsaco(hsaco_160k, kernel_name="unrolled_160k")
    audit_160k = audit_kernel_image(
        image_160k,
        kernel_name="unrolled_160k",
        max_image_bytes=None,
        isa_text=isa_160k,
    )
    assert len(audit_160k.image.image) > 135_000
    assert audit_160k.vgpr_spill_count == 0
    assert audit_160k.sgpr_spill_count == 0
    assert audit_160k.private_segment_bytes == 0

    def run(context: MemoryContext) -> tuple[torch.Tensor, ...]:
        n = 1031
        nbytes = n * 4
        global_threads = ((n + 255) // 256) * 256
        gen = torch.Generator(device="cpu").manual_seed(20261217)
        y0_cpu = torch.randn(n, generator=gen, dtype=torch.float32)
        inp_cpu = torch.randn(n, generator=gen, dtype=torch.float32)

        y_64k = y0_cpu.to("chestnut")
        inp = inp_cpu.to("chestnut")
        spec_64k = AmdCustomLaunchSpec(
            kernel=audit_64k.image,
            kernargs=struct.pack("<QQI", y_64k.data_ptr(), inp.data_ptr(), n),
            global_threads=global_threads,
            local_threads=256,
            read_spans=((y_64k.data_ptr(), nbytes), (inp.data_ptr(), nbytes)),
            write_spans=((y_64k.data_ptr(), nbytes),),
            kernel_name="unrolled_64k",
            sizes=(n,),
        )
        context.run_amd_custom_kernel(spec_64k)
        eager_64k = y_64k.cpu()

        graph_64k = torch.accelerator.Graph()
        with graph_64k:
            context.run_amd_custom_kernel(spec_64k)
        for _ in range(2):
            graph_64k.replay()
        replayed_64k = y_64k.cpu()

        y_mega = y0_cpu.to("chestnut")
        mega_spec = AmdCustomLaunchSpec(
            kernel=audit_160k.image,
            kernargs=struct.pack("<QQI", y_mega.data_ptr(), inp.data_ptr(), n),
            global_threads=global_threads,
            local_threads=256,
            read_spans=((y_mega.data_ptr(), nbytes), (inp.data_ptr(), nbytes)),
            write_spans=((y_mega.data_ptr(), nbytes),),
            kernel_name="unrolled_160k",
            sizes=(n,),
        )
        with pytest.raises(ValueError, match="exceeds 131072 bytes"):
            context.run_amd_custom_kernel(mega_spec)
        assert not context._poisoned
        untouched_mega = y_mega.cpu()

        mega_graph = torch.accelerator.Graph()
        with mega_graph:
            context.run_amd_custom_kernel(mega_spec)
        for _ in range(3):
            mega_graph.replay()
        replayed_mega = y_mega.cpu()

        del mega_graph, graph_64k, y_mega, y_64k, inp
        return eager_64k, replayed_64k, untouched_mega, replayed_mega, y0_cpu, inp_cpu

    eager_64k, replayed_64k, untouched_mega, replayed_mega, y0_cpu, inp_cpu = _with_fresh_context(
        run
    )
    torch.testing.assert_close(
        eager_64k,
        _apply_unrolled_stages_cpu(y0_cpu, inp_cpu, iterations=1),
        rtol=1e-5,
        atol=1e-5,
    )
    torch.testing.assert_close(
        replayed_64k,
        _apply_unrolled_stages_cpu(y0_cpu, inp_cpu, iterations=3),
        rtol=1e-5,
        atol=1e-5,
    )
    assert torch.equal(untouched_mega, y0_cpu)
    torch.testing.assert_close(
        replayed_mega,
        _apply_unrolled_stages_cpu(y0_cpu, inp_cpu, iterations=3),
        rtol=1e-5,
        atol=1e-5,
    )


def test_zero_pytorch_subprocess_stream_graph_decode_loop_with_kernarg_updates() -> None:
    gc.collect()
    completed = subprocess.run(  # noqa: S603 - fixed local python -c probe
        [sys.executable, "-c", _ZERO_PYTORCH_DECODE_SUBPROCESS_SCRIPT],
        env={**os.environ, "TORCH_DEVICE_BACKEND_AUTOLOAD": "0"},
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert completed.returncode == 0, (
        f"zero-PyTorch decode subprocess exited {completed.returncode}:\n"
        f"stdout:\n{completed.stdout}\n"
        f"stderr:\n{completed.stderr}"
    )
