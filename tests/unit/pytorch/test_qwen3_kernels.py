import importlib.util
import struct
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
import torch

from chestnut_runtime import (
    AMD_CUSTOM_MAX_IMAGE_BYTES,
    AMD_CUSTOM_MAX_KERNARG_BYTES,
    AMD_CUSTOM_MAX_LDS_BYTES,
    GEMV_BLOCK_SOURCE,
    GEMV_LOCAL_THREADS,
    ROWS_MATMUL_BLOCK_SOURCE,
    ROWS_MATMUL_LOCAL_THREADS,
    ROWS_MATMUL_MAX_M,
    AmdElementwiseDType,
    gemv_kernel,
    lint_hip_kernel,
)

if TYPE_CHECKING:
    from types import ModuleType

_KERNELS_FILE = Path(__file__).resolve().parents[3] / "examples/qwen3_asr/decode_kernels.py"


def _load_kernels() -> "ModuleType":
    spec = importlib.util.spec_from_file_location("_qwen3_kernels", _KERNELS_FILE)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


kernels = _load_kernels()
DecodeKernel = kernels.DecodeKernel
Norm = kernels.Norm
Rows = kernels.Rows
NormRowsArgs = kernels.NormRowsArgs
ProjectRowsArgs = kernels.ProjectRowsArgs
GatedRowsArgs = kernels.GatedRowsArgs
ResidualRowsArgs = kernels.ResidualRowsArgs
EmbedArgs = kernels.EmbedArgs
AttendArgs = kernels.AttendArgs
FinishArgs = kernels.FinishArgs

# Distinct made-up device addresses, far enough apart that no two buffers overlap.
_X, _GAIN, _W0, _W1, _W2, _OUT = (0x1000_0000 * (index + 1) for index in range(6))
_STATE, _COS, _SIN, _K, _V, _END = (0x1000_0000 * (index + 7) for index in range(6))
_H, _DONE = 0x1000_0000 * 13, 0x1000_0000 * 14
_WEIGHT_KERNELS = (DecodeKernel.PROJECT_ROWS, DecodeKernel.GATED_ROWS, DecodeKernel.RESIDUAL_ROWS)
_STREAM_KERNELS = (DecodeKernel.NORM_ROWS, DecodeKernel.ATTEND, DecodeKernel.FINISH)


def test_streams_run_from_one_to_the_few_row_blocks_limit() -> None:
    assert kernels.MAX_STREAMS == ROWS_MATMUL_MAX_M == 32


def test_each_kernel_is_both_blocks_plus_one_entry_point() -> None:
    for kernel in DecodeKernel:
        source = kernels.kernel_source(kernel)
        assert GEMV_BLOCK_SOURCE in source
        assert ROWS_MATMUL_BLOCK_SOURCE in source
        assert source.count('extern "C"') == 1
        assert f"void {kernel.value}(" in source
        assert "#define GEMV_W_BF16 1" in source
        assert "#define ROWS_BF16 1" in source


def _code(kernel: Any) -> list[str]:  # noqa: ANN401 - loaded by path
    """Return the entry point's statements, without LDS declarations and comments."""
    source = kernels.kernel_source(kernel)
    body = source.split(f"void {kernel.value}(", 1)[1].split("{", 1)[1]
    statements = [line.strip() for line in body.splitlines() if line.strip()]
    return [line for line in statements if not line.startswith(("__attribute__", "//"))]


def test_every_kernel_checks_its_done_flags_before_anything_else() -> None:
    # The device tests check that done streams write nothing; this checks no kernel lost its
    # check. The weight kernels return on the done word before any weight is read; the
    # per-stream kernels on their stream's flag; embed maintains the word, then checks.
    for kernel in _WEIGHT_KERNELS:
        assert _code(kernel)[0] == "if (ALL_DONE(args.all_done)) return;", kernel
    for kernel in _STREAM_KERNELS:
        code = _code(kernel)
        assert code[0].startswith("const gemv_u32 stream = "), (kernel, code[0])
        assert code[1] == "if (STREAM_DONE(args.state, stream)) return;", (kernel, code[1])
    embed = _code(DecodeKernel.EMBED)
    assert embed[0] == "const gemv_u32 stream = __builtin_amdgcn_workgroup_id_x();"
    assert (
        embed[1] == "if (stream == 0u) maintain_all_done(args.state, args.all_done, args.streams);"
    )
    assert embed[2] == "if (STREAM_DONE(args.state, stream)) return;"


def test_weight_kernels_store_only_the_rows_of_live_streams() -> None:
    for kernel in _WEIGHT_KERNELS:
        source = kernels.kernel_source(kernel).split(f"void {kernel.value}(", 1)[1]
        assert "STREAM_DONE(args.state, stream)" in source, kernel


@pytest.fixture(scope="module")
def compiled() -> Any:  # noqa: ANN401 - decode_kernels.py is loaded by path
    # Skip only when this host cannot compile at all (the runtime's own GEMV kernel fails);
    # a failure to compile these kernels is a test failure.
    try:
        gemv_kernel(AmdElementwiseDType.BF16)
    except Exception as error:  # noqa: BLE001 - any loader or device-library failure skips
        pytest.skip(f"COMGR cannot compile gfx1200 kernels here: {error}")
    return kernels.compile_decode_kernels()


_WAVES = GEMV_LOCAL_THREADS // 32
_MAX_DIM = kernels.ATTEND_MAX_HEAD_DIM
_SCRATCH = ROWS_MATMUL_LOCAL_THREADS // 32 * 256 * 4  # the rows block's partial tiles
# LDS per kernel, (least, most) bytes. The weight kernels: the rows block's scratch and
# nothing else. norm_rows: one FP32 sum per wave. attend: scores for every slot, one partial
# output per wave, five head-sized vectors (normed q and k, rotated q, the new k and v) and
# two FP32 values per wave for its reductions. finish: a value and an index per wave.
_LDS_BYTES = {
    "norm_rows": (4 * _WAVES, 4 * _WAVES),
    "project_rows": (_SCRATCH, _SCRATCH),
    "gated_rows": (_SCRATCH, _SCRATCH),
    "residual_rows": (_SCRATCH, _SCRATCH),
    "embed": (0, 0),
    "attend": (
        4 * (kernels.ATTEND_MAX_SLOTS + _WAVES * _MAX_DIM),
        4 * (kernels.ATTEND_MAX_SLOTS + _WAVES * _MAX_DIM + 5 * _MAX_DIM + 4 * _WAVES),
    ),
    "finish": (8 * _WAVES, 8 * _WAVES),
}


@pytest.mark.usefixtures("compiled")
@pytest.mark.parametrize("kernel", list(DecodeKernel), ids=str)
def test_kernels_lint_clean_and_fit_the_custom_launch_limits(kernel: Any) -> None:  # noqa: ANN401 - loaded by path
    report = lint_hip_kernel(
        kernels.kernel_source(kernel),
        kernel_name=kernel.value,
        max_lds_bytes=AMD_CUSTOM_MAX_LDS_BYTES,
    )
    assert report.vgpr_spill_count == report.sgpr_spill_count == 0
    assert report.private_segment_bytes == 0
    assert report.lds_bytes <= AMD_CUSTOM_MAX_LDS_BYTES
    least, most = _LDS_BYTES[kernel.value]
    assert least <= report.lds_bytes <= most
    assert report.kernarg_bytes <= AMD_CUSTOM_MAX_KERNARG_BYTES
    assert report.image_bytes <= AMD_CUSTOM_MAX_IMAGE_BYTES
    assert report.image.max_flat_workgroup_size == GEMV_LOCAL_THREADS == ROWS_MATMUL_LOCAL_THREADS
    assert not report.image.has_hidden_kernargs


def test_compiled_kernels_are_one_image_per_kernel(compiled: Any) -> None:  # noqa: ANN401 - loaded by path
    images = [compiled.image(kernel) for kernel in DecodeKernel]
    assert len({id(image) for image in images}) == len(images)


def _norm(**changes: Any) -> Any:  # noqa: ANN401 - loaded by path
    fields: dict[str, Any] = {
        "state": _STATE,
        "x": _X,
        "gain": _GAIN,
        "h": _H,
        "streams": 3,
        "k": 64,
        "eps": 1e-6,
        "label": Norm.ATTN,
    }
    return NormRowsArgs(**(fields | changes))


def _project(**changes: Any) -> Any:  # noqa: ANN401 - loaded by path
    fields: dict[str, Any] = {
        "state": _STATE,
        "all_done": _DONE,
        "h": _H,
        "matrices": (Rows(_W0, 64),),
        "out": _OUT,
        "streams": 3,
        "k": 64,
        "label": "head",
    }
    return ProjectRowsArgs(**(fields | changes))


def _gated(**changes: Any) -> Any:  # noqa: ANN401 - loaded by path
    fields: dict[str, Any] = {
        "state": _STATE,
        "all_done": _DONE,
        "h": _H,
        "gate": _W0,
        "up": _W1,
        "act": _OUT,
        "streams": 3,
        "n": 32,
        "k": 64,
    }
    return GatedRowsArgs(**(fields | changes))


def _residual(**changes: Any) -> Any:  # noqa: ANN401 - loaded by path
    fields: dict[str, Any] = {
        "state": _STATE,
        "all_done": _DONE,
        "v": _H,
        "w": _W0,
        "x": _OUT,
        "streams": 3,
        "n": 32,
        "k": 64,
        "label": "attn_out",
    }
    return ResidualRowsArgs(**(fields | changes))


def test_norm_rows_runs_one_group_per_stream(compiled: Any) -> None:  # noqa: ANN401 - loaded by path
    image = compiled.image(DecodeKernel.NORM_ROWS)
    spec = _norm(streams=5, k=2048, label=Norm.MLP).launch_spec(image)
    packed = struct.pack("<4QIf", _X, _GAIN, _H, _STATE, 2048, 1e-6)
    assert spec.kernargs == packed.ljust(image.kernarg_segment_size, b"\0")
    assert (spec.global_threads, spec.local_threads) == (5 * GEMV_LOCAL_THREADS, GEMV_LOCAL_THREADS)
    assert spec.kernel is image
    assert spec.kernel_name == "mlp_norm"
    assert spec.read_spans == ((_X, 5 * 2048 * 4), (_GAIN, 2048 * 2), (_STATE, 5 * 16))
    assert spec.write_spans == ((_H, 5 * 2048 * 2),)
    assert [label.value for label in Norm] == ["attn_norm", "mlp_norm", "final_norm"]


def test_project_rows_packs_three_matrices_and_gives_each_its_own_groups(compiled: Any) -> None:  # noqa: ANN401 - loaded by path
    args = _project(
        matrices=(Rows(_W0, 70), Rows(_W1, 33), Rows(_W2, 33)), streams=17, label="attn_in"
    )
    image = compiled.image(DecodeKernel.PROJECT_ROWS)
    spec = args.launch_spec(image)
    packed = struct.pack("<7Q5I", _H, _W0, _W1, _W2, _OUT, _STATE, _DONE, 64, 70, 33, 33, 17)
    assert spec.kernargs == packed.ljust(image.kernarg_segment_size, b"\0")
    assert len(spec.kernargs) == image.kernarg_segment_size
    # 70 rows need five groups of 16, 33 rows three each: no group straddles two matrices.
    assert spec.global_threads == (5 + 3 + 3) * ROWS_MATMUL_LOCAL_THREADS
    assert spec.local_threads == ROWS_MATMUL_LOCAL_THREADS
    assert spec.kernel is image
    assert spec.kernel_name == "attn_in"
    assert spec.read_spans == (
        (_H, 17 * 64 * 2),
        (_W0, 70 * 64 * 2),
        (_W1, 33 * 64 * 2),
        (_W2, 33 * 64 * 2),
        (_STATE, 17 * 16),
        (_DONE, 4),
    )
    assert spec.write_spans == ((_OUT, 17 * 136 * 4),)


def test_project_rows_with_one_matrix_leaves_the_others_empty(compiled: Any) -> None:  # noqa: ANN401 - loaded by path
    spec = _project(matrices=(Rows(_W0, 97),), streams=1).launch_spec(
        compiled.image(DecodeKernel.PROJECT_ROWS)
    )
    assert spec.kernargs[:76] == struct.pack(
        "<7Q5I", _H, _W0, 0, 0, _OUT, _STATE, _DONE, 64, 97, 0, 0, 1
    )
    assert spec.global_threads == 7 * ROWS_MATMUL_LOCAL_THREADS
    assert spec.read_spans == ((_H, 128), (_W0, 97 * 64 * 2), (_STATE, 16), (_DONE, 4))
    assert spec.write_spans == ((_OUT, 97 * 4),)


def test_gated_rows_packs_gate_and_up_and_writes_bf16(compiled: Any) -> None:  # noqa: ANN401 - loaded by path
    image = compiled.image(DecodeKernel.GATED_ROWS)
    spec = _gated(n=6144, k=2048, streams=32).launch_spec(image)
    packed = struct.pack("<6Q3I", _H, _W0, _W1, _OUT, _STATE, _DONE, 6144, 2048, 32)
    assert spec.kernargs == packed.ljust(image.kernarg_segment_size, b"\0")
    assert spec.global_threads == 384 * ROWS_MATMUL_LOCAL_THREADS
    assert spec.kernel_name == "mlp_in"
    assert spec.read_spans == (
        (_H, 32 * 2048 * 2),
        (_W0, 6144 * 2048 * 2),
        (_W1, 6144 * 2048 * 2),
        (_STATE, 32 * 16),
        (_DONE, 4),
    )
    assert spec.write_spans == ((_OUT, 32 * 6144 * 2),)


def test_residual_rows_reads_and_writes_x(compiled: Any) -> None:  # noqa: ANN401 - loaded by path
    image = compiled.image(DecodeKernel.RESIDUAL_ROWS)
    spec = _residual(n=2048, k=6144, streams=16, label="mlp_out").launch_spec(image)
    packed = struct.pack("<5Q3I", _H, _W0, _OUT, _STATE, _DONE, 2048, 6144, 16)
    assert spec.kernargs == packed.ljust(image.kernarg_segment_size, b"\0")
    assert spec.global_threads == 128 * ROWS_MATMUL_LOCAL_THREADS
    assert spec.kernel_name == "mlp_out"
    assert spec.read_spans == (
        (_H, 16 * 6144 * 2),
        (_W0, 2048 * 6144 * 2),
        (_OUT, 16 * 2048 * 4),
        (_STATE, 16 * 16),
        (_DONE, 4),
    )
    assert spec.write_spans == ((_OUT, 16 * 2048 * 4),)


@pytest.mark.parametrize("streams", [0, -1, 33, 1 << 20])
def test_stream_counts_outside_one_to_thirty_two_are_refused(streams: int) -> None:
    for build in (_norm, _project, _gated, _residual, _attend_args, _finish, _embed):
        with pytest.raises(ValueError, match=r"streams must be in \[1, 32\]"):
            build(streams=streams)


@pytest.mark.parametrize("streams", [1, 32])
def test_one_and_thirty_two_streams_are_accepted(streams: int) -> None:
    for build in (_norm, _project, _gated, _residual, _attend_args, _finish, _embed):
        assert build(streams=streams).streams == streams


@pytest.mark.parametrize("k", [0, 1 << 31])
def test_k_outside_the_blocks_range_is_refused(k: int) -> None:
    for build in (_norm, _project, _gated, _residual):
        with pytest.raises(ValueError, match="k must be in"):
            build(k=k)


def test_rows_and_eps_are_checked() -> None:
    with pytest.raises(ValueError, match="rows"):
        _residual(n=0)
    with pytest.raises(ValueError, match="rows"):
        _project(matrices=(Rows(_W0, 0),))
    with pytest.raises(ValueError, match="one to three"):
        _project(matrices=())
    with pytest.raises(ValueError, match="eps"):
        _norm(eps=0.0)


def test_an_output_overlapping_an_input_is_refused() -> None:
    # Every work group reads the operand rows of all streams while others write: an output
    # over any input is refused, and so is a residual x over the rows it is multiplied by.
    with pytest.raises(ValueError, match="overlaps"):
        _norm(h=_X + 4)
    with pytest.raises(ValueError, match="overlaps"):
        _project(out=_H + 4)
    with pytest.raises(ValueError, match="overlaps"):
        _residual(x=_H + 64)
    with pytest.raises(ValueError, match="overlaps"):
        _gated(act=_W1 + 2)
    # Neither the states nor the done word a kernel reads is ever one of its outputs.
    with pytest.raises(ValueError, match="overlaps"):
        _norm(state=_H + 4)
    with pytest.raises(ValueError, match="overlaps"):
        _project(all_done=_OUT + 4)
    with pytest.raises(ValueError, match="overlaps"):
        _gated(state=_OUT)
    with pytest.raises(ValueError, match="overlaps"):
        _residual(all_done=_OUT + 8)


def test_a_stream_axis_makes_every_span_longer() -> None:
    # The last stream's rows sit past the first's: a buffer one stream long beside another
    # that does not overlap it for one stream does for three.
    one = 64 * 4  # x for one stream, FP32 [1, 64]
    assert _norm(streams=1, h=_X + one).streams == 1
    with pytest.raises(ValueError, match="overlaps"):
        _norm(streams=3, h=_X + one)


def test_tensor_entry_points_refuse_host_tensors_and_wrong_layouts(compiled: Any) -> None:  # noqa: ANN401 - loaded by path
    streams, hidden, rows = 3, 64, 32
    state = torch.zeros(streams, 4, dtype=torch.int32)
    done = torch.zeros(1, dtype=torch.int32)
    x = torch.zeros(streams, hidden)
    h = torch.zeros(streams, hidden, dtype=torch.bfloat16)
    gain = torch.ones(hidden, dtype=torch.bfloat16)
    w = torch.zeros(rows, hidden, dtype=torch.bfloat16)
    out = torch.zeros(streams, rows)
    act = torch.zeros(streams, rows, dtype=torch.bfloat16)
    # Layout is checked before the device, so host tensors exercise every check.
    with pytest.raises(ValueError, match="chestnut"):
        kernels.head(compiled, state, done, h, w, out)
    with pytest.raises(ValueError, match="chestnut"):
        kernels.norm(compiled, state, x, gain, h, eps=1e-6, label=Norm.FINAL)
    with pytest.raises(ValueError, match=r"state must have shape \(3, 4\)"):
        kernels.mlp_out(compiled, state[:, :3], done, act, w.T.contiguous(), x)
    with pytest.raises(ValueError, match=r"all_done must have shape \(1,\)"):
        kernels.mlp_out(
            compiled, state, torch.zeros(2, dtype=torch.int32), act, w.T.contiguous(), x
        )
    with pytest.raises(ValueError, match=r"all_done must be torch.int32"):
        kernels.head(compiled, state, done.float(), h, w, out)
    with pytest.raises(ValueError, match=r"h must be torch.bfloat16"):
        kernels.head(compiled, state, done, h.float(), w, out)
    with pytest.raises(ValueError, match=r"h must have shape \(3, 64\)"):
        kernels.attn_in(compiled, state, done, h[:2], w, w, w, torch.zeros(3, 96))
    with pytest.raises(ValueError, match=r"logits must have shape \(3, 32\)"):
        kernels.head(compiled, state, done, h, w, out[:, :31])
    with pytest.raises(ValueError, match=r"act must be torch.bfloat16"):
        kernels.mlp_in(compiled, state, done, h, w, w, act.float())
    with pytest.raises(ValueError, match=r"w_up must have shape \(32, 64\)"):
        kernels.mlp_in(compiled, state, done, h, w, w[:, :32], act)
    with pytest.raises(ValueError, match=r"o must be torch.bfloat16"):
        kernels.attn_out(compiled, state, done, out, w.T.contiguous(), x)
    with pytest.raises(ValueError, match="contiguous"):
        kernels.attn_out(compiled, state, done, act, w.T, x)
    with pytest.raises(ValueError, match=r"x must have shape \(3, 64\)"):
        kernels.norm(compiled, state, x[:2], gain, h, eps=1e-6, label=Norm.ATTN)
    wk = torch.zeros(16, hidden, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match=r"w_v must have shape \(16, 64\)"):
        kernels.attn_in(compiled, state, done, h, w, wk, w, torch.zeros(3, 64))


def test_tensor_entry_points_take_the_stream_count_from_state(compiled: Any) -> None:  # noqa: ANN401 - loaded by path
    hidden = 64
    gain = torch.ones(hidden, dtype=torch.bfloat16)
    for streams in (0, 33):
        state = torch.zeros(streams, 4, dtype=torch.int32)
        x = torch.zeros(streams, hidden)
        h = torch.zeros(streams, hidden, dtype=torch.bfloat16)
        with pytest.raises(ValueError, match=r"streams must be in \[1, 32\]"):
            kernels.norm(compiled, state, x, gain, h, eps=1e-6, label=Norm.ATTN)


def test_state_holds_token_position_count_and_the_done_flag_per_stream() -> None:
    assert kernels.STATE_SIZE == len(kernels.StateField) == 4
    assert [field.value for field in kernels.StateField] == [0, 1, 2, 3]
    assert [field.name for field in kernels.StateField] == ["TOKEN", "POSITION", "COUNT", "DONE"]


def _embed(**changes: Any) -> Any:  # noqa: ANN401 - loaded by path
    fields: dict[str, Any] = {
        "state": _STATE,
        "all_done": _DONE,
        "table": _W0,
        "x": _X,
        "streams": 3,
        "vocab": 97,
        "hidden": 64,
    }
    return EmbedArgs(**(fields | changes))


def test_embed_packs_its_buffers_and_runs_one_group_per_stream(compiled: Any) -> None:  # noqa: ANN401 - loaded by path
    args = _embed(streams=16, vocab=151936, hidden=2048)
    image = compiled.image(DecodeKernel.EMBED)
    spec = args.launch_spec(image)
    packed = struct.pack("<4Q3I", _STATE, _DONE, _W0, _X, 151936, 2048, 16)
    assert spec.kernargs == packed.ljust(image.kernarg_segment_size, b"\0")
    assert (spec.global_threads, spec.local_threads) == (
        16 * GEMV_LOCAL_THREADS,
        GEMV_LOCAL_THREADS,
    )
    assert spec.kernel is image
    assert spec.kernel_name == "embed"
    assert spec.read_spans == ((_STATE, 16 * 16), (_W0, 151936 * 2048 * 2))
    # embed keeps the done word: it is declared written, as is every stream's row of x.
    assert spec.write_spans == ((_DONE, 4), (_X, 16 * 2048 * 4))


def _attend_args(**changes: Any) -> Any:  # noqa: ANN401 - loaded by path
    fields: dict[str, Any] = {
        "qkv": _X,
        "q_gain": _GAIN,
        "k_gain": _W0,
        "cos": _COS,
        "sin": _SIN,
        "state": _STATE,
        "k_cache": _K,
        "v_cache": _V,
        "o": _OUT,
        "streams": 3,
        "heads": 16,
        "kv_heads": 8,
        "head_dim": 128,
        "slots": 512,
        "eps": 1e-6,
    }
    return AttendArgs(**(fields | changes))


def test_attend_packs_its_buffers_and_runs_one_group_per_stream_and_query_head(
    compiled: Any,  # noqa: ANN401 - loaded by path
) -> None:
    image = compiled.image(DecodeKernel.ATTEND)
    spec = _attend_args(streams=3).launch_spec(image)
    scale = struct.unpack("<f", struct.pack("<f", 128**-0.5))[0]
    packed = struct.pack(
        "<9Q4I2f", _X, _GAIN, _W0, _COS, _SIN, _STATE, _K, _V, _OUT, 16, 8, 128, 512, 1e-6, scale
    )
    assert spec.kernargs == packed.ljust(image.kernarg_segment_size, b"\0")
    assert (spec.global_threads, spec.local_threads) == (
        3 * 16 * GEMV_LOCAL_THREADS,
        GEMV_LOCAL_THREADS,
    )
    assert spec.kernel_name == "attend"
    cache = 3 * 512 * 8 * 128 * 2
    assert spec.read_spans == (
        (_X, 3 * (16 + 2 * 8) * 128 * 4),
        (_GAIN, 128 * 2),
        (_W0, 128 * 2),
        (_COS, 512 * 128 * 4),
        (_SIN, 512 * 128 * 4),
        (_STATE, 3 * 16),
        (_K, cache),
        (_V, cache),
    )
    # The slots written depend on the states, so the whole of both caches is written; o is
    # BF16, the operand attn_out reads.
    assert spec.write_spans == ((_K, cache), (_V, cache), (_OUT, 3 * 16 * 128 * 2))


def test_attend_refuses_shapes_its_kernel_does_not_cover() -> None:
    with pytest.raises(ValueError, match="head_dim"):
        _attend_args(head_dim=96)
    with pytest.raises(ValueError, match="head_dim"):
        _attend_args(head_dim=2 * _MAX_DIM)
    with pytest.raises(ValueError, match="head_dim"):
        _attend_args(head_dim=4)
    with pytest.raises(ValueError, match="share"):
        _attend_args(heads=12, kv_heads=8)
    with pytest.raises(ValueError, match="heads"):
        _attend_args(heads=0)
    with pytest.raises(ValueError, match="slots"):
        _attend_args(slots=0)
    with pytest.raises(ValueError, match="slots"):
        _attend_args(slots=kernels.ATTEND_MAX_SLOTS + 1)
    with pytest.raises(ValueError, match="eps"):
        _attend_args(eps=0.0)
    with pytest.raises(ValueError, match="16-byte"):
        _attend_args(k_cache=_K + 8)
    with pytest.raises(ValueError, match="16-byte"):
        _attend_args(v_cache=_V + 2)
    with pytest.raises(ValueError, match="overlaps"):
        _attend_args(o=_X + 64)
    with pytest.raises(ValueError, match="overlaps"):
        _attend_args(v_cache=_K + 4096)
    with pytest.raises(ValueError, match="overlaps"):
        _attend_args(k_cache=_STATE)
    # Three streams' k cache runs past where one stream's would end.
    with pytest.raises(ValueError, match="overlaps"):
        _attend_args(v_cache=_K + 512 * 8 * 128 * 2)
    with pytest.raises(ValueError, match="groups"):
        _attend_args(streams=32, heads=1 << 27, kv_heads=1)


def test_attend_refuses_a_cache_that_aliases_another_buffer_exactly() -> None:
    # Exact aliases: same address and the same byte size as the span written, so a check
    # that exempted reads equal to the written span by value would let them through.
    with pytest.raises(ValueError, match="overlaps"):
        _attend_args(v_cache=_K)
    # One stream with two KV heads: a cache is slots * 2 * dim * 2 bytes, an FP32 rope table.
    with pytest.raises(ValueError, match="overlaps"):
        _attend_args(streams=1, kv_heads=2, k_cache=_COS)
    with pytest.raises(ValueError, match="overlaps"):
        _attend_args(streams=1, kv_heads=2, v_cache=_SIN)
    # 16 slots of one KV head are 16 * dim BF16 values, the bytes of o's 16 BF16 heads.
    with pytest.raises(ValueError, match="overlaps"):
        _attend_args(slots=16, kv_heads=1, o=_K)


def test_records_exempting_their_in_place_buffer_refuse_exact_aliases() -> None:
    # finish and residual_rows skip the read span of the buffer they update in place; any
    # other buffer at exactly the same address and size must still be refused.
    with pytest.raises(ValueError, match="overlaps"):
        _finish(logits=_STATE, vocab=4)
    with pytest.raises(ValueError, match="overlaps"):
        _finish(out=_STATE, max_new=4)
    with pytest.raises(ValueError, match="overlaps"):
        _finish(end_tokens=_STATE, end_count=4, streams=2)
    with pytest.raises(ValueError, match="overlaps"):
        _residual(x=_H)  # v BF16 [3, 64] and x FP32 [3, 32]: the same bytes


def _finish(**changes: Any) -> Any:  # noqa: ANN401 - loaded by path
    fields: dict[str, Any] = {
        "logits": _X,
        "state": _STATE,
        "out": _OUT,
        "end_tokens": _END,
        "streams": 3,
        "vocab": 97,
        "max_new": 8,
        "end_count": 2,
    }
    return FinishArgs(**(fields | changes))


def test_finish_packs_its_buffers_and_runs_one_group_per_stream(compiled: Any) -> None:  # noqa: ANN401 - loaded by path
    args = _finish(vocab=151936, max_new=200, end_count=3, streams=7)
    image = compiled.image(DecodeKernel.FINISH)
    spec = args.launch_spec(image)
    packed = struct.pack("<4Q3I", _X, _STATE, _OUT, _END, 151936, 200, 3)
    assert spec.kernargs == packed.ljust(image.kernarg_segment_size, b"\0")
    assert (spec.global_threads, spec.local_threads) == (7 * GEMV_LOCAL_THREADS, GEMV_LOCAL_THREADS)
    assert spec.kernel_name == "finish"
    # The whole end-token buffer is declared read, whatever the count.
    end_bytes = kernels.FINISH_MAX_END_TOKENS * 4
    assert spec.read_spans == ((_X, 7 * 151936 * 4), (_STATE, 7 * 16), (_END, end_bytes))
    assert spec.write_spans == ((_STATE, 7 * 16), (_OUT, 7 * 200 * 4))


def test_finish_takes_up_to_eight_end_tokens() -> None:
    assert kernels.FINISH_MAX_END_TOKENS == 8
    for count in (0, 8):
        assert _finish(end_count=count).end_count == count
    for count in (-1, 9):
        with pytest.raises(ValueError, match="end_count"):
            _finish(end_count=count)


def test_embed_and_finish_refuse_bad_sizes_alignment_and_overlap() -> None:
    with pytest.raises(ValueError, match="vocab"):
        _embed(vocab=0)
    with pytest.raises(ValueError, match="hidden"):
        _embed(hidden=0)
    with pytest.raises(ValueError, match="overlaps"):
        _embed(x=_W0 + 128)
    with pytest.raises(ValueError, match="overlaps"):
        _embed(x=_STATE + 8)
    with pytest.raises(ValueError, match="overlaps"):
        _embed(all_done=_STATE + 16)
    with pytest.raises(ValueError, match="overlaps"):
        _embed(all_done=_X + 4)
    with pytest.raises(ValueError, match="vocab"):
        _finish(vocab=0)
    with pytest.raises(ValueError, match="max_new"):
        _finish(max_new=0)
    with pytest.raises(ValueError, match="4-byte"):
        _finish(logits=_X + 2)
    with pytest.raises(ValueError, match="overlaps"):
        _finish(out=_X + 64)
    with pytest.raises(ValueError, match="overlaps"):
        _finish(out=_STATE + 4)
    with pytest.raises(ValueError, match="overlaps"):
        _finish(state=_X + 16)
    with pytest.raises(ValueError, match="overlaps"):
        _finish(out=_END + 4)
    with pytest.raises(ValueError, match="overlaps"):
        _finish(state=_END + 16)


def test_state_kernels_refuse_host_tensors_and_wrong_layouts(compiled: Any) -> None:  # noqa: ANN401, PLR0915 - loaded by path; one check per refusal
    streams = 2
    state = torch.zeros(streams, 4, dtype=torch.int32)
    done = torch.zeros(1, dtype=torch.int32)
    table = torch.zeros(97, 64, dtype=torch.bfloat16)
    x = torch.zeros(streams, 64)
    logits, out = torch.zeros(streams, 97), torch.zeros(streams, 8, dtype=torch.int32)
    end = torch.zeros(kernels.FINISH_MAX_END_TOKENS, dtype=torch.int32)
    with pytest.raises(ValueError, match="chestnut"):
        kernels.embed(compiled, state, done, table, x)
    with pytest.raises(ValueError, match="chestnut"):
        kernels.finish(compiled, logits, state, out, end, end_count=1)
    with pytest.raises(ValueError, match=r"end_tokens must have shape \(8,\)"):
        kernels.finish(compiled, logits, state, out, end[:4], end_count=1)
    with pytest.raises(ValueError, match=r"end_tokens must be torch.int32"):
        kernels.finish(compiled, logits, state, out, end.long(), end_count=1)
    with pytest.raises(ValueError, match=r"state must be torch.int32"):
        kernels.embed(compiled, state.long(), done, table, x)
    with pytest.raises(ValueError, match=r"state must have shape \(2, 4\)"):
        kernels.finish(compiled, logits, state[:, :3], out, end, end_count=1)
    with pytest.raises(ValueError, match=r"out must be torch.int32"):
        kernels.finish(compiled, logits, state, out.long(), end, end_count=1)
    with pytest.raises(ValueError, match=r"out must have shape \(2, 8\)"):
        kernels.finish(compiled, logits, state, out[:1], end, end_count=1)
    with pytest.raises(ValueError, match=r"x must have shape \(2, 64\)"):
        kernels.embed(compiled, state, done, table, x[:, :32])
    dim, kv, heads, slots = 16, 2, 4, 32
    qkv = torch.zeros(streams, (heads + 2 * kv) * dim)
    gain = torch.ones(dim, dtype=torch.bfloat16)
    rope = torch.zeros(slots, dim)
    cache = torch.zeros(streams, slots, kv, dim, dtype=torch.bfloat16)
    o = torch.zeros(streams, heads * dim, dtype=torch.bfloat16)

    def attend(**changes: torch.Tensor) -> None:
        buffers = {
            "qkv": qkv,
            "q_gain": gain,
            "k_gain": gain,
            "cos": rope,
            "sin": rope,
            "state": state,
            "k_cache": cache,
            "v_cache": cache.clone(),
            "o": o,
        } | changes
        kernels.attend(compiled, **buffers, eps=1e-6)

    with pytest.raises(ValueError, match="chestnut"):
        attend()
    with pytest.raises(ValueError, match=r"qkv must have shape \(2, 128\)"):
        attend(qkv=qkv[:, :120])
    with pytest.raises(ValueError, match=r"sin must have shape \(32, 16\)"):
        attend(sin=rope[:16])
    with pytest.raises(ValueError, match=r"v_cache must have shape \(2, 32, 2, 16\)"):
        attend(v_cache=cache[:, :, :1].contiguous())
    with pytest.raises(ValueError, match=r"k_cache must have shape \(2, 32, 2, 16\)"):
        attend(k_cache=cache[:1].contiguous())  # one stream's cache for two streams
    with pytest.raises(ValueError, match=r"k_cache must be torch.bfloat16"):
        attend(k_cache=cache.float())
    with pytest.raises(ValueError, match=r"o must be torch.bfloat16"):
        attend(o=o.float())
    with pytest.raises(ValueError, match=r"k_gain must be torch.bfloat16"):
        attend(k_gain=gain.float())
    with pytest.raises(ValueError, match="contiguous"):
        attend(cos=torch.zeros(dim, slots).T)
