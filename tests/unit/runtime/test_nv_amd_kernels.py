"""AMD kernel text under ``nvcc``: the 16 kernels nanoGPT's FP32 step uses, and the byte launch.

The kernels are built by the AMD modules' own source functions (11 generic dtype signatures,
elementwise ADD and MUL in FP32, two reduce signatures and ``fp32_matmul``; the list is the trace
of three nanoGPT steps on the fake card) and compiled through ``nv_kernels.amd_kernel``. Each must
compile with ``nvcc`` in Docker and carry what ``nvcc`` would silently drop if the compatibility
header lost a mapping: parameter records at the offsets and sizes of the AMD ``struct`` format,
the family's block size as the launch bound, and its shared memory. Those tests skip without the
compiler image unless the cubins are cached.

The refusals run ``NvContext`` on the recorded boot and the stand-in card
(``CHESTNUT_NV_BOOT_TRACE``) and check that nothing reached the card. ``nv_launch`` loads
TinyGrad (its copy), so it is imported inside the tests.
"""

import re
import shutil
import struct
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from chestnut_runtime import (
    amd_generic,
    amd_matmul,
    amd_reduce,
    amd_scatter,
    amd_vector,
    nv_kernels,
)
from chestnut_runtime.amd_generic import AmdGenericOperation, AmdGenericSpec, _Signature
from chestnut_runtime.amd_reduce import _ReduceSignature
from chestnut_runtime.amd_vector import AmdElementwiseDType, AmdElementwiseOperation
from chestnut_runtime.nv_compute import NvLaunchError
from chestnut_runtime.nv_kernels import (
    KERNEL_DIR,
    NvKernelBuildError,
    NvKernelSource,
    amd_kernel,
    compile_kernel,
    kernel_cache_key,
)
from tests.unit.runtime.test_nv_kernels import BUILD_COMMAND, _image_built

F, I64, B = AmdElementwiseDType.FP32, AmdElementwiseDType.INT64, AmdElementwiseDType.BOOL
_PARAMETERS_AT = 0x160  # where nvcc's kernels find their parameters in constants buffer 0
_ONE = (1, 1, 1)


def _fields(fmt: str) -> tuple[tuple[int, int], ...]:
    """Return the (offset, size) of each field of a ``struct`` format with no padding (``<``)."""
    at, fields = 0, list[tuple[int, int]]()
    for count, code in re.findall(r"(\d*)([a-zA-Z])", fmt.lstrip("<")):
        for _ in range(int(count or 1)):
            size = struct.calcsize(f"<{code}")
            fields.append((at, size))
            at += size
    return tuple(fields)


@dataclass(frozen=True, slots=True)
class Family:
    """What the AMD side says of a kernel family: its argument format, block and shared memory."""

    entry: str
    kernargs: str  # the AMD packer's struct format
    by_value: bool  # one struct passed by value (else one parameter per field)
    local_threads: int  # the block size its index arithmetic is written for
    shared_bytes: int  # AMD's LDS for it; 0 for none

    def records(self) -> tuple[tuple[int, int], ...]:
        """Return the records nvcc must write for the AMD bytes to land where they are read."""
        if self.by_value:
            return ((0, struct.calcsize(self.kernargs)),)
        return _fields(self.kernargs)


GENERIC = Family("generic", amd_generic._KERNARG_FORMAT, True, amd_vector._LOCAL_THREADS, 0)
REDUCE = Family(
    "reduce_kernel",
    amd_reduce._KERNARG_FORMAT,
    True,
    amd_reduce.AMD_REDUCE_LOCAL_THREADS,
    amd_reduce.AMD_REDUCE_LDS_BYTES,
)
MATMUL = Family(
    "fp32_matmul",
    amd_matmul._FP32_KERNARG_FORMAT,
    True,
    amd_matmul.FP32_MATMUL_LOCAL_THREADS,
    amd_matmul.FP32_MATMUL_LDS_BYTES,
)
ELEMENTWISE = Family("elementwise", "<QQQIfQQ", False, amd_vector._LOCAL_THREADS, 0)

_GENERIC_SIGNATURES = (  # (out, in0, in1, in2, compute): the trace's 11, most used first
    (F, F, F, F, F),
    (F, B, F, F, F),
    (B, B, B, B, I64),
    (I64, I64, I64, I64, I64),
    (B, F, B, B, F),
    (B, I64, B, B, I64),
    (F, F, I64, F, F),
    (I64, B, I64, I64, I64),
    (B, I64, I64, B, I64),
    (F, I64, F, F, F),
    (B, F, F, B, F),
)
NANOGPT_KERNELS: dict[str, tuple[Family, str]] = {
    **{
        "generic " + " ".join(d.name for d in s): (
            GENERIC,
            amd_generic.generic_kernel_source(_Signature(*s)),
        )
        for s in _GENERIC_SIGNATURES
    },
    "elementwise ADD FP32": (
        ELEMENTWISE,
        amd_vector._elementwise_kernel_source(AmdElementwiseOperation.ADD, dtype=F),
    ),
    "elementwise MUL FP32": (
        ELEMENTWISE,
        amd_vector._elementwise_kernel_source(AmdElementwiseOperation.MUL, dtype=F),
    ),
    "reduce FP32 FP32 FP32": (REDUCE, amd_reduce.reduce_kernel_source(_ReduceSignature(F, F, F))),
    "reduce INT64 BOOL INT64": (
        REDUCE,
        amd_reduce.reduce_kernel_source(_ReduceSignature(I64, B, I64)),
    ),
    "fp32_matmul": (MATMUL, amd_matmul.fp32_matmul_kernel_source()),
}


def _kernel(identity: str) -> NvKernelSource:
    family, source = NANOGPT_KERNELS[identity]
    return amd_kernel(family.entry, source)


def _compiled(kernel: NvKernelSource) -> bytes:
    try:
        return compile_kernel(kernel)
    except NvKernelBuildError as missing:
        pytest.skip(f"{kernel.name} is neither cached nor compilable: {missing}")


def problems(family: Family, kernel: NvKernelSource) -> list[str]:
    """Return what is wrong with ``kernel`` as ``nvcc`` compiled it, against the AMD family."""
    from chestnut_runtime import nv_launch  # noqa: PLC0415 - loads TinyGrad
    from chestnut_runtime.nv_tinygrad import load  # noqa: PLC0415

    checked = nv_launch.checked_cubin(kernel)
    sections = {
        s.name: s for s in load("tinygrad.runtime.support.elf").elf_loader(checked.cubin)[1]
    }
    shared = sections.get(f".nv.shared.{family.entry}")
    found = []
    if checked.params != family.records():
        found.append(f"parameter records {checked.params}, the AMD format's {family.records()}")
    if checked.params and checked.param_bytes != struct.calcsize(family.kernargs):
        found.append(f"a parameter block of {checked.param_bytes} bytes")
    if checked.launch_bound != family.local_threads:
        found.append(f"launch bound {checked.launch_bound}, the family's {family.local_threads}")
    shared_bytes = 0 if shared is None else int(shared.header.sh_size)
    if shared_bytes != family.shared_bytes:
        found.append(f"{shared_bytes} bytes of shared memory, AMD's {family.shared_bytes}")
    return found


# -- the text, the compile and the cache key ---------------------------------------------------
def test_amd_kernel_text_is_one_include_line_then_the_amd_source_unchanged() -> None:
    source = amd_matmul.fp32_matmul_kernel_source()
    kernel = amd_kernel("fp32_matmul", source)
    assert kernel == NvKernelSource(
        "fp32_matmul", (), '#include "chestnut_cuda_compat.cuh"\n' + source
    )
    assert (KERNEL_DIR / "chestnut_cuda_compat.cuh").is_file()  # packaged beside the CUDA kernels


def test_the_cache_key_covers_both_headers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    kernels = tmp_path / "kernels"
    shutil.copytree(nv_kernels.AMD_HEADER.parent, kernels)
    monkeypatch.setattr(nv_kernels, "KERNEL_DIR", kernels / "nv")
    monkeypatch.setattr(nv_kernels, "AMD_HEADER", kernels / "chestnut_common.hip.h")
    kernel = _kernel("generic FP32 FP32 FP32 FP32 FP32")
    first = kernel_cache_key(kernel)
    for header in (kernels / "nv" / "chestnut_cuda_compat.cuh", kernels / "chestnut_common.hip.h"):
        text = header.read_bytes()
        header.write_bytes(text + b"// changed\n")
        assert kernel_cache_key(kernel) != first, header.name
        header.write_bytes(text)
        assert kernel_cache_key(kernel) == first


@pytest.mark.skipif(not _image_built(), reason=f"build the compiler image: {BUILD_COMMAND}")
@pytest.mark.parametrize("identity", sorted(NANOGPT_KERNELS))
def test_each_nanogpt_kernel_compiles_with_amds_layout_block_and_shared_memory(
    identity: str,
) -> None:
    family, _source = NANOGPT_KERNELS[identity]
    assert problems(family, _kernel(identity)) == []


@pytest.mark.skipif(not _image_built(), reason=f"build the compiler image: {BUILD_COMMAND}")
def test_amd_kernel_text_without_the_header_does_not_compile() -> None:
    _family, source = NANOGPT_KERNELS["generic FP32 FP32 FP32 FP32 FP32"]
    with pytest.raises(NvKernelBuildError, match="__builtin_amdgcn_workitem_id_x"):
        compile_kernel(NvKernelSource("generic", (), source))


@pytest.mark.skipif(not _image_built(), reason=f"build the compiler image: {BUILD_COMMAND}")
def test_a_header_without_its_attribute_mapping_compiles_and_the_inspection_catches_it() -> None:
    # The silent trap: nvcc ignores amdgpu_flat_work_group_size and compiles. Only the inspection
    # of the cubin sees that the launch bound is gone.
    header = (KERNEL_DIR / "chestnut_cuda_compat.cuh").read_text()
    kept = [
        line for line in header.splitlines() if "define amdgpu_flat_work_group_size" not in line
    ]
    assert len(kept) == len(header.splitlines()) - 1
    family, source = NANOGPT_KERNELS["fp32_matmul"]
    kernel = NvKernelSource("fp32_matmul", (), "\n".join(kept) + "\n" + source)
    _compiled(kernel)
    found = problems(family, kernel)
    assert found == ["launch bound 0, the family's 256"]


# -- the header's atomic store, which the scatter kernels' text needs ---------------------------
def _scatter_source() -> str:
    signature = amd_scatter.AmdScatterSignature(is_reduce=True, dtype=F)
    return amd_scatter.scatter_kernel_source(signature)


def test_the_scatter_text_stores_its_error_flag_with_the_one_atomic_the_header_maps() -> None:
    # The header maps exactly this: a relaxed store of 1U to the unsigned int error word. If the
    # AMD text ever stored anything else this way, the mapping's reasoning would not cover it.
    for is_reduce, dtype in [(r, d) for r in (False, True) for d in (F, I64, B)]:
        if is_reduce and dtype is B:
            continue
        text = amd_scatter.scatter_kernel_source(amd_scatter.AmdScatterSignature(is_reduce, dtype))
        stores = re.findall(r"__atomic_\w+\([^;]*;", text)
        word = "reinterpret_cast<unsigned int*>(args.error_va)"
        expected = f"__atomic_store_n({word}, 1U, __ATOMIC_RELAXED);"
        assert stores == [expected], (is_reduce, dtype)
        assert "atomic" not in text.replace(expected, "")


@pytest.mark.skipif(not _image_built(), reason=f"build the compiler image: {BUILD_COMMAND}")
def test_the_scatter_text_does_not_compile_without_the_headers_atomic_store() -> None:
    header = (KERNEL_DIR / "chestnut_cuda_compat.cuh").read_text()
    kept = [line for line in header.splitlines() if "define __atomic_store_n" not in line]
    assert len(kept) == len(header.splitlines()) - 1
    kernel = NvKernelSource("scatter_reduce_kernel", (), "\n".join(kept) + "\n" + _scatter_source())
    with pytest.raises(NvKernelBuildError, match="__atomic_store_4"):
        compile_kernel(kernel)


@pytest.mark.skipif(not _image_built(), reason=f"build the compiler image: {BUILD_COMMAND}")
def test_an_atomic_store_with_another_order_does_not_compile_behind_the_header() -> None:
    source = _scatter_source().replace("__ATOMIC_RELAXED", "__ATOMIC_SEQ_CST")
    with pytest.raises(NvKernelBuildError, match="only __ATOMIC_RELAXED stores are mapped"):
        compile_kernel(amd_kernel("scatter_reduce_kernel", source))


# -- launches with a block of bytes, on the stand-in card --------------------------------------
@pytest.fixture
def model_context(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> tuple[Any, Any]:  # noqa: ANN401
    from tests.unit.runtime.test_nv_context import context_on_the_stand_in  # noqa: PLC0415

    return context_on_the_stand_in(monkeypatch, tmp_path)


def _sent_nothing(model: Any, monkeypatch: pytest.MonkeyPatch, *, compiles: bool) -> None:  # noqa: ANN401
    """Fail the test if the dock is used (or the compiler, unless ``compiles``)."""
    from chestnut_runtime import nv_launch  # noqa: PLC0415 - loads TinyGrad

    def untouchable(*_args: object, **_kwargs: object) -> None:
        pytest.fail("the dock or the compiler was used for a launch that is refused")

    for method in (
        "pcie_peek_u32",
        "pcie_poke_u32",
        "pcie_mem_read",
        "pcie_mem_write",
        "sram_arm",
        "sram_fill",
        "sram_write",
        "sram_read_released_by",
        "xdata_read",
    ):
        monkeypatch.setattr(model, method, untouchable)
    if not compiles:
        monkeypatch.setattr(nv_launch, "compile_kernel", untouchable)


def _generic_add(va: int = 0x10000) -> tuple[NvKernelSource, bytes]:
    """Return generic ADD on 64 FP32 values, and its argument bytes as the AMD packer packs them."""
    operand = amd_generic.AmdGenericOperand(va, F, (1,))
    spec = AmdGenericSpec(AmdGenericOperation.ADD, (64,), operand, (operand, operand))
    image = SimpleNamespace(kernarg_segment_size=amd_generic.AMD_GENERIC_KERNARG_SIZE)
    kernel = _kernel("generic FP32 FP32 FP32 FP32 FP32")
    return kernel, amd_generic.generic_kernargs(image, spec)  # ty: ignore[invalid-argument-type]


@pytest.mark.parametrize(
    ("kernel", "args", "error"),
    [
        ("fill_affine", bytes(12), "fill_affine declares its parameters' kinds"),
        (_generic_add()[0], [0x10000] * 25, "generic takes its parameters as one block of bytes"),
        (_generic_add()[0], [], "generic takes its parameters as one block of bytes"),
    ],
    ids=["bytes for a typed kernel", "ints for an untyped one", "no ints for an untyped one"],
)
def test_arguments_of_the_wrong_form_are_refused_before_anything_is_compiled_or_sent(
    model_context: tuple[Any, Any],
    monkeypatch: pytest.MonkeyPatch,
    kernel: str | NvKernelSource,
    args: bytes | list[int],
    error: str,
) -> None:
    context, model = model_context
    _sent_nothing(model, monkeypatch, compiles=False)
    with pytest.raises(NvLaunchError, match=error):
        context.launch(kernel, args, grid=_ONE, block=(64, 1, 1))


@pytest.mark.parametrize(
    "length",
    [199, 201, 256, 0],
    ids=["one short", "one over", "AMD's padded segment", "none"],
)
def test_bytes_that_are_not_nvccs_parameter_block_are_refused_before_anything_is_sent(
    model_context: tuple[Any, Any], monkeypatch: pytest.MonkeyPatch, length: int
) -> None:
    kernel, args = _generic_add()
    _compiled(kernel)
    context, model = model_context
    writes = model.writes
    _sent_nothing(model, monkeypatch, compiles=True)
    given = args.ljust(length, b"\0")[:length]
    with pytest.raises(
        NvLaunchError, match=f"generic: {length} bytes of parameters; nvcc's end at 200"
    ):
        context.launch(kernel, given, grid=_ONE, block=(64, 1, 1))
    assert model.writes == writes
    assert model.launches == []


@pytest.mark.parametrize("block", [(65, 1, 1), (128, 1, 1), (64, 2, 1)], ids=["65", "128", "64x2"])
def test_a_block_past_the_kernels_launch_bound_is_refused_before_anything_is_sent(
    model_context: tuple[Any, Any],
    monkeypatch: pytest.MonkeyPatch,
    block: tuple[int, int, int],
) -> None:
    kernel, args = _generic_add()
    _compiled(kernel)
    context, model = model_context
    writes = model.writes
    _sent_nothing(model, monkeypatch, compiles=True)
    with pytest.raises(NvLaunchError, match=r"generic: block .* a block runs 1 to 64"):
        context.launch(kernel, args, grid=_ONE, block=block)
    assert model.writes == writes
    assert model.launches == []


@pytest.mark.parametrize(
    "block", [(32, 1, 1), (1, 1, 1), (32, 2, 1), (8, 8, 1)], ids=["32", "1", "32x2", "8x8"]
)
def test_a_byte_launch_whose_block_is_not_exactly_the_launch_bound_is_refused(
    model_context: tuple[Any, Any],
    monkeypatch: pytest.MonkeyPatch,
    block: tuple[int, int, int],
) -> None:
    # The AMD kernels hard-code their block size: a smaller block, or the same count of threads
    # in another shape, would compute part of the answer with no error.
    kernel, args = _generic_add()
    _compiled(kernel)
    context, model = model_context
    writes = model.writes
    _sent_nothing(model, monkeypatch, compiles=True)
    with pytest.raises(
        NvLaunchError, match=r"generic: block .* must be its launch bound \(64, 1, 1\)"
    ):
        context.launch(kernel, args, grid=_ONE, block=block)
    assert model.writes == writes
    assert model.launches == []


def test_a_byte_launch_of_a_kernel_with_no_launch_bound_is_refused(
    model_context: tuple[Any, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    # What a kernel built without the header's attribute mapping looks like: no bound to match.
    kernel = NvKernelSource("unbound", (), 'extern "C" __global__ void unbound(unsigned n) {}')
    _compiled(kernel)
    context, model = model_context
    writes = model.writes
    _sent_nothing(model, monkeypatch, compiles=True)
    with pytest.raises(NvLaunchError, match="unbound: no launch bound in the cubin"):
        context.launch(kernel, bytes(4), grid=_ONE, block=(64, 1, 1))
    assert model.writes == writes
    assert model.launches == []


@pytest.mark.parametrize("identity", ["generic FP32 FP32 FP32 FP32 FP32", "elementwise ADD FP32"])
def test_on_the_stand_in_the_bytes_reach_constants_buffer_0_as_they_are(
    model_context: tuple[Any, Any], identity: str
) -> None:
    family, _source = NANOGPT_KERNELS[identity]
    kernel = _kernel(identity)
    context, model = model_context
    seen: list[bytes] = []
    model.register(family.entry, _compiled(kernel), lambda _m, c, _g, _b: seen.append(c))
    va = context.allocate(64 * 4)
    size = struct.calcsize(family.kernargs)
    # Every byte distinct, so a shifted or partly copied block shows.
    args = bytes((i * 7 + 3) & 0xFF for i in range(size))
    if identity.startswith("generic"):
        args = _generic_add(va)[1]
    context.launch(kernel, args, grid=(1, 1, 1), block=(family.local_threads, 1, 1))
    (constants,) = seen
    assert constants[_PARAMETERS_AT : _PARAMETERS_AT + size] == args
    assert struct.unpack_from("<6I", constants) == (family.local_threads, 1, 1, 1, 1, 1)


# -- geometry ----------------------------------------------------------------------------------
def test_amd_geometry_turns_amds_thread_counts_into_cudas_blocks() -> None:
    from chestnut_runtime.nv_launch import amd_geometry  # noqa: PLC0415 - loads TinyGrad

    assert amd_geometry(64, 64) == ((1, 1, 1), (64, 1, 1))
    assert amd_geometry(256 * 300, 256) == ((300, 1, 1), (256, 1, 1))
    spec = AmdGenericSpec(
        AmdGenericOperation.COPY,
        (143,),
        amd_generic.AmdGenericOperand(0x10000, F, (1,)),
        (amd_generic.AmdGenericOperand(0x20000, F, (1,)),),
    )
    assert amd_geometry(amd_generic.generic_global_threads(spec), 64) == ((3, 1, 1), (64, 1, 1))


@pytest.mark.parametrize(
    ("global_threads", "local_threads", "error"),
    [
        (0, 64, "0 threads"),
        (100, 64, "100 threads is not a whole number of blocks of 64"),
        (-64, 64, "-64 threads"),
        (64, 0, "blocks of 0"),
    ],
    ids=["zero", "not a multiple", "negative", "empty block"],
)
def test_amd_geometry_refuses_no_threads_and_a_count_that_is_not_whole_blocks(
    global_threads: int, local_threads: int, error: str
) -> None:
    from chestnut_runtime.nv_launch import amd_geometry  # noqa: PLC0415 - loads TinyGrad

    with pytest.raises(NvLaunchError, match=error):
        amd_geometry(global_threads, local_threads)


# -- the AMD validators, on addresses NvContext.allocate gives ---------------------------------
def test_specs_on_addresses_from_allocate_pass_the_amd_validators(
    model_context: tuple[Any, Any],
) -> None:
    # What the hardware test does before each launch; the AMD validators accept only AMD's
    # range of virtual addresses, which the card's allocations must therefore be in.
    context, _model = model_context
    a, b, c, bias = (context.allocate(64 * 64 * 4) for _ in range(4))
    index = context.allocate(64 * 8)
    operand = amd_generic.AmdGenericOperand
    amd_generic.validate_generic_spec(
        AmdGenericSpec(
            AmdGenericOperation.GATHER,
            (8, 64),
            operand(c, F, (64, 1)),
            (operand(a, F, (0, 1)), operand(index, I64, (1, 0))),
            (1, 0),
            (64, 64, 0, -1),
        )
    )
    amd_reduce.validate_reduce_spec(
        amd_reduce.AmdReduceSpec(
            amd_reduce.AmdReduceOperation.SUM,
            (64,),
            operand(c, F, (1,)),
            operand(a, F, (64,)),
            64,
            1,
        )
    )
    amd_vector._validate_elementwise_arguments(AmdElementwiseOperation.ADD, a, b, c, 4096)
    matrix = amd_matmul.AmdMatmulOperand
    amd_matmul.validate_fp32_matmul_spec(
        amd_matmul.AmdFp32MatmulSpec(
            1,
            64,
            64,
            64,
            matrix(a, (0, 64, 1)),
            matrix(b, (0, 64, 1)),
            matrix(c, (64 * 64, 64, 1)),
            bias_va=bias,
        )
    )
