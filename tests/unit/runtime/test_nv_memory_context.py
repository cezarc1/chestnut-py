"""``NvMemoryContext``: the methods PyTorch calls, answered on the RTX 4090.

Two stand-ins. ``Card`` records every call an ``NvContext`` would get, with nothing needed: it
checks what each ``run_amd_*`` method launches (the bytes, grid and block the AMD path's own
functions give, worked out here independently), the pool, and every refusal before anything is
sent. The recorded boot and ``tests/fakes/nv_card_model.py`` then run a real ``NvContext``
underneath (set ``CHESTNUT_NV_BOOT_TRACE``; the launch also needs the kernel compiled or cached).
``nv_memory_context`` imports ``nv_context``, which loads TinyGrad (its copy).
"""

import inspect
import re
import struct
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from typing_extensions import override

from chestnut_runtime import amd_generic, amd_matmul, amd_reduce, amd_vector
from chestnut_runtime.amd_generic import AmdGenericOperand, AmdGenericOperation, AmdGenericSpec
from chestnut_runtime.amd_matmul import AmdFp32MatmulSpec, AmdMatmulOperand
from chestnut_runtime.amd_reduce import AmdReduceOperation, AmdReduceSpec
from chestnut_runtime.amd_vector import AmdElementwiseDType, AmdElementwiseOperation
from chestnut_runtime.amd_vm import VIRTUAL_ADDRESS_BASE
from chestnut_runtime.memory_context import (
    AllocationNotFoundError,
    MemoryAccessBoundsError,
    MemoryContext,
)
from chestnut_runtime.nv_compute import NvLaunchError
from chestnut_runtime.nv_context import NvContextError
from chestnut_runtime.nv_kernels import NvKernelSource, amd_kernel
from chestnut_runtime.nv_memory_context import NvMemoryContext, NvUnsupportedError

F, F16, BF16 = AmdElementwiseDType.FP32, AmdElementwiseDType.FP16, AmdElementwiseDType.BF16
I64, B = AmdElementwiseDType.INT64, AmdElementwiseDType.BOOL
PAGE = 0x1000
_ROOT = Path(__file__).resolve().parents[3]
# The launch bounds nvcc records for the families (test_nv_amd_kernels and test_nv_family_calls
# check each cubin).
BOUNDS = {
    "generic": 64,
    "elementwise": 64,
    "reduce_kernel": 256,
    "fp32_matmul": 256,
    "sort_kernel": 256,
    "scan_kernel": 256,
    "compact_kernel": 64,
    "scatter_src_kernel": 32,
    "scatter_reduce_kernel": 32,
    "im2col_kernel": 256,
    "col2im_kernel": 256,
    "gcnl_to_nchw_kernel": 256,
    "nchw_to_gcnl_kernel": 256,
    "avg_pool2d_forward_kernel": 256,
    "avg_pool2d_backward_kernel": 256,
    "adaptive_avg_pool2d_forward_kernel": 256,
    "adaptive_avg_pool2d_backward_kernel": 256,
}


class Card:
    """What ``NvMemoryContext`` asks of an ``NvContext``, recorded; page-rounded allocations.

    Its queue is a count: ``flush`` records how many it would send, and the calls ``NvContext``
    flushes before (``free``, ``write_va``, ``read_va_into``, ``synchronize``, ``close``) flush
    here too; ``discard`` drops it, sending nothing.
    """

    device_name = "NVIDIA GeForce RTX 4080"  # what NvContext reads from the PCI ID

    def __init__(self) -> None:
        self.sent: list[tuple[Any, ...]] = []
        self.memory: dict[int, bytearray] = {}
        self.next_va = VIRTUAL_ADDRESS_BASE
        self.broken = ""
        self.queued = 0
        self.closed = False  # NvContext.closed: set by close, or at interpreter exit

    def usable(self) -> None:
        if self.broken:
            msg = f"reset the card before using it again: {self.broken}"
            raise NvLaunchError(msg)

    def flush(self) -> None:
        self.usable()
        if self.queued:
            self.sent.append(("flush", self.queued))
            self.queued = 0

    def synchronize(self) -> None:
        self.flush()

    def allocate(self, nbytes: int) -> int:
        self.usable()
        self.sent.append(("allocate", nbytes))
        va, self.next_va = self.next_va, self.next_va + -(-nbytes // PAGE) * PAGE + PAGE
        self.memory[va] = bytearray(nbytes)
        return va

    def free(self, va: int) -> None:
        self.flush()
        self.sent.append(("free", va))
        del self.memory[va]

    def _at(self, va: int) -> tuple[bytearray, int]:
        base = max(b for b in self.memory if b <= va)
        return self.memory[base], va - base

    def write_va(self, va: int, data: bytes) -> None:
        self.flush()
        self.sent.append(("write", va, bytes(data)))
        memory, at = self._at(va)
        memory[at : at + len(data)] = data

    def read_va_into(self, va: int, buffer: bytearray) -> int:
        self.flush()
        self.sent.append(("read", va, len(buffer)))
        memory, at = self._at(va)
        buffer[:] = memory[at : at + len(buffer)]
        return len(buffer)

    def launch_bound(self, kernel: NvKernelSource) -> tuple[int, int, int]:
        self.sent.append(("bound", kernel.name))
        return (BOUNDS[kernel.name], 1, 1)

    def enqueue(
        self,
        kernel: NvKernelSource,
        args: bytes,
        *,
        grid: tuple[int, int, int],
        block: tuple[int, int, int],
    ) -> None:
        self.usable()
        self.sent.append(("enqueue", kernel, args, grid, block))
        self.queued += 1

    def read_telemetry(self) -> str:
        self.usable()
        return "telemetry"

    def discard(self) -> None:
        self.queued = 0  # NvContext.discard: the queue dropped, nothing sent

    def close(self) -> None:
        try:  # NvContext.close: what is queued is flushed first, the reset follows regardless
            if self.queued:
                self.flush()
        finally:
            self.sent.append(("close",))
            self.closed = True

    def launches(self) -> list[tuple[Any, ...]]:
        return [s for s in self.sent if s[0] == "enqueue"]


@pytest.fixture
def card() -> Card:
    return Card()


@pytest.fixture
def gpu(card: Card) -> NvMemoryContext:
    return NvMemoryContext.on(card)  # ty: ignore[invalid-argument-type]


def _segment(size: int) -> Any:  # noqa: ANN401 - stands in for AmdKernelImage
    return SimpleNamespace(kernarg_segment_size=size)


def _sent_nothing_after(card: Card, before: int) -> None:
    assert card.sent[before:] == []


# -- each family's launch is the AMD path's ---------------------------------------------------
def test_run_amd_generic_launches_the_amd_bytes_grid_and_block_for_its_signature(
    card: Card, gpu: NvMemoryContext
) -> None:
    # 3 x 5 x 7 with the input read transposed: no two dimensions coalesce.
    out, a, b = (gpu.allocate(105 * 4) for _ in range(3))
    card.sent.clear()
    sizes = (3, 5, 7)
    output = (out, F, (35, 7, 1))
    inputs = ((a, F, (1, 3, 15)), (b, F, (0, 7, 1)))
    gpu.run_amd_generic(int(AmdGenericOperation.ADD), sizes, output, inputs, (0.5, 0))
    spec = amd_generic.coalesce_generic_spec(
        AmdGenericSpec(
            AmdGenericOperation.ADD,
            sizes,
            AmdGenericOperand(*output),
            tuple(AmdGenericOperand(*i) for i in inputs),
            (0.5, 0),
            (0, 0, 0, -1),
        )
    )
    assert len(spec.sizes) == 3  # nothing coalesced
    source = amd_generic.generic_kernel_source(amd_generic.generic_signature(spec))
    args = amd_generic.generic_kernargs(_segment(amd_generic.AMD_GENERIC_KERNARG_SIZE), spec)
    threads = amd_generic.generic_global_threads(spec)
    assert card.sent == [
        ("bound", "generic"),
        ("enqueue", amd_kernel("generic", source), args, (threads // 64, 1, 1), (64, 1, 1)),
    ]
    assert len(args) == 200


def test_run_amd_elementwise_launches_the_amd_bytes_grid_and_block(
    card: Card, gpu: NvMemoryContext
) -> None:
    a, b, out = (gpu.allocate(200 * 4) for _ in range(3))
    card.sent.clear()
    gpu.run_amd_elementwise(AmdElementwiseOperation.ADD, a, b, out, 200, -1.0)
    source = amd_vector._elementwise_kernel_source(AmdElementwiseOperation.ADD, dtype=F)
    args = struct.pack("<QQQIfQQ", a, b, out, 200, -1.0, 0, 0)
    assert card.sent == [
        ("bound", "elementwise"),
        ("enqueue", amd_kernel("elementwise", source), args, (4, 1, 1), (64, 1, 1)),
    ]


def test_run_amd_reduce_launches_the_amd_bytes_grid_and_block(
    card: Card, gpu: NvMemoryContext
) -> None:
    out, source = gpu.allocate(15 * 4), gpu.allocate(300 * 15 * 4)
    card.sent.clear()
    gpu.run_amd_reduce(
        int(AmdReduceOperation.SUM), (5, 3), (out, F, (1, 5)), (source, F, (3, 1)), 300, 15
    )
    spec = amd_reduce.coalesce_reduce_spec(
        AmdReduceSpec(
            AmdReduceOperation.SUM,
            (5, 3),
            AmdGenericOperand(out, F, (1, 5)),
            AmdGenericOperand(source, F, (3, 1)),
            300,
            15,
        )
    )
    text = amd_reduce.reduce_kernel_source(amd_reduce.reduce_signature(spec))
    args = amd_reduce.reduce_kernargs(_segment(amd_reduce.AMD_REDUCE_KERNARG_SIZE), spec)
    assert amd_reduce.reduce_launch(spec) == (15 * 256, 256)
    assert card.sent == [
        ("bound", "reduce_kernel"),
        ("enqueue", amd_kernel("reduce_kernel", text), args, (15, 1, 1), (256, 1, 1)),
    ]


def test_run_amd_fp32_matmul_launches_the_amd_bytes_grid_and_block(
    card: Card, gpu: NvMemoryContext
) -> None:
    a, b, c, bias = (gpu.allocate(n * 4) for n in (768 * 128, 128 * 384, 768 * 384, 384))
    card.sent.clear()
    sizes = (1, 768, 384, 128)
    strides = ((0, 128, 1), (0, 1, 128), (294912, 384, 1))
    gpu.run_amd_fp32_matmul(
        sizes, (a, strides[0]), (b, strides[1]), (c, strides[2]), bias_va=bias, bias_stride=1
    )
    spec = AmdFp32MatmulSpec(
        *sizes, *(AmdMatmulOperand(*o) for o in zip((a, b, c), strides, strict=True)), bias, 1
    )
    args = amd_matmul.fp32_matmul_kernargs(_segment(amd_matmul.FP32_MATMUL_KERNARG_SIZE), spec)
    kernel = amd_kernel("fp32_matmul", amd_matmul.fp32_matmul_kernel_source())
    assert amd_matmul.fp32_matmul_launch(spec) == (12 * 6 * 256, 256)  # several tiles in m and n
    assert card.sent == [
        ("bound", "fp32_matmul"),
        ("enqueue", kernel, args, (72, 1, 1), (256, 1, 1)),
    ]


def test_one_signature_is_built_and_compiled_once_whatever_its_opcode(
    card: Card, gpu: NvMemoryContext
) -> None:
    out, a = gpu.allocate(64 * 4), gpu.allocate(64 * 4)
    card.sent.clear()
    for op in (AmdGenericOperation.EXP, AmdGenericOperation.SQRT, AmdGenericOperation.EXP):
        gpu.run_amd_generic(int(op), (64,), (out, F, (1,)), ((a, F, (1,)),))
    launches = card.launches()
    assert [s for s in card.sent if s[0] == "bound"] == [("bound", "generic")]
    assert len({id(launch[1]) for launch in launches}) == 1  # the same kernel object each time
    gpu.run_amd_generic(int(AmdGenericOperation.COPY), (32,), (out, I64, (1,)), ((a, F, (1,)),))
    assert [s for s in card.sent if s[0] == "bound"] == [("bound", "generic")] * 2


def test_a_launch_bound_that_is_not_one_dimensional_or_absent_is_refused(
    card: Card, monkeypatch: pytest.MonkeyPatch
) -> None:
    for bound in (None, (32, 2, 1)):
        monkeypatch.setattr(card, "launch_bound", lambda _kernel, b=bound: b)
        fresh = NvMemoryContext.on(card)  # ty: ignore[invalid-argument-type]
        out, a = fresh.allocate(64 * 4), fresh.allocate(64 * 4)
        with pytest.raises(NvLaunchError, match="generic: launch bound"):
            fresh.run_amd_generic(
                int(AmdGenericOperation.EXP), (64,), (out, F, (1,)), ((a, F, (1,)),)
            )
    assert card.launches() == []


# -- Review Focus 1: a zero-element call ------------------------------------------------------
def _zero_calls(gpu: NvMemoryContext, va: int) -> dict[str, Any]:
    return {
        "generic": lambda: gpu.run_amd_generic(
            int(AmdGenericOperation.EXP), (0, 4), (va, F, (4, 1)), ((va, F, (4, 1)),)
        ),
        "elementwise": lambda: gpu.run_amd_elementwise(AmdElementwiseOperation.ADD, va, va, va, 0),
        "reduce": lambda: gpu.run_amd_reduce(
            int(AmdReduceOperation.SUM), (0,), (va, F, (1,)), (va + 64, F, (1,)), 4, 1
        ),
        "fp32_matmul": lambda: gpu.run_amd_fp32_matmul(
            (1, 0, 4, 4), (va, (0, 4, 1)), (va, (0, 4, 1)), (va + 128, (0, 4, 1))
        ),
    }


def _amd_zero_refusals(va: int) -> dict[str, Any]:
    """Return the AMD path's own validators on the same calls (MemoryContext calls them first)."""
    return {
        "generic": lambda: amd_generic.validate_generic_spec(
            AmdGenericSpec(
                AmdGenericOperation.EXP,
                (0, 4),
                AmdGenericOperand(va, F, (4, 1)),
                (AmdGenericOperand(va, F, (4, 1)),),
            )
        ),
        "elementwise": lambda: amd_vector._elementwise_operands(
            AmdElementwiseOperation.ADD, va, va, va, 0
        ),
        "reduce": lambda: amd_reduce.validate_reduce_spec(
            AmdReduceSpec(
                AmdReduceOperation.SUM,
                (0,),
                AmdGenericOperand(va, F, (1,)),
                AmdGenericOperand(va + 64, F, (1,)),
                4,
                1,
            )
        ),
        "fp32_matmul": lambda: amd_matmul.validate_fp32_matmul_spec(
            AmdFp32MatmulSpec(
                1,
                0,
                4,
                4,
                AmdMatmulOperand(va, (0, 4, 1)),
                AmdMatmulOperand(va, (0, 4, 1)),
                AmdMatmulOperand(va + 128, (0, 4, 1)),
            )
        ),
    }


@pytest.mark.parametrize("family", ["generic", "elementwise", "reduce", "fp32_matmul"])
def test_a_zero_element_call_is_refused_as_the_amd_path_refuses_it_with_nothing_sent(
    card: Card, gpu: NvMemoryContext, family: str
) -> None:
    va = gpu.allocate(PAGE)
    before = len(card.sent)
    with pytest.raises(ValueError, match=r".") as amd:
        _amd_zero_refusals(va)[family]()
    with pytest.raises(ValueError, match=r".") as nv:
        _zero_calls(gpu, va)[family]()
    assert (type(nv.value), str(nv.value)) == (type(amd.value), str(amd.value))
    _sent_nothing_after(card, before)


def test_an_empty_sum_launches_one_block_per_output_as_the_amd_path_does(
    card: Card, gpu: NvMemoryContext
) -> None:
    # extent 0: SUM writes 0 to each output (AMD launches it too); never a zero grid.
    out, source = gpu.allocate(4 * 4), gpu.allocate(4 * 4)
    gpu.run_amd_reduce(int(AmdReduceOperation.SUM), (4,), (out, F, (1,)), (source, F, (1,)), 0, 1)
    ((_, _kernel, _args, grid, block),) = card.launches()
    assert (grid, block) == ((4, 1, 1), (256, 1, 1))


# -- Review Focus 3: no kernel for that dtype or operation ------------------------------------
@pytest.mark.parametrize(
    ("call", "names"),
    [
        (
            lambda g, va: g.run_amd_generic(
                int(AmdGenericOperation.ADD),
                (8,),
                (va, F16, (1,)),
                ((va, F16, (1,)), (va, F16, (1,))),
            ),
            ("run_amd_generic", "ADD", "float16"),
        ),
        (
            lambda g, va: g.run_amd_generic(
                int(AmdGenericOperation.COPY), (8,), (va + 64, F, (1,)), ((va, BF16, (1,)),)
            ),
            ("run_amd_generic", "COPY", "bfloat16"),
        ),
        (
            lambda g, va: g.run_amd_elementwise(
                AmdElementwiseOperation.ADD, va, va, va, 8, 1.0, F16
            ),
            ("run_amd_elementwise", "ADD", "float16"),
        ),
        (
            lambda g, va: g.run_amd_elementwise(
                AmdElementwiseOperation.ADD, va, va, va, 8, 1.0, I64
            ),
            ("run_amd_elementwise", "ADD", "int64"),
        ),
        (
            lambda g, va: g.run_amd_elementwise(
                AmdElementwiseOperation.RELU, va, None, va, 8, 1.0, F16
            ),
            ("run_amd_elementwise", "RELU", "float16"),
        ),
        (
            lambda g, va: g.run_amd_reduce(
                int(AmdReduceOperation.SUM), (2,), (va, F, (1,)), (va + 64, BF16, (1,)), 4, 2
            ),
            ("run_amd_reduce", "SUM", "bfloat16"),
        ),
    ],
    ids=[
        "generic FP16",
        "generic BF16 input",
        "elementwise FP16",
        "elementwise INT64",
        "RELU FP16",
        "reduce BF16",
    ],
)
def test_a_dtype_or_operation_with_no_kernel_here_is_one_error_naming_it_and_the_card(
    card: Card,
    gpu: NvMemoryContext,
    call: Any,  # noqa: ANN401 - a parametrized lambda
    names: tuple[str, ...],
) -> None:
    va = gpu.allocate(PAGE)
    before = len(card.sent)
    with pytest.raises(NvUnsupportedError) as raised:
        call(gpu, va)
    for name in (*names, "NVIDIA cards"):
        assert name in str(raised.value)
    _sent_nothing_after(card, before)


# -- the pool -----------------------------------------------------------------------------------
def test_a_freed_block_is_reused_by_the_next_allocate_of_its_page_size_with_nothing_sent(
    card: Card, gpu: NvMemoryContext
) -> None:
    va = gpu.allocate(100)
    assert card.sent == [("allocate", PAGE)]  # rounded up to the card's page
    gpu.free(va)
    assert gpu.allocate(4000) == va  # the same page size: the same block
    gpu.free(va)
    other = gpu.allocate(PAGE + 1)
    assert other != va
    assert card.sent == [("allocate", PAGE), ("allocate", 2 * PAGE)]
    gpu.free(other)


def test_empty_cache_unmaps_the_pooled_blocks_and_the_next_allocate_maps_a_new_one(
    card: Card, gpu: NvMemoryContext
) -> None:
    kept, pooled, pooled_too = gpu.allocate(8), gpu.allocate(8), gpu.allocate(3 * PAGE)
    gpu.free(pooled)
    gpu.free(pooled_too)
    card.sent.clear()
    gpu.empty_cache()
    assert sorted(card.sent) == sorted([("free", pooled), ("free", pooled_too)])
    card.sent.clear()
    gpu.empty_cache()
    assert card.sent == []
    assert gpu.allocate(8) not in (kept, pooled)
    assert card.sent == [("allocate", PAGE)]


def test_a_double_free_and_an_unknown_free_raise_as_memory_context_does(
    card: Card, gpu: NvMemoryContext
) -> None:
    va = gpu.allocate(8)
    gpu.free(va)
    for wrong in (va, va + 8, 0x1234):
        with pytest.raises(AllocationNotFoundError, match=f"0x{wrong:X}"):
            gpu.free(wrong)
    assert card.sent == [("allocate", PAGE)]


@pytest.mark.parametrize(
    ("nbytes", "error", "message"),
    [
        (0, ValueError, "nbytes must be positive for allocation"),
        (-1, ValueError, "nbytes must be nonnegative, got -1"),
        (True, TypeError, "nbytes must be an integer, got bool"),
        (1.0, TypeError, "nbytes must be an integer, got float"),
    ],
)
def test_allocate_refuses_what_memory_context_refuses_in_its_words(
    card: Card,
    gpu: NvMemoryContext,
    nbytes: Any,  # noqa: ANN401 - a wrong type on purpose
    error: type[Exception],
    message: str,
) -> None:
    with pytest.raises(error) as raised:
        gpu.allocate(nbytes)
    assert str(raised.value) == message  # MemoryContext._validate_size and allocate's own
    assert card.sent == []


def test_open_hands_its_timeout_to_the_launch_wait_and_refuses_a_bad_one_unopened(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from chestnut_runtime import nv_context, nv_memory_context  # noqa: PLC0415

    opened: list[float] = []

    def stand_in_open(*, timeout: float) -> Card:
        opened.append(timeout)
        return Card()

    monkeypatch.setattr(nv_memory_context.NvContext, "open", stand_in_open)
    NvMemoryContext.open()
    NvMemoryContext.open(timeout=60.0)
    # MemoryContext.open's default, and the value given: the wait for a launch's completion.
    assert opened == [1.0, 60.0]
    assert inspect.signature(NvMemoryContext.open).parameters["timeout"].default == (
        inspect.signature(MemoryContext.open).parameters["timeout"].default
    )
    monkeypatch.undo()

    def untouchable() -> None:
        pytest.fail("the dock was looked for")

    monkeypatch.setattr(nv_context, "discover_usb_devices", untouchable)
    for bad, error in ((0, ValueError), (-2.0, ValueError), (True, TypeError)):
        with pytest.raises(error, match="timeout"):
            NvMemoryContext.open(timeout=bad)


class Blocking(Card):
    """A card whose enqueue holds until released, as a call to the card frees the GIL."""

    def __init__(self) -> None:
        super().__init__()
        self.inside, self.release = threading.Event(), threading.Event()

    @override
    def enqueue(self, *args: Any, **kwargs: Any) -> None:
        self.sent.append(("enqueue begins",))
        self.inside.set()
        assert self.release.wait(10), "the test never released the enqueue"
        super().enqueue(*args, **kwargs)


def test_a_second_thread_waits_for_a_call_in_progress_and_the_tables_stay_whole() -> None:
    # PyTorch runs backward on its own thread and the bridge holds only the GIL, which USB I/O
    # releases. Without the lock the second thread's allocate and free would land between
    # "enqueue begins" and the enqueue, and its free could delete another block's entry.
    card = Blocking()
    gpu = NvMemoryContext.on(card)  # ty: ignore[invalid-argument-type]
    out, a = gpu.allocate(64 * 4), gpu.allocate(64 * 4)
    spare = gpu.allocate(PAGE)
    gpu.free(spare)
    done = threading.Event()
    errors: list[BaseException] = []

    def launching() -> None:
        try:
            gpu.run_amd_generic(
                int(AmdGenericOperation.EXP), (64,), (out, F, (1,)), ((a, F, (1,)),)
            )
        except BaseException as error:  # noqa: BLE001 - reported by the test below
            errors.append(error)

    def allocating() -> None:
        try:
            for _ in range(50):
                gpu.free(gpu.allocate(PAGE))
            gpu.free(gpu.allocate(3 * PAGE))
        except BaseException as error:  # noqa: BLE001 - reported by the test below
            errors.append(error)
        done.set()

    first = threading.Thread(target=launching)
    first.start()
    assert card.inside.wait(10)
    second = threading.Thread(target=allocating)
    second.start()
    # With the lock the second thread cannot finish while the launch is held; without it, it can.
    finished_inside = done.wait(0.5)
    card.release.set()
    first.join(10)
    second.join(10)
    assert errors == []
    assert not finished_inside, "another thread's calls ran inside a launch in progress"
    kinds = [s[0] for s in card.sent]
    begins = kinds.index("enqueue begins")
    assert kinds[begins + 1] == "enqueue"  # nothing between a call's start and its end
    assert gpu._pool._bases == sorted(gpu._pool._live)
    pooled = [va for blocks in gpu._pool._pooled.values() for va in blocks]
    # Every block the card mapped is live or pooled, once: none lost, none handed out twice.
    assert sorted([*gpu._pool._live, *pooled]) == sorted(card.memory)
    assert set(gpu._pool._live) == {out, a}


def test_spans_are_measured_against_the_bytes_asked_for_not_the_page(
    card: Card, gpu: NvMemoryContext
) -> None:
    va = gpu.allocate(10)
    gpu.write_va(va, bytes(range(10)))
    assert gpu.read_va(va + 2, 8) == bytes(range(2, 10))
    before = len(card.sent)
    with pytest.raises(MemoryAccessBoundsError):
        gpu.write_va(va + 2, bytes(9))
    with pytest.raises(MemoryAccessBoundsError):
        gpu.read_va_into(va, bytearray(11))
    with pytest.raises(AllocationNotFoundError):
        gpu.read_va(va + 10, 1)
    gpu.free(va)
    with pytest.raises(AllocationNotFoundError):  # a pooled block is nobody's
        gpu.read_va(va, 1)
    _sent_nothing_after(card, before)


def test_a_launch_naming_memory_outside_every_live_allocation_is_refused_before_it_is_sent(
    card: Card, gpu: NvMemoryContext
) -> None:
    out, a = gpu.allocate(64 * 4), gpu.allocate(64 * 4)
    pooled = gpu.allocate(64 * 4)
    gpu.free(pooled)
    before = len(card.sent)
    op = int(AmdGenericOperation.EXP)
    with pytest.raises(MemoryAccessBoundsError):
        gpu.run_amd_generic(op, (65,), (out, F, (1,)), ((a, F, (1,)),))
    with pytest.raises(AllocationNotFoundError):
        gpu.run_amd_generic(op, (64,), (out, F, (1,)), ((pooled, F, (1,)),))
    with pytest.raises(AllocationNotFoundError):
        gpu.run_amd_elementwise(AmdElementwiseOperation.MUL, a, pooled, out, 64)
    with pytest.raises(AllocationNotFoundError):
        gpu.run_amd_reduce(
            int(AmdReduceOperation.SUM), (1,), (pooled, F, (1,)), (a, F, (1,)), 64, 1
        )
    with pytest.raises(AllocationNotFoundError):
        gpu.run_amd_fp32_matmul((1, 8, 8, 8), (a, (0, 8, 1)), (a, (0, 8, 1)), (pooled, (64, 8, 1)))
    _sent_nothing_after(card, before)


def test_free_then_reuse_of_a_block_a_queued_launch_names_sends_nothing(
    card: Card, gpu: NvMemoryContext
) -> None:
    # Review Focus 4, the part that is this class's: free only pools the block (no card traffic,
    # no flush, its mapping kept) and the next allocate of its size takes it back, sending
    # nothing. That the queued launch then runs before the next owner's work is NvContext's
    # order, checked on the stand-in card: test_nv_queue's
    # test_free_and_reuse_between_queued_launches_give_the_results_of_the_calls_in_order.
    out, a = gpu.allocate(64 * 4), gpu.allocate(64 * 4)
    gpu.run_amd_generic(int(AmdGenericOperation.EXP), (64,), (out, F, (1,)), ((a, F, (1,)),))
    sent = len(card.sent)
    gpu.free(a)
    assert gpu.allocate(64 * 4) == a
    assert (card.sent[sent:], card.queued) == ([], 1)


# -- Review Focus 5: after a failed flush, until the card is reset -----------------------------
def test_after_a_failed_flush_every_call_is_refused_and_close_still_closes(
    card: Card, gpu: NvMemoryContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    out, a, spare = gpu.allocate(64 * 4), gpu.allocate(64 * 4), gpu.allocate(8)
    gpu.free(spare)  # pooled: allocate could hand it out without asking the card

    def fails() -> None:
        card.broken = "a flush of 1 launch (generic to generic): the last's release was not seen"
        card.queued = 0  # NvQueue.flush empties its queue however the flush ends
        msg = "generic: completion value 0x0 after 1 s"
        raise NvLaunchError(msg)

    gpu.run_amd_generic(int(AmdGenericOperation.EXP), (64,), (out, F, (1,)), ((a, F, (1,)),))
    monkeypatch.setattr(card, "flush", fails)
    with pytest.raises(NvLaunchError, match="completion value"):
        gpu.synchronize()
    before = len(card.sent)
    for call in (
        lambda: gpu.allocate(8),
        lambda: gpu.free(out),
        lambda: gpu.write_va(out, b"x"),
        lambda: gpu.read_va(out, 1),
        gpu.empty_cache,
        gpu.synchronize,
        gpu.query,
        gpu.record_event,
        lambda: gpu.event_query(0),
        lambda: gpu.event_wait(0),
        gpu.read_telemetry,
        lambda: gpu.run_amd_elementwise(AmdElementwiseOperation.ADD, a, a, out, 64),
    ):
        with pytest.raises(NvLaunchError, match="reset the card"):
            call()
    _sent_nothing_after(card, before)
    gpu.close()
    assert card.sent[-1] == ("close",)


# -- the rest of the interface -----------------------------------------------------------------
@pytest.mark.parametrize(
    "call", ["synchronize", "query", "record_event", "event_query", "event_wait"]
)
def test_synchronize_query_and_events_flush_the_queue_before_they_answer(
    card: Card, gpu: NvMemoryContext, call: str
) -> None:
    out, a = gpu.allocate(64 * 4), gpu.allocate(64 * 4)
    gpu.run_amd_generic(int(AmdGenericOperation.EXP), (64,), (out, F, (1,)), ((a, F, (1,)),))
    if call.startswith("event"):  # a bad token is refused before anything is flushed
        with pytest.raises(ValueError, match="event token must be 0"):
            getattr(gpu, call)(1)
        assert card.queued == 1
    answer = getattr(gpu, call)(*([0] if call.startswith("event") else []))
    assert answer == {"query": True, "record_event": 0, "event_query": True}.get(call)
    assert card.sent[-1] == ("flush", 1)


def test_synchronization_and_events_send_nothing_when_nothing_is_queued(
    card: Card, gpu: NvMemoryContext
) -> None:
    gpu.synchronize()
    assert gpu.query() is True
    assert gpu.record_event() == 0
    assert gpu.event_query(0) is True
    gpu.event_wait(0)
    for token in (1, True, -1):
        with pytest.raises(ValueError, match="event token must be 0"):
            gpu.event_query(token)
        with pytest.raises(ValueError, match="event token must be 0"):
            gpu.event_wait(token)
    assert gpu.is_capturing() is False
    gpu.refuse_in_capture("query")
    assert gpu.read_telemetry() == "telemetry"
    assert gpu.device_name == card.device_name == "NVIDIA GeForce RTX 4080"
    assert card.sent == []


def test_close_closes_the_card_once_and_frees_of_live_buffers_after_it_are_silent(
    card: Card, gpu: NvMemoryContext
) -> None:
    live, pooled = gpu.allocate(8), gpu.allocate(8)
    gpu.free(pooled)
    with gpu:
        pass
    gpu.close()
    assert card.sent.count(("close",)) == 1
    gpu.free(live)  # PyTorch releasing a tensor after the context: nothing to do, nothing sent
    with pytest.raises(NvContextError, match="closed"):
        gpu.free(live)  # once
    for call in (lambda: gpu.allocate(8), gpu.synchronize, lambda: gpu.free(pooled)):
        with pytest.raises(NvContextError, match="closed"):
            call()


def test_leaving_a_with_normally_flushes_then_closes_and_by_an_error_drops_the_queue(
    card: Card, gpu: NvMemoryContext
) -> None:
    va = gpu.allocate(PAGE)
    with gpu:
        gpu.run_amd_elementwise(AmdElementwiseOperation.RELU, va, None, va, 8)
        card.sent.clear()
    assert card.sent == [("flush", 1), ("close",)]

    card, raising = Card(), "the body's own error"
    gpu = NvMemoryContext.on(card)  # ty: ignore[invalid-argument-type]
    va = gpu.allocate(PAGE)

    def body() -> None:
        with gpu:
            gpu.run_amd_elementwise(AmdElementwiseOperation.RELU, va, None, va, 8)
            card.sent.clear()
            raise RuntimeError(raising)

    with pytest.raises(RuntimeError, match=raising):
        body()
    assert card.sent == [("close",)]  # nothing queued was sent, and the card still closed
    assert card.closed


def test_a_card_closed_under_the_context_at_exit_makes_late_frees_silent_once(
    card: Card, gpu: NvMemoryContext
) -> None:
    # nv_context closes the NvContext at interpreter exit; PyTorch may free a tensor after that.
    live, pooled = gpu.allocate(8), gpu.allocate(8)
    gpu.free(pooled)
    card.close()  # as nv_context's exit function does, under the context
    card.sent.clear()
    gpu.free(live)  # forgotten: the reset took it
    assert card.sent == []
    for call in (lambda: gpu.free(live), lambda: gpu.allocate(8), gpu.synchronize):
        with pytest.raises(NvContextError, match="closed"):
            call()
    gpu.close()  # the context's own close after it sends nothing more
    assert card.sent == []


def _bridge_methods() -> list[str]:
    text = (_ROOT / "src/chestnut_py/native/context_bridge.hpp").read_text(encoding="utf-8")
    block = re.search(r"inline void set_context\(.*?\{(.*?)\}\)", text, re.DOTALL)
    assert block is not None
    names = [str(name) for name in re.findall(r'"(\w+)"', block.group(1))]
    assert "run_amd_generic" in names
    return names


def _graph_methods() -> list[str]:
    """Return what the bridge's graph capture (``native/graph.hpp``) calls on the context."""
    text = (_ROOT / "src/chestnut_py/native/graph.hpp").read_text(encoding="utf-8")
    names = sorted({str(name) for name in re.findall(r'context\.attr\("(\w+)"\)', text)})
    assert "graph_capture_begin" in names
    return names


def _protocol_methods() -> list[str]:
    text = (_ROOT / "src/chestnut_py/_protocol.py").read_text(encoding="utf-8")
    protocol = text.split("class MemoryContext(Protocol):")[1].split("\nclass ")[0]
    return [str(name) for name in re.findall(r"    def (\w+)\(", protocol)]


WORKING = frozenset(
    {
        "allocate",
        "free",
        "write_va",
        "read_va",
        "read_va_into",
        "empty_cache",
        "read_telemetry",
        "synchronize",
        "record_event",
        "event_query",
        "event_wait",
        "query",
        "is_capturing",
        "refuse_in_capture",
        "run_amd_generic",
        "run_amd_elementwise",
        "run_amd_reduce",
        "run_amd_fp32_matmul",
        "run_amd_random",  # nv_elementwise_calls
        "run_amd_sort",  # nv_coverage_calls
        "run_amd_matmul",  # nv_elementwise_calls, as the rest
        "run_amd_row_add",
        "run_amd_column_sum",
        "run_amd_conv2d",
        "run_amd_max_pool",
        "run_amd_max_pool_with_indices",
        "run_amd_avg_pool",
        "run_amd_batch_norm",
        "run_amd_spec_operation",
        "run_amd_scan",  # nv_coverage_calls, as the rest
        "run_amd_compact",
        "run_amd_im2col",
        "run_amd_scatter",
    }
)
EVERY = sorted({*_bridge_methods(), *_protocol_methods(), *_graph_methods()})


def test_every_method_the_bridge_and_the_protocol_name_exists_with_memory_contexts_signature() -> (
    None
):
    for name in EVERY:
        ours = getattr(NvMemoryContext, name)
        assert callable(ours), name
        theirs = inspect.signature(getattr(MemoryContext, name))
        mine = inspect.signature(ours)
        shape = [(p.name, p.kind, p.default) for p in theirs.parameters.values()]
        assert [(p.name, p.kind, p.default) for p in mine.parameters.values()] == shape, name


def _arguments(name: str) -> list[object]:
    """One placeholder per positional parameter: the method must refuse before it reads one."""
    parameters = list(inspect.signature(getattr(MemoryContext, name)).parameters.values())[1:]
    return [0 for p in parameters if p.default is inspect.Parameter.empty and p.kind <= 1]


@pytest.mark.parametrize("name", sorted(set(EVERY) - WORKING))
def test_each_unsupported_method_raises_naming_itself_and_the_card_with_nothing_sent(
    card: Card, gpu: NvMemoryContext, name: str
) -> None:
    with pytest.raises(NvUnsupportedError, match=f"^{name} is not available on NVIDIA cards yet$"):
        getattr(gpu, name)(*_arguments(name))
    assert card.sent == []


def test_the_unsupported_list_is_what_the_brief_says_is_not_working() -> None:
    assert set(EVERY) >= WORKING
    assert "run_amd_custom_kernel" in set(EVERY) - WORKING
    assert "run_amd_wmma_matmul" in set(EVERY) - WORKING
    assert set(_graph_methods()) == {
        "graph_capture_begin",
        "graph_capture_end",
        "graph_debug_dump",
        "graph_enable_debug_mode",
        "graph_replay",
        "graph_reset",
    }


# -- on the stand-in card, a real NvContext underneath -----------------------------------------
@pytest.fixture
def stand_in(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> tuple[NvMemoryContext, Any]:  # noqa: ANN401
    from tests.unit.runtime.test_nv_context import context_on_the_stand_in  # noqa: PLC0415

    context, model = context_on_the_stand_in(monkeypatch, tmp_path)  # skips without the trace
    return NvMemoryContext.on(context), model


def test_on_the_stand_in_a_pooled_block_comes_back_with_nothing_written_to_the_card(
    stand_in: tuple[NvMemoryContext, Any],
) -> None:
    gpu, model = stand_in
    va = gpu.allocate(32 * 1024)
    gpu.free(va)
    writes, reads = model.writes, model.whole_dock_reads
    assert gpu.allocate(32 * 1024) == va
    assert (model.writes, model.whole_dock_reads) == (writes, reads)
    gpu.empty_cache()  # unmapped: the next one is mapped again
    assert gpu.allocate(32 * 1024) is not None
    assert model.writes > writes
    gpu.close()


def test_on_the_stand_in_generic_reaches_the_card_with_the_amd_bytes_and_compiles_once(
    stand_in: tuple[NvMemoryContext, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    from chestnut_runtime import nv_launch  # noqa: PLC0415
    from tests.unit.runtime.test_nv_amd_kernels import _compiled  # noqa: PLC0415

    gpu, model = stand_in
    signature = amd_generic.generic_signature(
        AmdGenericSpec(
            AmdGenericOperation.MUL, (1,), AmdGenericOperand(VIRTUAL_ADDRESS_BASE, F, (1,))
        )
    )
    kernel = amd_kernel("generic", amd_generic.generic_kernel_source(signature))
    seen: list[bytes] = []
    model.register("generic", _compiled(kernel), lambda _m, c, _g, _b: seen.append(c))
    compiles: list[str] = []
    real = nv_launch.compile_kernel
    monkeypatch.setattr(nv_launch, "compile_kernel", lambda k: compiles.append(k.name) or real(k))
    out, a, b = (gpu.allocate(130 * 4) for _ in range(3))
    for op in (AmdGenericOperation.MUL, AmdGenericOperation.ADD):
        gpu.run_amd_generic(int(op), (130,), (out, F, (1,)), ((a, F, (1,)), (b, F, (1,))))
    assert seen == []  # queued
    gpu.synchronize()
    assert len(seen) == 2
    assert compiles == ["generic"]
    spec = AmdGenericSpec(
        AmdGenericOperation.ADD,
        (130,),
        AmdGenericOperand(out, F, (1,)),
        (AmdGenericOperand(a, F, (1,)), AmdGenericOperand(b, F, (1,))),
        (1, 0),
        (0, 0, 0, -1),  # MemoryContext's default extras
    )
    args = amd_generic.generic_kernargs(_segment(amd_generic.AMD_GENERIC_KERNARG_SIZE), spec)
    assert seen[-1][0x160 : 0x160 + 200] == args
    assert struct.unpack_from("<6I", seen[-1]) == (64, 1, 1, 3, 1, 1)
    gpu.close()
