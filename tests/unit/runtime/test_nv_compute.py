"""Compute set-up and kernel launches, on the recorded boot and then the stand-in card.

The boot and the telemetry objects are the recording's (``test_nv_tg_boot_replay`` checks them
write for write); from there ``tests/fakes/nv_card_model.py`` answers: it plays the firmware and
runs the ring, and it is not the card. Set ``CHESTNUT_NV_BOOT_TRACE`` to the recorded boot. The
launches need ``fill_affine`` compiled (``nv_kernels``: the image built, or the kernel cached)
and skip without it. ``nv_compute`` loads TinyGrad, so it is imported inside the tests.
"""

import os
import struct
import time
from types import SimpleNamespace
from typing import Any

import pytest

from chestnut_runtime.nv_card import NV_PMC_BOOT_0
from chestnut_runtime.nv_kernels import (
    KERNELS,
    NvKernelBuildError,
    NvKernelSource,
    NvParam,
    compile_kernel,
)
from tests.fakes.nv_replay import recorded_endpoint
from tests.unit.runtime.test_nv_tg_boot_replay import TRACE_ENV, tinygrad_firmware_cached

_TRACE = os.environ.get(TRACE_ENV, "")
N = 1024
PAGE_BYTES = 0x1000
# The stand-in's launch timeout. The stand-in runs every kernel in Python, so a flush takes as
# long as the machine is slow (up to 4 s measured idle, past 30 s on a loaded machine): its
# launcher waits an hour, which only a completion that never comes reaches. A test of the
# timeout itself sets its own (0.3 s).
STAND_IN_TIMEOUT_S = 3600.0


def _fill_affine(model: Any, constants: bytes, grid: list[int], block: list[int]) -> None:  # noqa: ANN401 - the stand-in
    """Write what the kernel would: out[i] = i*3+7, its arguments where nvcc put them."""
    (out,), (n,) = (
        struct.unpack_from("<Q", constants, 0x160),
        struct.unpack_from("<I", constants, 0x168),
    )
    assert grid[0] * block[0] >= n, "launched with too few threads"
    model.va_write(out, struct.pack(f"<{n}I", *((i * 3 + 7) & 0xFFFFFFFF for i in range(n))))


def stand_in_model(monkeypatch: pytest.MonkeyPatch) -> Any:  # noqa: ANN401 - the stand-in
    """Return the recorded boot's model, made the stand-in once the telemetry objects exist."""
    if not _TRACE:
        pytest.skip(f"set {TRACE_ENV} to a recorded boot")
    if not tinygrad_firmware_cached():
        pytest.skip("TinyGrad's cache lacks the 570.190 firmware")
    from chestnut_runtime import nv_compute  # noqa: PLC0415 - loads TinyGrad
    from tests.fakes.nv_card_model import NvCardModel  # noqa: PLC0415

    model = NvCardModel(_TRACE)
    recorded = nv_compute.start_telemetry

    def then_the_stand_in(booted: Any) -> Any:  # noqa: ANN401 - as nv_tg_requests'
        objects = recorded(booted)
        model.activate(booted.nvdev)  # the recording ends with the telemetry objects
        return objects

    monkeypatch.setattr(nv_compute, "start_telemetry", then_the_stand_in)
    return model


def compute_on_the_stand_in(monkeypatch: pytest.MonkeyPatch) -> tuple[Any, Any]:
    """``NvLauncher`` set up on the recorded boot, the stand-in answering after the telemetry."""
    model = stand_in_model(monkeypatch)
    from chestnut_runtime import nv_launch  # noqa: PLC0415 - loads TinyGrad
    from chestnut_runtime.nv_tg_boot import boot_nv_tinygrad  # noqa: PLC0415

    card = boot_nv_tinygrad(model, recorded_endpoint(model))
    return nv_launch.NvLauncher(card, timeout_s=STAND_IN_TIMEOUT_S), model


@pytest.fixture
def stand_in(monkeypatch: pytest.MonkeyPatch) -> tuple[Any, Any]:
    return compute_on_the_stand_in(monkeypatch)


def queue_on(compute: Any) -> Any:  # noqa: ANN401 - NvLauncher, NvQueue
    """``NvQueue`` on ``compute``, as ``NvContext`` makes it (binding the copy engine)."""
    from chestnut_runtime.nv_queue import NvQueue  # noqa: PLC0415 - loads TinyGrad
    from chestnut_runtime.nv_transfer import NvTransfer  # noqa: PLC0415

    return NvQueue(compute, NvTransfer(compute))


def launch(queue: Any, kernel: str | NvKernelSource, args: list[int], **sizes: Any) -> None:  # noqa: ANN401
    """Queue one launch and flush it: ``NvContext.launch`` without the context's checks."""
    queue.enqueue(kernel, args, **sizes)
    queue.flush()


@pytest.fixture
def loaded(stand_in: tuple[Any, Any]) -> tuple[Any, Any]:
    try:
        cubin = compile_kernel(KERNELS["fill_affine"])
    except NvKernelBuildError as missing:
        pytest.skip(f"fill_affine is neither cached nor compilable: {missing}")
    compute, model = stand_in
    model.register("fill_affine", cubin, _fill_affine)
    compute.load("fill_affine")
    return compute, model


def scale_kernel(factor: str) -> NvKernelSource:
    """Return a caller's kernel ``scale``: ``n`` floats at ``x`` times ``factor`` (C text)."""
    source = f"""extern "C" __global__ void scale(float *x, unsigned n) {{
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) x[i] *= {factor};
}}
"""
    return NvKernelSource("scale", (NvParam.PTR, NvParam.U32), source)


def compiled(kernel: NvKernelSource) -> bytes:
    try:
        return compile_kernel(kernel)
    except NvKernelBuildError as missing:
        pytest.skip(f"{kernel.name} is neither cached nor compilable: {missing}")


def scaling(factor: float) -> Any:  # noqa: ANN401 - the stand-in's emulator
    """Return what ``scale_kernel`` would write; its arguments are where fill_affine's are."""

    def emulate(model: Any, constants: bytes, grid: list[int], block: list[int]) -> None:  # noqa: ANN401
        (x, n) = struct.unpack_from("<QI", constants, 0x160)
        assert grid[0] * block[0] >= n, "launched with too few threads"
        values = struct.unpack(f"<{n}f", model.va_read(x, n * 4))
        model.va_write(x, struct.pack(f"<{n}f", *(v * factor for v in values)))

    return emulate


def test_the_launch_words_are_tinygrads() -> None:
    from chestnut_runtime import nv_compute, nv_launch  # noqa: PLC0415 - loads TinyGrad
    from chestnut_runtime.nv_tinygrad import load  # noqa: PLC0415

    ops = load("tinygrad.runtime.support.nv.program")
    release = ops.nv_flags(
        "NVC56F_SEM_EXECUTE",
        payload_size="64bit",
        operation="release",
        release_wfi="en",
        release_timestamp="dis",
    )
    assert release == nv_compute.HOST_RELEASE
    caches = {"instruction": "true", "global_data": "true", "constant": "true"}
    invalidate = ops.nv_flags("NVC6C0_INVALIDATE_SHADER_CACHES_NO_WFI", **caches)
    assert invalidate == nv_launch.INVALIDATE
    # ops_nv.nvm(1, 0x2B4, 0x1234, 7) at 737eab85; nvm takes UOps, so it was not moved to the copy
    assert nv_compute.nvm(1, 0x2B4, 0x1234, 7) == [0x200220AD, 0x1234, 7]
    assert nv_compute.GPPUT_AT == 0x8C  # where the stand-in reads it


def test_set_up_makes_the_objects_channels_and_an_empty_command(stand_in: tuple[Any, Any]) -> None:
    from chestnut_runtime.nv_tinygrad import load  # noqa: PLC0415

    gpu = load("tinygrad.runtime.autogen.nv_570")
    _compute, model = stand_in
    gpfifo, compute_class, dma = (
        gpu.AMPERE_CHANNEL_GPFIFO_A,
        gpu.ADA_COMPUTE_A,
        gpu.AMPERE_DMA_COPY_B,
    )
    # TinyGrad's golden image for the firmware's client, then ours (ops_nv's PCIIface).
    assert model.allocated == [
        gpu.FERMI_VASPACE_A,
        gpfifo,
        compute_class,
        dma,
        gpu.NV01_ROOT,
        gpu.NV01_DEVICE_0,
        gpu.NV20_SUBDEVICE_0,
        gpu.NV01_MEMORY_VIRTUAL,
        gpu.FERMI_VASPACE_A,
        gpu.KEPLER_CHANNEL_GROUP_A,
        gpu.FERMI_CONTEXT_SHARE_A,
        gpfifo,
        compute_class,
        gpu.GT200_DEBUGGER,
        gpfifo,
        dma,
    ]
    assert len(model.channels) == 3  # the firmware client's, our compute and copy channels
    assert len(model.tokens) == 2  # a doorbell token for each of ours
    assert model.doorbells == 1  # the empty command, consumed: its semaphore was released


@pytest.mark.parametrize(
    "name",
    [
        "NV2080_CTRL_GR_INFO_INDEX_LITTER_NUM_GPCS",
        "NV2080_CTRL_GR_INFO_INDEX_LITTER_NUM_TPC_PER_GPC",
        "NV2080_CTRL_GR_INFO_INDEX_LITTER_NUM_SM_PER_TPC",
        "NV2080_CTRL_GR_INFO_INDEX_MAX_WARPS_PER_SM",
    ],
)
def test_a_gr_info_name_missing_from_the_copy_is_an_error_naming_it(
    monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    # Breaks if the set-up looks a name up with a default: it would read another entry silently.
    model = stand_in_model(monkeypatch)
    from chestnut_runtime import nv_compute  # noqa: PLC0415 - loads TinyGrad
    from chestnut_runtime.nv_tg_boot import boot_nv_tinygrad  # noqa: PLC0415

    names = {k: v for k, v in vars(nv_compute._g).items() if k != name}
    monkeypatch.setattr(nv_compute, "_g", SimpleNamespace(**names))
    card = boot_nv_tinygrad(model, recorded_endpoint(model))
    with pytest.raises(AttributeError, match=name):
        nv_compute.NvCompute(card)


def test_set_up_reads_the_card_s_sizes_from_the_four_gr_info_entries(
    stand_in: tuple[Any, Any],
) -> None:
    compute, _model = stand_in
    sizes = compute._gpcs, compute._tpcs_per_gpc, compute._sms_per_tpc, compute._warps_per_sm
    assert sizes == (11, 6, 2, 48)  # the stand-in's answers, each at its own index


def test_fill_affine_writes_its_sizes_first_and_every_value(loaded: tuple[Any, Any]) -> None:
    compute, model = loaded
    out = compute.alloc(N * 4)
    compute.poke(out.paddr, b"\xa5" * (N * 4))
    launch(queue_on(compute), "fill_affine", [out.va, N], grid=(N // 256, 1, 1), block=(256, 1, 1))
    got = struct.unpack(f"<{N}I", compute.peek(out.paddr, N * 4))
    assert got == tuple(i * 3 + 7 for i in range(N))
    (ran,) = model.launches
    assert struct.unpack_from("<6I", ran.constants) == (256, 1, 1, 4, 1, 1)
    assert struct.unpack_from("<QI", ran.constants, 0x160) == (out.va, N)


def test_a_kernel_is_uploaded_once_and_loading_it_again_sends_nothing(
    loaded: tuple[Any, Any],
) -> None:
    compute, model = loaded
    writes = model.writes
    compute.load("fill_affine")
    assert model.writes == writes


def test_a_launch_whose_completion_never_arrives_raises_naming_the_kernel(
    loaded: tuple[Any, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    from chestnut_runtime import nv_compute, nv_launch  # noqa: PLC0415

    compute, model = loaded
    queue = queue_on(compute)
    model.launch_block_releases = False
    monkeypatch.setattr(compute, "_timeout_s", 0.3)  # what NvLauncher(card, timeout_s=0.3) sets
    out = compute.alloc(N * 4)
    began = time.monotonic()
    with pytest.raises(nv_compute.NvLaunchError, match=r"fill_affine.*after 0\.3 s"):
        launch(queue, "fill_affine", [out.va, N], grid=(4, 1, 1), block=(256, 1, 1))
    assert time.monotonic() - began < nv_launch.LAUNCH_TIMEOUT_S


def test_a_callers_kernel_is_compiled_uploaded_once_and_launched_with_its_arguments(
    stand_in: tuple[Any, Any],
) -> None:
    compute, model = stand_in
    kernel = scale_kernel("2.0f")
    model.register("scale", compiled(kernel), scaling(2.0))
    out = compute.alloc(N * 4)
    compute.poke(out.paddr, struct.pack(f"<{N}f", *range(N)))
    compute.load(kernel)
    writes = model.writes
    compute.load(scale_kernel("2.0f"))  # an equal value is the same kernel: nothing is sent
    assert model.writes == writes
    launch(queue_on(compute), kernel, [out.va, N], grid=(N // 256, 1, 1), block=(256, 1, 1))
    (ran,) = model.launches
    assert (ran.name, ran.grid, ran.block) == ("scale", (4, 1, 1), (256, 1, 1))
    assert struct.unpack_from("<QI", ran.constants, 0x160) == (out.va, N)
    # The stand-in's emulator doubled them, not the kernel: this checks the plumbing only.
    assert struct.unpack(f"<{N}f", compute.peek(out.paddr, N * 4)) == tuple(
        2.0 * i for i in range(N)
    )


def test_two_callers_kernels_with_one_name_and_different_text_do_not_collide(
    stand_in: tuple[Any, Any],
) -> None:
    compute, model = stand_in
    double, triple = scale_kernel("2.0f"), scale_kernel("3.0f")
    # The stand-in tells kernels apart by their code, and each emulator writes its own factor.
    model.register("scale", compiled(double), scaling(2.0))
    model.register("scale", compiled(triple), scaling(3.0))
    out = compute.alloc(4)
    compute.poke(out.paddr, struct.pack("<f", 1.0))
    queue = queue_on(compute)
    for kernel in (double, triple):
        compute.load(kernel)
        launch(queue, kernel, [out.va, 1], grid=(1, 1, 1), block=(1, 1, 1))
    assert struct.unpack("<f", compute.peek(out.paddr, 4)) == (6.0,)  # not 4.0: two uploads


@pytest.mark.parametrize(
    ("name", "args", "block", "error"),
    [
        ("no_such_kernel", 2, (256, 1, 1), "no_such_kernel"),
        ("gemm_f32_plain", 6, (16, 16, 1), "not loaded"),
        ("fill_affine", 1, (256, 1, 1), "2 arguments"),
        ("fill_affine", 3, (256, 1, 1), "2 arguments"),
        ("fill_affine", 2, (1025, 1, 1), "1025 threads"),
        ("fill_affine", 2, (32, 32, 2), "2048 threads"),
        ("fill_affine", 2, (0, 1, 1), "block"),
    ],
    ids=["unknown", "not loaded", "too few", "too many", "1025", "32x32x2", "empty block"],
)
def test_a_bad_launch_is_refused_before_anything_is_written(
    loaded: tuple[Any, Any], name: str, args: int, block: tuple[int, int, int], error: str
) -> None:
    from chestnut_runtime.nv_compute import NvLaunchError  # noqa: PLC0415

    compute, model = loaded
    queue = queue_on(compute)
    writes = model.writes
    with pytest.raises(NvLaunchError, match=error):
        queue.enqueue(name, [0x1000] * args, grid=(1, 1, 1), block=block)
    assert len(queue) == 0
    queue.flush()  # nothing queued: nothing sent
    assert model.writes == writes
    assert model.launches == []


def test_a_submission_larger_than_the_pushbuffer_is_refused_before_anything_is_written(
    stand_in: tuple[Any, Any],
) -> None:
    from chestnut_runtime.nv_compute import CMDBUF_BYTES, NvLaunchError  # noqa: PLC0415

    compute, model = stand_in
    writes, doorbells = model.writes, model.doorbells
    with pytest.raises(NvLaunchError, match=f"{CMDBUF_BYTES} bytes"):
        compute.submit(compute.compute_channel, [0] * (CMDBUF_BYTES // 4 + 1))
    assert (model.writes, model.doorbells) == (writes, doorbells)


def test_freeing_twice_or_what_was_never_allocated_is_an_error(stand_in: tuple[Any, Any]) -> None:
    from chestnut_runtime.nv_compute import NvAlloc  # noqa: PLC0415

    compute, _model = stand_in
    made = compute.alloc(0x3000)
    assert made.size == 0x3000
    compute.free(made)
    with pytest.raises(ValueError, match="not allocated"):
        compute.free(made)
    with pytest.raises(ValueError, match="not allocated"):
        compute.free(NvAlloc(va=0x1234_5000, paddr=0x5000, size=0x1000))


def test_an_allocation_reaching_firmware_memory_is_refused_writes_nothing_and_gives_it_back(
    stand_in: tuple[Any, Any],
) -> None:
    """Card memory at or past the firmware's reserved start is never handed out.

    Replaced: the reserved start ``NvCompute`` read from the firmware's WPR metadata, moved
    down to one page above the next free physical page; the allocators decide the rest.
    """
    compute, model = stand_in
    probe = compute.alloc(PAGE_BYTES)
    compute.free(probe)  # the next physical block starts at probe.paddr
    compute._reserved = probe.paddr + PAGE_BYTES
    writes, allocs = model.writes, set(compute._allocs)
    reach = f"0x2000 bytes at 0x{probe.paddr:X} reach firmware memory"
    with pytest.raises(MemoryError, match=reach):
        compute.alloc(2 * PAGE_BYTES)
    assert model.writes == writes  # nothing mapped, nothing written to the card
    assert compute._allocs == allocs
    assert compute.alloc(PAGE_BYTES).paddr == probe.paddr  # the block was given back


def needing(
    compute: Any,  # noqa: ANN401 - NvLauncher
    kernel: NvKernelSource,
    local_bytes: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Make ``kernel`` need ``local_bytes`` of local memory a thread, as nvcc would record it.

    Every cached kernel needs TinyGrad's least (0x240 bytes): a kernel with a larger stack would
    need Docker to compile. So the one number TinyGrad's loader read from the cubin
    (``NVProgramData.slm``) is replaced; the real allocator still decides what fits.
    """
    data, _checked = compute._program(kernel)
    monkeypatch.setattr(data, "slm", local_bytes)


def local_memory_named(words: list[int]) -> int:
    """Return the address ``SET_SHADER_LOCAL_MEMORY_A`` gives: a chain's pushbuffer's first."""
    _header, high, low = words[:3]
    return high << 32 | low


def test_a_first_load_whose_local_memory_the_card_cannot_hold_is_refused_and_remembers_none(
    stand_in: tuple[Any, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The kernel asks for more local memory than the card has: the real ``alloc`` refuses."""
    compute, _model = stand_in
    huge = scale_kernel("2.0f")
    compiled(huge)
    needing(compute, huge, 1 << 24, monkeypatch)
    before = set(compute._allocs)
    with pytest.raises(MemoryError):
        compute.load(huge)
    assert compute._local is None
    assert huge not in compute._kernels
    assert compute._allocs == before


def test_a_load_the_card_cannot_hold_leaves_the_earlier_buffer_and_its_launches_working(
    loaded: tuple[Any, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The bigger buffer is allocated before the old one is freed: a refusal changes nothing."""
    compute, model = loaded
    huge = scale_kernel("2.0f")
    compiled(huge)
    needing(compute, huge, 1 << 24, monkeypatch)
    old = compute._local
    queue = queue_on(compute)
    out = compute.alloc(N * 4)
    queue.enqueue("fill_affine", [out.va, N], grid=(N // 256, 1, 1), block=(256, 1, 1))
    with pytest.raises(MemoryError):
        compute.load(huge)
    assert compute._local is old
    assert old in compute._allocs
    assert huge not in compute._kernels
    fill = compute._kernels[KERNELS["fill_affine"]]
    assert local_memory_named(compute.program(0x10_0000, fill.local_bytes)) == old.va
    queue.flush()  # the launch queued before the refusal still runs
    assert len(model.launches) == 1


def test_local_memory_grows_once_for_a_kernel_that_needs_more_and_not_for_less(
    loaded: tuple[Any, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    compute, _model = loaded
    more, less = scale_kernel("2.0f"), scale_kernel("3.0f")
    compiled(more)
    compiled(less)
    small = compute._local
    needing(compute, more, 4 * compute._kernels[KERNELS["fill_affine"]].local_bytes, monkeypatch)
    before = set(compute._allocs)
    compute.load(more)
    grown = compute._local
    assert small not in compute._allocs
    assert grown is not None
    assert grown.size > small.size
    assert grown in compute._allocs
    assert len(compute._allocs - before) == 2  # its image and the grown buffer, once
    compute.load(more)
    compute.load(less)
    assert compute._local is grown
    assert len(compute._allocs - before) == 3  # and the second kernel's image


def test_a_launch_after_a_grow_names_the_grown_buffer_and_the_larger_size(
    loaded: tuple[Any, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    compute, _model = loaded
    more = scale_kernel("2.0f")
    compiled(more)
    small, fill = compute._local, compute._kernels[KERNELS["fill_affine"]]
    needing(compute, more, 4 * fill.local_bytes, monkeypatch)
    compute.load(more)
    grown, needs = compute._local, compute._kernels[more].local_bytes
    words = compute.program(0x10_0000, needs)
    assert local_memory_named(words) == grown.va != small.va
    _header, high, low = words[3:6]  # SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_A: a TPC's share
    per_tpc = high << 32 | low
    assert per_tpc == compute._local_memory(needs)[1] > compute._local_memory(fill.local_bytes)[1]
    assert small not in compute._allocs


def test_an_image_refused_after_its_grow_keeps_the_bigger_buffer_and_queued_launches_flush(
    loaded: tuple[Any, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The grow's allocation succeeds and the kernel image's, the next one, is refused.

    Replaced: this launcher's ``alloc``, by one that calls the real one and, after the first
    allocation it makes (the grow's), lowers the firmware's reserved start to 0, so the real
    ``_alloc`` refuses the image as it refuses card memory reaching firmware memory. The start
    is put back before the flush.
    """
    compute, model = loaded
    more = scale_kernel("2.0f")
    compiled(more)
    old, fill = compute._local, compute._kernels[KERNELS["fill_affine"]]
    needing(compute, more, 4 * fill.local_bytes, monkeypatch)
    queue = queue_on(compute)
    out = compute.alloc(N * 4)
    queue.enqueue("fill_affine", [out.va, N], grid=(N // 256, 1, 1), block=(256, 1, 1))
    alloc, reserved, made = compute.alloc, compute._reserved, []

    def the_grow_then_nothing(size: int) -> Any:  # noqa: ANN401 - NvAlloc
        allocated = alloc(size)
        if not made:
            compute._reserved = 0
        made.append(allocated)
        return allocated

    monkeypatch.setattr(compute, "alloc", the_grow_then_nothing)
    with pytest.raises(MemoryError, match="reach firmware memory"):
        compute.load(more)
    compute._reserved = reserved
    assert made == [compute._local]  # the grow's, and nothing after it
    assert more not in compute._kernels
    assert compute._local.size > old.size
    assert compute._local in compute._allocs
    assert old not in compute._allocs
    assert local_memory_named(compute.program(0x10_0000, fill.local_bytes)) == compute._local.va
    queue.flush()  # the launch queued before the refusal runs on the bigger buffer
    assert len(model.launches) == 1


def test_program_allocates_nothing(loaded: tuple[Any, Any]) -> None:
    compute, _model = loaded
    before = set(compute._allocs)
    compute.program(0x10_0000, compute._kernels[KERNELS["fill_affine"]].local_bytes)
    assert compute._allocs == before


def test_check_stops_at_80_c_and_when_the_card_has_left_the_bus(stand_in: tuple[Any, Any]) -> None:
    from chestnut_runtime.nv_compute import NvLaunchError  # noqa: PLC0415

    compute, model = stand_in
    model.temperature_c = 79.5
    compute.check()
    model.temperature_c = 80.0
    with pytest.raises(NvLaunchError, match=r"80\.0 C"):
        compute.check()
    model.temperature_c = 40.0
    model.regs[model.bar0 + NV_PMC_BOOT_0] = 0xFFFFFFFF  # what a card that left the bus answers
    with pytest.raises(NvLaunchError, match="0xFFFFFFFF"):
        compute.check()


def test_check_with_a_dock_read_left_armed_reraises_the_boot_register_error_and_sends_nothing(
    stand_in: tuple[Any, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The held-read rule: the dock's error is what the caller hears, and nothing more is sent.

    Replaced: the session's ``pcie_peek_u32``, to record every peek and fail the boot
    register's; the dock holds a read through the stand-in's own ``read_left_armed``.
    """
    from chestnut_pci.errors import ChestnutError  # noqa: PLC0415

    compute, model = stand_in
    boot0 = model.bar0 + NV_PMC_BOOT_0
    error = ChestnutError("the dock did not answer")
    peeks: list[int] = []

    def failing(address: int) -> int:
        peeks.append(address)
        raise error

    model.read_left_armed = 0x80000  # a whole-dock read that timed out: the dock holds it
    monkeypatch.setattr(model, "pcie_peek_u32", failing)
    writes, reads = model.writes, model.whole_dock_reads
    with pytest.raises(ChestnutError) as caught:
        compute.check()
    assert caught.value is error  # the held read's error, not "the card has left the bus"
    assert peeks == [boot0]
    assert (model.writes, model.whole_dock_reads) == (writes, reads)


def test_check_stops_when_the_temperature_has_not_moved_for_6_s(
    stand_in: tuple[Any, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    from chestnut_runtime import nv_compute  # noqa: PLC0415

    compute, model = stand_in
    now = [100.0]
    monkeypatch.setattr(nv_compute, "time", SimpleNamespace(monotonic=lambda: now[0]))
    model.publishing = False  # the page keeps its last reading
    compute.check()
    now[0] = 105.9  # the firmware publishes once a second: the same reading twice is no fault
    compute.check()
    now[0] = 106.1
    with pytest.raises(nv_compute.NvLaunchError, match=r"not moved for 6\.1 s"):
        compute.check()
    model.publishing = True
    compute.check()


# The firmware writes its page on its own timer: a read can catch the temperature section with
# its stamp mid-write (the mark, or an odd count of writes), and that read has no temperature.
_MID_WRITE_STAMPS = pytest.mark.parametrize(
    "stamp", [0xFFFF_FFFF_FFFF_FFFF, 0xFF00_0000_0000_0003], ids=["mark", "odd count"]
)


@_MID_WRITE_STAMPS
@pytest.mark.parametrize("mid_write", [0, 1, 2])
def test_check_reads_the_page_again_when_its_temperature_is_mid_write(
    stand_in: tuple[Any, Any], stamp: int, mid_write: int
) -> None:
    # Breaks if one read caught mid-write ends the session (the 2026-12-20 run's stop at step
    # 134), or if a good first read is followed by another (traffic on the common path).
    compute, model = stand_in
    model.mid_write_stamp, model.temperature_mid_write = stamp, mid_write
    before = model.whole_dock_reads
    compute.check()
    assert model.whole_dock_reads - before == mid_write + 1
    assert model.temperature_mid_write == 0


@_MID_WRITE_STAMPS
def test_check_stops_when_the_temperature_is_mid_write_in_three_reads(
    stand_in: tuple[Any, Any], stamp: int
) -> None:
    from chestnut_runtime.nv_compute import NvLaunchError  # noqa: PLC0415

    compute, model = stand_in
    model.mid_write_stamp, model.temperature_mid_write = stamp, 4
    before = model.whole_dock_reads
    with pytest.raises(NvLaunchError, match=f"not readable in 3 reads.*0x{stamp:X}"):
        compute.check()
    assert model.whole_dock_reads - before == 3
    assert model.temperature_mid_write == 1  # the fourth was never read


def test_check_stops_when_the_firmware_never_publishes_a_temperature(
    stand_in: tuple[Any, Any],
) -> None:
    from chestnut_runtime.nv_compute import NvLaunchError  # noqa: PLC0415

    compute, model = stand_in
    model.mid_write_stamp, model.temperature_mid_write = 0, 1000  # never written: stamp 0
    for _ in range(3):  # every check, not only the first
        before = model.whole_dock_reads
        with pytest.raises(NvLaunchError, match=r"not readable in 3 reads.*stamp was 0x0\b"):
            compute.check()
        assert model.whole_dock_reads - before == 3


def test_check_stops_at_80_c_read_on_the_second_read(stand_in: tuple[Any, Any]) -> None:
    from chestnut_runtime.nv_compute import NvLaunchError  # noqa: PLC0415

    compute, model = stand_in
    model.temperature_c, model.temperature_mid_write = 80.0, 1
    with pytest.raises(NvLaunchError, match=r"80\.0 C"):
        compute.check()
    assert model.temperature_mid_write == 0


def test_a_read_caught_mid_write_does_not_count_as_the_temperature_moving(
    stand_in: tuple[Any, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    # A frozen page whose section is caught mid-write now and then (the stamp going X, mark, X)
    # must still be called stale 6 s after X was first seen: only a trusted stamp counts.
    from chestnut_runtime import nv_compute  # noqa: PLC0415

    compute, model = stand_in
    now = [100.0]
    monkeypatch.setattr(nv_compute, "time", SimpleNamespace(monotonic=lambda: now[0]))
    model.publishing = False  # the page keeps its last reading
    compute.check()
    now[0], model.temperature_mid_write = 103.0, 1  # mid-write, then the same stamp again
    compute.check()
    now[0] = 106.1
    with pytest.raises(nv_compute.NvLaunchError, match=r"not moved for 6\.1 s"):
        compute.check()
    now[0], model.temperature_mid_write = 107.0, 1  # caught mid-write in the stale check itself
    with pytest.raises(nv_compute.NvLaunchError, match=r"not moved for 7\.0 s"):
        compute.check()


def test_after_a_launch_times_out_every_call_that_touches_the_card_is_refused(
    loaded: tuple[Any, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    from chestnut_runtime import nv_compute  # noqa: PLC0415

    compute, model = loaded
    queue = queue_on(compute)
    out = compute.alloc(N * 4)
    model.launch_block_releases = False
    monkeypatch.setattr(compute, "_timeout_s", 0.3)
    sizes = {"grid": (4, 1, 1), "block": (256, 1, 1)}
    with pytest.raises(nv_compute.NvLaunchError, match="fill_affine"):
        launch(queue, "fill_affine", [out.va, N], **sizes)
    model.launch_block_releases = True  # the card would now answer: the object must not try
    writes, launches = model.writes, len(model.launches)
    for call in (
        lambda: queue.enqueue("fill_affine", [out.va, N], **sizes),
        lambda: compute.load("fill_affine"),
        lambda: compute.alloc(PAGE_BYTES),
        lambda: compute.free(out),
        lambda: compute.poke(out.paddr, b"\x01\x02\x03\x04"),
        lambda: compute.peek(out.paddr, 4),
        lambda: compute.submit(compute.compute_channel, [0]),
        compute.check,
    ):
        with pytest.raises(nv_compute.NvLaunchError, match="reset the card"):
            call()
    assert (model.writes, len(model.launches)) == (writes, launches)


@pytest.mark.parametrize("fails", ["GPPut", "doorbell"])
def test_an_entry_started_and_never_waited_for_leaves_every_call_refused(
    stand_in: tuple[Any, Any], monkeypatch: pytest.MonkeyPatch, fails: str
) -> None:
    from chestnut_pci.errors import ChestnutError  # noqa: PLC0415
    from chestnut_runtime import nv_compute  # noqa: PLC0415

    compute, model = stand_in
    channel = compute.compute_channel
    target = {
        "GPPut": model.bar1 + channel.userd_paddr + nv_compute.GPPUT_AT,  # nothing started yet
        "doorbell": model.bar0 + nv_compute.DOORBELL,  # GPPut already moved past the entry
    }[fails]
    poke = model.pcie_poke_u32

    def failing(address: int, value: int) -> None:
        if address == target:
            raise KeyboardInterrupt if fails == "doorbell" else ChestnutError("a USB error")
        poke(address, value)

    monkeypatch.setattr(model, "pcie_poke_u32", failing)
    with pytest.raises((ChestnutError, KeyboardInterrupt)):
        compute.submit(channel, nv_compute.nvm(0, 0x100, 0))
    monkeypatch.setattr(model, "pcie_poke_u32", poke)  # the card would answer now
    writes, doorbells = model.writes, model.doorbells
    for call in (
        lambda: compute.submit(channel, nv_compute.nvm(0, 0x100, 0)),
        lambda: compute.stage(channel, [[0]]),
        lambda: compute.run(channel),
        lambda: compute.poke(compute.semaphore(), b"\x01\x02\x03\x04"),
        compute.check,
    ):
        with pytest.raises(nv_compute.NvLaunchError, match="reset the card"):
            call()
    assert (model.writes, model.doorbells) == (writes, doorbells)
