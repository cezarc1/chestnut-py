"""``NvContext``: one object from the lock to the card's reset, and the checks before it sends.

Two stand-ins. The small one (``Rig``) replaces the boot, ``NvCompute`` and ``NvTransfer`` with
recorders over a byte array and needs nothing: it checks what is refused before anything is sent,
which path a span takes, and every way out of ``close``, with the real lock and ``release_dock``.
The recorded boot and ``tests/fakes/nv_card_model.py`` then run the real modules underneath: set
``CHESTNUT_NV_BOOT_TRACE`` to the recorded boot. ``nv_context`` loads TinyGrad (its copy).
"""

import json
import struct
from collections import deque
from types import SimpleNamespace
from typing import Any

import pytest

from chestnut_pci.errors import LibUsbError
from chestnut_pci.pci import PciBdf
from chestnut_pci.usb import UsbDeviceInfo
from chestnut_pci.usb_session import PciIdentity
from chestnut_runtime import nv_card_reset, nv_context, nv_launch
from chestnut_runtime.device_lock import DeviceLock, LockState, inspect_device_lock
from chestnut_runtime.gpu_telemetry import GpuVendor
from chestnut_runtime.nv_card import (
    NV_PMC_BOOT_0,
    NvBootError,
    NvBootStage,
    NvCloseInterruptedError,
)
from chestnut_runtime.nv_compute import NvAlloc, NvLaunchError
from chestnut_runtime.nv_context import NvContext, NvContextError
from chestnut_runtime.nv_dock_layout import DOCK_BYTES, TELEMETRY_PAGE
from chestnut_runtime.nv_kernels import NvKernelSource, NvParam
from chestnut_runtime.nv_telemetry_card import HeldRtx4090
from tests.unit.runtime.telemetry_samples import sample_dock
from tests.unit.runtime.test_nv_telemetry import idle_page

DEVICE = UsbDeviceInfo(0xADD1, 0x0001, 1, 2, "Chestnut Fake", serial_number="fake0001")
PAGE = 0x1000
VRAM = 24 << 30
CARD = SimpleNamespace(
    bdf=PciBdf(2, 0, 0),
    bridge_bdfs=(PciBdf(1, 0, 0),),
    identity=PciIdentity(0x10DE, 0x2704, revision_id=0xA1),  # an RTX 4080
)


class Session:
    """The dock session as ``release_dock`` and ``close`` see it."""

    def __init__(self, sent: list[str]) -> None:
        self.sent = sent
        self.sram_read_armed = 0
        self.sram_pending_slots = 0
        self.pcie_reply_owed = False
        self.fill_fails = False

    def sram_fill(self, data: bytes) -> None:
        assert len(data) == 0x4000
        self.sent.append("fill")
        if self.fill_fails:
            operation = "bulk OUT to armed slots of the dock"
            raise LibUsbError(operation, -7)
        self.sram_pending_slots -= 1

    def pcie_settle(self) -> None:
        self.sent.append("settle")  # the owed reply never comes

    def pci_config_read(self, bus: int, device: int, function: int, offset: int, size: int) -> int:
        assert (bus, device, function, offset, size) == (1, 0, 0, 0, 2)  # the root bridge
        self.sent.append("root bridge read")
        return 0x1B21  # the dock's own bridge answers

    def close(self) -> None:
        self.sent.append("session closed")


class Compute:
    """``NvLauncher`` over a byte array: page-aligned allocations, and every call recorded."""

    def __init__(self, card: Any, *, timeout_s: float) -> None:  # noqa: ANN401 - the rig's card
        self.card, self.sent = card, card.sent
        self.timeout_s = timeout_s
        self.memory = bytearray(1 << 24)
        self.next_va, self.next_paddr = 0x10000000, 0x100000
        self.broken = ""

    def usable(self) -> None:
        if self.broken:
            msg = f"reset the card before using it again: {self.broken}"
            raise NvLaunchError(msg)

    def alloc(self, size: int) -> NvAlloc:
        self.usable()
        size = -(-size // PAGE) * PAGE
        made = NvAlloc(va=self.next_va, paddr=self.next_paddr, size=size)
        self.next_va, self.next_paddr = self.next_va + size + PAGE, self.next_paddr + size
        return made

    def alloc_data(self, size: int) -> NvAlloc:
        return self.alloc(size)  # the rig's addresses: where they lie is test_nv_amd_kernels'

    def free(self, alloc: NvAlloc) -> None:
        self.usable()
        self.sent.append(f"free {alloc.size}")

    def poke(self, paddr: int, data: bytes) -> None:
        self.usable()
        if data:
            self.sent.append(f"poke {len(data)}")
            self.memory[paddr : paddr + len(data)] = data

    def peek(self, paddr: int, size: int) -> bytes:
        self.usable()
        if size:
            self.sent.append(f"peek {size}")
        return bytes(self.memory[paddr : paddr + size])

    def load(self, name: str) -> None:
        self.usable()
        self.sent.append(f"load {name}")

    def launch_bound(self, name: str) -> tuple[int, int, int]:
        self.sent.append(f"bound {name}")
        return (256, 1, 1)

    def refuse_launch(
        self, name: str, args: list[int], *, grid: tuple[int, int, int], block: tuple[int, int, int]
    ) -> None:
        del (
            args,
            grid,
            block,
        )  # test_nv_compute judges them; here only the order counts
        self.sent.append(f"refuse? {name}")

    def check(self) -> None:
        self.usable()
        self.sent.append("check")


class Queue:
    """``NvQueue`` recorded: what is queued, and each flush with how many it sent."""

    def __init__(self, compute: Compute, transfer: object) -> None:
        del transfer  # test_nv_queue sends through the real one
        self.compute, self.sent, self.queued = compute, compute.sent, 0

    def __len__(self) -> int:
        return self.queued

    @property
    def full(self) -> bool:
        return self.queued >= 64  # nv_queue.MOST

    def enqueue(
        self, name: str, args: list[int], *, grid: tuple[int, int, int], block: tuple[int, int, int]
    ) -> None:
        self.compute.usable()
        self.sent.append(f"enqueue {name} {args} {grid} {block}")
        self.queued += 1

    def flush(self) -> None:
        self.compute.usable()
        self.sent.append(f"flush {self.queued}")
        self.queued = 0

    def discard(self) -> None:
        self.queued = 0  # sends nothing


class Transfer:
    """``NvTransfer`` over the same array; the rig keeps va - paddr fixed per allocation."""

    def __init__(self, compute: Compute) -> None:
        self.compute = compute

    def paddr(self, va: int) -> int:
        return int(self.compute.card.context.where(va))

    def upload(self, va: int, data: memoryview) -> None:
        self.compute.check()  # as ``NvTransfer``: before its first round
        self.compute.sent.append(f"upload {len(data)}")
        at = self.paddr(va)
        self.compute.memory[at : at + len(data)] = data

    def download(self, va: int, out: memoryview) -> None:
        self.compute.check()
        self.compute.sent.append(f"download {len(out)}")
        at = self.paddr(va)
        out[:] = self.compute.memory[at : at + len(out)]


class Rig:
    """``NvContext.on`` over the small stand-ins, a real lock and the real ``release_dock``."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> None:  # noqa: ANN401
        self.sent: list[str] = []
        self.lock_dir = tmp_path / "locks"
        self.session = Session(self.sent)
        self.boot_fails: BaseException | None = None
        self.reset_interrupts = 0
        self.reset_fails: Exception | None = None
        self.card = SimpleNamespace(
            session=self.session,
            endpoint=CARD,
            nvdev=SimpleNamespace(vram_size=VRAM),
            read_dock=self.read_dock,
            sent=self.sent,
            context=self,
        )
        monkeypatch.setattr(nv_context, "boot_nv_tinygrad", self.boot)
        monkeypatch.setattr(nv_context, "NvLauncher", Compute)
        monkeypatch.setattr(nv_context, "NvTransfer", Transfer)
        monkeypatch.setattr(nv_context, "NvQueue", Queue)
        monkeypatch.setattr(nv_card_reset, "secondary_bus_reset", self.reset)

    def boot(self, session: Session, endpoint: object) -> SimpleNamespace:
        assert (session, endpoint) == (self.session, CARD)
        self.sent.append("boot")
        if self.boot_fails is not None:
            raise self.boot_fails
        return self.card

    def reset(self, session: Session, endpoint: object, **_timing: object) -> None:
        assert (session, endpoint) == (self.session, CARD)
        self.sent.append("reset")
        if self.reset_fails is not None:
            raise self.reset_fails
        if self.reset_interrupts:
            self.reset_interrupts -= 1
            raise KeyboardInterrupt

    def read_dock(self, size: int) -> bytes:
        assert size == DOCK_BYTES
        self.sent.append("dock read")
        memory = bytearray(DOCK_BYTES)
        page = idle_page()
        memory[TELEMETRY_PAGE : TELEMETRY_PAGE + len(page)] = page
        return bytes(memory)

    def open(self, **timeout: float) -> NvContext:
        lock = DeviceLock.acquire(DEVICE, lock_dir=self.lock_dir)
        dock = sample_dock(usb=DEVICE)
        held = HeldRtx4090(lock=lock, session=self.session, endpoint=CARD, dock=dock)  # ty: ignore[invalid-argument-type]
        self.context = NvContext.on(held, **timeout)
        self.sent.clear()
        return self.context

    def where(self, va: int) -> int:
        """Return the card address of ``va``, by the context's own map."""
        for alloc, _nbytes in self.context._allocations.values():
            if alloc.va <= va < alloc.va + alloc.size:
                return alloc.paddr + va - alloc.va
        pytest.fail(f"0x{va:X} reached the transfer outside every allocation")

    @staticmethod
    def break_compute(context: NvContext) -> None:
        """Leave compute refusing every call, as after a launch whose completion never came."""
        compute = context._compute
        assert isinstance(compute, Compute)
        compute.broken = "a launch that never completed"

    def lock_state(self) -> LockState:
        return inspect_device_lock(DEVICE, lock_dir=self.lock_dir).state


@pytest.fixture
def rig(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> Rig:  # noqa: ANN401
    return Rig(monkeypatch, tmp_path)


# -- the path a span takes, and what goes before it ---------------------------------------------
@pytest.mark.parametrize(
    ("size", "path"),
    [(0, None), (1, "poke"), (4095, "poke"), (4096, "upload"), (300_001, "upload")],
)
def test_writes_read_back_equal_and_take_the_window_below_4096_bytes_and_the_ring_from_it(
    rig: Rig, size: int, path: str | None
) -> None:
    context = rig.open()
    va = context.allocate(size + 3 or 1)
    data = bytes((i * 7 + 1) & 0xFF for i in range(size))
    context.write_va(va + 3, data)
    assert rig.sent == ([] if path is None else ["check", f"{path} {size}"])
    rig.sent.clear()
    assert context.read_va(va + 3, size) == data
    back = {"poke": "peek", "upload": "download", None: None}[path]
    assert rig.sent == ([] if back is None else ["check", f"{back} {size}"])
    into = bytearray(size)
    assert context.read_va_into(va + 3, into) == size
    assert bytes(into) == data


def test_each_launch_is_judged_then_the_card_checked_then_the_kernel_loaded_queued_and_run(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    # ``NvLauncher.load`` uploads a kernel once (test_nv_compute); the context asks every time.
    # The card is checked at most once a second on this path, as a ring transfer checks it.
    now = [1000.0]
    monkeypatch.setattr(nv_context, "time", SimpleNamespace(monotonic=lambda: now[0]))
    context = rig.open()
    for step in (0.0, 0.5, 0.49, 0.02):  # the second and third launches are within a second
        now[0] += step
        context.launch("fill_affine", [0x1000, 4], grid=(1, 1, 1), block=(4, 1, 1))
    queued = "enqueue fill_affine [4096, 4] (1, 1, 1) (4, 1, 1)"
    checked = ["refuse? fill_affine", "check", "load fill_affine", queued, "flush 1"]
    unchecked = ["refuse? fill_affine", "load fill_affine", queued, "flush 1"]
    # the arguments are judged before anything is sent
    assert rig.sent == checked + unchecked + unchecked + checked


def test_enqueue_sends_nothing_until_a_flush_and_the_65th_flushes_the_64_first(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(nv_context, "time", SimpleNamespace(monotonic=lambda: 1000.0))
    context = rig.open()
    for _ in range(65):
        context.enqueue("fill_affine", [0x1000, 4], grid=(1, 1, 1), block=(4, 1, 1))
    queued = "enqueue fill_affine [4096, 4] (1, 1, 1) (4, 1, 1)"
    assert [s for s in rig.sent if s.startswith("flush")] == ["flush 64"]
    # The 65th is judged, then the 64 are flushed, then it is loaded and queued.
    assert rig.sent[-5:] == [queued, "refuse? fill_affine", "flush 64", "load fill_affine", queued]
    rig.sent.clear()
    context.flush()
    context.flush()  # nothing queued: nothing sent
    assert rig.sent == ["flush 1"]


@pytest.mark.parametrize(
    "call",
    ["write_va", "read_va", "read_va_into", "free", "synchronize", "close"],
)
def test_what_touches_memory_a_queued_launch_may_use_flushes_it_first(rig: Rig, call: str) -> None:
    context = rig.open()
    va = context.allocate(0x2000)
    context.enqueue("fill_affine", [va, 4], grid=(1, 1, 1), block=(4, 1, 1))
    rig.sent.clear()
    {
        "write_va": lambda: context.write_va(va, b"x"),
        "read_va": lambda: context.read_va(va, 1),
        "read_va_into": lambda: context.read_va_into(va, bytearray(0x1000)),
        "free": lambda: context.free(va),
        "synchronize": context.synchronize,
        "close": context.close,
    }[call]()
    sending = ("flush", "poke", "peek", "upload", "download", "free", "reset")
    assert next(s for s in rig.sent if s.startswith(sending)) == "flush 1"


def test_spans_of_0_bytes_telemetry_allocate_and_launch_bound_leave_the_queue_queued(
    rig: Rig,
) -> None:
    context = rig.open()
    va = context.allocate(0x2000)
    context.enqueue("fill_affine", [va, 4], grid=(1, 1, 1), block=(4, 1, 1))
    rig.sent.clear()
    context.write_va(va, b"")
    context.read_va(va, 0)
    context.read_telemetry()
    context.allocate(1)
    context.launch_bound("fill_affine")
    assert not [s for s in rig.sent if s.startswith("flush")]


def test_window_writes_share_the_launches_once_a_second_check_and_reads_always_check(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A read returns data: it never goes on an older check (design, "Memory").
    now = [1000.0]
    monkeypatch.setattr(nv_context, "time", SimpleNamespace(monotonic=lambda: now[0]))
    context = rig.open()
    va = context.allocate(0x100)
    rig.sent.clear()
    context.launch("fill_affine", [0x1000, 4], grid=(1, 1, 1), block=(4, 1, 1))
    context.write_va(va, b"x")
    now[0] += 0.9
    context.write_va(va, b"y")
    assert context.read_va(va, 1) == b"y"
    assert context.read_va(va, 1) == b"y"
    now[0] += 0.1  # a second after the launch's check, but not after the reads'
    context.write_va(va, b"z")
    now[0] += 0.9
    context.write_va(va, b"w")
    assert [s for s in rig.sent if not s.startswith(("refuse?", "load", "enqueue", "flush"))] == [
        "check",  # the launch's
        "poke 1",
        "poke 1",
        "check",
        "peek 1",
        "check",
        "peek 1",
        "poke 1",
        "check",  # a second after the last read's
        "poke 1",
    ]


def test_a_failed_check_is_not_a_check_the_next_call_is_checked_again(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(nv_context, "time", SimpleNamespace(monotonic=lambda: 1000.0))
    context = rig.open()
    real_check = context._compute.check
    hot = [True]

    def check() -> None:
        real_check()
        if hot[0]:
            msg = "the card is at 85.0 C; work stops at 80 C"
            raise NvLaunchError(msg)

    context._compute.check = check
    with pytest.raises(NvLaunchError, match=r"85\.0 C"):
        context.launch("fill_affine", [0x1000, 4], grid=(1, 1, 1), block=(4, 1, 1))
    hot[0] = False
    context.launch("fill_affine", [0x1000, 4], grid=(1, 1, 1), block=(4, 1, 1))
    assert rig.sent.count("check") == 2


def test_the_context_names_the_card_it_holds_by_its_pci_device_id(rig: Rig) -> None:
    context = rig.open()
    assert context.device_name == "NVIDIA GeForce RTX 4080"
    assert rig.sent == []  # read from what the open already holds


def test_a_launch_waits_the_timeout_the_context_was_opened_with(rig: Rig) -> None:
    for given, waits in (({}, nv_launch.LAUNCH_TIMEOUT_S), ({"timeout": 2.5}, 2.5)):
        with rig.open(**given) as context:
            compute = context._compute
            assert isinstance(compute, Compute)
            assert compute.timeout_s == waits


@pytest.mark.parametrize(
    ("timeout", "error"),
    [
        (0, ValueError),
        (-1.0, ValueError),
        (float("nan"), ValueError),
        (float("inf"), ValueError),
        (True, TypeError),
        ("1", TypeError),
    ],
)
def test_a_timeout_that_is_not_a_positive_number_is_refused_before_the_dock_is_opened(
    monkeypatch: pytest.MonkeyPatch, timeout: object, error: type[Exception]
) -> None:
    def untouchable() -> None:
        pytest.fail("the dock was looked for")

    monkeypatch.setattr(nv_context, "discover_usb_devices", untouchable)
    with pytest.raises(error, match="timeout"):
        NvContext.open(timeout=timeout)  # ty: ignore[invalid-argument-type]


def test_launch_bound_is_the_compiled_kernels_and_sends_nothing(rig: Rig) -> None:
    context = rig.open()
    assert context.launch_bound("fill_affine") == (256, 1, 1)
    assert rig.sent == ["bound fill_affine"]
    context.close()
    with pytest.raises(NvContextError, match="closed"):
        context.launch_bound("fill_affine")


# -- refused before anything is sent ------------------------------------------------------------
@pytest.mark.parametrize(
    ("offset", "size"),
    [(-1, 1), (0, 0x2001), (0x2000, 1), (0x1FFF, 2), (0x10000, 1)],
    ids=["before", "one past the end", "at the end", "across the end", "nowhere"],
)
def test_a_span_not_wholly_inside_one_allocation_is_refused_before_anything_is_sent(
    rig: Rig, offset: int, size: int
) -> None:
    context = rig.open()
    va = context.allocate(0x2000)
    context.allocate(0x2000)  # the next one: a span may not run into it either
    rig.sent.clear()
    for call in (
        lambda: context.write_va(va + offset, bytes(size)),
        lambda: context.read_va(va + offset, size),
        lambda: context.read_va_into(va + offset, bytearray(size)),
    ):
        with pytest.raises(ValueError, match="inside one allocation"):
            call()
    assert rig.sent == []


def test_a_span_up_to_the_requested_size_is_allowed_and_one_past_it_is_not(rig: Rig) -> None:
    context = rig.open()
    va = context.allocate(10)  # mapped as a page, but 10 bytes were asked for
    context.write_va(va, bytes(10))
    with pytest.raises(ValueError, match="inside one allocation"):
        context.write_va(va + 10, b"x")


def test_read_va_into_refuses_a_read_only_or_scattered_buffer_before_anything_is_sent(
    rig: Rig,
) -> None:
    context = rig.open()
    va = context.allocate(0x2000)
    rig.sent.clear()
    with pytest.raises(TypeError, match="writable"):
        context.read_va_into(va, memoryview(bytes(0x1000)))
    with pytest.raises(TypeError):
        context.read_va_into(va, memoryview(bytearray(0x2000))[::2])
    assert rig.sent == []


def test_free_of_an_unknown_or_already_freed_address_is_refused(rig: Rig) -> None:
    context = rig.open()
    va = context.allocate(100)
    with pytest.raises(ValueError, match="not allocated"):
        context.free(va + 1)
    context.free(va)
    assert rig.sent == ["free 4096"]
    with pytest.raises(ValueError, match="not allocated"):
        context.free(va)
    with pytest.raises(ValueError, match="inside one allocation"):
        context.write_va(va, b"x")  # freed memory is no longer anyone's


# -- a dock read left armed: nothing more is sent -----------------------------------------------
def test_after_a_held_dock_read_nothing_is_sent_and_close_leaves_the_lock_marked(
    rig: Rig,
) -> None:
    context = rig.open()
    va = context.allocate(0x2000)
    rig.sent.clear()
    rig.session.sram_read_armed = 0x68000
    for call in (
        lambda: context.write_va(va, b"x"),
        lambda: context.read_va(va, 1),
        lambda: context.read_va_into(va, bytearray(1)),
        lambda: context.launch("fill_affine", [va, 1], grid=(1, 1, 1), block=(1, 1, 1)),
        lambda: context.allocate(1),
        lambda: context.free(va),
        context.synchronize,
        context.read_telemetry,
    ):
        with pytest.raises(NvContextError, match="power-cycle the dock"):
            call()
    with pytest.raises(NvBootError, match="power-cycle the dock"):
        context.close()
    assert rig.sent == ["session closed"]  # no fill, no reset: nothing went to the dock
    assert rig.lock_state() is LockState.DIRTY


# -- synchronize and telemetry ------------------------------------------------------------------
def test_synchronize_sends_nothing_and_raises_once_the_card_must_be_reset(rig: Rig) -> None:
    context = rig.open()
    context.synchronize()
    assert rig.sent == []
    rig.break_compute(context)
    with pytest.raises(NvLaunchError, match="reset the card"):
        context.synchronize()
    with pytest.raises(NvLaunchError, match="reset the card"):
        context.read_telemetry()
    assert rig.sent == []


def test_read_telemetry_is_the_device_shape_with_no_serial_number(rig: Rig) -> None:
    context = rig.open()
    context.allocate(100)
    context.allocate(0x3000)
    rig.sent.clear()
    telemetry = context.read_telemetry()
    assert rig.sent == ["dock read"]  # the page only: no check, no launch, no other read
    gpu = telemetry.gpu
    assert gpu is not None
    assert (gpu.vendor, gpu.temperature_c, gpu.power_w) == (GpuVendor.NVIDIA, 33.0, 52.3)
    assert telemetry.vram_total_bytes == VRAM
    assert (telemetry.vram_allocated_bytes, telemetry.vram_cached_bytes) == (0x4000, 0)
    assert telemetry.dock.usb is not None
    assert telemetry.dock.usb.product == DEVICE.product
    assert DEVICE.serial_number not in json.dumps(telemetry.to_dict())
    assert "uuid" not in json.dumps(telemetry.to_dict()).lower()


def test_the_thermal_stop_is_raised_before_a_window_span_or_launch(rig: Rig) -> None:
    # A ring span's stop is the real NvTransfer's: test_on_the_stand_in_the_health_stop_...
    context = rig.open()
    va = context.allocate(0x2000)
    rig.sent.clear()

    def too_hot() -> None:
        rig.sent.append("check")
        msg = "the card is at 85.0 C; work stops at 80 C"
        raise NvLaunchError(msg)

    context._compute.check = too_hot
    for call in (
        lambda: context.write_va(va, bytes(0x100)),
        lambda: context.read_va(va, 1),
        lambda: context.launch("fill_affine", [va, 1], grid=(1, 1, 1), block=(1, 1, 1)),
    ):
        with pytest.raises(NvLaunchError, match=r"85\.0 C"):
            call()
    assert rig.sent == [
        "check",
        "check",
        "refuse? fill_affine",
        "check",
    ]  # and nothing after any of them
    context.read_telemetry()  # telemetry still reads: it is how the heat is seen


# -- close, on every way out --------------------------------------------------------------------
@pytest.mark.parametrize("raised", [RuntimeError("the body failed"), KeyboardInterrupt()])
def test_a_body_that_raises_still_resets_the_card_and_frees_the_lock(
    rig: Rig, raised: BaseException
) -> None:
    with pytest.raises(type(raised)), rig.open():
        raise raised
    assert rig.sent == ["reset", "session closed"]
    assert rig.lock_state() is LockState.FREE


def test_close_twice_resets_once_and_every_call_after_is_refused(rig: Rig) -> None:
    context = rig.open()
    va = context.allocate(10)
    context.close()
    context.close()
    assert rig.sent == ["reset", "session closed"]
    for call in (
        lambda: context.write_va(va, b"x"),
        lambda: context.read_va(va, 1),
        context.synchronize,
        context.read_telemetry,
    ):
        with pytest.raises(NvContextError, match="closed"):
            call()


def test_close_with_compute_broken_still_resets_the_card(rig: Rig) -> None:
    context = rig.open()
    rig.break_compute(context)
    context.close()
    assert rig.sent == ["reset", "session closed"]
    assert rig.lock_state() is LockState.FREE


def test_close_after_a_failed_fill_fills_the_armed_slots_before_the_reset(rig: Rig) -> None:
    context = rig.open()
    rig.session.sram_pending_slots = 6  # a fill that failed between the arm and its data
    context.close()
    assert rig.sent == ["fill"] * 6 + ["reset", "session closed"]
    assert rig.lock_state() is LockState.FREE


def test_a_ctrl_c_during_the_reset_starts_it_again_and_is_reported(rig: Rig) -> None:
    context = rig.open()
    rig.reset_interrupts = 1
    with pytest.raises(NvCloseInterruptedError, match="every step was then finished"):
        context.close()
    assert rig.sent == ["reset", "reset", "session closed"]
    assert rig.lock_state() is LockState.FREE  # the card was reset: nothing is left behind


def test_a_reset_interrupted_every_time_says_the_card_was_not_reset(rig: Rig) -> None:
    context = rig.open()
    rig.reset_interrupts = 99
    with pytest.raises(NvBootError, match="was not reset"):
        context.close()
    assert rig.sent == ["reset"] * 3 + ["session closed"]  # the native close's three tries
    assert rig.lock_state() is LockState.DIRTY


def test_a_failed_fill_at_close_still_resets_the_card(rig: Rig) -> None:
    context = rig.open()
    rig.session.sram_pending_slots, rig.session.fill_fails = 2, True
    with pytest.raises(NvBootError, match="libusb"):
        context.close()
    # The dock still answers its own root bridge, so the reset is sent, as the native close does.
    assert rig.sent == ["fill", "root bridge read", "reset", "session closed"]
    assert rig.lock_state() is LockState.DIRTY  # the failure is said and the lock marked


def test_an_owed_reply_that_never_comes_stops_the_close_before_the_reset(rig: Rig) -> None:
    context = rig.open()
    rig.session.pcie_reply_owed = True
    with pytest.raises(NvBootError, match="power-cycle the dock"):
        context.close()
    assert rig.sent == ["settle", "session closed"]  # the dock answers nothing else: no reset
    assert rig.lock_state() is LockState.DIRTY


def test_a_reset_that_fails_is_raised_and_leaves_the_lock_marked(rig: Rig) -> None:
    context = rig.open()
    rig.reset_fails = NvBootError(NvBootStage.RESET, "the card did not answer after its reset")
    with pytest.raises(NvBootError, match="did not answer after its reset"):
        context.close()
    assert rig.sent == ["reset", "root bridge read", "session closed"]
    assert rig.lock_state() is LockState.DIRTY


def test_a_boot_that_fails_part_way_resets_the_card_and_raises_its_own_error(rig: Rig) -> None:
    rig.boot_fails = NvBootError(NvBootStage.STREAMING_IMAGE, "the booter stopped reading")
    with pytest.raises(NvBootError, match="the booter stopped reading"):
        rig.open()
    assert rig.sent == ["boot", "reset", "session closed"]
    assert rig.lock_state() is LockState.FREE


def test_a_ctrl_c_during_the_boot_resets_the_card_and_is_raised(rig: Rig) -> None:
    rig.boot_fails = KeyboardInterrupt()
    with pytest.raises(KeyboardInterrupt):
        rig.open()
    assert rig.sent == ["boot", "reset", "session closed"]
    assert rig.lock_state() is LockState.FREE


def test_a_ctrl_c_while_the_context_is_made_still_resets_the_card_and_frees_the_lock(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    def interrupted(*_args: object, **_kwargs: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(nv_context, "replace", interrupted)  # ``__init__`` hides the serial with it
    with pytest.raises(KeyboardInterrupt):
        rig.open()
    assert rig.sent == ["reset", "session closed"]
    assert rig.lock_state() is LockState.FREE


# -- the recorded boot and the stand-in card underneath -----------------------------------------
def context_on_the_stand_in(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,  # noqa: ANN401
) -> tuple[NvContext, Any]:
    """``NvContext.on`` the recorded boot, the stand-in answering after the telemetry objects."""
    from tests.fakes.nv_replay import recorded_endpoint  # noqa: PLC0415
    from tests.unit.runtime.test_nv_compute import (  # noqa: PLC0415
        STAND_IN_TIMEOUT_S,
        stand_in_model,
    )

    model = stand_in_model(monkeypatch)  # skips without the recorded boot
    endpoint = recorded_endpoint(model)
    lock = DeviceLock.acquire(DEVICE, lock_dir=tmp_path / "locks")
    held = HeldRtx4090(lock=lock, session=model, endpoint=endpoint, dock=sample_dock())  # ty: ignore[invalid-argument-type]
    context = NvContext.on(held, timeout=STAND_IN_TIMEOUT_S)  # not the machine's speed
    card = endpoint.bdf  # after the reset the card answers its vendor ID: NVIDIA
    model.cfg[(f"{card.bus:02x}:{card.device:02x}.{card.function}", 0, 2)] = deque([0x10DE])
    return context, model


@pytest.fixture
def model_context(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> tuple[NvContext, Any]:  # noqa: ANN401
    return context_on_the_stand_in(monkeypatch, tmp_path)


@pytest.mark.parametrize(
    ("size", "offset"),
    [(1, 0), (4095, 3), (4096, 0), (0x18001, 5)],
    ids=["1 byte", "4,095 at +3", "4,096", "a round and a byte at +5"],
)
def test_on_the_stand_in_spans_round_trip_by_the_stated_path(
    model_context: tuple[NvContext, Any], size: int, offset: int
) -> None:
    context, model = model_context
    va = context.allocate(offset + size)
    data = bytes((i * 13 + 5) & 0xFF for i in range(size))
    copies = model.copies
    context.write_va(va + offset, data)
    assert context.read_va(va + offset, size) == data
    rounds = -(-size // 0x18000)
    assert model.copies - copies == (0 if size < 4096 else 2 * rounds)


@pytest.mark.parametrize("size", [1, 0x18001], ids=["the window", "the ring"])
def test_on_the_stand_in_a_read_whose_check_catches_the_temperature_mid_write_succeeds(
    model_context: tuple[NvContext, Any], size: int
) -> None:
    # Breaks if one read of the telemetry page caught as the firmware writes it ends the read
    # (the 2026-12-20 training run's stop at step 134): the check reads the page once more.
    context, model = model_context
    va = context.allocate(size)
    data = bytes((i * 11 + 3) & 0xFF for i in range(size))
    context.write_va(va, data)
    model.temperature_mid_write = 1
    before = model.whole_dock_reads
    assert context.read_va(va, size) == data
    assert model.whole_dock_reads - before == 2
    assert model.temperature_mid_write == 0


@pytest.mark.parametrize("size", [1, 4095, 4096, 0x18001], ids=["1", "4,095", "4,096", "2 rounds"])
def test_on_the_stand_in_reads_and_ring_writes_check_once_and_window_writes_once_a_second(
    model_context: tuple[NvContext, Any], monkeypatch: pytest.MonkeyPatch, size: int
) -> None:
    # Breaks if both the context and the ring check the card (two 512 KB reads of the dock), if a
    # read skips its check, or if a window write checks again within a second of the last.
    now = [1000.0]
    monkeypatch.setattr(nv_context, "time", SimpleNamespace(monotonic=lambda: now[0]))
    context, model = model_context
    va = context.allocate(size)
    ring = size >= nv_context.WINDOW_BELOW
    for move, checks in (
        (lambda: context.read_va(va, size), 1),  # a read always checks
        (lambda: context.write_va(va, bytes(size)), 1 if ring else 0),  # within the read's second
        (lambda: context.read_va(va, size), 1),
    ):
        before = model.whole_dock_reads
        move()
        assert model.whole_dock_reads - before == checks
    now[0] += 1.0
    before = model.whole_dock_reads
    context.write_va(va, bytes(size))
    assert model.whole_dock_reads - before == 1  # a second later: checked again


def _card_memory_writes(model: Any, monkeypatch: pytest.MonkeyPatch) -> list[int]:  # noqa: ANN401
    """Record every write into the card's memory (registers, such as a dock read's, are not)."""
    written: list[int] = []
    vwrite = model.vwrite

    def recorded(paddr: int, data: bytes) -> None:
        written.append(paddr)
        vwrite(paddr, data)

    monkeypatch.setattr(model, "vwrite", recorded)
    return written


@pytest.mark.parametrize("move", ["write", "read"])
@pytest.mark.parametrize("stop", ["80 C", "a frozen page"])
def test_on_the_stand_in_the_health_stop_comes_before_a_ring_span_writes_and_is_its_own(
    model_context: tuple[NvContext, Any], monkeypatch: pytest.MonkeyPatch, move: str, stop: str
) -> None:
    # Breaks if a ring transfer writes to the card (its semaphore) before the card is checked,
    # or renames the stop's NvLaunchError.
    from chestnut_runtime import nv_compute  # noqa: PLC0415

    context, model = model_context
    va = context.allocate(0x2000)
    if stop == "80 C":
        model.temperature_c, error = 85.0, r"85\.0 C"
    else:
        now = [1000.0]
        monkeypatch.setattr(nv_compute, "time", SimpleNamespace(monotonic=lambda: now[0]))
        model.publishing = False
        context.read_va(va, 1)  # a window read: its check sees the stamp, frozen from now
        now[0], error = 1006.1, "not moved"
    span = {
        "write": lambda: context.write_va(va, bytes(0x2000)),
        "read": lambda: context.read_va(va, 0x2000),
    }[move]
    written, doorbells = _card_memory_writes(model, monkeypatch), model.doorbells
    with pytest.raises(NvLaunchError, match=error):
        span()
    assert (written, model.doorbells) == ([], doorbells)


def test_on_the_stand_in_heat_between_rounds_stops_with_its_own_error_and_after(
    model_context: tuple[NvContext, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    from chestnut_runtime import nv_transfer  # noqa: PLC0415

    context, model = model_context
    va = context.allocate(3 * 0x18000)
    now = [1000.0]
    monkeypatch.setattr(nv_transfer, "time", SimpleNamespace(monotonic=lambda: now[0]))
    compute = context._compute
    real_wait = compute.wait

    def a_second_a_round(*args: Any) -> None:  # noqa: ANN401 - NvCompute.wait's
        real_wait(*args)
        now[0] += 1.0
        model.temperature_c = 85.0  # after round 1: round 2's check sees it

    monkeypatch.setattr(compute, "wait", a_second_a_round)
    with pytest.raises(NvLaunchError, match=r"85\.0 C"):
        context.write_va(va, bytes(3 * 0x18000))
    assert model.copies == 1  # round 1 ran; round 2 never started
    monkeypatch.setattr(compute, "wait", real_wait)
    written = _card_memory_writes(model, monkeypatch)
    for call in (lambda: context.write_va(va, bytes(0x18000)), lambda: context.read_va(va, 1)):
        with pytest.raises(NvLaunchError, match=r"85\.0 C"):
            call()
    assert written == []


def test_on_the_stand_in_a_span_past_the_end_sends_nothing(
    model_context: tuple[NvContext, Any],
) -> None:
    context, model = model_context
    va = context.allocate(0x8000)
    writes = model.writes
    with pytest.raises(ValueError, match="inside one allocation"):
        context.write_va(va + 0x7000, bytes(0x2000))
    assert model.writes == writes


def test_on_the_stand_in_close_after_a_failed_fill_releases_the_slots_and_resets(
    model_context: tuple[NvContext, Any],
) -> None:
    from chestnut_runtime.nv_transfer import NvTransferError  # noqa: PLC0415

    context, model = model_context
    va = context.allocate(0x18000)
    model.fill_fails = True
    with pytest.raises(NvTransferError, match="libusb"):
        context.write_va(va, bytes(0x18000))
    assert model.sram_pending_slots == 6
    model.fill_fails = False
    writes = model.writes
    context.close()
    assert model.sram_pending_slots == 0
    assert model.writes == writes + 6 + 2  # six fills; the bridge's reset bit set and released


@pytest.mark.parametrize("size", [1, 0x18000], ids=["the window", "the ring"])
def test_on_the_stand_in_a_held_dock_read_stops_everything_and_close_sends_nothing(
    model_context: tuple[NvContext, Any], monkeypatch: pytest.MonkeyPatch, size: int
) -> None:
    from chestnut_runtime.nv_transfer import NvTransferError  # noqa: PLC0415

    context, model = model_context
    va = context.allocate(0x18000)
    model.dock_read_times_out = True  # the health check's read of the dock is the first to go
    with pytest.raises((NvContextError, NvTransferError), match="power-cycle the dock") as raised:
        context.read_va(va, size)
    kept = raised.value.__cause__ or raised.value.__context__
    assert "libusb" in str(kept)  # the session's own error, kept

    def untouchable(*_args: object, **_kwargs: object) -> None:
        pytest.fail("the session was used after a dock read was left armed")

    for name in (
        "pcie_peek_u32",
        "pcie_poke_u32",
        "pcie_mem_read",
        "pcie_mem_write",
        "pci_config_read",
        "pci_config_write",
        "sram_arm",
        "sram_fill",
        "sram_write",
        "sram_read_released_by",
        "xdata_read",
    ):
        monkeypatch.setattr(model, name, untouchable)
    with pytest.raises(NvContextError, match="power-cycle the dock"):
        context.read_telemetry()
    with pytest.raises(NvContextError, match="power-cycle the dock"):
        context.write_va(va, b"x")
    with pytest.raises(NvBootError, match="power-cycle the dock"):
        context.close()


def test_on_the_stand_in_a_dock_read_that_times_out_in_a_launch_wait_says_to_power_cycle(
    model_context: tuple[NvContext, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    # Breaks if a launch's wait lets the session's own timeout out without the power-cycle.
    from chestnut_runtime.nv_gsp_rpc import GspFunction  # noqa: PLC0415
    from tests.unit.runtime.test_nv_compute import compiled, scale_kernel, scaling  # noqa: PLC0415

    kernel = scale_kernel("2.0f")
    context, model = model_context
    model.register("scale", compiled(kernel), scaling(2.0))
    va = context.allocate(16)
    model.launch_block_releases = False  # the wait goes on, reading the firmware's queue
    ran = model.launch

    def then_the_dock_stops_answering(qmd_va: int) -> None:
        ran(qmd_va)
        # A message waits, so the wait's next drain of the firmware's queue reads the dock.
        model.send(GspFunction.UCODE_LIBOS_PRINT, b"stand-in: a message")
        model.dock_read_times_out = True

    monkeypatch.setattr(model, "launch", then_the_dock_stops_answering)
    with pytest.raises(NvContextError, match="power-cycle the dock") as raised:
        context.launch(kernel, [va, 4], grid=(1, 1, 1), block=(4, 1, 1))
    assert "libusb" in str(raised.value.__cause__ or raised.value.__context__)

    def untouchable(*_args: object, **_kwargs: object) -> None:
        pytest.fail("the session was used after a dock read was left armed")

    for name in ("pcie_peek_u32", "pcie_poke_u32", "sram_arm", "sram_read_released_by"):
        monkeypatch.setattr(model, name, untouchable)
    with pytest.raises(NvContextError, match="power-cycle the dock"):
        context.synchronize()
    with pytest.raises(NvBootError, match="power-cycle the dock"):
        context.close()


def test_on_the_stand_in_a_card_gone_from_the_bus_is_a_launch_error_from_the_peek(
    model_context: tuple[NvContext, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    # A card off the link may make the dock answer the boot register's read with an error
    # completion rather than a wrong value; the health stop must still be NvLaunchError.
    from chestnut_pci.usb_session import PcieCompletionError  # noqa: PLC0415

    context, model = model_context
    va = context.allocate(PAGE)
    peek = model.pcie_peek_u32

    def unsupported_request(address: int) -> int:
        if address == context._card.endpoint.bar(0).base + NV_PMC_BOOT_0:
            raise PcieCompletionError(1)
        return int(peek(address))

    monkeypatch.setattr(model, "pcie_peek_u32", unsupported_request)
    with pytest.raises(NvLaunchError, match="the card has left the bus") as raised:
        context.write_va(va, b"x")
    assert isinstance(raised.value.__cause__, PcieCompletionError)


_P, _U = NvParam.PTR, NvParam.U32
_OWN = NvKernelSource("own", (_P, _U), 'extern "C" __global__ void own(float *x, unsigned n) {}')


_ONE = (1, 1, 1)


@pytest.mark.parametrize(
    ("name", "args", "grid", "block", "error"),
    [
        ("no_such_kernel", [0x1000] * 2, _ONE, (256, 1, 1), "not a known kernel"),
        ("fill_affine", [0x1000] * 3, _ONE, (256, 1, 1), "takes 2 arguments, got 3"),
        ("fill_affine", [0x1000] * 2, _ONE, (32, 32, 2), "2048 threads"),
        ("fill_affine", [0x1000] * 2, _ONE, (0, 1, 1), "block"),
        ("fill_affine", [0x1000] * 2, _ONE, (1, 1, 65), "block's z runs up to 64"),
        ("fill_affine", [0x1000] * 2, _ONE, (1, 1025, 1), "1025 threads"),  # x, y > 1024 too
        ("fill_affine", [0x1000] * 2, (1 << 31, 1, 1), _ONE, "grid's x runs up to 2147483647"),
        ("fill_affine", [0x1000] * 2, (1, 65536, 1), _ONE, "grid's y runs up to 65535"),
        ("fill_affine", [0x1000] * 2, (1, 1, 65536), _ONE, "grid's z runs up to 65535"),
        (NvKernelSource("no_such_kernel", (_P,)), [0x1000], _ONE, _ONE, "not a known kernel"),
        (NvKernelSource("fill_affine", (_P,)), [0x1000], _ONE, _ONE, "not a known kernel"),
        (_OWN, [0x1000], _ONE, (256, 1, 1), "takes 2 arguments, got 1"),
        (_OWN, [0x1000, -1], _ONE, (256, 1, 1), "arguments"),
        (_OWN, [1 << 64, 4], _ONE, (256, 1, 1), "arguments"),
        (_OWN, [0x1000, 4], _ONE, (1025, 1, 1), "1025 threads"),
        (_OWN, [0x1000, 4], (1, 1 << 16, 1), _ONE, "grid's y runs up to 65535"),
    ],
    ids=[
        "unknown",
        "wrong count",
        "2,048 threads",
        "empty block",
        "block z 65",
        "block y 1,025",
        "grid x 2**31",
        "grid y 65,536",
        "grid z 65,536",
        "unknown, no source",
        "packaged name, other parameters, no source",
        "own: wrong count",
        "own: -1 as u32",
        "own: 2**64 as a pointer",
        "own: 1,025 threads",
        "own: grid y 65,536",
    ],
)
def test_on_a_fresh_context_a_bad_launch_is_refused_before_anything_is_sent_or_compiled(  # noqa: PLR0913, PLR0917
    model_context: tuple[NvContext, Any],
    monkeypatch: pytest.MonkeyPatch,
    name: str | NvKernelSource,
    args: list[int],
    grid: tuple[int, int, int],
    block: tuple[int, int, int],
    error: str,
) -> None:
    context, model = model_context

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
    monkeypatch.setattr(nv_launch, "compile_kernel", untouchable)
    with pytest.raises(NvLaunchError, match=error):
        context.launch(name, args, grid=grid, block=block)


def test_on_a_fresh_context_a_block_past_the_kernels_own_limit_is_refused_before_a_write(
    model_context: tuple[NvContext, Any],
) -> None:
    from chestnut_runtime.nv_kernels import KERNELS, NvKernelBuildError, compile_kernel  # noqa: PLC0415

    # Its registers allow 512 threads in a block, and its launch bound 256 (nvcc's record).
    kernel = "gemm_f16_wmma_tiled"
    try:
        compile_kernel(KERNELS[kernel])
    except NvKernelBuildError as missing:
        pytest.skip(f"{kernel} is neither cached nor compilable: {missing}")
    context, model = model_context
    writes = model.writes
    with pytest.raises(NvLaunchError, match="a block runs 1 to 256"):
        context.launch(kernel, [0x1000] * 3 + [128] * 3, grid=(1, 1, 1), block=(1024, 1, 1))
    assert model.writes == writes


@pytest.mark.parametrize(
    "source",
    [
        'extern "C" __global__ void other(float *x, unsigned n) {}',
        "__global__ void own(float *x, unsigned n) {}",  # no extern "C": the symbol is mangled
    ],
    ids=["another entry", "mangled"],
)
def test_on_a_fresh_context_a_source_without_the_entry_is_refused_before_a_write_naming_it(
    model_context: tuple[NvContext, Any], source: str
) -> None:
    from tests.unit.runtime.test_nv_compute import compiled  # noqa: PLC0415

    kernel = NvKernelSource("own", (_P, _U), source)
    compiled(kernel)  # skips without Docker and the image; nvcc accepts the text
    context, model = model_context
    writes = model.writes
    with pytest.raises(NvLaunchError, match='defines no entry "own"'):
        context.launch(kernel, [0x1000, 4], grid=(1, 1, 1), block=(4, 1, 1))
    assert model.writes == writes
    assert model.launches == []


def test_on_the_stand_in_a_callers_kernel_is_loaded_once_however_often_it_is_launched(
    model_context: tuple[NvContext, Any],
) -> None:
    from tests.unit.runtime.test_nv_compute import (  # noqa: PLC0415
        compiled,
        scale_kernel,
        scaling,
    )

    kernel = scale_kernel("2.0f")
    context, model = model_context
    model.register("scale", compiled(kernel), scaling(2.0))
    va = context.allocate(16)
    context.write_va(va, struct.pack("<4f", 1.0, 2.0, 3.0, 4.0))
    context.launch(kernel, [va, 4], grid=(1, 1, 1), block=(4, 1, 1))
    writes = model.writes
    context.launch(kernel, [va, 4], grid=(1, 1, 1), block=(4, 1, 1))
    second = model.writes - writes
    context.launch(kernel, [va, 4], grid=(1, 1, 1), block=(4, 1, 1))
    assert model.writes - writes == 2 * second  # no upload after the first launch
    assert [launch.name for launch in model.launches] == ["scale"] * 3
    # The stand-in's emulator scaled them, not the kernel.
    assert struct.unpack("<4f", context.read_va(va, 16)) == (8.0, 16.0, 24.0, 32.0)


@pytest.mark.parametrize(
    ("params", "source", "args"),
    [
        ((_P, _U), "unsigned n, float *x", [0x1000, 4]),  # swapped: n would be read as x
        ((_P,), "float *x, unsigned n", [0x1000]),
        ((_P, _U, _U), "float *x, unsigned n", [0x1000, 4, 4]),
    ],
    ids=["swapped", "too few declared", "too many declared"],
)
def test_on_a_fresh_context_kinds_that_disagree_with_the_compiled_parameters_are_refused(
    model_context: tuple[NvContext, Any],
    params: tuple[NvParam, ...],
    source: str,
    args: list[int],
) -> None:
    from tests.unit.runtime.test_nv_compute import compiled  # noqa: PLC0415

    text = f'extern "C" __global__ void own({source}) {{}}'
    kernel = NvKernelSource("own", params, text)
    compiled(kernel)  # skips without Docker and the image; nvcc accepts the text
    context, model = model_context
    writes = model.writes
    with pytest.raises(NvLaunchError, match=r"own: the declared parameters .* the compiled "):
        context.launch(kernel, args, grid=(1, 1, 1), block=(1, 1, 1))
    assert model.writes == writes
    assert model.launches == []


# -- where card memory is: the caller's in AMD's range, the session's own low -------------------
_AMD_RANGE = range(0x2000_0000_0000, 0x2000_0000_0000 + (1 << 44))


def test_on_the_stand_in_allocate_gives_amds_addresses_and_the_session_keeps_its_own_low(
    model_context: tuple[NvContext, Any],
) -> None:
    from tests.unit.runtime.test_nv_compute import compiled, scale_kernel, scaling  # noqa: PLC0415

    context, model = model_context
    kernel = scale_kernel("2.0f")
    model.register("scale", compiled(kernel), scaling(2.0))
    sizes = (4, 4096, 0x18001, 2 << 20)  # a page, a big page and more: both alignments
    made = [context.allocate(size) for size in sizes]
    for va, size in zip(made, sizes, strict=True):
        assert va in _AMD_RANGE, hex(va)
        assert va + size - 1 in _AMD_RANGE, hex(va)
        context.write_va(va, bytes(range(256)) * (size // 256) + bytes(size % 256))
        assert context.read_va(va, size) == bytes(range(256)) * (size // 256) + bytes(size % 256)
    context.write_va(made[0], struct.pack("<f", 1.5))
    context.launch(kernel, [made[0], 1], grid=(1, 1, 1), block=(1, 1, 1))
    assert struct.unpack("<f", context.read_va(made[0], 4)) == (3.0,)
    compute = context._compute
    # Semaphores, kernel images, constants, launch blocks, local memory: under the 40 bits a
    # GPFIFO entry and a release carry. The transfer ring too.
    own = [alloc for alloc in compute._allocs if alloc.va not in made]
    assert own
    assert all(alloc.va + alloc.size <= 1 << 40 for alloc in own)
    assert context._transfer._ring_va + 0x18000 <= 1 << 40


def test_on_the_stand_in_each_allocator_takes_back_only_its_own_addresses(
    model_context: tuple[NvContext, Any],
) -> None:
    context, _model = model_context
    compute = context._compute
    low_vas, data_vas = compute._mm.va_allocator, compute._data_vas  # TinyGrad's TLSFAllocator
    first = context.allocate(4096)
    context.free(first)
    # The context's own allocator, fresh: everything was given back, so the first block again.
    assert context.allocate(4096) == first
    # A data buffer's allocate and free leave the session's allocator as it was, and the reverse.
    # (TinyGrad's is shared by the process, so only its block table is compared, not addresses.)
    low_blocks = dict(low_vas.blocks)
    context.free(context.allocate(8192))
    assert low_vas.blocks == low_blocks
    data_blocks = dict(data_vas.blocks)
    compute.free(compute.alloc(8192))
    assert data_vas.blocks == data_blocks
