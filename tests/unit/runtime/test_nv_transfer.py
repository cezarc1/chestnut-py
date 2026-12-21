"""Uploads and downloads through the dock's ring, on the recorded boot and then the stand-in card.

``tests/fakes/nv_card_model.py`` plays the dock's rules (the bulk pipe belongs to armed slots and
to an armed read; the firmware's records at 0x40000-0x50000; no refill before the card has read)
and runs the copy engine lazily: work a doorbell starts runs one ring entry per read of card
memory, so a host that does not wait for the copy engine's semaphore refills or reads a slot too
early and is refused. A pass proves the host side's order of requests, not the card or the dock.
Set ``CHESTNUT_NV_BOOT_TRACE`` to the recorded boot; ``nv_transfer`` loads TinyGrad, so it is
imported inside the tests.
"""

import random
from collections import deque
from types import SimpleNamespace
from typing import Any

import pytest

from chestnut_pci.usb_session import PciMemoryError
from tests.unit.runtime.test_nv_compute import compute_on_the_stand_in

ROUND = 0x18000
SLOT = 0x4000


@pytest.fixture
def ring(monkeypatch: pytest.MonkeyPatch) -> tuple[Any, Any, Any]:
    """``NvTransfer`` on compute set up on the stand-in; returns it, the compute and the model."""
    compute, model = compute_on_the_stand_in(monkeypatch)
    from chestnut_runtime.nv_transfer import NvTransfer  # noqa: PLC0415 - loads TinyGrad

    return NvTransfer(compute), compute, model


def test_the_constants_and_copy_engine_words_are_the_designs_and_tinygrads() -> None:
    from chestnut_runtime import nv_transfer  # noqa: PLC0415
    from chestnut_runtime.nv_tinygrad import load  # noqa: PLC0415

    flags = load("tinygrad.runtime.support.nv.program").nv_flags
    assert (nv_transfer.RING_FIRST_SLOT, nv_transfer.RING_SLOTS) == (20, 6)
    assert nv_transfer.ROUND_BYTES == ROUND == 6 * SLOT
    copy = {"data_transfer_type": "non_pipelined", "src_memory_layout": "pitch"}
    assert flags("NVC6B5_LAUNCH_DMA", **copy, dst_memory_layout="pitch") == nv_transfer.LAUNCH_COPY
    release = {"flush_enable": "true", "semaphore_type": "release_one_word_semaphore"}
    assert flags("NVC6B5_LAUNCH_DMA", **release) == nv_transfer.LAUNCH_RELEASE


@pytest.mark.parametrize(
    ("size", "offset"),
    [(1, 0), (ROUND, 0), (ROUND + 1, 0), (300_001, 0), (300_001, 3)],
    ids=["1 byte", "one round", "a round and a byte", "300,001", "300,001 at an odd address"],
)
def test_upload_then_download_round_trips_every_byte(
    ring: tuple[Any, Any, Any], size: int, offset: int
) -> None:
    transfer, compute, model = ring
    data = random.Random(size).randbytes(size)  # noqa: S311 - test data, not a secret
    made = compute.alloc(offset + size)
    compute.poke(made.paddr, b"\xa5" * (offset + size))
    transfer.upload(made.va + offset, data)
    assert compute.peek(made.paddr + offset, size) == data  # through the window: not the ring
    assert compute.peek(made.paddr, offset) == b"\xa5" * offset  # the bytes before, untouched
    back = bytearray(b"\x5a" * size)
    transfer.download(made.va + offset, memoryview(back))
    assert bytes(back) == data
    rounds = -(-size // ROUND)
    assert model.copies == 2 * rounds  # one copy-engine copy a round, each way
    assert model.ring_reads == rounds  # one dock read took each download round


def test_a_transfer_of_nothing_is_refused(ring: tuple[Any, Any, Any]) -> None:
    transfer, compute, _model = ring
    made = compute.alloc(0x1000)
    with pytest.raises(ValueError, match="0 bytes"):
        transfer.upload(made.va, b"")
    with pytest.raises(ValueError, match="0 bytes"):
        transfer.download(made.va, memoryview(bytearray()))


def test_a_download_into_a_read_only_buffer_is_refused_before_anything_is_sent(
    ring: tuple[Any, Any, Any],
) -> None:
    transfer, compute, model = ring
    made = compute.alloc(2 * ROUND)
    writes, copies = model.writes, model.copies
    with pytest.raises(TypeError, match="writable"):
        transfer.download(made.va, memoryview(bytes(2 * ROUND)))
    assert (model.writes, model.copies) == (writes, copies)


def test_a_bulk_transfer_while_slots_are_armed_is_refused_and_surfaces(
    ring: tuple[Any, Any, Any],
) -> None:
    transfer, compute, model = ring
    made = compute.alloc(0x1000)
    model.sram_arm(20, 1)  # armed and never filled: the dock would give the next bulk OUT to it
    with pytest.raises(PciMemoryError, match="refused"):
        model.pcie_mem_read(model.bar1 + made.paddr, 8)
    with pytest.raises(PciMemoryError, match="refused"):
        model.pcie_mem_write(model.bar1 + made.paddr, bytes(8))
    # The health check's read of the dock is the first bulk request: refused as it is, as on the
    # memory window's path.
    with pytest.raises(PciMemoryError, match="refused"):
        transfer.upload(made.va, b"data")
    with pytest.raises(PciMemoryError, match="refused"):
        transfer.download(made.va, memoryview(bytearray(4)))


def test_a_host_write_into_the_firmwares_records_is_refused(ring: tuple[Any, Any, Any]) -> None:
    from tests.fakes.nv_card_model import ModelError  # noqa: PLC0415

    _transfer, _compute, model = ring
    for slot in (16, 19):  # 0x40000-0x50000: the running firmware appends its records here
        with pytest.raises(ModelError, match="0x40000"):
            model.sram_write(bytes(SLOT), slot_start=slot)
        with pytest.raises(ModelError, match="0x40000"):
            model.sram_arm(slot, 1)
    with pytest.raises(ModelError, match="0x40000"):
        model.sram_write(bytes(2 * SLOT), slot_start=15)


def test_a_refill_before_the_card_has_read_is_refused(
    ring: tuple[Any, Any, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.fakes.nv_card_model import ModelError  # noqa: PLC0415

    transfer, compute, _model = ring
    made = compute.alloc(2 * ROUND)
    monkeypatch.setattr(compute, "wait", lambda *_args: None)  # a host that does not wait
    with pytest.raises(ModelError, match="before the card read"):
        transfer.upload(made.va, bytes(2 * ROUND))


def test_the_stand_in_refuses_a_refill_of_a_slot_the_card_has_not_read(
    ring: tuple[Any, Any, Any],
) -> None:
    from tests.fakes.nv_card_model import ModelError  # noqa: PLC0415

    _transfer, _compute, model = ring
    model.sram_arm(20, 1)
    model.sram_fill(bytes(SLOT))
    with pytest.raises(ModelError, match="before the card read"):
        model.sram_arm(20, 1)


def test_a_dock_read_that_times_out_says_power_cycle_and_nothing_is_sent_after(
    ring: tuple[Any, Any, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    from chestnut_runtime.nv_transfer import NvTransferError  # noqa: PLC0415

    transfer, compute, model = ring
    made = compute.alloc(ROUND)
    monkeypatch.setattr(compute, "check", lambda: None)  # it reads the dock too
    model.dock_read_times_out = True  # so it is the ring's own read that times out
    with pytest.raises(NvTransferError, match="power-cycle the dock") as raised:
        transfer.download(made.va, memoryview(bytearray(ROUND)))
    assert "libusb" in str(raised.value.__cause__)  # the session's own error, kept
    assert model.sram_read_armed

    def untouchable(*_args: object, **_kwargs: object) -> None:
        pytest.fail("the session was used after a dock read was left armed")

    for name in (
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
        monkeypatch.setattr(model, name, untouchable)
    for call in (
        lambda: transfer.upload(made.va, b"data"),
        lambda: transfer.download(made.va, memoryview(bytearray(4))),
    ):
        with pytest.raises(NvTransferError, match="power-cycle the dock"):
            call()


def test_a_copy_that_never_completes_leaves_the_card_refusing_work(
    ring: tuple[Any, Any, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    from chestnut_runtime import nv_transfer  # noqa: PLC0415
    from chestnut_runtime.nv_compute import NvLaunchError  # noqa: PLC0415

    transfer, compute, model = ring
    made = compute.alloc(ROUND)
    model.copy_engine_releases = False
    monkeypatch.setattr(nv_transfer, "ROUND_TIMEOUT_S", 0.3)
    with pytest.raises(nv_transfer.NvTransferError, match="upload round 1 of 1"):
        transfer.upload(made.va, bytes(ROUND))
    model.copy_engine_releases = True  # the card would answer now: the objects must not try
    writes = model.writes
    with pytest.raises(NvLaunchError, match="reset the card"):  # the health check's stop
        transfer.upload(made.va, bytes(ROUND))
    with pytest.raises(NvLaunchError, match="reset the card"):
        compute.check()
    assert model.writes == writes


def test_the_card_is_checked_and_the_queue_drained_once_a_second_between_rounds(
    ring: tuple[Any, Any, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    from chestnut_runtime import nv_transfer  # noqa: PLC0415

    transfer, compute, _model = ring
    now, seen = [1000.0], []
    monkeypatch.setattr(nv_transfer, "time", SimpleNamespace(monotonic=lambda: now[0]))
    monkeypatch.setattr(compute, "check", lambda: seen.append(("check", now[0])))
    drained = nv_transfer.drain_status_queue
    monkeypatch.setattr(
        nv_transfer,
        "drain_status_queue",
        lambda card: seen.append(("drain", now[0])) or drained(card),
    )
    made = compute.alloc(5 * ROUND)

    def tick(*_args: object) -> None:  # every round takes 0.25 s
        now[0] += 0.25

    real_wait = compute.wait
    monkeypatch.setattr(compute, "wait", lambda *args: (tick(), real_wait(*args))[1])
    transfer.upload(made.va, bytes(5 * ROUND))
    # before round 1 (none checked yet) and round 5 (a second later); 2 to 4 come too soon
    assert seen == [("check", 1000.0), ("drain", 1000.0), ("check", 1001.0), ("drain", 1001.0)]


def test_upload_checked_leaves_round_1s_check_to_its_caller_and_checks_later_ones_as_upload(
    ring: tuple[Any, Any, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    # nv_queue's launch blocks: NvContext has checked the card within the second.
    from chestnut_runtime import nv_transfer  # noqa: PLC0415

    transfer, compute, _model = ring
    now, seen = [1000.0], []
    monkeypatch.setattr(nv_transfer, "time", SimpleNamespace(monotonic=lambda: now[0]))
    monkeypatch.setattr(compute, "check", lambda: seen.append(now[0]))
    made = compute.alloc(5 * ROUND)
    real_wait = compute.wait

    def a_quarter_second_a_round(*args: Any) -> None:  # noqa: ANN401 - NvCompute.wait's
        now[0] += 0.25
        real_wait(*args)

    monkeypatch.setattr(compute, "wait", a_quarter_second_a_round)
    data = random.Random(5).randbytes(5 * ROUND)  # noqa: S311 - test data, not a secret
    transfer.upload_checked(made.va, data)
    # round 1 unchecked; round 2 checks (this transfer has never checked); 3 to 5 come too soon
    assert seen == [1000.25]
    assert compute.peek(made.paddr, len(data)) == data


def test_an_mmu_fault_between_rounds_stops_the_transfer_and_every_call_after_it(
    ring: tuple[Any, Any, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    # Breaks if a fault the firmware reports outside NvCompute.wait leaves the card usable.
    from chestnut_runtime import nv_transfer  # noqa: PLC0415
    from chestnut_runtime.nv_card import NvGspRequestError  # noqa: PLC0415
    from chestnut_runtime.nv_compute import NvLaunchError  # noqa: PLC0415
    from chestnut_runtime.nv_gsp_rpc import GspFunction  # noqa: PLC0415
    from chestnut_runtime.nv_queue import NvQueue  # noqa: PLC0415

    transfer, compute, model = ring
    queue = NvQueue(compute, transfer)
    made = compute.alloc(3 * ROUND)
    now = [1000.0]
    monkeypatch.setattr(nv_transfer, "time", SimpleNamespace(monotonic=lambda: now[0]))
    real_wait = compute.wait

    def then_a_fault(*args: Any) -> None:  # noqa: ANN401 - NvCompute.wait's
        real_wait(*args)
        now[0] += 1.0
        if args[1] == 1:  # after round 1: the queue is drained before round 2
            model.send(GspFunction.MMU_FAULT_QUEUED, bytes(16))

    monkeypatch.setattr(compute, "wait", then_a_fault)
    with pytest.raises(NvGspRequestError, match="MMU fault"):
        transfer.upload(made.va, bytes(3 * ROUND))
    monkeypatch.setattr(compute, "wait", real_wait)
    writes, doorbells = model.writes, model.doorbells
    for call in (
        lambda: transfer.upload(made.va, bytes(ROUND)),
        lambda: transfer.download(made.va, memoryview(bytearray(ROUND))),
        lambda: queue.enqueue("fill_affine", [made.va, 4], grid=(1, 1, 1), block=(4, 1, 1)),
        lambda: compute.poke(made.paddr, b"\x01\x02\x03\x04"),
        compute.check,
    ):
        with pytest.raises(NvLaunchError, match="reset the card"):
            call()
    assert (model.writes, model.doorbells) == (writes, doorbells)


def test_the_thermal_stop_ends_a_transfer_with_its_own_error(ring: tuple[Any, Any, Any]) -> None:
    from chestnut_runtime.nv_compute import NvLaunchError  # noqa: PLC0415

    transfer, compute, model = ring
    made = compute.alloc(ROUND)
    model.temperature_c = 85.0
    with pytest.raises(NvLaunchError, match=r"85\.0 C"):
        transfer.upload(made.va, bytes(ROUND))


def test_a_failed_fill_leaves_slots_armed_until_release_dock_fills_them(
    ring: tuple[Any, Any, Any],
) -> None:
    from chestnut_runtime.nv_boot_shared import release_dock  # noqa: PLC0415
    from chestnut_runtime.nv_card import NvBootError  # noqa: PLC0415
    from chestnut_runtime.nv_card_reset import secondary_bus_reset  # noqa: PLC0415
    from chestnut_runtime.nv_transfer import NvTransferError  # noqa: PLC0415

    transfer, compute, model = ring
    made = compute.alloc(ROUND)
    model.fill_fails = True  # a USB error, or Ctrl-C, between the arm and its data
    with pytest.raises(NvTransferError, match="libusb"):
        transfer.upload(made.va, bytes(ROUND))
    assert model.sram_pending_slots == 6
    endpoint = compute.card.endpoint
    with pytest.raises(NvBootError, match="6 slots armed"):
        secondary_bus_reset(model, endpoint, sleep=lambda _s: None)
    model.fill_fails = False
    release_dock(model)  # filler to every armed slot, as after a stopped image stream
    assert model.sram_pending_slots == 0
    card = endpoint.bdf  # after the reset the card answers its vendor ID: NVIDIA
    model.cfg[(f"{card.bus:02x}:{card.device:02x}.{card.function}", 0, 2)] = deque([0x10DE])
    writes = model.writes
    secondary_bus_reset(model, endpoint, sleep=lambda _s: None)
    assert model.writes == writes + 2  # the bridge's reset bit set, then released


def test_release_dock_sends_nothing_while_a_dock_read_is_held(
    ring: tuple[Any, Any, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    from chestnut_runtime.nv_boot_shared import release_dock  # noqa: PLC0415
    from chestnut_runtime.nv_card import NvDockUnresponsiveError  # noqa: PLC0415
    from chestnut_runtime.nv_transfer import NvTransferError  # noqa: PLC0415

    transfer, compute, model = ring
    made = compute.alloc(ROUND)
    model.dock_read_times_out = True
    with pytest.raises(NvTransferError, match="power-cycle the dock"):
        transfer.download(made.va, memoryview(bytearray(ROUND)))

    def untouchable(*_args: object, **_kwargs: object) -> None:
        pytest.fail("release_dock used the session while a dock read was held")

    for name in ("pcie_poke_u32", "pcie_settle", "sram_fill", "sram_arm", "pci_config_write"):
        monkeypatch.setattr(model, name, untouchable)
    with pytest.raises(NvDockUnresponsiveError, match=r"(?i)power-cycle the dock"):
        release_dock(model)
