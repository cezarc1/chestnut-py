import ctypes
import math
import time

import pytest

from chestnut_pci import (
    ASM24_SRAM_SIZE,
    ASM24_SRAM_SLOT_SIZE,
    LibUsbError,
    PciConfigError,
    PcieCompletionError,
    PcieReplyOwedError,
    PcieRequestError,
    PciMemoryError,
    SramRingTransport,
    UsbSessionClosedError,
)
from chestnut_pci.usb import LibusbErrorCode
from tests.fakes.dock import BULK_IN, CardRequest, FakeDockLibusb, RequestState

SLOT = ASM24_SRAM_SLOT_SIZE
SLOTS = ASM24_SRAM_SIZE // SLOT
REGISTER = 0x0011_0000
HIGH_REGISTER = 0x1_0000_0040
CARD_CONFIG = (1 << 24) | 0x40  # bus 1, device 0, function 0, offset 0x40


def pattern(seed: int, size: int = SLOT) -> bytes:
    return bytes((seed + (i >> 8) * 3 + i) & 0xFF for i in range(size))


def slot_of(fake: FakeDockLibusb, slot: int) -> bytes:
    return bytes(fake.sram[slot * SLOT : (slot + 1) * SLOT])


def test_the_session_satisfies_the_ring_protocol() -> None:
    fake = FakeDockLibusb()
    with fake.open_session() as session:
        assert isinstance(session, SramRingTransport)


def test_arms_are_filled_in_the_order_they_were_armed_not_by_slot_number() -> None:
    fake = FakeDockLibusb()
    data = [pattern(0x10 * i) for i in range(3)]
    with fake.open_session() as session:
        session.sram_arm(10, 1)
        session.sram_arm(8, 1)
        session.sram_arm(9, 1)
        assert session.sram_pending_slots == 3
        session.sram_fill(data[0] + data[1])
        assert session.sram_pending_slots == 1
        session.sram_fill(bytearray(data[2]))
        assert session.sram_pending_slots == 0
    assert slot_of(fake, 10) == data[0]
    assert slot_of(fake, 8) == data[1]
    assert slot_of(fake, 9) == data[2]
    assert fake.events == [
        "arm write 10+1",
        "arm write 8+1",
        "arm write 9+1",
        f"fill {2 * SLOT}",
        f"fill {SLOT}",
    ]


def test_one_arm_of_several_slots_takes_one_fill() -> None:
    fake = FakeDockLibusb()
    data = pattern(0x40, 3 * SLOT)
    with fake.open_session() as session:
        session.sram_arm(29, 3)
        session.sram_fill(memoryview(data))
        assert session.sram_pending_slots == 0
    assert bytes(fake.sram[29 * SLOT :]) == data
    assert not fake.write_arms


@pytest.mark.parametrize("size", [0, 1, SLOT - 1, SLOT + 512])
def test_a_fill_that_is_not_whole_slots_is_refused_before_any_transfer(size: int) -> None:
    fake = FakeDockLibusb()
    with fake.open_session() as session:
        session.sram_arm(0, 2)
        with pytest.raises(PciMemoryError, match="whole"):
            session.sram_fill(bytes(size))
        assert session.sram_pending_slots == 2
    assert fake.events == ["arm write 0+2"]


def test_a_fill_larger_than_what_is_armed_is_refused_before_any_transfer() -> None:
    fake = FakeDockLibusb()
    with fake.open_session() as session:
        with pytest.raises(PciMemoryError, match="armed"):
            session.sram_fill(bytes(SLOT))
        session.sram_arm(3, 1)
        with pytest.raises(PciMemoryError, match="armed"):
            session.sram_fill(bytes(2 * SLOT))
    assert fake.events == ["arm write 3+1"]


@pytest.mark.parametrize(
    ("slot_start", "slots", "error"),
    [
        (SLOTS, 1, PciMemoryError),
        (SLOTS - 1, 2, PciMemoryError),
        (0, SLOTS + 1, PciMemoryError),
        (0, 0, PciMemoryError),
        (-1, 1, PciMemoryError),
        (0, -1, PciMemoryError),
        (True, 1, TypeError),
        (0, 1.0, TypeError),
    ],
)
def test_an_arm_outside_the_docks_memory_is_refused_before_any_request(
    slot_start: int, slots: int, error: type[Exception]
) -> None:
    fake = FakeDockLibusb()
    with fake.open_session() as session:
        with pytest.raises(error):
            session.sram_arm(slot_start, slots)
        assert session.sram_pending_slots == 0
    assert fake.events == []


def test_the_whole_memory_can_be_armed_at_once() -> None:
    fake = FakeDockLibusb()
    with fake.open_session() as session:
        session.sram_arm(0, SLOTS)
        assert session.sram_pending_slots == SLOTS
    assert fake.events == [f"arm write 0+{SLOTS}"]


def test_sram_write_still_pads_to_sectors_and_lands_at_its_slot() -> None:
    fake = FakeDockLibusb()
    fake.sram[2 * SLOT : 3 * SLOT] = b"\xee" * SLOT
    with fake.open_session() as session:
        session.sram_write(b"abc", slot_start=2)
        assert session.sram_pending_slots == 0
    assert fake.sram[2 * SLOT : 2 * SLOT + 512] == b"abc" + bytes(509)
    assert fake.sram[2 * SLOT + 512 : 2 * SLOT + 513] == b"\xee"
    assert fake.events == ["arm write 2+1", "fill 512"]


@pytest.mark.parametrize("write", ["sram_write", "sram_fill"])
def test_sram_writes_send_from_the_stage_buffer_never_the_callers_memory(write: str) -> None:
    fake = FakeDockLibusb()
    caller = bytearray(pattern(0x31))  # writable and a whole number of sectors and slots
    with fake.open_session() as session:
        if write == "sram_write":
            session.sram_write(caller, slot_start=1)
        else:
            session.sram_arm(1, 1)
            session.sram_fill(caller)
        stage = session._stage_buf
        assert stage is not None
        assert fake.bulk_out_addresses == [ctypes.addressof(stage)]
    assert slot_of(fake, 1) == bytes(caller)


def test_whole_memory_operations_are_refused_while_write_arms_wait_for_data() -> None:
    fake = FakeDockLibusb()
    with fake.open_session() as session:
        session.sram_arm(4, 1)
        with pytest.raises(PciMemoryError, match="1 armed slot"):
            session.sram_write(b"abc")
        with pytest.raises(PciMemoryError, match="1 armed slot"):
            session.sram_read(512)
        with pytest.raises(PciMemoryError, match="1 armed slot"):
            session.sram_read_released_by(512, fake.card_writes_trigger, timeout_ms=1000)
        session.sram_fill(bytes(SLOT))
        session.sram_write(b"abc")
    assert fake.events == ["arm write 4+1", f"fill {SLOT}", "arm write 0+1", "fill 512"]


def test_a_read_released_by_the_card_returns_the_docks_memory_from_offset_zero() -> None:
    fake = FakeDockLibusb()
    size = 0x12000
    wanted = pattern(0x77, size)
    fake.sram[:size] = wanted
    released: list[str] = []

    def release() -> None:
        released.append("release")
        fake.card_writes_trigger()

    with fake.open_session() as session:
        assert session.sram_read_released_by(size, release, timeout_ms=1000) == wanted
    assert released == ["release"]
    assert fake.events == ["arm read 0+5", "trigger", f"bulk in {size}"]


def test_a_released_read_rounds_to_sectors_but_returns_exactly_what_was_asked() -> None:
    fake = FakeDockLibusb()
    fake.sram[:1024] = pattern(0x01, 1024)
    with fake.open_session() as session:
        got = session.sram_read_released_by(10, fake.card_writes_trigger, timeout_ms=1000)
    assert got == bytes(fake.sram[:10])
    assert fake.events == ["arm read 0+1", "trigger", "bulk in 512"]


def test_a_released_read_of_nothing_neither_arms_nor_releases() -> None:
    fake = FakeDockLibusb()
    with fake.open_session() as session:
        assert session.sram_read_released_by(0, fake.card_writes_trigger, timeout_ms=1000) == b""
    assert fake.events == []


def test_a_read_the_card_never_releases_times_out_and_clears_the_endpoint() -> None:
    fake = FakeDockLibusb()
    with fake.open_session() as session, pytest.raises(LibUsbError) as caught:
        session.sram_read_released_by(512, lambda: None, timeout_ms=50)
    assert caught.value.code == LibusbErrorCode.TIMEOUT
    assert fake.cleared_halts == [BULK_IN]


def test_a_release_that_fails_stops_before_the_bulk_read_and_says_what_is_left_armed() -> None:
    fake = FakeDockLibusb()

    def release() -> None:
        msg = "the card refused"
        raise RuntimeError(msg)

    with fake.open_session() as session, pytest.raises(RuntimeError, match="refused") as caught:
        session.sram_read_released_by(512, release, timeout_ms=1000)
    assert any("still armed" in note for note in caught.value.__notes__)
    assert fake.events == ["arm read 0+1"]


@pytest.mark.parametrize(
    ("size", "timeout_ms", "error"),
    [
        (ASM24_SRAM_SIZE + 1, 1000, PciMemoryError),
        (-1, 1000, PciMemoryError),
        (512, 0, ValueError),
        (512, True, TypeError),
    ],
)
def test_a_released_read_validates_before_any_request(
    size: int, timeout_ms: int, error: type[Exception]
) -> None:
    fake = FakeDockLibusb()
    with fake.open_session() as session, pytest.raises(error):
        session.sram_read_released_by(size, fake.card_writes_trigger, timeout_ms=timeout_ms)
    assert fake.events == []


def test_a_whole_memory_released_read_arms_every_slot() -> None:
    fake = FakeDockLibusb()
    with fake.open_session() as session:
        got = session.sram_read_released_by(
            ASM24_SRAM_SIZE, fake.card_writes_trigger, timeout_ms=1000
        )
    assert len(got) == ASM24_SRAM_SIZE
    assert fake.events[0] == f"arm read 0+{SLOTS}"


def test_an_answered_memory_read_returns_its_value() -> None:
    fake = FakeDockLibusb()
    fake.memory[REGISTER] = 0xCAFE_F00D
    fake.memory[HIGH_REGISTER] = 0x1234_5678
    with fake.open_session() as session:
        assert session.pcie_mem_read32_or_silence(REGISTER) == 0xCAFE_F00D
        assert session.pcie_mem_read32_or_silence(HIGH_REGISTER) == 0x1234_5678
    assert fake.requests == [CardRequest(0x00, REGISTER), CardRequest(0x20, HIGH_REGISTER)]


def test_an_answered_config_read_returns_its_value() -> None:
    fake = FakeDockLibusb()
    fake.config[CARD_CONFIG] = 0x10DE_2684
    with fake.open_session() as session:
        assert session.pci_config_read_or_silence(1, 0, 0, 0x40) == 0x10DE_2684
    assert fake.requests == [CardRequest(0x05, CARD_CONFIG)]


def test_a_held_card_gives_silence_after_the_quiet_time_and_then_owes_one_reply() -> None:
    fake = FakeDockLibusb()
    fake.memory[REGISTER] = 0x55
    fake.hold()
    with fake.open_session() as session:
        began = time.monotonic()
        assert session.pcie_mem_read32_or_silence(REGISTER, quiet_s=0.02) is None
        assert time.monotonic() - began >= 0.02
        assert session.pcie_reply_owed
        assert fake.collects == 0  # silence is decided from the status register, not a collect
        assert fake.status_polls >= 1


def test_silence_then_the_gates_data_then_settle_collects_the_owed_reply() -> None:
    fake = FakeDockLibusb()
    fake.memory[REGISTER] = 0xABCD
    with fake.open_session() as session:
        session.sram_arm(8, 2)
        session.sram_fill(bytes(SLOT))
        fake.hold()  # the card reads slot 9, armed with no data yet
        assert session.pcie_mem_read32_or_silence(REGISTER) is None
        session.sram_fill(pattern(0x09))  # dock memory work is still allowed while a reply is owed
        assert session.pcie_settle() == 0xABCD
        assert not session.pcie_reply_owed
        assert session.pcie_mem_read32_or_silence(REGISTER) == 0xABCD
    assert fake.requests == [CardRequest(0x00, REGISTER), CardRequest(0x00, REGISTER)]


def test_a_settle_that_never_comes_returns_none_and_the_reply_stays_owed() -> None:
    fake = FakeDockLibusb()
    fake.hold()
    with fake.open_session() as session:
        assert session.pci_config_read_or_silence(1, 0, 0, 0x40) is None
        assert session.pcie_settle(tries=3) is None
        assert fake.collects == 3
        assert session.pcie_reply_owed
        with pytest.raises(PcieReplyOwedError):
            session.pcie_mem_read32_or_silence(REGISTER)
        fake.release_hold()
        assert session.pcie_settle(tries=1) == 0
        assert not session.pcie_reply_owed


def test_every_other_request_to_the_card_is_refused_while_a_reply_is_owed() -> None:
    fake = FakeDockLibusb()
    fake.hold()
    with fake.open_session() as session:
        assert session.pcie_mem_read32_or_silence(REGISTER) is None
        refused = [
            lambda: session.pcie_mem_read32_or_silence(REGISTER),
            lambda: session.pci_config_read_or_silence(1, 0, 0, 0),
            lambda: session.pci_config_read(1, 0, 0, 0),
            lambda: session.pci_config_write(1, 0, 0, 4, 0),
            lambda: session.pcie_mem_read(REGISTER, 4),
            lambda: session.pcie_mem_write(REGISTER, b"\x00" * 4),
            lambda: session.pcie_poke_u32(REGISTER, 0),
        ]
        for request in refused:
            with pytest.raises(PcieReplyOwedError, match=f"0x{REGISTER:X}"):
                request()
        assert session.pcie_reply_owed
    assert fake.requests == [CardRequest(0x00, REGISTER)]


def test_settle_with_nothing_owed_is_an_error() -> None:
    fake = FakeDockLibusb()
    with fake.open_session() as session, pytest.raises(PciMemoryError, match="no PCIe reply"):
        session.pcie_settle()
    assert fake.collects == 0


@pytest.mark.parametrize("tries", [0, -1])
def test_settle_needs_at_least_one_try(tries: int) -> None:
    fake = FakeDockLibusb()
    fake.hold()
    with fake.open_session() as session:
        session.pcie_mem_read32_or_silence(REGISTER)
        with pytest.raises(ValueError, match="tries"):
            session.pcie_settle(tries=tries)
        assert session.pcie_reply_owed


def test_a_request_the_dock_reports_failed_raises_and_owes_nothing() -> None:
    fake = FakeDockLibusb()
    fake.fail_next_request = True
    with fake.open_session() as session:
        with pytest.raises(PcieRequestError):
            session.pcie_mem_read32_or_silence(REGISTER)
        assert not session.pcie_reply_owed
        fake.memory[REGISTER] = 7
        assert session.pcie_mem_read32_or_silence(REGISTER) == 7


def test_an_owed_reply_that_comes_back_failed_raises_and_owes_nothing() -> None:
    fake = FakeDockLibusb()
    fake.hold()
    with fake.open_session() as session:
        session.pcie_mem_read32_or_silence(REGISTER)
        fake.held = False
        fake.state = RequestState.ERROR
        with pytest.raises(PcieRequestError):
            session.pcie_settle()
        assert not session.pcie_reply_owed


def test_a_completion_error_is_raised_not_returned_as_a_value() -> None:
    fake = FakeDockLibusb()
    fake.completion_status = 0b001
    with fake.open_session() as session:
        with pytest.raises(PcieCompletionError, match="Unsupported Request"):
            session.pcie_mem_read32_or_silence(REGISTER)
        assert not session.pcie_reply_owed


@pytest.mark.parametrize(
    ("quiet_s", "error"),
    [(0.0, ValueError), (-0.01, ValueError), (math.nan, ValueError), (True, TypeError)],
)
def test_the_quiet_time_must_be_a_positive_number(quiet_s: float, error: type[Exception]) -> None:
    fake = FakeDockLibusb()
    with fake.open_session() as session:
        with pytest.raises(error, match="quiet_s"):
            session.pcie_mem_read32_or_silence(REGISTER, quiet_s=quiet_s)
        with pytest.raises(error, match="quiet_s"):
            session.pci_config_read_or_silence(1, 0, 0, 0, quiet_s=quiet_s)
    assert fake.requests == []


def test_silent_reads_validate_their_address_before_any_request() -> None:
    fake = FakeDockLibusb()
    with fake.open_session() as session:
        with pytest.raises(PciMemoryError, match="aligned"):
            session.pcie_mem_read32_or_silence(REGISTER + 2)
        with pytest.raises(PciMemoryError, match="64 bits"):
            session.pcie_mem_read32_or_silence(1 << 64)
        with pytest.raises(PciConfigError, match="dword"):
            session.pci_config_read_or_silence(1, 0, 0, 0x41)
        with pytest.raises(PciConfigError, match="device"):
            session.pci_config_read_or_silence(1, 32, 0, 0)
    assert fake.requests == []


def test_the_new_operations_refuse_a_closed_session() -> None:
    fake = FakeDockLibusb()
    session = fake.open_session()
    session.close()
    operations = [
        lambda: session.sram_arm(0, 1),
        lambda: session.sram_fill(bytes(SLOT)),
        lambda: session.sram_read_released_by(512, fake.card_writes_trigger, timeout_ms=1000),
        lambda: session.pcie_mem_read32_or_silence(REGISTER),
        lambda: session.pci_config_read_or_silence(1, 0, 0, 0),
        session.pcie_settle,
    ]
    for operation in operations:
        with pytest.raises(UsbSessionClosedError):
            operation()
    assert fake.events == []
