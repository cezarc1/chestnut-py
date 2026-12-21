"""Single-dword card access on the control pipe, and the bulk pipe kept clear while it is armed.

While slots are armed for host data, the dock gives the next bytes on the bulk OUT pipe to
them; while a read of its memory is armed, the bulk IN pipe belongs to that read. A PCIe
memory transfer on either pipe then corrupts the dock's transfer state (on hardware this hung
the dock until it was power-cycled), so the session refuses it. ``pcie_peek_u32`` and
``pcie_poke_u32`` use the control pipe only and stay available.
"""

from collections.abc import Callable

import pytest

from chestnut_pci import ASM24_SRAM_SLOT_SIZE, PcieReplyOwedError, PciMemoryError
from chestnut_pci.usb_session import UsbSession
from tests.fakes.dock import CardRequest, FakeDockLibusb

SLOT = ASM24_SRAM_SLOT_SIZE
REGISTER = 0x1011_0118
HIGH_REGISTER = 0x1_0000_0040


def bulk_memory_operations(session: UsbSession) -> list[Callable[[], object]]:
    return [
        lambda: session.pcie_mem_read(REGISTER, 4),
        lambda: session.pcie_mem_read_into(REGISTER, bytearray(4)),
        lambda: session.pcie_mem_write(REGISTER, b"\x01\x00\x00\x00"),
        lambda: session.pcie_mem_write(REGISTER, bytes(4096)),
    ]


def test_a_peek_reads_one_dword_with_a_single_control_request() -> None:
    fake = FakeDockLibusb()
    fake.memory[REGISTER] = 0xCAFE_F00D
    fake.memory[HIGH_REGISTER] = 0x1234_5678
    with fake.open_session() as session:
        assert session.pcie_peek_u32(REGISTER) == 0xCAFE_F00D
        assert session.pcie_peek_u32(HIGH_REGISTER) == 0x1234_5678
    assert fake.requests == [CardRequest(0x00, REGISTER), CardRequest(0x20, HIGH_REGISTER)]
    assert fake.bulk_out_addresses == []
    assert not any(event.startswith("bulk") for event in fake.events)


def test_a_poke_writes_one_dword_with_a_single_control_request() -> None:
    fake = FakeDockLibusb()
    with fake.open_session() as session:
        session.pcie_poke_u32(REGISTER, 0x614)
        assert session.pcie_peek_u32(REGISTER) == 0x614
    assert fake.requests == [CardRequest(0x40, REGISTER), CardRequest(0x00, REGISTER)]
    assert fake.bulk_out_addresses == []


@pytest.mark.parametrize("address", [REGISTER + 1, -4, 1 << 64])
def test_a_peek_validates_its_address_before_any_request(address: int) -> None:
    fake = FakeDockLibusb()
    with fake.open_session() as session, pytest.raises(PciMemoryError):
        session.pcie_peek_u32(address)
    assert fake.requests == []


def test_a_peek_is_refused_while_a_reply_is_owed() -> None:
    fake = FakeDockLibusb()
    fake.hold()
    with fake.open_session() as session:
        assert session.pcie_mem_read32_or_silence(REGISTER) is None
        with pytest.raises(PcieReplyOwedError):
            session.pcie_peek_u32(REGISTER)
    assert fake.requests == [CardRequest(0x00, REGISTER)]


def test_bulk_memory_transfers_are_refused_while_slots_are_armed_but_peek_and_poke_work() -> None:
    fake = FakeDockLibusb()
    fake.memory[REGISTER] = 0x10
    with fake.open_session() as session:
        session.sram_arm(16, 10)
        for operation in bulk_memory_operations(session):
            with pytest.raises(PciMemoryError, match="10 armed slots"):
                operation()
        assert session.pcie_peek_u32(REGISTER) == 0x10
        session.pcie_poke_u32(REGISTER, 2)
        assert session.sram_pending_slots == 10
        session.sram_fill(bytes(10 * SLOT))
        assert fake.armed_write_bytes == 0  # every armed byte went to its slot, none astray
    assert fake.bulk_out_addresses
    assert fake.requests == [
        CardRequest(0x00, REGISTER),
        CardRequest(0x40, REGISTER),
    ]


def test_inside_a_release_only_the_control_pipe_may_be_used() -> None:
    fake = FakeDockLibusb()
    refused: list[str] = []
    with fake.open_session() as session:

        def release() -> None:
            for operation in [
                *bulk_memory_operations(session),
                lambda: session.sram_write(b"abc"),
                lambda: session.sram_arm(16, 1),
                lambda: session.sram_fill(bytes(SLOT)),
            ]:
                with pytest.raises(PciMemoryError, match="read of the dock's memory is armed"):
                    operation()
                refused.append("refused")
            session.pcie_poke_u32(REGISTER, 129)  # the interrupt that releases the read
            fake.card_writes_trigger()

        assert session.sram_read_released_by(512, release, timeout_ms=1000) == bytes(512)
        assert session.sram_read_armed == 0
        session.sram_write(b"abc")  # the read was collected: the bulk pipe is free again
    assert len(refused) == 7
    assert fake.requests == [CardRequest(0x40, REGISTER)]


def test_a_released_read_that_was_never_collected_keeps_the_bulk_pipe_closed() -> None:
    fake = FakeDockLibusb()
    with fake.open_session() as session:
        assert session.sram_read_armed == 0
        with pytest.raises(RuntimeError):
            session.sram_read_released_by(512, _refuse, timeout_ms=1000)
        assert session.sram_read_armed == 512  # anyone putting the card back can see it
        with pytest.raises(PciMemoryError, match="never collected"):
            session.pcie_mem_write(REGISTER, bytes(4))
        with pytest.raises(PciMemoryError, match="never collected"):
            session.sram_write(b"abc")
        session.pcie_poke_u32(REGISTER, 1)  # the control pipe still works


def _refuse() -> None:
    msg = "the card refused"
    raise RuntimeError(msg)
