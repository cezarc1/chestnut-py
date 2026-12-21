"""The replay harness's rules, on a small recording made up here."""

import base64
import gzip
import hashlib
import json
import zlib
from pathlib import Path

import pytest

from tests.fakes.nv_replay import LEAF_TRIGGER, NvBootReplay, ReplayError

BAR0, BAR1 = 0x10000000, 0x800000000
SLOT, SRAM = 0x4000, 0x80000
IMAGE = bytes(range(256)) * 160  # 2.5 slots


def payload(data: bytes) -> dict[str, object]:
    if len(data) <= 64:
        return {"n": len(data), "hex": data.hex()}
    return {"n": len(data), "z": base64.b64encode(zlib.compress(data)).decode()}


def layout() -> bytes:
    memory = bytearray(SRAM)
    memory[0x12000:0x12004] = b"meta"
    return bytes(memory)


def write_trace(path: Path) -> None:
    def op(name: str, args: dict[str, object], result: object = None) -> dict[str, object]:
        return {"op": name, "args": args, "result": result}

    events = [
        {
            "op": "mark",
            "name": "card opened",
            "card": "0000:02:00.0",
            "bar0": BAR0,
            "bar0_size": 0x1000000,
            "bar1": BAR1,
            "bar1_size": 0x800000000,
            "windows": json.dumps({"0": [BAR0, 0x1000000]}),
            "bridges": "[]",
        },
        op("pcie_mem_read", {"address": BAR0, "size": 4}, payload(b"\x01\x00\x00\x00")),
        op("pcie_mem_read", {"address": BAR0, "size": 4}, payload(b"\x02\x00\x00\x00")),
        op(
            "pci_config_read",
            {"bus": 2, "device": 0, "function": 0, "offset": 0, "size": 4},
            0x268410DE,
        ),
        op("xdata_read", {"address": 0xF000, "size": 4}, payload(b"abcd")),
        op("pcie_mem_write", {"address": BAR1, "data": payload(b"\x00" * 8)}),
        op(
            "pci_config_write",
            {"bus": 2, "device": 0, "function": 0, "offset": 4, "value": 7, "size": 2},
        ),
        op("xdata_write", {"address": 0xB000, "data": payload(b"\x01")}),
        op("sram_write", {"slot_start": 4, "data": payload(layout()[4 * SLOT : 5 * SLOT])}),
        {
            "op": "mark",
            "name": "layout in the dock, before any loader",
            "dock_memory": payload(layout()),
        },
        {
            "op": "mark",
            "name": "image stream begins",
            "slots": 3,
            "ring_slots": 2,
            "first_ring_slot": 16,
            "image_bytes": len(IMAGE),
            "image_sha256": hashlib.sha256(IMAGE).hexdigest(),
        },
        op(
            "pcie_mem_write", {"address": BAR0 + LEAF_TRIGGER, "data": payload(b"\x81\x00\x00\x00")}
        ),
        op("pcie_mem_write", {"address": BAR0 + 0x110C00, "data": payload(b"\x00" * 4)}),
        op("sram_write", {"slot_start": 26, "data": payload(b"\x07" * SLOT)}),
        {"op": "mark", "name": "dock memory read", "data": payload(b"\x09" * 0x100)},
        {"op": "mark", "name": "dock memory read", "data": payload(b"\x0a" * 0x100)},
        {"op": "mark", "name": "end"},
    ]
    with gzip.open(path, "wt") as out:
        for event in events:
            out.write(json.dumps(event) + "\n")


@pytest.fixture
def replay(tmp_path: Path) -> NvBootReplay:
    path = tmp_path / "boot.jsonl.gz"
    write_trace(path)
    return NvBootReplay(path)


def run_the_reference(replay: NvBootReplay) -> None:
    replay.pcie_mem_write(BAR1, b"\x00" * 8)
    replay.pci_config_write(2, 0, 0, 4, 7, 2)
    replay.xdata_write(0xB000, b"\x01")
    replay.sram_write(layout()[0x10000:0x20000], slot_start=4)
    replay.sram_arm(16, 2)
    assert replay.sram_pending_slots == 2
    assert replay.pcie_mem_read32_or_silence(BAR0) is None  # held: the card owes this reply
    assert replay.pcie_reply_owed
    assert replay.pcie_settle() is None  # nothing sent since: still held
    replay.sram_fill(IMAGE[:SLOT])
    assert replay.pcie_settle() == 0
    replay.sram_fill(IMAGE[SLOT : 2 * SLOT])
    replay.sram_arm(16, 1)
    replay.sram_fill(IMAGE[2 * SLOT :].ljust(SLOT, b"\x00"))
    replay.pcie_mem_write(BAR0 + LEAF_TRIGGER, b"\x81\x00\x00\x00")  # not compared
    replay.pcie_mem_write(BAR0 + 0x110C00, b"\x00" * 4)
    replay.sram_write(b"\x07" * SLOT, slot_start=26)


def test_a_boot_that_makes_the_references_writes_passes(replay: NvBootReplay) -> None:
    run_the_reference(replay)
    verdict = replay.verdict()
    assert replay.passed()
    assert (verdict.writes_matched, verdict.writes_expected) == (
        6,
        6,
    )  # the 8-byte write is two dwords
    assert verdict.image_intact
    assert verdict.layout_compared
    assert not verdict.reply_still_owed
    assert verdict.next_expected_write is None


def test_reads_come_back_in_the_references_order_and_the_last_repeats(replay: NvBootReplay) -> None:
    assert replay.pcie_mem_read(BAR0, 4) == b"\x01\x00\x00\x00"
    assert replay.pcie_mem_read(BAR0, 4) == b"\x02\x00\x00\x00"
    assert replay.pcie_mem_read(BAR0, 4) == b"\x02\x00\x00\x00"
    assert replay.pci_config_read(2, 0, 0, 0) == 0x268410DE
    assert replay.xdata_read(0xF000, 4) == b"abcd"
    with pytest.raises(ReplayError, match="never read memory at 0x10000004"):
        replay.pcie_mem_read(BAR0 + 4, 4)
    released: list[bool] = []
    assert (
        replay.sram_read_released_by(0x10, lambda: released.append(True), timeout_ms=10)
        == b"\x09" * 0x10
    )
    assert replay.sram_read_released_by(0x10, lambda: None, timeout_ms=10) == b"\x0a" * 0x10
    assert replay.sram_read_released_by(0x10, lambda: None, timeout_ms=10) == b"\x0a" * 0x10
    assert released == [True]
    with pytest.raises(ReplayError, match="asked for"):
        replay.sram_read_released_by(0x200, lambda: None, timeout_ms=10)


def test_a_write_that_differs_from_the_reference_is_reported(replay: NvBootReplay) -> None:
    with pytest.raises(ReplayError, match="write 2 of 6 differs") as error:
        replay.pcie_mem_write(BAR1, b"\x00\x00\x00\x00\x01\x00\x00\x00")
    assert "WANT" in str(error.value)
    assert "GOT" in str(error.value)


def test_a_layout_that_differs_is_refused_at_the_first_arm(replay: NvBootReplay) -> None:
    replay.pcie_mem_write(BAR1, b"\x00" * 8)
    replay.pci_config_write(2, 0, 0, 4, 7, 2)
    replay.xdata_write(0xB000, b"\x01")
    with pytest.raises(ReplayError, match="0x12000"):
        replay.sram_arm(16, 2)


def test_arms_outside_the_ring_and_unarmed_fills_are_refused(replay: NvBootReplay) -> None:
    replay.sram_write(layout()[0x10000:0x20000], slot_start=4)
    with pytest.raises(ReplayError, match="outside the ring"):
        replay.sram_arm(17, 2)
    with pytest.raises(ReplayError, match="outside the ring"):
        replay.sram_arm(15, 1)
    replay.sram_arm(16, 1)
    with pytest.raises(ReplayError, match="more data"):
        replay.sram_fill(bytes(2 * SLOT))
    with pytest.raises(ReplayError, match="whole slots"):
        replay.sram_fill(bytes(100))


def test_a_second_request_while_a_reply_is_owed_is_refused(replay: NvBootReplay) -> None:
    replay.sram_write(layout()[0x10000:0x20000], slot_start=4)
    replay.sram_arm(16, 2)
    assert replay.pci_config_read_or_silence(2, 0, 0, 0x104) is None
    with pytest.raises(ReplayError, match="still owes a reply"):
        replay.pcie_mem_read(BAR0, 4)
    with pytest.raises(ReplayError, match="still owes a reply"):
        replay.pcie_mem_read32_or_silence(BAR0)


def test_collecting_a_reply_nobody_is_owed_is_refused(replay: NvBootReplay) -> None:
    with pytest.raises(ReplayError, match="nobody is owed"):
        replay.pcie_settle()


def test_a_wrong_image_is_not_intact(replay: NvBootReplay) -> None:
    replay.pcie_mem_write(BAR1, b"\x00" * 8)
    replay.pci_config_write(2, 0, 0, 4, 7, 2)
    replay.xdata_write(0xB000, b"\x01")
    replay.sram_write(layout()[0x10000:0x20000], slot_start=4)
    replay.sram_arm(16, 2)
    replay.sram_fill(bytes(2 * SLOT))
    replay.sram_arm(16, 1)
    replay.sram_fill(bytes(SLOT))
    assert not replay.verdict().image_intact
    assert not replay.passed()
