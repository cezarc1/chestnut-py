"""The composed boot against a recorded boot of the real card.

The recording holds firmware bytes and card replies, so it is never part of the repository.
Point ``CHESTNUT_NV_BOOT_TRACE`` at it to run these; they skip when it is unset or when the
NVIDIA firmware is not in the verified cache. Nothing here opens the dock.
"""

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

import pytest

from chestnut_runtime.nv_boot_plan import NvBootPlan, compose_nv_boot
from chestnut_runtime.nv_dock_layout import (
    COMMAND_QUEUE,
    FLUSH_PAGE,
    QUEUE_BYTES,
    QUEUE_TABLE,
    SLOT,
)
from chestnut_runtime.nv_firmware import load_nv_firmware, nv_firmware_cached
from chestnut_runtime.nv_gsp_rpc import (
    GspFunction,
    check_result,
    decode_rm_alloc_reply,
    decode_rm_control_reply,
    frame_rpc,
    place_record,
    read_status_queue,
    telemetry_requests,
)
from chestnut_runtime.nv_gsp_sequencer import CoreResume, decode_cpu_sequencer
from chestnut_runtime.nv_gsp_structs import QUEUE_HEADER_BYTES, NvCardFacts
from chestnut_runtime.nv_vbios import VBIOS_BAR0_OFFSET, VBIOS_BYTES
from tests.fakes.nv_replay import (
    DOCK_READ_MARK,
    LAYOUT_MARK,
    STREAM_MARK,
    Json,
    NvBootReplay,
    data_of,
    read_trace,
)

TRACE_ENV = "CHESTNUT_NV_BOOT_TRACE"
_TRACE = os.environ.get(TRACE_ENV, "")

pytestmark = [
    pytest.mark.skipif(not _TRACE, reason=f"set {TRACE_ENV} to a recorded NVIDIA boot"),
    pytest.mark.skipif(
        not nv_firmware_cached(), reason="the NVIDIA 570.190 firmware is not cached"
    ),
]

_PCI_IDS, _PCI_SUBSYSTEM, _PCI_REVISION = 0x00, 0x2C, 0x08
_VRAM_SCRATCH = 0x1183A4  # the scratch register that holds the card's memory in MB
_MB_SHIFT = 20
_WRITE_PTR_AT = 16


@dataclass(frozen=True, slots=True)
class Recorded:
    events: list[Json]
    plan: NvBootPlan
    bar0: int
    bar1: int

    def marks(self, name: str) -> list[Json]:
        return [e for e in self.events if e["op"] == "mark" and e["name"] == name]


def _config_read(events: list[Json], offset: int) -> int:
    for event in events:
        args = event.get("args", {})
        if (
            event["op"] == "pci_config_read"
            and isinstance(args, dict)
            and args["bus"] != 0
            and args["offset"] == offset
        ):
            return int(str(event["result"]))
    msg = f"the recording never read configuration offset 0x{offset:X} of the card"
    raise AssertionError(msg)


def _memory_read(events: list[Json], address: int) -> bytes:
    for event in events:
        args = event.get("args", {})
        if event["op"] == "pcie_mem_read" and isinstance(args, dict) and args["address"] == address:
            return data_of(event["result"])
    msg = f"the recording never read 0x{address:X}"
    raise AssertionError(msg)


@pytest.fixture(scope="module")
def recorded() -> Recorded:
    events = read_trace(Path(_TRACE))
    opened = events[0]
    bar0, bar1 = int(str(opened["bar0"])), int(str(opened["bar1"]))
    windows = json.loads(str(opened["windows"]))
    vram_mb = int.from_bytes(_memory_read(events, bar0 + _VRAM_SCRATCH), "little")
    card = NvCardFacts(
        vram_bytes=vram_mb << _MB_SHIFT,
        bar0_address=bar0,
        bar1_address=bar1,
        bar3_address=int(windows["3"][0]),
        pci_ids=_config_read(events, _PCI_IDS),
        pci_subsystem_ids=_config_read(events, _PCI_SUBSYSTEM),
        pci_revision=_config_read(events, _PCI_REVISION),
    )
    rom = _memory_read(events, bar0 + VBIOS_BAR0_OFFSET)
    assert len(rom) == VBIOS_BYTES
    plan = compose_nv_boot(load_nv_firmware(), rom, card)
    return Recorded(events=events, plan=plan, bar0=bar0, bar1=bar1)


def test_the_composed_dock_image_equals_the_recorded_layout_byte_for_byte(
    recorded: Recorded,
) -> None:
    (layout,) = recorded.marks(LAYOUT_MARK)
    wanted = data_of(layout["dock_memory"])
    got = recorded.plan.dock_image
    differing = [
        hex(page)
        for page in range(0, len(wanted), 0x1000)
        if got[page : page + 0x1000] != wanted[page : page + 0x1000]
    ]
    assert differing == []


def test_the_staged_loader_images_equal_the_recorded_card_memory_writes(recorded: Recorded) -> None:
    (stream,) = recorded.marks(STREAM_MARK)
    before_stream = recorded.events[: recorded.events.index(stream)]
    staged = []
    for event in before_stream:
        args = event.get("args", {})
        if event["op"] == "pcie_mem_write" and isinstance(args, dict):
            address = int(str(args["address"]))
            if address >= recorded.bar1:
                staged.append((address - recorded.bar1, data_of(args["data"])))
    assert recorded.plan.card_writes() == tuple(staged)


def test_the_stream_plan_matches_the_recorded_stream(recorded: Recorded) -> None:
    (stream,) = recorded.marks(STREAM_MARK)
    plan = recorded.plan.stream
    assert (plan.slots, plan.ring_slots, plan.ring_first_slot) == (
        stream["slots"],
        stream["ring_slots"],
        stream["first_ring_slot"],
    )
    assert len(plan.image) == stream["image_bytes"]
    assert hashlib.sha256(plan.image).hexdigest() == stream["image_sha256"]


def _status_read_ptr(recorded: Recorded) -> int:
    last = data_of(recorded.marks(DOCK_READ_MARK)[-1]["data"])
    return read_status_queue(last[:QUEUE_BYTES], 0).read_ptr


def test_the_status_queue_decodes_into_the_messages_the_reference_saw(recorded: Recorded) -> None:
    last = data_of(recorded.marks(DOCK_READ_MARK)[-1]["data"])
    read = read_status_queue(last[:QUEUE_BYTES], 0)
    assert [m.name for m in read.messages] == [
        "GSP_RUN_CPU_SEQUENCER",
        "UCODE_LIBOS_PRINT",
        "UCODE_LIBOS_PRINT",
        "GSP_INIT_DONE",
        "GSP_RM_ALLOC",
        "GSP_RM_ALLOC",
        "GSP_RM_ALLOC",
        "GSP_RM_CONTROL",
        "GSP_RM_CONTROL",
    ]
    assert read.messages[0].length == 6448
    for message in read.messages:
        check_result(message)
    for message in read.messages[4:7]:
        assert decode_rm_alloc_reply(message).status == 0
    for message in read.messages[7:]:
        assert decode_rm_control_reply(message).status == 0
    sequence = decode_cpu_sequencer(read.messages[0].payload)
    assert sequence.steps
    assert isinstance(sequence.steps[-1], CoreResume)


def test_every_recorded_snapshot_decodes_without_error(recorded: Recorded) -> None:
    pointer, seen = 0, []
    for mark in recorded.marks(DOCK_READ_MARK):
        read = read_status_queue(data_of(mark["data"])[:QUEUE_BYTES], pointer)
        seen += [m.name for m in read.messages]
        pointer = read.read_ptr
    assert seen.count("GSP_INIT_DONE") == 1
    assert seen.count("GSP_RUN_CPU_SEQUENCER") == 1


def test_the_encoded_requests_equal_the_recorded_command_queue(recorded: Recorded) -> None:
    plan = recorded.plan
    image = bytearray(plan.dock_image)
    queue = plan.command_queue
    write_ptr, sequence = queue.write_ptr, queue.next_sequence
    entries = COMMAND_QUEUE + 0x1000
    for function, payload in telemetry_requests(plan.telemetry_page_bus).payloads:
        for record in frame_rpc(function, payload, first_sequence=sequence):
            writes, write_ptr = place_record(record, write_ptr=write_ptr, msg_count=queue.msg_count)
            for write in writes:
                image[entries + write.offset : entries + write.offset + len(write.data)] = (
                    write.data
                )
            sequence += 1
    image[COMMAND_QUEUE + _WRITE_PTR_AT : COMMAND_QUEUE + _WRITE_PTR_AT + 4] = write_ptr.to_bytes(
        4, "little"
    )
    status_read_ptr = _status_read_ptr(recorded)
    at = COMMAND_QUEUE + QUEUE_HEADER_BYTES
    image[at : at + 4] = status_read_ptr.to_bytes(4, "little")
    (end,) = recorded.marks("end")
    host_copy = data_of(end["dock_memory_host_copy"])
    assert bytes(image[QUEUE_TABLE:FLUSH_PAGE]) == host_copy[QUEUE_TABLE:FLUSH_PAGE]
    assert bytes(image) == host_copy
    assert [f for f, _ in telemetry_requests(plan.telemetry_page_bus).payloads] == [
        GspFunction.GSP_RM_ALLOC,
        GspFunction.GSP_RM_ALLOC,
        GspFunction.GSP_RM_ALLOC,
        GspFunction.GSP_RM_CONTROL,
        GspFunction.GSP_RM_CONTROL,
    ]


def test_the_replay_harness_accepts_the_composed_layout_and_staged_images(
    recorded: Recorded,
) -> None:
    replay = NvBootReplay(_TRACE)
    image = recorded.plan.dock_image
    for start in range(0, len(image), 4 * SLOT):
        replay.sram_write(image[start : start + 4 * SLOT], slot_start=start // SLOT)
    stream = recorded.plan.stream
    replay.sram_arm(stream.ring_first_slot, stream.ring_slots)
    assert replay.verdict().layout_compared
    staged = [
        write
        for write in replay.expected
        if write[0] == "memory" and isinstance(write[1], int) and write[1] >= recorded.bar1
    ]
    ours = [
        ("memory", recorded.bar1 + offset + at, int.from_bytes(data[at : at + 4], "little"))
        for offset, data in recorded.plan.card_writes()
        for at in range(0, len(data), 4)
    ]
    assert staged == ours
