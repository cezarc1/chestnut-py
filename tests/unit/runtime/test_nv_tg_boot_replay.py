"""TinyGrad's boot of the card in the dock, against the recorded boot of the real card.

``boot_nv_tinygrad`` must make every write the reference made, in order, and the harness's
verdict must pass. The recording goes on past the boot into the spike's step 5a (three firmware
objects and the telemetry page), which ``start_telemetry`` makes, and ends with the card's
interrupt and completion timeout put back, which the test makes as the reference did.

The recording holds firmware bytes and card replies, so it is never committed: set
``CHESTNUT_NV_BOOT_TRACE`` to its path. TinyGrad's driver fetches its firmware from its own cache;
the replay skips when a file is missing there and never downloads. ``nv_tg_boot`` loads TinyGrad,
so it is imported inside each test: a skipped run leaves the worker without it. Nothing here opens
the dock.
"""

import dataclasses
import hashlib
import os
import struct
import sys
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from typing_extensions import override

from chestnut_pci.pci import PciBarInfo, PciBdf
from chestnut_pci.usb_session import ReadableBuffer
from chestnut_runtime.nv_boot_shared import NvCardNeedsResetError
from chestnut_runtime.nv_card import (
    NV_PMC_BOOT_0,
    NV_PMC_BOOT_42,
    CompletionTimeout,
    DockInterrupt,
    NvBootError,
    NvBootRefusedError,
    NvBootStage,
    NvCard,
    NvDeadline,
    NvGspRequestError,
)
from chestnut_runtime.nv_dock_layout import PAGE, QUEUE_BYTES
from chestnut_runtime.nv_firmware import NV_AD102_FIRMWARE
from chestnut_runtime.nv_gsp_rpc import GspFunction, place_record
from chestnut_runtime.nv_gsp_structs import QueueTxHeader
from tests.fakes.nv_replay import (
    NvBootReplay,
    RecordedEndpoint,
    ReplayError,
    as_bytes,
    firmware_reply,
    recorded_endpoint,
)

TRACE_ENV = "CHESTNUT_NV_BOOT_TRACE"
_TRACE = os.environ.get(TRACE_ENV, "")


def tinygrad_firmware_cached() -> bool:
    """Whether TinyGrad's download cache holds the three files (it names each by its URL's MD5)."""
    home = "~/Library/Caches" if sys.platform == "darwin" else "~/.cache"
    cache = Path(os.environ.get("XDG_CACHE_HOME", home)).expanduser() / "tinygrad/downloads/fw"
    names = (hashlib.md5(e.source_url.encode(), usedforsecurity=False) for e in NV_AD102_FIRMWARE)
    return all((cache / name.hexdigest()).is_file() for name in names)


_has_recording = pytest.mark.skipif(not _TRACE, reason=f"set {TRACE_ENV} to a recorded boot")
_has_firmware = pytest.mark.skipif(
    not tinygrad_firmware_cached(), reason="TinyGrad's cache lacks the 570.190 firmware"
)


def _put_settings_back(replay: NvBootReplay, endpoint: RecordedEndpoint) -> None:
    """Switch the interrupt off and the completion timeout back on, as the reference ended."""
    card = NvCard(replay, endpoint, NvDeadline(1.0, NvBootStage.CLOSING))
    interrupt = DockInterrupt(card, NvBootStage.CLOSING)
    interrupt.routed = True  # the boot leaves it routed, for reads of the dock's memory
    interrupt.off()
    timeout = CompletionTimeout(card, NvBootStage.CLOSING)
    timeout.original = 0  # what the reference found before the boot switched it off
    timeout.restore()


@_has_recording
@_has_firmware
def test_the_tinygrad_boot_makes_every_write_of_the_recorded_boot_in_order() -> None:
    from chestnut_runtime.nv_tg_boot import boot_nv_tinygrad  # noqa: PLC0415 - loads TinyGrad
    from chestnut_runtime.nv_tg_requests import (  # noqa: PLC0415
        drain_status_queue,
        start_telemetry,
    )

    replay = NvBootReplay(_TRACE)
    endpoint = recorded_endpoint(replay)
    card = boot_nv_tinygrad(replay, endpoint)
    # From here the booted card reads the status queue once per batch, where the reference read
    # the dock twice per message: the writes still match, but the recorded snapshots of the dock
    # no longer line up with reads, so the telemetry page is checked on the card instead.
    start_telemetry(card)
    assert drain_status_queue(card) == 0  # every message was read while waiting for replies
    _put_settings_back(replay, endpoint)

    verdict = replay.verdict()
    print(f"replay: {verdict}")  # noqa: T201 - the count of matched writes is the evidence
    assert verdict.writes_matched == verdict.writes_expected, verdict
    assert verdict.image_intact, verdict
    assert verdict.layout_compared, verdict
    assert not verdict.reply_still_owed, verdict
    assert replay.passed()


class _OneStagedBitFlipped(NvBootReplay):
    """The recording, but the first block staged in card memory goes out with one bit flipped."""

    flipped: tuple[int, int] | None = None  # the write it hit: its address and size

    @override
    def pcie_mem_write(self, address: int, data: ReadableBuffer) -> None:
        payload = bytearray(as_bytes(data))
        if len(payload) > PAGE and self.flipped is None:
            payload[PAGE + 3] ^= 0x01
            self.flipped = address, len(payload)
        super().pcie_mem_write(address, payload)


@_has_recording
@_has_firmware
def test_one_flipped_bit_in_the_first_staged_block_leaves_the_reference() -> None:
    from chestnut_runtime.nv_tg_boot import boot_nv_tinygrad  # noqa: PLC0415 - loads TinyGrad

    replay = _OneStagedBitFlipped(_TRACE)
    endpoint = recorded_endpoint(replay)
    with pytest.raises(NvBootError) as left:
        boot_nv_tinygrad(replay, endpoint)
    # The write hit: TinyGrad zeroing card memory at 0x200000 for FWSEC's patched copy (68 KB,
    # its first boot allocation; ``NV_FLCN.prep_ucode``), before the copy is written there.
    assert replay.flipped == (endpoint.bar(1).base + 0x200000, 0x11000)
    assert left.value.stage == NvBootStage.DOCK_LAYOUT
    assert isinstance(left.value.__cause__, ReplayError)
    assert "differs" in str(left.value.__cause__)


# -- the status queue, read once per batch ----------------------------------------------------

_HEADER = QueueTxHeader.for_queue(QUEUE_BYTES)


def _status_queue(replies: list[bytes], start: int) -> tuple[bytes, int]:
    entries, write_ptr = bytearray(_HEADER.msg_count * PAGE), start
    for reply in replies:
        writes, write_ptr = place_record(reply, write_ptr=write_ptr, msg_count=_HEADER.msg_count)
        for write in writes:
            entries[write.offset : write.offset + len(write.data)] = write.data
    header = dataclasses.replace(_HEADER, write_ptr=write_ptr).encode()
    return header.ljust(PAGE, b"\x00") + bytes(entries), write_ptr


class _Words(list[int]):
    """A dword view as TinyGrad's queues index it."""


def _card_with(queue: bytes, read_ptr: int) -> tuple[Any, _Words, list[bytes], list[int]]:
    """Fake a booted card as ``drain_status_queue`` sees it: queue views and the dock's memory."""
    rx, sequences, reads = _Words([read_ptr]), [], []

    def read_dock(size: int) -> bytes:
        reads.append(size)
        return queue[:size]

    stat_q = SimpleNamespace(rx_view=rx, tx_view=_Words(struct.unpack_from("<8I", queue)))
    gsp = SimpleNamespace(stat_q=stat_q, run_cpu_seq=sequences.append)
    gsp.nvdev = SimpleNamespace(gsp=gsp, is_err_state=False)
    card = SimpleNamespace(nvdev=gsp.nvdev, read_dock=read_dock)
    return card, rx, sequences, reads


def test_draining_follows_a_message_past_the_end_of_the_ring_in_one_read() -> None:
    from chestnut_runtime.nv_tg_requests import drain_status_queue  # noqa: PLC0415 - TinyGrad

    sequencer = bytes(range(256)) * 20  # two entries, starting at the last one
    queue, write_ptr = _status_queue(
        [
            firmware_reply(GspFunction.UCODE_LIBOS_PRINT, b"hi", 0),
            firmware_reply(GspFunction.GSP_RUN_CPU_SEQUENCER, sequencer, 1),
            firmware_reply(GspFunction.GSP_RM_CONTROL, b"\x01" * 8, 2),
        ],
        start=15,
    )
    card, rx, sequences, reads = _card_with(queue, 15)
    assert drain_status_queue(card) == 3
    assert rx == [write_ptr] == [2]
    assert sequences == [sequencer]  # the CPU sequencer is run, as TinyGrad's reader does
    assert reads == [QUEUE_BYTES]
    assert drain_status_queue(card) == 0
    assert reads == [QUEUE_BYTES]  # nothing waiting: the dock's memory is not read


@pytest.mark.parametrize(
    ("reply", "error"),
    [
        (firmware_reply(GspFunction.GSP_RM_CONTROL, b"", 0, result=0x1F), "result 0x1F"),
        (firmware_reply(GspFunction.MMU_FAULT_QUEUED, b"", 0), "MMU_FAULT_QUEUED"),
        (firmware_reply(GspFunction.OS_ERROR_LOG, b"\x00" * 12 + b"Xid 13\x00", 0), "Xid 13"),
    ],
    ids=["failed request", "MMU fault", "error log"],
)
def test_draining_raises_when_the_firmware_reports_an_error(reply: bytes, error: str) -> None:
    from chestnut_runtime.nv_tg_requests import drain_status_queue  # noqa: PLC0415 - TinyGrad

    queue, write_ptr = _status_queue([reply], start=4)
    card, rx, _sequences, _reads = _card_with(queue, 4)
    with pytest.raises(NvGspRequestError, match=error):
        drain_status_queue(card)
    assert rx == [write_ptr]  # handed back before raising, so the next read starts after it
    # TinyGrad's sticky flag, which NvCompute refuses on: a fault, not a refused request
    assert card.nvdev.is_err_state == (error != "result 0x1F")


# -- a card a loader has already run on --------------------------------------------------------

_BAR0 = 0x1000_0000


class _AlreadyBootedCard:
    """An AD102 whose protected region is set up: it answers reads and records anything else."""

    pci_ids = 0x268410DE  # the RTX 4090's device and vendor IDs
    boot42 = 0x192A1000

    def __init__(self) -> None:
        self.other_calls: list[str] = []
        self.bdf = PciBdf(2, 0, 0)
        self.bridge_bdfs = (PciBdf(0, 0, 0), PciBdf(1, 0, 0))

    def bar(self, bar_index: int) -> PciBarInfo:
        return PciBarInfo(bar_index, _BAR0, 0x100_0000, prefetch=False, is_64bit=True)

    def pcie_peek_u32(self, address: int) -> int:
        registers = {NV_PMC_BOOT_0: 0x192000A1, NV_PMC_BOOT_42: self.boot42}
        return registers.get(address - _BAR0, 0x05FF2E00)  # WPR2 among the rest: set

    def pci_config_read(
        self, bus: int, device: int, function: int, offset: int, size: int = 4
    ) -> int:
        assert (bus, device, function) == (2, 0, 0)
        value = {0x00: self.pci_ids, 0x2C: 0x16F310DE, 0x08: 0xA1}.get(offset, 0)
        return value & ((1 << 8 * size) - 1)

    def __getattr__(self, name: str) -> Callable[..., None]:
        def record(*_args: object, **_kwargs: object) -> None:
            self.other_calls.append(name)

        return record


def test_a_card_a_loader_has_run_on_is_refused_before_anything_is_written() -> None:
    from chestnut_runtime.nv_tg_boot import boot_nv_tinygrad  # noqa: PLC0415 - loads TinyGrad

    card = _AlreadyBootedCard()
    with pytest.raises(NvCardNeedsResetError, match="WPR2 0x05FF2E00"):
        boot_nv_tinygrad(cast("Any", card), card)
    assert card.other_calls == []


class _Rtx3090(_AlreadyBootedCard):
    pci_ids = 0x220410DE  # a GA102: Ampere, let in by its PCI ID, not booted yet
    boot42 = 0x172A1000


def test_an_ampere_card_is_told_what_its_boot_needs_before_anything_is_written() -> None:
    from chestnut_runtime.nv_tg_boot import boot_nv_tinygrad  # noqa: PLC0415 - loads TinyGrad

    card = _Rtx3090()
    with pytest.raises(
        NvBootRefusedError, match=r"needs NVIDIA's ga102 loaders .* \(PCI IDs 0x220410DE"
    ):
        boot_nv_tinygrad(cast("Any", card), card)
    assert card.other_calls == []
