"""A stand-in for the dock and the card that replays a recorded NVIDIA boot.

The recording (a gzip of JSON lines, one per session call or named mark) holds firmware bytes
and card replies, so it stays on the machine that made it; tests find it through
``CHESTNUT_NV_BOOT_TRACE``.

A boot run against it must make the reference's writes, in the reference's order. Reads are
answered from the recording, per address, in the order the reference saw them (the last value
repeats). What the recording summarises is modelled instead of matched:

- the layout written to the dock's memory before the image stream is compared as final content;
- the image stream is checked by slot count and by the SHA-256 of the image sent;
- while the stream runs the card is "held": a request gets no answer until data has been sent;
- reads of the dock's memory return the recorded snapshots in order (the last repeats);
- writes to the three interrupt registers used to release those reads are not compared.

As on the dock, the bulk pipe belongs to the dock's arms while slots are armed and unfilled
and while a read of its memory waits for its release: a PCIe memory transfer or a dock write
then is a ``ReplayError``. Single registers go through ``pcie_peek_u32`` and ``pcie_poke_u32``,
the control pipe, which are matched like any other read and write.
"""

import base64
import collections
import gzip
import hashlib
import json
import struct
import zlib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Final, TypeVar, cast

from chestnut_pci.pci import PciBarInfo, PciBdf
from chestnut_pci.usb_session import DEFAULT_PCIE_QUIET_S, ReadableBuffer
from chestnut_runtime.nv_gsp_rpc import checksum, frame_record

SLOT: Final = 0x4000
SRAM: Final = 0x80000
PAGE: Final = 0x1000
LEAF_STATUS: Final = 0xB81000 + 4 * (129 // 32)
LEAF_TRIGGER: Final = 0xB81640
MSI_REARM: Final = 0x88704
BULK_IN_ENDPOINT: Final = 0x81
LAYOUT_MARK: Final = "layout in the dock, before any loader"
STREAM_MARK: Final = "image stream begins"
DOCK_READ_MARK: Final = "dock memory read"
_ELEMENT_BYTES: Final = 48  # GSP_MSG_QUEUE_ELEMENT
_RESULT_AT: Final = _ELEMENT_BYTES + 16  # then rpc_message_header_v.rpc_result

Write = tuple[object, ...]
_K = TypeVar("_K")
_V = TypeVar("_V")
Json = dict[str, object]


class ReplayError(AssertionError):
    """The boot under test left the reference."""


def data_of(payload: object) -> bytes:
    """Decode a recorded payload: hex when small, zlib and base64 otherwise."""
    record = cast("Json", payload)
    if "hex" in record:
        return bytes.fromhex(str(record["hex"]))
    return zlib.decompress(base64.b64decode(str(record["z"])))


def as_bytes(data: ReadableBuffer) -> bytes:
    return bytes(memoryview(data).cast("B"))


def show(write: Write) -> str:
    return " ".join(f"0x{part:X}" if isinstance(part, int) else str(part)[:16] for part in write)


def read_trace(path: str | Path) -> list[Json]:
    with gzip.open(path, "rt") as lines:
        return [cast("Json", json.loads(line)) for line in lines]


def _int(record: Json, key: str) -> int:
    value = record[key]
    if not isinstance(value, int):
        msg = f"recorded {key} is {type(value).__name__}, not an int"
        raise TypeError(msg)
    return value


@dataclass(frozen=True, slots=True)
class ReplayVerdict:
    writes_matched: int
    writes_expected: int
    next_expected_write: str | None
    image_slots_sent: int
    image_slots: int
    image_intact: bool
    layout_compared: bool
    dock_memory_reads_served: int
    reply_still_owed: bool


class NvBootReplay:
    """The session a boot sees: the methods of ``UsbSession`` the boot uses, under its names."""

    def __init__(self, path: str | Path, *, until: str = "end") -> None:  # noqa: C901, PLR0912, PLR0915 - one pass over the recording
        events = read_trace(path)
        opened = events[0]
        self.bar0, self.bar0_size = _int(opened, "bar0"), _int(opened, "bar0_size")
        self.bar1, self.bar1_size = _int(opened, "bar1"), _int(opened, "bar1_size")
        self.card = str(opened["card"])
        self.bridges = tuple(str(bridge) for bridge in json.loads(str(opened["bridges"])))
        windows = cast("dict[str, list[int]]", json.loads(str(opened.get("windows", "{}"))))
        self.windows = {int(index): (window[0], window[1]) for index, window in windows.items()}
        self.ignored = {self.bar0 + LEAF_STATUS, self.bar0 + LEAF_TRIGGER, self.bar0 + MSI_REARM}
        self.expected: list[Write] = []
        self.mem: collections.defaultdict[int, collections.deque[int]] = collections.defaultdict(
            collections.deque
        )
        self.cfg: collections.defaultdict[tuple[str, int, int], collections.deque[int]] = (
            collections.defaultdict(collections.deque)
        )
        self.xdata: collections.defaultdict[tuple[int, int], collections.deque[bytes]] = (
            collections.defaultdict(collections.deque)
        )
        self.snapshots: collections.deque[bytes] = collections.deque()
        self.layout = b""
        self.stream: Json = {}
        model, streaming = bytearray(SRAM), False
        for event in events:
            op, args = event["op"], cast("Json", event.get("args", {}))
            if op == "mark":
                name = event["name"]
                if name == until:
                    break
                if name == LAYOUT_MARK:
                    self.layout = data_of(event["dock_memory"])
                elif name == STREAM_MARK:
                    self.stream, streaming = event, True
                    if bytes(model) != self.layout:
                        msg = "the recording's own dock writes do not add up to its layout snapshot"
                        raise RuntimeError(msg)
                elif name == DOCK_READ_MARK:
                    self.snapshots.append(data_of(event["data"]))
            elif op == "pcie_mem_write":
                self.expected += self._dwords(_int(args, "address"), data_of(args["data"]))
            elif op == "pci_config_write":
                where = self._where(args)
                self.expected.append(("config", where, args["offset"], args["value"], args["size"]))
            elif op == "sram_write":
                slots = self._store(model, data_of(args["data"]), _int(args, "slot_start"))
                if streaming:
                    self.expected += slots
            elif op == "xdata_write":
                self.expected.append(("xdata", args["address"], data_of(args["data"]).hex()))
            elif op == "pcie_mem_read":
                data = data_of(event["result"])
                for offset in range(0, len(data), 4):
                    word = int.from_bytes(data[offset : offset + 4], "little")
                    self.mem[_int(args, "address") + offset].append(word)
            elif op == "pci_config_read":
                key = (self._where(args), _int(args, "offset"), _int(args, "size"))
                self.cfg[key].append(_int(event, "result"))
            elif op == "xdata_read":
                key2 = (_int(args, "address"), _int(args, "size"))
                self.xdata[key2].append(data_of(event["result"]))
            elif op == "_bulk_transfer_array" and args["endpoint"] == BULK_IN_ENDPOINT:
                self.snapshots.append(data_of(args["buffer"]))
        self.cursor = 0
        self.matched_log: collections.deque[Write] = collections.deque(maxlen=6)
        self.memory = bytearray(SRAM)
        self.armed = self.filled = self.pulls = 0
        self.image = hashlib.sha256()
        self.image_left = int(cast("int", self.stream.get("image_bytes", 0)))
        self.owed: Callable[[], int] | None = None
        self.filled_since_owed = False
        self.layout_checked = False
        self.releasing = False

    # -- how the recording and the boot under test are put on the same footing ---------------
    @staticmethod
    def _where(args: Json) -> str:
        return f"{_int(args, 'bus'):02x}:{_int(args, 'device'):02x}.{_int(args, 'function')}"

    def _dwords(self, address: int, data: bytes) -> list[Write]:
        if address % 4 or len(data) % 4:
            msg = f"a memory write of {len(data)} bytes at 0x{address:X} is not whole 32-bit words"
            raise ReplayError(msg)
        return [
            ("memory", address + offset, int.from_bytes(data[offset : offset + 4], "little"))
            for offset in range(0, len(data), 4)
            if address + offset not in self.ignored
        ]

    @staticmethod
    def _store(memory: bytearray, data: bytes, slot_start: int) -> list[Write]:
        start = slot_start * SLOT
        if start + len(data) > SRAM:
            msg = f"{len(data)} bytes at slot {slot_start} run past the dock's memory"
            raise ReplayError(msg)
        memory[start : start + len(data)] = data
        last = (start + len(data) - 1) // SLOT if data else slot_start - 1
        return [
            ("dock", slot, hashlib.sha256(memory[slot * SLOT : (slot + 1) * SLOT]).hexdigest())
            for slot in range(slot_start, last + 1)
        ]

    def _wrote(self, writes: list[Write]) -> None:
        for got in writes:
            if self.cursor >= len(self.expected):
                msg = f"write after the reference's last one: {show(got)}"
                raise ReplayError(msg)
            want = self.expected[self.cursor]
            if want != got:
                before = "\n".join(f"      ok  {show(w)}" for w in self.matched_log)
                upcoming = self.expected[self.cursor + 1 : self.cursor + 4]
                after = "\n".join(f"      then {show(w)}" for w in upcoming)
                msg = (
                    f"write {self.cursor + 1} of {len(self.expected)} differs\n{before}\n"
                    f"    WANT  {show(want)}\n    GOT   {show(got)}\n{after}"
                )
                raise ReplayError(msg)
            self.matched_log.append(got)
            self.cursor += 1

    @staticmethod
    def _next(table: dict[_K, collections.deque[_V]], key: _K, what: str) -> _V:
        queue = table.get(key)
        if queue is None or not queue:
            msg = f"the reference never read {what}"
            raise ReplayError(msg)
        return queue.popleft() if len(queue) > 1 else queue[0]

    def _free(self, what: str) -> None:
        if self.owed is not None:
            msg = (
                f"{what} while the card still owes a reply: on the dock this request would be lost"
            )
            raise ReplayError(msg)

    @property
    def held(self) -> bool:
        slots = _int(self.stream, "slots") if self.stream else 0
        return self.armed > 0 and self.filled < slots

    # -- the session as a boot sees it ---------------------------------------------------------
    @property
    def sram_pending_slots(self) -> int:
        return self.armed - self.filled

    @property
    def pcie_reply_owed(self) -> bool:
        return self.owed is not None

    @property
    def sram_read_armed(self) -> int:
        return 0  # the recording never left a read of the dock's memory uncollected

    def _bulk_free(self, what: str) -> None:
        if self.releasing:
            msg = (
                f"{what} on the bulk pipe inside a release, while a read of the dock's memory "
                "is armed: on the dock this transfer would collide with that read"
            )
            raise ReplayError(msg)
        if self.sram_pending_slots:
            msg = (
                f"{what} on the bulk pipe while {self.sram_pending_slots} slots are armed: "
                "on the dock its bytes would go to the armed slots"
            )
            raise ReplayError(msg)

    def pcie_peek_u32(self, address: int) -> int:
        self._free(f"a read of 0x{address:X}")
        return int.from_bytes(self._read_words(address, 4), "little")

    def pcie_poke_u32(self, address: int, value: int) -> None:
        self._free(f"a write of 0x{address:X}")
        self._wrote(self._dwords(address, value.to_bytes(4, "little")))

    def pcie_mem_read(self, address: int, size: int) -> bytes:
        self._free(f"a read of 0x{address:X}")
        self._bulk_free(f"a {size}-byte memory read of 0x{address:X}")
        return self._read_words(address, size)

    def _read_words(self, address: int, size: int) -> bytes:
        if address % 4 or size % 4:
            msg = f"a memory read of {size} bytes at 0x{address:X} is not whole 32-bit words"
            raise ReplayError(msg)
        return b"".join(
            self._next(self.mem, at, f"memory at 0x{at:X}").to_bytes(4, "little")
            for at in range(address, address + size, 4)
        )

    def pcie_mem_write(self, address: int, data: ReadableBuffer) -> None:
        self._free(f"a write of 0x{address:X}")
        self._bulk_free(f"a {len(as_bytes(data))}-byte memory write of 0x{address:X}")
        self._wrote(self._dwords(address, as_bytes(data)))

    def pci_config_read(
        self, bus: int, device: int, function: int, offset: int, size: int = 4
    ) -> int:
        self._free(f"a configuration read at 0x{offset:X}")
        where = f"{bus:02x}:{device:02x}.{function}"
        what = f"{size} configuration bytes at 0x{offset:X} of {where}"
        return self._next(self.cfg, (where, offset, size), what)

    def pci_config_write(  # noqa: PLR0913, PLR0917 - the session's own signature
        self, bus: int, device: int, function: int, offset: int, value: int, size: int = 4
    ) -> None:
        self._free(f"a configuration write at 0x{offset:X}")
        self._wrote([("config", f"{bus:02x}:{device:02x}.{function}", offset, value, size)])

    def xdata_read(self, address: int, size: int) -> bytes:
        return self._next(
            self.xdata, (address, size), f"{size} dock register bytes at 0x{address:X}"
        )

    def xdata_write(self, address: int, data: ReadableBuffer) -> None:
        self._wrote([("xdata", address, as_bytes(data).hex())])

    def sram_write(self, data: ReadableBuffer, *, slot_start: int = 0) -> None:
        self._bulk_free(f"a dock write at slot {slot_start}")
        slots = self._store(self.memory, as_bytes(data), slot_start)
        if self.armed:
            self._wrote(slots)

    def sram_arm(self, slot_start: int, slots: int) -> None:
        if self.releasing:
            msg = "slots armed inside a release, while a read of the dock's memory is armed"
            raise ReplayError(msg)
        if not self.layout_checked:
            self.layout_checked = True
            pages = [
                page
                for page in range(0, SRAM, PAGE)
                if self.memory[page : page + PAGE] != self.layout[page : page + PAGE]
            ]
            if pages:
                msg = "the dock's memory differs from the reference's layout in the pages at " + (
                    ", ".join(f"0x{page:05X}" for page in pages[:24])
                )
                raise ReplayError(msg)
        first, ring = _int(self.stream, "first_ring_slot"), _int(self.stream, "ring_slots")
        if not (first <= slot_start and slot_start + slots <= first + ring):
            msg = f"slots {slot_start}..{slot_start + slots - 1} are armed outside the ring"
            raise ReplayError(msg)
        self.armed += slots

    def sram_fill(self, data: ReadableBuffer) -> None:
        if self.releasing:
            msg = "a fill inside a release, while a read of the dock's memory is armed"
            raise ReplayError(msg)
        payload = as_bytes(data)
        if not payload or len(payload) % SLOT:
            msg = f"a fill of {len(payload)} bytes is not whole slots"
            raise ReplayError(msg)
        if self.filled + len(payload) // SLOT > self.armed:
            msg = "more data is sent than slots are armed"
            raise ReplayError(msg)
        part = payload[: self.image_left]
        self.image.update(part)
        self.image_left -= len(part)
        self.filled += len(payload) // SLOT
        self.filled_since_owed = True

    def sram_read_released_by(
        self,
        size: int,
        release: Callable[[], None],
        *,
        timeout_ms: int = 1000,  # noqa: ARG002 - nothing waits in a replay
    ) -> bytes:
        self._free("a read of the dock's memory")
        self._bulk_free("a read of the dock's memory")
        self.releasing = True
        try:
            release()
        finally:
            self.releasing = False
        return self._snapshot(size)

    def _snapshot(self, size: int) -> bytes:
        if not self.snapshots:
            msg = "the reference never read the dock's memory"
            raise ReplayError(msg)
        data = self.snapshots.popleft() if len(self.snapshots) > 1 else self.snapshots[0]
        self.pulls += 1
        if size > len(data):
            msg = (
                f"{size} bytes of the dock's memory are asked for "
                f"where the reference read {len(data)}"
            )
            raise ReplayError(msg)
        return data[:size]

    def pcie_mem_read32_or_silence(
        self,
        address: int,
        *,
        quiet_s: float = DEFAULT_PCIE_QUIET_S,  # noqa: ARG002 - nothing waits in a replay
    ) -> int | None:
        def answer() -> int:
            recorded = self.mem.get(address)
            if recorded is None or not recorded:
                return 0
            return int.from_bytes(self._read_words(address, 4), "little")

        return self._or_silence(answer)

    def pci_config_read_or_silence(
        self,
        bus: int,  # noqa: ARG002
        device: int,  # noqa: ARG002
        function: int,  # noqa: ARG002
        offset: int,  # noqa: ARG002
        *,
        quiet_s: float = DEFAULT_PCIE_QUIET_S,  # noqa: ARG002
    ) -> int | None:
        return self._or_silence(lambda: 0)  # the card's error log: the reference boot logged none

    def _or_silence(self, answer: Callable[[], int]) -> int | None:
        self._free("a second request")
        if self.held:
            self.owed, self.filled_since_owed = answer, False
            return None
        return answer()

    def pcie_settle(self, *, tries: int = 5) -> int | None:  # noqa: ARG002
        if self.owed is None:
            msg = "a reply is collected that nobody is owed"
            raise ReplayError(msg)
        if not self.filled_since_owed:
            return None
        self.owed = None
        return 0

    def verify_link(self) -> None:
        """Nothing to verify: the recording's link was up."""

    def close(self) -> None:
        """Nothing to close."""

    # -- the verdict ---------------------------------------------------------------------------
    def verdict(self) -> ReplayVerdict:
        slots = _int(self.stream, "slots") if self.stream else 0
        upcoming = self.expected[self.cursor] if self.cursor < len(self.expected) else None
        return ReplayVerdict(
            writes_matched=self.cursor,
            writes_expected=len(self.expected),
            next_expected_write=None if upcoming is None else show(upcoming),
            image_slots_sent=self.filled,
            image_slots=slots,
            image_intact=(
                self.filled >= slots and self.image.hexdigest() == self.stream.get("image_sha256")
            ),
            layout_compared=self.layout_checked,
            dock_memory_reads_served=self.pulls,
            reply_still_owed=self.owed is not None,
        )

    def passed(self) -> bool:
        verdict = self.verdict()
        return (
            self.cursor == len(self.expected)
            and verdict.image_intact
            and self.layout_checked
            and self.owed is None
        )


def _bdf(text: str) -> PciBdf:
    domain, bus, rest = text.split(":")
    device, function = rest.split(".")
    return PciBdf(int(bus, 16), int(device, 16), int(function), int(domain, 16))


@dataclass(frozen=True, slots=True)
class RecordedEndpoint:
    bdf: PciBdf
    bridge_bdfs: tuple[PciBdf, ...]
    bars: tuple[PciBarInfo, ...]

    def bar(self, bar_index: int) -> PciBarInfo:
        (info,) = [bar for bar in self.bars if bar.index == bar_index]
        return info


def recorded_endpoint(replay: NvBootReplay) -> RecordedEndpoint:
    """Return the card's place on the bus as recorded: its address, bridges and BARs."""
    bars = tuple(
        PciBarInfo(index, base, size, prefetch=index != 0, is_64bit=True)
        for index, (base, size) in sorted(replay.windows.items())
    )
    bridges = tuple(_bdf(text) for text in replay.bridges)
    return RecordedEndpoint(bdf=_bdf(replay.card), bridge_bdfs=bridges, bars=bars)


def firmware_reply(function: int, payload: bytes, sequence: int, result: int = 0) -> bytes:
    """Frame a message as the firmware writes it: its result set, its checksum over that."""
    record = bytearray(frame_record(function, payload, sequence=sequence))
    struct.pack_into("<I", record, _RESULT_AT, result)
    struct.pack_into("<I", record, 32, 0)
    length = _ELEMENT_BYTES + 32 + len(payload)
    struct.pack_into("<I", record, 32, checksum(bytes(record[:length])))
    return bytes(record)
