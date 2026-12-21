"""A small model of an RTX 4090 behind the dock, enough for the NVIDIA boot's sequencing.

It answers the registers the boot reads, runs the two loaders when they are started (each
"halts" at once, the second only after its whole image stream arrived), holds the card's
requests while the second loader waits for image data, and plays the firmware: a status
queue with a CPU-sequencer message and "init done", then a reply to every alloc and control
request. Knobs make each stage fail. This is orchestration testing, not hardware validation.

Like the dock, it fails a PCIe memory transfer or dock write on the bulk pipe while slots are
armed and unfilled, or inside the release of a read of the dock's memory (``BulkPipeError``,
not a ``ChestnutError``, so no boot code can mistake it for a card's answer); single registers
go through ``pcie_peek_u32`` and ``pcie_poke_u32``. With ``wedge_at_settle`` the dock stops
answering at the first owed reply collected, as it did on hardware, and then answers nothing.
"""

import hashlib
import struct
from collections.abc import Callable
from dataclasses import dataclass, field

from chestnut_pci.errors import ChestnutError
from chestnut_pci.pci import PciBarInfo, PciBdf
from chestnut_pci.usb_session import (
    DEFAULT_PCIE_QUIET_S,
    PcieReplyOwedError,
    PcieRequestError,
    ReadableBuffer,
)
from chestnut_runtime import nv_card as nv
from chestnut_runtime import nv_falcon
from chestnut_runtime.nv_dock_layout import COMMAND_QUEUE, DOCK_BYTES, QUEUE_BYTES, SLOT
from chestnut_runtime.nv_gsp_rpc import (
    GspFunction,
    checksum,
    frame_record,
    place_record,
    read_status_queue,
)
from chestnut_runtime.nv_gsp_structs import QueueTxHeader

CARD = PciBdf(2, 0, 0)
BRIDGES = (PciBdf(0, 0, 0), PciBdf(1, 0, 0))
BAR0, BAR1, BAR3 = 0x10000000, 0x800000000, 0x1000000000
VRAM_MB = 0x5FF4
WPR2_AFTER_FWSEC = 0x05FF2E00
SCRATCH = 0x00ABC0  # a register only the fake's sequencer message touches
MSI_AT, EXPRESS_AT, AER_AT = 0x68, 0x78, 0x100


class BulkPipeError(AssertionError):
    """A bulk-pipe transfer the dock would have given to an arm: a bug in the code under test."""


def as_bytes(data: ReadableBuffer) -> bytes:
    return bytes(memoryview(data).cast("B"))


class FakeClock:
    """Time that moves 1 ms each time it is read, and by the amount slept."""

    def __init__(self) -> None:
        self.now = 0.0
        self.slept = 0.0

    def __call__(self) -> float:
        self.now += 0.001
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds
        self.slept += seconds


def card_config() -> bytearray:
    config = bytearray(0x1000)
    struct.pack_into("<I", config, 0x00, 0x268410DE)
    struct.pack_into("<H", config, 0x04, 0x0003)
    config[0x08] = 0xA1
    struct.pack_into("<I", config, 0x2C, 0x51071028)
    config[0x34] = 0x60
    config[0x60:0x62] = bytes([0x01, MSI_AT])  # power management, then MSI
    config[MSI_AT : MSI_AT + 2] = bytes([nv.CAP_ID_MSI, EXPRESS_AT])
    struct.pack_into("<H", config, MSI_AT + 2, 0x0080)
    config[EXPRESS_AT : EXPRESS_AT + 2] = bytes([nv.CAP_ID_EXPRESS, 0])
    struct.pack_into("<I", config, EXPRESS_AT + nv.EXPRESS_DEVICE_CAPABILITIES_2, 0x00070013)
    struct.pack_into("<I", config, AER_AT, 0x00010001)
    return config


def sequencer_payload() -> bytes:
    """Build a sequencer message: register steps, then the core reset, start, halt, resume."""
    words = [
        *(0, SCRATCH, 5),  # write
        *(1, SCRATCH, 0x30, 0xF0),  # modify
        *(2, SCRATCH, 0xFF, 0x35, 1000, 0),  # poll
        *(3, 10),  # delay
        *(4, SCRATCH, 0),  # save
        5,
        6,
        7,
        8,
    ]
    header = struct.pack("<II8I", 0x400, len(words), *([0] * 8))
    return header + struct.pack(f"<{len(words)}I", *words)


@dataclass
class FakeNvCard:
    """Session and endpoint at once. Knobs: what the card says, and where it stops."""

    rom: bytes
    stream_slots: int
    boot42: int = 0x192A1000
    pci_ids: int = 0x268410DE
    wpr2_at_start: int = 0
    timeout_off_supported: bool = True
    fwsec_halts: bool = True
    booter_failures: int = 0  # boots in which the booter leaves a non-zero mailbox
    firmware_starts: bool = True
    answer_requests: bool = True
    request_status: int = 0
    wedge_at_settle: bool = False
    # The card's uncorrectable error status, and whether it answers that read while held at
    # a gate (then the read the reply is owed for is one of the reader's registers).
    aer_status: int = 0
    aer_answers_while_held: bool = False
    wedged: bool = False
    requests_while_wedged: int = 0
    bulk_memory_accesses: list[tuple[str, int, int]] = field(default_factory=list)
    bdf: PciBdf = CARD
    bridge_bdfs: tuple[PciBdf, ...] = BRIDGES
    config: dict[PciBdf, bytearray] = field(default_factory=dict)
    regs: dict[int, int] = field(default_factory=dict)
    dock: bytearray = field(default_factory=lambda: bytearray(DOCK_BYTES))
    resets: int = 0
    reopened: int = 0
    releases: int = 0  # reads of the dock's memory the card's interrupt released
    at_reset: list[tuple[int, int]] = field(default_factory=list)  # (device control 2, MSI)
    writes_at_reset: list[int] = field(default_factory=list)  # register writes made by then
    boots: int = 0
    written: list[tuple[int, int]] = field(default_factory=list)
    requests: list[tuple[int, bytes]] = field(default_factory=list)
    image: "hashlib._Hash" = field(default_factory=hashlib.sha256)
    image_bytes: int = 0
    closed: bool = False
    # The card's interrupt stops releasing reads of the dock's memory.
    releases_stop: bool = False
    # A read of the dock's memory armed and never collected. Like the dock, a card reset does
    # not clear it.
    read_armed: int = 0

    def __post_init__(self) -> None:
        self._power_on()

    def close(self) -> None:
        """Close the session, as ``UsbSession.close`` does."""
        self.closed = True

    # -- state -----------------------------------------------------------------------------
    def _power_on(self) -> None:
        self.config[CARD] = card_config()
        struct.pack_into("<I", self.config[CARD], 0x00, self.pci_ids)
        struct.pack_into(
            "<I", self.config[CARD], AER_AT + nv.AER_UNCORRECTABLE_STATUS, self.aer_status
        )
        if not self.timeout_off_supported:
            struct.pack_into("<I", self.config[CARD], 0x9C, 0x00070003)
        for bridge in BRIDGES:
            if bridge not in self.config:
                self.config[bridge] = bytearray(0x1000)
                struct.pack_into("<I", self.config[bridge], 0, 0x24631B21)  # the dock's bridges
        self.regs = {
            nv.NV_PMC_BOOT_0: 0x192000A1,
            nv.NV_PMC_BOOT_42: self.boot42,
            nv.NV_PFB_PRI_MMU_WPR2_ADDR_HI: self.wpr2_at_start if not self.resets else 0,
            nv.NV_PGC6_AON_SECURE_SCRATCH_GROUP_05_PRIV_LEVEL_MASK: 0x8B8F,
            nv.NV_PGC6_AON_SECURE_SCRATCH_GROUP_05_0: 0x3FF,
            nv.NV_PGC6_AON_SECURE_SCRATCH_GROUP_42: VRAM_MB,
        }
        for base in (nv_falcon.GSP_FALCON, nv_falcon.SEC2_FALCON):
            self.regs[base + nv_falcon.FALCON_HWCFG2] = 0x67B7
        self.armed: list[int] = []
        self.owed: int | None = None
        self.filled_since_owed = False
        self.booter_running = False
        self.sec2_restarted = False
        self.riscv_selected = False
        self.stream_filled = 0
        self.cmd_read = 0
        self.status: list[bytes] = []
        self.status_sequence = 0
        self.releasing = False

    @property
    def bus_held_in_reset(self) -> bool:
        """Whether the bridge above the card still holds its bus in reset (link down)."""
        control = self.config[BRIDGES[-1]][nv.PCI_BRIDGE_CONTROL]
        return bool(control & nv.BRIDGE_SECONDARY_BUS_RESET)

    def settings(self) -> tuple[int, int]:
        """Return the card's device control 2 and MSI control, as they stand."""
        config = self.config[CARD]
        control = EXPRESS_AT + nv.EXPRESS_DEVICE_CONTROL_2
        return (
            int.from_bytes(config[control : control + 2], "little"),
            int.from_bytes(config[MSI_AT + 2 : MSI_AT + 4], "little"),
        )

    @property
    def held(self) -> bool:
        return self.booter_running and bool(self.armed)

    # -- endpoint --------------------------------------------------------------------------
    def bar(self, bar_index: int) -> PciBarInfo:
        bases = {0: (BAR0, 16 << 20), 1: (BAR1, 32 << 30), 3: (BAR3, 32 << 20)}
        base, size = bases[bar_index]
        return PciBarInfo(bar_index, base, size, prefetch=bar_index != 0, is_64bit=True)

    # -- session: card access --------------------------------------------------------------
    @property
    def sram_pending_slots(self) -> int:
        return len(self.armed)

    @property
    def pcie_reply_owed(self) -> bool:
        return self.owed is not None

    @property
    def sram_read_armed(self) -> int:
        return self.read_armed

    def _answering(self) -> None:
        if self.wedged:
            self.requests_while_wedged += 1
            raise PcieRequestError(0xFF)

    def _bulk_free(self, what: str) -> None:
        if self.read_armed:
            msg = f"{what} on the bulk pipe while a read of the dock's memory is still armed"
            raise BulkPipeError(msg)
        if self.releasing:
            msg = f"{what} on the bulk pipe inside the release of a read of the dock's memory"
            raise BulkPipeError(msg)
        if self.armed:
            msg = f"{what} on the bulk pipe while {len(self.armed)} slots are armed"
            raise BulkPipeError(msg)

    def _free(self, what: str) -> None:
        self._answering()
        if self.owed is not None:
            raise PcieReplyOwedError(what)

    def _read32(self, register: int) -> int:
        at = register - nv.VBIOS_ROM_BAR0_OFFSET
        if 0 <= at < len(self.rom):
            return int.from_bytes(self.rom[at : at + 4].ljust(4, b"\x00"), "little")
        if nv.VBIOS_ROM_BAR0_OFFSET <= register < nv.VBIOS_ROM_BAR0_OFFSET + 0x100000:
            return 0
        if register == nv_falcon.SEC2_FALCON + nv_falcon.FALCON_CPUCTL and self.booter_running:
            self._booter_progress()
        if register in {
            nv_falcon.GSP_FALCON + nv_falcon.FALCON_DMATRFCMD,
            nv_falcon.SEC2_FALCON + nv_falcon.FALCON_DMATRFCMD,
        }:
            return nv_falcon.DMATRFCMD_IDLE  # every copy is done at once
        if register == nv_falcon.GSP_FALCON + nv_falcon.RISCV_CPUCTL:
            return nv_falcon.RISCV_CPUCTL_ACTIVE_STAT
        if register in {
            nv_falcon.GSP_FALCON + nv_falcon.RISCV_BCR_CTRL,
            nv_falcon.SEC2_FALCON + nv_falcon.RISCV_BCR_CTRL,
        }:
            return self.regs.get(register, 0) | nv_falcon.BCR_CTRL_VALID
        return self.regs.get(register, 0)

    def pcie_peek_u32(self, address: int) -> int:
        self._free(f"a read of 0x{address:X}")
        return self._read32(address - BAR0)

    def pcie_poke_u32(self, address: int, value: int) -> None:
        self._free(f"a write of 0x{address:X}")
        self._write32(address - BAR0, value)

    def pcie_mem_read(self, address: int, size: int) -> bytes:
        self._free(f"a read of 0x{address:X}")
        self._bulk_free(f"a {size}-byte memory read of 0x{address:X}")
        self.bulk_memory_accesses.append(("read", address - BAR0, size))
        start = address - BAR0
        rom_at = start - nv.VBIOS_ROM_BAR0_OFFSET
        if size > 4 and rom_at >= 0:
            return self.rom[rom_at : rom_at + size].ljust(size, b"\x00")
        return b"".join(self._read32(start + at).to_bytes(4, "little") for at in range(0, size, 4))

    def pcie_mem_write(self, address: int, data: ReadableBuffer) -> None:
        self._free(f"a write of 0x{address:X}")
        self._bulk_free(f"a memory write of 0x{address:X}")
        where = address - BAR1 if address >= BAR1 else address - BAR0
        self.bulk_memory_accesses.append(("write", where, len(as_bytes(data))))
        if address >= BAR1:
            return  # card memory: the staged loaders
        payload = as_bytes(data)
        for at in range(0, len(payload), 4):
            self._write32(address - BAR0 + at, int.from_bytes(payload[at : at + 4], "little"))

    def _write32(self, register: int, value: int) -> None:
        self.written.append((register, value))
        self.regs[register] = value
        gsp_cpuctl, sec2_cpuctl = (
            nv_falcon.GSP_FALCON + nv_falcon.FALCON_CPUCTL,
            nv_falcon.SEC2_FALCON + nv_falcon.FALCON_CPUCTL,
        )
        if register == nv_falcon.GSP_FALCON + nv_falcon.RISCV_BCR_CTRL:
            self.riscv_selected = bool(value & nv_falcon.BCR_CTRL_CORE_SELECT_RISCV)
        elif register == gsp_cpuctl and value == nv_falcon.CPUCTL_STARTCPU:
            self._gsp_start()
        elif register == sec2_cpuctl and value == nv_falcon.CPUCTL_STARTCPU:
            self.boots += 1
            self.booter_running = True
            self.regs[sec2_cpuctl] = 0
            self._booter_progress()
        elif register == nv_falcon.SEC2_FALCON + nv_falcon.FALCON_CPUCTL_ALIAS:
            self.sec2_restarted = True
            self.regs[nv.NV_PGC6_BSI_SECURE_SCRATCH_14] = nv.BOOT_STAGE_3_HANDOFF
            self.regs[nv_falcon.SEC2_FALCON + nv_falcon.FALCON_MAILBOX0] = 0
        elif register == nv_falcon.GSP_FALCON + nv_falcon.FALCON_OS and self.firmware_starts:
            self._firmware_starts()
        elif register == nv.NV_PGSP_QUEUE_HEAD_0 and self.status:
            self._answer_requests()
        elif register == nv.INTR_LEAF_TRIGGER:
            self._interrupt()

    def _gsp_start(self) -> None:
        if self.fwsec_halts:
            self.regs[nv_falcon.GSP_FALCON + nv_falcon.FALCON_CPUCTL] = nv_falcon.CPUCTL_HALTED
            self.regs[nv.NV_PFB_PRI_MMU_WPR2_ADDR_HI] = WPR2_AFTER_FWSEC
        else:
            self.regs[nv_falcon.GSP_FALCON + nv_falcon.FALCON_CPUCTL] = 0

    def _booter_progress(self) -> None:
        if self.stream_filled < self.stream_slots:
            return
        self.booter_running = False
        failed = self.boots <= self.booter_failures
        self.regs[nv_falcon.SEC2_FALCON + nv_falcon.FALCON_MAILBOX0] = 0xBAD if failed else 0
        self.regs[nv_falcon.SEC2_FALCON + nv_falcon.FALCON_CPUCTL] = (
            nv_falcon.CPUCTL_HALTED | nv_falcon.CPUCTL_ALIAS_EN
        )

    def _interrupt(self) -> None:
        msi = struct.unpack_from("<HII", self.config[CARD], MSI_AT + 2)
        enabled = bool(msi[0] & 1) and msi[1] == nv.DOCK_TRIGGER_BUS
        leaf = self.regs.get(nv.INTR_LEAF_ENABLE_SET, 0) & 2
        if enabled and leaf and not self.releases_stop:
            self.releases += 1

    # -- the firmware ----------------------------------------------------------------------
    def _put_status(self, function: int, payload: bytes) -> None:
        record = answered(frame_record(function, payload, sequence=self.status_sequence))
        self.status_sequence += 1
        self.status.append(record)
        header = QueueTxHeader.for_queue(QUEUE_BYTES)
        pointer = 0
        area = bytearray(header.msg_count * 0x1000)
        for each in self.status:
            writes, pointer = place_record(each, write_ptr=pointer, msg_count=header.msg_count)
            for write in writes:
                area[write.offset : write.offset + len(write.data)] = write.data
        head = QueueTxHeader(
            header.size, header.msg_size, header.msg_count, pointer, 1, 32, 0x1000
        ).encode()
        self.dock[0x1000:QUEUE_BYTES] = area
        self.dock[0 : len(head)] = head

    def _firmware_starts(self) -> None:
        self._put_status(GspFunction.GSP_RUN_CPU_SEQUENCER, sequencer_payload())
        self._put_status(GspFunction.UCODE_LIBOS_PRINT, b"hello")
        self._put_status(GspFunction.GSP_INIT_DONE, b"")

    def _answer_requests(self) -> None:
        queue = bytes(self.dock[COMMAND_QUEUE : COMMAND_QUEUE + QUEUE_BYTES])
        read = read_status_queue(queue, self.cmd_read)
        self.cmd_read = read.read_ptr
        for message in read.messages:
            if message.function not in {GspFunction.GSP_RM_ALLOC, GspFunction.GSP_RM_CONTROL}:
                continue
            self.requests.append((message.function, message.payload))
            if not self.answer_requests:
                continue
            reply = bytearray(message.payload)
            status_at = 16 if message.function == GspFunction.GSP_RM_ALLOC else 12
            struct.pack_into("<I", reply, status_at, self.request_status)
            self._put_status(message.function, bytes(reply))

    # -- session: configuration space ------------------------------------------------------
    def pci_config_read(
        self, bus: int, device: int, function: int, offset: int, size: int = 4
    ) -> int:
        self._free(f"a configuration read at 0x{offset:X}")
        where = PciBdf(bus, device, function)
        if where == CARD and self.bus_held_in_reset:
            return (1 << (8 * size)) - 1  # the link is down: nothing answers
        space = self.config[where]
        return int.from_bytes(space[offset : offset + size], "little")

    def pci_config_write(  # noqa: PLR0913, PLR0917 - the session's own signature
        self, bus: int, device: int, function: int, offset: int, value: int, size: int = 4
    ) -> None:
        self._free(f"a configuration write at 0x{offset:X}")
        where = PciBdf(bus, device, function)
        self.config[where][offset : offset + size] = value.to_bytes(size, "little")
        reset = where == BRIDGES[-1] and offset == nv.PCI_BRIDGE_CONTROL
        if reset and value & nv.BRIDGE_SECONDARY_BUS_RESET:
            self.at_reset.append(self.settings())
            self.writes_at_reset.append(len(self.written))
            self.resets += 1
            self._power_on()

    def pci_config_read_or_silence(
        self,
        bus: int,
        device: int,
        function: int,
        offset: int,
        *,
        quiet_s: float = DEFAULT_PCIE_QUIET_S,  # noqa: ARG002 - nothing waits here
    ) -> int | None:
        self._free("a second request")
        value = int.from_bytes(
            self.config[PciBdf(bus, device, function)][offset : offset + 4], "little"
        )
        return value if self.aer_answers_while_held else self._or_silence(value)

    def pcie_mem_read32_or_silence(
        self,
        address: int,
        *,
        quiet_s: float = DEFAULT_PCIE_QUIET_S,  # noqa: ARG002 - nothing waits here
    ) -> int | None:
        self._free("a second request")
        return self._or_silence(self._read32(address - BAR0))

    def _or_silence(self, value: int) -> int | None:
        if self.held:
            self.owed, self.filled_since_owed = value, False
            return None
        return value

    def pcie_settle(self, *, tries: int = 5) -> int | None:  # noqa: ARG002
        self._answering()
        if self.wedge_at_settle and self.owed is not None:
            self.wedged, self.owed = True, None
            raise PcieRequestError(0x01)
        if self.owed is None:
            msg = "pcie_settle: no PCIe reply is owed"
            raise ChestnutError(msg)
        if not self.filled_since_owed:
            return None
        value, self.owed = self.owed, None
        return value

    # -- session: the dock -----------------------------------------------------------------
    def xdata_read(self, address: int, size: int) -> bytes:
        self._answering()
        at = address - 0xF000
        return bytes(self.dock[at : at + size])

    def sram_write(self, data: ReadableBuffer, *, slot_start: int = 0) -> None:
        self._bulk_free(f"a dock write at slot {slot_start}")
        payload = as_bytes(data)
        self.dock[slot_start * SLOT : slot_start * SLOT + len(payload)] = payload

    def sram_arm(self, slot_start: int, slots: int) -> None:
        if self.releasing:
            msg = "slots armed inside the release of a read of the dock's memory"
            raise BulkPipeError(msg)
        self.armed += list(range(slot_start, slot_start + slots))

    def sram_fill(self, data: ReadableBuffer) -> None:
        self._answering()
        if self.releasing:
            msg = "a fill inside the release of a read of the dock's memory"
            raise BulkPipeError(msg)
        payload = as_bytes(data)
        count = len(payload) // SLOT
        if not payload or len(payload) % SLOT or count > len(self.armed):
            msg = f"a fill of {len(payload)} bytes with {len(self.armed)} slots armed"
            raise ChestnutError(msg)
        for index in range(count):
            slot = self.armed.pop(0)
            self.dock[slot * SLOT : (slot + 1) * SLOT] = payload[index * SLOT : (index + 1) * SLOT]
            if self.stream_filled < self.stream_slots:
                self.stream_filled += 1
                self.image.update(payload[index * SLOT : (index + 1) * SLOT])
        self.filled_since_owed = True

    def sram_read_released_by(
        self, size: int, release: Callable[[], None], *, timeout_ms: int
    ) -> bytes:
        self._free("a read of the dock's memory")
        self._bulk_free("a read of the dock's memory")
        before = self.releases
        self.read_armed = size
        self.releasing = True
        try:
            release()
        finally:
            self.releasing = False
        if self.releases == before:
            msg = f"the dock's memory read was not released within {timeout_ms} ms"
            raise ChestnutError(msg)  # the read stays armed, as on the dock
        self.read_armed = 0
        return bytes(self.dock[:size])


def answered(record: bytes) -> bytes:
    """Set a framed record's result to success (0) and make its checksum again."""
    out = bytearray(record)
    struct.pack_into("<II", out, 48 + 16, 0, 0)  # rpc_result and rpc_result_private
    sequence, elements = struct.unpack_from("<II", out, 36)
    length = struct.unpack_from("<I", out, 48 + 8)[0]
    unsummed = struct.pack("<16s16sIIII", bytes(16), bytes(16), 0, sequence, elements, 0)
    struct.pack_into("<I", out, 32, checksum(unsummed + bytes(out[48 : 48 + length])))
    return bytes(out)
