"""A stand-in for the booted card, for compute set-up and launches without hardware. NOT the card.

``NvCardModel`` is the recorded boot (``NvBootReplay``) until ``activate``; from then on every
request goes to the stand-in:

* card memory (BAR1) and registers (BAR0) are dictionaries; a register it knows nothing about
  reads as the last value the recorded boot saw, or 0;
* the dock's 512 KB starts as the host left it, with an empty status queue whose pointers say
  every request so far was answered;
* a firmware stand-in reads each request the host puts in the command queue and answers in the
  status queue in the firmware's format. It echoes the parameters back and fills in the few
  answers the host reads (engine list, context buffer sizes, graphics counts, doorbell token);
  every fifth answer is preceded by an unasked two-entry message, so the reader's wrap-around is
  exercised;
* every read of the dock's memory publishes a telemetry page at ``temperature_c``; for the next
  ``temperature_mid_write`` reads the temperature section's stamp is ``mid_write_stamp`` instead
  (by default the firmware's mid-write mark; 0 is a section never written), so the host reads
  the section as the firmware is writing it;
* a doorbell starts the ring, lazily: each host read of card memory runs one ring entry after
  it is answered, so the host sees every semaphore unreleased at least once, and a host that
  does not wait for its semaphore is caught by the dock's rules below. Ring entries and
  pushbuffer words are read through the host's own page tables, semaphore releases are carried
  out, and a launch block is decoded with TinyGrad's field tables. The kernel itself cannot run:
  the launch is matched to a registered kernel by the code at the program address, and its
  emulator writes what that kernel should;
* the copy engine (subchannel 4, bound first) copies between virtual addresses, and a page
  table entry for uncached system memory reaches the dock's memory, the transfer ring only.

The dock's rules, kept from activation on:

* while slots are armed and unfilled, or a read of the dock's memory is armed, a bulk transfer
  is refused with the session's own ``PciMemoryError``; a read that times out
  (``dock_read_times_out``) stays armed, as on the dock;
* a host write or arm at 0x40000-0x50000, where the running firmware appends its records, or an
  arm outside slots 20 to 25, is a ``ModelError``;
* each ring slot has a state: an arm of a slot the card has not yet read (or whose download data
  the host has not read), and a card read of a slot the host has not filled since, are
  ``ModelError``s.

So a pass here proves the host side's plumbing (message formats, addresses, page tables, ring
and pushbuffer encoding as far as this model decodes them, the order of the transfer path's
requests) and nothing about the card or the dock. Ported from the spike's ``compute/c5_model.py``
and ``compute/xfer/xfer_model.py``.
"""

import ctypes
import struct
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from typing_extensions import override

from chestnut_pci.errors import LibUsbError
from chestnut_pci.usb_session import PciMemoryError, ReadableBuffer
from chestnut_runtime.nv_dock_layout import (
    COMMAND_QUEUE,
    DOCK_BUS_BASE,
    DOCK_BYTES,
    DOCK_WINDOW,
    PAGE,
    QUEUE_BYTES,
    SLOT,
    TELEMETRY_PAGE,
)
from chestnut_runtime.nv_gsp_rpc import ELEMENT_BYTES, GspFunction
from chestnut_runtime.nv_gsp_structs import QUEUE_HEADER_BYTES, QueueTxHeader
from chestnut_runtime.nv_telemetry_page import (
    BEING_WRITTEN,
    INSTANT_POWER_OFFSET,
    TEMPERATURES_OFFSET,
)
from chestnut_runtime.nv_tinygrad import load
from tests.fakes.nv_replay import NvBootReplay, as_bytes, firmware_reply

_nv = load("tinygrad.runtime.autogen.nv")
_gpu = load("tinygrad.runtime.autogen.nv_570")
_program = load("tinygrad.runtime.support.nv.program")
_memory = load("tinygrad.runtime.support.memory")
_helpers = load("tinygrad.helpers")

_HEADER = QueueTxHeader.for_queue(QUEUE_BYTES)
_ENTRIES = _HEADER.msg_count
_WRITE_PTR_AT: Final = 16  # msgqTxHeader.writePtr
_RPC_AT: Final = ELEMENT_BYTES  # where the RPC header starts in a message
_DOORBELL: Final = 0xBB0090  # BAR0: the usermode region's doorbell
_GPGET_AT, _GPPUT_AT = 0x88, 0x8C  # AmpereAControlGPFifo.GPGet, .GPPut
_TEXT_COMPARED: Final = 256  # bytes of a program compared to find which kernel it is
_QMD_BYTES: Final = 0x100
_QMD_SCHEDULE: Final = 1  # DEPENDENT_QMD0_ACTION_QMD_SCHEDULE: start the dependent once done
_CHAIN_PROVEN: Final = 64  # the longest chain of launch blocks run on the card
_RING: Final = range(20, 26)  # the dock slots the transfer path may use
_FIRMWARE_RECORDS: Final = range(0x40000, 0x50000)  # where the running firmware appends records
_SYSTEM: Final = 2  # a page table entry's aperture for system memory
_COPY: Final = 4  # the copy engine's subchannel
_COPY_FLAGS: Final = _program.nv_flags(
    "NVC6B5_LAUNCH_DMA",
    data_transfer_type="non_pipelined",
    src_memory_layout="pitch",
    dst_memory_layout="pitch",
)
_RELEASE_FLAGS: Final = _program.nv_flags(
    "NVC6B5_LAUNCH_DMA", flush_enable="true", semaphore_type="release_one_word_semaphore"
)


class ModelError(AssertionError):
    """The host did something the stand-in refuses: a test failure, not a card's answer."""


def _masked(text: bytes, holes: frozenset[int]) -> bytes:
    return bytes(0 if i in holes else byte for i, byte in enumerate(text))


Emulator = Callable[["NvCardModel", bytes, list[int], list[int]], None]


@dataclass(frozen=True, slots=True)
class ModelLaunch:
    name: str
    grid: tuple[int, int, int]
    block: tuple[int, int, int]
    constants: bytes  # the first 0x400 bytes of constants buffer 0


class NvCardModel(NvBootReplay):
    """The recorded boot, then (after ``activate``) the stand-in card."""

    def __init__(self, path: str | Path) -> None:
        super().__init__(path)
        self.active = False
        self.nvdev: Any = None
        self.sram = bytearray(DOCK_BYTES)
        self.regs: dict[int, int] = {}
        self.vram: dict[int, bytearray] = {}
        self.writes = 0  # every write the host made since ``activate``
        self.channels: dict[int, tuple[int, int, int]] = {}  # handle: ring va, entries, userd
        self.tokens: dict[int, int] = {}
        self.kernels: list[tuple[str, bytes, frozenset[int], Emulator]] = []
        self.launches: list[ModelLaunch] = []
        self.allocated: list[int] = []  # the class of every object the host made, in order
        self.doorbells = 0
        self.answered = 0
        self.sequence = 1000
        self.stamp = 2
        self.temperature_c = 36.5
        self.temperature_mid_write = 0  # reads left whose temperature stamp is mid_write_stamp
        self.mid_write_stamp = BEING_WRITTEN
        self.launch_block_releases = True  # False: the launch block never writes its value
        self.publishing = True  # False: the firmware stops writing its readings
        self.copy_engine_releases = True  # False: the copy engine never releases its semaphore
        self.dock_read_times_out = False  # True: every read of the dock's memory times out
        self.fill_fails = False  # True: data sent to armed slots fails; the arms stay pending
        self.pending: list[int] = []  # channels whose doorbell rang, with entries not yet run
        self.stepping = False
        self.copy_bound = False
        self.copies = 0
        self.ring_reads = 0  # reads of the dock that took download data from the ring
        self.whole_dock_reads = 0  # reads of all 512 KB: what the health check's readings take
        self.slots: dict[int, str] = dict.fromkeys(_RING, "empty")
        self.armed_slots: list[int] = []  # armed for data and not yet filled, oldest first
        self.read_left_armed = 0  # bytes of a dock read that timed out: the dock still holds it

    def activate(self, nvdev: Any) -> None:  # noqa: ANN401 - TinyGrad's NVDev
        """From now on the stand-in answers. ``nvdev`` gives the host's page tables."""
        self.active, self.nvdev = True, nvdev
        self.sram[:] = self.memory  # what the host wrote; the card-written parts follow
        host_read = struct.unpack_from("<I", self.sram, COMMAND_QUEUE + QUEUE_HEADER_BYTES)[0]
        commands = struct.unpack_from("<I", self.sram, COMMAND_QUEUE + _WRITE_PTR_AT)[0]
        self.sram[:QUEUE_BYTES] = bytes(QUEUE_BYTES)
        header = _HEADER.encode()
        self.sram[: len(header)] = header
        struct.pack_into("<I", self.sram, _WRITE_PTR_AT, host_read)
        struct.pack_into("<I", self.sram, QUEUE_HEADER_BYTES, commands)  # all answered

    def register(self, name: str, cubin: bytes, emulate: Emulator) -> None:
        """Know kernel ``name`` by its code; ``emulate`` writes what it would."""
        signature = ()  # the code does not depend on the arguments
        target = _helpers.Target("NV", "CC", "sm_89")
        data = _program.NVProgramData("NV", _program.TinyELF(cubin, name, target, signature))
        holes = frozenset(  # where the loader patches in the program's own address
            at - data.prog_off + i
            for at, _symbol, width, _shift in data.relocs
            for i in range(width.itemsize)
        )
        text = bytes(data.image[data.prog_off : data.prog_off + _TEXT_COMPARED])
        self.kernels.append((name, _masked(text, holes), holes, emulate))

    # -- card memory -------------------------------------------------------------------------
    def vread(self, paddr: int, size: int) -> bytes:
        out = bytearray()
        while size:
            page, at = divmod(paddr, PAGE)
            take = min(size, PAGE - at)
            out += self.vram.get(page, bytes(PAGE))[at : at + take]
            paddr, size = paddr + take, size - take
        return bytes(out)

    def vwrite(self, paddr: int, data: bytes) -> None:
        while data:
            page, at = divmod(paddr, PAGE)
            take = min(len(data), PAGE - at)
            self.vram.setdefault(page, bytearray(PAGE))[at : at + take] = data[:take]
            paddr, data = paddr + take, data[take:]

    def translate(self, va: int) -> tuple[bool, int]:
        """Return whether the host's page tables send ``va`` to the dock, and the address there.

        Card memory gives a card address; uncached system memory gives a bus address.
        """
        mm = self.nvdev.mm
        walk = _memory.PageTableTraverseContext(self.nvdev, mm.root_page_table, va, inspect=True)
        for _, table, index, _, covers in walk.next(PAGE):
            if not table.is_page(index) or not table.valid(index):
                msg = f"va 0x{va:X} is not mapped in the host's page tables"
                raise ModelError(msg)
            fields = self.nvdev.pte_t.decode(table.entry(index) & ((1 << 64) - 1))
            address = int((fields["address_sys"] << 12) + (va - mm.va_base) % covers)
            if fields["aperture"] == 0:
                return False, address
            if fields["aperture"] != _SYSTEM or not fields["vol"]:
                aperture, cached = fields["aperture"], "uncached" if fields["vol"] else "cached"
                msg = (
                    f"va 0x{va:X} is mapped with aperture {aperture}, {cached}: not the dock's way"
                )
                raise ModelError(msg)
            return True, address
        msg = f"no page table entry for va 0x{va:X}"
        raise ModelError(msg)

    def _pieces(self, va: int, size: int) -> list[tuple[bool, int, int]]:
        """(in the dock, address, bytes) for each page ``va`` to ``va + size`` touches."""
        pieces = []
        while size:
            take = min(size, PAGE - va % PAGE)
            pieces.append((*self.translate(va), take))
            va, size = va + take, size - take
        return pieces

    def _card_in_the_dock(self, pieces: list[tuple[bool, int, int]], *, write: bool) -> None:
        """Refuse a card access to the dock outside the ring, or to a slot it may not touch yet."""
        offsets = [(a - DOCK_BUS_BASE, n) for dock, a, n in pieces if dock]
        touched = sorted(
            {o // SLOT for o, n in offsets} | {(o + n - 1) // SLOT for o, n in offsets}
        )
        for slot in touched:
            state = self.slots.get(slot)
            if state is None:
                msg = f"the card reaches dock slot {slot}, outside the transfer ring"
                raise ModelError(msg)
            if write and state in {"filled", "written"}:
                msg = (
                    f"the card writes ring slot {slot} while it holds data not yet taken ({state})"
                )
                raise ModelError(msg)
            if not write and state != "filled":
                msg = f"the card reads ring slot {slot}, which the host has not filled ({state})"
                raise ModelError(msg)
            self.slots[slot] = "written" if write else "read"

    def va_read(self, va: int, size: int) -> bytes:
        pieces = self._pieces(va, size)
        self._card_in_the_dock(pieces, write=False)
        return b"".join(
            bytes(self.sram[a - DOCK_BUS_BASE : a - DOCK_BUS_BASE + n])
            if dock
            else self.vread(a, n)
            for dock, a, n in pieces
        )

    def va_write(self, va: int, data: bytes) -> None:
        pieces, at = self._pieces(va, len(data)), 0
        self._card_in_the_dock(pieces, write=True)
        for dock, a, n in pieces:
            if dock:
                self.sram[a - DOCK_BUS_BASE : a - DOCK_BUS_BASE + n] = data[at : at + n]
            else:
                self.vwrite(a, data[at : at + n])
            at += n

    def _bar(self, address: int, size: int) -> int:
        """0 for BAR0, 1 for BAR1; refuse anything outside both."""
        for index, (base, length) in (
            (0, (self.bar0, self.bar0_size)),
            (1, (self.bar1, self.bar1_size)),
        ):
            if base <= address and address + size <= base + length:
                return index
        msg = f"0x{size:X} bytes at bus 0x{address:X} are outside both card windows"
        raise ModelError(msg)

    def mem_read(self, address: int, size: int) -> bytes:
        if self._bar(address, size):
            data = self.vread(address - self.bar1, size)
            self.step()  # after the answer: the host sees the old value at least once
            return data
        out = b""
        for at in range(address, address + size, 4):
            value = self.regs.get(at)
            if value is None:
                recorded = self.mem.get(at)
                value = recorded[-1] if recorded is not None and recorded else 0
            out += value.to_bytes(4, "little")
        return out

    def mem_write(self, address: int, data: bytes) -> None:
        self.writes += 1
        if self._bar(address, len(data)):
            self.vwrite(address - self.bar1, data)
            return
        for offset in range(0, len(data), 4):
            self.regs[address + offset] = int.from_bytes(data[offset : offset + 4], "little")
        if address - self.bar0 == _DOORBELL:
            self.doorbell(int.from_bytes(data[:4], "little"))

    # -- the session, once active --------------------------------------------------------------
    @override
    def pcie_peek_u32(self, address: int) -> int:
        if not self.active:
            return super().pcie_peek_u32(address)
        return int.from_bytes(self.mem_read(address, 4), "little")

    @override
    def pcie_poke_u32(self, address: int, value: int) -> None:
        if not self.active:
            super().pcie_poke_u32(address, value)
            return
        self.mem_write(address, value.to_bytes(4, "little"))

    @property
    @override
    def sram_pending_slots(self) -> int:
        return len(self.armed_slots) if self.active else super().sram_pending_slots

    @property
    @override
    def sram_read_armed(self) -> int:
        return self.read_left_armed if self.active else super().sram_read_armed

    @override
    def _bulk_free(self, what: str) -> None:
        if not self.active:
            super()._bulk_free(what)
            return
        if self.armed_slots or self.read_left_armed or self.releasing:
            msg = (
                f"{what} refused: {len(self.armed_slots)} dock slots are armed for data and "
                f"{self.read_left_armed or 'no'} bytes of a dock read "
                "are left armed: the bulk pipe belongs to them"
            )
            raise PciMemoryError(msg)

    @override
    def pcie_mem_read(self, address: int, size: int) -> bytes:
        if not self.active:
            return super().pcie_mem_read(address, size)
        self._bulk_free(f"a {size}-byte read of 0x{address:X}")
        return self.mem_read(address, size)

    @override
    def pcie_mem_write(self, address: int, data: ReadableBuffer) -> None:
        if not self.active:
            super().pcie_mem_write(address, data)
            return
        payload = as_bytes(data)
        self._bulk_free(f"a {len(payload)}-byte write of 0x{address:X}")
        self.mem_write(address, payload)

    @override
    def pci_config_read(
        self, bus: int, device: int, function: int, offset: int, size: int = 4
    ) -> int:
        if not self.active:
            return super().pci_config_read(bus, device, function, offset, size)
        recorded = self.cfg.get((f"{bus:02x}:{device:02x}.{function}", offset, size))
        return recorded[-1] if recorded is not None and recorded else 0

    @override
    def pci_config_write(
        self, bus: int, device: int, function: int, offset: int, value: int, size: int = 4
    ) -> None:
        if not self.active:
            super().pci_config_write(bus, device, function, offset, value, size)
            return
        self.writes += 1

    @override
    def xdata_read(self, address: int, size: int) -> bytes:
        if not self.active:
            return super().xdata_read(address, size)
        if not DOCK_WINDOW <= address < DOCK_WINDOW + PAGE:
            msg = f"a dock register read at 0x{address:X} after the boot is not modelled"
            raise ModelError(msg)
        self.firmware()
        at = address - DOCK_WINDOW
        return bytes(self.sram[at : at + size])

    @override
    def sram_write(self, data: ReadableBuffer, *, slot_start: int = 0) -> None:
        if not self.active:
            super().sram_write(data, slot_start=slot_start)
            return
        payload = as_bytes(data)
        self._bulk_free(f"a dock write at slot {slot_start}")
        start = slot_start * SLOT
        self._outside_the_firmwares_records(start, start + len(payload), "a dock write")
        self.writes += 1
        self.sram[start : start + len(payload)] = payload

    @staticmethod
    def _outside_the_firmwares_records(start: int, end: int, what: str) -> None:
        if start < _FIRMWARE_RECORDS.stop and end > _FIRMWARE_RECORDS.start:
            msg = (
                f"{what} at dock 0x{start:05X}-0x{end:05X} reaches 0x40000-0x50000, where the "
                "running firmware appends its event records"
            )
            raise ModelError(msg)

    @override
    def sram_arm(self, slot_start: int, slots: int) -> None:
        if not self.active:
            super().sram_arm(slot_start, slots)
            return
        if self.read_left_armed or self.releasing:
            msg = "sram_arm refused: a read of the dock's memory is armed"
            raise PciMemoryError(msg)
        wanted = range(slot_start, slot_start + slots)
        self._outside_the_firmwares_records(wanted.start * SLOT, wanted.stop * SLOT, "an arm")
        for slot in wanted:
            state = self.slots.get(slot)
            if state is None:
                msg = f"slot {slot} is armed outside the transfer ring (slots 20 to 25)"
                raise ModelError(msg)
            if state in {"armed", "filled", "written"}:
                msg = f"ring slot {slot} is armed again before the card read its data ({state})"
                if state == "written":
                    msg = f"ring slot {slot} is armed before the host read its download data"
                raise ModelError(msg)
            self.slots[slot] = "armed"
        self.armed_slots += wanted

    @override
    def sram_fill(self, data: ReadableBuffer) -> None:
        if not self.active:
            super().sram_fill(data)
            return
        payload = as_bytes(data)
        if self.read_left_armed or self.releasing:
            msg = "sram_fill refused: a read of the dock's memory is armed"
            raise PciMemoryError(msg)
        if not payload or len(payload) % SLOT or len(payload) // SLOT > len(self.armed_slots):
            msg = f"sram_fill of {len(payload)} bytes with {len(self.armed_slots)} slots armed"
            raise PciMemoryError(msg)
        if self.fill_fails:
            operation = "bulk OUT to armed slots of the dock"
            raise LibUsbError(operation, -7)  # LIBUSB_ERROR_TIMEOUT: the session counts no fill
        filled = self.armed_slots[: len(payload) // SLOT]
        del self.armed_slots[: len(filled)]
        for i, slot in enumerate(filled):
            self.sram[slot * SLOT : (slot + 1) * SLOT] = payload[i * SLOT : (i + 1) * SLOT]
            self.slots[slot] = "filled"
        self.writes += 1

    @override
    def sram_read_released_by(
        self, size: int, release: Callable[[], None], *, timeout_ms: int = 1000
    ) -> bytes:
        if not self.active:
            return super().sram_read_released_by(size, release, timeout_ms=timeout_ms)
        self._bulk_free("a read of the dock's memory")
        self.releasing = True
        try:
            release()
        finally:
            self.releasing = False
        if self.dock_read_times_out:
            self.read_left_armed = size  # as the session: nothing collected it
            operation = "bulk IN of a released read of the dock"
            raise LibUsbError(operation, -7)  # LIBUSB_ERROR_TIMEOUT
        self.firmware()
        self.publish_readings()
        taken = [
            s for s, state in self.slots.items() if state == "written" and (s + 1) * SLOT <= size
        ]
        self.slots.update(dict.fromkeys(taken, "taken"))
        self.ring_reads += bool(taken)
        self.whole_dock_reads += size == DOCK_BYTES
        return bytes(self.sram[:size])

    # -- the firmware stand-in -------------------------------------------------------------------
    def publish_readings(self) -> None:
        self.stamp += 2 if self.publishing else 0
        page, stamp = TELEMETRY_PAGE, self.stamp
        if self.temperature_mid_write:
            self.temperature_mid_write -= 1
            stamp = self.mid_write_stamp
        temperature = int(self.temperature_c * 256)
        struct.pack_into("<Qi", self.sram, page + TEMPERATURES_OFFSET, stamp, temperature)
        struct.pack_into("<QIII", self.sram, page + INSTANT_POWER_OFFSET, self.stamp, 61000, 0, 0)

    def firmware(self) -> None:
        """Answer every request the host has put in the command queue."""
        queue = COMMAND_QUEUE
        write = struct.unpack_from("<I", self.sram, queue + _WRITE_PTR_AT)[0]
        read = struct.unpack_from("<I", self.sram, QUEUE_HEADER_BYTES)[0]
        while read != write:
            count = struct.unpack_from("<I", self.sram, queue + PAGE + read * PAGE + 40)[0]
            whole = b"".join(
                bytes(self.sram[queue + PAGE + (read + i) % _ENTRIES * PAGE :][:PAGE])
                for i in range(count)
            )
            length, function = struct.unpack_from("<II", whole, _RPC_AT + 8)
            payload = whole[_RPC_AT + 32 : _RPC_AT + length]
            read = (read + count) % _ENTRIES
            struct.pack_into("<I", self.sram, QUEUE_HEADER_BYTES, read)
            self.answer(function, payload)

    def answer(self, function: int, payload: bytes) -> None:
        if function == _nv.NV_VGPU_MSG_FUNCTION_GSP_RM_ALLOC:
            payload = self.rm_alloc(payload)
        elif function == _nv.NV_VGPU_MSG_FUNCTION_GSP_RM_CONTROL:
            payload = self.rm_control(payload)
        self.answered += 1
        if self.answered % 5 == 0:
            self.send(
                GspFunction.UCODE_LIBOS_PRINT, b"stand-in: an unasked message".ljust(5000, b".")
            )
        self.send(function, payload)

    def send(self, function: int, payload: bytes) -> None:
        record = firmware_reply(function, payload, self.sequence)
        self.sequence += 1
        write = struct.unpack_from("<I", self.sram, _WRITE_PTR_AT)[0]
        count = len(record) // PAGE
        for i in range(count):
            at = PAGE + (write + i) % _ENTRIES * PAGE
            self.sram[at : at + PAGE] = record[i * PAGE : (i + 1) * PAGE]
        struct.pack_into("<I", self.sram, _WRITE_PTR_AT, (write + count) % _ENTRIES)

    def rm_alloc(self, payload: bytes) -> bytes:
        size = ctypes.sizeof(_nv.rpc_gsp_rm_alloc_v)
        head = _nv.rpc_gsp_rm_alloc_v.from_buffer_copy(payload[:size])
        self.allocated.append(head.hClass)
        if head.hClass == _gpu.AMPERE_CHANNEL_GPFIFO_A:
            kind = _gpu.NV_CHANNELGPFIFO_ALLOCATION_PARAMETERS
            params = kind.from_buffer_copy(payload[size : size + ctypes.sizeof(kind)])
            if params.userdMem.addressSpace != 2:
                msg = f"channel 0x{head.hObject:X}: control page not in card memory"
                raise ModelError(msg)
            ring = (params.gpFifoOffset, params.gpFifoEntries, params.userdMem.base)
            self.channels[head.hObject] = ring
        return payload

    def rm_control(self, payload: bytes) -> bytes:
        size = ctypes.sizeof(_nv.rpc_gsp_rm_control_v)
        head = _nv.rpc_gsp_rm_control_v.from_buffer_copy(payload[:size])
        params = bytearray(payload[size:])
        if head.cmd == _gpu.NV2080_CTRL_CMD_INTERNAL_STATIC_KGR_GET_CONTEXT_BUFFERS_INFO:
            info = _gpu.NV2080_CTRL_INTERNAL_STATIC_KGR_GET_CONTEXT_BUFFERS_INFO_PARAMS
            answer = info.from_buffer_copy(params)
            engines = answer.engineContextBuffersInfo[0].engine
            for i in range(len(engines)):
                engines[i].size, engines[i].alignment = 0x8000 * (1 + i % 3), 0x1000
            params = bytearray(bytes(answer))
        elif head.cmd == _gpu.NV2080_CTRL_CMD_INTERNAL_STATIC_KGR_GET_INFO:
            answer = _gpu.NV2080_CTRL_INTERNAL_STATIC_GR_GET_INFO_PARAMS.from_buffer_copy(params)
            for index, value in (
                (_gpu.NV2080_CTRL_GR_INFO_INDEX_LITTER_NUM_GPCS, 11),
                (_gpu.NV2080_CTRL_GR_INFO_INDEX_LITTER_NUM_TPC_PER_GPC, 6),
                (_gpu.NV2080_CTRL_GR_INFO_INDEX_LITTER_NUM_SM_PER_TPC, 2),
                (_gpu.NV2080_CTRL_GR_INFO_INDEX_MAX_WARPS_PER_SM, 48),
                (_gpu.NV2080_CTRL_GR_INFO_INDEX_SM_VERSION, 0x809),
            ):
                answer.engineInfo[0].infoList[index].data = value
            params = bytearray(bytes(answer))
        elif head.cmd == _gpu.NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN:
            if head.hObject not in self.channels:
                msg = f"a doorbell token was asked for 0x{head.hObject:X}, which is no channel"
                raise ModelError(msg)
            token = len(self.tokens) + 1
            self.tokens[token] = head.hObject
            struct.pack_into("<I", params, 0, token)
        return payload[:size] + bytes(params)

    # -- the ring --------------------------------------------------------------------------------
    def doorbell(self, token: int) -> None:
        self.doorbells += 1
        channel = self.tokens.get(token & 0xFFFF)
        if channel is None:
            msg = f"doorbell rung with token 0x{token:X}, which no channel was given"
            raise ModelError(msg)
        if channel not in self.pending:
            self.pending.append(channel)

    def step(self) -> None:
        """Run one ring entry of the first channel whose doorbell rang and that has work."""
        if self.stepping:  # the walk of the host's page tables reads card memory too
            return
        self.stepping = True
        try:
            self._step()
        finally:
            self.stepping = False

    def _step(self) -> None:
        for channel in list(self.pending):
            ring, entries, userd = self.channels[channel]
            get = struct.unpack("<I", self.vread(userd + _GPGET_AT, 4))[0]
            put = struct.unpack("<I", self.vread(userd + _GPPUT_AT, 4))[0]
            if get == put:
                self.pending.remove(channel)
                continue
            entry = struct.unpack("<Q", self.va_read(ring + get * 8, 8))[0]
            address, words = entry & ((1 << 40) - 4), (entry >> 42) & 0x1FFFFF
            self.run(struct.unpack(f"<{words}I", self.va_read(address, words * 4)))
            self.vwrite(userd + _GPGET_AT, struct.pack("<I", (get + 1) % entries))
            return

    def run(self, words: tuple[int, ...]) -> None:
        state: dict[int, dict[int, int]] = {}
        i = 0
        while i < len(words):
            head = words[i]
            kind, count = head >> 28, (head >> 16) & 0x1FFF
            subchannel, method = (head >> 13) & 7, (head & 0x1FFF) << 2
            if kind != 2:
                msg = f"pushbuffer word 0x{head:08X}: only incrementing methods are modelled"
                raise ModelError(msg)
            for k in range(count):
                self.method(
                    state.setdefault(subchannel, {}), subchannel, method + 4 * k, words[i + 1 + k]
                )
            i += 1 + count

    def method(self, state: dict[int, int], subchannel: int, method: int, value: int) -> None:
        state[method] = value
        if subchannel == 0 and method == _gpu.NVC56F_SEM_EXECUTE:
            if value & 7 != 1:
                msg = f"host semaphore operation {value & 7} is not modelled"
                raise ModelError(msg)
            lo = _gpu.NVC56F_SEM_ADDR_LO
            address = state[lo] | (state[lo + 4] << 32)
            payload = state[lo + 8] | (state[lo + 12] << 32)
            self.va_write(address, struct.pack("<Q", payload))
        elif subchannel == 1 and method == _gpu.NVC6C0_SEND_SIGNALING_PCAS2_B:
            self.launch(state[_gpu.NVC6C0_SEND_PCAS_A] << 8)
        elif subchannel == _COPY:
            self.copy_method(state, method, value)

    def copy_method(self, state: dict[int, int], method: int, value: int) -> None:
        """Run a copy engine method: bind once (it stays bound across entries), copy, release."""
        if method == _gpu.NVC6C0_SET_OBJECT:
            if value != _gpu.AMPERE_DMA_COPY_B:
                msg = f"subchannel 4 bound to class 0x{value:X}, not the copy engine"
                raise ModelError(msg)
            self.copy_bound = True
            return
        if not self.copy_bound:
            msg = f"copy method 0x{method:X} before the copy engine was bound on subchannel 4"
            raise ModelError(msg)
        if method != _gpu.NVC6B5_LAUNCH_DMA:
            return
        if value == _COPY_FLAGS:
            source = state[_gpu.NVC6B5_OFFSET_IN_UPPER] << 32 | state[_gpu.NVC6B5_OFFSET_IN_LOWER]
            target = state[_gpu.NVC6B5_OFFSET_OUT_UPPER] << 32 | state[_gpu.NVC6B5_OFFSET_OUT_LOWER]
            self.va_write(target, self.va_read(source, state[_gpu.NVC6B5_LINE_LENGTH_IN]))
            self.copies += 1
        elif value == _RELEASE_FLAGS:
            if self.copy_engine_releases:
                semaphore = state[_gpu.NVC6B5_SET_SEMAPHORE_A] << 32
                semaphore |= state[_gpu.NVC6B5_SET_SEMAPHORE_B]
                self.va_write(
                    semaphore, struct.pack("<I", state[_gpu.NVC6B5_SET_SEMAPHORE_PAYLOAD])
                )
        else:
            msg = f"LAUNCH_DMA 0x{value:X}: only TinyGrad's copy and one-word release are modelled"
            raise ModelError(msg)

    def launch(self, qmd_va: int) -> None:
        """Run the launch block ``SEND_PCAS`` names, then each dependent it schedules, in order.

        As the card did on 2026-12-20 (the queue probe): a block whose ``dependent_qmd0`` is
        enabled, with action SCHEDULE and prefetch, starts the block it points at once it has
        finished. Only chains of up to 64 blocks were run there; a longer one is refused.
        """
        for _ in range(_CHAIN_PROVEN):
            following = self.run_launch_block(qmd_va)
            if following is None:
                return
            qmd_va = following
        msg = f"a chain of more than {_CHAIN_PROVEN} launch blocks: never run on the card"
        raise ModelError(msg)

    def run_launch_block(self, qmd_va: int) -> int | None:
        """Run one launch block; return the address of the dependent it schedules, if any."""
        qmd = _program.QMD("NV", bytearray(self.va_read(qmd_va, _QMD_BYTES)))

        def address(lower: str, upper: str) -> int:
            return int(qmd.read(lower)) | (int(qmd.read(upper)) << 32)

        program = address("program_address_lower", "program_address_upper")
        prefetch = address(
            "program_prefetch_addr_lower_shifted", "program_prefetch_addr_upper_shifted"
        )
        if prefetch != program >> 8:
            msg = "the prefetch address does not match the program address"
            raise ModelError(msg)
        text = self.va_read(program, _TEXT_COMPARED)
        found = [(n, e) for n, code, holes, e in self.kernels if _masked(text, holes) == code]
        if not found:
            msg = f"launch block at 0x{qmd_va:X} points at 0x{program:X}, where no known kernel is"
            raise ModelError(msg)
        (name, emulate), *_ = found
        # The driver's 0x160 bytes and the largest parameter block (generic's 200 bytes) fit.
        constants = self.va_read(
            address("constant_buffer_addr_lower_0", "constant_buffer_addr_upper_0"), 0x400
        )
        grid = [
            int(qmd.read(k)) for k in ("cta_raster_width", "cta_raster_height", "cta_raster_depth")
        ]
        block = [int(qmd.read(f"cta_thread_dimension{j}")) for j in range(3)]
        # nvcc's kernels read blockDim then gridDim from the start of constants buffer 0. Found on
        # the card, 2026-12-19: with zeros there every block computes the same indices.
        if list(struct.unpack_from("<6I", constants)) != block + grid:
            msg = f"{name}: constants buffer 0 does not start with block {block} then grid {grid}"
            raise ModelError(msg)
        emulate(self, constants, grid, block)
        self.launches.append(
            ModelLaunch(
                name, (grid[0], grid[1], grid[2]), (block[0], block[1], block[2]), constants
            )
        )
        if qmd.read("release0_enable") and self.launch_block_releases:
            release = address("release0_address_lower", "release0_address_upper")
            value = address("release0_payload_lower", "release0_payload_upper")
            self.va_write(release, struct.pack("<Q", value))
        if not qmd.read("dependent_qmd0_enable"):
            return None
        link = [int(qmd.read(f"dependent_qmd0_{f}")) for f in ("action", "prefetch")]
        if link != [_QMD_SCHEDULE, 1]:
            msg = f"launch block at 0x{qmd_va:X}: dependent action, prefetch {link}, not [1, 1]"
            raise ModelError(msg)
        return int(qmd.read("dependent_qmd0_pointer")) << 8
