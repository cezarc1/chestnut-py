"""Compute on the booted card: objects, address space, channels, submission and its health.

After "init done" and the firmware's own client (``nv_tg_requests.make_golden_image``), TinyGrad
sets compute up in ``ops_nv``'s ``PCIIface`` and ``NVDevice``. ``NvCompute`` repeats that call by
call, with TinyGrad's firmware calls and memory manager (``nvdev.mm``) used as they are; the spike
ran this on the card (its ``compute/c5_gpu.py``); kernels are ``nv_launch``'s. Three things
differ, each because of the dock:

* The card cannot reach the Mac's memory, and the Mac reaches the card's only through its memory
  window (BAR1), by USB requests. So every buffer and every semaphore lives in card memory, the
  pushbuffer, ring entry, ring pointer and doorbell are written here, and a wait polls the window.
* TinyGrad's 3 MB ring and 48 MB error notifier per channel are made small: a ring of 1,024
  entries, and a 4 KB placeholder whose only use is to switch on the branch of ``rpc_rm_alloc``
  that hands the firmware the ring's control page.
* No notifier interrupt is asked for: the card's interrupt is what releases reads of the dock.
"""

import ctypes
import itertools
import struct
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Final

from chestnut_pci.errors import ChestnutError
from chestnut_runtime.amd_vm import VIRTUAL_ADDRESS_BASE
from chestnut_runtime.nv_card import NV_PMC_BOOT_0
from chestnut_runtime.nv_dock_layout import PAGE
from chestnut_runtime.nv_tg_card import NvTgCard
from chestnut_runtime.nv_tg_requests import (
    BIG_PAGE,
    drain_status_queue,
    make_golden_image,
    read_telemetry,
    round_up,
    start_telemetry,
)
from chestnut_runtime.nv_tinygrad import load

_nv = load("tinygrad.runtime.autogen.nv")
_g = load("tinygrad.runtime.autogen.nv_570")
_memory = load("tinygrad.runtime.support.memory")

USER_ROOT: Final = 0xC1000000  # PCIIface's client
DOORBELL: Final = 0xBB0090  # BAR0: PCIIface.setup_usermode's region at 0xBB0000, then +0x90
SHARED_MEMORY_WINDOW: Final = 0x729400000000  # ops_nv's windows
LOCAL_MEMORY_WINDOW: Final = 0x729300000000
ENTRIES: Final = 0x400  # ring entries per channel (TinyGrad: 0x10000 in 3 MB)
CMDBUF_BYTES: Final = 0x40000  # each channel's pushbuffer
GPPUT_AT: Final = int(_g.AmpereAControlGPFifo.GPPut.offset)  # in a ring's control page
# The host engine's semaphore operation: a 64-bit release, after everything before it has
# finished, without a timestamp (TinyGrad's nv_flags of NVC56F_SEM_EXECUTE; a test checks it).
HOST_RELEASE: Final = 0x01100001
_SEMAPHORE_LIMIT: Final = 1 << 40  # a launch block's release address holds 40 bits
# The caller's buffers (``alloc_data``) live where the AMD contexts put theirs, from 2**45 for
# 2**44 bytes, so the AMD modules' spec validators, which accept only that range, mean the same
# on both cards. TinyGrad's own allocator, which everything the session makes for itself comes
# from (rings, command buffers, semaphores, kernels), starts at 2**36: GPFIFO entries and
# releases carry 40-bit addresses. The two ranges do not meet; the memory windows are at 0x729x.
DATA_BASE: Final = VIRTUAL_ADDRESS_BASE
_DATA_BYTES: Final = 1 << 44
_SEMAPHORE_BYTES: Final = 16
_PROGRAM_ALIGN: Final = 0x40  # where each program starts in the pushbuffer (the spike's staging)
_EMPTY_COMMAND_VALUE: Final = 0x5E5E0001
SETUP_TIMEOUT_S: Final = 10.0
_DRAIN_EVERY_S: Final = 0.1  # the firmware's messages are read this often while waiting
THERMAL_LIMIT_C: Final = 80.0
STALE_AFTER_S: Final = 6.0  # the firmware writes its readings every second (c5_guard's limit)
_TEMPERATURE_READS: Final = 3  # reads of the page one check may take to find a temperature
_LOW32: Final = 0xFFFFFFFF


def nvm(subc: int, method: int, *values: int) -> list[int]:
    """One incrementing method header and its values (TinyGrad's ``nvm`` for plain ints)."""
    return [(2 << 28) | (len(values) << 16) | (subc << 13) | (method >> 2), *values]


def hi_lo(value: int) -> tuple[int, int]:
    return value >> 32, value & _LOW32


def host_release(va: int, value: int) -> list[int]:
    """Host engine: write the 64-bit ``value`` to ``va`` once everything before it has finished."""
    (va_hi, va_lo), (value_hi, value_lo) = hi_lo(va), hi_lo(value)
    return nvm(0, _g.NVC56F_SEM_ADDR_LO, va_lo, va_hi, value_lo, value_hi, HOST_RELEASE)


@dataclass(frozen=True, slots=True)
class NvAlloc:
    """Contiguous card memory: its virtual address in our page tables and its card address."""

    va: int
    paddr: int
    size: int


@dataclass(slots=True)
class NvChannel:
    """One ring (GPFIFO) with its control page, its pushbuffer and its doorbell token."""

    ring_paddr: int
    userd_paddr: int  # the ring's control page, holding GPGet and GPPut
    token: int
    pushbuffer: NvAlloc
    pushed: int = 0  # bytes into the pushbuffer
    put: int = 0  # entries run


class NvLaunchError(RuntimeError):
    pass


class NvCompute:
    """Compute set up on a booted card: memory, channels, submission and the card's health."""

    def __init__(self, card: NvTgCard) -> None:
        nvdev = card.nvdev
        self.card, self._gsp, self._mm, self._vram = card, nvdev.gsp, nvdev.mm, nvdev.vram
        self._bar0, self._chip_id = card.endpoint.bar(0).base, int(nvdev.chip_id)
        meta = bytes(self._gsp.wpr_meta[: ctypes.sizeof(_nv.GspFwWprMeta)])
        reserved = int(_nv.GspFwWprMeta.from_buffer_copy(meta).gspFwRsvdStart)
        self._reserved = reserved or int(nvdev.vram_size) - (64 << 20)  # the firmware's from here
        self._allocs: set[NvAlloc] = set()
        self._data_vas = _memory.TLSFAllocator(_DATA_BYTES, base=DATA_BASE)
        self._broken = ""  # why the card must be reset before it is used again
        self._stamp, self._stamp_moved_at = -1, 0.0  # the temperature's, at the last check
        objects = start_telemetry(card)  # 5a: root client, device, subdevice; telemetry page
        make_golden_image(card, objects)  # 5b to 5d
        self.compute_channel, self.copy_channel = self._our_channels(self._our_objects())  # 5e
        self._semaphores = self.alloc(PAGE)
        if self._semaphores.va + PAGE > _SEMAPHORE_LIMIT:
            msg = f"semaphores at 0x{self._semaphores.va:X} are beyond a release's 40 bits"
            raise NvLaunchError(msg)
        self._next_semaphore = itertools.cycle(range(0, PAGE, _SEMAPHORE_BYTES))
        done = self.semaphore()  # an empty command: the card reads the ring and releases
        words = nvm(1, _g.NVC6C0_SET_OBJECT, self._gsp.compute_class)
        words += nvm(1, _g.NVC6C0_SET_SHADER_LOCAL_MEMORY_WINDOW_A, *hi_lo(LOCAL_MEMORY_WINDOW))
        words += nvm(1, _g.NVC6C0_SET_SHADER_SHARED_MEMORY_WINDOW_A, *hi_lo(SHARED_MEMORY_WINDOW))
        self.submit(self.compute_channel, words + host_release(done, _EMPTY_COMMAND_VALUE))
        self.wait(done, _EMPTY_COMMAND_VALUE, "the empty command", SETUP_TIMEOUT_S)

    def usable(self) -> None:
        """Raise, sending nothing, if the card must be reset before it is used again."""
        if self.card.nvdev.is_err_state:  # set where the firmware's messages are read
            self._broken = "the firmware reported an error log or an MMU fault"
        if self._broken:
            msg = f"reset the card before using it again: {self._broken}"
            raise NvLaunchError(msg)

    def refuse_until_reset(self, why: str) -> None:
        """Refuse everything from now until the card is reset; the first reason is kept."""
        self._broken = self._broken or why

    # -- memory ----------------------------------------------------------------------------------
    def alloc(self, size: int) -> NvAlloc:
        """Contiguous card memory mapped in our page tables (card-local, aperture 0), low."""
        return self._alloc(size, self._mm.va_allocator)

    def alloc_data(self, size: int) -> NvAlloc:
        """``alloc``, at an address in AMD's range (``DATA_BASE``): a caller's buffer."""
        return self._alloc(size, self._data_vas)

    def _alloc(self, size: int, addresses: Any) -> NvAlloc:  # noqa: ANN401 - TLSFAllocator
        self.usable()
        if size <= 0:
            msg = f"an allocation of {size} bytes"
            raise ValueError(msg)
        size = round_up(size, PAGE)
        align = BIG_PAGE if size >= BIG_PAGE else PAGE
        paddr = int(self._mm.palloc(size, align, zero=False))
        if paddr + size > self._reserved:
            self._mm.pfree(paddr)
            msg = f"0x{size:X} bytes at 0x{paddr:X} reach firmware memory (0x{self._reserved:X} up)"
            raise MemoryError(msg)
        # MemoryManager.alloc_vaddr's alignment, from the allocator given (it is a classmethod
        # on TinyGrad's class-wide allocator, so it cannot be pointed at another).
        va = int(addresses.alloc(size, max(1 << (size.bit_length() - 1), align)))
        self._mm.map_range(va, size, [(paddr, size)], aspace=_memory.AddrSpace.PHYS)
        made = NvAlloc(va=va, paddr=paddr, size=size)
        self._allocs.add(made)
        return made

    def free(self, alloc: NvAlloc) -> None:
        self.usable()
        if alloc not in self._allocs:
            msg = f"{alloc} is not allocated (never, or already freed)"
            raise ValueError(msg)
        self._allocs.remove(alloc)
        self._mm.unmap_range(alloc.va, alloc.size)
        # Back to the allocator it came from: the two ranges are apart (DATA_BASE).
        (self._data_vas if alloc.va >= DATA_BASE else self._mm.va_allocator).free(alloc.va)
        self._mm.pfree(alloc.paddr)

    def poke(self, paddr: int, data: bytes) -> None:
        """Write card memory through the window (``nv_tg_card.BarBackend``).

        A span inside one aligned 4-byte word goes on the control pipe (read first if it is
        partial); anything wider goes on the bulk pipe.
        """
        self.usable()
        if data:
            self._vram[paddr : paddr + len(data)] = data

    def peek(self, paddr: int, size: int) -> bytes:
        self.usable()
        return bytes(self._vram[paddr : paddr + size]) if size else b""

    # -- 5e: our own client, address space, channel group and channels ---------------------------
    def _make(self, parent: int, kind: int, params: Any = None) -> int:  # noqa: ANN401
        return int(self._gsp.rpc_rm_alloc(parent, kind, params, USER_ROOT))

    def _control(self, handle: int, command: int, params: Any) -> Any:  # noqa: ANN401
        return self._gsp.rpc_rm_control(handle, command, params, USER_ROOT)

    def _our_objects(self) -> tuple[int, int, int]:
        """Our client, device and page tables; return the device, channel group and context."""
        root = USER_ROOT
        self._make(0, _g.NV01_ROOT, _g.NV0000_ALLOC_PARAMETERS())
        many = _g.NV_DEVICE_ALLOCATION_VAMODE_OPTIONAL_MULTIPLE_VASPACES
        device = self._make(
            root, _g.NV01_DEVICE_0, _g.NV0080_ALLOC_PARAMETERS(hClientShare=root, vaMode=many)
        )
        subdevice = self._make(device, _g.NV20_SUBDEVICE_0, _g.NV2080_ALLOC_PARAMETERS())
        virtual = _g.NV_MEMORY_VIRTUAL_ALLOCATION_PARAMS(limit=0x1FFFFFFFFFFFF)
        self._make(device, _g.NV01_MEMORY_VIRTUAL, virtual)
        flags = (
            _g.NV_VASPACE_ALLOCATION_FLAGS_ENABLE_PAGE_FAULTING
            | _g.NV_VASPACE_ALLOCATION_FLAGS_IS_EXTERNALLY_OWNED
        )
        space = _g.NV_VASPACE_ALLOCATION_PARAMETERS(
            vaBase=0x1000, vaSize=0x1FFFFFB000000, flags=flags
        )
        vaspace = self._make(device, _g.FERMI_VASPACE_A, space)  # TinyGrad hands it our tables
        group_params = _g.NV_CHANNEL_GROUP_ALLOCATION_PARAMETERS(
            engineType=_g.NV2080_ENGINE_TYPE_GRAPHICS
        )
        group = self._make(device, _g.KEPLER_CHANNEL_GROUP_A, group_params)
        asynchronous = _g.NV_CTXSHARE_ALLOCATION_FLAGS_SUBCONTEXT_ASYNC
        share = _g.NV_CTXSHARE_ALLOCATION_PARAMETERS(hVASpace=vaspace, flags=asynchronous)
        context = self._make(group, _g.FERMI_CONTEXT_SHARE_A, share)
        params = _g.NV2080_CTRL_INTERNAL_STATIC_GR_GET_INFO_PARAMS()
        command = _g.NV2080_CTRL_CMD_INTERNAL_STATIC_KGR_GET_INFO
        info = self._control(subdevice, command, params).engineInfo[0].infoList
        self._gpcs, self._tpcs_per_gpc, self._sms_per_tpc, self._warps_per_sm = (
            int(info[index].data)
            for index in (
                _g.NV2080_CTRL_GR_INFO_INDEX_LITTER_NUM_GPCS,
                _g.NV2080_CTRL_GR_INFO_INDEX_LITTER_NUM_TPC_PER_GPC,
                _g.NV2080_CTRL_GR_INFO_INDEX_LITTER_NUM_SM_PER_TPC,
                _g.NV2080_CTRL_GR_INFO_INDEX_MAX_WARPS_PER_SM,
            )
        )
        return device, group, context

    def _our_channels(self, objects: tuple[int, int, int]) -> tuple[NvChannel, NvChannel]:
        (device, group, context), gsp = objects, self._gsp
        rings, placeholder = self.alloc(2 * 0x8000), self.alloc(PAGE)
        self.poke(rings.paddr, bytes(rings.size))
        self.poke(placeholder.paddr, bytes(placeholder.size))

        def channel(offset: int, engine: int) -> NvChannel:
            params = _g.NV_CHANNELGPFIFO_ALLOCATION_PARAMETERS(
                gpFifoOffset=rings.va + offset,
                gpFifoEntries=ENTRIES,
                hObjectError=placeholder.paddr,
                hObjectBuffer=rings.paddr,
                hUserdMemory=(ctypes.c_uint32 * 8)(rings.paddr),
                userdOffset=(ctypes.c_uint64 * 8)(ENTRIES * 8 + offset),
                hContextShare=context,
            )
            handle = self._make(group, gsp.gpfifo_class, params)
            engine_object = self._make(handle, engine)
            if engine == gsp.compute_class:  # as PCIIface: richer reports of a fault
                debugger = _g.NV83DE_ALLOC_PARAMETERS(
                    hAppClient=USER_ROOT, hClass3dObject=engine_object
                )
                self._make(device, _g.GT200_DEBUGGER, debugger)
            ask = _g.NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN_PARAMS(workSubmitToken=-1)
            command = _g.NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN
            token = int(self._control(handle, command, ask).workSubmitToken)
            ring = rings.paddr + offset
            return NvChannel(ring, ring + ENTRIES * 8, token, self.alloc(CMDBUF_BYTES))

        compute, copy = channel(0, gsp.compute_class), channel(0x8000, gsp.dma_class)
        schedule = _g.NVA06C_CTRL_GPFIFO_SCHEDULE_PARAMS(bEnable=1)
        self._control(group, _g.NVA06C_CTRL_CMD_GPFIFO_SCHEDULE, schedule)
        return compute, copy

    # -- submission and waits ----------------------------------------------------------------------
    def stage(self, channel: NvChannel, programs: Sequence[list[int]]) -> None:
        """Write ``programs`` and a ring entry for each past GPPut; ``run`` starts them in turn.

        Everything run before must have been waited for: the pushbuffer is reused from its start.
        """
        self.usable()
        words = [struct.pack(f"<{len(program)}I", *program) for program in programs]
        padded = [w.ljust(round_up(len(w), _PROGRAM_ALIGN), b"\0") for w in words]
        starts = list(itertools.accumulate(map(len, padded), initial=0))
        room = ENTRIES - channel.put % ENTRIES  # the entries stop at the ring's end
        if starts[-1] > CMDBUF_BYTES or len(words) > room:
            msg = f"{len(words)} programs of {starts[-1]} bytes: the pushbuffer holds "
            raise NvLaunchError(msg + f"{CMDBUF_BYTES} bytes and the ring {room} more entries")
        if channel.pushed + starts[-1] > CMDBUF_BYTES:
            channel.pushed = 0
        self.poke(channel.pushbuffer.paddr + channel.pushed, b"".join(padded))
        va = channel.pushbuffer.va + channel.pushed
        at = zip(words, starts, strict=False)  # starts has one more: the end
        entries = [(va + s) | (len(w) // 4 << 42) | (1 << 41) for w, s in at]  # TinyGrad's
        ring = channel.ring_paddr + channel.put % ENTRIES * 8
        self.poke(ring, struct.pack(f"<{len(entries)}Q", *entries))
        channel.pushed += starts[-1]

    def run(self, channel: NvChannel) -> None:
        """Start the next staged entry: GPPut past it, then the doorbell (the control pipe)."""
        self.usable()
        self._broken = "an entry was started and never waited for"  # ``wait`` clears it
        channel.put += 1
        gpput = channel.userd_paddr + GPPUT_AT
        self._vram[gpput : gpput + 4] = struct.pack("<I", channel.put % ENTRIES)
        self.card.session.pcie_poke_u32(self._bar0 + DOORBELL, channel.token)

    def submit(self, channel: NvChannel, words: list[int]) -> None:
        self.stage(channel, [words])
        self.run(channel)

    def semaphore(self) -> int:
        """Set a fresh 16-byte semaphore in card memory to 0; return its virtual address."""
        at = next(self._next_semaphore)
        self.poke(self._semaphores.paddr + at, bytes(_SEMAPHORE_BYTES))
        return self._semaphores.va + at

    def wait(self, va: int, value: int, what: str, timeout_s: float) -> None:
        """Poll a semaphore's low word (control pipe); read the firmware's messages every 100 ms."""
        paddr = self._semaphores.paddr + va - self._semaphores.va
        # Until the value arrives the card may still read the buffers, semaphores and pushbuffer
        # this work uses, which the next would reuse: a wait that ends any other way (timeout,
        # firmware error, Ctrl-C) leaves the object refusing everything until a reset.
        self._broken = f"the card may still be working on {what}"
        began = drained = time.monotonic()
        while (got := int.from_bytes(self._vram[paddr : paddr + 4], "little")) != value:
            now = time.monotonic()
            if now - drained > _DRAIN_EVERY_S:
                drain_status_queue(self.card)  # raises on an error the firmware reports
                drained = now
            if now - began > timeout_s:
                msg = f"{what}: completion value 0x{got:X} after {timeout_s:g} s, not 0x{value:X}"
                raise NvLaunchError(msg)
        self._broken = ""

    # -- health ------------------------------------------------------------------------------------
    def check(self) -> None:
        """Raise if the card left the bus, or its temperature is 80 C or more or stopped moving.

        Also if three reads of the telemetry page in a row have no temperature.
        """
        self.usable()
        session = self.card.session
        try:
            boot0 = session.pcie_peek_u32(self._bar0 + NV_PMC_BOOT_0)
        except ChestnutError as error:
            if session.sram_read_armed:  # the held read is what to hear (its callers say so)
                raise
            # A card off the link may make the dock answer with an error, not a wrong value.
            msg = f"the card has left the bus: reading its boot register failed: {error}"
            raise NvLaunchError(msg) from error
        if boot0 != self._chip_id:
            msg = f"the card has left the bus: its boot register reads 0x{boot0:08X}"
            raise NvLaunchError(msg)
        # The firmware writes the page on its own timer, so a read can catch the temperature's
        # section mid-write: no temperature in that read. One such read ended the 78272fa run;
        # a probe then caught it 0 times in 15,000 reads (the instant power's section once).
        # Read again, up to three reads; a section never written or stuck mid-write still stops.
        for _ in range(_TEMPERATURE_READS):
            readings = read_telemetry(self.card)
            if readings.temperature_c is not None:
                break
        else:
            stamp = readings.temperature_stamp
            msg = f"the card's temperature was not readable in {_TEMPERATURE_READS} reads of its "
            msg += "telemetry page (the firmware never wrote it, or was writing it each time): "
            msg += f"the last stamp was 0x{stamp:X}"
            raise NvLaunchError(msg)
        # Only a trusted stamp, from a read with a temperature, counts as the reading moving: a
        # frozen page caught mid-write now and then (stamp, mark, the same stamp) is still stale.
        now = time.monotonic()
        if readings.temperature_stamp != self._stamp:
            self._stamp, self._stamp_moved_at = readings.temperature_stamp, now
        elif now - self._stamp_moved_at > STALE_AFTER_S:  # the page keeps its last reading
            stopped = now - self._stamp_moved_at
            msg = f"the card's temperature has not moved for {stopped:.1f} s: is its firmware up?"
            raise NvLaunchError(msg)
        temperature = readings.temperature_c
        if temperature >= THERMAL_LIMIT_C:
            msg = f"the card is at {temperature:.1f} C; work stops at {THERMAL_LIMIT_C:.0f} C"
            raise NvLaunchError(msg)
