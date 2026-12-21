import math
import struct
from array import array
from dataclasses import replace
from typing import TYPE_CHECKING, cast

import pytest
from typing_extensions import override

from chestnut_pci.errors import ChestnutError
from chestnut_pci.mmio import MmioRegion
from chestnut_pci.pci import PciBarInfo
from chestnut_pci.usb_session import (
    ASM24_CQ_DMA_BASE,
    ASM24_D2H_CHUNK_SIZE,
    ASM24_FENCE_XDATA_ADDR,
    ASM24_H2D_CHUNK_SIZE,
    ASM24_SRAM_DMA_BASE,
    ASM24_SRAM_HALF_SIZE,
    ASM24_SRAM_SECTOR_SIZE,
    ASM24_SRAM_SIZE,
    ASM24_SRAM_SLOT_SIZE,
    ASM24_SYS_DMA_BASE,
    Asm24D2hChunk,
    Asm24H2dChunk,
    PciMemoryError,
    _open_byte_view,
    asm24_sentinel,
)
from chestnut_runtime.amd_discovery import (
    GC_HW_ID,
    NBIF_HW_ID,
    SDMA0_HW_ID,
    AmdDiscovery,
    AmdDiscoveryError,
    IpInstance,
    IpVersion,
)
from chestnut_runtime.amd_page_tables import (
    PAGE_TABLE_SIZE,
    FakePageTableMemory,
    PageTableManager,
)
from chestnut_runtime.amd_sdma import (
    AMD_SDMA_MIN_TRANSFER_BYTES,
    AMD_SDMA_RING_SIZE,
    AMD_SDMA_VIRTUAL_ADDRESS,
    AmdSdmaController,
    AmdSdmaError,
    AmdSdmaStateError,
    AmdSdmaTimeoutError,
    SdmaRingWrite,
    SdmaSubmission,
    encode_sdma_copy_linear,
    encode_sdma_fence,
    encode_sdma_hdp_flush,
    encode_sdma_poll_mem,
    encode_sdma_write_u32,
    plan_sdma_ring_submission,
    validate_sdma_instances,
)
from chestnut_runtime.amd_vm import (
    VIRTUAL_ADDRESS_BASE,
    AddressSpace,
    VmLevel,
    entry_coverage,
    page_index,
)
from chestnut_runtime.memory import BlockState, OutOfMemoryError, TLSFAllocator
from tests.unit.runtime import StubPciTransport

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from chestnut_pci.usb_session import Asm24BulkDma, ReadableBuffer, WritableBuffer

_BAR0_BASE = 0x1_0000_0000
_BAR0_SIZE = 64 << 20
_BAR2_BASE = 0x2_0000_0000
_BAR2_SIZE = 0x10_0000
_BAR5_BASE = 0x3_0000_0000
_BAR5_SIZE = 0x08_0000  # 512 KiB (131,072 dwords) matching RX 9060 BAR5

_ROOT_PA = 0x0000
_ALLOC_BASE = 0x0030_0000
_ALLOC_SIZE = 32 << 20
_USER_VA_BASE = 0x0000_7000_0000_0000

# Realistic gfx1200 IP base dword addresses (SDMA0 seg 1 exceeds 512 KiB BAR5 -> SMN indirect).
_GC_IP = IpInstance(
    die=0,
    hw_id=GC_HW_ID,
    instance=0,
    version=IpVersion(12, 0, 0),
    bases=(0x1260, 0xA000),
)
_NBIF_IP = IpInstance(
    die=0,
    hw_id=NBIF_HW_ID,
    instance=0,
    version=IpVersion(6, 3, 1),
    bases=(0x0000, 0x0010, 0x0D20),
)
_SDMA0_IP = IpInstance(
    die=0,
    hw_id=SDMA0_HW_ID,
    instance=0,
    version=IpVersion(7, 0, 0),
    bases=(0x4980, 0x61800),
)

_HDP_FLUSH_TARGET_BYTE = 0x3EC4

_PTE_VALID = 1 << 0
_PTE_SYSTEM = 1 << 1
_PTE_SNOOPED = 1 << 2
_PTE_MTYPE_MASK = 3 << 54
_PTE_MTYPE_UC = 3 << 54
_PTE_LEAF = 1 << 63
_PTE_ADDR_MASK = 0x0000_FFFF_FFFF_F000


def _make_discovery(
    *,
    arch: str = "gfx1200",
    gc: IpInstance = _GC_IP,
    nbif: IpInstance = _NBIF_IP,
    sdma0: IpInstance | None = _SDMA0_IP,
) -> AmdDiscovery:
    instances: list[IpInstance] = [gc, nbif]
    if sdma0 is not None:
        instances.append(sdma0)
    return AmdDiscovery(
        vram_size=_BAR0_SIZE,
        discovery_offset=_BAR0_SIZE - (64 << 10),
        version=4,
        base64=False,
        instances=tuple(instances),
        arch=arch,
    )


class _SimulatedSdmaRig(StubPciTransport):
    def __init__(self) -> None:
        self.vram = bytearray(_BAR0_SIZE)
        # Buffered BAR0 writes that require HDP flush before SDMA0 reads them in VRAM.
        self._hdp_write_buffer: dict[int, int] = {}
        self.sram = bytearray(ASM24_SRAM_SIZE)
        self.xdata = bytearray(0x10000)
        self.pt_memory = FakePageTableMemory()
        self.allocator = TLSFAllocator(_ALLOC_SIZE, base=_ALLOC_BASE, block_size=PAGE_TABLE_SIZE)

        self.bar0 = MmioRegion(
            PciBarInfo(0, _BAR0_BASE, _BAR0_SIZE, is_64bit=True, prefetch=True),
            self,
        )
        self.bar2 = MmioRegion(
            PciBarInfo(2, _BAR2_BASE, _BAR2_SIZE, is_64bit=True, prefetch=False),
            self,
        )
        self.bar5 = MmioRegion(
            PciBarInfo(5, _BAR5_BASE, _BAR5_SIZE, is_64bit=False, prefetch=False),
            self,
        )

        # Register file keyed by SMN byte address (dword * 4).
        self.smn_regs: dict[int, int] = {
            (_NBIF_IP.bases[2] + 301) * 4: _HDP_FLUSH_TARGET_BYTE | 0x1,
            (_SDMA0_IP.bases[0] + 43) * 4: 0xABCD_00FF,
            (_SDMA0_IP.bases[0] + 53) * 4: 0x1234_0016,
            (_SDMA0_IP.bases[0] + 56) * 4: 0x0000_1234,
            (_SDMA0_IP.bases[1] + 22670) * 4: 0x0000_0003,  # initially halted + reset
            (_SDMA0_IP.bases[0] + 13) * 4: 0x0000_0000,
            (_SDMA0_IP.bases[0] + 145) * 4: 0xF000_0003,
            (_SDMA0_IP.bases[0] + 143) * 4: 0x0000_0007,
            (_SDMA0_IP.bases[0] + 137) * 4: 0x0000_0004,
        }
        self._rsmu_index = 0

        self.bar5_events: list[tuple[str, int, int]] = []
        self.smn_events: list[tuple[str, int, int]] = []
        self.doorbell_writes: list[tuple[int, int]] = []
        self.sram_slot_writes: list[tuple[int, int]] = []
        self.mm_flush_count = 0
        self.host_hdp_flushes = 0
        self.sdma_hdp_flushes = 0
        self.nop_dwords_executed = 0
        self.cq_triggers = 0
        self.sleeps: list[float] = []
        self.last_stream_timeout_ms: int | None = None

        self.hw_rptr = 0
        self.doorbell_wptr = 0
        self.suppress_done_fence = False
        self.fail_stream_after_arm: Exception | None = None
        self.buffer_bar0_writes_in_hdp = True
        self._armed_sram_read = False

    def mm_flush(self) -> None:
        self.mm_flush_count += 1

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)

    def _flush_hdp_buffer(self) -> None:
        for pa, byte_val in self._hdp_write_buffer.items():
            self.vram[pa] = byte_val
        self._hdp_write_buffer.clear()

    def map_user_vram(self, page_count: int, *, va: int = _USER_VA_BASE) -> tuple[int, int]:
        size = page_count * PAGE_TABLE_SIZE
        pa = self.allocator.alloc(size, align=PAGE_TABLE_SIZE)
        mgr = PageTableManager(
            self.pt_memory,
            self.allocator,
            flush=self.mm_flush,
            root_physical_address=_ROOT_PA,
        )
        mgr.map_pages(va, pa, page_count, VmLevel.PTB)
        return va, pa

    @override
    def pcie_mem_read(self, address: int, size: int) -> bytes:
        assert not self._armed_sram_read, "0xF0 mode 2 pcie_mem_read clobbers armed 0xF2 | 0x8000"
        if _BAR0_BASE <= address < _BAR0_BASE + len(self.vram):
            off = address - _BAR0_BASE
            out = bytearray(self.vram[off : off + size])
            for idx in range(size):
                buffered = self._hdp_write_buffer.get(off + idx)
                if buffered is not None:
                    out[idx] = buffered
            return bytes(out)
        if _BAR5_BASE <= address < _BAR5_BASE + _BAR5_SIZE:
            assert size == 4
            off = address - _BAR5_BASE
            rsmu_data_off = (_NBIF_IP.bases[1] + 1) * 4
            if off == rsmu_data_off:
                val = self.smn_regs.get(self._rsmu_index, 0)
                self.bar5_events.append(("R", off, val))
                self.smn_events.append(("SMN_R", self._rsmu_index, val))
                return struct.pack("<I", val)
            val = self.smn_regs.get(off, 0)
            self.bar5_events.append(("R", off, val))
            return struct.pack("<I", val)
        return super().pcie_mem_read(address, size)

    def _write_bar5_u32(self, off: int, val32: int) -> None:
        self.bar5_events.append(("W", off, val32))
        rsmu_idx_off = (_NBIF_IP.bases[1] + 0) * 4
        rsmu_data_off = (_NBIF_IP.bases[1] + 1) * 4
        grbm_soft_reset_off = (_GC_IP.bases[0] + 3496) * 4
        if off == rsmu_idx_off:
            self._rsmu_index = val32
            return
        if off == rsmu_data_off:
            self.smn_regs[self._rsmu_index] = val32
            self.smn_events.append(("SMN_W", self._rsmu_index, val32))
            return
        if off == _HDP_FLUSH_TARGET_BYTE:
            self.host_hdp_flushes += 1
            self._flush_hdp_buffer()
            self.step_sdma()
            return
        self.smn_regs[off] = val32
        if off == grbm_soft_reset_off and (val32 & (1 << 23)):
            self.hw_rptr = 0
            self.doorbell_wptr = 0
            self.smn_regs[(_SDMA0_IP.bases[1] + 22670) * 4] = 0x3
            self.smn_regs[(_SDMA0_IP.bases[0] + 13) * 4] = 0x0

    def pcie_poke_u32(self, address: int, value: int) -> None:
        assert (address & 0x3) == 0
        assert 0 <= value <= 0xFFFF_FFFF
        payload = struct.pack("<I", value)
        if _BAR0_BASE <= address < _BAR0_BASE + len(self.vram):
            off = address - _BAR0_BASE
            if self.buffer_bar0_writes_in_hdp:
                for idx, bval in enumerate(payload):
                    self._hdp_write_buffer[off + idx] = bval
            else:
                self.vram[off : off + 4] = payload
            return
        if _BAR2_BASE <= address < _BAR2_BASE + _BAR2_SIZE:
            off = address - _BAR2_BASE
            self.doorbell_writes.append((off, value))
            return
        if _BAR5_BASE <= address < _BAR5_BASE + _BAR5_SIZE:
            self._write_bar5_u32(address - _BAR5_BASE, value)
            return
        msg = f"pcie_poke_u32 address 0x{address:X} outside simulated BARs"
        raise AssertionError(msg)

    @override
    def pcie_mem_write(self, address: int, data: "ReadableBuffer") -> None:
        assert not self._armed_sram_read, "0xF0 mode 1 pcie_mem_write clobbers armed 0xF2 | 0x8000"
        payload = self._to_bytes(data)
        size = len(payload)
        if _BAR0_BASE <= address < _BAR0_BASE + len(self.vram):
            off = address - _BAR0_BASE
            if self.buffer_bar0_writes_in_hdp:
                for idx, bval in enumerate(payload):
                    self._hdp_write_buffer[off + idx] = bval
            else:
                self.vram[off : off + size] = payload
            return
        if _BAR2_BASE <= address < _BAR2_BASE + _BAR2_SIZE:
            assert size == 8
            off = address - _BAR2_BASE
            (val64,) = struct.unpack("<Q", payload)
            self.doorbell_writes.append((off, val64))
            if off == 0x800:
                wptr_poll_va = (self._sdma_reg(0, 153) << 32) | self._sdma_reg(0, 152)
                assert self._dma_read_u64(wptr_poll_va, require_uncached=True) == val64
                self.doorbell_wptr = val64
                self.step_sdma()
            return
        if _BAR5_BASE <= address < _BAR5_BASE + _BAR5_SIZE:
            assert size == 4
            (val32,) = struct.unpack("<I", payload)
            self._write_bar5_u32(address - _BAR5_BASE, val32)
            return
        super().pcie_mem_write(address, payload)

    @override
    def sram_write(self, data: "ReadableBuffer", *, slot_start: int = 0) -> None:
        payload = self._to_bytes(data)
        padded = (len(payload) + ASM24_SRAM_SECTOR_SIZE - 1) & -ASM24_SRAM_SECTOR_SIZE
        off = slot_start * ASM24_SRAM_SLOT_SIZE
        assert off >= 0
        assert off + padded <= ASM24_SRAM_SIZE
        self.sram[off : off + len(payload)] = payload
        if padded > len(payload):
            self.sram[off + len(payload) : off + padded] = b"\x00" * (padded - len(payload))
        self.sram_slot_writes.append((slot_start, len(payload)))

    def xdata_read(self, address: int, size: int) -> bytes:
        return bytes(self.xdata[address : address + size])

    def xdata_write(self, address: int, data: "ReadableBuffer") -> None:
        payload = self._to_bytes(data)
        self.xdata[address : address + len(payload)] = payload

    def sram_stream_write(
        self,
        data: "ReadableBuffer",
        chunks: "Sequence[Asm24H2dChunk]",
        *,
        on_armed: "Callable[[], None]",
        timeout_ms: int = 10000,
    ) -> None:
        self.last_stream_timeout_ms = timeout_ms
        with _open_byte_view(data, writable=False) as view:
            if not chunks:
                return
            self.xdata[ASM24_FENCE_XDATA_ADDR] = chunks[0].index & 0xFF
            on_armed()
            if self.fail_stream_after_arm is not None:
                raise self.fail_stream_after_arm
            for chunk in chunks:
                fence_u8 = self.xdata[ASM24_FENCE_XDATA_ADDR]
                assert ((chunk.index - fence_u8) & 0xFF) <= 1
                self.sram[chunk.sram_offset : chunk.sram_offset + chunk.size] = view[
                    chunk.offset : chunk.offset + chunk.size
                ]
                pad_start = chunk.sram_offset + chunk.size
                if chunk.sentinel_offset > pad_start:
                    self.sram[pad_start : chunk.sentinel_offset] = b"\x00" * (
                        chunk.sentinel_offset - pad_start
                    )
                struct.pack_into("<I", self.sram, chunk.sentinel_offset, chunk.sentinel)
                self.step_sdma()

    def sram_stream_read_into(
        self,
        buffer: "WritableBuffer",
        chunks: "Sequence[Asm24D2hChunk]",
        *,
        on_armed: "Callable[[], None]",
        release_chunk: "Callable[[int], None]",
        timeout_ms: int = 30000,
    ) -> int:
        self.last_stream_timeout_ms = timeout_ms
        with _open_byte_view(buffer, writable=True) as view:
            if not chunks:
                return 0
            self.xdata[ASM24_FENCE_XDATA_ADDR] = chunks[0].index & 0xFF
            on_armed()
            if self.fail_stream_after_arm is not None:
                raise self.fail_stream_after_arm
            for chunk in chunks:
                triggers_before = self.cq_triggers
                self._armed_sram_read = True
                try:
                    release_chunk(chunk.index + 1)
                finally:
                    self._armed_sram_read = False
                self.step_sdma()
                assert self.cq_triggers == triggers_before + 1
                dst_off = chunk.offset
                view[dst_off : dst_off + chunk.first_size] = self.sram[: chunk.first_size]
                if chunk.second_size > 0:
                    second_dst = dst_off + chunk.first_size
                    view[second_dst : second_dst + chunk.second_size] = self.sram[
                        ASM24_SRAM_HALF_SIZE : ASM24_SRAM_HALF_SIZE + chunk.second_size
                    ]
            return view.nbytes

    def _translate_vmid0(self, va: int) -> tuple[AddressSpace, int, bool, bool]:
        assert VIRTUAL_ADDRESS_BASE <= va < (1 << 48)
        table_pa = _ROOT_PA
        for level in (VmLevel.ROOT, VmLevel.PDB1, VmLevel.PDB0, VmLevel.PTB):
            idx = page_index(va, level)
            pte = self.pt_memory.read_entry(table_pa, idx)
            if not (pte & _PTE_VALID):
                msg = f"Simulated SDMA0 VMID0 fault at unmapped VA 0x{va:X} (level={level.name})"
                raise AssertionError(msg)
            is_leaf = level is VmLevel.PTB or bool(pte & _PTE_LEAF)
            if not is_leaf:
                table_pa = pte & _PTE_ADDR_MASK
                continue
            cov = entry_coverage(level)
            space = AddressSpace.SYS if (pte & _PTE_SYSTEM) else AddressSpace.PHYS
            uncached = (pte & _PTE_MTYPE_MASK) == _PTE_MTYPE_UC
            snooped = bool(pte & _PTE_SNOOPED)
            return space, (pte & _PTE_ADDR_MASK) + (va % cov), uncached, snooped
        msg = f"VMID0 walk failed to terminate for VA 0x{va:X}"
        raise AssertionError(msg)

    def _dma_read_byte(self, va: int, *, require_uncached: bool = False) -> int:
        space, addr, uncached, snooped = self._translate_vmid0(va)
        if require_uncached:
            assert uncached
        if space is AddressSpace.PHYS:
            return self.vram[addr]
        assert not snooped
        assert uncached
        if ASM24_SRAM_DMA_BASE <= addr < ASM24_SRAM_DMA_BASE + ASM24_SRAM_SIZE:
            return self.sram[addr - ASM24_SRAM_DMA_BASE]
        if ASM24_SYS_DMA_BASE + 0x800 <= addr < ASM24_SYS_DMA_BASE + 0x804:
            return self.xdata[ASM24_FENCE_XDATA_ADDR + (addr - (ASM24_SYS_DMA_BASE + 0x800))]
        msg = f"Unexpected SDMA0 SYS read at PCIe 0x{addr:X}"
        raise AssertionError(msg)

    def _dma_write_byte(self, va: int, value: int, *, require_uncached: bool = False) -> None:
        space, addr, uncached, snooped = self._translate_vmid0(va)
        if require_uncached:
            assert uncached
        if space is AddressSpace.PHYS:
            self.vram[addr] = value & 0xFF
            return
        assert not snooped
        assert uncached
        if ASM24_SRAM_DMA_BASE <= addr < ASM24_SRAM_DMA_BASE + ASM24_SRAM_SIZE:
            self.sram[addr - ASM24_SRAM_DMA_BASE] = value & 0xFF
            return
        if ASM24_SYS_DMA_BASE + 0x800 <= addr < ASM24_SYS_DMA_BASE + 0x804:
            self.xdata[ASM24_FENCE_XDATA_ADDR + (addr - (ASM24_SYS_DMA_BASE + 0x800))] = (
                value & 0xFF
            )
            return
        if ASM24_CQ_DMA_BASE + 0x00C <= addr < ASM24_CQ_DMA_BASE + 0x010:
            if addr == ASM24_CQ_DMA_BASE + 0x00F:
                self.cq_triggers += 1
            return
        msg = f"Unexpected SDMA0 SYS write at PCIe 0x{addr:X}"
        raise AssertionError(msg)

    def _dma_read_bytes(self, va: int, count: int, *, require_uncached: bool = False) -> bytes:
        out = bytearray(count)
        pos = 0
        while pos < count:
            cur_va = va + pos
            step = min(count - pos, PAGE_TABLE_SIZE - (cur_va & (PAGE_TABLE_SIZE - 1)))
            space, addr, uncached, snooped = self._translate_vmid0(cur_va)
            if require_uncached:
                assert uncached
            if space is AddressSpace.PHYS:
                out[pos : pos + step] = self.vram[addr : addr + step]
            else:
                assert not snooped
                assert uncached
                if (
                    addr >= ASM24_SRAM_DMA_BASE
                    and addr + step <= ASM24_SRAM_DMA_BASE + ASM24_SRAM_SIZE
                ):
                    sram_off = addr - ASM24_SRAM_DMA_BASE
                    out[pos : pos + step] = self.sram[sram_off : sram_off + step]
                else:
                    for idx in range(step):
                        out[pos + idx] = self._dma_read_byte(
                            cur_va + idx, require_uncached=require_uncached
                        )
            pos += step
        return bytes(out)

    def _dma_write_bytes(self, va: int, payload: bytes, *, require_uncached: bool = False) -> None:
        count = len(payload)
        pos = 0
        while pos < count:
            cur_va = va + pos
            step = min(count - pos, PAGE_TABLE_SIZE - (cur_va & (PAGE_TABLE_SIZE - 1)))
            space, addr, uncached, snooped = self._translate_vmid0(cur_va)
            if require_uncached:
                assert uncached
            if space is AddressSpace.PHYS:
                self.vram[addr : addr + step] = payload[pos : pos + step]
            else:
                assert not snooped
                assert uncached
                if (
                    addr >= ASM24_SRAM_DMA_BASE
                    and addr + step <= ASM24_SRAM_DMA_BASE + ASM24_SRAM_SIZE
                ):
                    sram_off = addr - ASM24_SRAM_DMA_BASE
                    self.sram[sram_off : sram_off + step] = payload[pos : pos + step]
                else:
                    for idx in range(step):
                        self._dma_write_byte(
                            cur_va + idx, payload[pos + idx], require_uncached=require_uncached
                        )
            pos += step

    def _dma_read_u32(self, va: int, *, require_uncached: bool = False) -> int:
        (val,) = struct.unpack("<I", self._dma_read_bytes(va, 4, require_uncached=require_uncached))
        return val

    def _dma_read_u64(self, va: int, *, require_uncached: bool = False) -> int:
        (val,) = struct.unpack("<Q", self._dma_read_bytes(va, 8, require_uncached=require_uncached))
        return val

    def _sdma_reg(self, seg: int, off: int) -> int:
        return self.smn_regs.get((_SDMA0_IP.bases[seg] + off) * 4, 0)

    def _exec_poll_regmem(self, header: int, ring_va: int, ring_off: int, ring_bytes: int) -> bool:
        assert ring_off + 24 <= ring_bytes
        pkt = struct.unpack(
            "<6I", self._dma_read_bytes(ring_va + ring_off, 24, require_uncached=True)
        )
        hdp_flush = bool(header & (1 << 26))
        mem_poll = bool(header & (1 << 31))
        func = (header >> 28) & 0x7
        if hdp_flush:
            assert not mem_poll
            assert func == 3
            req_byte = (_NBIF_IP.bases[2] + 262) * 4
            done_byte = (_NBIF_IP.bases[2] + 263) * 4
            assert pkt[1:] == (done_byte, req_byte, 0x400, 0x400, 0x0FFF_000A)
            self._flush_hdp_buffer()
            self.sdma_hdp_flushes += 1
            self.hw_rptr += 24
            return True
        assert mem_poll
        assert func in (3, 5)
        assert pkt[5] == 0x0FFF_0004
        poll_va = pkt[1] | (pkt[2] << 32)
        observed = self._dma_read_u32(poll_va, require_uncached=True) & pkt[4]
        matched = (observed == pkt[3]) if func == 3 else (observed >= pkt[3])
        if matched:
            self.hw_rptr += 24
        return matched

    def _exec_one_packet(self, ring_va: int, ring_bytes: int) -> bool:
        ring_off = self.hw_rptr % ring_bytes
        header = self._dma_read_u32(ring_va + ring_off, require_uncached=True)
        op = header & 0xFF
        if header == 0:
            self.nop_dwords_executed += 1
            self.hw_rptr += 4
            return True
        if op == 1:
            assert ring_off + 28 <= ring_bytes
            pkt = struct.unpack(
                "<7I", self._dma_read_bytes(ring_va + ring_off, 28, require_uncached=True)
            )
            assert pkt[2] == 0
            src_va = pkt[3] | (pkt[4] << 32)
            dst_va = pkt[5] | (pkt[6] << 32)
            self._dma_write_bytes(dst_va, self._dma_read_bytes(src_va, pkt[1] + 1))
            self.hw_rptr += 28
            return True
        if op == 2:
            assert ring_off + 20 <= ring_bytes
            pkt = struct.unpack(
                "<5I", self._dma_read_bytes(ring_va + ring_off, 20, require_uncached=True)
            )
            assert pkt[3] == 0
            dst_va = pkt[1] | (pkt[2] << 32)
            self._dma_write_bytes(dst_va, struct.pack("<I", pkt[4]), require_uncached=True)
            self.hw_rptr += 20
            return True
        if op == 8:
            return self._exec_poll_regmem(header, ring_va, ring_off, ring_bytes)
        if op == 5:
            assert ring_off + 16 <= ring_bytes
            pkt = struct.unpack(
                "<4I", self._dma_read_bytes(ring_va + ring_off, 16, require_uncached=True)
            )
            assert ((header >> 16) & 0x7) == 3
            fence_va = pkt[1] | (pkt[2] << 32)
            space, _, uncached, _ = self._translate_vmid0(fence_va)
            assert space is AddressSpace.PHYS
            assert uncached
            if not self.suppress_done_fence:
                self._dma_write_bytes(fence_va, struct.pack("<I", pkt[3]), require_uncached=True)
            self.hw_rptr += 16
            return True
        msg = f"Unknown SDMA0 packet header 0x{header:08X}"
        raise AssertionError(msg)

    def step_sdma(self) -> None:
        rb_cntl = self._sdma_reg(0, 128)
        if not (rb_cntl & 1):
            return
        assert (self._sdma_reg(1, 22670) & 0x3) == 0
        assert (self._sdma_reg(0, 13) & 0x1) == 0x1
        assert (self._sdma_reg(0, 137) & 0x1) == 0x1
        assert bool(self._sdma_reg(0, 143) & (1 << 28))
        assert (self._sdma_reg(0, 145) & 0x0FFFFFFC) == 0x800
        assert self.smn_regs.get((_NBIF_IP.bases[2] + 461) * 4) == 0x3009001D
        assert bool(rb_cntl & (1 << 11))
        assert bool(rb_cntl & (1 << 12))
        assert bool(rb_cntl & (1 << 23))

        ring_bytes = 4 << ((rb_cntl >> 1) & 0x1F)
        rb_base_lo = self._sdma_reg(0, 129)
        rb_base_hi = self._sdma_reg(0, 130) & 0x00FF_FFFF
        ring_va = ((rb_base_hi << 32) | rb_base_lo) << 8
        rptr_wb_va = (self._sdma_reg(0, 136) << 32) | self._sdma_reg(0, 135)
        wptr_poll_va = (self._sdma_reg(0, 153) << 32) | self._sdma_reg(0, 152)

        polled_wptr = self._dma_read_u64(wptr_poll_va, require_uncached=True)
        assert polled_wptr >= self.doorbell_wptr

        while self.hw_rptr < self.doorbell_wptr:
            if not self._exec_one_packet(ring_va, ring_bytes):
                break

        rptr_space, _, rptr_uc, _ = self._translate_vmid0(rptr_wb_va)
        assert rptr_space is AddressSpace.PHYS
        assert rptr_uc
        self._dma_write_bytes(rptr_wb_va, struct.pack("<Q", self.hw_rptr), require_uncached=True)


def _make_controller(
    rig: _SimulatedSdmaRig,
    *,
    ring_size: int = AMD_SDMA_RING_SIZE,
    virtual_address: int = AMD_SDMA_VIRTUAL_ADDRESS,
) -> AmdSdmaController:
    return AmdSdmaController(
        rig,
        rig.pt_memory,
        rig.allocator,
        root_physical_address=_ROOT_PA,
        gc=_GC_IP,
        nbif=_NBIF_IP,
        sdma0=_SDMA0_IP,
        vram=rig.bar0,
        doorbell=rig.bar2,
        mmio=rig.bar5,
        mm_flush=rig.mm_flush,
        virtual_address=virtual_address,
        ring_size=ring_size,
        sleep=rig.sleep,
    )


def test_public_constants_and_error_hierarchy() -> None:
    assert AMD_SDMA_VIRTUAL_ADDRESS == 0x0000_7180_0000_0000
    assert page_index(AMD_SDMA_VIRTUAL_ADDRESS, VmLevel.ROOT) == 163
    assert AMD_SDMA_RING_SIZE == 1 << 20
    assert AMD_SDMA_MIN_TRANSFER_BYTES == ASM24_SRAM_SLOT_SIZE == 16384
    assert issubclass(AmdSdmaError, ChestnutError)
    assert issubclass(AmdSdmaStateError, AmdSdmaError)
    assert issubclass(AmdSdmaTimeoutError, AmdSdmaError)
    assert issubclass(AmdSdmaTimeoutError, TimeoutError)


def test_validate_sdma_instances_accepts_gfx1200_and_rejects_mismatches() -> None:
    gc, nbif, sdma0 = validate_sdma_instances(_make_discovery())
    assert gc == _GC_IP
    assert nbif == _NBIF_IP
    assert sdma0 == _SDMA0_IP

    with pytest.raises(AmdSdmaStateError, match="gfx1200"):
        validate_sdma_instances(_make_discovery(arch="gfx1100"))

    with pytest.raises(AmdSdmaStateError, match="GC"):
        validate_sdma_instances(_make_discovery(gc=replace(_GC_IP, version=IpVersion(11, 5, 0))))

    with pytest.raises(AmdSdmaStateError, match="NBIF"):
        validate_sdma_instances(_make_discovery(nbif=replace(_NBIF_IP, version=IpVersion(6, 3, 0))))

    with pytest.raises(AmdSdmaStateError, match="SDMA0"):
        validate_sdma_instances(
            _make_discovery(sdma0=replace(_SDMA0_IP, version=IpVersion(6, 0, 0)))
        )

    with pytest.raises(AmdDiscoveryError):
        validate_sdma_instances(_make_discovery(sdma0=None))


def test_pure_sdma_packet_encoders_exact_words_and_validation() -> None:
    assert encode_sdma_copy_linear(0x0000_7180_0000_5003, 0x0000_7000_1234_5679, 1) == (
        0x0000_0001,
        0,
        0,
        0x0000_5003,
        0x0000_7180,
        0x1234_5679,
        0x0000_7000,
    )
    assert encode_sdma_copy_linear(0x10, 0x20, 0x3FFF_FF00)[1] == 0x3FFF_FEFF

    for bad_count in (0, -1, 0x3FFF_FF01):
        with pytest.raises(ValueError, match="byte_count"):
            encode_sdma_copy_linear(0x1000, 0x2000, bad_count)
    with pytest.raises(TypeError):
        encode_sdma_copy_linear(0x1000, 0x2000, True)

    assert encode_sdma_write_u32(0x0000_7180_0000_0800, 0xDEAD_BEEF) == (
        0x0000_0002,
        0x0000_0800,
        0x0000_7180,
        0,
        0xDEAD_BEEF,
    )
    with pytest.raises(ValueError, match="aligned"):
        encode_sdma_write_u32(0x1002, 1)

    assert encode_sdma_poll_mem(0x0000_7180_0004_4FFC, 0x5100_0007, geq=False) == (
        8 | (3 << 28) | (1 << 31),
        0x0004_4FFC,
        0x0000_7180,
        0x5100_0007,
        0xFFFF_FFFF,
        0x0FFF_0004,
    )
    assert encode_sdma_poll_mem(0x0000_7180_0020_0020, 4, geq=True) == (
        8 | (5 << 28) | (1 << 31),
        0x0020_0020,
        0x0000_7180,
        4,
        0xFFFF_FFFF,
        0x0FFF_0004,
    )

    req_byte = (_NBIF_IP.bases[2] + 262) * 4
    done_byte = (_NBIF_IP.bases[2] + 263) * 4
    assert encode_sdma_hdp_flush(_NBIF_IP) == (
        8 | (1 << 26) | (3 << 28),
        done_byte,
        req_byte,
        0x0000_0400,
        0x0000_0400,
        0x0FFF_000A,
    )

    assert encode_sdma_fence(0x0000_7180_0020_0010, 0xCAFE_BABE) == (
        5 | (3 << 16),
        0x0020_0010,
        0x0000_7180,
        0xCAFE_BABE,
    )


def test_plan_sdma_ring_submission_exact_wrap_and_full_detection() -> None:
    # Exact fit up to ring end (240 + 16 == 256): single write, no NOP wrap needed.
    sub_exact = plan_sdma_ring_submission(
        (0x11, 0x22, 0x33, 0x44),
        ring_bytes=256,
        wptr_bytes=240,
        rptr_bytes=0,
    )
    assert sub_exact == SdmaSubmission(
        writes=(
            SdmaRingWrite(
                ring_offset_bytes=240,
                payload=struct.pack("<4I", 0x11, 0x22, 0x33, 0x44),
            ),
        ),
        new_wptr_bytes=256,
    )

    # Crossing ring end (244 + 20 == 264 > 256): 12-byte SDMA_OP_NOP tail pad + payload at 0.
    sub_wrap = plan_sdma_ring_submission(
        (1, 2, 3, 4, 5),
        ring_bytes=256,
        wptr_bytes=244,
        rptr_bytes=32,
    )
    assert sub_wrap == SdmaSubmission(
        writes=(
            SdmaRingWrite(ring_offset_bytes=244, payload=b"\x00" * 12),
            SdmaRingWrite(ring_offset_bytes=0, payload=struct.pack("<5I", 1, 2, 3, 4, 5)),
        ),
        new_wptr_bytes=276,
    )

    # Ring full when unconsumed rptr_bytes prevents wraparound payload at offset 0..20.
    with pytest.raises(AmdSdmaStateError, match="free space"):
        plan_sdma_ring_submission(
            (1, 2, 3, 4, 5),
            ring_bytes=256,
            wptr_bytes=244,
            rptr_bytes=16,
        )


def _assert_sdma_vm_layout(rig: _SimulatedSdmaRig) -> None:
    base = AMD_SDMA_VIRTUAL_ADDRESS
    assert rig._translate_vmid0(base + 0x0000) == (
        AddressSpace.SYS,
        ASM24_SYS_DMA_BASE,
        True,
        False,
    )
    assert rig._translate_vmid0(base + 0x0800) == (
        AddressSpace.SYS,
        ASM24_SYS_DMA_BASE + 0x800,
        True,
        False,
    )
    assert rig._translate_vmid0(base + 0x1000) == (AddressSpace.SYS, ASM24_CQ_DMA_BASE, True, False)
    assert rig._translate_vmid0(base + 0x100C) == (
        AddressSpace.SYS,
        ASM24_CQ_DMA_BASE + 0x00C,
        True,
        False,
    )
    for guard_off in (0x2000, 0x3000, 0x4000):
        with pytest.raises(AssertionError, match="VMID0 fault"):
            rig._translate_vmid0(base + guard_off)
    for page_idx in (0, 15, 63, 127):
        assert rig._translate_vmid0(base + 0x5000 + page_idx * PAGE_TABLE_SIZE) == (
            AddressSpace.SYS,
            ASM24_SRAM_DMA_BASE + page_idx * PAGE_TABLE_SIZE,
            True,
            False,
        )
    ring_space, ring_pa, ring_uc, ring_snoop = rig._translate_vmid0(base + 0x10_0000)
    assert (ring_space, ring_uc, ring_snoop) == (AddressSpace.PHYS, True, False)
    state_space, state_pa, state_uc, state_snoop = rig._translate_vmid0(
        base + 0x10_0000 + AMD_SDMA_RING_SIZE
    )
    assert (state_space, state_uc, state_snoop) == (AddressSpace.PHYS, True, False)
    assert _ALLOC_BASE <= ring_pa < _ALLOC_BASE + _ALLOC_SIZE
    assert _ALLOC_BASE <= state_pa < _ALLOC_BASE + _ALLOC_SIZE


def _assert_sdma_programmed_registers(rig: _SimulatedSdmaRig) -> None:
    base = AMD_SDMA_VIRTUAL_ADDRESS
    mcu_cntl_smn_byte = (_SDMA0_IP.bases[1] + 22670) * 4
    assert mcu_cntl_smn_byte >= _BAR5_SIZE
    assert rig.smn_events == [
        ("SMN_R", mcu_cntl_smn_byte, 0x3),
        ("SMN_W", mcu_cntl_smn_byte, 0x0),
    ]

    sdma_b0 = _SDMA0_IP.bases[0]
    assert rig.smn_regs[(sdma_b0 + 43) * 4] == 0xABCD_0064
    assert rig.smn_regs[(sdma_b0 + 53) * 4] == 0x1234_0609
    assert rig.smn_regs[(sdma_b0 + 56) * 4] == 0x0000_E234
    assert rig.smn_regs[mcu_cntl_smn_byte] == 0x0000_0000
    assert rig.smn_regs[(sdma_b0 + 13) * 4] == 0x0000_0001
    assert rig.smn_regs[(_NBIF_IP.bases[2] + 461) * 4] == 0x3009_001D

    ring_va = base + 0x10_0000
    state_va = ring_va + AMD_SDMA_RING_SIZE
    assert rig.smn_regs[(sdma_b0 + 129) * 4] == (ring_va >> 8) & 0xFFFF_FFFF
    assert rig.smn_regs[(sdma_b0 + 130) * 4] == ((ring_va >> 8) >> 32) & 0x00FF_FFFF
    assert rig.smn_regs[(sdma_b0 + 135) * 4] == state_va & 0xFFFF_FFFF
    assert rig.smn_regs[(sdma_b0 + 136) * 4] == (state_va >> 32) & 0xFFFF_FFFF
    assert rig.smn_regs[(sdma_b0 + 152) * 4] == (state_va + 8) & 0xFFFF_FFFF
    assert rig.smn_regs[(sdma_b0 + 153) * 4] == ((state_va + 8) >> 32) & 0xFFFF_FFFF
    assert rig.smn_regs[(sdma_b0 + 145) * 4] == 0xF000_0803
    assert rig.smn_regs[(sdma_b0 + 143) * 4] == 0x1000_0007
    assert rig.smn_regs[(sdma_b0 + 155) * 4] == 0
    expected_rb_cntl = (
        1
        | (((AMD_SDMA_RING_SIZE // 4).bit_length() - 1) << 1)
        | (1 << 11)
        | (1 << 12)
        | (4 << 16)
        | (1 << 23)
    )
    assert expected_rb_cntl == 0x0084_1825
    assert rig.smn_regs[(sdma_b0 + 128) * 4] == expected_rb_cntl
    assert rig.smn_regs[(sdma_b0 + 137) * 4] == 0x0000_0005


def test_sdma0_register_sequence_smn_indirect_vm_layout_and_clean_close() -> None:
    rig = _SimulatedSdmaRig()
    dst_va, dst_pa = rig.map_user_vram(8)
    ctrl = _make_controller(rig)

    assert rig.pt_memory.read_entry(_ROOT_PA, 163) == 0
    assert rig.bar5_events == []
    ctrl.copy_h2d(dst_va, b"")
    assert rig.pt_memory.read_entry(_ROOT_PA, 163) == 0
    assert rig.bar5_events == []

    payload = bytes((idx * 37 + 11) & 0xFF for idx in range(ASM24_SRAM_SLOT_SIZE))
    rig.bar5_events.clear()
    rig.smn_events.clear()
    flushes_before = rig.mm_flush_count
    ctrl.copy_h2d(dst_va, payload)

    assert rig.pt_memory.read_entry(_ROOT_PA, 160) != 0
    assert rig.pt_memory.read_entry(_ROOT_PA, 162) == 0
    assert rig.pt_memory.read_entry(_ROOT_PA, 163) != 0
    assert rig.mm_flush_count == flushes_before + 1
    assert rig.sram_slot_writes[:2] == [
        (15, ASM24_SRAM_SLOT_SIZE),
        (31, ASM24_SRAM_SLOT_SIZE),
    ]

    _assert_sdma_vm_layout(rig)
    _assert_sdma_programmed_registers(rig)

    assert rig.doorbell_writes == [(0x800, 108)]
    assert rig.vram[dst_pa : dst_pa + len(payload)] == payload

    sdma_b0 = _SDMA0_IP.bases[0]
    rig.bar5_events.clear()
    ctrl.close()
    ctrl.close()

    assert (rig.smn_regs[(sdma_b0 + 128) * 4] & 1) == 0
    assert (rig.smn_regs[(sdma_b0 + 137) * 4] & 1) == 0
    assert (rig.smn_regs[(sdma_b0 + 143) * 4] & (1 << 28)) == 0
    assert (rig.smn_regs[(sdma_b0 + 145) * 4] & 0x0FFF_FFFC) == 0
    grbm_soft_reset_off = (_GC_IP.bases[0] + 3496) * 4
    soft_reset_writes = [
        val for kind, off, val in rig.bar5_events if kind == "W" and off == grbm_soft_reset_off
    ]
    assert soft_reset_writes == [1 << 23, 0]
    assert rig.sleeps == [0.01]
    assert rig.pt_memory.read_entry(_ROOT_PA, 163) == 0

    # Warm reopen after GRBM_SOFT_RESET re-applies the 6 engine/doorbell setups cleanly.
    ctrl2 = _make_controller(rig)
    out = bytearray(len(payload))
    nread = ctrl2.copy_d2h_into(dst_va, out)
    assert nread == len(payload)
    assert bytes(out) == payload
    ctrl2.close()
    assert rig.pt_memory.read_entry(_ROOT_PA, 163) == 0


@pytest.mark.parametrize(
    ("size", "va_offset"),
    [
        (1, 0),
        (1, 3),
        (3, 1),
        (512, 7),
        (16_384, 0),
        (16_385, 1),
        (ASM24_H2D_CHUNK_SIZE, 0),
        (ASM24_H2D_CHUNK_SIZE + 1, 3),
        (ASM24_D2H_CHUNK_SIZE, 0),
        (600 * 1024, 5),
    ],
)
def test_copy_h2d_and_d2h_round_trip_across_odd_sizes_and_unaligned_vas(
    size: int,
    va_offset: int,
) -> None:
    rig = _SimulatedSdmaRig()
    pages = (size + va_offset + PAGE_TABLE_SIZE - 1) // PAGE_TABLE_SIZE + 1
    base_va, base_pa = rig.map_user_vram(pages)
    target_va = base_va + va_offset
    target_pa = base_pa + va_offset

    # Seed surrounding guard bytes to verify surgical byte accuracy at unaligned VA boundaries.
    rig.vram[base_pa : base_pa + pages * PAGE_TABLE_SIZE] = b"\xee" * (pages * PAGE_TABLE_SIZE)
    payload = bytes(((idx * 131) ^ (idx >> 8) ^ 0x5C) & 0xFF for idx in range(size))

    with _make_controller(rig) as ctrl:
        ctrl.copy_h2d(target_va, payload, timeout=12.0)
        assert rig.last_stream_timeout_ms == 12000
        assert rig.vram[target_pa : target_pa + size] == payload
        if va_offset > 0:
            assert rig.vram[base_pa:target_pa] == b"\xee" * va_offset
        assert rig.vram[target_pa + size : target_pa + size + 4] == b"\xee" * 4

        # Poison both 512B SRAM sentinel sectors before D2H to prove D2H never touches them.
        sentinel_canary = b"\xcc" * ASM24_SRAM_SECTOR_SIZE
        rig.sram[ASM24_H2D_CHUNK_SIZE:ASM24_SRAM_HALF_SIZE] = sentinel_canary
        rig.sram[ASM24_SRAM_SIZE - ASM24_SRAM_SECTOR_SIZE : ASM24_SRAM_SIZE] = sentinel_canary
        rig.sram[ASM24_H2D_CHUNK_SIZE + 508 : ASM24_SRAM_HALF_SIZE] = b"\x00\x00\x00\x00"
        rig.sram[ASM24_SRAM_SIZE - 4 : ASM24_SRAM_SIZE] = b"\x00\x00\x00\x00"
        expected_sec0 = bytes(rig.sram[ASM24_H2D_CHUNK_SIZE:ASM24_SRAM_HALF_SIZE])
        expected_sec1 = bytes(rig.sram[ASM24_SRAM_SIZE - ASM24_SRAM_SECTOR_SIZE : ASM24_SRAM_SIZE])

        readback = bytearray(size)
        returned = ctrl.copy_d2h_into(target_va, readback, timeout=25.0)
        assert returned == size
        assert rig.last_stream_timeout_ms == 25000
        assert bytes(readback) == payload
        assert rig.sram[ASM24_H2D_CHUNK_SIZE:ASM24_SRAM_HALF_SIZE] == expected_sec0
        assert rig.sram[ASM24_SRAM_SIZE - ASM24_SRAM_SECTOR_SIZE : ASM24_SRAM_SIZE] == expected_sec1


def test_sentinel_collision_payload_and_d2h_hdp_flush_switch() -> None:
    rig = _SimulatedSdmaRig()
    dword_count = (ASM24_D2H_CHUNK_SIZE + 4096) // 4
    size = dword_count * 4
    pages = (size + PAGE_TABLE_SIZE - 1) // PAGE_TABLE_SIZE
    va, pa = rig.map_user_vram(pages)

    sentinel_payload = b"".join(
        struct.pack("<I", asm24_sentinel(i % 16)) for i in range(dword_count)
    )

    with _make_controller(rig) as ctrl:
        ctrl.copy_h2d(va, sentinel_payload)
        out1 = bytearray(size)
        hdp_before = rig.sdma_hdp_flushes
        ctrl.copy_d2h_into(va, out1, flush_bar_writes=True)
        assert rig.sdma_hdp_flushes == hdp_before + 1
        assert bytes(out1) == sentinel_payload

        # Buffered BAR0 PIO write in HDP must be flushed by flush_bar_writes=True before SDMA reads.
        rig.bar0.write_u32(pa, 0x1122_3344)
        out2 = bytearray(size)
        ctrl.copy_d2h_into(va, out2, flush_bar_writes=True)
        assert rig.sdma_hdp_flushes == hdp_before + 2
        assert out2[:4] == struct.pack("<I", 0x1122_3344)
        assert out2[4:] == sentinel_payload[4:]

        # flush_bar_writes=False omits leading SDMA HDP_FLUSH packet while keeping SRAM clean.
        out3 = bytearray(size)
        ctrl.copy_d2h_into(va, out3, flush_bar_writes=False)
        assert rig.sdma_hdp_flushes == hdp_before + 2

        mutated = bytes(b ^ 0xFF for b in sentinel_payload)
        ctrl.copy_h2d(va, mutated)
        out4 = bytearray(size)
        ctrl.copy_d2h_into(va, out4)
        assert bytes(out4) == mutated

        flushes_host_before = rig.host_hdp_flushes
        ctrl.flush_hdp()
        assert rig.host_hdp_flushes == flushes_host_before + 1


def test_subbatching_and_inplace_nop_ring_wraparound_on_small_ring() -> None:
    rig = _SimulatedSdmaRig()
    # With a 4 KiB ring (half_ring = 2 KiB), a 7 MiB transfer (~28 H2D chunks) must split across
    # multiple sub-batches AND wrap the 4 KiB ring buffer via 0x00000000 SDMA_OP_NOP padding.
    total_size = 7 * (1 << 20) + 321
    pages = (total_size + PAGE_TABLE_SIZE - 1) // PAGE_TABLE_SIZE
    va, _ = rig.map_user_vram(pages)
    payload = (bytes(range(251)) * ((total_size // 251) + 1))[:total_size]

    with _make_controller(rig, ring_size=4096) as ctrl:
        ctrl.copy_h2d(va, payload)
        out = bytearray(total_size)
        assert ctrl.copy_d2h_into(va, out) == total_size
        assert bytes(out) == payload
        assert rig.nop_dwords_executed > 0
        assert rig.hw_rptr > 4096


def test_memoryview_slices_and_typed_views_leave_zero_exported_buffers() -> None:
    rig = _SimulatedSdmaRig()
    va, _ = rig.map_user_vram(16)
    ctrl = _make_controller(rig)

    src_backing = bytearray(b"HEADER" + bytes(range(256)) * 80 + b"TRAILER")
    src_mv = memoryview(src_backing)[6:-7]
    ctrl.copy_h2d(va, src_mv)
    src_mv.release()
    # Resizing bytearray raises BufferError if copy_h2d leaked any Py_buffer export.
    src_backing.append(0x7F)

    float_arr = array("f", [0.0] * (20480 // 4))
    typed_mv = memoryview(float_arr)
    assert ctrl.copy_d2h_into(va, typed_mv) == 20480
    typed_mv.release()
    assert float_arr.tobytes() == bytes(range(256)) * 80

    dst_backing = bytearray(20480 + 16)
    dst_slice = memoryview(dst_backing)[8:-8]
    assert ctrl.copy_d2h_into(va, dst_slice) == 20480
    dst_slice.release()
    assert bytes(dst_backing[8:-8]) == bytes(range(256)) * 80
    dst_backing.clear()

    assert ctrl.copy_d2h_into(va, bytearray()) == 0
    ctrl.close()


def test_startup_rejects_occupied_root_slot_and_rolls_back_on_oom() -> None:
    rig = _SimulatedSdmaRig()
    va, _ = rig.map_user_vram(4)
    rig.pt_memory.write_entry(_ROOT_PA, 163, 0x1001)
    ctrl = _make_controller(rig)
    with pytest.raises(AmdSdmaStateError, match="root entry 163"):
        ctrl.copy_h2d(va, b"x" * 16384)
    assert not ctrl.quarantined
    ctrl.close()

    for extra_pages in (3, 4):
        tiny_rig = _SimulatedSdmaRig()
        tiny_va, _ = tiny_rig.map_user_vram(4)
        small_alloc = TLSFAllocator(
            AMD_SDMA_RING_SIZE + extra_pages * PAGE_TABLE_SIZE,
            base=0x0180_0000,
            block_size=PAGE_TABLE_SIZE,
        )
        oom_ctrl = AmdSdmaController(
            tiny_rig,
            tiny_rig.pt_memory,
            small_alloc,
            root_physical_address=_ROOT_PA,
            gc=_GC_IP,
            nbif=_NBIF_IP,
            sdma0=_SDMA0_IP,
            vram=tiny_rig.bar0,
            doorbell=tiny_rig.bar2,
            mmio=tiny_rig.bar5,
            mm_flush=tiny_rig.mm_flush,
            sleep=tiny_rig.sleep,
        )
        with pytest.raises(OutOfMemoryError):
            oom_ctrl.copy_h2d(tiny_va, b"y" * 16384)
        assert tiny_rig.pt_memory.read_entry(_ROOT_PA, 163) == 0
        assert len(small_alloc.blocks) == 1
        assert small_alloc.blocks[0].state is BlockState.FREE
        oom_ctrl.close()


def test_timeout_and_midflight_stream_failure_quarantine_controller() -> None:
    # 1. Timeout waiting for trailing VRAM done_fence quarantines controller.
    rig = _SimulatedSdmaRig()
    va, _ = rig.map_user_vram(8)
    rig.suppress_done_fence = True
    ctrl = _make_controller(rig)

    src_buf = bytearray(b"z" * 16384)
    with pytest.raises(AmdSdmaTimeoutError):
        ctrl.copy_h2d(va, src_buf, timeout=0.002)
    # Zero Py_buffer leak even on timeout exception!
    src_buf.clear()

    assert ctrl.quarantined
    with pytest.raises(AmdSdmaStateError, match="quarantined"):
        ctrl.copy_h2d(va, b"a" * 16384)
    with pytest.raises(AmdSdmaStateError, match="quarantined"):
        ctrl.copy_d2h_into(va, bytearray(16384))
    with pytest.raises(AmdSdmaStateError, match="quarantined"):
        ctrl.flush_hdp()
    with pytest.raises(AmdSdmaStateError, match="quarantined"):
        ctrl.close()
    # Root entry remains intact (not unsafely unmapped while hung SDMA0 may still access it).
    assert rig.pt_memory.read_entry(_ROOT_PA, 163) != 0

    # 2. Mid-flight USB bulk error after on_armed() also quarantines controller.
    rig2 = _SimulatedSdmaRig()
    va2, _ = rig2.map_user_vram(8)
    rig2.fail_stream_after_arm = PciMemoryError("simulated mid-stream USB disconnect")
    ctrl2 = _make_controller(rig2)
    dst_buf = bytearray(16384)
    with pytest.raises(PciMemoryError, match="disconnect"):
        ctrl2.copy_d2h_into(va2, dst_buf)
    dst_buf.clear()
    assert ctrl2.quarantined
    with pytest.raises(AmdSdmaStateError, match="quarantined"):
        ctrl2.close()


def test_uint8_usb_fence_wraparound_over_260_chunks_and_done_fence_u32_wrap() -> None:
    rig = _SimulatedSdmaRig()
    total_size = 259 * ASM24_H2D_CHUNK_SIZE + 513
    rig.vram = bytearray(128 << 20)
    rig.bar0 = MmioRegion(
        PciBarInfo(0, _BAR0_BASE, 128 << 20, is_64bit=True, prefetch=True),
        rig,
    )
    rig.allocator = TLSFAllocator(96 << 20, base=_ALLOC_BASE, block_size=PAGE_TABLE_SIZE)
    pages = (total_size + PAGE_TABLE_SIZE - 1) // PAGE_TABLE_SIZE
    va, pa = rig.map_user_vram(pages)
    payload = (bytes(range(253)) * ((total_size // 253) + 1))[:total_size]

    with _make_controller(rig) as ctrl:
        ctrl._next_fence_seq = 0xFFFF_FFFF
        ctrl.copy_h2d(va, payload)
        assert ctrl._next_fence_seq == 1
        assert rig.xdata[ASM24_FENCE_XDATA_ADDR] == (260 & 0xFF)
        assert rig.vram[pa : pa + 1024] == payload[:1024]
        assert rig.vram[pa + total_size - 1024 : pa + total_size] == payload[-1024:]

        ctrl.copy_h2d(va, b"W" * 16384)
        assert rig.vram[pa : pa + 16384] == b"W" * 16384


def test_controller_constructor_and_argument_validation_guards() -> None:
    rig = _SimulatedSdmaRig()
    va, _ = rig.map_user_vram(4)

    with pytest.raises(AmdSdmaStateError, match="Asm24BulkDma"):
        AmdSdmaController(
            cast("Asm24BulkDma", StubPciTransport()),
            rig.pt_memory,
            rig.allocator,
            root_physical_address=_ROOT_PA,
            gc=_GC_IP,
            nbif=_NBIF_IP,
            sdma0=_SDMA0_IP,
            vram=rig.bar0,
            doorbell=rig.bar2,
            mmio=rig.bar5,
            mm_flush=rig.mm_flush,
        )

    for bad_ring in (2048, 6144, 0):
        with pytest.raises(AmdSdmaStateError, match="ring_size"):
            _make_controller(rig, ring_size=bad_ring)

    for bad_va in (0x1000, AMD_SDMA_VIRTUAL_ADDRESS + 0x100):
        with pytest.raises(AmdSdmaStateError, match="virtual_address"):
            _make_controller(rig, virtual_address=bad_va)

    with pytest.raises(AmdSdmaStateError, match="overlaps"):
        AmdSdmaController(
            rig,
            rig.pt_memory,
            rig.allocator,
            root_physical_address=_ALLOC_BASE,
            gc=_GC_IP,
            nbif=_NBIF_IP,
            sdma0=_SDMA0_IP,
            vram=rig.bar0,
            doorbell=rig.bar2,
            mmio=rig.bar5,
            mm_flush=rig.mm_flush,
        )

    tiny_bar2 = MmioRegion(PciBarInfo(2, _BAR2_BASE, 0x400, is_64bit=True, prefetch=False), rig)
    with pytest.raises(AmdSdmaStateError, match="0x800"):
        AmdSdmaController(
            rig,
            rig.pt_memory,
            rig.allocator,
            root_physical_address=_ROOT_PA,
            gc=_GC_IP,
            nbif=_NBIF_IP,
            sdma0=_SDMA0_IP,
            vram=rig.bar0,
            doorbell=tiny_bar2,
            mmio=rig.bar5,
            mm_flush=rig.mm_flush,
        )

    ctrl = _make_controller(rig)
    assert not ctrl.started
    ctrl.ensure_started()
    assert ctrl.started
    before_sdma_hdp = rig.sdma_hdp_flushes
    ctrl.copy_h2d(va, b"A" * 16384, flush_bar_writes=True)
    assert rig.sdma_hdp_flushes == before_sdma_hdp + 1
    ctrl.copy_h2d(va, b"B" * 16384, flush_bar_writes=False)
    assert rig.sdma_hdp_flushes == before_sdma_hdp + 1
    with pytest.raises(TypeError, match="flush_bar_writes"):
        ctrl.copy_h2d(va, b"abcd", flush_bar_writes=cast("bool", 1))
    for bad_timeout in (0.0, -1.0, math.nan, math.inf):
        with pytest.raises(AmdSdmaStateError, match="timeout"):
            ctrl.copy_h2d(va, b"abcd", timeout=bad_timeout)
    with pytest.raises(TypeError, match="timeout"):
        ctrl.copy_h2d(va, b"abcd", timeout=True)
    with pytest.raises(AmdSdmaStateError, match="VMID0 aperture"):
        ctrl.copy_h2d(0x1000, b"abcd")

    rig.smn_regs[(_NBIF_IP.bases[2] + 301) * 4] = 0xFFFF_FFFF
    with pytest.raises(AmdSdmaStateError, match="HDP remap"):
        ctrl.flush_hdp()
    rig.smn_regs[(_NBIF_IP.bases[2] + 301) * 4] = _HDP_FLUSH_TARGET_BYTE

    ctrl.close()
    with pytest.raises(AmdSdmaStateError, match="closed"):
        ctrl.copy_h2d(va, b"abcd")
    with pytest.raises(AmdSdmaStateError, match="closed"):
        ctrl.copy_d2h_into(va, bytearray(4))
    with pytest.raises(AmdSdmaStateError, match="closed"):
        ctrl.flush_hdp()


def test_wait_done_fence_and_wrapped_rptr_poll_flush_hdp_read_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rig = _SimulatedSdmaRig()
    va, _ = rig.map_user_vram(16)
    ctrl = _make_controller(rig, ring_size=PAGE_TABLE_SIZE)
    ctrl.ensure_started()
    state = ctrl._state
    assert state is not None

    # Simulate stale HDP read cache for state_pa cleared only when host HDP flush runs.
    hdp_cached = False
    stale_reads: dict[int, int] = {_BAR0_BASE + state.done_fence_pa: 2}
    real_read = rig.pcie_mem_read
    real_flush = rig._flush_hdp_buffer

    def flush_and_invalidate() -> None:
        nonlocal hdp_cached
        hdp_cached = False
        real_flush()

    def cached_bar_read(address: int, size: int) -> bytes:
        nonlocal hdp_cached
        remaining = stale_reads.get(address, 0)
        if remaining > 0:
            if not hdp_cached:
                stale_reads[address] = remaining - 1
                if remaining - 1 > 0:
                    hdp_cached = True
            if stale_reads[address] > 0:
                return b"\x00" * size
        return real_read(address, size)

    monkeypatch.setattr(rig, "_flush_hdp_buffer", flush_and_invalidate)
    monkeypatch.setattr(rig, "pcie_mem_read", cached_bar_read)

    flushes_before = rig.host_hdp_flushes
    ctrl.copy_h2d(va, b"F" * 16384)
    assert stale_reads[_BAR0_BASE + state.done_fence_pa] == 0
    assert rig.host_hdp_flushes >= flushes_before + 2

    # Force cached _rptr_bytes stale (0) past 4096 B so _plan_submission must poll rptr_wb_pa.
    for _ in range(38):
        ctrl.copy_h2d(va, b"R" * 16384)
    assert ctrl._wptr_bytes > PAGE_TABLE_SIZE
    ctrl._rptr_bytes = 0
    hdp_cached = True
    stale_reads[_BAR0_BASE + state.rptr_wb_pa] = 3
    ctrl.copy_h2d(va, b"W" * 16384)
    assert stale_reads[_BAR0_BASE + state.rptr_wb_pa] == 0
    ctrl.close()


def test_startup_mm_flush_failure_quarantines_without_unmapping_or_freeing() -> None:
    rig = _SimulatedSdmaRig()
    va, _ = rig.map_user_vram(4)
    flush_calls = 0

    def failing_mm_flush() -> None:
        nonlocal flush_calls
        flush_calls += 1
        msg = "injected startup MM TLB flush failure"
        raise RuntimeError(msg)

    ctrl = AmdSdmaController(
        rig,
        rig.pt_memory,
        rig.allocator,
        root_physical_address=_ROOT_PA,
        gc=_GC_IP,
        nbif=_NBIF_IP,
        sdma0=_SDMA0_IP,
        vram=rig.bar0,
        doorbell=rig.bar2,
        mmio=rig.bar5,
        mm_flush=failing_mm_flush,
        sleep=rig.sleep,
    )
    allocated_before = sum(1 for b in rig.allocator.blocks if b.state is BlockState.ALLOCATED)
    with pytest.raises(RuntimeError, match="startup MM TLB flush failure"):
        ctrl.copy_h2d(va, b"Q" * 16384)
    allocated_after = sum(1 for b in rig.allocator.blocks if b.state is BlockState.ALLOCATED)

    assert ctrl.quarantined
    assert flush_calls == 1
    assert rig.pt_memory.read_entry(_ROOT_PA, 163) != 0
    assert allocated_after > allocated_before
