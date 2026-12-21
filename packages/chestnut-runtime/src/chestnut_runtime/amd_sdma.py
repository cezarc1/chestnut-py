import math
import struct
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Self

from chestnut_pci.errors import ChestnutError
from chestnut_pci.usb_session import (
    ASM24_CQ_DMA_BASE,
    ASM24_D2H_CHUNK_SIZE,
    ASM24_H2D_CHUNK_SIZE,
    ASM24_SRAM_HALF_SIZE,
    ASM24_SRAM_SIZE,
    ASM24_SRAM_SLOT_SIZE,
    ASM24_SYS_DMA_BASE,
    Asm24BulkDma,
    _open_byte_view,
    plan_asm24_d2h_chunks,
    plan_asm24_h2d_chunks,
)
from chestnut_runtime.amd_discovery import (
    GC_HW_ID,
    NBIF_HW_ID,
    SDMA0_HW_ID,
    IpInstance,
    IpVersion,
)
from chestnut_runtime.amd_page_tables import (
    PAGE_TABLE_SIZE,
    PageTableManager,
    PageTableMemory,
)
from chestnut_runtime.amd_vm import (
    VIRTUAL_ADDRESS_BASE,
    VIRTUAL_ADDRESS_LIMIT,
    AddressSpace,
    VmLevel,
    page_index,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from types import TracebackType

    from chestnut_pci.mmio import MmioRegion
    from chestnut_pci.usb_session import (
        Asm24D2hChunk,
        Asm24H2dChunk,
        ReadableBuffer,
        WritableBuffer,
    )
    from chestnut_runtime.amd_discovery import AmdDiscovery
    from chestnut_runtime.memory import TLSFAllocator

AMD_SDMA_VIRTUAL_ADDRESS = 0x0000_7180_0000_0000
AMD_SDMA_RING_SIZE = 1 << 20
AMD_SDMA_MIN_TRANSFER_BYTES = ASM24_SRAM_SLOT_SIZE

_GFX1200 = IpVersion(12, 0, 0)
_NBIF_6_3_1 = IpVersion(6, 3, 1)
_SDMA_7_0_0 = IpVersion(7, 0, 0)

_DWORD_SIZE = 4
_U32_MAX = 0xFFFF_FFFF
_U64_MAX = 0xFFFF_FFFF_FFFF_FFFF
_UNIMPLEMENTED_REGISTER = 0xFFFF_FFFF
_RB_BASE_PAIR_MASK = 0x00FF_FFFF_FFFF_FFFF
_RB_BASE_SHIFT = 8
_RB_SIZE_MAX_LOG2 = 0x1F
_RING_MIN_BYTES = 256
_MAX_COPY_LINEAR_BYTES = 0x3FFF_FF00

# ASM2464PD SYS control & 512 KiB SRAM window layout under AMD_SDMA_VIRTUAL_ADDRESS.
_CTRL_SYS_OFFSET = 0x0000
_CTRL_FENCE_OFFSET = 0x0800
_CTRL_CQ_PAGE_OFFSET = 0x1000
_CTRL_CQ_TRIGGER_OFFSET = 0x100C
_CTRL_SRAM_OFFSET = 0x5000
_RING_VA_OFFSET = 0x10_0000
_SRAM_PAGE_COUNT = ASM24_SRAM_SIZE // PAGE_TABLE_SIZE
_SENTINEL_HALF0_SLOT = 15
_SENTINEL_HALF1_SLOT = 31

# VRAM state page offsets (kept out of ASM24 SYS space so GPU polls/fences never collide with 0xF2).
_STATE_RPTR_WB_OFFSET = 0x00
_STATE_WPTR_POLL_OFFSET = 0x08
_STATE_DONE_FENCE_OFFSET = 0x10
_STATE_USB_GO_OFFSET = 0x20

# NBIF 6.3.1 registers
_BIF_RSMU_SEG = 1
_BIF_RSMU_INDEX_OFF = 0
_BIF_RSMU_DATA_OFF = 1
_NBIF_SEG2 = 2
_GPU_HDP_FLUSH_REQ_OFF = 262
_GPU_HDP_FLUSH_DONE_OFF = 263
_HDP_REMAP_OFF = 301
_DOORBELL_ENTRY_2_OFF = 461
_DOORBELL_ENTRY_2_VAL = 0x3009_001D

# GC 12.0.0 registers
_GRBM_SOFT_RESET_SEG = 0
_GRBM_SOFT_RESET_OFF = 3496
_SOFT_RESET_SDMA0 = 1 << 23
_SOFT_RESET_DELAY_SECONDS = 0.01

# SDMA0 7.0.0 engine & Queue 0 registers
_SDMA0_SEG0 = 0
_SDMA0_SEG1 = 1
_SDMA0_CNTL_OFF = 13
_SDMA0_WATCHDOG_CNTL_OFF = 43
_SDMA0_UTCL1_CNTL_OFF = 53
_SDMA0_UTCL1_PAGE_OFF = 56
_SDMA0_MCU_CNTL_OFF = 22670

_SDMA0_Q0_RB_CNTL = 128
_SDMA0_Q0_RB_BASE = 129
_SDMA0_Q0_RB_RPTR = 131
_SDMA0_Q0_RB_RPTR_HI = 132
_SDMA0_Q0_RB_WPTR = 133
_SDMA0_Q0_RB_WPTR_HI = 134
_SDMA0_Q0_RB_RPTR_ADDR_LO = 135
_SDMA0_Q0_IB_CNTL = 137
_SDMA0_Q0_DOORBELL = 143
_SDMA0_Q0_DOORBELL_OFFSET = 145
_SDMA0_Q0_RB_WPTR_POLL_ADDR_LO = 152
_SDMA0_Q0_MINOR_PTR_UPDATE = 155

_SDMA0_DOORBELL_INDEX = 256
_SDMA0_DOORBELL_BYTE_OFFSET = _SDMA0_DOORBELL_INDEX * 8
_SDMA0_DOORBELL_OFFSET_MASK = 0x0FFF_FFFC
_SDMA0_DOORBELL_OFFSET_BITS = (_SDMA0_DOORBELL_INDEX * 2) << 2
_SDMA0_DOORBELL_ENABLE = 1 << 28
_SDMA0_RB_ENABLE = 1 << 0
_SDMA0_RB_MCU_WPTR_POLL_ENABLE = 1 << 11
_SDMA0_RB_RPTR_WB_ENABLE = 1 << 12
_SDMA0_RB_RPTR_WB_TIMER = 4 << 16
_SDMA0_RB_PRIV = 1 << 23

# SDMA 7.0.0 packet constants
_SDMA_OP_COPY_LINEAR = 0x0000_0001
_SDMA_OP_WRITE_LINEAR = 0x0000_0002
_SDMA_OP_FENCE = 5
_SDMA_OP_POLL_REGMEM = 8
_SDMA_MTYPE_UC = 3
_SDMA_POLL_FUNC_EQ = 3
_SDMA_POLL_FUNC_GEQ = 5
_SDMA_POLL_HDP_FLUSH = 1 << 26
_SDMA_POLL_MEM = 1 << 31
_SDMA_POLL_MEM_RETRY_INTERVAL = 0x0FFF_0004
_SDMA_POLL_HDP_RETRY_INTERVAL = 0x0FFF_000A
_SDMA_HDP_FLUSH_SDMA0_MASK = 0x0000_0400

_MAX_CHUNKS_PER_BATCH = 2048
_H2D_CHUNK_CMD_BYTES = 23 * _DWORD_SIZE
_H2D_BATCH_FIXED_BYTES = 10 * _DWORD_SIZE
_D2H_CHUNK_MAX_CMD_BYTES = 35 * _DWORD_SIZE
_D2H_BATCH_FIXED_BYTES = 10 * _DWORD_SIZE
_POLL_SLEEP_SECONDS = 0.001


class AmdSdmaError(ChestnutError):
    pass


class AmdSdmaStateError(AmdSdmaError):
    pass


class AmdSdmaTimeoutError(AmdSdmaError, TimeoutError):
    pass


@dataclass(frozen=True, slots=True)
class SdmaRingWrite:
    ring_offset_bytes: int
    payload: bytes


@dataclass(frozen=True, slots=True)
class SdmaSubmission:
    writes: tuple[SdmaRingWrite, ...]
    new_wptr_bytes: int


@dataclass(frozen=True, slots=True)
class _SdmaResources:
    manager: PageTableManager
    mapped_virtual_addresses: tuple[int, ...]
    allocations: tuple[int, ...]
    fence_va: int
    cq_va: int
    sram_va: int
    ring_va: int
    ring_pa: int
    state_va: int
    state_pa: int
    hdp_flush_byte_offset: int

    @property
    def rptr_wb_va(self) -> int:
        return self.state_va + _STATE_RPTR_WB_OFFSET

    @property
    def rptr_wb_pa(self) -> int:
        return self.state_pa + _STATE_RPTR_WB_OFFSET

    @property
    def wptr_poll_va(self) -> int:
        return self.state_va + _STATE_WPTR_POLL_OFFSET

    @property
    def wptr_poll_pa(self) -> int:
        return self.state_pa + _STATE_WPTR_POLL_OFFSET

    @property
    def done_fence_va(self) -> int:
        return self.state_va + _STATE_DONE_FENCE_OFFSET

    @property
    def done_fence_pa(self) -> int:
        return self.state_pa + _STATE_DONE_FENCE_OFFSET

    @property
    def usb_go_va(self) -> int:
        return self.state_va + _STATE_USB_GO_OFFSET

    @property
    def usb_go_pa(self) -> int:
        return self.state_pa + _STATE_USB_GO_OFFSET


def _require_int(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        msg = f"{name} must be an int, got {type(value).__name__}"
        raise TypeError(msg)
    return value


def _require_u32(name: str, value: int) -> int:
    checked = _require_int(name, value)
    if not 0 <= checked <= _U32_MAX:
        msg = f"{name} must be an unsigned 32-bit integer, got {checked}"
        raise ValueError(msg)
    return checked


def _require_u64_address(name: str, value: int, *, alignment: int = 1) -> int:
    checked = _require_int(name, value)
    if not 0 <= checked <= _U64_MAX:
        msg = f"{name} must fit in 64 bits, got 0x{checked:X}"
        raise ValueError(msg)
    if alignment > 1 and (checked % alignment) != 0:
        msg = f"{name} 0x{checked:X} must be aligned to {alignment} bytes"
        raise ValueError(msg)
    return checked


def _validate_timeout(timeout: float) -> None:
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
        msg = f"AMD SDMA0 timeout must be numeric, got {type(timeout).__name__}"
        raise TypeError(msg)
    if not math.isfinite(timeout) or timeout <= 0:
        msg = f"AMD SDMA0 timeout must be finite and positive, got {timeout!r}"
        raise AmdSdmaStateError(msg)


def _check_ip_instance(
    ip: IpInstance,
    expected_version: IpVersion,
    min_segments: int,
    name: str,
) -> None:
    if ip.version != expected_version:
        msg = (
            f"AMD SDMA0 requires {name} "
            f"{expected_version.major}.{expected_version.minor}.{expected_version.revision}, "
            f"got {ip.version.major}.{ip.version.minor}.{ip.version.revision}"
        )
        raise AmdSdmaStateError(msg)
    if len(ip.bases) < min_segments:
        msg = f"AMD {name} discovery requires at least {min_segments} base segment(s)"
        raise AmdSdmaStateError(msg)


def validate_sdma_instances(
    discovery: "AmdDiscovery",
) -> tuple[IpInstance, IpInstance, IpInstance]:
    if discovery.arch != "gfx1200":
        msg = f"AMD SDMA0 requires gfx1200, got {discovery.arch or 'unknown'}"
        raise AmdSdmaStateError(msg)
    gc = discovery.require(GC_HW_ID)
    nbif = discovery.require(NBIF_HW_ID)
    sdma0 = discovery.require(SDMA0_HW_ID)
    _check_ip_instance(gc, _GFX1200, 1, "GC")
    _check_ip_instance(nbif, _NBIF_6_3_1, 3, "NBIF")
    _check_ip_instance(sdma0, _SDMA_7_0_0, 2, "SDMA0")
    return gc, nbif, sdma0


class _SdmaRegIO:
    def __init__(self, mmio: "MmioRegion", nbif: IpInstance) -> None:
        self.mmio = mmio
        self._nbif = nbif
        # SDMA0_MCU_CNTL (seg=1, off=22670) lies above BAR5's 512 KiB aperture and must use SMN.
        self._bar5_dwords = mmio.bar.size // _DWORD_SIZE
        self._rsmu_index_byte = (nbif.bases[_BIF_RSMU_SEG] + _BIF_RSMU_INDEX_OFF) * _DWORD_SIZE
        self._rsmu_data_byte = (nbif.bases[_BIF_RSMU_SEG] + _BIF_RSMU_DATA_OFF) * _DWORD_SIZE

    @staticmethod
    def _dword_addr(ip: IpInstance, seg: int, off: int) -> int:
        try:
            base = ip.bases[seg]
        except IndexError:
            msg = f"AMD IP {ip.hw_id} is missing base segment {seg}"
            raise AmdSdmaStateError(msg) from None
        return base + off

    def rreg(self, ip: IpInstance, seg: int, off: int) -> int:
        dword = self._dword_addr(ip, seg, off)
        if dword >= self._bar5_dwords:
            self.mmio.write_u32(self._rsmu_index_byte, dword * _DWORD_SIZE)
            return self.mmio.read_u32(self._rsmu_data_byte)
        return self.mmio.read_u32(dword * _DWORD_SIZE)

    def wreg(self, ip: IpInstance, seg: int, off: int, value: int) -> None:
        dword = self._dword_addr(ip, seg, off)
        masked = value & _U32_MAX
        if dword >= self._bar5_dwords:
            self.mmio.write_u32(self._rsmu_index_byte, dword * _DWORD_SIZE)
            self.mmio.write_u32(self._rsmu_data_byte, masked)
            return
        self.mmio.write_u32(dword * _DWORD_SIZE, masked)

    def update(self, ip: IpInstance, seg: int, off: int, *, clear: int, set_bits: int) -> None:
        current = self.rreg(ip, seg, off)
        self.wreg(ip, seg, off, (current & ~clear) | set_bits)

    def wpair(self, ip: IpInstance, seg: int, lo_off: int, value: int) -> None:
        self.wreg(ip, seg, lo_off, value & _U32_MAX)
        self.wreg(ip, seg, lo_off + 1, (value >> 32) & _U32_MAX)

    def resolve_hdp_flush_offset(self) -> int:
        remap = self.rreg(self._nbif, _NBIF_SEG2, _HDP_REMAP_OFF)
        if remap in (0, _UNIMPLEMENTED_REGISTER):
            msg = f"AMD HDP remap returned invalid flush address 0x{remap:08X}"
            raise AmdSdmaStateError(msg)
        return remap & ~0x3

    def flush_hdp(self) -> None:
        self.mmio.write_u32(self.resolve_hdp_flush_offset(), 0)


def encode_sdma_copy_linear(src_va: int, dst_va: int, byte_count: int) -> tuple[int, ...]:
    src = _require_u64_address("src_va", src_va)
    dst = _require_u64_address("dst_va", dst_va)
    count = _require_int("byte_count", byte_count)
    if not 0 < count <= _MAX_COPY_LINEAR_BYTES:
        msg = f"byte_count must be in 1..0x{_MAX_COPY_LINEAR_BYTES:X}, got {count}"
        raise ValueError(msg)
    return (
        _SDMA_OP_COPY_LINEAR,
        count - 1,
        0,
        src & _U32_MAX,
        (src >> 32) & _U32_MAX,
        dst & _U32_MAX,
        (dst >> 32) & _U32_MAX,
    )


def encode_sdma_write_u32(dst_va: int, value: int) -> tuple[int, ...]:
    dst = _require_u64_address("dst_va", dst_va, alignment=_DWORD_SIZE)
    word = _require_u32("value", value)
    return (
        _SDMA_OP_WRITE_LINEAR,
        dst & _U32_MAX,
        (dst >> 32) & _U32_MAX,
        0,
        word,
    )


def encode_sdma_poll_mem(
    poll_va: int,
    expected: int,
    *,
    geq: bool = False,
) -> tuple[int, ...]:
    if not isinstance(geq, bool):
        msg = f"geq must be a bool, got {type(geq).__name__}"
        raise TypeError(msg)
    addr = _require_u64_address("poll_va", poll_va, alignment=_DWORD_SIZE)
    target = _require_u32("expected", expected)
    func = _SDMA_POLL_FUNC_GEQ if geq else _SDMA_POLL_FUNC_EQ
    header = _SDMA_OP_POLL_REGMEM | (func << 28) | _SDMA_POLL_MEM
    return (
        header,
        addr & _U32_MAX,
        (addr >> 32) & _U32_MAX,
        target,
        _U32_MAX,
        _SDMA_POLL_MEM_RETRY_INTERVAL,
    )


def encode_sdma_hdp_flush(nbif: IpInstance) -> tuple[int, ...]:
    try:
        seg2_base = nbif.bases[_NBIF_SEG2]
    except IndexError:
        msg = "AMD NBIF discovery is missing segment 2 for SDMA HDP flush"
        raise AmdSdmaStateError(msg) from None
    req_byte = (seg2_base + _GPU_HDP_FLUSH_REQ_OFF) * _DWORD_SIZE
    done_byte = (seg2_base + _GPU_HDP_FLUSH_DONE_OFF) * _DWORD_SIZE
    header = _SDMA_OP_POLL_REGMEM | _SDMA_POLL_HDP_FLUSH | (_SDMA_POLL_FUNC_EQ << 28)
    return (
        header,
        done_byte & _U32_MAX,
        req_byte & _U32_MAX,
        _SDMA_HDP_FLUSH_SDMA0_MASK,
        _SDMA_HDP_FLUSH_SDMA0_MASK,
        _SDMA_POLL_HDP_RETRY_INTERVAL,
    )


def encode_sdma_fence(fence_va: int, seq: int) -> tuple[int, ...]:
    addr = _require_u64_address("fence_va", fence_va, alignment=_DWORD_SIZE)
    fence_seq = _require_u32("seq", seq)
    return (
        _SDMA_OP_FENCE | (_SDMA_MTYPE_UC << 16),
        addr & _U32_MAX,
        (addr >> 32) & _U32_MAX,
        fence_seq,
    )


def plan_sdma_ring_submission(
    commands: "Sequence[int]",
    *,
    ring_bytes: int,
    wptr_bytes: int,
    rptr_bytes: int = 0,
) -> SdmaSubmission:
    ring_sz = _require_int("ring_bytes", ring_bytes)
    if ring_sz < _RING_MIN_BYTES or (ring_sz & (ring_sz - 1)) != 0 or (ring_sz % _DWORD_SIZE) != 0:
        msg = f"ring_bytes must be a power-of-two multiple of 4 >= {_RING_MIN_BYTES}, got {ring_sz}"
        raise ValueError(msg)

    wptr = _require_int("wptr_bytes", wptr_bytes)
    rptr = _require_int("rptr_bytes", rptr_bytes)
    if wptr < 0 or (wptr % _DWORD_SIZE) != 0:
        msg = f"wptr_bytes must be a non-negative multiple of 4, got {wptr}"
        raise ValueError(msg)
    if rptr < 0 or (rptr % _DWORD_SIZE) != 0:
        msg = f"rptr_bytes must be a non-negative multiple of 4, got {rptr}"
        raise ValueError(msg)
    if rptr > wptr or (wptr - rptr) > ring_sz:
        msg = (
            f"SDMA0 ring pointers are inconsistent "
            f"(rptr_bytes={rptr}, wptr_bytes={wptr}, ring_bytes={ring_sz})"
        )
        raise AmdSdmaStateError(msg)

    words = tuple(_require_u32("command dword", word) for word in commands)
    cmd_bytes = len(words) * _DWORD_SIZE
    if cmd_bytes == 0:
        msg = "commands must be non-empty"
        raise ValueError(msg)
    if cmd_bytes > ring_sz // 2:
        msg = (
            f"SDMA0 command payload ({cmd_bytes} bytes) exceeds half of "
            f"{ring_sz}-byte ring capacity"
        )
        raise ValueError(msg)

    packed_commands = struct.pack(f"<{len(words)}I", *words)
    ring_off = wptr % ring_sz
    if ring_off + cmd_bytes > ring_sz:
        # Fill the trailing ring gap with 0x00000000 (SDMA_OP_NOP) so packets stay contiguous.
        pad_bytes = ring_sz - ring_off
        new_wptr = wptr + pad_bytes + cmd_bytes
        if new_wptr > _U64_MAX or (new_wptr - rptr) > ring_sz:
            msg = "SDMA0 ring buffer does not have enough free space for wrapped submission"
            raise AmdSdmaStateError(msg)
        return SdmaSubmission(
            writes=(
                SdmaRingWrite(ring_offset_bytes=ring_off, payload=b"\x00" * pad_bytes),
                SdmaRingWrite(ring_offset_bytes=0, payload=packed_commands),
            ),
            new_wptr_bytes=new_wptr,
        )

    new_wptr = wptr + cmd_bytes
    if new_wptr > _U64_MAX or (new_wptr - rptr) > ring_sz:
        msg = "SDMA0 ring buffer does not have enough free space for submission"
        raise AmdSdmaStateError(msg)
    return SdmaSubmission(
        writes=(SdmaRingWrite(ring_offset_bytes=ring_off, payload=packed_commands),),
        new_wptr_bytes=new_wptr,
    )


def _validate_controller_geometry(  # noqa: PLR0913
    bridge: Asm24BulkDma,
    allocator: "TLSFAllocator",
    doorbell: "MmioRegion",
    *,
    root_physical_address: int,
    virtual_address: int,
    ring_size: int,
) -> tuple[int, int, int]:
    if not isinstance(bridge, Asm24BulkDma):
        msg = "AMD SDMA0 controller requires an Asm24BulkDma bridge transport"
        raise AmdSdmaStateError(msg)
    if bridge.sram_size != ASM24_SRAM_SIZE or (bridge.sram_dma_base % PAGE_TABLE_SIZE) != 0:
        msg = (
            f"Unexpected ASM24 SRAM geometry base=0x{bridge.sram_dma_base:X}, "
            f"size=0x{bridge.sram_size:X}"
        )
        raise AmdSdmaStateError(msg)

    ring_sz = _require_int("ring_size", ring_size)
    if ring_sz < PAGE_TABLE_SIZE or (ring_sz & (ring_sz - 1)) != 0:
        msg = f"SDMA0 ring_size must be a power of two >= {PAGE_TABLE_SIZE}, got {ring_sz}"
        raise AmdSdmaStateError(msg)
    rb_size_log2 = (ring_sz // _DWORD_SIZE).bit_length() - 1
    if rb_size_log2 > _RB_SIZE_MAX_LOG2:
        msg = f"SDMA0 ring_size {ring_sz} exceeds RB_CNTL size field"
        raise AmdSdmaStateError(msg)

    base_va = _require_int("virtual_address", virtual_address)
    end_va = base_va + _RING_VA_OFFSET + ring_sz + PAGE_TABLE_SIZE
    if (
        base_va < VIRTUAL_ADDRESS_BASE
        or end_va > VIRTUAL_ADDRESS_LIMIT
        or (base_va % PAGE_TABLE_SIZE) != 0
    ):
        msg = f"SDMA0 virtual_address 0x{base_va:X} is misaligned or outside VMID0 aperture"
        raise AmdSdmaStateError(msg)
    if page_index(base_va, VmLevel.ROOT) != page_index(end_va - 1, VmLevel.ROOT):
        msg = "SDMA0 virtual layout must reside within a single dedicated PDB2 root entry"
        raise AmdSdmaStateError(msg)

    root_pa = _require_int("root_physical_address", root_physical_address)
    if root_pa < 0 or (root_pa % PAGE_TABLE_SIZE) != 0:
        msg = f"VMID0 root_physical_address 0x{root_pa:X} must be 4 KiB-aligned"
        raise AmdSdmaStateError(msg)
    if root_pa < allocator.base + allocator.size and allocator.base < root_pa + PAGE_TABLE_SIZE:
        msg = "VMID0 root table overlaps the SDMA0 physical allocator"
        raise AmdSdmaStateError(msg)
    if doorbell.size < _SDMA0_DOORBELL_BYTE_OFFSET + 8:
        msg = f"BAR2 doorbell region size 0x{doorbell.size:X} cannot reach SDMA0 offset 0x800"
        raise AmdSdmaStateError(msg)
    return root_pa, base_va, ring_sz


class AmdSdmaController:
    def __init__(  # noqa: PLR0913
        self,
        bridge: Asm24BulkDma,
        memory: PageTableMemory,
        allocator: "TLSFAllocator",
        *,
        root_physical_address: int,
        gc: IpInstance,
        nbif: IpInstance,
        sdma0: IpInstance,
        vram: "MmioRegion",
        doorbell: "MmioRegion",
        mmio: "MmioRegion",
        mm_flush: "Callable[[], None]",
        virtual_address: int = AMD_SDMA_VIRTUAL_ADDRESS,
        ring_size: int = AMD_SDMA_RING_SIZE,
        sleep: "Callable[[float], None]" = time.sleep,
    ) -> None:
        _check_ip_instance(gc, _GFX1200, 1, "GC")
        _check_ip_instance(nbif, _NBIF_6_3_1, 3, "NBIF")
        _check_ip_instance(sdma0, _SDMA_7_0_0, 2, "SDMA0")
        root_pa, base_va, ring_sz = _validate_controller_geometry(
            bridge,
            allocator,
            doorbell,
            root_physical_address=root_physical_address,
            virtual_address=virtual_address,
            ring_size=ring_size,
        )

        self._bridge = bridge
        self._memory = memory
        self._allocator = allocator
        self._root_physical_address = root_pa
        self._gc = gc
        self._nbif = nbif
        self._sdma0 = sdma0
        self._vram = vram
        self._doorbell = doorbell
        self._mmio = mmio
        self._mm_flush = mm_flush
        self._virtual_address = base_va
        self._ring_size = ring_sz
        self._sleep = sleep
        self._reg_io = _SdmaRegIO(mmio, nbif)

        self._state: _SdmaResources | None = None
        self._wptr_bytes = 0
        self._rptr_bytes = 0
        self._next_fence_seq = 1
        self._quarantined = False
        self._closed = False

    def __enter__(self) -> Self:
        self._ensure_open()
        return self

    def __exit__(
        self,
        exception_type: type[BaseException] | None,
        exception: BaseException | None,
        traceback: "TracebackType | None",
    ) -> None:
        if not self._quarantined:
            self.close()

    @property
    def quarantined(self) -> bool:
        return self._quarantined

    @property
    def started(self) -> bool:
        return self._state is not None

    def ensure_started(self) -> None:
        self._ensure_open()
        self._ensure_started()

    def _ensure_open(self) -> None:
        if self._quarantined:
            msg = "AMD SDMA0 controller is quarantined after a transfer or lifecycle failure"
            raise AmdSdmaStateError(msg)
        if self._closed:
            msg = "AMD SDMA0 controller is closed"
            raise AmdSdmaStateError(msg)

    def _validate_transfer_va(self, va: int, byte_length: int, name: str) -> int:
        addr = _require_int(name, va)
        if addr < VIRTUAL_ADDRESS_BASE or addr + byte_length > VIRTUAL_ADDRESS_LIMIT:
            msg = (
                f"{name} range [0x{addr:X}, 0x{addr + byte_length:X}) is outside "
                f"VMID0 aperture [0x{VIRTUAL_ADDRESS_BASE:X}, 0x{VIRTUAL_ADDRESS_LIMIT:X})"
            )
            raise AmdSdmaStateError(msg)
        return addr

    def _allocate_fence_seq(self) -> int:
        seq = self._next_fence_seq
        self._next_fence_seq = 1 if seq >= _U32_MAX else seq + 1
        return seq

    def _activate_hw(self, resources: _SdmaResources) -> None:
        io = self._reg_io
        sdma0 = self._sdma0

        # Re-apply non-privileged engine & NBIF doorbell routing so warm reopen after a prior
        # GRBM_SOFT_RESET behaves identically to fresh cold_boot_amd state.
        io.update(sdma0, _SDMA0_SEG0, _SDMA0_WATCHDOG_CNTL_OFF, clear=0xFF, set_bits=0x64)
        io.update(sdma0, _SDMA0_SEG0, _SDMA0_UTCL1_CNTL_OFF, clear=0x61F, set_bits=0x609)
        io.update(sdma0, _SDMA0_SEG0, _SDMA0_UTCL1_PAGE_OFF, clear=0xF000, set_bits=0xE000)
        io.update(sdma0, _SDMA0_SEG1, _SDMA0_MCU_CNTL_OFF, clear=0x3, set_bits=0)
        io.update(sdma0, _SDMA0_SEG0, _SDMA0_CNTL_OFF, clear=0, set_bits=0x1)
        io.wreg(self._nbif, _NBIF_SEG2, _DOORBELL_ENTRY_2_OFF, _DOORBELL_ENTRY_2_VAL)

        io.wreg(sdma0, _SDMA0_SEG0, _SDMA0_Q0_MINOR_PTR_UPDATE, 1)
        io.wreg(sdma0, _SDMA0_SEG0, _SDMA0_Q0_RB_RPTR, 0)
        io.wreg(sdma0, _SDMA0_SEG0, _SDMA0_Q0_RB_RPTR_HI, 0)
        io.wreg(sdma0, _SDMA0_SEG0, _SDMA0_Q0_RB_WPTR, 0)
        io.wreg(sdma0, _SDMA0_SEG0, _SDMA0_Q0_RB_WPTR_HI, 0)
        io.wpair(
            sdma0,
            _SDMA0_SEG0,
            _SDMA0_Q0_RB_BASE,
            (resources.ring_va >> _RB_BASE_SHIFT) & _RB_BASE_PAIR_MASK,
        )
        io.wpair(sdma0, _SDMA0_SEG0, _SDMA0_Q0_RB_RPTR_ADDR_LO, resources.rptr_wb_va)
        io.wpair(sdma0, _SDMA0_SEG0, _SDMA0_Q0_RB_WPTR_POLL_ADDR_LO, resources.wptr_poll_va)
        io.update(
            sdma0,
            _SDMA0_SEG0,
            _SDMA0_Q0_DOORBELL_OFFSET,
            clear=_SDMA0_DOORBELL_OFFSET_MASK,
            set_bits=_SDMA0_DOORBELL_OFFSET_BITS,
        )
        io.update(
            sdma0,
            _SDMA0_SEG0,
            _SDMA0_Q0_DOORBELL,
            clear=_SDMA0_DOORBELL_ENABLE,
            set_bits=_SDMA0_DOORBELL_ENABLE,
        )
        io.wreg(sdma0, _SDMA0_SEG0, _SDMA0_Q0_MINOR_PTR_UPDATE, 0)

        rb_size_log2 = (self._ring_size // _DWORD_SIZE).bit_length() - 1
        rb_cntl = (
            _SDMA0_RB_ENABLE
            | (rb_size_log2 << 1)
            | _SDMA0_RB_MCU_WPTR_POLL_ENABLE
            | _SDMA0_RB_RPTR_WB_ENABLE
            | _SDMA0_RB_RPTR_WB_TIMER
            | _SDMA0_RB_PRIV
        )
        io.wreg(sdma0, _SDMA0_SEG0, _SDMA0_Q0_RB_CNTL, rb_cntl)
        io.update(sdma0, _SDMA0_SEG0, _SDMA0_Q0_IB_CNTL, clear=1, set_bits=1)

    def _deactivate_hw(self) -> None:
        io = self._reg_io
        sdma0 = self._sdma0
        io.update(sdma0, _SDMA0_SEG0, _SDMA0_Q0_RB_CNTL, clear=1, set_bits=0)
        io.update(sdma0, _SDMA0_SEG0, _SDMA0_Q0_IB_CNTL, clear=1, set_bits=0)
        io.update(sdma0, _SDMA0_SEG0, _SDMA0_Q0_DOORBELL, clear=_SDMA0_DOORBELL_ENABLE, set_bits=0)
        io.update(
            sdma0,
            _SDMA0_SEG0,
            _SDMA0_Q0_DOORBELL_OFFSET,
            clear=_SDMA0_DOORBELL_OFFSET_MASK,
            set_bits=0,
        )
        io.wreg(self._gc, _GRBM_SOFT_RESET_SEG, _GRBM_SOFT_RESET_OFF, _SOFT_RESET_SDMA0)
        self._sleep(_SOFT_RESET_DELAY_SECONDS)
        io.wreg(self._gc, _GRBM_SOFT_RESET_SEG, _GRBM_SOFT_RESET_OFF, 0)

    def _map_sdma_windows(
        self,
        manager: PageTableManager,
        *,
        ring_pa: int,
        state_pa: int,
        mapped_vas: list[int],
    ) -> None:
        ctrl_va = self._virtual_address
        sram_va = ctrl_va + _CTRL_SRAM_OFFSET
        ring_va = ctrl_va + _RING_VA_OFFSET
        state_va = ring_va + self._ring_size
        ring_pages = self._ring_size // PAGE_TABLE_SIZE

        rec_sys = manager.map_page(
            ctrl_va + _CTRL_SYS_OFFSET,
            ASM24_SYS_DMA_BASE,
            VmLevel.PTB,
            address_space=AddressSpace.SYS,
            uncached=True,
            snooped=False,
        )
        mapped_vas.append(rec_sys.virtual_address)

        rec_cq = manager.map_page(
            ctrl_va + _CTRL_CQ_PAGE_OFFSET,
            ASM24_CQ_DMA_BASE,
            VmLevel.PTB,
            address_space=AddressSpace.SYS,
            uncached=True,
            snooped=False,
        )
        mapped_vas.append(rec_cq.virtual_address)

        sram_recs = manager.map_pages(
            sram_va,
            self._bridge.sram_dma_base,
            _SRAM_PAGE_COUNT,
            VmLevel.PTB,
            address_space=AddressSpace.SYS,
            uncached=True,
            snooped=False,
        )
        mapped_vas.extend(rec.virtual_address for rec in sram_recs)

        ring_recs = manager.map_pages(
            ring_va,
            ring_pa,
            ring_pages,
            VmLevel.PTB,
            uncached=True,
        )
        mapped_vas.extend(rec.virtual_address for rec in ring_recs)

        rec_state = manager.map_page(state_va, state_pa, VmLevel.PTB, uncached=True)
        mapped_vas.append(rec_state.virtual_address)

    def _ensure_started(self) -> _SdmaResources:
        if self._state is not None:
            return self._state

        root_idx = page_index(self._virtual_address, VmLevel.ROOT)
        existing_root = self._memory.read_entry(self._root_physical_address, root_idx)
        if existing_root != 0:
            msg = f"VMID0 root entry {root_idx} for SDMA0 is already occupied (0x{existing_root:X})"
            raise AmdSdmaStateError(msg)

        manager = PageTableManager(
            self._memory,
            self._allocator,
            flush=self._mm_flush,
            root_physical_address=self._root_physical_address,
        )
        ctrl_va = self._virtual_address
        sram_va = ctrl_va + _CTRL_SRAM_OFFSET
        ring_va = ctrl_va + _RING_VA_OFFSET
        state_va = ring_va + self._ring_size

        allocations: list[int] = []
        mapped_vas: list[int] = []
        windows_mapped = False
        try:
            ring_pa = self._allocator.alloc(self._ring_size, align=PAGE_TABLE_SIZE)
            allocations.append(ring_pa)
            state_pa = self._allocator.alloc(PAGE_TABLE_SIZE, align=PAGE_TABLE_SIZE)
            allocations.append(state_pa)

            self._vram.write(state_pa, b"\x00" * PAGE_TABLE_SIZE)
            zero_slot = b"\x00" * ASM24_SRAM_SLOT_SIZE
            self._bridge.sram_write(zero_slot, slot_start=_SENTINEL_HALF0_SLOT)
            self._bridge.sram_write(zero_slot, slot_start=_SENTINEL_HALF1_SLOT)

            hdp_flush_byte_offset = self._reg_io.resolve_hdp_flush_offset()
            self._map_sdma_windows(
                manager,
                ring_pa=ring_pa,
                state_pa=state_pa,
                mapped_vas=mapped_vas,
            )
            windows_mapped = True
            self._mmio.write_u32(hdp_flush_byte_offset, 0)
            self._mm_flush()
        except BaseException:
            if manager.quarantined or windows_mapped:
                self._quarantined = True
                raise
            try:
                if mapped_vas:
                    manager.unmap_many(reversed(mapped_vas))
            except BaseException:
                self._quarantined = True
                raise
            for pa in reversed(allocations):
                self._allocator.free(pa)
            raise

        resources = _SdmaResources(
            manager=manager,
            mapped_virtual_addresses=tuple(mapped_vas),
            allocations=tuple(allocations),
            fence_va=ctrl_va + _CTRL_FENCE_OFFSET,
            cq_va=ctrl_va + _CTRL_CQ_TRIGGER_OFFSET,
            sram_va=sram_va,
            ring_va=ring_va,
            ring_pa=ring_pa,
            state_va=state_va,
            state_pa=state_pa,
            hdp_flush_byte_offset=hdp_flush_byte_offset,
        )
        try:
            self._activate_hw(resources)
        except BaseException:
            self._quarantined = True
            raise

        self._wptr_bytes = 0
        self._rptr_bytes = 0
        self._state = resources
        return resources

    def _plan_submission(
        self,
        state: _SdmaResources,
        commands: "Sequence[int]",
        *,
        timeout: float,
    ) -> SdmaSubmission:
        try:
            return plan_sdma_ring_submission(
                commands,
                ring_bytes=self._ring_size,
                wptr_bytes=self._wptr_bytes,
                rptr_bytes=self._rptr_bytes,
            )
        except AmdSdmaStateError:
            if self._rptr_bytes > self._wptr_bytes:
                raise
        deadline = time.monotonic() + timeout
        while True:
            self._reg_io.flush_hdp()
            self._rptr_bytes = self._vram.read_u64(state.rptr_wb_pa)
            if self._rptr_bytes > self._wptr_bytes:
                msg = (
                    f"SDMA0 ring pointers are inconsistent "
                    f"(rptr_bytes={self._rptr_bytes}, wptr_bytes={self._wptr_bytes}, "
                    f"ring_bytes={self._ring_size})"
                )
                raise AmdSdmaStateError(msg)
            try:
                return plan_sdma_ring_submission(
                    commands,
                    ring_bytes=self._ring_size,
                    wptr_bytes=self._wptr_bytes,
                    rptr_bytes=self._rptr_bytes,
                )
            except AmdSdmaStateError:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    msg = (
                        f"AMD SDMA0 timed out waiting for ring space "
                        f"(rptr_bytes={self._rptr_bytes}, wptr_bytes={self._wptr_bytes}) "
                        f"after {timeout:.3f}s"
                    )
                    raise AmdSdmaTimeoutError(msg) from None
                self._sleep(min(_POLL_SLEEP_SECONDS, remaining))

    def _submit_to_ring(self, state: _SdmaResources, submission: SdmaSubmission) -> None:
        for write in submission.writes:
            self._vram.write(state.ring_pa + write.ring_offset_bytes, write.payload)
        self._vram.write_u64(state.wptr_poll_pa, submission.new_wptr_bytes)
        self._reg_io.flush_hdp()
        self._doorbell.write_u64(_SDMA0_DOORBELL_BYTE_OFFSET, submission.new_wptr_bytes)
        self._wptr_bytes = submission.new_wptr_bytes

    def _wait_done_fence(
        self,
        state: _SdmaResources,
        seq: int,
        *,
        timeout: float,
    ) -> None:
        deadline = time.monotonic() + timeout
        while True:
            if self._vram.read_u32(state.done_fence_pa) == seq:
                self._rptr_bytes = self._vram.read_u64(state.rptr_wb_pa)
                return
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                msg = f"AMD SDMA0 timed out waiting for completion fence {seq} after {timeout:.3f}s"
                raise AmdSdmaTimeoutError(msg)
            self._sleep(min(_POLL_SLEEP_SECONDS, remaining))
            self._reg_io.flush_hdp()

    def _build_h2d_commands(
        self,
        state: _SdmaResources,
        sub_dst_va: int,
        total_sub_bytes: int,
        seq: int,
        *,
        flush_bar_writes: bool,
    ) -> "tuple[tuple[int, ...], tuple[Asm24H2dChunk, ...]]":
        chunks = plan_asm24_h2d_chunks(total_sub_bytes, base_index=0)
        commands: list[int] = []
        if flush_bar_writes:
            commands.extend(encode_sdma_hdp_flush(self._nbif))
        for chunk in chunks:
            commands.extend(
                encode_sdma_poll_mem(
                    state.sram_va + chunk.sentinel_offset,
                    chunk.sentinel,
                    geq=False,
                )
            )
            commands.extend(
                encode_sdma_copy_linear(
                    state.sram_va + chunk.sram_offset,
                    sub_dst_va + chunk.offset,
                    chunk.size,
                )
            )
            commands.extend(encode_sdma_write_u32(state.sram_va + chunk.sentinel_offset, 0))
            commands.extend(encode_sdma_write_u32(state.fence_va, chunk.index + 1))
        commands.extend(encode_sdma_fence(state.done_fence_va, seq))
        return tuple(commands), chunks

    def _build_d2h_commands(
        self,
        state: _SdmaResources,
        sub_src_va: int,
        total_sub_bytes: int,
        seq: int,
        *,
        flush_bar_writes: bool,
    ) -> "tuple[tuple[int, ...], tuple[Asm24D2hChunk, ...]]":
        chunks = plan_asm24_d2h_chunks(total_sub_bytes, base_index=0)
        commands: list[int] = []
        if flush_bar_writes:
            commands.extend(encode_sdma_hdp_flush(self._nbif))
        for chunk in chunks:
            chunk_src_va = sub_src_va + chunk.offset
            commands.extend(
                encode_sdma_poll_mem(
                    state.usb_go_va,
                    chunk.index + 1,
                    geq=True,
                )
            )
            commands.extend(encode_sdma_write_u32(state.usb_go_va, 0))
            commands.extend(
                encode_sdma_copy_linear(
                    chunk_src_va,
                    state.sram_va,
                    chunk.first_size,
                )
            )
            if chunk.second_size > 0:
                commands.extend(
                    encode_sdma_copy_linear(
                        chunk_src_va + ASM24_H2D_CHUNK_SIZE,
                        state.sram_va + ASM24_SRAM_HALF_SIZE,
                        chunk.second_size,
                    )
                )
            commands.extend(encode_sdma_write_u32(state.cq_va, 0))
            commands.extend(encode_sdma_write_u32(state.fence_va, chunk.index + 1))
        commands.extend(encode_sdma_fence(state.done_fence_va, seq))
        return tuple(commands), chunks

    def copy_h2d(
        self,
        dst_va: int,
        data: "ReadableBuffer",
        *,
        timeout: float = 10.0,
        flush_bar_writes: bool = False,
    ) -> None:
        _validate_timeout(timeout)
        if not isinstance(flush_bar_writes, bool):
            msg = f"flush_bar_writes must be a bool, got {type(flush_bar_writes).__name__}"
            raise TypeError(msg)
        self._ensure_open()
        with _open_byte_view(data, writable=False) as view:
            total_bytes = view.nbytes
            target_va = self._validate_transfer_va(dst_va, total_bytes, "dst_va")
            if total_bytes == 0:
                return

            state = self._ensure_started()
            timeout_ms = max(1, round(timeout * 1000))
            ring_chunk_cap = (
                (self._ring_size // 2) - _H2D_BATCH_FIXED_BYTES
            ) // _H2D_CHUNK_CMD_BYTES
            max_chunks = min(_MAX_CHUNKS_PER_BATCH, max(1, ring_chunk_cap))
            max_sub_bytes = max_chunks * ASM24_H2D_CHUNK_SIZE

            for sub_off in range(0, total_bytes, max_sub_bytes):
                sub_len = min(max_sub_bytes, total_bytes - sub_off)
                seq = self._allocate_fence_seq()
                commands, chunks = self._build_h2d_commands(
                    state,
                    target_va + sub_off,
                    sub_len,
                    seq,
                    flush_bar_writes=flush_bar_writes and sub_off == 0,
                )
                submission = self._plan_submission(state, commands, timeout=timeout)
                submission_started = False

                def on_armed(sub: SdmaSubmission = submission) -> None:
                    nonlocal submission_started
                    submission_started = True
                    self._submit_to_ring(state, sub)

                sub_view = view[sub_off : sub_off + sub_len]
                try:
                    self._bridge.sram_stream_write(
                        sub_view,
                        chunks,
                        on_armed=on_armed,
                        timeout_ms=timeout_ms,
                    )
                    self._wait_done_fence(state, seq, timeout=timeout)
                except BaseException:
                    if submission_started:
                        self._quarantined = True
                    raise
                finally:
                    sub_view.release()

    def copy_d2h_into(
        self,
        src_va: int,
        buffer: "WritableBuffer",
        *,
        timeout: float = 30.0,
        flush_bar_writes: bool = True,
    ) -> int:
        _validate_timeout(timeout)
        if not isinstance(flush_bar_writes, bool):
            msg = f"flush_bar_writes must be a bool, got {type(flush_bar_writes).__name__}"
            raise TypeError(msg)
        self._ensure_open()
        with _open_byte_view(buffer, writable=True) as view:
            total_bytes = view.nbytes
            source_va = self._validate_transfer_va(src_va, total_bytes, "src_va")
            if total_bytes == 0:
                return 0

            state = self._ensure_started()
            timeout_ms = max(1, round(timeout * 1000))
            ring_chunk_cap = (
                (self._ring_size // 2) - _D2H_BATCH_FIXED_BYTES
            ) // _D2H_CHUNK_MAX_CMD_BYTES
            max_chunks = min(_MAX_CHUNKS_PER_BATCH, max(1, ring_chunk_cap))
            max_sub_bytes = max_chunks * ASM24_D2H_CHUNK_SIZE

            def release_chunk(next_go: int) -> None:
                # Use 0xF0 mode 0 EP0 control pokes so the armed 0xF2 | 0x8000 bulk DMA stream
                # on endpoint 0x81 is never clobbered by 0xF0 mode 1/2 bulk operations.
                self._bridge.pcie_poke_u32(self._vram.bus_address + state.usb_go_pa, next_go)
                self._bridge.pcie_poke_u32(
                    self._mmio.bus_address + state.hdp_flush_byte_offset,
                    0,
                )

            for sub_off in range(0, total_bytes, max_sub_bytes):
                sub_len = min(max_sub_bytes, total_bytes - sub_off)
                self._vram.write_u32(state.usb_go_pa, 0)
                self._reg_io.flush_hdp()

                seq = self._allocate_fence_seq()
                commands, chunks = self._build_d2h_commands(
                    state,
                    source_va + sub_off,
                    sub_len,
                    seq,
                    flush_bar_writes=flush_bar_writes and sub_off == 0,
                )
                submission = self._plan_submission(state, commands, timeout=timeout)
                submission_started = False

                def on_armed(sub: SdmaSubmission = submission) -> None:
                    nonlocal submission_started
                    submission_started = True
                    self._submit_to_ring(state, sub)

                sub_view = view[sub_off : sub_off + sub_len]
                try:
                    self._bridge.sram_stream_read_into(
                        sub_view,
                        chunks,
                        on_armed=on_armed,
                        release_chunk=release_chunk,
                        timeout_ms=timeout_ms,
                    )
                    self._wait_done_fence(state, seq, timeout=timeout)
                except BaseException:
                    if submission_started:
                        self._quarantined = True
                    raise
                finally:
                    sub_view.release()

            return total_bytes

    def flush_hdp(self) -> None:
        self._ensure_open()
        self._reg_io.flush_hdp()

    def close(self) -> None:
        if self._closed:
            return
        if self._quarantined:
            msg = (
                "AMD SDMA0 controller is quarantined after a transfer or lifecycle failure; "
                "refusing unsafe teardown"
            )
            raise AmdSdmaStateError(msg)
        state = self._state
        if state is None:
            self._closed = True
            return
        try:
            self._deactivate_hw()
            state.manager.unmap_many(reversed(state.mapped_virtual_addresses))
        except BaseException:
            self._quarantined = True
            raise
        for pa in reversed(state.allocations):
            self._allocator.free(pa)
        self._state = None
        self._wptr_bytes = 0
        self._rptr_bytes = 0
        self._closed = True


__all__ = [
    "AMD_SDMA_MIN_TRANSFER_BYTES",
    "AMD_SDMA_RING_SIZE",
    "AMD_SDMA_VIRTUAL_ADDRESS",
    "AmdSdmaController",
    "AmdSdmaError",
    "AmdSdmaStateError",
    "AmdSdmaTimeoutError",
    "SdmaRingWrite",
    "SdmaSubmission",
    "encode_sdma_copy_linear",
    "encode_sdma_fence",
    "encode_sdma_hdp_flush",
    "encode_sdma_poll_mem",
    "encode_sdma_write_u32",
    "plan_sdma_ring_submission",
    "validate_sdma_instances",
]
