import struct
import time
from dataclasses import dataclass
from enum import IntEnum
from typing import TYPE_CHECKING, NamedTuple

from chestnut_pci.errors import ChestnutError
from chestnut_pci.mmio import MmioRegion, get_mmio_region
from chestnut_pci.pci import setup_pci_bars
from chestnut_pci.usb_session import ASM24_SRAM_DMA_BASE, ASM24_SRAM_SIZE, BridgeDmaScratch
from chestnut_runtime.amd_bar_memory import get_bar0_page_table_memory
from chestnut_runtime.amd_discovery import (
    GC_HW_ID,
    NBIF_HW_ID,
    SDMA0_HW_ID,
    AmdDiscovery,
    AmdHwId,
    IpInstance,
    IpVersion,
)
from chestnut_runtime.amd_firmware import (
    GFX1200_BOOT_FIRMWARE_CATALOG,
    GFX1200_FIRMWARE_CATALOG,
    BootFirmwareKind,
    FirmwareImage,
    FirmwareKind,
    FirmwareSegmentRole,
    PspSosFirmware,
    SdmaFirmware,
    SmuFirmware,
    load_cached_firmware_bytes,
    parse_firmware,
    parse_psp_sos_firmware,
    parse_sdma_firmware,
    parse_smu_firmware,
)
from chestnut_runtime.amd_gfx import AmdGfxReadiness, read_amd_gfx
from chestnut_runtime.amd_gmc import read_mc_base
from chestnut_runtime.amd_page_tables import PAGE_TABLE_SIZE
from chestnut_runtime.amd_smu import AMD_SMU_BOOT_TABLE_PHYSICAL_ADDRESS
from chestnut_runtime.amd_state import (
    MMHUB_HW_ID,
    MP0_HW_ID,
    MP1_HW_ID,
    BootState,
    read_amd_state,
)
from chestnut_runtime.amd_tlb import read_vmid0_state
from chestnut_runtime.amd_vm import (
    VIRTUAL_ADDRESS_BASE,
    AddressSpace,
    VmLevel,
    encode_leaf_entry,
    encode_table_entry,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable
    from pathlib import Path

    from chestnut_pci.pci import PciBarInfo
    from chestnut_pci.usb_session import PciTransport

HDP_HW_ID = AmdHwId.HDP
OSSSYS_HW_ID = AmdHwId.OSSSYS

_GFX1200 = IpVersion(12, 0, 0)
_MMHUB_4_1_0 = IpVersion(4, 1, 0)
_MP0_14_0_2 = IpVersion(14, 0, 2)
_MP1_14_0_2 = IpVersion(14, 0, 2)
_NBIF_6_3_1 = IpVersion(6, 3, 1)
_HDP_7_0_0 = IpVersion(7, 0, 0)
_OSSSYS_7_0_0 = IpVersion(7, 0, 0)
_SDMA_7_0_0 = IpVersion(7, 0, 0)

_AM_BOOT_VERSION = 0xA000000D
_U32_MASK = 0xFFFFFFFF

# Boot VRAM layout inside [0x0, 0x300000) (below SCRATCH_PHYSICAL_BASE = 3 MiB).
_ROOT_PT_PADDR = 0x0000
_MEMSCRATCH_PADDR = 0x1000
_DUMMY_PAGE_PADDR = 0x2000
_MSG1_PDB1_PADDR = 0x3000
_MSG1_PDB0_PADDR = 0x4000
_MSG1_PTB_PADDR = 0x5000
_PSP_RING_PADDR = 0x10000
_PSP_RING_SIZE = 0x10000
_PSP_CMD_PADDR = 0x20000
_PSP_FENCE_PADDR = 0x21000
_SMU_TABLE_PADDR = AMD_SMU_BOOT_TABLE_PHYSICAL_ADDRESS
_IH0_RING_PADDR = 0x40000
_IH0_WPTR_PADDR = 0x80000
_IH1_RING_PADDR = 0x81000
_IH1_WPTR_PADDR = 0xC1000
_IH_RING_SIZE = 256 << 10

# ASM24 controller SRAM mapped as uncached system memory at VIRTUAL_ADDRESS_BASE.
_ASM24_SRAM_DMA_BASE = ASM24_SRAM_DMA_BASE
_ASM24_SRAM_SIZE = ASM24_SRAM_SIZE
_MSG1_VA = VIRTUAL_ADDRESS_BASE

# NBIF 6.3.1 registers
_BIF_RSMU_INDEX_SEG = 1
_BIF_RSMU_INDEX_OFF = 0
_BIF_RSMU_DATA_OFF = 1
_RCC_DEV0_EPF2_STRAP2_SEG = 5
_RCC_DEV0_EPF2_STRAP2_OFF = 53506
_RCC_DEV0_EPF0_DOORBELL_APER_EN_SEG = 2
_RCC_DEV0_EPF0_DOORBELL_APER_EN_OFF = 192
_HDP_REMAP_SEG = 2
_HDP_REMAP_OFF = 301
_DOORBELL_ENTRY_0_OFF = 459
_DOORBELL_ENTRY_2_OFF = 461
_DOORBELL_ENTRY_3_OFF = 462
_DOORBELL_ENTRY_0_VAL = 0x30000007
_DOORBELL_ENTRY_2_VAL = 0x3009001D
_DOORBELL_ENTRY_3_VAL = 0x3000000D

# HDP 7.0.0 registers
_HDP_MEM_POWER_CTRL_OFF = 212

# MMHUB 4.1.0 & GC 12.0.0 hub offsets (segment 0)
_MM_HUB_OFFSETS = (
    1368,  # AGP_BASE
    1367,  # AGP_BOT
    1366,  # AGP_TOP
    1369,  # SYSTEM_APERTURE_LOW
    1370,  # SYSTEM_APERTURE_HIGH
    1224,  # SYSTEM_APERTURE_DEFAULT_ADDR_LSB
    1268,  # PF_DEFAULT_ADDR_LO32
    1261,  # PF_CNTL2
    1371,  # L1_TLB_CNTL
    1252,  # L2_CNTL
    1253,  # L2_CNTL2
    1254,  # L2_CNTL3
    1277,  # L2_CNTL4
    1283,  # L2_CNTL5
    1519,  # CONTEXT0_START
    1551,  # CONTEXT0_END
    1487,  # CONTEXT0_BASE
    1380,  # CONTEXT0_CNTL
    1271,  # ID_APERTURE_LOW
    1273,  # ID_APERTURE_HIGH
    1275,  # ID_PHYS_OFFSET
    1451,  # ENG0_ADDR_RANGE
)
_GC_HUB_OFFSETS = (
    5656,  # AGP_BASE
    5655,  # AGP_BOT
    5654,  # AGP_TOP
    5657,  # SYSTEM_APERTURE_LOW
    5658,  # SYSTEM_APERTURE_HIGH
    5544,  # SYSTEM_APERTURE_DEFAULT_ADDR_LSB
    5588,  # PF_DEFAULT_ADDR_LO32
    5581,  # PF_CNTL2
    5659,  # L1_TLB_CNTL
    5572,  # L2_CNTL
    5573,  # L2_CNTL2
    5574,  # L2_CNTL3
    5597,  # L2_CNTL4
    5603,  # L2_CNTL5
    5807,  # CONTEXT0_START
    5839,  # CONTEXT0_END
    5775,  # CONTEXT0_BASE
    5668,  # CONTEXT0_CNTL
    5591,  # ID_APERTURE_LOW
    5593,  # ID_APERTURE_HIGH
    5595,  # ID_PHYS_OFFSET
    5739,  # ENG0_ADDR_RANGE
)
_MM_FB_BASE_OFF = 1364
_MM_FB_TOP_OFF = 1365
_FB_LOCATION_MASK = 0xFFFFFF
_VM_START_PFN = 0x200000000
_VM_END_PFN = 0x7FFFFFFFF
_AGP_DISABLED_BOT = 0xFFFFFFFFFFFF >> 24
_ID_APERTURE_DISABLED_LOW = 0xFFFFFFFFF
_ENG_ADDR_RANGE = 0x1FFFFFFFFF
_ENG_COUNT = 18
_PF_CNTL2_RETRY = 1 << 18
_L1_MASK = 0x1879
_L1_VAL = 0x1859
_L2_MASK = 0x03FC0903
_L2_VAL = 0x00080801
_L2_INV_ALL = 0x3
_L2_CNTL3_VAL = 0x80130009
_L2_CNTL4_VAL = 0x1
_L2_CNTL5_VAL = 0x3FE0
_VMID0_CNTL_VAL = 0x01FFFC07

# OSSSYS 7.0.0 (IH) registers (segment 0)
_IH_RB_CNTL = 128
_IH_RB_RPTR = 129
_IH_RB_WPTR = 130
_IH_RB_BASE = 131
_IH_RB_BASE_HI = 132
_IH_RB_WPTR_ADDR_HI = 133
_IH_RB_WPTR_ADDR_LO = 134
_IH_DOORBELL_RPTR = 135
_IH_RB_CNTL_R1 = 140
_IH_RB_RPTR_R1 = 141
_IH_RB_WPTR_R1 = 142
_IH_RB_BASE_R1 = 143
_IH_RB_BASE_HI_R1 = 144
_IH_DOORBELL_RPTR_R1 = 147
_IH_STORM_CLIENT_LIST_CNTL = 170
_IH_INT_FLOOD_CNTL = 213
_IH_MSI_STORM_CTRL = 241

# MP0 14.0.2 (PSP) registers (segment 0)
_MPASP_C2PMSG_35 = 99
_MPASP_C2PMSG_36 = 100
_MPASP_C2PMSG_64 = 128
_MPASP_C2PMSG_67 = 131
_MPASP_C2PMSG_69 = 133
_MPASP_C2PMSG_70 = 134
_MPASP_C2PMSG_71 = 135
_MPASP_C2PMSG_81 = 145
_PSP_READY_BIT = 0x80000000
_PSP_RING_DESTROY = 0x30000
_PSP_RING_TYPE_KM = 2 << 16


class _PspCommand(IntEnum):
    LOAD_IP_FW = 0x6
    LOAD_TOC = 0x20
    AUTOLOAD_RLC = 0x21


_PSP_FW_TOC = 0x4
_PSP_BL_LOAD_SOSDRV = 0x20000
_PSP_SOS_LOAD_ORDER = (
    (0x3, 0x80000),  # KDB
    (0x5, 0x10000000),  # SPL
    (0x2, 0x10000),  # SYS_DRV
    (0x7, 0xB0000),  # SOC_DRV
    (0x8, 0xD0000),  # INTF_DRV
    (0x9, 0xC0000),  # DBG_DRV
    (0xA, 0xE0000),  # RAS_DRV
    (0x1, _PSP_BL_LOAD_SOSDRV),  # SOS
)


class _GfxFwType(IntEnum):
    RLC_G = 0x8
    SMU = 0x12
    RLC_IRAM = 0x1A
    RLC_DRAM_BOOT = 0x30
    IMU_I = 0x44
    IMU_D = 0x45
    SDMA_TH0 = 0x47
    SDMA_TH1 = 0x48
    RS64_PFP = 0x57
    RS64_ME = 0x58
    RS64_MEC = 0x59
    RS64_PFP_STACK = 0x5A
    RS64_ME_STACK = 0x5C
    RS64_MEC_STACK = 0x5E


# MP1 14.0.2 (SMU) registers (segment 1)
_MP1_MSG = 130
_MP1_PARAM = 146
_MP1_RESP = 154
_SMU_MSG_ENABLE_ALL = 0x06
_SMU_MSG_SET_DRAM_HI = 0x0E
_SMU_MSG_SET_DRAM_LO = 0x0F


class _RegAddr(NamedTuple):
    segment: int
    offset: int


# GC 12.0.0 registers
_GRBM_GFX_CNTL = _RegAddr(1, 2304)
_GRBM_CNTL = _RegAddr(0, 3488)
_CP_STAT = _RegAddr(0, 3904)
_CP_ME_CNTL = _RegAddr(1, 2051)
_CP_PFP_PC_LO = _RegAddr(0, 7748)
_CP_PFP_PC_HI = _RegAddr(0, 7769)
_CP_ME_PC_LO = _RegAddr(0, 7749)
_CP_ME_PC_HI = _RegAddr(0, 7801)
_CP_MEC_PC_LO = _RegAddr(1, 10496)
_CP_MEC_PC_HI = _RegAddr(1, 10552)
_CP_MEC_CNTL = _RegAddr(1, 10500)
_TCP_CNTL = _RegAddr(1, 6562)
_RLC_CNTL = _RegAddr(1, 19456)
_RLC_SRM_CNTL = _RegAddr(1, 19584)
_RLC_SPM_MC_CNTL = _RegAddr(1, 2434)
_RLC_BOOTLOAD_STATUS = _RegAddr(1, 20092)
_SH_MEM_BASES = _RegAddr(1, 2531)
_SH_MEM_CONFIG = _RegAddr(1, 2532)
_CP_MEC_DB_LOWER = _RegAddr(0, 7676)
_CP_MEC_DB_UPPER = _RegAddr(0, 7677)
_RLC_SAFE_MODE = _RegAddr(1, 2432)
_RLC_CGCG_CGLS_CTRL = _RegAddr(1, 19529)
_CP_RB_WPTR_POLL_CNTL = _RegAddr(0, 3938)
_CP_INT_CNTL = _RegAddr(0, 7657)
_SDMA0_RLC_CGCG_CTRL = _RegAddr(0, 85)
_SDMA1_RLC_CGCG_CTRL = _RegAddr(0, 1621)
_RLC_CGTT_MGCG_OVERRIDE = _RegAddr(1, 19528)
_SCRATCH_REG5 = _RegAddr(1, 8261)
_SCRATCH_REG6 = _RegAddr(1, 8262)
_SCRATCH_REG7 = _RegAddr(1, 8263)

# SDMA 7.0.0 registers (using GC/SDMA0 bases)
_SDMA0_CNTL = _RegAddr(0, 13)
_SDMA0_WATCHDOG_CNTL = _RegAddr(0, 43)
_SDMA0_UTCL1_CNTL = _RegAddr(0, 53)
_SDMA0_UTCL1_PAGE = _RegAddr(0, 56)
_SDMA0_MCU_CNTL = _RegAddr(1, 22670)


class AmdBootError(ChestnutError):
    pass


class AmdBootStateError(AmdBootError):
    pass


class AmdBootTimeoutError(AmdBootError, TimeoutError):
    pass


@dataclass(frozen=True, slots=True)
class AmdBootResult:
    root_physical_address: int
    tmr_size: int
    mc_base: int


@dataclass(frozen=True, slots=True)
class _BootFirmwareSet:
    psp_sos: PspSosFirmware
    smu: SmuFirmware
    sdma: SdmaFirmware
    pfp: FirmwareImage
    me: FirmwareImage
    mec: FirmwareImage
    imu: FirmwareImage
    rlc: FirmwareImage


@dataclass(frozen=True, slots=True)
class _BootIps:
    gc: IpInstance
    mmhub: IpInstance
    nbif: IpInstance
    hdp: IpInstance
    osssys: IpInstance
    mp0: IpInstance
    mp1: IpInstance
    sdma0: IpInstance


def _require_ip(discovery: AmdDiscovery, hw_id: int, expected: IpVersion, name: str) -> IpInstance:
    ip = discovery.require(hw_id)
    if ip.version != expected:
        msg = (
            f"AMD cold boot requires {name} "
            f"{expected.major}.{expected.minor}.{expected.revision}, "
            f"got {ip.version.major}.{ip.version.minor}.{ip.version.revision}"
        )
        raise AmdBootStateError(msg)
    return ip


def _validated_ips(discovery: AmdDiscovery) -> _BootIps:
    if discovery.arch != "gfx1200":
        msg = f"AMD cold boot requires gfx1200, got {discovery.arch or 'unknown'}"
        raise AmdBootStateError(msg)
    return _BootIps(
        gc=_require_ip(discovery, GC_HW_ID, _GFX1200, "GC"),
        mmhub=_require_ip(discovery, MMHUB_HW_ID, _MMHUB_4_1_0, "MMHUB"),
        nbif=_require_ip(discovery, NBIF_HW_ID, _NBIF_6_3_1, "NBIF"),
        hdp=_require_ip(discovery, HDP_HW_ID, _HDP_7_0_0, "HDP"),
        osssys=_require_ip(discovery, OSSSYS_HW_ID, _OSSSYS_7_0_0, "OSSSYS"),
        mp0=_require_ip(discovery, MP0_HW_ID, _MP0_14_0_2, "MP0"),
        mp1=_require_ip(discovery, MP1_HW_ID, _MP1_14_0_2, "MP1"),
        sdma0=_require_ip(discovery, SDMA0_HW_ID, _SDMA_7_0_0, "SDMA0"),
    )


def _load_boot_firmware(*, cache_dir: "str | Path | None" = None) -> _BootFirmwareSet:
    psp_blob = load_cached_firmware_bytes(
        GFX1200_BOOT_FIRMWARE_CATALOG[BootFirmwareKind.PSP_SOS], cache_dir=cache_dir
    )
    smu_blob = load_cached_firmware_bytes(
        GFX1200_BOOT_FIRMWARE_CATALOG[BootFirmwareKind.SMU], cache_dir=cache_dir
    )
    sdma_blob = load_cached_firmware_bytes(
        GFX1200_BOOT_FIRMWARE_CATALOG[BootFirmwareKind.SDMA], cache_dir=cache_dir
    )
    gc_images = {
        kind: parse_firmware(
            kind,
            load_cached_firmware_bytes(GFX1200_FIRMWARE_CATALOG.require(kind), cache_dir=cache_dir),
        )
        for kind in FirmwareKind
    }
    return _BootFirmwareSet(
        psp_sos=parse_psp_sos_firmware(psp_blob),
        smu=parse_smu_firmware(smu_blob),
        sdma=parse_sdma_firmware(sdma_blob),
        pfp=gc_images[FirmwareKind.PFP],
        me=gc_images[FirmwareKind.ME],
        mec=gc_images[FirmwareKind.MEC],
        imu=gc_images[FirmwareKind.IMU],
        rlc=gc_images[FirmwareKind.RLC],
    )


class _RegIO:
    def __init__(self, mmio: MmioRegion, nbif: IpInstance) -> None:
        self.mmio = mmio
        self._bar5_dwords = mmio.bar.size // 4
        self._rsmu_index_byte = (nbif.bases[_BIF_RSMU_INDEX_SEG] + _BIF_RSMU_INDEX_OFF) * 4
        self._rsmu_data_byte = (nbif.bases[_BIF_RSMU_INDEX_SEG] + _BIF_RSMU_DATA_OFF) * 4
        self._hdp_remap_byte = (nbif.bases[_HDP_REMAP_SEG] + _HDP_REMAP_OFF) * 4

    def _dword_addr(self, ip: IpInstance, seg: int, off: int) -> int:
        return ip.bases[seg] + off

    def rreg(self, ip: IpInstance, seg: int, off: int) -> int:
        dword = self._dword_addr(ip, seg, off)
        if dword >= self._bar5_dwords:
            self.mmio.write_u32(self._rsmu_index_byte, dword * 4)
            return self.mmio.read_u32(self._rsmu_data_byte)
        return self.mmio.read_u32(dword * 4)

    def wreg(self, ip: IpInstance, seg: int, off: int, value: int) -> None:
        dword = self._dword_addr(ip, seg, off)
        if dword >= self._bar5_dwords:
            self.mmio.write_u32(self._rsmu_index_byte, dword * 4)
            self.mmio.write_u32(self._rsmu_data_byte, value & _U32_MASK)
            return
        self.mmio.write_u32(dword * 4, value & _U32_MASK)

    def update(self, ip: IpInstance, seg: int, off: int, *, clear: int, set_bits: int) -> None:
        current = self.rreg(ip, seg, off)
        self.wreg(ip, seg, off, (current & ~clear) | set_bits)

    def wpair(self, ip: IpInstance, seg: int, lo_off: int, value: int) -> None:
        self.wreg(ip, seg, lo_off, value & _U32_MASK)
        self.wreg(ip, seg, lo_off + 1, (value >> 32) & _U32_MASK)

    def flush_hdp(self) -> None:
        remap = self.mmio.read_u32(self._hdp_remap_byte)
        if remap in (0, 0xFFFFFFFF):
            msg = f"AMD HDP remap returned invalid flush address 0x{remap:08X}"
            raise AmdBootStateError(msg)
        self.mmio.write_u32(remap & ~0x3, 0)


def _poll(
    predicate: "Callable[[], bool]",
    *,
    timeout: float,
    label: str,
) -> None:
    deadline = time.monotonic() + timeout
    while True:
        if predicate():
            return
        if time.monotonic() >= deadline:
            msg = f"AMD cold boot timed out waiting for {label} after {timeout:.2f}s"
            raise AmdBootTimeoutError(msg)
        time.sleep(0.001)


def _init_boot_page_tables(session: "PciTransport", bars: "tuple[PciBarInfo, ...]") -> None:
    vram = get_mmio_region(session, bars, 0)
    zero_page = b"\x00" * PAGE_TABLE_SIZE
    for paddr in (
        _ROOT_PT_PADDR,
        _MSG1_PDB1_PADDR,
        _MSG1_PDB0_PADDR,
        _MSG1_PTB_PADDR,
        _PSP_FENCE_PADDR,
    ):
        vram.write(paddr, zero_page)

    memory = get_bar0_page_table_memory(session, bars)
    memory.write_entry(_ROOT_PT_PADDR, 0, encode_table_entry(_MSG1_PDB1_PADDR))
    memory.write_entry(_MSG1_PDB1_PADDR, 0, encode_table_entry(_MSG1_PDB0_PADDR))
    memory.write_entry(_MSG1_PDB0_PADDR, 0, encode_table_entry(_MSG1_PTB_PADDR))

    page_count = _ASM24_SRAM_SIZE // PAGE_TABLE_SIZE
    ptb_entries = [
        encode_leaf_entry(
            _ASM24_SRAM_DMA_BASE + idx * PAGE_TABLE_SIZE,
            VmLevel.PTB,
            address_space=AddressSpace.SYS,
            uncached=True,
        )
        for idx in range(page_count)
    ]
    vram.write(_MSG1_PTB_PADDR, struct.pack(f"<{page_count}Q", *ptb_entries))


def _init_hub(
    io: _RegIO, ip: IpInstance, offsets: tuple[int, ...], fb_base: int, fb_end: int
) -> None:
    (
        agp_base,
        agp_bot,
        agp_top,
        sys_lo,
        sys_hi,
        sys_def,
        pf_def,
        pf_cntl2,
        l1_cntl,
        l2_cntl,
        l2_cntl2,
        l2_cntl3,
        l2_cntl4,
        l2_cntl5,
        ctx_start,
        ctx_end,
        ctx_base,
        ctx_cntl,
        id_lo,
        id_hi,
        id_off,
        eng0_range,
    ) = offsets
    io.wreg(ip, 0, agp_base, 0)
    io.wreg(ip, 0, agp_bot, _AGP_DISABLED_BOT)
    io.wreg(ip, 0, agp_top, 0)
    io.wreg(ip, 0, sys_lo, fb_base >> 18)
    io.wreg(ip, 0, sys_hi, fb_end >> 18)
    io.wpair(ip, 0, sys_def, _MEMSCRATCH_PADDR >> 12)
    io.wpair(ip, 0, pf_def, _DUMMY_PAGE_PADDR >> 12)
    io.update(ip, 0, pf_cntl2, clear=0, set_bits=_PF_CNTL2_RETRY)
    io.update(ip, 0, l1_cntl, clear=_L1_MASK, set_bits=_L1_VAL)
    io.update(ip, 0, l2_cntl, clear=_L2_MASK, set_bits=_L2_VAL)
    io.update(ip, 0, l2_cntl2, clear=0, set_bits=_L2_INV_ALL)
    io.wreg(ip, 0, l2_cntl3, _L2_CNTL3_VAL)
    io.wreg(ip, 0, l2_cntl4, _L2_CNTL4_VAL)
    io.wreg(ip, 0, l2_cntl5, _L2_CNTL5_VAL)
    io.wpair(ip, 0, ctx_start, _VM_START_PFN)
    io.wpair(ip, 0, ctx_end, _VM_END_PFN)
    io.wpair(ip, 0, ctx_base, _ROOT_PT_PADDR | 1)
    io.wreg(ip, 0, ctx_cntl, _VMID0_CNTL_VAL)
    io.wpair(ip, 0, id_lo, _ID_APERTURE_DISABLED_LOW)
    io.wpair(ip, 0, id_hi, 0)
    io.wpair(ip, 0, id_off, 0)
    for eng in range(_ENG_COUNT):
        io.wpair(ip, 0, eng0_range + eng * 2, _ENG_ADDR_RANGE)


def _init_ih(io: _RegIO, osssys: IpInstance, mc_base: int) -> None:
    # Ring 0
    ring0_mc = (mc_base + _IH0_RING_PADDR) >> 8
    io.wreg(osssys, 0, _IH_RB_BASE, ring0_mc & _U32_MASK)
    io.wreg(osssys, 0, _IH_RB_BASE_HI, ring0_mc >> 32)
    io.wreg(osssys, 0, _IH_RB_CNTL, 0xC0310020)
    wptr0_mc = mc_base + _IH0_WPTR_PADDR
    io.wreg(osssys, 0, _IH_RB_WPTR_ADDR_LO, wptr0_mc & _U32_MASK)
    io.wreg(osssys, 0, _IH_RB_WPTR_ADDR_HI, wptr0_mc >> 32)
    io.wreg(osssys, 0, _IH_RB_WPTR, 0)
    io.wreg(osssys, 0, _IH_RB_RPTR, 0)
    io.wreg(osssys, 0, _IH_DOORBELL_RPTR, 0)
    # Ring 1
    ring1_mc = (mc_base + _IH1_RING_PADDR) >> 8
    io.wreg(osssys, 0, _IH_RB_BASE_R1, ring1_mc & _U32_MASK)
    io.wreg(osssys, 0, _IH_RB_BASE_HI_R1, ring1_mc >> 32)
    io.wreg(osssys, 0, _IH_RB_CNTL_R1, 0xC0100220)
    io.wreg(osssys, 0, _IH_RB_WPTR_R1, 0)
    io.wreg(osssys, 0, _IH_RB_RPTR_R1, 0)
    io.wreg(osssys, 0, _IH_DOORBELL_RPTR_R1, 0)
    # Storm control & enable
    io.update(osssys, 0, _IH_STORM_CLIENT_LIST_CNTL, clear=0, set_bits=0x40000)
    io.update(osssys, 0, _IH_INT_FLOOD_CNTL, clear=0, set_bits=0x8)
    io.update(osssys, 0, _IH_MSI_STORM_CTRL, clear=0xFFF, set_bits=0x3)
    io.update(osssys, 0, _IH_RB_CNTL, clear=0, set_bits=0x20001)
    io.update(osssys, 0, _IH_RB_CNTL_R1, clear=0, set_bits=0x1)


def _prep_msg1(session: "PciTransport", io: _RegIO, payload: bytes) -> None:
    if not isinstance(session, BridgeDmaScratch):
        msg = "AMD cold boot PSP staging requires a BridgeDmaScratch transport"
        raise AmdBootStateError(msg)
    padded_len = (len(payload) + 4 + 15) & ~15
    if padded_len > _ASM24_SRAM_SIZE:
        msg = f"PSP msg1 payload ({padded_len} bytes) exceeds {_ASM24_SRAM_SIZE}-byte SRAM"
        raise AmdBootStateError(msg)
    session.sram_write(payload.ljust(padded_len, b"\x00"))
    io.flush_hdp()


def _psp_submit(  # noqa: PLR0913
    vram: MmioRegion,
    io: _RegIO,
    mp0: IpInstance,
    mc_base: int,
    cmd_bytes: bytes,
    *,
    timeout: float,
    label: str,
) -> bytes:
    prev_wptr = io.rreg(mp0, 0, _MPASP_C2PMSG_67)
    fence_value = prev_wptr + 1
    cmd_mc = mc_base + _PSP_CMD_PADDR
    fence_mc = mc_base + _PSP_FENCE_PADDR
    frame = struct.pack(
        "<IIIIIIIIBB2s28s",
        cmd_mc & _U32_MASK,
        cmd_mc >> 32,
        0,
        fence_mc & _U32_MASK,
        fence_mc >> 32,
        fence_value,
        0,
        0,
        0,
        0,
        b"\x00" * 2,
        b"\x00" * 28,
    )
    vram.write(_PSP_CMD_PADDR, cmd_bytes)
    vram.write(_PSP_RING_PADDR + prev_wptr * 4, frame)
    io.flush_hdp()
    io.wreg(mp0, 0, _MPASP_C2PMSG_67, prev_wptr + len(frame) // 4)
    _poll(
        lambda: vram.read_u32(_PSP_FENCE_PADDR) == fence_value,
        timeout=timeout,
        label=f"PSP {label}",
    )
    response = vram.read(_PSP_CMD_PADDR, 1024)
    (status,) = struct.unpack_from("<I", response, 864)
    if status != 0:
        (cmd_id,) = struct.unpack_from("<I", response, 8)
        msg = f"PSP command {label} (id=0x{cmd_id:X}) failed with status 0x{status:X}"
        raise AmdBootError(msg)
    return response


def _psp_cmd_load_toc(toc_size: int) -> bytes:
    buf = bytearray(1024)
    struct.pack_into("<I", buf, 8, _PspCommand.LOAD_TOC)
    struct.pack_into("<III", buf, 28, _MSG1_VA & _U32_MASK, _MSG1_VA >> 32, toc_size)
    return bytes(buf)


def _psp_cmd_load_ip_fw(fw_type: _GfxFwType, fw_size: int) -> bytes:
    buf = bytearray(1024)
    struct.pack_into("<I", buf, 8, _PspCommand.LOAD_IP_FW)
    struct.pack_into("<IIII", buf, 28, _MSG1_VA & _U32_MASK, _MSG1_VA >> 32, fw_size, fw_type)
    return bytes(buf)


def _psp_cmd_autoload_rlc() -> bytes:
    buf = bytearray(1024)
    struct.pack_into("<I", buf, 8, _PspCommand.AUTOLOAD_RLC)
    return bytes(buf)


def _load_psp_sos(
    session: "PciTransport",
    io: _RegIO,
    mp0: IpInstance,
    psp_sos: PspSosFirmware,
    *,
    timeout: float,
) -> None:
    if io.rreg(mp0, 0, _MPASP_C2PMSG_81) != 0:
        return
    for fw_type, comp_id in _PSP_SOS_LOAD_ORDER:
        blob = psp_sos.get(fw_type)
        if blob is None:
            continue
        _poll(
            lambda: bool(io.rreg(mp0, 0, _MPASP_C2PMSG_35) & _PSP_READY_BIT),
            timeout=timeout,
            label=f"PSP bootloader ready before comp 0x{fw_type:X}",
        )
        _prep_msg1(session, io, blob)
        io.wreg(mp0, 0, _MPASP_C2PMSG_36, _MSG1_VA >> 20)
        io.wreg(mp0, 0, _MPASP_C2PMSG_35, comp_id)
        if comp_id != _PSP_BL_LOAD_SOSDRV:
            _poll(
                lambda: bool(io.rreg(mp0, 0, _MPASP_C2PMSG_35) & _PSP_READY_BIT),
                timeout=timeout,
                label=f"PSP bootloader ack for comp 0x{fw_type:X}",
            )
    _poll(
        lambda: io.rreg(mp0, 0, _MPASP_C2PMSG_81) != 0,
        timeout=timeout,
        label="PSP sOS alive",
    )


def _create_psp_ring(io: _RegIO, mp0: IpInstance, mc_base: int, *, timeout: float) -> None:
    if io.rreg(mp0, 0, _MPASP_C2PMSG_71) != 0:
        io.wreg(mp0, 0, _MPASP_C2PMSG_64, _PSP_RING_DESTROY)
        time.sleep(0.02)
    _poll(
        lambda: bool(io.rreg(mp0, 0, _MPASP_C2PMSG_64) & _PSP_READY_BIT),
        timeout=timeout,
        label="PSP sOS ring ready",
    )
    ring_mc = mc_base + _PSP_RING_PADDR
    io.wreg(mp0, 0, _MPASP_C2PMSG_69, ring_mc & _U32_MASK)
    io.wreg(mp0, 0, _MPASP_C2PMSG_70, ring_mc >> 32)
    io.wreg(mp0, 0, _MPASP_C2PMSG_71, _PSP_RING_SIZE)
    io.wreg(mp0, 0, _MPASP_C2PMSG_64, _PSP_RING_TYPE_KM)
    time.sleep(0.02)
    _poll(
        lambda: (io.rreg(mp0, 0, _MPASP_C2PMSG_64) & 0x8000FFFF) == _PSP_READY_BIT,
        timeout=timeout,
        label="PSP KM ring creation",
    )


def _init_psp(  # noqa: PLR0913
    session: "PciTransport",
    vram: MmioRegion,
    io: _RegIO,
    mp0: IpInstance,
    *,
    mc_base: int,
    firmware: _BootFirmwareSet,
    timeout: float,
) -> int:
    _load_psp_sos(session, io, mp0, firmware.psp_sos, timeout=timeout)
    _create_psp_ring(io, mp0, mc_base, timeout=timeout)

    tmr_size = 0
    toc = firmware.psp_sos.get(_PSP_FW_TOC)
    if toc is not None:
        _prep_msg1(session, io, toc)
        resp = _psp_submit(
            vram, io, mp0, mc_base, _psp_cmd_load_toc(len(toc)), timeout=timeout, label="LOAD_TOC"
        )
        tmr_size = int(struct.unpack_from("<I", resp, 864 + 16)[0])

    def load_ip(fw_type: _GfxFwType, data: bytes, name: str) -> None:
        _prep_msg1(session, io, data)
        _psp_submit(
            vram,
            io,
            mp0,
            mc_base,
            _psp_cmd_load_ip_fw(fw_type, len(data)),
            timeout=timeout,
            label=f"LOAD_IP_FW({name})",
        )

    load_ip(_GfxFwType.SMU, firmware.smu.payload, "SMU")
    if firmware.sdma.th1 is not None:
        load_ip(_GfxFwType.SDMA_TH1, firmware.sdma.th1, "SDMA_TH1")
    load_ip(_GfxFwType.SDMA_TH0, firmware.sdma.th0, "SDMA_TH0")

    for name, img, code_type, stack_type in (
        ("PFP", firmware.pfp, _GfxFwType.RS64_PFP, _GfxFwType.RS64_PFP_STACK),
        ("ME", firmware.me, _GfxFwType.RS64_ME, _GfxFwType.RS64_ME_STACK),
        ("MEC", firmware.mec, _GfxFwType.RS64_MEC, _GfxFwType.RS64_MEC_STACK),
    ):
        load_ip(code_type, img.text.data, f"{name}_TEXT")
        if img.data is not None:
            load_ip(stack_type, img.data.data, f"{name}_STACK")

    load_ip(_GfxFwType.IMU_I, firmware.imu.text.data, "IMU_I")
    if firmware.imu.data is not None:
        load_ip(_GfxFwType.IMU_D, firmware.imu.data.data, "IMU_D")

    rlc_iram = firmware.rlc.segment(FirmwareSegmentRole.IRAM).data
    rlc_dram = firmware.rlc.segment(FirmwareSegmentRole.DRAM).data
    load_ip(_GfxFwType.RLC_IRAM, rlc_iram, "RLC_IRAM")
    load_ip(_GfxFwType.RLC_DRAM_BOOT, rlc_dram, "RLC_DRAM")
    load_ip(_GfxFwType.RLC_G, firmware.rlc.text.data, "RLC_G")

    _psp_submit(
        vram, io, mp0, mc_base, _psp_cmd_autoload_rlc(), timeout=timeout, label="AUTOLOAD_RLC"
    )
    return tmr_size


def _smu_send(io: _RegIO, mp1: IpInstance, msg: int, param: int, *, timeout: float) -> None:
    io.wreg(mp1, 1, _MP1_RESP, 0)
    io.wreg(mp1, 1, _MP1_PARAM, param)
    io.wreg(mp1, 1, _MP1_MSG, msg)
    _poll(lambda: io.rreg(mp1, 1, _MP1_RESP) == 1, timeout=timeout, label=f"SMU msg 0x{msg:X}")


def _init_smu(io: _RegIO, mp1: IpInstance, mc_base: int, *, timeout: float) -> None:
    table_mc = mc_base + _SMU_TABLE_PADDR
    _smu_send(io, mp1, _SMU_MSG_SET_DRAM_HI, table_mc >> 32, timeout=timeout)
    _smu_send(io, mp1, _SMU_MSG_SET_DRAM_LO, table_mc & _U32_MASK, timeout=timeout)
    _smu_send(io, mp1, _SMU_MSG_ENABLE_ALL, 0, timeout=timeout)


def _reset_engine(  # noqa: PLR0913
    io: _RegIO,
    gc: IpInstance,
    *,
    entry: int,
    selection: int,
    pc_lo: _RegAddr,
    pc_hi: _RegAddr,
    cntl: _RegAddr,
    reset_bit: int,
) -> None:
    entry_dword = entry >> 2
    io.wreg(gc, *_GRBM_GFX_CNTL, selection)
    io.wreg(gc, *pc_lo, entry_dword & _U32_MASK)
    io.wreg(gc, *pc_hi, entry_dword >> 32)
    io.wreg(gc, *_GRBM_GFX_CNTL, 0)
    io.update(gc, *cntl, clear=0, set_bits=reset_bit)
    io.update(gc, *cntl, clear=reset_bit, set_bits=0)


def _init_gfx_and_sdma(  # noqa: PLR0913
    io: _RegIO,
    ips: _BootIps,
    firmware: _BootFirmwareSet,
    fb_base: int,
    fb_end: int,
    *,
    timeout: float,
) -> None:
    gc = ips.gc
    _poll(
        lambda: (
            (io.rreg(gc, *_CP_STAT) == 0) or bool(io.rreg(gc, *_RLC_BOOTLOAD_STATUS) & (1 << 31))
        ),
        timeout=timeout,
        label="RLC autoload completion",
    )
    _init_hub(io, gc, _GC_HUB_OFFSETS, fb_base, fb_end)

    for img, sel, pc_lo, pc_hi, cntl, reset_bit in (
        (firmware.pfp, 0, _CP_PFP_PC_LO, _CP_PFP_PC_HI, _CP_ME_CNTL, 1 << 18),
        (firmware.me, 0, _CP_ME_PC_LO, _CP_ME_PC_HI, _CP_ME_CNTL, 1 << 20),
        (firmware.mec, 1 << 2, _CP_MEC_PC_LO, _CP_MEC_PC_HI, _CP_MEC_CNTL, 1 << 16),
    ):
        if img.entry_address is None:
            msg = f"Missing firmware entry address for {img.kind.value}"
            raise AmdBootStateError(msg)
        _reset_engine(
            io,
            gc,
            entry=img.entry_address,
            selection=sel,
            pc_lo=pc_lo,
            pc_hi=pc_hi,
            cntl=cntl,
            reset_bit=reset_bit,
        )

    io.update(gc, *_TCP_CNTL, clear=0, set_bits=0x20000000)
    io.wreg(gc, *_RLC_CNTL, 0x1)
    io.update(gc, *_RLC_SRM_CNTL, clear=0, set_bits=0x3)
    io.wreg(gc, *_RLC_SPM_MC_CNTL, 0xF)

    io.wreg(ips.nbif, 2, _DOORBELL_ENTRY_0_OFF, _DOORBELL_ENTRY_0_VAL)
    io.wreg(ips.nbif, 2, _DOORBELL_ENTRY_3_OFF, _DOORBELL_ENTRY_3_VAL)

    io.update(gc, *_GRBM_CNTL, clear=0xFFF, set_bits=0xFF)
    for vmid in range(16):
        io.wreg(gc, *_GRBM_GFX_CNTL, vmid << 4)
        io.wreg(gc, *_SH_MEM_CONFIG, 0xC00C)
        io.wreg(gc, *_SH_MEM_BASES, 0x10002)
    io.wreg(gc, *_GRBM_GFX_CNTL, 0)

    io.wreg(gc, *_CP_MEC_DB_LOWER, 0x0)
    io.wreg(gc, *_CP_MEC_DB_UPPER, 0xF8)

    # Enable MEC pipe 0
    io.update(gc, *_CP_MEC_CNTL, clear=(1 << 16) | (1 << 30), set_bits=1 << 26)
    time.sleep(0.05)

    # SDMA 7.0.0 init
    sdma = ips.sdma0
    io.update(sdma, *_SDMA0_WATCHDOG_CNTL, clear=0xFF, set_bits=0x64)
    io.update(sdma, *_SDMA0_UTCL1_CNTL, clear=0x61F, set_bits=0x609)
    io.update(sdma, *_SDMA0_UTCL1_PAGE, clear=0xF000, set_bits=0xE000)
    io.update(sdma, *_SDMA0_MCU_CNTL, clear=0x3, set_bits=0)
    io.update(sdma, *_SDMA0_CNTL, clear=0, set_bits=0x1)
    io.wreg(ips.nbif, 2, _DOORBELL_ENTRY_2_OFF, _DOORBELL_ENTRY_2_VAL)

    # Clockgating (matches AM_SOC + AM_GFX set_clockgating_state)
    io.update(ips.hdp, 0, _HDP_MEM_POWER_CTRL_OFF, clear=0x5, set_bits=0x5)
    io.wreg(gc, *_RLC_SAFE_MODE, 0x3)
    _poll(
        lambda: (io.rreg(gc, *_RLC_SAFE_MODE) & 1) == 0,
        timeout=timeout,
        label="RLC safe mode enter",
    )
    io.update(gc, *_RLC_CGCG_CGLS_CTRL, clear=0x7FFFFFF, set_bits=0x363F)
    io.wreg(gc, *_CP_RB_WPTR_POLL_CNTL, 0x00900100)
    io.update(gc, *_CP_INT_CNTL, clear=0, set_bits=0x1C0000)
    io.update(gc, *_SDMA0_RLC_CGCG_CTRL, clear=0, set_bits=0x2)
    io.update(gc, *_SDMA1_RLC_CGCG_CTRL, clear=0, set_bits=0x2)
    io.update(gc, *_RLC_CGTT_MGCG_OVERRIDE, clear=0x73E, set_bits=0x400)
    io.wreg(gc, *_RLC_SAFE_MODE, 0x1)


def cold_boot_amd(
    session: "PciTransport",
    discovery: AmdDiscovery,
    *,
    bars: "Iterable[PciBarInfo] | None" = None,
    timeout: float = 10.0,
    cache_dir: "str | Path | None" = None,
) -> AmdBootResult:
    ips = _validated_ips(discovery)
    prepared_bars = setup_pci_bars(session) if bars is None else tuple(bars)
    state = read_amd_state(session, discovery, bars=prepared_bars)
    if state.boot_state is not BootState.UNKNOWN:
        msg = f"AMD cold boot requires clean power-on state (unknown), got {state.boot_state.value}"
        raise AmdBootStateError(msg)
    if state.psp_sos_status != 0:
        msg = (
            f"AMD cold boot refuses a device with live PSP sOS "
            f"(MPASP_SMN_C2PMSG_81=0x{state.psp_sos_status:08X})"
        )
        raise AmdBootStateError(msg)
    if state.gc_protection_fault_status != 0 or state.mm_protection_fault_status != 0:
        msg = "AMD cold boot refuses a device with nonzero protection faults"
        raise AmdBootStateError(msg)
    if not isinstance(session, BridgeDmaScratch):
        msg = "AMD cold boot requires a BridgeDmaScratch transport for PSP SRAM staging"
        raise AmdBootStateError(msg)

    firmware = _load_boot_firmware(cache_dir=cache_dir)

    mmio = get_mmio_region(session, prepared_bars, 5)
    vram = get_mmio_region(session, prepared_bars, 0)
    io = _RegIO(mmio, ips.nbif)

    fb_base = (io.rreg(ips.mmhub, 0, _MM_FB_BASE_OFF) & _FB_LOCATION_MASK) << 24
    fb_end = (io.rreg(ips.mmhub, 0, _MM_FB_TOP_OFF) & _FB_LOCATION_MASK) << 24
    mc_base = read_mc_base(session, discovery, bars=prepared_bars)

    _init_boot_page_tables(session, prepared_bars)

    io.update(
        ips.nbif,
        _RCC_DEV0_EPF2_STRAP2_SEG,
        _RCC_DEV0_EPF2_STRAP2_OFF,
        clear=0x80,
        set_bits=0,
    )
    io.wreg(
        ips.nbif,
        _RCC_DEV0_EPF0_DOORBELL_APER_EN_SEG,
        _RCC_DEV0_EPF0_DOORBELL_APER_EN_OFF,
        0x1,
    )

    _init_hub(io, ips.mmhub, _MM_HUB_OFFSETS, fb_base, fb_end)
    io.flush_hdp()

    _init_ih(io, ips.osssys, mc_base)

    tmr_size = _init_psp(
        session, vram, io, ips.mp0, mc_base=mc_base, firmware=firmware, timeout=timeout
    )

    _init_smu(io, ips.mp1, mc_base, timeout=timeout)

    _init_gfx_and_sdma(io, ips, firmware, fb_base, fb_end, timeout=timeout)

    # SCRATCH_REG6 = 0 marks a clean AM partial boot for downstream readiness gates.
    io.wreg(ips.gc, *_SCRATCH_REG5, tmr_size)
    io.wreg(ips.gc, *_SCRATCH_REG7, _AM_BOOT_VERSION)
    io.wreg(ips.gc, *_SCRATCH_REG6, 0)

    after_state = read_amd_state(session, discovery, bars=prepared_bars)
    if after_state.boot_state is not BootState.AM_PARTIAL_BOOT_CANDIDATE:
        msg = f"AMD cold boot did not reach partial-boot ready state: {after_state.boot_state}"
        raise AmdBootStateError(msg)
    after_gfx = read_amd_gfx(session, discovery, bars=prepared_bars)
    if after_gfx.reset_readiness is not AmdGfxReadiness.READY:
        blockers = ", ".join(b.value for b in after_gfx.reset_blockers)
        msg = f"AMD cold boot finished with engine blockers: {blockers}"
        raise AmdBootStateError(msg)
    read_vmid0_state(session, discovery, bars=prepared_bars)

    return AmdBootResult(
        root_physical_address=_ROOT_PT_PADDR,
        tmr_size=tmr_size,
        mc_base=mc_base,
    )
