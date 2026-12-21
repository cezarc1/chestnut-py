from typing import TYPE_CHECKING

from chestnut_pci.errors import ChestnutError
from chestnut_pci.mmio import MmioRegion, get_mmio_region
from chestnut_pci.pci import setup_pci_bars
from chestnut_runtime.amd_discovery import GC_HW_ID, AmdDiscovery, IpInstance, IpVersion
from chestnut_runtime.amd_gfx import read_amd_gfx
from chestnut_runtime.amd_state import MMHUB_HW_ID, BootState, read_amd_state

if TYPE_CHECKING:
    from collections.abc import Iterable

    from chestnut_pci.pci import PciBarInfo
    from chestnut_pci.usb_session import PciTransport

_GFX1200 = IpVersion(12, 0, 0)
_MMHUB_4_1_0 = IpVersion(4, 1, 0)

_GCMC_VM_SYSTEM_APERTURE_DEFAULT_ADDR_OFFSET = 5544
_GCVM_L2_CNTL_OFFSET = 5572
_GCVM_L2_CNTL2_OFFSET = 5573
_GCVM_L2_CNTL3_OFFSET = 5574
_GCVM_L2_PROTECTION_FAULT_CNTL2_OFFSET = 5581
_GCVM_L2_PROTECTION_FAULT_DEFAULT_ADDR_OFFSET = 5588
_GCVM_L2_CONTEXT1_IDENTITY_APERTURE_LOW_ADDR_OFFSET = 5591
_GCVM_L2_CONTEXT1_IDENTITY_APERTURE_HIGH_ADDR_OFFSET = 5593
_GCVM_L2_CONTEXT_IDENTITY_PHYSICAL_OFFSET_OFFSET = 5595
_GCVM_L2_CNTL4_OFFSET = 5597
_GCVM_L2_CNTL5_OFFSET = 5603
_GCMC_VM_AGP_TOP_OFFSET = 5654
_GCMC_VM_AGP_BOT_OFFSET = 5655
_GCMC_VM_AGP_BASE_OFFSET = 5656
_GCMC_VM_SYSTEM_APERTURE_LOW_ADDR_OFFSET = 5657
_GCMC_VM_SYSTEM_APERTURE_HIGH_ADDR_OFFSET = 5658
_GCMC_VM_MX_L1_TLB_CNTL_OFFSET = 5659
_GCVM_CONTEXT0_CNTL_OFFSET = 5668
_GCVM_INVALIDATE_ENG0_ADDR_RANGE_OFFSET = 5739
_GCVM_CONTEXT0_PAGE_TABLE_BASE_ADDR_OFFSET = 5775
_GCVM_CONTEXT0_PAGE_TABLE_START_ADDR_OFFSET = 5807
_GCVM_CONTEXT0_PAGE_TABLE_END_ADDR_OFFSET = 5839
_MMMC_VM_FB_LOCATION_BASE_OFFSET = 1364
_MMMC_VM_FB_LOCATION_TOP_OFFSET = 1365

_PAGE_SIZE = 0x1000
_PHYSICAL_ADDRESS_LIMIT = 1 << 44
_U32_MASK = 0xFFFFFFFF
_FB_LOCATION_MASK = 0xFFFFFF
_MEMSCRATCH_PHYSICAL_ADDRESS = 0x1000
_DUMMY_PAGE_PHYSICAL_ADDRESS = 0x2000
_VM_START_PFN = 0x200000000
_VM_END_PFN = 0x7FFFFFFFF
_AGP_DISABLED_BOT = 0xFFFFFFFFFFFF >> 24
_IDENTITY_APERTURE_DISABLED_LOW = 0xFFFFFFFFF
_ENG_ADDR_RANGE = 0x1FFFFFFFFF
_ENG_COUNT = 18

_ACTIVE_PAGE_MIGRATION_PTE_READ_RETRY = 1 << 18
_L1_FIELDS_MASK = 0x1879
_L1_SETTINGS = 0x1859
_L2_FIELDS_MASK = 0x03FC0903
_L2_SETTINGS = 0x00080801
_L2_INVALIDATE_ALL = 0x3
_L2_CNTL3_SETTINGS = 0x80130009
_L2_CNTL4_SETTINGS = 0x1
_L2_CNTL5_SETTINGS = 0x3FE0
_VMID0_CNTL_SETTINGS = 0x01FFFC07


class AmdGmcError(ChestnutError):
    pass


class AmdGmcStateError(AmdGmcError):
    pass


def _validated_instances(discovery: AmdDiscovery) -> tuple[IpInstance, IpInstance]:
    if discovery.arch != "gfx1200":
        msg = f"AMD GC-hub initialization requires gfx1200, got {discovery.arch or 'unknown'}"
        raise AmdGmcStateError(msg)
    gc = discovery.require(GC_HW_ID)
    mmhub = discovery.require(MMHUB_HW_ID)
    if gc.version != _GFX1200:
        msg = (
            f"AMD GC version {gc.version.major}.{gc.version.minor}.{gc.version.revision} "
            "does not match required 12.0.0"
        )
        raise AmdGmcStateError(msg)
    if mmhub.version != _MMHUB_4_1_0:
        msg = (
            f"AMD MMHUB version {mmhub.version.major}.{mmhub.version.minor}."
            f"{mmhub.version.revision} does not match required 4.1.0"
        )
        raise AmdGmcStateError(msg)
    if not gc.bases or not mmhub.bases:
        msg = "AMD GC-hub initialization requires discovered GC and MMHUB base segment 0"
        raise AmdGmcStateError(msg)
    return gc, mmhub


def _register_offset(ip: IpInstance, offset: int, name: str) -> int:
    try:
        base = ip.bases[0]
    except IndexError:
        msg = f"AMD {name} requires discovered {ip.hw_id} base segment 0"
        raise AmdGmcStateError(msg) from None
    return (base + offset) * 4


def _write_pair(mmio: MmioRegion, ip: IpInstance, offset: int, name: str, value: int) -> None:
    mmio.write_u32(_register_offset(ip, offset, f"{name}_LO32"), value & _U32_MASK)
    mmio.write_u32(_register_offset(ip, offset + 1, f"{name}_HI32"), value >> 32)


def _update(  # noqa: PLR0913
    mmio: MmioRegion,
    ip: IpInstance,
    offset: int,
    name: str,
    *,
    set_mask: int,
    clear_mask: int,
) -> None:
    register = _register_offset(ip, offset, name)
    value = mmio.read_u32(register)
    mmio.write_u32(register, (value & ~clear_mask) | set_mask)


def _require_idle_partial_boot(
    session: "PciTransport",
    discovery: AmdDiscovery,
    bars: "tuple[PciBarInfo, ...]",
) -> None:
    state = read_amd_state(session, discovery, bars=bars)
    if state.boot_state is not BootState.AM_PARTIAL_BOOT_CANDIDATE:
        msg = (
            f"AMD GC-hub initialization requires an idle partial boot, got {state.boot_state.value}"
        )
        raise AmdGmcStateError(msg)
    if state.cp_status != 0:
        msg = (
            f"AMD GC-hub initialization requires idle CP state, got CP_STAT=0x{state.cp_status:08X}"
        )
        raise AmdGmcStateError(msg)
    gfx = read_amd_gfx(session, discovery, bars=bars)
    if gfx.hqd_active:
        msg = "AMD GC-hub initialization requires no active selected HQD"
        raise AmdGmcStateError(msg)


def _validate_root_physical_address(root_physical_address: int) -> None:
    if root_physical_address % _PAGE_SIZE != 0:
        msg = f"AMD root physical address 0x{root_physical_address:X} must be aligned to 0x1000"
        raise AmdGmcStateError(msg)
    if not 0 <= root_physical_address < _PHYSICAL_ADDRESS_LIMIT:
        msg = f"AMD root physical address 0x{root_physical_address:X} must fit in 44 bits"
        raise AmdGmcStateError(msg)


def read_mc_base(
    session: "PciTransport",
    discovery: AmdDiscovery,
    *,
    bars: "Iterable[PciBarInfo] | None" = None,
) -> int:
    _, mmhub = _validated_instances(discovery)
    prepared_bars = setup_pci_bars(session) if bars is None else tuple(bars)
    mmio = get_mmio_region(session, prepared_bars, 5)
    value = mmio.read_u32(
        _register_offset(mmhub, _MMMC_VM_FB_LOCATION_BASE_OFFSET, "MMMC_VM_FB_LOCATION_BASE")
    )
    return (value & _FB_LOCATION_MASK) << 24


def init_gc_hub(
    session: "PciTransport",
    discovery: AmdDiscovery,
    root_physical_address: int,
    *,
    bars: "Iterable[PciBarInfo] | None" = None,
) -> None:
    gc, mmhub = _validated_instances(discovery)
    _validate_root_physical_address(root_physical_address)
    prepared_bars = setup_pci_bars(session) if bars is None else tuple(bars)
    _require_idle_partial_boot(session, discovery, prepared_bars)
    mmio = get_mmio_region(session, prepared_bars, 5)

    fb_base_register = mmio.read_u32(
        _register_offset(mmhub, _MMMC_VM_FB_LOCATION_BASE_OFFSET, "MMMC_VM_FB_LOCATION_BASE")
    )
    fb_end_register = mmio.read_u32(
        _register_offset(mmhub, _MMMC_VM_FB_LOCATION_TOP_OFFSET, "MMMC_VM_FB_LOCATION_TOP")
    )
    fb_base = (fb_base_register & _FB_LOCATION_MASK) << 24
    fb_end = (fb_end_register & _FB_LOCATION_MASK) << 24

    mmio.write_u32(_register_offset(gc, _GCMC_VM_AGP_BASE_OFFSET, "GCMC_VM_AGP_BASE"), 0)
    mmio.write_u32(
        _register_offset(gc, _GCMC_VM_AGP_BOT_OFFSET, "GCMC_VM_AGP_BOT"), _AGP_DISABLED_BOT
    )
    mmio.write_u32(_register_offset(gc, _GCMC_VM_AGP_TOP_OFFSET, "GCMC_VM_AGP_TOP"), 0)
    mmio.write_u32(
        _register_offset(
            gc, _GCMC_VM_SYSTEM_APERTURE_LOW_ADDR_OFFSET, "GCMC_VM_SYSTEM_APERTURE_LOW_ADDR"
        ),
        fb_base >> 18,
    )
    mmio.write_u32(
        _register_offset(
            gc, _GCMC_VM_SYSTEM_APERTURE_HIGH_ADDR_OFFSET, "GCMC_VM_SYSTEM_APERTURE_HIGH_ADDR"
        ),
        fb_end >> 18,
    )
    _write_pair(
        mmio,
        gc,
        _GCMC_VM_SYSTEM_APERTURE_DEFAULT_ADDR_OFFSET,
        "GCMC_VM_SYSTEM_APERTURE_DEFAULT_ADDR",
        _MEMSCRATCH_PHYSICAL_ADDRESS >> 12,
    )
    _write_pair(
        mmio,
        gc,
        _GCVM_L2_PROTECTION_FAULT_DEFAULT_ADDR_OFFSET,
        "GCVM_L2_PROTECTION_FAULT_DEFAULT_ADDR",
        _DUMMY_PAGE_PHYSICAL_ADDRESS >> 12,
    )
    _update(
        mmio,
        gc,
        _GCVM_L2_PROTECTION_FAULT_CNTL2_OFFSET,
        "GCVM_L2_PROTECTION_FAULT_CNTL2",
        set_mask=_ACTIVE_PAGE_MIGRATION_PTE_READ_RETRY,
        clear_mask=0,
    )
    _update(
        mmio,
        gc,
        _GCMC_VM_MX_L1_TLB_CNTL_OFFSET,
        "GCMC_VM_MX_L1_TLB_CNTL",
        set_mask=_L1_SETTINGS,
        clear_mask=_L1_FIELDS_MASK,
    )
    _update(
        mmio,
        gc,
        _GCVM_L2_CNTL_OFFSET,
        "GCVM_L2_CNTL",
        set_mask=_L2_SETTINGS,
        clear_mask=_L2_FIELDS_MASK,
    )
    _update(
        mmio,
        gc,
        _GCVM_L2_CNTL2_OFFSET,
        "GCVM_L2_CNTL2",
        set_mask=_L2_INVALIDATE_ALL,
        clear_mask=0,
    )
    mmio.write_u32(_register_offset(gc, _GCVM_L2_CNTL3_OFFSET, "GCVM_L2_CNTL3"), _L2_CNTL3_SETTINGS)
    mmio.write_u32(_register_offset(gc, _GCVM_L2_CNTL4_OFFSET, "GCVM_L2_CNTL4"), _L2_CNTL4_SETTINGS)
    mmio.write_u32(_register_offset(gc, _GCVM_L2_CNTL5_OFFSET, "GCVM_L2_CNTL5"), _L2_CNTL5_SETTINGS)

    _write_pair(
        mmio,
        gc,
        _GCVM_CONTEXT0_PAGE_TABLE_START_ADDR_OFFSET,
        "GCVM_CONTEXT0_PAGE_TABLE_START_ADDR",
        _VM_START_PFN,
    )
    _write_pair(
        mmio,
        gc,
        _GCVM_CONTEXT0_PAGE_TABLE_END_ADDR_OFFSET,
        "GCVM_CONTEXT0_PAGE_TABLE_END_ADDR",
        _VM_END_PFN,
    )
    _write_pair(
        mmio,
        gc,
        _GCVM_CONTEXT0_PAGE_TABLE_BASE_ADDR_OFFSET,
        "GCVM_CONTEXT0_PAGE_TABLE_BASE_ADDR",
        root_physical_address | 1,
    )
    mmio.write_u32(
        _register_offset(gc, _GCVM_CONTEXT0_CNTL_OFFSET, "GCVM_CONTEXT0_CNTL"),
        _VMID0_CNTL_SETTINGS,
    )

    _write_pair(
        mmio,
        gc,
        _GCVM_L2_CONTEXT1_IDENTITY_APERTURE_LOW_ADDR_OFFSET,
        "GCVM_L2_CONTEXT1_IDENTITY_APERTURE_LOW_ADDR",
        _IDENTITY_APERTURE_DISABLED_LOW,
    )
    _write_pair(
        mmio,
        gc,
        _GCVM_L2_CONTEXT1_IDENTITY_APERTURE_HIGH_ADDR_OFFSET,
        "GCVM_L2_CONTEXT1_IDENTITY_APERTURE_HIGH_ADDR",
        0,
    )
    _write_pair(
        mmio,
        gc,
        _GCVM_L2_CONTEXT_IDENTITY_PHYSICAL_OFFSET_OFFSET,
        "GCVM_L2_CONTEXT_IDENTITY_PHYSICAL_OFFSET",
        0,
    )
    for engine in range(_ENG_COUNT):
        _write_pair(
            mmio,
            gc,
            _GCVM_INVALIDATE_ENG0_ADDR_RANGE_OFFSET + engine * 2,
            f"GCVM_INVALIDATE_ENG{engine}_ADDR_RANGE",
            _ENG_ADDR_RANGE,
        )
