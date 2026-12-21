from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING

from chestnut_pci.errors import ChestnutError
from chestnut_pci.mmio import MmioRegion, get_mmio_region
from chestnut_pci.pci import setup_pci_bars
from chestnut_runtime.amd_discovery import (
    GC_HW_ID,
    AmdDiscovery,
    AmdHwId,
    IpInstance,
    IpVersion,
)

if TYPE_CHECKING:
    from collections.abc import Iterable

    from chestnut_pci.pci import PciBarInfo
    from chestnut_pci.usb_session import PciTransport

MP1_HW_ID = AmdHwId.MP1
MMHUB_HW_ID = AmdHwId.MMHUB
MP0_HW_ID = AmdHwId.MP0

_AM_BOOT_VERSION = 0xA000000D
_UNIMPLEMENTED_REGISTER = 0xFFFFFFFF
_GFX1200 = IpVersion(12, 0, 0)
_MMHUB_4_1_0 = IpVersion(4, 1, 0)
_MP0_14_0_2 = IpVersion(14, 0, 2)

_GRBM_STATUS_OFFSET = 3492
_CP_STAT_OFFSET = 3904
_GCVM_L2_PROTECTION_FAULT_STATUS_LO32_OFFSET = 5584
_SCRATCH_REG5_OFFSET = 8261
_SCRATCH_REG6_OFFSET = 8262
_SCRATCH_REG7_OFFSET = 8263
_MMVM_L2_PROTECTION_FAULT_STATUS_LO32_OFFSET = 1264
_MPASP_SMN_C2PMSG_81_OFFSET = 145
_MP1_SMN_C2PMSG_66_OFFSET = 130
_MP1_SMN_C2PMSG_82_OFFSET = 146
_MP1_SMN_C2PMSG_90_OFFSET = 154


class AmdStateError(ChestnutError):
    pass


class BootState(StrEnum):
    UNKNOWN = "unknown"
    AM_DIRTY = "am_dirty"
    AM_PARTIAL_BOOT_CANDIDATE = "am_partial_boot_candidate"


@dataclass(frozen=True, slots=True)
class AmdStateSnapshot:
    scratch_reg5: int
    scratch_reg6: int
    scratch_reg7: int
    grbm_status: int
    cp_status: int
    gc_protection_fault_status: int
    mm_protection_fault_status: int
    # Nonzero while the PSP's secure OS runs. On the RX 9060 it is an uptime counter that
    # goes up about a hundred times a second, so two snapshots rarely agree on it.
    psp_sos_status: int
    smu_message: int
    smu_parameter: int
    smu_response: int

    @property
    def boot_state(self) -> BootState:
        if self.scratch_reg7 != _AM_BOOT_VERSION:
            return BootState.UNKNOWN
        if (
            self.scratch_reg6 != 0
            or self.gc_protection_fault_status != 0
            or self.mm_protection_fault_status != 0
        ):
            return BootState.AM_DIRTY
        return BootState.AM_PARTIAL_BOOT_CANDIDATE


def _require_version(ip: IpInstance, expected: IpVersion, description: str) -> None:
    if ip.version != expected:
        msg = (
            f"AMD {description} version {ip.version.major}.{ip.version.minor}."
            f"{ip.version.revision} does not match required "
            f"{expected.major}.{expected.minor}.{expected.revision}"
        )
        raise AmdStateError(msg)


def _validated_instances(discovery: AmdDiscovery) -> tuple[IpInstance, ...]:
    if discovery.arch != "gfx1200":
        msg = f"AMD live-state snapshot requires gfx1200, got {discovery.arch or 'unknown'}"
        raise AmdStateError(msg)
    gc = discovery.require(GC_HW_ID)
    mmhub = discovery.require(MMHUB_HW_ID)
    mp0 = discovery.require(MP0_HW_ID)
    mp1 = discovery.require(MP1_HW_ID)
    _require_version(gc, _GFX1200, "GC")
    _require_version(mmhub, _MMHUB_4_1_0, "MMHUB")
    _require_version(mp0, _MP0_14_0_2, "MP0")
    return gc, mmhub, mp0, mp1


def _read_register(
    mmio: MmioRegion,
    ip: IpInstance,
    *,
    segment: int,
    offset: int,
    name: str,
) -> int:
    try:
        base = ip.bases[segment]
    except IndexError:
        msg = f"AMD {name} requires discovered {ip.hw_id} base segment {segment}"
        raise AmdStateError(msg) from None
    byte_offset = (base + offset) * 4
    value = mmio.read_u32(byte_offset)
    if value == _UNIMPLEMENTED_REGISTER:
        msg = (
            f"AMD {name} read at BAR5 byte offset 0x{byte_offset:X} returned dead value 0xFFFFFFFF"
        )
        raise AmdStateError(msg)
    return value


def read_amd_state(
    session: "PciTransport",
    discovery: AmdDiscovery,
    *,
    bars: "Iterable[PciBarInfo] | None" = None,
) -> AmdStateSnapshot:
    gc, mmhub, mp0, mp1 = _validated_instances(discovery)
    prepared_bars = setup_pci_bars(session) if bars is None else tuple(bars)
    mmio = get_mmio_region(session, prepared_bars, 5)

    return AmdStateSnapshot(
        scratch_reg5=_read_register(
            mmio, gc, segment=1, offset=_SCRATCH_REG5_OFFSET, name="SCRATCH_REG5"
        ),
        scratch_reg6=_read_register(
            mmio, gc, segment=1, offset=_SCRATCH_REG6_OFFSET, name="SCRATCH_REG6"
        ),
        scratch_reg7=_read_register(
            mmio, gc, segment=1, offset=_SCRATCH_REG7_OFFSET, name="SCRATCH_REG7"
        ),
        grbm_status=_read_register(
            mmio, gc, segment=0, offset=_GRBM_STATUS_OFFSET, name="GRBM_STATUS"
        ),
        cp_status=_read_register(mmio, gc, segment=0, offset=_CP_STAT_OFFSET, name="CP_STAT"),
        gc_protection_fault_status=_read_register(
            mmio,
            gc,
            segment=0,
            offset=_GCVM_L2_PROTECTION_FAULT_STATUS_LO32_OFFSET,
            name="GCVM_L2_PROTECTION_FAULT_STATUS_LO32",
        ),
        mm_protection_fault_status=_read_register(
            mmio,
            mmhub,
            segment=0,
            offset=_MMVM_L2_PROTECTION_FAULT_STATUS_LO32_OFFSET,
            name="MMVM_L2_PROTECTION_FAULT_STATUS_LO32",
        ),
        psp_sos_status=_read_register(
            mmio, mp0, segment=0, offset=_MPASP_SMN_C2PMSG_81_OFFSET, name="MPASP_SMN_C2PMSG_81"
        ),
        smu_message=_read_register(
            mmio, mp1, segment=1, offset=_MP1_SMN_C2PMSG_66_OFFSET, name="MP1_SMN_C2PMSG_66"
        ),
        smu_parameter=_read_register(
            mmio, mp1, segment=1, offset=_MP1_SMN_C2PMSG_82_OFFSET, name="MP1_SMN_C2PMSG_82"
        ),
        smu_response=_read_register(
            mmio, mp1, segment=1, offset=_MP1_SMN_C2PMSG_90_OFFSET, name="MP1_SMN_C2PMSG_90"
        ),
    )
