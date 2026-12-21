from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING

from chestnut_pci.errors import ChestnutError
from chestnut_pci.mmio import MmioRegion, get_mmio_region
from chestnut_pci.pci import setup_pci_bars
from chestnut_runtime.amd_discovery import GC_HW_ID, AmdDiscovery, IpInstance, IpVersion

if TYPE_CHECKING:
    from collections.abc import Iterable

    from chestnut_pci.pci import PciBarInfo
    from chestnut_pci.usb_session import PciTransport

_UNIMPLEMENTED_REGISTER = 0xFFFFFFFF
_GFX1200 = IpVersion(12, 0, 0)

_GRBM_GFX_CNTL_OFFSET = 2304
_GRBM_GFX_CNTL_SEGMENT = 1
_GRBM_STATUS_OFFSET = 3492
_CP_STAT_OFFSET = 3904
_CP_PFP_PRGRM_CNTR_START_OFFSET = 7748
_CP_ME_PRGRM_CNTR_START_OFFSET = 7749
_CP_PFP_PRGRM_CNTR_START_HI_OFFSET = 7769
_CP_ME_PRGRM_CNTR_START_HI_OFFSET = 7801
_CP_HQD_ACTIVE_OFFSET = 8107
_CP_MEC_RS64_PRGRM_CNTR_START_OFFSET = 10496
_CP_MEC_RS64_CNTL_OFFSET = 10500
_CP_MEC_RS64_PRGRM_CNTR_START_HI_OFFSET = 10552
_RLC_RLCS_BOOTLOAD_STATUS_OFFSET = 20092

_BOOTLOAD_COMPLETE_MASK = 1 << 31
_HQD_ACTIVE_MASK = 1
_PROGRAM_COUNTER_SHIFT = 2


class AmdGfxError(ChestnutError):
    pass


class AmdGfxReadiness(StrEnum):
    READY = "ready"
    NOT_READY = "not_ready"


class AmdGfxResetBlocker(StrEnum):
    RLC_BOOTLOAD_INCOMPLETE = "rlc_bootload_incomplete"
    HQD_ACTIVE = "hqd_active"


@dataclass(frozen=True, slots=True)
class AmdGfxHealth:
    grbm_gfx_control: int
    rlc_bootload_status: int
    cp_hqd_active: int
    cp_mec_rs64_control: int
    grbm_status: int
    cp_status: int
    pfp_program_counter_start_lo: int
    pfp_program_counter_start_hi: int
    me_program_counter_start_lo: int
    me_program_counter_start_hi: int
    mec_program_counter_start_lo: int
    mec_program_counter_start_hi: int

    @property
    def rlc_bootload_complete(self) -> bool:
        return bool(self.rlc_bootload_status & _BOOTLOAD_COMPLETE_MASK)

    @property
    def hqd_active(self) -> bool:
        return bool(self.cp_hqd_active & _HQD_ACTIVE_MASK)

    @property
    def pfp_entry_address(self) -> int:
        return _entry_address(
            self.pfp_program_counter_start_lo,
            self.pfp_program_counter_start_hi,
        )

    @property
    def me_entry_address(self) -> int:
        return _entry_address(
            self.me_program_counter_start_lo,
            self.me_program_counter_start_hi,
        )

    @property
    def mec_entry_address(self) -> int:
        return _entry_address(
            self.mec_program_counter_start_lo,
            self.mec_program_counter_start_hi,
        )

    @property
    def reset_blockers(self) -> tuple[AmdGfxResetBlocker, ...]:
        blockers: list[AmdGfxResetBlocker] = []
        if not self.rlc_bootload_complete:
            blockers.append(AmdGfxResetBlocker.RLC_BOOTLOAD_INCOMPLETE)
        if self.hqd_active:
            blockers.append(AmdGfxResetBlocker.HQD_ACTIVE)
        return tuple(blockers)

    @property
    def reset_readiness(self) -> AmdGfxReadiness:
        if self.reset_blockers:
            return AmdGfxReadiness.NOT_READY
        return AmdGfxReadiness.READY


def _entry_address(lo: int, hi: int) -> int:
    return ((hi << 32) | lo) << _PROGRAM_COUNTER_SHIFT


def _validated_gc(discovery: AmdDiscovery) -> IpInstance:
    if discovery.arch != "gfx1200":
        msg = f"AMD engine-health snapshot requires gfx1200, got {discovery.arch or 'unknown'}"
        raise AmdGfxError(msg)
    gc = discovery.require(GC_HW_ID)
    if gc.version != _GFX1200:
        msg = (
            f"AMD GC version {gc.version.major}.{gc.version.minor}.{gc.version.revision} "
            "does not match required 12.0.0"
        )
        raise AmdGfxError(msg)
    return gc


def _read_register(
    mmio: MmioRegion,
    gc: IpInstance,
    *,
    segment: int,
    offset: int,
    name: str,
) -> int:
    try:
        base = gc.bases[segment]
    except IndexError:
        msg = f"AMD {name} requires discovered GC base segment {segment}"
        raise AmdGfxError(msg) from None
    byte_offset = (base + offset) * 4
    value = mmio.read_u32(byte_offset)
    if value == _UNIMPLEMENTED_REGISTER:
        msg = f"AMD {name} at BAR5 offset 0x{byte_offset:X} returned dead value 0xFFFFFFFF"
        raise AmdGfxError(msg)
    return value


def read_amd_gfx(
    session: "PciTransport",
    discovery: AmdDiscovery,
    *,
    bars: "Iterable[PciBarInfo] | None" = None,
) -> AmdGfxHealth:
    gc = _validated_gc(discovery)
    prepared_bars = setup_pci_bars(session) if bars is None else tuple(bars)
    mmio = get_mmio_region(session, prepared_bars, 5)

    return AmdGfxHealth(
        grbm_gfx_control=_read_register(
            mmio,
            gc,
            segment=_GRBM_GFX_CNTL_SEGMENT,
            offset=_GRBM_GFX_CNTL_OFFSET,
            name="GRBM_GFX_CNTL",
        ),
        rlc_bootload_status=_read_register(
            mmio,
            gc,
            segment=1,
            offset=_RLC_RLCS_BOOTLOAD_STATUS_OFFSET,
            name="RLC_RLCS_BOOTLOAD_STATUS",
        ),
        cp_hqd_active=_read_register(
            mmio,
            gc,
            segment=0,
            offset=_CP_HQD_ACTIVE_OFFSET,
            name="CP_HQD_ACTIVE",
        ),
        cp_mec_rs64_control=_read_register(
            mmio,
            gc,
            segment=1,
            offset=_CP_MEC_RS64_CNTL_OFFSET,
            name="CP_MEC_RS64_CNTL",
        ),
        grbm_status=_read_register(
            mmio,
            gc,
            segment=0,
            offset=_GRBM_STATUS_OFFSET,
            name="GRBM_STATUS",
        ),
        cp_status=_read_register(
            mmio,
            gc,
            segment=0,
            offset=_CP_STAT_OFFSET,
            name="CP_STAT",
        ),
        pfp_program_counter_start_lo=_read_register(
            mmio,
            gc,
            segment=0,
            offset=_CP_PFP_PRGRM_CNTR_START_OFFSET,
            name="CP_PFP_PRGRM_CNTR_START",
        ),
        pfp_program_counter_start_hi=_read_register(
            mmio,
            gc,
            segment=0,
            offset=_CP_PFP_PRGRM_CNTR_START_HI_OFFSET,
            name="CP_PFP_PRGRM_CNTR_START_HI",
        ),
        me_program_counter_start_lo=_read_register(
            mmio,
            gc,
            segment=0,
            offset=_CP_ME_PRGRM_CNTR_START_OFFSET,
            name="CP_ME_PRGRM_CNTR_START",
        ),
        me_program_counter_start_hi=_read_register(
            mmio,
            gc,
            segment=0,
            offset=_CP_ME_PRGRM_CNTR_START_HI_OFFSET,
            name="CP_ME_PRGRM_CNTR_START_HI",
        ),
        mec_program_counter_start_lo=_read_register(
            mmio,
            gc,
            segment=1,
            offset=_CP_MEC_RS64_PRGRM_CNTR_START_OFFSET,
            name="CP_MEC_RS64_PRGRM_CNTR_START",
        ),
        mec_program_counter_start_hi=_read_register(
            mmio,
            gc,
            segment=1,
            offset=_CP_MEC_RS64_PRGRM_CNTR_START_HI_OFFSET,
            name="CP_MEC_RS64_PRGRM_CNTR_START_HI",
        ),
    )
