from contextlib import suppress
from time import sleep
from typing import TYPE_CHECKING

from chestnut_pci.errors import ChestnutError
from chestnut_pci.mmio import MmioRegion, get_mmio_region
from chestnut_pci.pci import setup_pci_bars
from chestnut_runtime.amd_discovery import GC_HW_ID, AmdDiscovery, IpInstance, IpVersion
from chestnut_runtime.amd_firmware import FirmwareImage, FirmwareKind
from chestnut_runtime.amd_gfx import AmdGfxHealth, AmdGfxReadiness, read_amd_gfx
from chestnut_runtime.amd_state import BootState, read_amd_state

if TYPE_CHECKING:
    from collections.abc import Iterable

    from chestnut_pci.pci import PciBarInfo
    from chestnut_pci.usb_session import PciTransport

_GFX1200 = IpVersion(12, 0, 0)
_UNIMPLEMENTED_REGISTER = 0xFFFFFFFF
_U32_MASK = 0xFFFFFFFF
_PROGRAM_COUNTER_SHIFT = 2

_GRBM_GFX_CNTL_OFFSET = 2304
_CP_PFP_PRGRM_CNTR_START_OFFSET = 7748
_CP_PFP_PRGRM_CNTR_START_HI_OFFSET = 7769
_CP_ME_PRGRM_CNTR_START_OFFSET = 7749
_CP_ME_PRGRM_CNTR_START_HI_OFFSET = 7801
_CP_ME_CNTL_OFFSET = 2051
_CP_MEC_RS64_PRGRM_CNTR_START_OFFSET = 10496
_CP_MEC_RS64_CNTL_OFFSET = 10500
_CP_MEC_RS64_PRGRM_CNTR_START_HI_OFFSET = 10552

_ME0_PIPE0_SELECTION = 0
_ME1_PIPE0_SELECTION = 1 << 2
_PFP_PIPE0_RESET = 1 << 18
_ME_PIPE0_RESET = 1 << 20
_MEC_PIPE0_RESET = 1 << 16
_MEC_PIPE0_ACTIVE = 1 << 26
_MEC_HALT = 1 << 30
_MEC_SETTLE_SECONDS = 0.05


class AmdResetError(ChestnutError):
    pass


class AmdResetStateError(AmdResetError):
    pass


def _validated_gc(discovery: AmdDiscovery) -> IpInstance:
    if discovery.arch != "gfx1200":
        msg = f"AMD MEC reset requires gfx1200, got {discovery.arch or 'unknown'}"
        raise AmdResetStateError(msg)
    gc = discovery.require(GC_HW_ID)
    if gc.version != _GFX1200:
        msg = (
            f"AMD GC version {gc.version.major}.{gc.version.minor}.{gc.version.revision} "
            "does not match required 12.0.0"
        )
        raise AmdResetStateError(msg)
    return gc


def _register_offset(gc: IpInstance, offset: int, name: str, *, segment: int) -> int:
    try:
        base = gc.bases[segment]
    except IndexError:
        msg = f"AMD {name} requires discovered GC base segment {segment}"
        raise AmdResetStateError(msg) from None
    return (base + offset) * 4


def _entry_dword(image: FirmwareImage, expected_kind: FirmwareKind) -> int:
    if image.kind is not expected_kind:
        msg = f"AMD MEC reset requires {expected_kind.value} firmware, got {image.kind.value}"
        raise AmdResetStateError(msg)
    if image.entry_address is None:
        msg = f"AMD {expected_kind.value} firmware has no resident entry address"
        raise AmdResetStateError(msg)
    if image.entry_address & 0x3:
        msg = f"AMD {expected_kind.value} firmware entry 0x{image.entry_address:X} is not aligned"
        raise AmdResetStateError(msg)
    return image.entry_address >> _PROGRAM_COUNTER_SHIFT


def _read_control(mmio: MmioRegion, offset: int, name: str) -> int:
    value = mmio.read_u32(offset)
    if value == _UNIMPLEMENTED_REGISTER:
        msg = f"AMD {name} at BAR5 offset 0x{offset:X} returned dead value 0xFFFFFFFF"
        raise AmdResetStateError(msg)
    return value


def _reset_engine(  # noqa: PLR0913
    mmio: MmioRegion,
    gc: IpInstance,
    *,
    entry: int,
    selection: int,
    pc_offset: int,
    pc_hi_offset: int,
    pc_segment: int,
    control_offset: int,
    reset_mask: int,
    name: str,
) -> None:
    grbm_offset = _register_offset(gc, _GRBM_GFX_CNTL_OFFSET, "GRBM_GFX_CNTL", segment=1)
    mmio.write_u32(grbm_offset, selection)
    mmio.write_u32(
        _register_offset(gc, pc_offset, f"CP_{name}_PRGRM_CNTR_START", segment=pc_segment),
        entry & _U32_MASK,
    )
    mmio.write_u32(
        _register_offset(gc, pc_hi_offset, f"CP_{name}_PRGRM_CNTR_START_HI", segment=pc_segment),
        (entry >> 32) & _U32_MASK,
    )
    mmio.write_u32(grbm_offset, _ME0_PIPE0_SELECTION)

    control = _register_offset(gc, control_offset, f"CP_{name}_CNTL", segment=1)
    value = _read_control(mmio, control, f"CP_{name}_CNTL")
    mmio.write_u32(control, value | reset_mask)
    value = _read_control(mmio, control, f"CP_{name}_CNTL")
    mmio.write_u32(control, value & ~reset_mask)


def reset_amd_mec(  # noqa: PLR0913
    session: "PciTransport",
    discovery: AmdDiscovery,
    *,
    pfp: FirmwareImage,
    me: FirmwareImage,
    mec: FirmwareImage,
    bars: "Iterable[PciBarInfo] | None" = None,
) -> AmdGfxHealth:
    gc = _validated_gc(discovery)
    pfp_entry = _entry_dword(pfp, FirmwareKind.PFP)
    me_entry = _entry_dword(me, FirmwareKind.ME)
    mec_entry = _entry_dword(mec, FirmwareKind.MEC)
    prepared_bars = setup_pci_bars(session) if bars is None else tuple(bars)

    state = read_amd_state(session, discovery, bars=prepared_bars)
    if state.boot_state is not BootState.AM_PARTIAL_BOOT_CANDIDATE:
        msg = f"AMD MEC reset requires a valid partial boot, got {state.boot_state.value}"
        raise AmdResetStateError(msg)
    before = read_amd_gfx(session, discovery, bars=prepared_bars)
    if before.reset_readiness is not AmdGfxReadiness.READY:
        blockers = ", ".join(blocker.value for blocker in before.reset_blockers)
        msg = f"AMD MEC reset is not ready: {blockers}"
        raise AmdResetStateError(msg)

    mmio = get_mmio_region(session, prepared_bars, 5)
    grbm_offset = _register_offset(gc, _GRBM_GFX_CNTL_OFFSET, "GRBM_GFX_CNTL", segment=1)
    try:
        _reset_engine(
            mmio,
            gc,
            entry=pfp_entry,
            selection=_ME0_PIPE0_SELECTION,
            pc_offset=_CP_PFP_PRGRM_CNTR_START_OFFSET,
            pc_hi_offset=_CP_PFP_PRGRM_CNTR_START_HI_OFFSET,
            pc_segment=0,
            control_offset=_CP_ME_CNTL_OFFSET,
            reset_mask=_PFP_PIPE0_RESET,
            name="PFP",
        )
        _reset_engine(
            mmio,
            gc,
            entry=me_entry,
            selection=_ME0_PIPE0_SELECTION,
            pc_offset=_CP_ME_PRGRM_CNTR_START_OFFSET,
            pc_hi_offset=_CP_ME_PRGRM_CNTR_START_HI_OFFSET,
            pc_segment=0,
            control_offset=_CP_ME_CNTL_OFFSET,
            reset_mask=_ME_PIPE0_RESET,
            name="ME",
        )
        _reset_engine(
            mmio,
            gc,
            entry=mec_entry,
            selection=_ME1_PIPE0_SELECTION,
            pc_offset=_CP_MEC_RS64_PRGRM_CNTR_START_OFFSET,
            pc_hi_offset=_CP_MEC_RS64_PRGRM_CNTR_START_HI_OFFSET,
            pc_segment=1,
            control_offset=_CP_MEC_RS64_CNTL_OFFSET,
            reset_mask=_MEC_PIPE0_RESET,
            name="MEC_RS64",
        )

        mec_control = _register_offset(gc, _CP_MEC_RS64_CNTL_OFFSET, "CP_MEC_RS64_CNTL", segment=1)
        value = _read_control(mmio, mec_control, "CP_MEC_RS64_CNTL")
        value |= _MEC_PIPE0_ACTIVE
        value &= ~(_MEC_PIPE0_RESET | _MEC_HALT)
        mmio.write_u32(mec_control, value)
        sleep(_MEC_SETTLE_SECONDS)
    except BaseException:
        # Restoration is best effort and must not hide the original reset failure.
        with suppress(Exception):
            mmio.write_u32(grbm_offset, before.grbm_gfx_control)
        raise

    mmio.write_u32(grbm_offset, before.grbm_gfx_control)
    return read_amd_gfx(session, discovery, bars=prepared_bars)
