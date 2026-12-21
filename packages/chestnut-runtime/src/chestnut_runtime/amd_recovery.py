import contextlib
import importlib
import math
import time
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING

from chestnut_pci.errors import ChestnutError, DeviceDisconnectedError, LibUsbError
from chestnut_pci.mmio import get_mmio_region
from chestnut_pci.pci import setup_pci_bars
from chestnut_pci.usb import UsbDeviceInfo, discover_usb_devices
from chestnut_pci.usb_session import UsbSessionClosedError, open_usb_session
from chestnut_runtime.amd_bar_memory import get_bar0_page_table_memory
from chestnut_runtime.amd_boot import cold_boot_amd
from chestnut_runtime.amd_discovery import (
    GC_HW_ID,
    NBIF_HW_ID,
    SDMA0_HW_ID,
    IpVersion,
    discover_amd,
)
from chestnut_runtime.amd_firmware import (
    GFX1200_FIRMWARE_CATALOG,
    FirmwareFormatError,
    FirmwareHashError,
    FirmwareKind,
    FirmwareReadError,
    default_firmware_cache_dir,
    load_firmware,
)
from chestnut_runtime.amd_gfx import read_amd_gfx
from chestnut_runtime.amd_gmc import init_gc_hub
from chestnut_runtime.amd_queue import (
    clear_amd_gc_protection_fault,
    clear_amd_mm_protection_fault,
    finalize_amd_state,
)
from chestnut_runtime.amd_reset import reset_amd_mec
from chestnut_runtime.amd_sdma import _SdmaRegIO
from chestnut_runtime.amd_smu import AmdSmuError, restore_amd_default_clocks
from chestnut_runtime.amd_state import MMHUB_HW_ID, MP0_HW_ID, MP1_HW_ID, BootState, read_amd_state
from chestnut_runtime.amd_tlb import flush_gc_tlb, flush_mm_tlb, read_vmid0_state
from chestnut_runtime.device_lock import DeviceBusyError, DeviceLock, _resolve_device_id
from chestnut_runtime.errors import MemoryContextError

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable
    from pathlib import Path

    from chestnut_pci.pci import PciBarInfo
    from chestnut_pci.usb_session import PciTransport
    from chestnut_runtime.amd_discovery import AmdDiscovery, IpInstance
    from chestnut_runtime.amd_firmware import FirmwareImage
    from chestnut_runtime.amd_gfx import AmdGfxHealth
    from chestnut_runtime.amd_state import AmdStateSnapshot

CHESTNUT_SCRATCH5_MAGIC = 0x43485354
CHESTNUT_OWNED_ROOT_INDICES: tuple[int, int, int] = (160, 162, 163)

_GFX1200 = IpVersion(12, 0, 0)
_MMHUB_4_1_0 = IpVersion(4, 1, 0)
_NBIF_6_3_1 = IpVersion(6, 3, 1)
_SDMA_7_0_0 = IpVersion(7, 0, 0)
_MP0_14_0_2 = IpVersion(14, 0, 2)

_GC_MIN_SEGMENTS = 2
_MMHUB_MIN_SEGMENTS = 1
_NBIF_MIN_SEGMENTS = 2
_SDMA0_MIN_SEGMENTS = 1
_MP0_MIN_SEGMENTS = 1

_U32_MAX = 0xFFFF_FFFF
_UNIMPLEMENTED_REGISTER = 0xFFFF_FFFF
_PHYSICAL_ADDRESS_MASK = 0x0000_FFFF_FFFF_F000

_SDMA0_SEG0 = 0
_SDMA0_Q0_RB_CNTL_OFF = 128
_SDMA0_Q0_IB_CNTL_OFF = 137
_SDMA0_Q0_DOORBELL_OFF = 143
_SDMA0_Q0_DOORBELL_OFFSET_OFF = 145
_SDMA0_DOORBELL_ENABLE = 1 << 28
_SDMA0_DOORBELL_OFFSET_MASK = 0x0FFF_FFFC

_GRBM_SOFT_RESET_SEG = 0
_GRBM_SOFT_RESET_OFF = 3496
_SOFT_RESET_SDMA0 = 1 << 23
_SOFT_RESET_DELAY_SECONDS = 0.01

_GRBM_GFX_CNTL_SEG = 1
_GRBM_GFX_CNTL_OFF = 2304
_ME1_PIPE0_QUEUE0 = 1 << 2
_CP_HQD_ACTIVE_OFF = 8107
_CP_HQD_DEQUEUE_REQUEST_OFF = 8129
_SPI_COMPUTE_QUEUE_RESET_OFF = 8051
_HQD_ACTIVE_MASK = 1
_DEQUEUE_RESET_WAVES = 2
_SPI_RESET = 1

_GRBM_STATUS_OFF = 3492
_GRBM_GUI_ACTIVE_MASK = 1 << 31
_CP_STAT_OFF = 3904

_MEC_PIPE0_RESET = 1 << 16
_MEC_PIPE0_ACTIVE = 1 << 26
_MEC_HALT = 1 << 30

_SCRATCH_REG5_SEG = 1
_SCRATCH_REG5_OFF = 8261

_POLL_SLEEP_SECONDS = 0.001
_MIN_FIRMWARE_TIMEOUT_SECONDS = 30.0
_SMU_RESTORE_MAX_TIMEOUT_SECONDS = 1.0


class RecoveryAction(StrEnum):
    BRIDGE_RESET = "bridge_reset"
    COLD_BOOT = "cold_boot"
    RESET_SDMA0 = "reset_sdma0"
    DEACTIVATED_HQD = "deactivated_hqd"
    CLEARED_GC_FAULT = "cleared_gc_fault"
    CLEARED_MM_FAULT = "cleared_mm_fault"
    CLEARED_SCRATCH6 = "cleared_scratch6"
    RESET_MEC = "reset_mec"
    RESTORED_CLOCKS = "restored_clocks"
    CLEARED_ROOT_ENTRIES = "cleared_root_entries"
    FLUSHED_TLBS = "flushed_tlbs"
    CLEARED_SCRATCH5 = "cleared_scratch5"


@dataclass(frozen=True, slots=True)
class RecoveryReport:
    recovered: bool
    boot_state_before: BootState
    boot_state_after: BootState
    actions: tuple[RecoveryAction, ...]
    cleared_root_indices: tuple[int, ...]
    saved_scratch_reg5: int


class DeviceRecoveryError(MemoryContextError):
    pass


@dataclass(frozen=True, slots=True)
class _RecoveryIps:
    gc: "IpInstance"
    mmhub: "IpInstance"
    nbif: "IpInstance"
    sdma0: "IpInstance"
    mp0: "IpInstance"


@dataclass(frozen=True, slots=True)
class _RecoveryContext:
    session: "PciTransport"
    discovery: "AmdDiscovery"
    bars: "tuple[PciBarInfo, ...]"
    ips: _RecoveryIps
    reg_io: _SdmaRegIO
    state_before: "AmdStateSnapshot"
    timeout: float


def _validate_timeout(timeout: float) -> None:
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
        msg = f"AMD recovery timeout must be numeric, got {type(timeout).__name__}"
        raise TypeError(msg)
    if not math.isfinite(timeout) or timeout <= 0:
        msg = f"AMD recovery timeout must be finite and positive, got {timeout!r}"
        raise DeviceRecoveryError(msg)


def _validate_saved_scratch5(value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= _U32_MAX:
        msg = f"saved_scratch_reg5 must be an unsigned 32-bit int, got {value!r}"
        raise DeviceRecoveryError(msg)


def _check_ip(
    ip: "IpInstance",
    expected: IpVersion,
    min_segments: int,
    name: str,
) -> None:
    if ip.version != expected:
        msg = (
            f"AMD recovery requires {name} {expected.major}.{expected.minor}.{expected.revision}, "
            f"got {ip.version.major}.{ip.version.minor}.{ip.version.revision}"
        )
        raise DeviceRecoveryError(msg)
    if len(ip.bases) < min_segments:
        msg = f"AMD recovery requires {name} with at least {min_segments} base segment(s)"
        raise DeviceRecoveryError(msg)


def _validate_recovery_ips(discovery: "AmdDiscovery") -> _RecoveryIps:
    if discovery.arch != "gfx1200":
        msg = f"AMD recovery requires gfx1200, got {discovery.arch or 'unknown'}"
        raise DeviceRecoveryError(msg)
    gc = discovery.require(GC_HW_ID)
    mmhub = discovery.require(MMHUB_HW_ID)
    nbif = discovery.require(NBIF_HW_ID)
    sdma0 = discovery.require(SDMA0_HW_ID)
    mp0 = discovery.require(MP0_HW_ID)
    discovery.require(MP1_HW_ID)
    _check_ip(gc, _GFX1200, _GC_MIN_SEGMENTS, "GC")
    _check_ip(mmhub, _MMHUB_4_1_0, _MMHUB_MIN_SEGMENTS, "MMHUB")
    _check_ip(nbif, _NBIF_6_3_1, _NBIF_MIN_SEGMENTS, "NBIF")
    _check_ip(sdma0, _SDMA_7_0_0, _SDMA0_MIN_SEGMENTS, "SDMA0")
    _check_ip(mp0, _MP0_14_0_2, _MP0_MIN_SEGMENTS, "MP0")
    return _RecoveryIps(gc=gc, mmhub=mmhub, nbif=nbif, sdma0=sdma0, mp0=mp0)


def _read_checked_reg(
    reg_io: _SdmaRegIO,
    ip: "IpInstance",
    seg: int,
    off: int,
    name: str,
) -> int:
    value = reg_io.rreg(ip, seg, off)
    if value == _UNIMPLEMENTED_REGISTER:
        msg = f"AMD {name} read returned dead value 0xFFFFFFFF"
        raise DeviceRecoveryError(msg)
    return value


def _step1_reset_sdma0(ctx: _RecoveryContext, actions: list[RecoveryAction]) -> None:
    io = ctx.reg_io
    sdma0 = ctx.ips.sdma0
    rb = _read_checked_reg(io, sdma0, _SDMA0_SEG0, _SDMA0_Q0_RB_CNTL_OFF, "SDMA0_Q0_RB_CNTL")
    ib = _read_checked_reg(io, sdma0, _SDMA0_SEG0, _SDMA0_Q0_IB_CNTL_OFF, "SDMA0_Q0_IB_CNTL")
    db = _read_checked_reg(io, sdma0, _SDMA0_SEG0, _SDMA0_Q0_DOORBELL_OFF, "SDMA0_Q0_DOORBELL")
    if not ((rb & 1) or (ib & 1) or (db & _SDMA0_DOORBELL_ENABLE)):
        return

    db_off = _read_checked_reg(
        io,
        sdma0,
        _SDMA0_SEG0,
        _SDMA0_Q0_DOORBELL_OFFSET_OFF,
        "SDMA0_Q0_DOORBELL_OFFSET",
    )
    io.wreg(sdma0, _SDMA0_SEG0, _SDMA0_Q0_RB_CNTL_OFF, rb & ~1)
    io.wreg(sdma0, _SDMA0_SEG0, _SDMA0_Q0_IB_CNTL_OFF, ib & ~1)
    io.wreg(sdma0, _SDMA0_SEG0, _SDMA0_Q0_DOORBELL_OFF, db & ~_SDMA0_DOORBELL_ENABLE)
    io.wreg(
        sdma0,
        _SDMA0_SEG0,
        _SDMA0_Q0_DOORBELL_OFFSET_OFF,
        db_off & ~_SDMA0_DOORBELL_OFFSET_MASK,
    )
    io.wreg(ctx.ips.gc, _GRBM_SOFT_RESET_SEG, _GRBM_SOFT_RESET_OFF, _SOFT_RESET_SDMA0)
    time.sleep(_SOFT_RESET_DELAY_SECONDS)
    io.wreg(ctx.ips.gc, _GRBM_SOFT_RESET_SEG, _GRBM_SOFT_RESET_OFF, 0)
    actions.append(RecoveryAction.RESET_SDMA0)


def _deactivate_banked_hqd(
    io: _SdmaRegIO,
    gc: "IpInstance",
    *,
    timeout: float,
    actions: list[RecoveryAction],
) -> None:
    active = _read_checked_reg(io, gc, 0, _CP_HQD_ACTIVE_OFF, "CP_HQD_ACTIVE")
    if not (active & _HQD_ACTIVE_MASK):
        return
    io.wreg(gc, 0, _CP_HQD_DEQUEUE_REQUEST_OFF, _DEQUEUE_RESET_WAVES)
    io.wreg(gc, 0, _SPI_COMPUTE_QUEUE_RESET_OFF, _SPI_RESET)
    deadline = time.monotonic() + timeout
    while _read_checked_reg(io, gc, 0, _CP_HQD_ACTIVE_OFF, "CP_HQD_ACTIVE") & _HQD_ACTIVE_MASK:
        if time.monotonic() >= deadline:
            msg = f"Compute HQD did not deactivate within {timeout:.3f} seconds"
            raise DeviceRecoveryError(msg)
        time.sleep(_POLL_SLEEP_SECONDS)
    actions.append(RecoveryAction.DEACTIVATED_HQD)


def _step2_deactivate_hqd_and_wait_idle(
    ctx: _RecoveryContext,
    actions: list[RecoveryAction],
) -> None:
    # Page tables must not be mutated until both the banked compute HQD and CP/GUI are idle.
    io = ctx.reg_io
    gc = ctx.ips.gc
    io.wreg(gc, _GRBM_GFX_CNTL_SEG, _GRBM_GFX_CNTL_OFF, _ME1_PIPE0_QUEUE0)
    try:
        _deactivate_banked_hqd(io, gc, timeout=ctx.timeout, actions=actions)
    except BaseException:
        with contextlib.suppress(ChestnutError):
            io.wreg(gc, _GRBM_GFX_CNTL_SEG, _GRBM_GFX_CNTL_OFF, 0)
        raise
    io.wreg(gc, _GRBM_GFX_CNTL_SEG, _GRBM_GFX_CNTL_OFF, 0)

    deadline = time.monotonic() + ctx.timeout
    while True:
        cp_stat = _read_checked_reg(io, gc, 0, _CP_STAT_OFF, "CP_STAT")
        grbm_status = _read_checked_reg(io, gc, 0, _GRBM_STATUS_OFF, "GRBM_STATUS")
        if cp_stat == 0 and (grbm_status & _GRBM_GUI_ACTIVE_MASK) == 0:
            return
        if time.monotonic() >= deadline:
            msg = (
                f"AMD compute engines did not reach idle within {ctx.timeout:.3f} seconds "
                f"(CP_STAT=0x{cp_stat:08X}, GRBM_STATUS=0x{grbm_status:08X})"
            )
            raise DeviceRecoveryError(msg)
        time.sleep(_POLL_SLEEP_SECONDS)


def _needs_mec_reset(health: "AmdGfxHealth") -> bool:
    return (
        not health.rlc_bootload_complete
        or not (health.cp_mec_rs64_control & _MEC_PIPE0_ACTIVE)
        or bool(health.cp_mec_rs64_control & (_MEC_PIPE0_RESET | _MEC_HALT))
        or 0 in (health.pfp_entry_address, health.me_entry_address, health.mec_entry_address)
    )


def _load_single_gfx_firmware(kind: FirmwareKind, *, fetch_timeout: float) -> "FirmwareImage":
    entry = GFX1200_FIRMWARE_CATALOG.require(kind)
    cached_path = default_firmware_cache_dir() / entry.filename
    if cached_path.is_file():
        try:
            return load_firmware(entry, local_path=cached_path, timeout=fetch_timeout)
        except (FirmwareHashError, FirmwareReadError, FirmwareFormatError):
            pass
    return load_firmware(entry, timeout=fetch_timeout)


def _resolve_mec_firmware(
    firmware: "tuple[FirmwareImage, FirmwareImage, FirmwareImage] | None",
    *,
    timeout: float,
) -> "tuple[FirmwareImage, FirmwareImage, FirmwareImage]":
    if firmware is not None:
        pfp, me, mec = firmware
        return pfp, me, mec
    fetch_timeout = max(timeout, _MIN_FIRMWARE_TIMEOUT_SECONDS)
    return (
        _load_single_gfx_firmware(FirmwareKind.PFP, fetch_timeout=fetch_timeout),
        _load_single_gfx_firmware(FirmwareKind.ME, fetch_timeout=fetch_timeout),
        _load_single_gfx_firmware(FirmwareKind.MEC, fetch_timeout=fetch_timeout),
    )


def _step3_clear_faults_and_reset_engines(
    ctx: _RecoveryContext,
    firmware: "tuple[FirmwareImage, FirmwareImage, FirmwareImage] | None",
    actions: list[RecoveryAction],
) -> None:
    mid_state = read_amd_state(ctx.session, ctx.discovery, bars=ctx.bars)
    if mid_state.gc_protection_fault_status != 0:
        clear_amd_gc_protection_fault(ctx.session, ctx.discovery, bars=ctx.bars)
        actions.append(RecoveryAction.CLEARED_GC_FAULT)
    if mid_state.mm_protection_fault_status != 0:
        clear_amd_mm_protection_fault(ctx.session, ctx.discovery, bars=ctx.bars)
        actions.append(RecoveryAction.CLEARED_MM_FAULT)

    post_fault_state = read_amd_state(ctx.session, ctx.discovery, bars=ctx.bars)
    if post_fault_state.scratch_reg6 != 0:
        finalize_amd_state(ctx.session, ctx.discovery, bars=ctx.bars)
        actions.append(RecoveryAction.CLEARED_SCRATCH6)

    health = read_amd_gfx(ctx.session, ctx.discovery, bars=ctx.bars)
    if _needs_mec_reset(health):
        pfp, me, mec = _resolve_mec_firmware(firmware, timeout=ctx.timeout)
        reset_amd_mec(ctx.session, ctx.discovery, pfp=pfp, me=me, mec=mec, bars=ctx.bars)
        actions.append(RecoveryAction.RESET_MEC)

    if (
        ctx.state_before.scratch_reg5 == CHESTNUT_SCRATCH5_MAGIC
        or ctx.state_before.boot_state is BootState.AM_DIRTY
    ):
        try:
            restore_amd_default_clocks(
                ctx.session,
                ctx.discovery,
                bars=ctx.bars,
                timeout=min(ctx.timeout, _SMU_RESTORE_MAX_TIMEOUT_SECONDS),
            )
        except AmdSmuError:
            pass
        else:
            actions.append(RecoveryAction.RESTORED_CLOCKS)


def _step4_clear_owned_roots_and_finalize(
    ctx: _RecoveryContext,
    *,
    saved_scratch_reg5: int,
    actions: list[RecoveryAction],
) -> tuple[tuple[int, ...], int, BootState]:
    vmid0 = read_vmid0_state(ctx.session, ctx.discovery, bars=ctx.bars)
    root_pa = vmid0.mm_base & _PHYSICAL_ADDRESS_MASK
    pt_mem = get_bar0_page_table_memory(ctx.session, ctx.bars)

    cleared: list[int] = []
    for index in CHESTNUT_OWNED_ROOT_INDICES:
        if pt_mem.read_entry(root_pa, index) != 0:
            pt_mem.write_entry(root_pa, index, 0)
            cleared.append(index)
    if cleared:
        actions.append(RecoveryAction.CLEARED_ROOT_ENTRIES)

    dirty_vm_or_session = (
        bool(cleared)
        or ctx.state_before.boot_state is BootState.AM_DIRTY
        or ctx.state_before.scratch_reg5 == CHESTNUT_SCRATCH5_MAGIC
        or RecoveryAction.CLEARED_GC_FAULT in actions
        or RecoveryAction.CLEARED_MM_FAULT in actions
        or RecoveryAction.CLEARED_SCRATCH6 in actions
    )
    if dirty_vm_or_session:
        init_gc_hub(ctx.session, ctx.discovery, root_pa, bars=ctx.bars)
        flush_mm_tlb(ctx.session, ctx.discovery, bars=ctx.bars, timeout=ctx.timeout)
        flush_gc_tlb(ctx.session, ctx.discovery, bars=ctx.bars, timeout=ctx.timeout)
        actions.append(RecoveryAction.FLUSHED_TLBS)

    restored_reg5 = 0 if saved_scratch_reg5 == CHESTNUT_SCRATCH5_MAGIC else saved_scratch_reg5
    if ctx.state_before.scratch_reg5 == CHESTNUT_SCRATCH5_MAGIC:
        ctx.reg_io.wreg(ctx.ips.gc, _SCRATCH_REG5_SEG, _SCRATCH_REG5_OFF, restored_reg5)
        actions.append(RecoveryAction.CLEARED_SCRATCH5)

    after = read_amd_state(ctx.session, ctx.discovery, bars=ctx.bars)
    if after.boot_state is not BootState.AM_PARTIAL_BOOT_CANDIDATE:
        msg = (
            "AMD Level-1 recovery did not reach AM_PARTIAL_BOOT_CANDIDATE, "
            f"got {after.boot_state.value}"
        )
        raise DeviceRecoveryError(msg)
    return tuple(cleared), restored_reg5, after.boot_state


def _recover_amd_device_impl(  # noqa: PLR0913
    session: "PciTransport",
    discovery: "AmdDiscovery",
    *,
    bars: "Iterable[PciBarInfo] | None",
    timeout: float,
    saved_scratch_reg5: int,
    allow_cold_boot: bool,
    firmware: "tuple[FirmwareImage, FirmwareImage, FirmwareImage] | None",
) -> RecoveryReport:
    ips = _validate_recovery_ips(discovery)
    prepared_bars = setup_pci_bars(session) if bars is None else tuple(bars)
    state_before = read_amd_state(session, discovery, bars=prepared_bars)
    if state_before.boot_state is BootState.UNKNOWN:
        if not allow_cold_boot or state_before.psp_sos_status != 0:
            msg = (
                "AMD device is in UNKNOWN boot state and cannot cold-boot "
                f"(allow_cold_boot={allow_cold_boot}, "
                f"psp_sos_status=0x{state_before.psp_sos_status:08X})"
            )
            raise DeviceRecoveryError(msg)
        cold_boot_amd(session, discovery, bars=prepared_bars, timeout=timeout)
        after = read_amd_state(session, discovery, bars=prepared_bars)
        if after.boot_state is not BootState.AM_PARTIAL_BOOT_CANDIDATE:
            msg = (
                "AMD cold boot did not reach AM_PARTIAL_BOOT_CANDIDATE, "
                f"got {after.boot_state.value}"
            )
            raise DeviceRecoveryError(msg)
        return RecoveryReport(
            recovered=True,
            boot_state_before=state_before.boot_state,
            boot_state_after=after.boot_state,
            actions=(RecoveryAction.COLD_BOOT,),
            cleared_root_indices=(),
            saved_scratch_reg5=0,
        )

    mmio = get_mmio_region(session, prepared_bars, 5)
    ctx = _RecoveryContext(
        session=session,
        discovery=discovery,
        bars=prepared_bars,
        ips=ips,
        reg_io=_SdmaRegIO(mmio, ips.nbif),
        state_before=state_before,
        timeout=timeout,
    )
    actions: list[RecoveryAction] = []
    _step1_reset_sdma0(ctx, actions)
    _step2_deactivate_hqd_and_wait_idle(ctx, actions)
    _step3_clear_faults_and_reset_engines(ctx, firmware, actions)
    cleared_roots, restored_reg5, boot_after = _step4_clear_owned_roots_and_finalize(
        ctx,
        saved_scratch_reg5=saved_scratch_reg5,
        actions=actions,
    )
    return RecoveryReport(
        recovered=True,
        boot_state_before=state_before.boot_state,
        boot_state_after=boot_after,
        actions=tuple(actions),
        cleared_root_indices=cleared_roots,
        saved_scratch_reg5=restored_reg5,
    )


def recover_amd_device(  # noqa: PLR0913
    session: "PciTransport",
    discovery: "AmdDiscovery",
    *,
    bars: "Iterable[PciBarInfo] | None" = None,
    timeout: float = 10.0,
    saved_scratch_reg5: int = 0,
    allow_cold_boot: bool = True,
    firmware: "tuple[FirmwareImage, FirmwareImage, FirmwareImage] | None" = None,
) -> RecoveryReport:
    _validate_timeout(timeout)
    _validate_saved_scratch5(saved_scratch_reg5)
    try:
        return _recover_amd_device_impl(
            session,
            discovery,
            bars=bars,
            timeout=timeout,
            saved_scratch_reg5=saved_scratch_reg5,
            allow_cold_boot=allow_cold_boot,
            firmware=firmware,
        )
    except DeviceRecoveryError:
        raise
    except (ChestnutError, TimeoutError) as err:
        msg = f"AMD Level-1 recovery failed: {err}"
        raise DeviceRecoveryError(msg) from err


def _load_lazy_bridge_resetter() -> "Callable[..., object]":
    try:
        module = importlib.import_module("chestnut_pci.debug_uart")
    except ImportError as err:
        msg = f"Bridge reset requested, but chestnut_pci.debug_uart is unavailable: {err}"
        raise DeviceRecoveryError(msg) from err
    reset_fn: object = getattr(module, "reset_chestnut_bridge", None)
    if not callable(reset_fn):
        msg = "chestnut_pci.debug_uart.reset_chestnut_bridge is not callable"
        raise DeviceRecoveryError(msg)
    return reset_fn


def _invoke_bridge_resetter(reset_fn: "Callable[..., object]") -> UsbDeviceInfo:
    reenumerated: object = reset_fn()
    if not isinstance(reenumerated, UsbDeviceInfo):
        msg = f"Bridge resetter must return UsbDeviceInfo, got {type(reenumerated).__name__}"
        raise DeviceRecoveryError(msg)
    return reenumerated


def _setup_bars_after_bridge_reset(
    session: "PciTransport",
    *,
    timeout: float,
) -> "tuple[PciBarInfo, ...]":
    settle_window = min(timeout, 5.0)
    deadline = time.monotonic() + settle_window
    while True:
        try:
            return setup_pci_bars(session)
        except (DeviceDisconnectedError, UsbSessionClosedError):
            raise
        except ChestnutError:
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                raise
            time.sleep(min(0.1, remaining))


def _recover_reenumerated(
    reenumerated: UsbDeviceInfo,
    *,
    timeout: float,
    saved_scratch_reg5: int = 0,
) -> RecoveryReport:
    session = open_usb_session(reenumerated)
    try:
        bars = _setup_bars_after_bridge_reset(session, timeout=timeout)
        discovery = discover_amd(session, bars=bars)
        inner = recover_amd_device(
            session,
            discovery,
            bars=bars,
            timeout=timeout,
            saved_scratch_reg5=saved_scratch_reg5,
            allow_cold_boot=True,
        )
    except BaseException:
        with contextlib.suppress(Exception):
            session.close()
        raise
    session.close()
    return RecoveryReport(
        recovered=True,
        boot_state_before=inner.boot_state_before,
        boot_state_after=inner.boot_state_after,
        actions=(RecoveryAction.BRIDGE_RESET, *inner.actions),
        cleared_root_indices=inner.cleared_root_indices,
        saved_scratch_reg5=inner.saved_scratch_reg5,
    )


def _recover_device_with_bridge_reset(
    device_info: UsbDeviceInfo | None,
    *,
    timeout: float,
    lock_dir: "str | Path | None",
    bridge_resetter: "Callable[[], UsbDeviceInfo] | None",
) -> RecoveryReport:
    reset_fn = _load_lazy_bridge_resetter() if bridge_resetter is None else bridge_resetter
    initial_dev = device_info
    if initial_dev is None:
        try:
            discovered = discover_usb_devices()
        except LibUsbError:
            discovered = ()
        if discovered:
            initial_dev = discovered[0]

    if initial_dev is None:
        reenumerated = _invoke_bridge_resetter(reset_fn)
        with DeviceLock.acquire(reenumerated, lock_dir=lock_dir) as lock:
            saved = (
                lock.previous_metadata.saved_scratch_reg5
                if lock.previous_metadata is not None
                else 0
            )
            return _recover_reenumerated(
                reenumerated,
                timeout=timeout,
                saved_scratch_reg5=saved,
            )

    lock = DeviceLock.acquire(initial_dev, lock_dir=lock_dir)
    saved = lock.previous_metadata.saved_scratch_reg5 if lock.previous_metadata is not None else 0
    clean = False
    try:
        reenumerated = _invoke_bridge_resetter(reset_fn)
        if _resolve_device_id(reenumerated) != lock.device_id:
            next_lock = DeviceLock.acquire(reenumerated, lock_dir=lock_dir)
            if saved == 0 and next_lock.previous_metadata is not None:
                saved = next_lock.previous_metadata.saved_scratch_reg5
            if saved != 0:
                next_lock.update_saved_scratch_reg5(saved)
            lock.release(clean=True)
            lock = next_lock
        report = _recover_reenumerated(
            reenumerated,
            timeout=timeout,
            saved_scratch_reg5=saved,
        )
        clean = True
        return report
    finally:
        lock.release(clean=clean)


def _recover_device_level1(
    device_info: UsbDeviceInfo | None,
    *,
    timeout: float,
    lock_dir: "str | Path | None",
) -> RecoveryReport:
    target = device_info
    if target is None:
        discovered = discover_usb_devices()
        if not discovered:
            msg = "No Chestnut USB adapter discovered for recovery"
            raise DeviceRecoveryError(msg)
        target = discovered[0]

    lock = DeviceLock.acquire(target, lock_dir=lock_dir)
    saved = lock.previous_metadata.saved_scratch_reg5 if lock.previous_metadata is not None else 0
    # Until recovery itself starts, only PCI configuration space is written and the card is
    # only read, so a failure there leaves the crash marker the way it was found.
    gpu_state_changed = False
    try:
        session = open_usb_session(target)
        try:
            bars = setup_pci_bars(session)
            discovery = discover_amd(session, bars=bars)
            gpu_state_changed = True
            report = recover_amd_device(
                session,
                discovery,
                bars=bars,
                timeout=timeout,
                saved_scratch_reg5=saved,
            )
        except BaseException:
            with contextlib.suppress(Exception):
                session.close()
            raise
        session.close()
    except BaseException:
        lock.release(clean=not gpu_state_changed and not lock.was_dirty)
        raise
    lock.release(clean=True)
    return report


def recover_device(
    device_info: UsbDeviceInfo | None = None,
    *,
    timeout: float = 10.0,
    reset_bridge: bool = False,
    lock_dir: "str | Path | None" = None,
    bridge_resetter: "Callable[[], UsbDeviceInfo] | None" = None,
) -> RecoveryReport:
    _validate_timeout(timeout)
    try:
        if reset_bridge:
            return _recover_device_with_bridge_reset(
                device_info,
                timeout=timeout,
                lock_dir=lock_dir,
                bridge_resetter=bridge_resetter,
            )
        return _recover_device_level1(
            device_info,
            timeout=timeout,
            lock_dir=lock_dir,
        )
    except (DeviceBusyError, DeviceRecoveryError):
        raise
    except (ChestnutError, TimeoutError, OSError) as err:
        msg = f"Chestnut device recovery failed: {err}"
        raise DeviceRecoveryError(msg) from err


__all__ = [
    "CHESTNUT_OWNED_ROOT_INDICES",
    "CHESTNUT_SCRATCH5_MAGIC",
    "DeviceRecoveryError",
    "RecoveryAction",
    "RecoveryReport",
    "recover_amd_device",
    "recover_device",
]
