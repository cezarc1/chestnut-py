import math
from dataclasses import dataclass
from time import monotonic
from typing import TYPE_CHECKING

from chestnut_pci.errors import ChestnutError
from chestnut_pci.mmio import MmioRegion, get_mmio_region
from chestnut_pci.pci import setup_pci_bars
from chestnut_runtime.amd_discovery import (
    GC_HW_ID,
    NBIF_HW_ID,
    AmdDiscovery,
    IpInstance,
    IpVersion,
)
from chestnut_runtime.amd_state import MMHUB_HW_ID, BootState, read_amd_state

if TYPE_CHECKING:
    from collections.abc import Iterable

    from chestnut_pci.pci import PciBarInfo
    from chestnut_pci.usb_session import PciTransport

_GFX1200 = IpVersion(12, 0, 0)
_MMHUB_4_1_0 = IpVersion(4, 1, 0)
_NBIF_6_3_1 = IpVersion(6, 3, 1)

_EXPECTED_START_PFN = 0x200000000
_EXPECTED_END_PFN = 0x7FFFFFFFF
_PAGE_TABLE_DEPTH_MASK = 0x6
_PAGE_TABLE_DEPTH_3 = 0x6
_PAGE_TABLE_BLOCK_MASK = 0xF0

_MM_START_OFFSET = 1519
_MM_END_OFFSET = 1551
_MM_BASE_OFFSET = 1487
_MM_CNTL_OFFSET = 1380
_GC_START_OFFSET = 5807
_GC_END_OFFSET = 5839
_GC_BASE_OFFSET = 5775
_GC_CNTL_OFFSET = 5668

_HDP_REMAP_OFFSET = 301
_HDP_REMAP_SEGMENT = 2
_GC_ENG17_REQ_OFFSET = 5720
_GC_ENG17_ACK_OFFSET = 5738
_MM_ENG17_SEM_OFFSET = 1414
_MM_ENG17_REQ_OFFSET = 1432
_MM_ENG17_ACK_OFFSET = 1450
_MM_CID2_OFFSET = 1280
_ENG17_REQ_VALUE = 0x00F80001
_CID2_PRIVATE_INVALIDATION = 1 << 25
_DEFAULT_TIMEOUT_SECONDS = 1.0
_UNIMPLEMENTED_REGISTER = 0xFFFFFFFF


class AmdTlbError(ChestnutError):
    pass


class AmdTlbStateError(AmdTlbError):
    pass


class AmdTlbTimeoutError(AmdTlbError, TimeoutError):
    pass


@dataclass(frozen=True, slots=True)
class Vmid0State:
    mm_start_pfn: int
    mm_end_pfn: int
    mm_base: int
    mm_cntl: int
    gc_start_pfn: int
    gc_end_pfn: int
    gc_base: int
    gc_cntl: int


def _require_version(ip: IpInstance, expected: IpVersion, description: str) -> None:
    if ip.version != expected:
        msg = (
            f"AMD {description} version {ip.version.major}.{ip.version.minor}."
            f"{ip.version.revision} does not match required "
            f"{expected.major}.{expected.minor}.{expected.revision}"
        )
        raise AmdTlbStateError(msg)


def _validated_instances(discovery: AmdDiscovery) -> tuple[IpInstance, IpInstance]:
    if discovery.arch != "gfx1200":
        msg = f"AMD VMID0 support requires gfx1200, got {discovery.arch or 'unknown'}"
        raise AmdTlbStateError(msg)
    gc = discovery.require(GC_HW_ID)
    mmhub = discovery.require(MMHUB_HW_ID)
    _require_version(gc, _GFX1200, "GC")
    _require_version(mmhub, _MMHUB_4_1_0, "MMHUB")
    return gc, mmhub


def _register_offset(ip: IpInstance, offset: int, name: str, *, segment: int = 0) -> int:
    try:
        base = ip.bases[segment]
    except IndexError:
        msg = f"AMD {name} requires discovered {ip.hw_id} base segment {segment}"
        raise AmdTlbStateError(msg) from None
    return (base + offset) * 4


def _read_pair(mmio: MmioRegion, ip: IpInstance, offset: int, name: str) -> int:
    low = mmio.read_u32(_register_offset(ip, offset, f"{name}_LO32"))
    high = mmio.read_u32(_register_offset(ip, offset + 1, f"{name}_HI32"))
    return low | (high << 32)


def _read_hub_vmid0(
    mmio: MmioRegion,
    ip: IpInstance,
    *,
    hub: str,
    offsets: tuple[int, int, int, int],
) -> tuple[int, int, int, int]:
    start_offset, end_offset, base_offset, cntl_offset = offsets
    prefix = f"{hub}VM_CONTEXT0"
    start_pfn = _read_pair(mmio, ip, start_offset, f"{prefix}_PAGE_TABLE_START_ADDR")
    end_pfn = _read_pair(mmio, ip, end_offset, f"{prefix}_PAGE_TABLE_END_ADDR")
    base = _read_pair(mmio, ip, base_offset, f"{prefix}_PAGE_TABLE_BASE_ADDR")
    cntl = mmio.read_u32(_register_offset(ip, cntl_offset, f"{prefix}_CNTL"))
    return start_pfn, end_pfn, base, cntl


def _expect(name: str, actual: int, expected: int) -> None:
    if actual != expected:
        msg = f"AMD {name} is 0x{actual:X}; expected 0x{expected:X}"
        raise AmdTlbStateError(msg)


def _validate_vmid0(state: Vmid0State) -> None:
    _expect("MM VMID0 START PFN", state.mm_start_pfn, _EXPECTED_START_PFN)
    _expect("MM VMID0 END PFN", state.mm_end_pfn, _EXPECTED_END_PFN)
    _expect("GC VMID0 START PFN", state.gc_start_pfn, _EXPECTED_START_PFN)
    _expect("GC VMID0 END PFN", state.gc_end_pfn, _EXPECTED_END_PFN)
    if not state.mm_base & 1 or not state.gc_base & 1:
        msg = "AMD MM and GC VMID0 root BASE values must have the valid bit set"
        raise AmdTlbStateError(msg)
    for hub, cntl in (("MM", state.mm_cntl), ("GC", state.gc_cntl)):
        if cntl & _PAGE_TABLE_DEPTH_MASK != _PAGE_TABLE_DEPTH_3:
            msg = f"AMD {hub} VMID0 CNTL 0x{cntl:08X} does not select page-table depth 3"
            raise AmdTlbStateError(msg)
        if cntl & _PAGE_TABLE_BLOCK_MASK:
            msg = f"AMD {hub} VMID0 CNTL 0x{cntl:08X} does not select page-table block size 0"
            raise AmdTlbStateError(msg)
    mm_values = (state.mm_start_pfn, state.mm_end_pfn, state.mm_base, state.mm_cntl)
    gc_values = (state.gc_start_pfn, state.gc_end_pfn, state.gc_base, state.gc_cntl)
    if mm_values != gc_values:
        msg = f"AMD MM and GC VMID0 state disagree: MM={mm_values!r}, GC={gc_values!r}"
        raise AmdTlbStateError(msg)


def read_vmid0_state(
    session: "PciTransport",
    discovery: AmdDiscovery,
    *,
    bars: "Iterable[PciBarInfo] | None" = None,
) -> Vmid0State:
    gc, mmhub = _validated_instances(discovery)
    prepared_bars = setup_pci_bars(session) if bars is None else tuple(bars)
    mmio = get_mmio_region(session, prepared_bars, 5)
    mm = _read_hub_vmid0(
        mmio,
        mmhub,
        hub="MM",
        offsets=(_MM_START_OFFSET, _MM_END_OFFSET, _MM_BASE_OFFSET, _MM_CNTL_OFFSET),
    )
    gc_values = _read_hub_vmid0(
        mmio,
        gc,
        hub="GC",
        offsets=(_GC_START_OFFSET, _GC_END_OFFSET, _GC_BASE_OFFSET, _GC_CNTL_OFFSET),
    )
    state = Vmid0State(*mm, *gc_values)
    _validate_vmid0(state)
    return state


def _poll_bit0(mmio: MmioRegion, offset: int, name: str, timeout: float) -> int:
    deadline = monotonic() + timeout
    while True:
        value = mmio.read_u32(offset)
        if value & 1:
            return value
        if monotonic() >= deadline:
            msg = f"AMD {name} bit 0 did not become 1 within {timeout:.3f} seconds"
            raise AmdTlbTimeoutError(msg)


def _require_idle_partial_boot(
    discovery: AmdDiscovery,
    session: "PciTransport",
    bars: "tuple[PciBarInfo, ...]",
    hub: str,
) -> None:
    snapshot = read_amd_state(session, discovery, bars=bars)
    if snapshot.boot_state is not BootState.AM_PARTIAL_BOOT_CANDIDATE:
        msg = (
            f"AMD {hub} TLB flush requires an idle partial-boot candidate, got "
            f"{snapshot.boot_state.value}"
        )
        raise AmdTlbStateError(msg)
    if snapshot.cp_status != 0:
        msg = f"AMD {hub} TLB flush requires idle CP state, got CP_STAT=0x{snapshot.cp_status:08X}"
        raise AmdTlbStateError(msg)
    if snapshot.gc_protection_fault_status != 0 or snapshot.mm_protection_fault_status != 0:
        msg = (
            f"AMD {hub} TLB flush requires zero protection faults, got "
            f"GC=0x{snapshot.gc_protection_fault_status:08X}, "
            f"MM=0x{snapshot.mm_protection_fault_status:08X}"
        )
        raise AmdTlbStateError(msg)


def _flush_hdp(mmio: MmioRegion, nbif: IpInstance) -> None:
    hdp_remap = mmio.read_u32(
        _register_offset(
            nbif,
            _HDP_REMAP_OFFSET,
            "BIF_BX0_REMAP_HDP_MEM_FLUSH_CNTL",
            segment=_HDP_REMAP_SEGMENT,
        )
    )
    if hdp_remap in (0, _UNIMPLEMENTED_REGISTER):
        msg = f"AMD HDP remap returned invalid flush address 0x{hdp_remap:08X}"
        raise AmdTlbStateError(msg)
    mmio.write_u32(hdp_remap & ~0x3, 0)


def _begin_flush(  # noqa: PLR0913
    session: "PciTransport",
    discovery: AmdDiscovery,
    bars: "Iterable[PciBarInfo] | None",
    timeout: float,
    hub: str,
    *,
    require_idle: bool = True,
) -> tuple[MmioRegion, IpInstance]:
    if not math.isfinite(timeout) or timeout <= 0:
        msg = f"AMD {hub} TLB flush timeout must be finite and positive, got {timeout!r}"
        raise AmdTlbStateError(msg)
    gc, mmhub = _validated_instances(discovery)
    nbif = discovery.require(NBIF_HW_ID)
    _require_version(nbif, _NBIF_6_3_1, "NBIF")
    prepared_bars = setup_pci_bars(session) if bars is None else tuple(bars)
    if require_idle:
        _require_idle_partial_boot(discovery, session, prepared_bars, hub)
    mmio = get_mmio_region(session, prepared_bars, 5)
    _flush_hdp(mmio, nbif)
    return mmio, gc if hub == "GC" else mmhub


def flush_gc_tlb(
    session: "PciTransport",
    discovery: AmdDiscovery,
    *,
    bars: "Iterable[PciBarInfo] | None" = None,
    timeout: float = _DEFAULT_TIMEOUT_SECONDS,
    require_idle: bool = True,
) -> None:
    mmio, gc = _begin_flush(session, discovery, bars, timeout, "GC", require_idle=require_idle)
    req_offset = _register_offset(gc, _GC_ENG17_REQ_OFFSET, "GCVM_INVALIDATE_ENG17_REQ")
    ack_offset = _register_offset(gc, _GC_ENG17_ACK_OFFSET, "GCVM_INVALIDATE_ENG17_ACK")
    mmio.write_u32(req_offset, _ENG17_REQ_VALUE)
    _poll_bit0(mmio, ack_offset, "GCVM_INVALIDATE_ENG17_ACK", timeout)


def flush_mm_tlb(
    session: "PciTransport",
    discovery: AmdDiscovery,
    *,
    bars: "Iterable[PciBarInfo] | None" = None,
    timeout: float = _DEFAULT_TIMEOUT_SECONDS,
    require_idle: bool = True,
) -> None:
    mmio, mmhub = _begin_flush(session, discovery, bars, timeout, "MM", require_idle=require_idle)
    sem_offset = _register_offset(mmhub, _MM_ENG17_SEM_OFFSET, "MMVM_INVALIDATE_ENG17_SEM")
    req_offset = _register_offset(mmhub, _MM_ENG17_REQ_OFFSET, "MMVM_INVALIDATE_ENG17_REQ")
    ack_offset = _register_offset(mmhub, _MM_ENG17_ACK_OFFSET, "MMVM_INVALIDATE_ENG17_ACK")
    cid2_offset = _register_offset(mmhub, _MM_CID2_OFFSET, "MMVM_L2_BANK_SELECT_RESERVED_CID2")
    acquired = False
    try:
        _poll_bit0(mmio, sem_offset, "MMVM_INVALIDATE_ENG17_SEM", timeout)
        acquired = True
        mmio.write_u32(req_offset, _ENG17_REQ_VALUE)
        _poll_bit0(mmio, ack_offset, "MMVM_INVALIDATE_ENG17_ACK", timeout)
        mmio.write_u32(sem_offset, 0)
        acquired = False
        cid2 = mmio.read_u32(cid2_offset)
        mmio.write_u32(cid2_offset, cid2 | _CID2_PRIVATE_INVALIDATION)
        mmio.read_u32(cid2_offset)
    finally:
        if acquired:
            mmio.write_u32(sem_offset, 0)
