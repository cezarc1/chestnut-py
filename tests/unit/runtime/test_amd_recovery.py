import dataclasses
import math
import sys
import types
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import pytest
from typing_extensions import override

import chestnut_runtime.amd_recovery as amd_recovery_module
import chestnut_runtime.amd_reset as amd_reset_module
from chestnut_pci.errors import ChestnutError
from chestnut_pci.pci import PciBarInfo
from chestnut_pci.usb import UsbDeviceInfo
from chestnut_pci.usb_session import PcieLinkError
from chestnut_runtime.amd_boot import AmdBootResult
from chestnut_runtime.amd_discovery import (
    GC_HW_ID,
    NBIF_HW_ID,
    SDMA0_HW_ID,
    AmdDiscovery,
    IpInstance,
    IpVersion,
)
from chestnut_runtime.amd_firmware import (
    FirmwareCatalogEntry,
    FirmwareFormatError,
    FirmwareHeader,
    FirmwareImage,
    FirmwareKind,
    FirmwareSegment,
    FirmwareSegmentRole,
)
from chestnut_runtime.amd_queue import AmdQueueStateError, clear_amd_mm_protection_fault
from chestnut_runtime.amd_recovery import (
    CHESTNUT_OWNED_ROOT_INDICES,
    CHESTNUT_SCRATCH5_MAGIC,
    DeviceRecoveryError,
    RecoveryAction,
    RecoveryReport,
    recover_amd_device,
    recover_device,
)
from chestnut_runtime.amd_state import MMHUB_HW_ID, MP0_HW_ID, MP1_HW_ID, BootState, read_amd_state
from chestnut_runtime.device_lock import (
    DeviceBusyError,
    DeviceLock,
    LockState,
    inspect_device_lock,
)
from chestnut_runtime.errors import MemoryContextError
from tests.unit.runtime import StubPciTransport

if TYPE_CHECKING:
    from pathlib import Path

    from chestnut_pci.usb_session import ReadableBuffer

_BAR0_BASE = 0x1_0000_0000
_BAR0_SIZE = 128 << 20
_BAR2_BASE = 0x2_0000_0000
_BAR2_SIZE = 8 << 20
_BAR5_BASE = 0x3_0000_0000
_BAR5_SIZE = 512 << 10

_GC_BASE0 = 0x02000
_GC_BASE1 = 0x06000
_MMHUB_BASE0 = 0x0D000
_MP0_BASE0 = 0x0E000
_MP1_BASE1 = 0x0F000
_NBIF_BASE1 = 0x10000
_NBIF_BASE2 = 0x11000
_SDMA0_BASE0 = 0x24000
_SDMA0_BASE1 = 0x28000

_ROOT_PA = 0x1000
_AM_BOOT_VERSION = 0xA000_000D
_HDP_FLUSH_TARGET = 0x7_0000

_GC_GRBM_STATUS_OFF = 3492
_GC_GRBM_SOFT_RESET_OFF = 3496
_GC_CP_STAT_OFF = 3904
_GC_FAULT_CNTL_OFF = 5580
_GC_FAULT_STATUS_OFF = 5584
_GC_VMID0_CNTL_OFF = 5668
_GC_ENG17_REQ_OFF = 5720
_GC_ENG17_ACK_OFF = 5738
_GC_VMID0_BASE_OFF = 5775
_GC_VMID0_START_OFF = 5807
_GC_VMID0_END_OFF = 5839
_GC_PFP_PC_LO_OFF = 7748
_GC_ME_PC_LO_OFF = 7749
_GC_PFP_PC_HI_OFF = 7769
_GC_ME_PC_HI_OFF = 7801
_GC_SPI_COMPUTE_RESET_OFF = 8051
_GC_CP_HQD_ACTIVE_OFF = 8107
_GC_CP_HQD_DEQUEUE_REQ_OFF = 8129

_GC1_ME_CNTL_OFF = 2051
_GC1_GRBM_GFX_CNTL_OFF = 2304
_GC1_SCRATCH_REG5_OFF = 8261
_GC1_SCRATCH_REG6_OFF = 8262
_GC1_SCRATCH_REG7_OFF = 8263
_GC1_MEC_PC_LO_OFF = 10496
_GC1_MEC_CNTL_OFF = 10500
_GC1_MEC_PC_HI_OFF = 10552
_GC1_RLC_BOOTLOAD_STATUS_OFF = 20092

_MM_FAULT_CNTL_OFF = 1260
_MM_FAULT_STATUS_OFF = 1264
_MM_CID2_OFF = 1280
_MM_FB_BASE_OFF = 1364
_MM_FB_TOP_OFF = 1365
_MM_VMID0_CNTL_OFF = 1380
_MM_ENG17_SEM_OFF = 1414
_MM_ENG17_REQ_OFF = 1432
_MM_ENG17_ACK_OFF = 1450
_MM_VMID0_BASE_OFF = 1487
_MM_VMID0_START_OFF = 1519
_MM_VMID0_END_OFF = 1551

_MP0_SOS_STATUS_OFF = 145
_MP1_MSG_OFF = 130
_MP1_PARAM_OFF = 146
_MP1_RESP_OFF = 154

_NBIF_HDP_REMAP_OFF = 301

_SDMA0_Q0_RB_CNTL_OFF = 128
_SDMA0_Q0_IB_CNTL_OFF = 137
_SDMA0_Q0_DOORBELL_OFF = 143
_SDMA0_Q0_DOORBELL_OFFSET_OFF = 145

_ME1_SELECTION = 1 << 2
_MEC_PIPE0_ACTIVE = 1 << 26
_MEC_HALT = 1 << 30
_RLC_BOOTLOAD_COMPLETE = 1 << 31
_VMID0_CNTL_DEPTH3 = 0x01FF_FC07
_START_PFN = 0x2_0000_0000
_END_PFN = 0x7_FFFF_FFFF


def _ip(hw_id: int, version: IpVersion, bases: tuple[int, ...]) -> IpInstance:
    return IpInstance(die=0, hw_id=hw_id, instance=0, version=version, bases=bases)


def _discovery() -> AmdDiscovery:
    return AmdDiscovery(
        vram_size=_BAR0_SIZE,
        discovery_offset=0,
        version=4,
        base64=True,
        instances=(
            _ip(GC_HW_ID, IpVersion(12, 0, 0), (_GC_BASE0, _GC_BASE1)),
            _ip(MMHUB_HW_ID, IpVersion(4, 1, 0), (_MMHUB_BASE0,)),
            _ip(MP0_HW_ID, IpVersion(14, 0, 2), (_MP0_BASE0,)),
            _ip(MP1_HW_ID, IpVersion(14, 0, 2), (0x01000, _MP1_BASE1)),
            _ip(NBIF_HW_ID, IpVersion(6, 3, 1), (0, _NBIF_BASE1, _NBIF_BASE2)),
            _ip(SDMA0_HW_ID, IpVersion(7, 0, 0), (_SDMA0_BASE0, _SDMA0_BASE1)),
        ),
        arch="gfx1200",
    )


def _bars() -> tuple[PciBarInfo, ...]:
    return (
        PciBarInfo(0, _BAR0_BASE, _BAR0_SIZE, prefetch=True, is_64bit=True),
        PciBarInfo(2, _BAR2_BASE, _BAR2_SIZE, prefetch=True, is_64bit=True),
        PciBarInfo(5, _BAR5_BASE, _BAR5_SIZE, prefetch=False, is_64bit=False),
    )


def _bar5_addr(base: int, reg_off: int) -> int:
    return _BAR5_BASE + (base + reg_off) * 4


def _smn_byte_addr(base: int, reg_off: int) -> int:
    return (base + reg_off) * 4


def _fake_firmware(kind: FirmwareKind, entry_address: int) -> FirmwareImage:
    header = FirmwareHeader(
        size_bytes=64,
        header_size_bytes=60,
        version_major=2,
        version_minor=0,
        ip_version_major=12,
        ip_version_minor=0,
        ucode_version=1,
        ucode_size_bytes=4,
        ucode_array_offset_bytes=60,
        crc32=0,
        ucode_feature_version=1,
    )
    segment = FirmwareSegment(role=FirmwareSegmentRole.TEXT, offset=60, data=b"\x00\x00\x00\x00")
    return FirmwareImage(kind=kind, header=header, segments=(segment,), entry_address=entry_address)


def _firmware_triplet() -> tuple[FirmwareImage, FirmwareImage, FirmwareImage]:
    return (
        _fake_firmware(FirmwareKind.PFP, 0x1000),
        _fake_firmware(FirmwareKind.ME, 0x2000),
        _fake_firmware(FirmwareKind.MEC, 0x3000),
    )


class _RecoveryFakeSession(StubPciTransport):
    def __init__(
        self,
        *,
        gc_fault_stuck: bool = False,
        mm_fault_stuck: bool = False,
        hqd_stuck: bool = False,
        smu_fail: bool = False,
    ) -> None:
        self._mem: dict[int, int] = {}
        self._smn: dict[int, int] = {}
        self._smn_index = 0
        self.gc_fault_stuck = gc_fault_stuck
        self.mm_fault_stuck = mm_fault_stuck
        self.hqd_stuck = hqd_stuck
        self.smu_fail = smu_fail
        self.closed = False
        self.writes: list[tuple[int, int]] = []
        self.smn_writes: list[tuple[int, int]] = []
        self.smn_reads: list[int] = []
        self.soft_reset_pulses: list[int] = []
        self.smu_messages: list[tuple[int, int]] = []
        self.gc_tlb_flushes = 0
        self.mm_tlb_flushes = 0
        self._banked_hqd_active = 0
        self._dequeue_written = False
        self._seed_clean_partial_boot()

    def _seed_clean_partial_boot(self) -> None:
        self.set_bar5(_GC_BASE1, _GC1_SCRATCH_REG7_OFF, _AM_BOOT_VERSION)
        self.set_bar5(_GC_BASE1, _GC1_SCRATCH_REG6_OFF, 0)
        self.set_bar5(_GC_BASE1, _GC1_SCRATCH_REG5_OFF, 0x0340_0000)
        self.set_bar5(_GC_BASE1, _GC1_RLC_BOOTLOAD_STATUS_OFF, _RLC_BOOTLOAD_COMPLETE)
        self.set_bar5(_GC_BASE1, _GC1_MEC_CNTL_OFF, _MEC_PIPE0_ACTIVE)
        self.set_bar5(_GC_BASE0, _GC_PFP_PC_LO_OFF, 0x100)
        self.set_bar5(_GC_BASE0, _GC_ME_PC_LO_OFF, 0x200)
        self.set_bar5(_GC_BASE1, _GC1_MEC_PC_LO_OFF, 0x300)

        self.set_bar5(_MMHUB_BASE0, _MM_FB_BASE_OFF, 0xF400)
        self.set_bar5(_MMHUB_BASE0, _MM_FB_TOP_OFF, 0xF800)
        self.set_bar5_pair(_MMHUB_BASE0, _MM_VMID0_START_OFF, _START_PFN)
        self.set_bar5_pair(_MMHUB_BASE0, _MM_VMID0_END_OFF, _END_PFN)
        self.set_bar5_pair(_MMHUB_BASE0, _MM_VMID0_BASE_OFF, _ROOT_PA | 1)
        self.set_bar5(_MMHUB_BASE0, _MM_VMID0_CNTL_OFF, _VMID0_CNTL_DEPTH3)
        self.set_bar5(_MMHUB_BASE0, _MM_ENG17_SEM_OFF, 1)
        self.set_bar5(_MMHUB_BASE0, _MM_ENG17_ACK_OFF, 1)

        self.set_bar5_pair(_GC_BASE0, _GC_VMID0_START_OFF, _START_PFN)
        self.set_bar5_pair(_GC_BASE0, _GC_VMID0_END_OFF, _END_PFN)
        self.set_bar5_pair(_GC_BASE0, _GC_VMID0_BASE_OFF, _ROOT_PA | 1)
        self.set_bar5(_GC_BASE0, _GC_VMID0_CNTL_OFF, _VMID0_CNTL_DEPTH3)
        self.set_bar5(_GC_BASE0, _GC_ENG17_ACK_OFF, 1)

        self.set_bar5(_NBIF_BASE2, _NBIF_HDP_REMAP_OFF, _HDP_FLUSH_TARGET)

    def set_bar5(self, base: int, reg_off: int, value: int) -> None:
        self._store_bytes(_bar5_addr(base, reg_off), (value & 0xFFFF_FFFF).to_bytes(4, "little"))

    def get_bar5(self, base: int, reg_off: int) -> int:
        return int.from_bytes(self._load_bytes(_bar5_addr(base, reg_off), 4), "little")

    def set_bar5_pair(self, base: int, lo_off: int, value: int) -> None:
        self.set_bar5(base, lo_off, value & 0xFFFF_FFFF)
        self.set_bar5(base, lo_off + 1, (value >> 32) & 0xFFFF_FFFF)

    def set_smn(self, base: int, reg_off: int, value: int) -> None:
        self._smn[_smn_byte_addr(base, reg_off)] = value & 0xFFFF_FFFF

    def get_smn(self, base: int, reg_off: int) -> int:
        return self._smn.get(_smn_byte_addr(base, reg_off), 0)

    def set_root_entry(self, index: int, value: int) -> None:
        self._store_bytes(_BAR0_BASE + _ROOT_PA + index * 8, value.to_bytes(8, "little"))

    def get_root_entry(self, index: int) -> int:
        return int.from_bytes(self._load_bytes(_BAR0_BASE + _ROOT_PA + index * 8, 8), "little")

    def set_banked_compute_hqd_active(self, value: int) -> None:
        self._banked_hqd_active = value

    def _store_bytes(self, address: int, payload: bytes) -> None:
        for idx, byte in enumerate(payload):
            self._mem[address + idx] = byte

    def _load_bytes(self, address: int, size: int) -> bytes:
        return bytes(self._mem.get(address + idx, 0) for idx in range(size))

    @override
    def close(self) -> None:
        self.closed = True

    @override
    def pcie_mem_read(self, address: int, size: int) -> bytes:
        rsmu_data_addr = _bar5_addr(_NBIF_BASE1, 1)
        if address == rsmu_data_addr and size == 4:
            self.smn_reads.append(self._smn_index)
            return self._smn.get(self._smn_index, 0).to_bytes(4, "little")
        hqd_active_addr = _bar5_addr(_GC_BASE0, _GC_CP_HQD_ACTIVE_OFF)
        if address == hqd_active_addr and size == 4:
            grbm_sel = self.get_bar5(_GC_BASE1, _GC1_GRBM_GFX_CNTL_OFF)
            if grbm_sel == _ME1_SELECTION:
                return self._banked_hqd_active.to_bytes(4, "little")
        return self._load_bytes(address, size)

    def _on_smn_index(self, value: int) -> None:
        self._smn_index = value

    def _on_smn_data(self, value: int) -> None:
        self._smn[self._smn_index] = value
        self.smn_writes.append((self._smn_index, value))

    def _on_soft_reset(self, value: int) -> None:
        self.soft_reset_pulses.append(value)

    def _on_gc_fault_cntl(self, value: int) -> None:
        if (value & 1) and not self.gc_fault_stuck:
            self.set_bar5(_GC_BASE0, _GC_FAULT_STATUS_OFF, 0)

    def _on_mm_fault_cntl(self, value: int) -> None:
        if (value & 1) and not self.mm_fault_stuck:
            self.set_bar5(_MMHUB_BASE0, _MM_FAULT_STATUS_OFF, 0)

    def _on_hqd_dequeue(self, value: int) -> None:
        if value == 2 and self.get_bar5(_GC_BASE1, _GC1_GRBM_GFX_CNTL_OFF) == _ME1_SELECTION:
            self._dequeue_written = True

    def _on_spi_compute_reset(self, value: int) -> None:
        if (
            value == 1
            and self.get_bar5(_GC_BASE1, _GC1_GRBM_GFX_CNTL_OFF) == _ME1_SELECTION
            and self._dequeue_written
            and not self.hqd_stuck
        ):
            self._banked_hqd_active = 0

    def _on_smu_msg(self, value: int) -> None:
        param = self.get_bar5(_MP1_BASE1, _MP1_PARAM_OFF)
        self.smu_messages.append((value, param))
        self.set_bar5(_MP1_BASE1, _MP1_RESP_OFF, 0xFF if self.smu_fail else 1)

    def _on_gc_tlb_req(self, _value: int) -> None:
        self.gc_tlb_flushes += 1
        self.set_bar5(_GC_BASE0, _GC_ENG17_ACK_OFF, 1)

    def _on_mm_tlb_req(self, _value: int) -> None:
        self.mm_tlb_flushes += 1
        self.set_bar5(_MMHUB_BASE0, _MM_ENG17_ACK_OFF, 1)

    def _on_mm_tlb_sem(self, value: int) -> None:
        if value == 0:
            self.set_bar5(_MMHUB_BASE0, _MM_ENG17_SEM_OFF, 1)

    @override
    def pcie_mem_write(self, address: int, data: "ReadableBuffer") -> None:
        payload = self._to_bytes(data)
        self._store_bytes(address, payload)
        if len(payload) != 4:
            return
        value = int.from_bytes(payload, "little")
        self.writes.append((address, value))
        handlers = {
            _bar5_addr(_NBIF_BASE1, 0): self._on_smn_index,
            _bar5_addr(_NBIF_BASE1, 1): self._on_smn_data,
            _bar5_addr(_GC_BASE0, _GC_GRBM_SOFT_RESET_OFF): self._on_soft_reset,
            _bar5_addr(_GC_BASE0, _GC_FAULT_CNTL_OFF): self._on_gc_fault_cntl,
            _bar5_addr(_MMHUB_BASE0, _MM_FAULT_CNTL_OFF): self._on_mm_fault_cntl,
            _bar5_addr(_GC_BASE0, _GC_CP_HQD_DEQUEUE_REQ_OFF): self._on_hqd_dequeue,
            _bar5_addr(_GC_BASE0, _GC_SPI_COMPUTE_RESET_OFF): self._on_spi_compute_reset,
            _bar5_addr(_MP1_BASE1, _MP1_MSG_OFF): self._on_smu_msg,
            _bar5_addr(_GC_BASE0, _GC_ENG17_REQ_OFF): self._on_gc_tlb_req,
            _bar5_addr(_MMHUB_BASE0, _MM_ENG17_REQ_OFF): self._on_mm_tlb_req,
            _bar5_addr(_MMHUB_BASE0, _MM_ENG17_SEM_OFF): self._on_mm_tlb_sem,
        }
        handler = handlers.get(address)
        if handler is not None:
            handler(value)


def test_mm_fault_recovery_rmw_verifies_mm_and_never_touches_gc() -> None:
    fake = _RecoveryFakeSession()
    fake.set_bar5(_MMHUB_BASE0, _MM_FAULT_STATUS_OFF, 0xDEAD_0001)
    fake.set_bar5(_MMHUB_BASE0, _MM_FAULT_CNTL_OFF, 0x0000_00A0)
    fake.set_bar5(_GC_BASE0, _GC_FAULT_STATUS_OFF, 0xBEEF_0002)
    fake.writes.clear()

    clear_amd_mm_protection_fault(fake, _discovery(), bars=_bars())

    assert fake.get_bar5(_MMHUB_BASE0, _MM_FAULT_STATUS_OFF) == 0
    assert fake.get_bar5(_GC_BASE0, _GC_FAULT_STATUS_OFF) == 0xBEEF_0002
    assert fake.writes == [(_bar5_addr(_MMHUB_BASE0, _MM_FAULT_CNTL_OFF), 0x0000_00A1)]


@pytest.mark.parametrize(
    ("setup_kind", "match"),
    [
        ("hqd_active", "HQD.*inactive"),
        ("cp_busy", "idle CP"),
        ("zero_fault", "known nonzero MM protection fault"),
        ("unimplemented_fault", "returned 0xFFFFFFFF"),
        ("stuck_fault", "did not clear"),
        ("bad_arch", "gfx1200"),
        ("bad_mmhub_version", "MMHUB version"),
        ("missing_mmhub_base", "MMHUB base segment 0"),
    ],
)
def test_mm_fault_recovery_guards_reject_invalid_or_stuck_states(
    setup_kind: str,
    match: str,
) -> None:
    fake = _RecoveryFakeSession(mm_fault_stuck=setup_kind == "stuck_fault")
    fake.set_bar5(_MMHUB_BASE0, _MM_FAULT_STATUS_OFF, 0x11)
    disc = _discovery()

    if setup_kind == "hqd_active":
        fake.set_bar5(_GC_BASE0, _GC_CP_HQD_ACTIVE_OFF, 1)
    elif setup_kind == "cp_busy":
        fake.set_bar5(_GC_BASE0, _GC_CP_STAT_OFF, 0x4)
    elif setup_kind == "zero_fault":
        fake.set_bar5(_MMHUB_BASE0, _MM_FAULT_STATUS_OFF, 0)
    elif setup_kind == "unimplemented_fault":
        fake.set_bar5(_MMHUB_BASE0, _MM_FAULT_STATUS_OFF, 0xFFFF_FFFF)
    elif setup_kind == "bad_arch":
        disc = replace(disc, arch="gfx1100")
    elif setup_kind == "bad_mmhub_version":
        disc = replace(
            disc,
            instances=tuple(
                replace(ip, version=IpVersion(3, 0, 0)) if ip.hw_id == MMHUB_HW_ID else ip
                for ip in disc.instances
            ),
        )
    elif setup_kind == "missing_mmhub_base":
        disc = replace(
            disc,
            instances=tuple(
                replace(ip, bases=()) if ip.hw_id == MMHUB_HW_ID else ip for ip in disc.instances
            ),
        )

    with pytest.raises(AmdQueueStateError, match=match):
        clear_amd_mm_protection_fault(fake, disc, bars=_bars())


def test_recovery_types_and_ip_timeout_validation() -> None:
    assert CHESTNUT_SCRATCH5_MAGIC == 0x43485354
    assert CHESTNUT_OWNED_ROOT_INDICES == (160, 162, 163)
    assert issubclass(DeviceRecoveryError, MemoryContextError)
    assert issubclass(DeviceRecoveryError, ChestnutError)

    report = RecoveryReport(
        recovered=True,
        boot_state_before=BootState.AM_DIRTY,
        boot_state_after=BootState.AM_PARTIAL_BOOT_CANDIDATE,
        actions=(RecoveryAction.CLEARED_SCRATCH6,),
        cleared_root_indices=(160,),
        saved_scratch_reg5=0x1234,
    )
    assert not hasattr(report, "__dict__")
    recovered_attr = "recovered"
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(report, recovered_attr, False)

    fake = _RecoveryFakeSession()
    disc = _discovery()

    bad_bool_timeout: Any = True
    with pytest.raises(TypeError, match="numeric"):
        recover_amd_device(fake, disc, bars=_bars(), timeout=bad_bool_timeout)
    for bad_timeout in (0.0, -1.0, math.nan, math.inf):
        with pytest.raises(DeviceRecoveryError, match="timeout"):
            recover_amd_device(fake, disc, bars=_bars(), timeout=bad_timeout)

    bad_reg5_values: tuple[Any, ...] = (-1, 0x1_0000_0000, True)
    for bad_reg5 in bad_reg5_values:
        with pytest.raises(DeviceRecoveryError, match="saved_scratch_reg5"):
            recover_amd_device(
                fake,
                disc,
                bars=_bars(),
                saved_scratch_reg5=bad_reg5,
            )

    bad_arch = replace(disc, arch="gfx1100")
    with pytest.raises(DeviceRecoveryError, match="gfx1200"):
        recover_amd_device(fake, bad_arch, bars=_bars())

    for hw_id, bad_ver in (
        (GC_HW_ID, IpVersion(11, 0, 0)),
        (MMHUB_HW_ID, IpVersion(3, 0, 0)),
        (NBIF_HW_ID, IpVersion(6, 0, 0)),
        (SDMA0_HW_ID, IpVersion(6, 0, 0)),
        (MP0_HW_ID, IpVersion(13, 0, 0)),
    ):
        bad_disc = replace(
            disc,
            instances=tuple(
                replace(ip, version=bad_ver) if ip.hw_id == hw_id else ip for ip in disc.instances
            ),
        )
        with pytest.raises(DeviceRecoveryError, match="AMD recovery requires"):
            recover_amd_device(fake, bad_disc, bars=_bars())


def test_recover_amd_device_unknown_boot_state_cold_boots_or_refuses_live_psp(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _RecoveryFakeSession()
    fake.set_bar5(_GC_BASE1, _GC1_SCRATCH_REG7_OFF, 0)
    fake.set_bar5(_MP0_BASE0, _MP0_SOS_STATUS_OFF, 0)

    def _fake_cold_boot(
        session: _RecoveryFakeSession,
        discovery: AmdDiscovery,
        *,
        bars: object = None,
        timeout: float = 10.0,
    ) -> AmdBootResult:
        del discovery, bars, timeout
        session.set_bar5(_GC_BASE1, _GC1_SCRATCH_REG7_OFF, _AM_BOOT_VERSION)
        session.set_bar5(_GC_BASE1, _GC1_SCRATCH_REG6_OFF, 0)
        return AmdBootResult(root_physical_address=0, tmr_size=0x0340_0000, mc_base=0xF4_0000_0000)

    monkeypatch.setattr(amd_recovery_module, "cold_boot_amd", _fake_cold_boot)

    report = recover_amd_device(fake, _discovery(), bars=_bars(), allow_cold_boot=True)
    assert report == RecoveryReport(
        recovered=True,
        boot_state_before=BootState.UNKNOWN,
        boot_state_after=BootState.AM_PARTIAL_BOOT_CANDIDATE,
        actions=(RecoveryAction.COLD_BOOT,),
        cleared_root_indices=(),
        saved_scratch_reg5=0,
    )

    fake.set_bar5(_GC_BASE1, _GC1_SCRATCH_REG7_OFF, 0)
    with pytest.raises(DeviceRecoveryError, match="allow_cold_boot=False"):
        recover_amd_device(fake, _discovery(), bars=_bars(), allow_cold_boot=False)

    fake.set_bar5(_MP0_BASE0, _MP0_SOS_STATUS_OFF, 0x8000_00FF)
    with pytest.raises(DeviceRecoveryError, match="psp_sos_status"):
        recover_amd_device(fake, _discovery(), bars=_bars(), allow_cold_boot=True)


def test_recover_amd_device_clean_partial_boot_is_noop_and_ignores_non_gui_grbm_bits() -> None:
    fake = _RecoveryFakeSession()
    # Non-GUI status bit (bit 12) set while GUI_ACTIVE (bit 31) == 0 must NOT block idle check.
    fake.set_bar5(_GC_BASE0, _GC_GRBM_STATUS_OFF, 0x0000_1000)
    fake.set_root_entry(0, 0xAAAA_0001)
    fake.set_root_entry(161, 0xBBBB_0001)
    fake.set_root_entry(511, 0xCCCC_0001)
    fake.writes.clear()

    report = recover_amd_device(fake, _discovery(), bars=_bars())

    assert report == RecoveryReport(
        recovered=True,
        boot_state_before=BootState.AM_PARTIAL_BOOT_CANDIDATE,
        boot_state_after=BootState.AM_PARTIAL_BOOT_CANDIDATE,
        actions=(),
        cleared_root_indices=(),
        saved_scratch_reg5=0,
    )
    assert fake.soft_reset_pulses == []
    assert fake.gc_tlb_flushes == 0
    assert fake.mm_tlb_flushes == 0
    assert fake.get_bar5(_GC_BASE1, _GC1_GRBM_GFX_CNTL_OFF) == 0
    assert fake.get_root_entry(0) == 0xAAAA_0001
    assert fake.get_root_entry(161) == 0xBBBB_0001
    assert fake.get_root_entry(511) == 0xCCCC_0001


def test_recover_amd_device_full_4_step_sequence_with_smn_indirect_sdma0(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(amd_recovery_module.time, "sleep", lambda _s: None)
    monkeypatch.setattr(amd_reset_module, "sleep", lambda _s: None)

    fake = _RecoveryFakeSession()
    # Step 1: SDMA0 active above 512 KiB BAR5 (requires NBIF BIF_RSMU SMN indirect IO).
    fake.set_smn(_SDMA0_BASE0, _SDMA0_Q0_RB_CNTL_OFF, 0x0084_1801)
    fake.set_smn(_SDMA0_BASE0, _SDMA0_Q0_IB_CNTL_OFF, 0x0000_0001)
    fake.set_smn(_SDMA0_BASE0, _SDMA0_Q0_DOORBELL_OFF, 1 << 28)
    fake.set_smn(_SDMA0_BASE0, _SDMA0_Q0_DOORBELL_OFFSET_OFF, 0x0000_0800)

    # Step 2: Banked ME1/PIPE0/QUEUE0 HQD active.
    fake.set_banked_compute_hqd_active(1)

    # Step 3: GC & MM faults, dirty SCRATCH_REG6, halted MEC, and magic SCRATCH_REG5.
    fake.set_bar5(_GC_BASE0, _GC_FAULT_STATUS_OFF, 0x101)
    fake.set_bar5(_MMHUB_BASE0, _MM_FAULT_STATUS_OFF, 0x202)
    fake.set_bar5(_GC_BASE1, _GC1_SCRATCH_REG6_OFF, 1)
    fake.set_bar5(_GC_BASE1, _GC1_SCRATCH_REG5_OFF, CHESTNUT_SCRATCH5_MAGIC)
    fake.set_bar5(_GC_BASE1, _GC1_MEC_CNTL_OFF, _MEC_HALT)

    # Step 4: Owned roots (160, 162, 163) & non-owned roots (0, 161, 511).
    fake.set_root_entry(0, 0x1111_0001)
    fake.set_root_entry(160, 0x7000_0001)
    fake.set_root_entry(161, 0x2222_0001)
    fake.set_root_entry(162, 0)
    fake.set_root_entry(163, 0x7180_0001)
    fake.set_root_entry(511, 0x9999_0001)

    report = recover_amd_device(
        fake,
        _discovery(),
        bars=_bars(),
        saved_scratch_reg5=0x0340_0000,
        firmware=_firmware_triplet(),
    )

    assert report == RecoveryReport(
        recovered=True,
        boot_state_before=BootState.AM_DIRTY,
        boot_state_after=BootState.AM_PARTIAL_BOOT_CANDIDATE,
        actions=(
            RecoveryAction.RESET_SDMA0,
            RecoveryAction.DEACTIVATED_HQD,
            RecoveryAction.CLEARED_GC_FAULT,
            RecoveryAction.CLEARED_MM_FAULT,
            RecoveryAction.CLEARED_SCRATCH6,
            RecoveryAction.RESET_MEC,
            RecoveryAction.RESTORED_CLOCKS,
            RecoveryAction.CLEARED_ROOT_ENTRIES,
            RecoveryAction.FLUSHED_TLBS,
            RecoveryAction.CLEARED_SCRATCH5,
        ),
        cleared_root_indices=(160, 163),
        saved_scratch_reg5=0x0340_0000,
    )
    assert fake.smn_reads
    assert fake.get_smn(_SDMA0_BASE0, _SDMA0_Q0_RB_CNTL_OFF) & 1 == 0
    assert fake.get_smn(_SDMA0_BASE0, _SDMA0_Q0_IB_CNTL_OFF) & 1 == 0
    assert fake.get_smn(_SDMA0_BASE0, _SDMA0_Q0_DOORBELL_OFF) & (1 << 28) == 0
    assert fake.get_smn(_SDMA0_BASE0, _SDMA0_Q0_DOORBELL_OFFSET_OFF) == 0
    assert fake.soft_reset_pulses == [1 << 23, 0]
    assert fake.get_bar5(_GC_BASE1, _GC1_GRBM_GFX_CNTL_OFF) == 0
    assert fake.get_bar5(_GC_BASE1, _GC1_MEC_CNTL_OFF) & _MEC_PIPE0_ACTIVE == _MEC_PIPE0_ACTIVE
    assert fake.get_bar5(_GC_BASE1, _GC1_MEC_CNTL_OFF) & _MEC_HALT == 0
    assert fake.get_bar5(_GC_BASE1, _GC1_SCRATCH_REG5_OFF) == 0x0340_0000
    assert fake.get_root_entry(160) == 0
    assert fake.get_root_entry(162) == 0
    assert fake.get_root_entry(163) == 0
    assert fake.get_root_entry(0) == 0x1111_0001
    assert fake.get_root_entry(161) == 0x2222_0001
    assert fake.get_root_entry(511) == 0x9999_0001
    assert fake.mm_tlb_flushes == 1
    assert fake.gc_tlb_flushes == 1
    assert read_amd_state(fake, _discovery(), bars=_bars()).boot_state is (
        BootState.AM_PARTIAL_BOOT_CANDIDATE
    )


def test_recover_amd_device_firmware_fallback_smu_tolerance_and_magic_scratch5_sanitization(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: "Path",
) -> None:
    monkeypatch.setattr(amd_recovery_module.time, "sleep", lambda _s: None)
    monkeypatch.setattr(amd_reset_module, "sleep", lambda _s: None)
    monkeypatch.setattr(amd_recovery_module, "default_firmware_cache_dir", lambda: tmp_path)

    # Create a corrupt cached PFP file to verify fallback from local_path to remote load_firmware.
    (tmp_path / "gc_12_0_0_pfp.bin").write_bytes(b"corrupt")
    fw_by_kind = {
        FirmwareKind.PFP: _fake_firmware(FirmwareKind.PFP, 0x1000),
        FirmwareKind.ME: _fake_firmware(FirmwareKind.ME, 0x2000),
        FirmwareKind.MEC: _fake_firmware(FirmwareKind.MEC, 0x3000),
    }
    calls: list[tuple[FirmwareKind, Path | None]] = []

    def _stub_load_firmware(
        entry: FirmwareCatalogEntry,
        *,
        local_path: "str | Path | None" = None,
        timeout: float = 30.0,
    ) -> FirmwareImage:
        del timeout
        resolved = None if local_path is None else tmp_path / entry.filename
        calls.append((entry.kind, resolved))
        if local_path is not None:
            msg = "corrupt local cache"
            raise FirmwareFormatError(msg)
        return fw_by_kind[entry.kind]

    monkeypatch.setattr(amd_recovery_module, "load_firmware", _stub_load_firmware)

    fake = _RecoveryFakeSession(smu_fail=True)
    fake.set_bar5(_GC_BASE1, _GC1_SCRATCH_REG5_OFF, CHESTNUT_SCRATCH5_MAGIC)
    fake.set_bar5(_GC_BASE0, _GC_PFP_PC_LO_OFF, 0)

    report = recover_amd_device(
        fake,
        _discovery(),
        bars=_bars(),
        timeout=0.05,
        saved_scratch_reg5=CHESTNUT_SCRATCH5_MAGIC,
    )

    assert RecoveryAction.RESET_MEC in report.actions
    assert RecoveryAction.RESTORED_CLOCKS not in report.actions
    assert RecoveryAction.FLUSHED_TLBS in report.actions
    assert RecoveryAction.CLEARED_SCRATCH5 in report.actions
    assert report.saved_scratch_reg5 == 0
    assert fake.get_bar5(_GC_BASE1, _GC1_SCRATCH_REG5_OFF) == 0
    assert calls[0] == (FirmwareKind.PFP, tmp_path / "gc_12_0_0_pfp.bin")
    assert calls[1] == (FirmwareKind.PFP, None)


@pytest.mark.parametrize("stuck_mode", ["hqd", "cp_stat", "gui_active"])
def test_recover_amd_device_hqd_or_engine_idle_timeout_aborts_before_page_tables(
    monkeypatch: pytest.MonkeyPatch,
    stuck_mode: str,
) -> None:
    clock = [100.0]

    def _advance_clock(_seconds: float) -> None:
        clock[0] += 0.02

    monkeypatch.setattr(amd_recovery_module.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(amd_recovery_module.time, "sleep", _advance_clock)

    fake = _RecoveryFakeSession(hqd_stuck=stuck_mode == "hqd")
    fake.set_root_entry(160, 0x7000_0001)
    fake.set_root_entry(162, 0x7100_0001)
    fake.set_root_entry(163, 0x7180_0001)

    if stuck_mode == "hqd":
        fake.set_banked_compute_hqd_active(1)
    elif stuck_mode == "cp_stat":
        fake.set_bar5(_GC_BASE0, _GC_CP_STAT_OFF, 0x1)
    else:
        fake.set_bar5(_GC_BASE0, _GC_GRBM_STATUS_OFF, 1 << 31)

    with pytest.raises(DeviceRecoveryError, match=r"within 0\.050 seconds"):
        recover_amd_device(fake, _discovery(), bars=_bars(), timeout=0.05)

    assert fake.get_bar5(_GC_BASE1, _GC1_GRBM_GFX_CNTL_OFF) == 0
    assert fake.get_root_entry(160) == 0x7000_0001
    assert fake.get_root_entry(162) == 0x7100_0001
    assert fake.get_root_entry(163) == 0x7180_0001
    assert fake.mm_tlb_flushes == 0
    assert fake.gc_tlb_flushes == 0


def test_recover_device_usb_lock_and_bridge_reset_paths(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: "Path",
) -> None:
    dev1 = UsbDeviceInfo(0xADD1, 0x0001, 1, 5, "Chestnut")
    fake = _RecoveryFakeSession()
    fake.set_bar5(_GC_BASE1, _GC1_SCRATCH_REG5_OFF, CHESTNUT_SCRATCH5_MAGIC)

    crashed = DeviceLock.acquire(dev1, lock_dir=tmp_path)
    crashed.update_saved_scratch_reg5(0x0340_0000)
    crashed.release(clean=False)

    monkeypatch.setattr(amd_recovery_module, "discover_usb_devices", lambda: ())
    with pytest.raises(DeviceRecoveryError, match="No Chestnut USB adapter"):
        recover_device(lock_dir=tmp_path)

    monkeypatch.setattr(amd_recovery_module, "discover_usb_devices", lambda: (dev1,))
    monkeypatch.setattr(amd_recovery_module, "open_usb_session", lambda _dev: fake)
    monkeypatch.setattr(amd_recovery_module, "setup_pci_bars", lambda _s: _bars())
    monkeypatch.setattr(amd_recovery_module, "discover_amd", lambda _s, **_kw: _discovery())

    report = recover_device(lock_dir=tmp_path)
    assert report.recovered is True
    assert report.saved_scratch_reg5 == 0x0340_0000
    assert fake.closed is True
    assert inspect_device_lock(dev1, lock_dir=tmp_path).state is LockState.FREE

    fake_fail = _RecoveryFakeSession(hqd_stuck=True)
    fake_fail.set_banked_compute_hqd_active(1)
    monkeypatch.setattr(amd_recovery_module, "open_usb_session", lambda _dev: fake_fail)
    with pytest.raises(DeviceRecoveryError):
        recover_device(dev1, timeout=0.005, lock_dir=tmp_path)
    assert fake_fail.closed is True
    assert inspect_device_lock(dev1, lock_dir=tmp_path).state is LockState.DIRTY

    held = DeviceLock.acquire(dev1, lock_dir=tmp_path)
    try:
        orig_acquire = DeviceLock.acquire

        def _busy_acquire(
            cls: type[DeviceLock],
            info: UsbDeviceInfo,
            *,
            lock_dir: "str | Path | None" = None,
        ) -> DeviceLock:
            del cls, lock_dir
            raise DeviceBusyError(
                device_id="usb-1-5",
                location=info.location,
                lock_path=tmp_path / "usb-1-5.lock",
                owner=held.metadata,
            )

        monkeypatch.setattr(DeviceLock, "acquire", classmethod(_busy_acquire))
        with pytest.raises(DeviceBusyError):
            recover_device(dev1, lock_dir=tmp_path)
        monkeypatch.setattr(DeviceLock, "acquire", orig_acquire)
    finally:
        held.release(clean=True)


def test_recover_device_with_no_card_in_the_slot_leaves_the_lock_as_it_found_it(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: "Path",
) -> None:
    dev1 = UsbDeviceInfo(0xADD1, 0x0001, 1, 5, "Chestnut")
    fake = _RecoveryFakeSession()
    monkeypatch.setattr(amd_recovery_module, "open_usb_session", lambda _dev: fake)

    def link_down(_session: object) -> tuple[PciBarInfo, ...]:
        raise PcieLinkError(0x00)

    monkeypatch.setattr(amd_recovery_module, "setup_pci_bars", link_down)

    with pytest.raises(DeviceRecoveryError, match=r"LTSSM=0x00"):
        recover_device(dev1, lock_dir=tmp_path)
    assert fake.closed is True
    # Nothing on the GPU was touched, so there is no new crash for the next open to recover.
    assert inspect_device_lock(dev1, lock_dir=tmp_path).state is LockState.FREE

    crashed = DeviceLock.acquire(dev1, lock_dir=tmp_path)
    crashed.update_saved_scratch_reg5(0x0340_0000)
    crashed.release(clean=False)
    with pytest.raises(DeviceRecoveryError, match=r"LTSSM=0x00"):
        recover_device(dev1, lock_dir=tmp_path)
    still_dirty = inspect_device_lock(dev1, lock_dir=tmp_path)
    assert still_dirty.state is LockState.DIRTY
    assert still_dirty.owner is not None
    assert still_dirty.owner.saved_scratch_reg5 == 0x0340_0000


def test_recover_device_bridge_reset_reenumeration_and_lazy_uart(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: "Path",
) -> None:
    dev1 = UsbDeviceInfo(0xADD1, 0x0001, 1, 5, "Chestnut")
    dev2 = UsbDeviceInfo(0xADD1, 0x0001, 1, 6, "Chestnut")
    cold_boot_fake = _RecoveryFakeSession()
    monkeypatch.setattr(amd_recovery_module, "open_usb_session", lambda _dev: cold_boot_fake)
    monkeypatch.setattr(amd_recovery_module, "setup_pci_bars", lambda _s: _bars())
    monkeypatch.setattr(amd_recovery_module, "discover_amd", lambda _s, **_kw: _discovery())

    def _fake_cold_boot(
        session: _RecoveryFakeSession,
        discovery: AmdDiscovery,
        *,
        bars: object = None,
        timeout: float = 10.0,
    ) -> AmdBootResult:
        del discovery, bars, timeout
        session.set_bar5(_GC_BASE1, _GC1_SCRATCH_REG7_OFF, _AM_BOOT_VERSION)
        session.set_bar5(_GC_BASE1, _GC1_SCRATCH_REG6_OFF, 0)
        return AmdBootResult(root_physical_address=0, tmr_size=0x0340_0000, mc_base=0xF4_0000_0000)

    monkeypatch.setattr(amd_recovery_module, "cold_boot_amd", _fake_cold_boot)

    cold_boot_fake.set_bar5(_GC_BASE1, _GC1_SCRATCH_REG7_OFF, 0)
    same_id_report = recover_device(
        dev1,
        reset_bridge=True,
        lock_dir=tmp_path,
        bridge_resetter=lambda: dev1,
    )
    assert same_id_report.actions == (RecoveryAction.BRIDGE_RESET, RecoveryAction.COLD_BOOT)
    assert inspect_device_lock(dev1, lock_dir=tmp_path).state is LockState.FREE

    monkeypatch.setattr(amd_recovery_module, "discover_usb_devices", lambda: ())
    cold_boot_fake.set_bar5(_GC_BASE1, _GC1_SCRATCH_REG7_OFF, 0)
    wedged_report = recover_device(
        None,
        reset_bridge=True,
        lock_dir=tmp_path,
        bridge_resetter=lambda: dev1,
    )
    assert wedged_report.actions == (RecoveryAction.BRIDGE_RESET, RecoveryAction.COLD_BOOT)
    assert inspect_device_lock(dev1, lock_dir=tmp_path).state is LockState.FREE

    monkeypatch.setattr(amd_recovery_module, "discover_usb_devices", lambda: (dev1,))
    cold_boot_fake.set_bar5(_GC_BASE1, _GC1_SCRATCH_REG7_OFF, 0)
    changed_id_report = recover_device(
        None,
        reset_bridge=True,
        lock_dir=tmp_path,
        bridge_resetter=lambda: dev2,
    )
    assert changed_id_report.actions == (RecoveryAction.BRIDGE_RESET, RecoveryAction.COLD_BOOT)
    assert inspect_device_lock(dev1, lock_dir=tmp_path).state is LockState.FREE
    assert inspect_device_lock(dev2, lock_dir=tmp_path).state is LockState.FREE

    fake_uart_mod = types.ModuleType("chestnut_pci.debug_uart")
    monkeypatch.setattr(fake_uart_mod, "reset_chestnut_bridge", lambda: dev1, raising=False)
    monkeypatch.setitem(sys.modules, "chestnut_pci.debug_uart", fake_uart_mod)
    cold_boot_fake.set_bar5(_GC_BASE1, _GC1_SCRATCH_REG7_OFF, 0)
    lazy_report = recover_device(dev1, reset_bridge=True, lock_dir=tmp_path)
    assert lazy_report.actions == (RecoveryAction.BRIDGE_RESET, RecoveryAction.COLD_BOOT)


def test_recover_device_bridge_reset_warm_gpu_ep0_wedge_and_disconnect(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: "Path",
) -> None:
    dev1 = UsbDeviceInfo(0xADD1, 0x0001, 1, 5, "Chestnut")
    dev2 = UsbDeviceInfo(0xADD1, 0x0001, 1, 6, "Chestnut")
    fake = _RecoveryFakeSession()
    monkeypatch.setattr(amd_recovery_module, "open_usb_session", lambda _dev: fake)
    monkeypatch.setattr(amd_recovery_module, "discover_amd", lambda _s, **_kw: _discovery())
    monkeypatch.setattr(amd_recovery_module.time, "sleep", lambda _s: None)

    link_attempts = [0]

    def _flaky_setup_bars(_s: object) -> tuple[PciBarInfo, ...]:
        link_attempts[0] += 1
        if link_attempts[0] == 1:
            msg = "PCIe LTSSM training"
            raise ChestnutError(msg)
        return _bars()

    monkeypatch.setattr(amd_recovery_module, "setup_pci_bars", _flaky_setup_bars)
    fake.set_bar5(_GC_BASE1, _GC1_SCRATCH_REG7_OFF, _AM_BOOT_VERSION)
    fake.set_bar5(_GC_BASE1, _GC1_SCRATCH_REG5_OFF, CHESTNUT_SCRATCH5_MAGIC)
    warm_gpu_report = recover_device(
        dev1,
        reset_bridge=True,
        lock_dir=tmp_path,
        bridge_resetter=lambda: dev1,
    )
    assert link_attempts[0] == 2
    assert warm_gpu_report.actions == (
        RecoveryAction.BRIDGE_RESET,
        RecoveryAction.RESTORED_CLOCKS,
        RecoveryAction.FLUSHED_TLBS,
        RecoveryAction.CLEARED_SCRATCH5,
    )
    assert warm_gpu_report.boot_state_after is BootState.AM_PARTIAL_BOOT_CANDIDATE

    def _ep0_wedged_discover() -> tuple[UsbDeviceInfo, ...]:
        op = "libusb_get_string_descriptor_ascii"
        raise amd_recovery_module.LibUsbError(op, -7)

    monkeypatch.setattr(amd_recovery_module, "discover_usb_devices", _ep0_wedged_discover)
    monkeypatch.setattr(amd_recovery_module, "setup_pci_bars", lambda _s: _bars())
    ep0_wedged_report = recover_device(
        None,
        reset_bridge=True,
        lock_dir=tmp_path,
        bridge_resetter=lambda: dev1,
    )
    assert RecoveryAction.BRIDGE_RESET in ep0_wedged_report.actions

    disconnect_attempts = [0]

    def _disconnected_setup_bars(_s: object) -> tuple[PciBarInfo, ...]:
        disconnect_attempts[0] += 1
        op = "libusb_control_transfer"
        raise amd_recovery_module.DeviceDisconnectedError(op, -4)

    monkeypatch.setattr(amd_recovery_module, "discover_usb_devices", lambda: (dev1,))
    monkeypatch.setattr(amd_recovery_module, "setup_pci_bars", _disconnected_setup_bars)
    crashed_lock = DeviceLock.acquire(dev1, lock_dir=tmp_path)
    crashed_lock.update_saved_scratch_reg5(0x0340_0000)
    crashed_lock.release(clean=False)
    with pytest.raises(DeviceRecoveryError):
        recover_device(
            None,
            reset_bridge=True,
            lock_dir=tmp_path,
            bridge_resetter=lambda: dev2,
        )
    assert disconnect_attempts[0] == 1
    dev2_status = inspect_device_lock(dev2, lock_dir=tmp_path)
    assert dev2_status.state is LockState.DIRTY
    assert dev2_status.owner is not None
    assert dev2_status.owner.saved_scratch_reg5 == 0x0340_0000
