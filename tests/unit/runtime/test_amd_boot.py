import hashlib
import struct
from dataclasses import replace
from typing import TYPE_CHECKING
from unittest.mock import MagicMock

import pytest

from chestnut_pci.usb_session import (
    ASM24_SRAM_DMA_BASE,
    ASM24_SRAM_SIZE,
    _open_byte_view,
)
from chestnut_runtime.amd_boot import (
    HDP_HW_ID,
    OSSSYS_HW_ID,
    AmdBootError,
    AmdBootStateError,
    _BootFirmwareSet,
    cold_boot_amd,
)
from chestnut_runtime.amd_discovery import (
    GC_HW_ID,
    NBIF_HW_ID,
    SDMA0_HW_ID,
    AmdDiscovery,
    IpInstance,
    IpVersion,
)
from chestnut_runtime.amd_firmware import (
    GFX1200_BOOT_FIRMWARE_CATALOG,
    BootFirmwareCatalogEntry,
    BootFirmwareKind,
    FirmwareFormatError,
    FirmwareKind,
    default_firmware_cache_dir,
    load_cached_firmware_bytes,
    parse_firmware,
    parse_psp_sos_firmware,
    parse_sdma_firmware,
    parse_smu_firmware,
)
from chestnut_runtime.amd_gfx import AmdGfxHealth
from chestnut_runtime.amd_state import (
    MMHUB_HW_ID,
    MP0_HW_ID,
    MP1_HW_ID,
    AmdStateSnapshot,
    BootState,
)
from chestnut_runtime.amd_tlb import Vmid0State
from chestnut_runtime.pci import PciBarInfo

if TYPE_CHECKING:
    from pathlib import Path

    from chestnut_pci.usb_session import ReadableBuffer, WritableBuffer

_DEFAULT_MP0_VERSION = IpVersion(14, 0, 2)
_TEST_BARS = (
    PciBarInfo(index=0, base=0x10000000, size=0x10000000, is_64bit=True, prefetch=True),
    PciBarInfo(index=5, base=0x20000000, size=0x00100000, is_64bit=False, prefetch=False),
)


def _pack_common(
    blob: bytearray,
    *,
    header_size: int,
    version: tuple[int, int],
    ucode_size: int,
    ucode_offset: int = 256,
) -> None:
    struct.pack_into(
        "<IIHHHHIIII",
        blob,
        0,
        len(blob),
        header_size,
        *version,
        12,
        0,
        1,
        ucode_size,
        ucode_offset,
        0,
    )


def _psp_sos_blob(*, minor: int = 1) -> bytes:
    blob = bytearray(300)
    _pack_common(blob, header_size=64, version=(2, minor), ucode_size=44, ucode_offset=256)
    if minor == 1:
        struct.pack_into("<II", blob, 32, 1, 2)
        table_off = 40
    else:
        struct.pack_into("<I", blob, 32, 2)
        table_off = 36
    struct.pack_into("<IIII", blob, table_off, 0x1, 1, 0, 16)
    struct.pack_into("<IIII", blob, table_off + 16, 0x4, 1, 16, 12)
    blob[256:272] = b"S" * 16
    blob[272:284] = b"T" * 12
    return bytes(blob)


def _smu_blob() -> bytes:
    blob = bytearray(280)
    _pack_common(blob, header_size=64, version=(1, 0), ucode_size=24, ucode_offset=256)
    blob[256:280] = b"M" * 24
    return bytes(blob)


def _sdma_v3_blob() -> bytes:
    blob = bytearray(288)
    _pack_common(blob, header_size=64, version=(3, 0), ucode_size=32, ucode_offset=256)
    blob[256:288] = b"D" * 32
    return bytes(blob)


def _sdma_v2_blob() -> bytes:
    blob = bytearray(296)
    _pack_common(blob, header_size=64, version=(2, 0), ucode_size=40, ucode_offset=256)
    struct.pack_into("<IIIII", blob, 36, 20, 0, 0, 276, 16)
    blob[256:276] = b"0" * 20
    blob[276:292] = b"1" * 16
    return bytes(blob)


def _minimal_boot_firmware_set() -> _BootFirmwareSet:
    gfx_blob = bytearray(280)
    _pack_common(gfx_blob, header_size=60, version=(2, 0), ucode_size=24)
    struct.pack_into("<IIIIIII", gfx_blob, 32, 29, 16, 256, 8, 272, 0x1000, 0)
    imu_blob = bytearray(280)
    _pack_common(imu_blob, header_size=48, version=(1, 0), ucode_size=24)
    struct.pack_into("<IIII", imu_blob, 32, 16, 0, 8, 16)
    rlc_blob = bytearray(1032)
    _pack_common(rlc_blob, header_size=172, version=(2, 2), ucode_size=16)
    struct.pack_into("<I", rlc_blob, 32, 1000)
    struct.pack_into("<IIII", rlc_blob, 156, 12, 512, 8, 1024)
    return _BootFirmwareSet(
        psp_sos=parse_psp_sos_firmware(_psp_sos_blob()),
        smu=parse_smu_firmware(_smu_blob()),
        sdma=parse_sdma_firmware(_sdma_v3_blob()),
        pfp=parse_firmware(FirmwareKind.PFP, bytes(gfx_blob)),
        me=parse_firmware(FirmwareKind.ME, bytes(gfx_blob)),
        mec=parse_firmware(FirmwareKind.MEC, bytes(gfx_blob)),
        imu=parse_firmware(FirmwareKind.IMU, bytes(imu_blob)),
        rlc=parse_firmware(FirmwareKind.RLC, bytes(rlc_blob)),
    )


def _discovery(
    *, arch: str = "gfx1200", mp0_version: IpVersion = _DEFAULT_MP0_VERSION
) -> AmdDiscovery:
    ips = (
        IpInstance(0, GC_HW_ID, 0, IpVersion(12, 0, 0), (0x0000, 0x4000)),
        IpInstance(0, MMHUB_HW_ID, 0, IpVersion(4, 1, 0), (0x8000,)),
        IpInstance(
            0, NBIF_HW_ID, 0, IpVersion(6, 3, 1), (0x9000, 0x9100, 0x9200, 0x9300, 0x9400, 0x200000)
        ),
        IpInstance(0, HDP_HW_ID, 0, IpVersion(7, 0, 0), (0xA000,)),
        IpInstance(0, OSSSYS_HW_ID, 0, IpVersion(7, 0, 0), (0xB000,)),
        IpInstance(0, MP0_HW_ID, 0, mp0_version, (0xC000,)),
        IpInstance(0, MP1_HW_ID, 0, IpVersion(14, 0, 2), (0xD000, 0xD100)),
        IpInstance(0, SDMA0_HW_ID, 0, IpVersion(7, 0, 0), (0xE000, 0xE100)),
    )
    return AmdDiscovery(
        vram_size=0x1FD000000,
        discovery_offset=0x1FCF80000,
        version=4,
        base64=False,
        instances=ips,
        arch=arch,
    )


def _amd_state(
    *,
    boot_state: BootState = BootState.UNKNOWN,
    psp_sos_status: int = 0,
    gc_fault: int = 0,
    mm_fault: int = 0,
) -> AmdStateSnapshot:
    scratch_reg6 = 0x1 if boot_state is BootState.AM_DIRTY else 0
    scratch_reg7 = (
        0xA000000D if boot_state in (BootState.AM_PARTIAL_BOOT_CANDIDATE, BootState.AM_DIRTY) else 0
    )
    return AmdStateSnapshot(
        scratch_reg5=0,
        scratch_reg6=scratch_reg6,
        scratch_reg7=scratch_reg7,
        grbm_status=0,
        cp_status=0,
        gc_protection_fault_status=gc_fault,
        mm_protection_fault_status=mm_fault,
        psp_sos_status=psp_sos_status,
        smu_message=0,
        smu_parameter=0,
        smu_response=1,
    )


class _FakeMmio:
    def __init__(self, hw: "_MockColdBootHardware", bar: PciBarInfo, *, is_vram: bool) -> None:
        self._hw = hw
        self.bar = bar
        self._is_vram = is_vram

    def read_u32(self, offset: int) -> int:
        if self._is_vram:
            return int(struct.unpack_from("<I", self._hw.vram, offset)[0])
        return self._hw.mmio_regs.get(offset, 0)

    def write_u32(self, offset: int, value: int) -> None:
        if self._is_vram:
            struct.pack_into("<I", self._hw.vram, offset, value & 0xFFFFFFFF)
            return
        self._hw.handle_mmio_write(offset, value & 0xFFFFFFFF)

    def read(self, offset: int, length: int) -> bytes:
        return bytes(self._hw.vram[offset : offset + length])

    def read_into(self, offset: int, buffer: "WritableBuffer") -> int:
        with _open_byte_view(buffer, writable=True) as view:
            size = len(view)
            view[:] = self._hw.vram[offset : offset + size]
            return size

    def write(self, offset: int, data: "ReadableBuffer") -> None:
        with _open_byte_view(data, writable=False) as view:
            self._hw.vram[offset : offset + len(view)] = view


class _MockColdBootHardware:
    def __init__(self, disc: AmdDiscovery, *, psp_error_status: int = 0) -> None:
        self.disc = disc
        self.psp_error_status = psp_error_status
        self.vram = bytearray(0x40000)
        self.sram_writes: list[bytes] = []

        nbif = disc.require(NBIF_HW_ID)
        mp0 = disc.require(MP0_HW_ID)
        mp1 = disc.require(MP1_HW_ID)
        gc = disc.require(GC_HW_ID)
        mmhub = disc.require(MMHUB_HW_ID)

        self._c2p35 = (mp0.bases[0] + 99) * 4
        self._c2p64 = (mp0.bases[0] + 128) * 4
        self._c2p67 = (mp0.bases[0] + 131) * 4
        self._c2p81 = (mp0.bases[0] + 145) * 4
        self._mp1_msg = (mp1.bases[1] + 130) * 4
        self._mp1_resp = (mp1.bases[1] + 154) * 4
        self._rlc_safe = (gc.bases[1] + 2432) * 4
        self.mmio_regs: dict[int, int] = {
            (nbif.bases[2] + 301) * 4: 0x3800,
            (mmhub.bases[0] + 1364) * 4: 0x000080,
            (mmhub.bases[0] + 1365) * 4: 0x000280,
            self._c2p35: 0x80000000,
            self._c2p64: 0x80000000,
        }
        self.vram_mmio = _FakeMmio(self, _TEST_BARS[0], is_vram=True)
        self.bar5_mmio = _FakeMmio(self, _TEST_BARS[1], is_vram=False)

    def handle_mmio_write(self, offset: int, value: int) -> None:
        self.mmio_regs[offset] = value
        if offset == self._c2p35:
            if value == 0x20000:
                self.mmio_regs[self._c2p81] = 1
            self.mmio_regs[self._c2p35] = 0x80000000
        elif offset == self._c2p64 and value == (2 << 16):
            self.mmio_regs[self._c2p64] = 0x80000000
        elif offset == self._c2p67:
            struct.pack_into("<I", self.vram, 0x21000, (value - 16) + 1)
            if self.psp_error_status != 0:
                struct.pack_into("<I", self.vram, 0x20000 + 864, self.psp_error_status)
            elif struct.unpack_from("<I", self.vram, 0x20008)[0] == 0x20:
                struct.pack_into("<I", self.vram, 0x20000 + 864 + 16, 0x100000)
        elif offset == self._mp1_msg:
            self.mmio_regs[self._mp1_resp] = 1
        elif offset == self._rlc_safe and value == 0x3:
            self.mmio_regs[self._rlc_safe] = 0

    def write_entry(self, table_paddr: int, index: int, entry: int) -> None:
        struct.pack_into("<Q", self.vram, table_paddr + index * 8, entry)

    def install(self, monkeypatch: pytest.MonkeyPatch) -> MagicMock:
        monkeypatch.setattr(
            "chestnut_runtime.amd_boot.get_mmio_region",
            lambda _s, _b, idx: self.vram_mmio if idx == 0 else self.bar5_mmio,
        )
        monkeypatch.setattr(
            "chestnut_runtime.amd_boot.get_bar0_page_table_memory",
            lambda _s, _b: self,
        )
        monkeypatch.setattr(
            "chestnut_runtime.amd_boot.read_mc_base", lambda *_a, **_k: 0x80_0000_0000
        )
        monkeypatch.setattr("chestnut_runtime.amd_boot.time.sleep", lambda _s: None)
        monkeypatch.setattr(
            "chestnut_runtime.amd_boot._load_boot_firmware",
            lambda **_k: _minimal_boot_firmware_set(),
        )
        states = iter(
            [
                _amd_state(boot_state=BootState.UNKNOWN),
                _amd_state(boot_state=BootState.AM_PARTIAL_BOOT_CANDIDATE, psp_sos_status=1),
            ]
        )
        monkeypatch.setattr(
            "chestnut_runtime.amd_boot.read_amd_state",
            lambda *_a, **_k: next(states),
        )
        monkeypatch.setattr(
            "chestnut_runtime.amd_boot.read_amd_gfx",
            lambda *_a, **_k: AmdGfxHealth(0, 1 << 31, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
        )
        monkeypatch.setattr(
            "chestnut_runtime.amd_boot.read_vmid0_state",
            lambda *_a, **_k: Vmid0State(
                0x200000000, 0x7FFFFFFFF, 1, 0x01FFFC07, 0x200000000, 0x7FFFFFFFF, 1, 0x01FFFC07
            ),
        )
        session = MagicMock()
        session.sram_dma_base = ASM24_SRAM_DMA_BASE
        session.sram_size = ASM24_SRAM_SIZE
        session.sram_write.side_effect = self.sram_writes.append
        return session


def test_boot_firmware_catalog_is_pinned() -> None:
    assert set(GFX1200_BOOT_FIRMWARE_CATALOG) == set(BootFirmwareKind)
    for kind, entry in GFX1200_BOOT_FIRMWARE_CATALOG.items():
        assert entry.kind is kind
        assert entry.source_url.startswith("https://")
        assert len(entry.expected_sha256) == 64


def test_parse_psp_sos_v20_and_v21() -> None:
    for minor in (0, 1):
        parsed = parse_psp_sos_firmware(_psp_sos_blob(minor=minor))
        assert parsed.get(0x1) == b"S" * 16
        assert parsed.get(0x4) == b"T" * 12
        assert parsed.get(0x99) is None


def test_parse_psp_sos_rejects_bad_header() -> None:
    with pytest.raises(FirmwareFormatError):
        parse_psp_sos_firmware(b"\x00" * 16)
    bad = bytearray(_psp_sos_blob(minor=1))
    struct.pack_into("<H", bad, 8, 3)
    with pytest.raises(FirmwareFormatError):
        parse_psp_sos_firmware(bytes(bad))


def test_parse_smu_and_sdma_v2_v3() -> None:
    assert parse_smu_firmware(_smu_blob()).payload == b"M" * 24

    sdma3 = parse_sdma_firmware(_sdma_v3_blob())
    assert sdma3.th0 == b"D" * 32
    assert sdma3.th1 is None

    sdma2 = parse_sdma_firmware(_sdma_v2_blob())
    assert sdma2.th0 == b"0" * 20
    assert sdma2.th1 == b"1" * 16


def test_cached_firmware_loader_reuses_cache_and_refetches_corrupt(
    tmp_path: "Path",
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    blob = _smu_blob()
    entry = BootFirmwareCatalogEntry(
        kind=BootFirmwareKind.SMU,
        filename="smu_test.bin",
        source_url="https://example.invalid/smu_test.bin",
        expected_sha256=hashlib.sha256(blob).hexdigest(),
    )
    cached = tmp_path / entry.filename
    cached.write_bytes(blob)

    urlopen = MagicMock(side_effect=AssertionError("network must not be used on cache hit"))
    monkeypatch.setattr("chestnut_runtime.amd_firmware.urllib.request.urlopen", urlopen)
    assert load_cached_firmware_bytes(entry, cache_dir=tmp_path) == blob

    cached.write_bytes(b"corrupt")
    response = MagicMock()
    response.__enter__.return_value.read.return_value = blob
    urlopen_ok = MagicMock(return_value=response)
    monkeypatch.setattr("chestnut_runtime.amd_firmware.urllib.request.urlopen", urlopen_ok)
    assert load_cached_firmware_bytes(entry, cache_dir=tmp_path) == blob
    assert cached.read_bytes() == blob
    urlopen_ok.assert_called_once()

    bad_entry = replace(entry, expected_sha256="0" * 64)
    with pytest.raises(FirmwareFormatError, match="SHA-256 mismatch"):
        load_cached_firmware_bytes(bad_entry, cache_dir=tmp_path)


def test_default_firmware_cache_dir_env_override(
    tmp_path: "Path",
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CHESTNUT_FIRMWARE_DIR", str(tmp_path))
    assert default_firmware_cache_dir() == tmp_path


@pytest.mark.parametrize(
    ("arch", "mp0_version", "state", "match"),
    [
        ("gfx1100", IpVersion(14, 0, 2), _amd_state(), "requires gfx1200"),
        ("gfx1200", IpVersion(14, 0, 1), _amd_state(), "requires MP0 14.0.2"),
        (
            "gfx1200",
            IpVersion(14, 0, 2),
            _amd_state(boot_state=BootState.AM_DIRTY),
            "clean power-on state",
        ),
        (
            "gfx1200",
            IpVersion(14, 0, 2),
            _amd_state(boot_state=BootState.AM_PARTIAL_BOOT_CANDIDATE),
            "clean power-on state",
        ),
        ("gfx1200", IpVersion(14, 0, 2), _amd_state(psp_sos_status=0x1), "live PSP sOS"),
        ("gfx1200", IpVersion(14, 0, 2), _amd_state(gc_fault=0x10), "protection faults"),
        ("gfx1200", IpVersion(14, 0, 2), _amd_state(mm_fault=0x20), "protection faults"),
    ],
)
def test_cold_boot_refuses_unsafe_or_unsupported_states(
    monkeypatch: pytest.MonkeyPatch,
    arch: str,
    mp0_version: IpVersion,
    state: AmdStateSnapshot,
    match: str,
) -> None:
    monkeypatch.setattr("chestnut_runtime.amd_boot.read_amd_state", lambda *_a, **_k: state)
    with pytest.raises(AmdBootStateError, match=match):
        cold_boot_amd(
            MagicMock(),
            _discovery(arch=arch, mp0_version=mp0_version),
            bars=_TEST_BARS,
        )


def test_cold_boot_happy_path_initializes_all_subsystems(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    disc = _discovery()
    hw = _MockColdBootHardware(disc)
    session = hw.install(monkeypatch)

    result = cold_boot_amd(session, disc, bars=_TEST_BARS, timeout=1.0)

    gc = disc.require(GC_HW_ID)
    assert result.root_physical_address == 0
    assert result.tmr_size == 0x100000
    assert result.mc_base == 0x80_0000_0000
    assert len(hw.sram_writes) >= 12
    assert hw.mmio_regs[(gc.bases[1] + 8261) * 4] == 0x100000
    assert hw.mmio_regs[(gc.bases[1] + 8262) * 4] == 0
    assert hw.mmio_regs[(gc.bases[1] + 8263) * 4] == 0xA000000D


def test_psp_error_status_raises_boot_error(monkeypatch: pytest.MonkeyPatch) -> None:
    disc = _discovery()
    hw = _MockColdBootHardware(disc, psp_error_status=0xDEAD)
    session = hw.install(monkeypatch)

    with pytest.raises(AmdBootError, match="0xDEAD"):
        cold_boot_amd(session, disc, bars=_TEST_BARS, timeout=1.0)


def test_cold_boot_rejects_transport_without_bridge_dma_scratch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _NoSramTransport:
        def pcie_mem_read(self, address: int, size: int) -> bytes:
            del address
            return bytes(size)

        def pcie_mem_read_into(self, address: int, buffer: "WritableBuffer") -> int:
            del address
            with _open_byte_view(buffer, writable=True) as view:
                view[:] = bytes(len(view))
                return len(view)

        def pcie_mem_write(self, address: int, data: "ReadableBuffer") -> None:
            del address, data

        def pci_config_read(
            self,
            bus: int,
            device: int,
            function: int,
            offset: int,
            size: int = 4,
        ) -> int:
            del bus, device, function, offset, size
            return 0

        def pci_config_write(  # noqa: PLR0913, PLR0917
            self,
            bus: int,
            device: int,
            function: int,
            offset: int,
            value: int,
            size: int = 4,
        ) -> None:
            del bus, device, function, offset, value, size

        def verify_link(self) -> None:
            pass

        def close(self) -> None:
            pass

    monkeypatch.setattr("chestnut_runtime.amd_boot.read_amd_state", lambda *_a, **_k: _amd_state())
    with pytest.raises(AmdBootStateError, match="BridgeDmaScratch"):
        cold_boot_amd(_NoSramTransport(), _discovery(), bars=_TEST_BARS)
