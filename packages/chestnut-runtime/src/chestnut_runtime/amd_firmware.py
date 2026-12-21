import hashlib
import http.client
import os
import re
import struct
import urllib.error
import urllib.request
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Final, Protocol

from chestnut_pci.errors import ChestnutError

_COMMON_HEADER_SIZE: Final = 32
_GFX_HEADER_SIZE: Final = 60
_IMU_HEADER_SIZE: Final = 48
_RLC_HEADER_SIZE: Final = 172
_GFX1200_IP_VERSION: Final = (12, 0)
_FIRMWARE_BASE_URL: Final = (
    "https://gitlab.com/kernel-firmware/linux-firmware/-/raw/"
    "0a6871b19abf5d6e024b5d208b101ae53e7fa0de/amdgpu"
)


class FirmwareKind(StrEnum):
    PFP = "pfp"
    ME = "me"
    MEC = "mec"
    IMU = "imu"
    RLC = "rlc"


class FirmwareSegmentRole(StrEnum):
    TEXT = "text"
    DATA = "data"
    IRAM = "iram"
    DRAM = "dram"


class FirmwareError(ChestnutError):
    pass


class FirmwareFormatError(FirmwareError):
    pass


class FirmwareReadError(FirmwareError):
    pass


class FirmwareFetchError(FirmwareError):
    pass


class FirmwareHashError(FirmwareError):
    def __init__(self, entry: "FirmwareCatalogEntry", actual_sha256: str) -> None:
        self.entry = entry
        self.actual_sha256 = actual_sha256
        super().__init__(
            f"SHA-256 mismatch for {entry.filename}: expected "
            f"{entry.expected_sha256}, got {actual_sha256}",
        )


@dataclass(frozen=True, slots=True)
class FirmwareCatalogEntry:
    kind: FirmwareKind
    filename: str
    source_url: str
    expected_sha256: str

    def __post_init__(self) -> None:
        if not self.source_url.startswith("https://"):
            msg = f"Firmware source must use HTTPS: {self.source_url}"
            raise ValueError(msg)
        if re.fullmatch(r"[0-9a-f]{64}", self.expected_sha256) is None:
            msg = f"Invalid SHA-256 digest for {self.filename}"
            raise ValueError(msg)


@dataclass(frozen=True, slots=True)
class FirmwareCatalog:
    entries: tuple[FirmwareCatalogEntry, ...]

    def __post_init__(self) -> None:
        kinds = [entry.kind for entry in self.entries]
        if len(set(kinds)) != len(kinds):
            msg = "Firmware catalog contains duplicate kinds"
            raise ValueError(msg)

    def require(self, kind: FirmwareKind) -> FirmwareCatalogEntry:
        for entry in self.entries:
            if entry.kind is kind:
                return entry
        msg = f"No {kind.value} firmware catalog entry"
        raise KeyError(msg)


@dataclass(frozen=True, slots=True)
class FirmwareHeader:
    size_bytes: int
    header_size_bytes: int
    version_major: int
    version_minor: int
    ip_version_major: int
    ip_version_minor: int
    ucode_version: int
    ucode_size_bytes: int
    ucode_array_offset_bytes: int
    crc32: int
    ucode_feature_version: int | None


@dataclass(frozen=True, slots=True)
class FirmwareSegment:
    role: FirmwareSegmentRole
    offset: int
    data: bytes

    @property
    def size(self) -> int:
        return len(self.data)


@dataclass(frozen=True, slots=True)
class FirmwareImage:
    kind: FirmwareKind
    header: FirmwareHeader
    segments: tuple[FirmwareSegment, ...]
    entry_address: int | None

    def segment(self, role: FirmwareSegmentRole) -> FirmwareSegment:
        for segment in self.segments:
            if segment.role is role:
                return segment
        msg = f"{self.kind.value} firmware has no {role.value} segment"
        raise KeyError(msg)

    @property
    def text(self) -> FirmwareSegment:
        return self.segment(FirmwareSegmentRole.TEXT)

    @property
    def data(self) -> FirmwareSegment | None:
        try:
            return self.segment(FirmwareSegmentRole.DATA)
        except KeyError:
            return None


GFX1200_FIRMWARE_CATALOG: Final = FirmwareCatalog(
    entries=(
        FirmwareCatalogEntry(
            kind=FirmwareKind.PFP,
            filename="gc_12_0_0_pfp.bin",
            source_url=f"{_FIRMWARE_BASE_URL}/gc_12_0_0_pfp.bin",
            expected_sha256="d1b043c60920e509e5c8f9677221fb78ff7985f68b605e8f39a04a57333a9366",
        ),
        FirmwareCatalogEntry(
            kind=FirmwareKind.ME,
            filename="gc_12_0_0_me.bin",
            source_url=f"{_FIRMWARE_BASE_URL}/gc_12_0_0_me.bin",
            expected_sha256="fb10cb3535ae4a6a8fb3e78166cf30c5b717341b1f20cde73065c62b642adfed",
        ),
        FirmwareCatalogEntry(
            kind=FirmwareKind.MEC,
            filename="gc_12_0_0_mec.bin",
            source_url=f"{_FIRMWARE_BASE_URL}/gc_12_0_0_mec.bin",
            expected_sha256="9c7602d6ebf1f7e6ec7a5d1ceefded18f35fa1c08fbea1e3e1a0d78d519db8e8",
        ),
        FirmwareCatalogEntry(
            kind=FirmwareKind.IMU,
            filename="gc_12_0_0_imu.bin",
            source_url=f"{_FIRMWARE_BASE_URL}/gc_12_0_0_imu.bin",
            expected_sha256="aa15e5b3156bffc45e0c50bccbcd364fbd3f958531b695b7487a803d780b8328",
        ),
        FirmwareCatalogEntry(
            kind=FirmwareKind.RLC,
            filename="gc_12_0_0_rlc.bin",
            source_url=f"{_FIRMWARE_BASE_URL}/gc_12_0_0_rlc.bin",
            expected_sha256="6436b582734a413456fff3d3c7195e71cc9e78a7ed31ee21c83ffd6fae1ad186",
        ),
    ),
)


def _fail(kind: FirmwareKind, detail: str) -> None:
    msg = f"Invalid {kind.value} firmware: {detail}"
    raise FirmwareFormatError(msg)


def _expected_header_size(kind: FirmwareKind) -> int:
    match kind:
        case FirmwareKind.PFP | FirmwareKind.ME | FirmwareKind.MEC:
            return _GFX_HEADER_SIZE
        case FirmwareKind.IMU:
            return _IMU_HEADER_SIZE
        case FirmwareKind.RLC:
            return _RLC_HEADER_SIZE


def _parse_common_header(kind: FirmwareKind, blob: bytes) -> FirmwareHeader:
    if len(blob) < _COMMON_HEADER_SIZE:
        _fail(kind, f"truncated common header ({len(blob)} of 32 bytes)")
    fields = struct.unpack_from("<IIHHHHIIII", blob)
    header = FirmwareHeader(*fields, ucode_feature_version=None)
    expected_size = _expected_header_size(kind)
    if len(blob) < expected_size:
        _fail(kind, f"truncated header ({len(blob)} of {expected_size} bytes)")
    if header.size_bytes != len(blob):
        _fail(kind, f"size field {header.size_bytes} does not match {len(blob)} bytes")
    if header.header_size_bytes != expected_size:
        _fail(kind, f"header size {header.header_size_bytes} is not {expected_size}")

    expected_version = (1, 0) if kind is FirmwareKind.IMU else (2, 0)
    if kind is FirmwareKind.RLC:
        expected_version = (2, 2)
    if (header.version_major, header.version_minor) != expected_version:
        _fail(
            kind,
            f"header version {header.version_major}.{header.version_minor} is not "
            f"{expected_version[0]}.{expected_version[1]}",
        )
    if (header.ip_version_major, header.ip_version_minor) != _GFX1200_IP_VERSION:
        _fail(
            kind,
            f"IP version {header.ip_version_major}.{header.ip_version_minor} is not 12.0",
        )
    if kind is not FirmwareKind.IMU:
        return FirmwareHeader(*fields, ucode_feature_version=struct.unpack_from("<I", blob, 32)[0])
    return header


def _make_segment(  # noqa: PLR0913, PLR0917
    kind: FirmwareKind,
    blob: bytes,
    header: FirmwareHeader,
    role: FirmwareSegmentRole,
    offset: int,
    size: int,
) -> FirmwareSegment:
    if size <= 0:
        _fail(kind, f"{role.value} segment has non-positive size {size}")
    if offset < header.header_size_bytes:
        _fail(kind, f"{role.value} segment overlaps the header")
    if offset % 4:
        _fail(kind, f"{role.value} segment offset {offset} is not dword-aligned")
    if offset > len(blob) or size > len(blob) - offset:
        _fail(kind, f"{role.value} segment [{offset}, {offset + size}) exceeds image bounds")
    return FirmwareSegment(role=role, offset=offset, data=blob[offset : offset + size])


def _validate_disjoint(kind: FirmwareKind, segments: tuple[FirmwareSegment, ...]) -> None:
    previous: FirmwareSegment | None = None
    for segment in sorted(segments, key=lambda item: item.offset):
        if previous is not None and segment.offset < previous.offset + previous.size:
            _fail(kind, f"{segment.role.value} segment overlaps {previous.role.value}")
        previous = segment


def _parse_gfx(kind: FirmwareKind, blob: bytes, header: FirmwareHeader) -> FirmwareImage:
    _, text_size, text_offset, data_size, data_offset, entry_lo, entry_hi = struct.unpack_from(
        "<IIIIIII", blob, 32
    )
    text = _make_segment(kind, blob, header, FirmwareSegmentRole.TEXT, text_offset, text_size)
    data = _make_segment(kind, blob, header, FirmwareSegmentRole.DATA, data_offset, data_size)
    if text_offset != header.ucode_array_offset_bytes:
        _fail(kind, "text offset does not match the common ucode array offset")
    if data_offset != text_offset + text_size:
        _fail(kind, "data segment is not contiguous with text")
    if header.ucode_size_bytes != text_size + data_size:
        _fail(kind, "common ucode size does not equal text plus data size")
    segments = (text, data)
    _validate_disjoint(kind, segments)
    return FirmwareImage(
        kind=kind,
        header=header,
        segments=segments,
        entry_address=entry_lo | (entry_hi << 32),
    )


def _parse_imu(blob: bytes, header: FirmwareHeader) -> FirmwareImage:
    text_size, text_relative, data_size, data_relative = struct.unpack_from("<IIII", blob, 32)
    base = header.ucode_array_offset_bytes
    text = _make_segment(
        FirmwareKind.IMU,
        blob,
        header,
        FirmwareSegmentRole.TEXT,
        base + text_relative,
        text_size,
    )
    data = _make_segment(
        FirmwareKind.IMU,
        blob,
        header,
        FirmwareSegmentRole.DATA,
        base + data_relative,
        data_size,
    )
    if text_relative != 0 or data.offset != text.offset + text.size:
        _fail(FirmwareKind.IMU, "text and data are not contiguous in the common ucode array")
    if header.ucode_size_bytes != text_size + data_size:
        _fail(FirmwareKind.IMU, "common ucode size does not equal text plus data size")
    segments = (text, data)
    _validate_disjoint(FirmwareKind.IMU, segments)
    return FirmwareImage(
        kind=FirmwareKind.IMU,
        header=header,
        segments=segments,
        entry_address=None,
    )


def _parse_rlc(blob: bytes, header: FirmwareHeader) -> FirmwareImage:
    text = _make_segment(
        FirmwareKind.RLC,
        blob,
        header,
        FirmwareSegmentRole.TEXT,
        header.ucode_array_offset_bytes,
        header.ucode_size_bytes,
    )
    iram_size, iram_offset, dram_size, dram_offset = struct.unpack_from("<IIII", blob, 156)
    iram = _make_segment(
        FirmwareKind.RLC, blob, header, FirmwareSegmentRole.IRAM, iram_offset, iram_size
    )
    dram = _make_segment(
        FirmwareKind.RLC, blob, header, FirmwareSegmentRole.DRAM, dram_offset, dram_size
    )
    segments = (text, iram, dram)
    _validate_disjoint(FirmwareKind.RLC, segments)
    return FirmwareImage(
        kind=FirmwareKind.RLC,
        header=header,
        segments=segments,
        entry_address=None,
    )


def parse_firmware(kind: FirmwareKind, blob: bytes) -> FirmwareImage:
    header = _parse_common_header(kind, blob)
    match kind:
        case FirmwareKind.PFP | FirmwareKind.ME | FirmwareKind.MEC:
            return _parse_gfx(kind, blob, header)
        case FirmwareKind.IMU:
            return _parse_imu(blob, header)
        case FirmwareKind.RLC:
            return _parse_rlc(blob, header)


def _fetch(entry: FirmwareCatalogEntry, timeout: float) -> bytes:
    try:
        # The catalog entry constructor restricts sources to HTTPS.
        with urllib.request.urlopen(entry.source_url, timeout=timeout) as response:  # noqa: S310
            blob = response.read()
            if not isinstance(blob, bytes):
                msg = f"Firmware response for {entry.filename} was not bytes"
                raise FirmwareFetchError(msg)
            return blob
    except (OSError, http.client.HTTPException) as exc:
        msg = f"Failed to fetch {entry.filename} from {entry.source_url}: {exc}"
        raise FirmwareFetchError(msg) from exc


def load_firmware(
    entry: FirmwareCatalogEntry,
    *,
    local_path: str | Path | None = None,
    timeout: float = 30.0,
) -> FirmwareImage:
    if timeout <= 0:
        msg = "Firmware fetch timeout must be positive"
        raise ValueError(msg)
    if local_path is None:
        blob = _fetch(entry, timeout)
    else:
        path = Path(local_path)
        try:
            blob = path.read_bytes()
        except OSError as exc:
            msg = f"Failed to read {entry.filename} from {path}: {exc}"
            raise FirmwareReadError(msg) from exc

    actual_sha256 = hashlib.sha256(blob).hexdigest()
    if actual_sha256 != entry.expected_sha256:
        raise FirmwareHashError(entry, actual_sha256)
    return parse_firmware(entry.kind, blob)


class BootFirmwareKind(StrEnum):
    PSP_SOS = "psp_sos"
    SMU = "smu"
    SDMA = "sdma"


@dataclass(frozen=True, slots=True)
class BootFirmwareCatalogEntry:
    kind: BootFirmwareKind
    filename: str
    source_url: str
    expected_sha256: str

    def __post_init__(self) -> None:
        if not self.source_url.startswith("https://"):
            msg = f"Firmware source must use HTTPS: {self.source_url}"
            raise ValueError(msg)
        if re.fullmatch(r"[0-9a-f]{64}", self.expected_sha256) is None:
            msg = f"Invalid SHA-256 digest for {self.filename}"
            raise ValueError(msg)


@dataclass(frozen=True, slots=True)
class PspSosFirmware:
    components: tuple[tuple[int, bytes], ...]

    def get(self, fw_type: int) -> bytes | None:
        for kind_id, data in self.components:
            if kind_id == fw_type:
                return data
        return None


@dataclass(frozen=True, slots=True)
class SmuFirmware:
    payload: bytes


@dataclass(frozen=True, slots=True)
class SdmaFirmware:
    th0: bytes
    th1: bytes | None = None


GFX1200_BOOT_FIRMWARE_CATALOG: Final[dict[BootFirmwareKind, BootFirmwareCatalogEntry]] = {
    BootFirmwareKind.PSP_SOS: BootFirmwareCatalogEntry(
        kind=BootFirmwareKind.PSP_SOS,
        filename="psp_14_0_2_sos.bin",
        source_url=f"{_FIRMWARE_BASE_URL}/psp_14_0_2_sos.bin",
        expected_sha256="7b538448b57d4f9dd06b2eea90d4f86a16e65e3027cdecee8db71c2c5f1fa243",
    ),
    BootFirmwareKind.SMU: BootFirmwareCatalogEntry(
        kind=BootFirmwareKind.SMU,
        filename="smu_14_0_2.bin",
        source_url=f"{_FIRMWARE_BASE_URL}/smu_14_0_2.bin",
        expected_sha256="1b2054e3f710d1ab8dbdf6ff35914ad376b51caa6337831260c955add874b2ee",
    ),
    BootFirmwareKind.SDMA: BootFirmwareCatalogEntry(
        kind=BootFirmwareKind.SDMA,
        filename="sdma_7_0_0.bin",
        source_url=f"{_FIRMWARE_BASE_URL}/sdma_7_0_0.bin",
        expected_sha256="beaafb53993a106edd392392d5896245ae2a957c6d0f495d0002eec72ad8ad38",
    ),
}


def default_firmware_cache_dir() -> Path:
    override = os.environ.get("CHESTNUT_FIRMWARE_DIR")
    if override is not None and override:
        return Path(override).expanduser()
    return Path.home() / ".cache" / "chestnut" / "firmware"


class CachedFirmwareEntry(Protocol):
    """What the verified cache needs to know about a file: name, source and hash."""

    @property
    def filename(self) -> str: ...

    @property
    def source_url(self) -> str: ...

    @property
    def expected_sha256(self) -> str: ...


def load_cached_firmware_bytes(
    entry: CachedFirmwareEntry,
    *,
    cache_dir: str | Path | None = None,
    timeout: float = 30.0,
) -> bytes:
    if timeout <= 0:
        msg = "Firmware fetch timeout must be positive"
        raise ValueError(msg)
    directory = default_firmware_cache_dir() if cache_dir is None else Path(cache_dir)
    cached_path = directory / entry.filename
    blob: bytes | None = None
    if cached_path.is_file():
        try:
            candidate = cached_path.read_bytes()
        except OSError as exc:
            msg = f"Failed to read cached {entry.filename} from {cached_path}: {exc}"
            raise FirmwareReadError(msg) from exc
        if hashlib.sha256(candidate).hexdigest() == entry.expected_sha256:
            blob = candidate
    if blob is None:
        try:
            # Catalog entry constructors restrict source_url to HTTPS.
            with urllib.request.urlopen(entry.source_url, timeout=timeout) as response:  # noqa: S310
                fetched = response.read()
                if not isinstance(fetched, bytes):
                    msg = f"Firmware response for {entry.filename} was not bytes"
                    raise FirmwareFetchError(msg)
        except (OSError, http.client.HTTPException) as exc:
            msg = f"Failed to fetch {entry.filename} from {entry.source_url}: {exc}"
            raise FirmwareFetchError(msg) from exc
        actual_sha256 = hashlib.sha256(fetched).hexdigest()
        if actual_sha256 != entry.expected_sha256:
            # Construct a FirmwareCatalogEntry-shaped error payload.
            msg = (
                f"SHA-256 mismatch for {entry.filename}: expected "
                f"{entry.expected_sha256}, got {actual_sha256}"
            )
            raise FirmwareFormatError(msg)
        directory.mkdir(parents=True, exist_ok=True)
        temp_path = cached_path.with_suffix(".tmp")
        temp_path.write_bytes(fetched)
        temp_path.replace(cached_path)
        blob = fetched
    return blob


_PSP_SOS_HEADER_MAJOR = 2


def parse_psp_sos_firmware(blob: bytes) -> PspSosFirmware:
    if len(blob) < _COMMON_HEADER_SIZE + 4:
        msg = f"Invalid PSP SOS firmware: truncated header ({len(blob)} bytes)"
        raise FirmwareFormatError(msg)
    size_bytes, header_size, major, minor, _ip_maj, _ip_min, _ver, _uc_sz, uc_off, _crc = (
        struct.unpack_from("<IIHHHHIIII", blob, 0)
    )
    if size_bytes != len(blob) or major != _PSP_SOS_HEADER_MAJOR or minor not in (0, 1):
        msg = (
            f"Invalid PSP SOS firmware header: size={size_bytes}/{len(blob)}, "
            f"version={major}.{minor}"
        )
        raise FirmwareFormatError(msg)
    if minor == 1:
        if len(blob) < _COMMON_HEADER_SIZE + 8:
            msg = "Invalid PSP SOS v2.1 firmware: truncated bin header"
            raise FirmwareFormatError(msg)
        _bin_count, count = struct.unpack_from("<II", blob, 32)
        table_offset = 40
    else:
        (count,) = struct.unpack_from("<I", blob, 32)
        table_offset = 36
    desc_size = 16
    if table_offset + count * desc_size > len(blob) or header_size > len(blob):
        msg = "Invalid PSP SOS firmware: descriptor table exceeds image bounds"
        raise FirmwareFormatError(msg)
    components: list[tuple[int, bytes]] = []
    for index in range(count):
        fw_type, _fw_ver, offset_bytes, comp_size = struct.unpack_from(
            "<IIII", blob, table_offset + index * desc_size
        )
        start = uc_off + offset_bytes
        end = start + comp_size
        if comp_size == 0 or end > len(blob):
            msg = f"Invalid PSP SOS component {fw_type}: [{start}, {end}) out of bounds"
            raise FirmwareFormatError(msg)
        components.append((fw_type, blob[start:end]))
    return PspSosFirmware(tuple(components))


def parse_smu_firmware(blob: bytes) -> SmuFirmware:
    if len(blob) < _COMMON_HEADER_SIZE:
        msg = f"Invalid SMU firmware: truncated header ({len(blob)} bytes)"
        raise FirmwareFormatError(msg)
    size_bytes, header_size, _maj, _min, _ip_maj, _ip_min, _ver, uc_sz, uc_off, _crc = (
        struct.unpack_from("<IIHHHHIIII", blob, 0)
    )
    if (
        size_bytes != len(blob)
        or header_size < _COMMON_HEADER_SIZE
        or uc_sz == 0
        or uc_off + uc_sz > len(blob)
    ):
        msg = (
            f"Invalid SMU firmware: size={size_bytes}/{len(blob)}, "
            f"ucode=[{uc_off}, {uc_off + uc_sz})"
        )
        raise FirmwareFormatError(msg)
    return SmuFirmware(payload=blob[uc_off : uc_off + uc_sz])


def parse_sdma_firmware(blob: bytes) -> SdmaFirmware:
    if len(blob) < _COMMON_HEADER_SIZE:
        msg = f"Invalid SDMA firmware: truncated header ({len(blob)} bytes)"
        raise FirmwareFormatError(msg)
    size_bytes, header_size, major, _min, _ip_maj, _ip_min, _ver, uc_sz, uc_off, _crc = (
        struct.unpack_from("<IIHHHHIIII", blob, 0)
    )
    if size_bytes != len(blob) or header_size < _COMMON_HEADER_SIZE:
        msg = f"Invalid SDMA firmware: size={size_bytes}/{len(blob)}, header_size={header_size}"
        raise FirmwareFormatError(msg)
    v2_major = 2
    v3_major = 3
    if major == v3_major:
        if uc_sz == 0 or uc_off + uc_sz > len(blob):
            msg = "Invalid SDMA v3 firmware: ucode out of bounds"
            raise FirmwareFormatError(msg)
        return SdmaFirmware(th0=blob[uc_off : uc_off + uc_sz])
    if major == v2_major:
        min_v2_header = 64
        if len(blob) < min_v2_header:
            msg = "Invalid SDMA v2 firmware: truncated header"
            raise FirmwareFormatError(msg)
        ctx_sz, _ctx_jt_off, _ctx_jt_sz, ctl_off, ctl_sz = struct.unpack_from("<IIIII", blob, 36)
        if (
            ctx_sz == 0
            or ctl_sz == 0
            or uc_off + ctx_sz > len(blob)
            or ctl_off + ctl_sz > len(blob)
        ):
            msg = "Invalid SDMA v2 firmware: TH0/TH1 payloads out of bounds"
            raise FirmwareFormatError(msg)
        return SdmaFirmware(
            th0=blob[uc_off : uc_off + ctx_sz],
            th1=blob[ctl_off : ctl_off + ctl_sz],
        )
    msg = f"Unsupported SDMA firmware header major version {major}"
    raise FirmwareFormatError(msg)
