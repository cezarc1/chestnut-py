import hashlib
import struct
import urllib.error
from dataclasses import FrozenInstanceError, replace
from typing import TYPE_CHECKING
from unittest.mock import MagicMock

import pytest

if TYPE_CHECKING:
    from pathlib import Path

from chestnut_runtime.amd_firmware import (
    GFX1200_FIRMWARE_CATALOG,
    FirmwareCatalogEntry,
    FirmwareFetchError,
    FirmwareFormatError,
    FirmwareHashError,
    FirmwareKind,
    FirmwareReadError,
    FirmwareSegmentRole,
    load_firmware,
    parse_firmware,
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
        0x1234,
        ucode_size,
        ucode_offset,
        0x5678,
    )


def _gfx_blob() -> bytes:
    blob = bytearray(280)
    _pack_common(blob, header_size=60, version=(2, 0), ucode_size=24)
    struct.pack_into(
        "<IIIIIII",
        blob,
        32,
        29,
        16,
        256,
        8,
        272,
        0x5566_7788,
        0x1122_3344,
    )
    blob[256:272] = bytes(range(16))
    blob[272:280] = bytes(range(16, 24))
    return bytes(blob)


def _imu_blob() -> bytes:
    blob = bytearray(280)
    _pack_common(blob, header_size=48, version=(1, 0), ucode_size=24)
    struct.pack_into("<IIII", blob, 32, 16, 0, 8, 16)
    blob[256:272] = b"I" * 16
    blob[272:280] = b"D" * 8
    return bytes(blob)


def _rlc_blob() -> bytes:
    blob = bytearray(1032)
    _pack_common(blob, header_size=172, version=(2, 2), ucode_size=16)
    struct.pack_into("<I", blob, 32, 1000)
    struct.pack_into("<IIII", blob, 156, 12, 512, 8, 1024)
    blob[256:272] = b"G" * 16
    blob[512:524] = b"I" * 12
    blob[1024:1032] = b"D" * 8
    return bytes(blob)


def _local_entry(blob: bytes, *, kind: FirmwareKind = FirmwareKind.PFP) -> FirmwareCatalogEntry:
    return FirmwareCatalogEntry(
        kind=kind,
        filename=f"gc_12_0_0_{kind.value}.bin",
        source_url=f"https://example.invalid/{kind.value}.bin",
        expected_sha256=hashlib.sha256(blob).hexdigest(),
    )


@pytest.mark.parametrize("kind", [FirmwareKind.PFP, FirmwareKind.ME, FirmwareKind.MEC])
def test_gfx_v2_text_data_header_and_entry(kind: FirmwareKind) -> None:
    image = parse_firmware(kind, _gfx_blob())

    assert image.kind is kind
    assert image.header.size_bytes == 280
    assert image.header.header_size_bytes == 60
    assert image.header.ucode_feature_version == 29
    assert image.header.ucode_size_bytes == 24
    assert image.text.offset == 256
    assert image.text.data == bytes(range(16))
    assert image.data is not None
    assert image.data.offset == 272
    assert image.data.size == 8
    assert image.data.data == bytes(range(16, 24))
    assert image.entry_address == 0x1122_3344_5566_7788


def test_imu_offsets_are_relative_to_common_ucode_array() -> None:
    image = parse_firmware(FirmwareKind.IMU, _imu_blob())

    assert image.header.ucode_feature_version is None
    assert image.text.offset == 256
    assert image.text.data == b"I" * 16
    assert image.data is not None
    assert image.data.offset == 272
    assert image.data.data == b"D" * 8
    assert image.entry_address is None


def test_rlc_v22_has_g_iram_and_dram_segments() -> None:
    image = parse_firmware(FirmwareKind.RLC, _rlc_blob())

    assert image.header.ucode_feature_version == 1000
    assert image.text.role is FirmwareSegmentRole.TEXT
    assert image.text.data == b"G" * 16
    assert image.data is None
    assert image.segment(FirmwareSegmentRole.IRAM).offset == 512
    assert image.segment(FirmwareSegmentRole.IRAM).data == b"I" * 12
    assert image.segment(FirmwareSegmentRole.DRAM).offset == 1024
    assert image.segment(FirmwareSegmentRole.DRAM).data == b"D" * 8
    assert image.entry_address is None


@pytest.mark.parametrize(
    ("kind", "blob"),
    [
        (FirmwareKind.PFP, _gfx_blob()),
        (FirmwareKind.IMU, _imu_blob()),
        (FirmwareKind.RLC, _rlc_blob()),
    ],
)
@pytest.mark.parametrize("cut", [0, 31, 47, -1])
def test_truncated_images_fail(kind: FirmwareKind, blob: bytes, cut: int) -> None:
    with pytest.raises(FirmwareFormatError, match="Invalid"):
        parse_firmware(kind, blob[:cut])


@pytest.mark.parametrize(
    ("offset", "fmt", "value"),
    [
        (0, "<I", 284),
        (4, "<I", 48),
        (8, "<H", 1),
        (10, "<H", 1),
        (12, "<H", 11),
        (14, "<H", 1),
    ],
)
def test_common_structural_signature_is_strict(offset: int, fmt: str, value: int) -> None:
    blob = bytearray(_gfx_blob())
    struct.pack_into(fmt, blob, offset, value)

    with pytest.raises(FirmwareFormatError):
        parse_firmware(FirmwareKind.PFP, bytes(blob))


@pytest.mark.parametrize(
    ("offset", "value", "message"),
    [
        (36, 0xFFFF, "exceeds image bounds"),
        (36, 0, "non-positive size"),
        (40, 32, "overlaps the header"),
        (44, 0, "non-positive size"),
        (48, 264, "not contiguous"),
        (20, 16, "common ucode size"),
    ],
)
def test_gfx_segment_invariants(offset: int, value: int, message: str) -> None:
    blob = bytearray(_gfx_blob())
    struct.pack_into("<I", blob, offset, value)

    with pytest.raises(FirmwareFormatError, match=message):
        parse_firmware(FirmwareKind.PFP, bytes(blob))


def test_imu_requires_contiguous_relative_segments() -> None:
    blob = bytearray(_imu_blob())
    struct.pack_into("<I", blob, 36, 4)

    with pytest.raises(FirmwareFormatError, match="not contiguous"):
        parse_firmware(FirmwareKind.IMU, bytes(blob))


def test_rlc_rejects_overlapping_auxiliary_segments() -> None:
    blob = bytearray(_rlc_blob())
    struct.pack_into("<I", blob, 160, 260)

    with pytest.raises(FirmwareFormatError, match="overlaps"):
        parse_firmware(FirmwareKind.RLC, bytes(blob))


def test_catalog_is_typed_frozen_and_complete() -> None:
    assert tuple(entry.kind for entry in GFX1200_FIRMWARE_CATALOG.entries) == tuple(FirmwareKind)
    for entry in GFX1200_FIRMWARE_CATALOG.entries:
        assert GFX1200_FIRMWARE_CATALOG.require(entry.kind) is entry
        assert entry.filename == f"gc_12_0_0_{entry.kind.value}.bin"
        assert entry.source_url.endswith(f"/amdgpu/{entry.filename}")
        assert len(entry.expected_sha256) == 64
        assert not hasattr(entry, "__dict__")
    with pytest.raises(FrozenInstanceError):
        setattr(GFX1200_FIRMWARE_CATALOG.entries[0], "expected_sha256", "0" * 64)  # noqa: B010


def test_local_loader_validates_hash_and_parses(tmp_path: "Path") -> None:
    blob = _gfx_blob()
    path = tmp_path / "pfp.bin"
    path.write_bytes(blob)

    image = load_firmware(_local_entry(blob), local_path=path)

    assert image.text.data == bytes(range(16))


def test_local_loader_rejects_hash_mismatch(tmp_path: "Path") -> None:
    blob = _gfx_blob()
    path = tmp_path / "pfp.bin"
    path.write_bytes(blob)
    entry = replace(_local_entry(blob), expected_sha256="0" * 64)

    with pytest.raises(FirmwareHashError, match="SHA-256 mismatch") as error:
        load_firmware(entry, local_path=path)

    assert error.value.actual_sha256 == hashlib.sha256(blob).hexdigest()
    assert error.value.entry is entry


def test_local_read_failure_has_typed_error(tmp_path: "Path") -> None:
    with pytest.raises(FirmwareReadError, match="Failed to read"):
        load_firmware(_local_entry(_gfx_blob()), local_path=tmp_path / "missing.bin")


def test_url_loader_validates_hash_and_parses(monkeypatch: pytest.MonkeyPatch) -> None:
    blob = _gfx_blob()
    response = MagicMock()
    response.__enter__.return_value.read.return_value = blob
    urlopen = MagicMock(return_value=response)
    monkeypatch.setattr("chestnut_runtime.amd_firmware.urllib.request.urlopen", urlopen)

    image = load_firmware(_local_entry(blob), timeout=12.0)

    assert image.text.data == bytes(range(16))
    urlopen.assert_called_once_with("https://example.invalid/pfp.bin", timeout=12.0)


def test_url_failure_has_typed_error(monkeypatch: pytest.MonkeyPatch) -> None:
    urlopen = MagicMock(side_effect=urllib.error.URLError("offline"))
    monkeypatch.setattr("chestnut_runtime.amd_firmware.urllib.request.urlopen", urlopen)

    with pytest.raises(FirmwareFetchError, match="Failed to fetch") as error:
        load_firmware(_local_entry(_gfx_blob()))

    assert isinstance(error.value.__cause__, urllib.error.URLError)
