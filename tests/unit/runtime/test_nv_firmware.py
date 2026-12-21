import hashlib
import io
import struct
from pathlib import Path

import pytest

from chestnut_runtime.amd_firmware import FirmwareFetchError, FirmwareFormatError
from chestnut_runtime.nv_firmware import (
    BOOTER_ENGINE_MASK,
    BOOTER_PKC_OFFSET,
    BOOTER_UCODE_ID,
    NV_AD102_FIRMWARE,
    NvFirmwareEntry,
    NvFirmwareFormatError,
    NvFirmwareKind,
    elf_sections,
    load_nv_firmware_bytes,
    nv_firmware_cached,
    nv_firmware_entry,
    parse_nv_bin_header,
    parse_nv_booter_load,
    parse_nv_bootloader,
    parse_nv_gsp_firmware,
)
from tests.unit.runtime.nv_samples import (
    BOOTER_IMAGE,
    BOOTER_PATCH_LOC,
    BOOTER_SIGNATURES,
    BOOTLOADER_IMAGE,
    booter_blob,
    bootloader_blob,
    elf_blob,
)

BASE = "https://github.com/tinygrad/open-gpu-kernel-modules/releases/download/firmware-570.190"


def test_the_catalog_pins_the_three_files_exactly() -> None:
    assert [
        (e.filename, e.source_url, e.expected_sha256, e.size_bytes) for e in NV_AD102_FIRMWARE
    ] == [
        (
            "nv_570.190_ad102_booter_load.bin",
            f"{BASE}/ad102-booter_load-570.190.bin",
            "8b293e19b637c5e22c87a2428d1c71bb13e0904e8a88ac6b3c6c1f2679c6e37a",
            57720,
        ),
        (
            "nv_570.190_ad102_bootloader.bin",
            f"{BASE}/ad102-bootloader-570.190.bin",
            "65ab2e6b6e0fca95365c4deac79a34582abcfeb15b6ae234138f22e7183118a8",
            36972,
        ),
        (
            "nv_570.190_ga102_gsp.bin",
            f"{BASE}/ga102-gsp-570.190.bin",
            "eb92d12eef04eafac12e31f50ebef097aa236cb389ac651496f8f12e38d1aadd",
            64108272,
        ),
    ]
    assert nv_firmware_entry(NvFirmwareKind.GSP).size_bytes == 64108272


def test_catalog_entries_refuse_plain_http_and_bad_digests() -> None:
    with pytest.raises(ValueError, match="HTTPS"):
        NvFirmwareEntry(NvFirmwareKind.GSP, "x", "http://example.invalid/x", "0" * 64, 1)
    with pytest.raises(ValueError, match="SHA-256"):
        NvFirmwareEntry(NvFirmwareKind.GSP, "x", "https://example.invalid/x", "XYZ", 1)


def _no_network(*_args: object, **_kwargs: object) -> io.BytesIO:
    msg = "no network in tests"
    raise OSError(msg)


def test_a_cached_file_with_the_wrong_hash_is_never_used(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    entry = nv_firmware_entry(NvFirmwareKind.BOOTLOADER)
    (tmp_path / entry.filename).write_bytes(b"\x00" * entry.size_bytes)
    monkeypatch.setattr("chestnut_runtime.amd_firmware.urllib.request.urlopen", _no_network)
    with pytest.raises(FirmwareFetchError):
        load_nv_firmware_bytes(NvFirmwareKind.BOOTLOADER, cache_dir=tmp_path)
    assert not nv_firmware_cached(cache_dir=tmp_path)


def test_a_download_with_the_wrong_hash_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "chestnut_runtime.amd_firmware.urllib.request.urlopen",
        lambda *_a, **_k: io.BytesIO(b"not the bootloader"),
    )
    with pytest.raises(FirmwareFormatError, match="SHA-256 mismatch"):
        load_nv_firmware_bytes(NvFirmwareKind.BOOTLOADER, cache_dir=tmp_path)
    assert not (tmp_path / nv_firmware_entry(NvFirmwareKind.BOOTLOADER).filename).exists()


def test_a_cached_file_is_checked_for_its_catalog_size(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    blob = b"short"
    entry = NvFirmwareEntry(
        NvFirmwareKind.BOOTLOADER,
        "nv_test.bin",
        "https://example.invalid/x",
        hashlib.sha256(blob).hexdigest(),
        99,
    )
    (tmp_path / entry.filename).write_bytes(blob)
    monkeypatch.setattr("chestnut_runtime.nv_firmware.nv_firmware_entry", lambda _kind: entry)
    monkeypatch.setattr("chestnut_runtime.amd_firmware.urllib.request.urlopen", _no_network)
    with pytest.raises(NvFirmwareFormatError, match="catalog says 99"):
        load_nv_firmware_bytes(NvFirmwareKind.BOOTLOADER, cache_dir=tmp_path)


def test_nothing_cached_means_not_cached(tmp_path: Path) -> None:
    assert not nv_firmware_cached(cache_dir=tmp_path)


def test_the_bin_header_is_read_and_its_magic_checked() -> None:
    header = parse_nv_bin_header(bootloader_blob())
    assert (header.header_offset, header.data_offset, header.data_size) == (0x18, 0x80, 0x100)
    with pytest.raises(NvFirmwareFormatError, match="magic 0xBEEF"):
        parse_nv_bin_header(struct.pack("<I", 0xBEEF) + bootloader_blob()[4:])
    with pytest.raises(NvFirmwareFormatError, match="outside"):
        parse_nv_bin_header(bootloader_blob()[:10])
    with pytest.raises(NvFirmwareFormatError, match="payload"):
        parse_nv_bin_header(bootloader_blob()[:0x100])


def test_the_booter_gets_the_selected_signature_in_its_hole() -> None:
    booter = parse_nv_booter_load(booter_blob(selected=1))
    expected = bytearray(BOOTER_IMAGE)
    expected[BOOTER_PATCH_LOC : BOOTER_PATCH_LOC + 0x20] = BOOTER_SIGNATURES[1]
    assert booter.image == bytes(expected)
    assert (booter.signature_offset, booter.signature_size) == (BOOTER_PATCH_LOC, 0x20)
    load = booter.load
    assert (load.code_offset, load.imem_virt, load.imem_size) == (0x100, 0x100, 0x200)
    assert (load.data_offset, load.dmem_size, load.imem_phys, load.dmem_phys) == (
        0x300,
        0x100,
        0,
        0,
    )
    assert (load.pkc_offset, load.engine_mask, load.ucode_id) == (
        BOOTER_PKC_OFFSET,
        BOOTER_ENGINE_MASK,
        BOOTER_UCODE_ID,
    )
    assert parse_nv_booter_load(booter_blob(selected=0)).image[BOOTER_PATCH_LOC] == 0xA0


def test_the_booter_refuses_signatures_it_cannot_split_or_find() -> None:
    with pytest.raises(NvFirmwareFormatError, match="do not split"):
        parse_nv_booter_load(booter_blob(num_sig=0))
    with pytest.raises(NvFirmwareFormatError, match="outside"):
        parse_nv_booter_load(booter_blob()[:0x60])


def test_the_bootloader_descriptor_names_its_offsets() -> None:
    bootloader = parse_nv_bootloader(bootloader_blob())
    assert bootloader.image == BOOTLOADER_IMAGE
    assert (bootloader.code_offset, bootloader.data_offset, bootloader.manifest_offset) == (
        0x40,
        0x20,
        0x10,
    )
    with pytest.raises(NvFirmwareFormatError, match="code offset"):
        parse_nv_bootloader(bootloader_blob(code=0x100))
    with pytest.raises(NvFirmwareFormatError, match="outside"):
        parse_nv_bootloader(bootloader_blob()[:0x40])


def test_the_gsp_elf_gives_the_image_and_this_chips_signature() -> None:
    blob = elf_blob(
        {
            ".fwimage": b"\x01" * 0x300,
            ".fwsignature_ga10x": b"\x02" * 0x40,
            ".fwsignature_ad10x": b"\x03" * 0x40,
        }
    )
    gsp = parse_nv_gsp_firmware(blob)
    assert gsp.image == b"\x01" * 0x300
    assert gsp.signature == b"\x03" * 0x40
    assert set(elf_sections(blob)) == {
        "",
        ".fwimage",
        ".fwsignature_ga10x",
        ".fwsignature_ad10x",
        ".shstrtab",
    }


def test_the_gsp_elf_refusals() -> None:
    with pytest.raises(NvFirmwareFormatError, match="not an ELF"):
        parse_nv_gsp_firmware(b"\x7fELX" + bytes(100))
    with pytest.raises(NvFirmwareFormatError, match=r"\.fwsignature_ad10x"):
        parse_nv_gsp_firmware(elf_blob({".fwimage": b"\x01" * 16}))
    blob = elf_blob({".fwimage": b"\x01" * 16, ".fwsignature_ad10x": b"\x02" * 16})
    with pytest.raises(NvFirmwareFormatError, match="outside"):
        parse_nv_gsp_firmware(blob[:-20])
    big_endian = blob[:5] + b"\x02" + blob[6:]
    with pytest.raises(NvFirmwareFormatError, match="little-endian"):
        parse_nv_gsp_firmware(big_endian)


def test_a_cached_file_with_the_right_hash_loads_without_the_network(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    blob = bootloader_blob()
    entry = NvFirmwareEntry(
        NvFirmwareKind.BOOTLOADER,
        "nv_test.bin",
        "https://example.invalid/x",
        hashlib.sha256(blob).hexdigest(),
        len(blob),
    )
    (tmp_path / entry.filename).write_bytes(blob)
    monkeypatch.setattr("chestnut_runtime.nv_firmware.nv_firmware_entry", lambda _kind: entry)
    monkeypatch.setattr("chestnut_runtime.amd_firmware.urllib.request.urlopen", _no_network)
    assert load_nv_firmware_bytes(NvFirmwareKind.BOOTLOADER, cache_dir=tmp_path) == blob
