import pytest

from chestnut_runtime import (
    GFX1200_FIRMWARE_CATALOG,
    FirmwareCatalogEntry,
    FirmwareKind,
    FirmwareSegmentRole,
    load_firmware,
)


@pytest.mark.parametrize(
    "entry",
    GFX1200_FIRMWARE_CATALOG.entries,
    ids=lambda entry: entry.kind.value,
)
def test_real_gfx1200_firmware_hash_and_layout(entry: FirmwareCatalogEntry) -> None:
    image = load_firmware(entry, timeout=60.0)

    assert image.kind is entry.kind
    assert image.header.size_bytes > image.header.header_size_bytes
    assert (image.header.ip_version_major, image.header.ip_version_minor) == (12, 0)
    assert image.text.size > 0
    for segment in image.segments:
        assert segment.size > 0
        assert segment.offset >= image.header.header_size_bytes
        assert segment.offset + segment.size <= image.header.size_bytes

    if entry.kind in (FirmwareKind.PFP, FirmwareKind.ME, FirmwareKind.MEC):
        assert image.data is not None
        assert image.entry_address is not None
    elif entry.kind is FirmwareKind.IMU:
        assert image.data is not None
        assert image.entry_address is None
    else:
        assert image.data is None
        assert image.segment(FirmwareSegmentRole.IRAM).size > 0
        assert image.segment(FirmwareSegmentRole.DRAM).size > 0
        assert image.entry_address is None
