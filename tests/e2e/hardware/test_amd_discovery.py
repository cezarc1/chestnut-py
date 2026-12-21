from chestnut_runtime import (
    GC_HW_ID,
    NBIF_HW_ID,
    SDMA0_HW_ID,
    IpVersion,
    discover_amd,
    discover_usb_devices,
    open_usb_session,
    setup_pci_bars,
)


def test_amd_discovery_matches_gfx1200_device_and_full_bar0() -> None:
    devices = discover_usb_devices()
    assert devices, "No accessible Chestnut USB adapter discovered"

    with open_usb_session(devices[0]) as session:
        bars = setup_pci_bars(session)
        discovery = discover_amd(session, bars=bars)

    assert discovery.require(GC_HW_ID).version == IpVersion(12, 0, 0)
    assert discovery.require(NBIF_HW_ID).version == IpVersion(6, 3, 1)
    assert discovery.require(SDMA0_HW_ID).version == IpVersion(7, 0, 0)
    assert discovery.arch == "gfx1200"
    for hw_id in (GC_HW_ID, NBIF_HW_ID, SDMA0_HW_ID):
        assert discovery.require(hw_id).bases
    bar0 = next(bar for bar in bars if bar.index == 0)
    assert 0 < discovery.vram_size <= bar0.size
