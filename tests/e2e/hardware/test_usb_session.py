from chestnut_runtime import discover_usb_devices, open_usb_session

AMD_VENDOR_ID = 0x1002
AMD_DEVICE_ID = 0x7590
REPEATED_SESSION_COUNT = 5


def test_open_adapter_verifies_link_and_reads_amd_identity() -> None:
    devices = discover_usb_devices()
    assert devices, "No accessible Chestnut USB adapter discovered"

    with open_usb_session(devices[0]) as session:
        identity = session.read_identity()

    assert identity.vendor_id == AMD_VENDOR_ID
    assert identity.device_id == AMD_DEVICE_ID


def test_repeated_sessions_release_adapter_resources() -> None:
    devices = discover_usb_devices()
    assert devices, "No accessible Chestnut USB adapter discovered"

    for _ in range(REPEATED_SESSION_COUNT):
        with open_usb_session(devices[0]) as session:
            identity = session.read_identity()
        assert identity.vendor_id == AMD_VENDOR_ID
        assert identity.device_id == AMD_DEVICE_ID
