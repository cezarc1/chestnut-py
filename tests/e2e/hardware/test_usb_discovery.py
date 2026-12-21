from chestnut_runtime import CHESTNUT_USB_IDS, discover_usb_devices


def test_discovers_accessible_chestnut_usb_adapter() -> None:
    devices = discover_usb_devices()

    assert devices, "No accessible Chestnut USB adapter discovered"
    for device in devices:
        assert (device.vendor_id, device.product_id) in CHESTNUT_USB_IDS
        assert device.location == f"usb:{device.bus_number}-{device.device_address}"
        assert device.bus_number >= 0
        assert device.device_address >= 0
        assert device.product.strip()
