from chestnut_runtime import discover_usb_devices, get_mmio_region, open_usb_session, setup_pci_bars

_RCC_IOV_FUNC_IDENTIFIER_OFFSET = 0xDE5 * 4
_VF_BIT = 0x1
_UNIMPLEMENTED_REGISTER = 0xFFFFFFFF


def test_bar5_rcc_iov_func_identifier_is_present_and_vf_is_clear() -> None:
    devices = discover_usb_devices()
    assert devices, "No accessible Chestnut USB adapter discovered"

    with open_usb_session(devices[0]) as session:
        bars = setup_pci_bars(session)
        bar5 = get_mmio_region(session, bars, 5)
        identifier = bar5.read_u32(_RCC_IOV_FUNC_IDENTIFIER_OFFSET)

    assert identifier != _UNIMPLEMENTED_REGISTER
    assert identifier & _VF_BIT == 0
