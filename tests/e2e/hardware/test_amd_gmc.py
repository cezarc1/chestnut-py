from chestnut_runtime import (
    MMHUB_HW_ID,
    IpInstance,
    MmioRegion,
    discover_amd,
    discover_usb_devices,
    flush_gc_tlb,
    get_mmio_region,
    init_gc_hub,
    open_usb_session,
    read_vmid0_state,
    setup_pci_bars,
)

_MM_START_OFFSET = 1519
_MM_END_OFFSET = 1551
_MM_BASE_OFFSET = 1487
_MM_CNTL_OFFSET = 1380
_ROOT_PHYSICAL_ADDRESS_MASK = 0x0000FFFFFFFFF000


def _read_pair(mmio: MmioRegion, mmhub: IpInstance, offset: int) -> int:
    low = mmio.read_u32((mmhub.bases[0] + offset) * 4)
    high = mmio.read_u32((mmhub.bases[0] + offset + 1) * 4)
    return low | (high << 32)


def _read_mm_vmid0(mmio: MmioRegion, mmhub: IpInstance) -> tuple[int, int, int, int]:
    return (
        _read_pair(mmio, mmhub, _MM_START_OFFSET),
        _read_pair(mmio, mmhub, _MM_END_OFFSET),
        _read_pair(mmio, mmhub, _MM_BASE_OFFSET),
        mmio.read_u32((mmhub.bases[0] + _MM_CNTL_OFFSET) * 4),
    )


def test_gc_hub_init_enables_vmid0_readback_and_tlb_flush_without_mm_changes() -> None:
    devices = discover_usb_devices()
    assert devices, "No accessible Chestnut USB adapter discovered"

    with open_usb_session(devices[0]) as session:
        bars = setup_pci_bars(session)
        discovery = discover_amd(session, bars=bars)
        mmhub = discovery.require(MMHUB_HW_ID)
        mmio = get_mmio_region(session, bars, 5)
        mm_before = _read_mm_vmid0(mmio, mmhub)
        assert mm_before[2] & 1, "Existing MM VMID0 root is not valid"
        root = mm_before[2] & _ROOT_PHYSICAL_ADDRESS_MASK

        init_gc_hub(session, discovery, root, bars=bars)
        state = read_vmid0_state(session, discovery, bars=bars)
        flush_gc_tlb(session, discovery, bars=bars)
        state_after_flush = read_vmid0_state(session, discovery, bars=bars)
        mm_after = _read_mm_vmid0(mmio, mmhub)

    assert (state.mm_start_pfn, state.mm_end_pfn, state.mm_base, state.mm_cntl) == mm_before
    assert state.gc_base == root | 1
    assert state_after_flush == state
    assert mm_after == mm_before
