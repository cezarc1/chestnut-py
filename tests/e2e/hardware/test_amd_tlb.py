from chestnut_runtime import (
    discover_amd,
    discover_usb_devices,
    flush_mm_tlb,
    open_usb_session,
    read_amd_state,
    read_vmid0_state,
    setup_pci_bars,
)


def test_mm_tlb_flush_preserves_validated_vmid0_and_live_state() -> None:
    devices = discover_usb_devices()
    assert devices, "No accessible Chestnut USB adapter discovered"

    with open_usb_session(devices[0]) as session:
        bars = setup_pci_bars(session)
        discovery = discover_amd(session, bars=bars)
        live_before = read_amd_state(session, discovery, bars=bars)
        vm_before = read_vmid0_state(session, discovery, bars=bars)
        flush_mm_tlb(session, discovery, bars=bars)
        vm_after = read_vmid0_state(session, discovery, bars=bars)
        live_after = read_amd_state(session, discovery, bars=bars)

    assert vm_after == vm_before
    assert live_after.boot_state is live_before.boot_state
    for field in (
        "scratch_reg6",
        "scratch_reg7",
        "cp_status",
        "gc_protection_fault_status",
        "mm_protection_fault_status",
    ):
        assert getattr(live_after, field) == getattr(live_before, field)
