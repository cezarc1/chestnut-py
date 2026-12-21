from chestnut_runtime import (
    AmdGfxHealth,
    AmdGfxReadiness,
    discover_amd,
    discover_usb_devices,
    open_usb_session,
    read_amd_gfx,
    setup_pci_bars,
)

_EXPECTED_RESIDENT_ENTRY = 0x7000000003000


def _print_snapshot(snapshot: AmdGfxHealth) -> None:
    lines = [
        f"reset_readiness={snapshot.reset_readiness.value}",
        f"reset_blockers={[blocker.value for blocker in snapshot.reset_blockers]}",
        f"pfp_entry_address=0x{snapshot.pfp_entry_address:X}",
        f"me_entry_address=0x{snapshot.me_entry_address:X}",
        f"mec_entry_address=0x{snapshot.mec_entry_address:X}",
    ]
    lines.extend(
        f"{name}=0x{value:08X}"
        for name, value in (
            ("grbm_gfx_control", snapshot.grbm_gfx_control),
            ("rlc_bootload_status", snapshot.rlc_bootload_status),
            ("cp_hqd_active", snapshot.cp_hqd_active),
            ("cp_mec_rs64_control", snapshot.cp_mec_rs64_control),
            ("grbm_status", snapshot.grbm_status),
            ("cp_status", snapshot.cp_status),
        )
    )
    print("\n".join(lines))  # noqa: T201 - opted-in hardware runs report raw evidence


def test_amd_gfx_resident_entries_and_readiness_without_state_changes() -> None:
    devices = discover_usb_devices()
    assert devices, "No accessible Chestnut USB adapter discovered"

    with open_usb_session(devices[0]) as session:
        bars = setup_pci_bars(session)
        discovery = discover_amd(session, bars=bars)
        snapshot = read_amd_gfx(session, discovery, bars=bars)
        repeated = read_amd_gfx(session, discovery, bars=bars)

    _print_snapshot(snapshot)
    assert snapshot.pfp_entry_address == _EXPECTED_RESIDENT_ENTRY
    assert snapshot.me_entry_address == _EXPECTED_RESIDENT_ENTRY
    assert snapshot.mec_entry_address == _EXPECTED_RESIDENT_ENTRY
    assert repeated.grbm_gfx_control == snapshot.grbm_gfx_control
    assert repeated.pfp_entry_address == snapshot.pfp_entry_address
    assert repeated.me_entry_address == snapshot.me_entry_address
    assert repeated.mec_entry_address == snapshot.mec_entry_address

    if snapshot.reset_readiness is AmdGfxReadiness.READY:
        assert snapshot.reset_blockers == ()
        assert snapshot.rlc_bootload_complete
        assert not snapshot.hqd_active
    else:
        assert snapshot.reset_readiness is AmdGfxReadiness.NOT_READY
        assert snapshot.reset_blockers
