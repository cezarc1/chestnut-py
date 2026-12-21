from chestnut_runtime import (
    GFX1200_FIRMWARE_CATALOG,
    AmdGfxReadiness,
    BootState,
    FirmwareKind,
    discover_amd,
    discover_usb_devices,
    load_firmware,
    open_usb_session,
    read_amd_gfx,
    read_amd_state,
    reset_amd_mec,
    setup_pci_bars,
)


def test_guarded_mec_reset_restores_readiness_and_resident_entries() -> None:
    pfp = load_firmware(GFX1200_FIRMWARE_CATALOG.require(FirmwareKind.PFP), timeout=60.0)
    me = load_firmware(GFX1200_FIRMWARE_CATALOG.require(FirmwareKind.ME), timeout=60.0)
    mec = load_firmware(GFX1200_FIRMWARE_CATALOG.require(FirmwareKind.MEC), timeout=60.0)
    devices = discover_usb_devices()
    assert devices, "No accessible Chestnut USB adapter discovered"

    with open_usb_session(devices[0]) as session:
        bars = setup_pci_bars(session)
        discovery = discover_amd(session, bars=bars)
        state = read_amd_state(session, discovery, bars=bars)
        before = read_amd_gfx(session, discovery, bars=bars)
        assert state.boot_state is BootState.AM_PARTIAL_BOOT_CANDIDATE
        assert before.reset_readiness is AmdGfxReadiness.READY
        assert before.rlc_bootload_complete
        assert not before.hqd_active

        after = reset_amd_mec(
            session,
            discovery,
            pfp=pfp,
            me=me,
            mec=mec,
            bars=bars,
        )

    assert after.reset_readiness is AmdGfxReadiness.READY
    assert after.reset_blockers == ()
    assert after.rlc_bootload_complete
    assert not after.hqd_active
    assert after.grbm_gfx_control == before.grbm_gfx_control
    assert after.pfp_entry_address == pfp.entry_address
    assert after.me_entry_address == me.entry_address
    assert after.mec_entry_address == mec.entry_address
