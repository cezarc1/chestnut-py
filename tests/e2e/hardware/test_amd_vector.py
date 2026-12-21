from chestnut_runtime import (
    GFX1200_FIRMWARE_CATALOG,
    AmdGfxHealth,
    AmdGfxReadiness,
    BootState,
    FirmwareImage,
    FirmwareKind,
    clear_amd_gc_protection_fault,
    discover_amd,
    discover_usb_devices,
    finalize_amd_state,
    get_bar0_page_table_memory,
    load_firmware,
    open_usb_session,
    read_amd_gfx,
    read_amd_state,
    read_vmid0_state,
    reset_amd_mec,
    run_amd_nop_queue,
    run_amd_vector_add,
    setup_pci_bars,
)
from chestnut_runtime.amd_page_tables import PAGE_TABLE_ENTRIES

_ROOT_PHYSICAL_ADDRESS_MASK = 0x0000FFFFFFFFF000
_MEC_PIPE0_RESET = 1 << 16
_MEC_PIPE0_ACTIVE = 1 << 26
_MEC_HALT = 1 << 30
_DISPATCH_DWORDS = 54
_NOP_DWORDS = 10
_VECTOR_FLOAT_COUNT = 256


def _reset_needed(
    health: AmdGfxHealth,
    pfp: FirmwareImage,
    me: FirmwareImage,
    mec: FirmwareImage,
) -> bool:
    entries_match = (
        health.pfp_entry_address == pfp.entry_address
        and health.me_entry_address == me.entry_address
        and health.mec_entry_address == mec.entry_address
    )
    control_ready = health.cp_mec_rs64_control & _MEC_PIPE0_ACTIVE
    control_ready &= not health.cp_mec_rs64_control & (_MEC_PIPE0_RESET | _MEC_HALT)
    return not entries_match or not control_ready


def test_vector_add_matches_cpu_and_releases_queue() -> None:
    pfp = load_firmware(GFX1200_FIRMWARE_CATALOG.require(FirmwareKind.PFP), timeout=60.0)
    me = load_firmware(GFX1200_FIRMWARE_CATALOG.require(FirmwareKind.ME), timeout=60.0)
    mec = load_firmware(GFX1200_FIRMWARE_CATALOG.require(FirmwareKind.MEC), timeout=60.0)
    devices = discover_usb_devices()
    assert devices, "No accessible Chestnut USB adapter discovered"

    input_a = tuple(float(i) for i in range(256))
    input_b = tuple(float(255 - i) for i in range(256))
    expected = tuple(a + b for a, b in zip(input_a, input_b, strict=True))
    with open_usb_session(devices[0]) as session:
        bars = setup_pci_bars(session)
        discovery = discover_amd(session, bars=bars)
        state_before = read_amd_state(session, discovery, bars=bars)
        if state_before.gc_protection_fault_status:
            clear_amd_gc_protection_fault(session, discovery, bars=bars)
            state_before = read_amd_state(session, discovery, bars=bars)
        if state_before.scratch_reg6:
            finalize_amd_state(session, discovery, bars=bars)
            state_before = read_amd_state(session, discovery, bars=bars)
        health = read_amd_gfx(session, discovery, bars=bars)
        assert state_before.boot_state is BootState.AM_PARTIAL_BOOT_CANDIDATE
        assert health.reset_readiness is AmdGfxReadiness.READY
        if _reset_needed(health, pfp, me, mec):
            health = reset_amd_mec(session, discovery, pfp=pfp, me=me, mec=mec, bars=bars)
        assert health.reset_readiness is AmdGfxReadiness.READY

        vm_before = read_vmid0_state(session, discovery, bars=bars)
        memory = get_bar0_page_table_memory(session, bars)
        root = vm_before.mm_base & _ROOT_PHYSICAL_ADDRESS_MASK
        root_before = tuple(memory.read_entry(root, index) for index in range(PAGE_TABLE_ENTRIES))

        nop_result = run_amd_nop_queue(session, discovery, bars=bars, timeout=5.0)
        result = run_amd_vector_add(
            session,
            discovery,
            input_a,
            input_b,
            bars=bars,
            timeout=5.0,
        )

        root_after = tuple(memory.read_entry(root, index) for index in range(PAGE_TABLE_ENTRIES))
        vm_after = read_vmid0_state(session, discovery, bars=bars)
        health_after = read_amd_gfx(session, discovery, bars=bars)

    assert nop_result.completion_value == 1
    assert nop_result.wptr == _NOP_DWORDS
    assert result.output == expected
    assert len(result.output) == _VECTOR_FLOAT_COUNT
    assert result.wptr == _DISPATCH_DWORDS
    assert result.dispatch.global_size == (256, 1, 1)
    assert result.dispatch.local_size == (64, 1, 1)
    assert result.dispatch.wave32
    assert result.remaining_table_physical_addresses == (root,)
    assert root_after == root_before
    assert vm_after == vm_before
    assert health_after.reset_readiness is AmdGfxReadiness.READY
    assert not health_after.hqd_active
    assert health_after.grbm_gfx_control == 0
