from chestnut_runtime import (
    SCRATCH_MINIMUM_FREE_RANGE_SIZE,
    SCRATCH_VIRTUAL_ADDRESS,
    StreamCounters,
    discover_amd,
    discover_usb_devices,
    get_bar0_page_table_memory,
    open_usb_session,
    read_amd_state,
    read_vmid0_state,
    run_amd_scratch_mapping,
    setup_pci_bars,
)
from chestnut_runtime.amd_page_tables import PAGE_TABLE_ENTRIES
from chestnut_runtime.stream_stats import wrap_counting_session

_ROOT_PHYSICAL_ADDRESS_MASK = 0x0000FFFFFFFFF000


def test_scratch_mapping_preserves_existing_root_and_walks_real_bar0_tables() -> None:
    devices = discover_usb_devices()
    assert devices, "No accessible Chestnut USB adapter discovered"

    with open_usb_session(devices[0]) as session:
        bars = setup_pci_bars(session)
        discovery = discover_amd(session, bars=bars)
        live_before = read_amd_state(session, discovery, bars=bars)
        vm_before = read_vmid0_state(session, discovery, bars=bars)
        memory = get_bar0_page_table_memory(session, bars)
        root = vm_before.mm_base & _ROOT_PHYSICAL_ADDRESS_MASK
        root_before = tuple(memory.read_entry(root, index) for index in range(PAGE_TABLE_ENTRIES))
        assert memory.read_table(root) == root_before

        counters = StreamCounters()
        counted_session = wrap_counting_session(session, counters)
        result = run_amd_scratch_mapping(counted_session, discovery, bars=bars)
        # Bulk 4 KiB read_table/zero_table + 8 B PTEs + MMIO TLB flushes keep total USB ops < 64
        # (vs > 6,000 dword transfers before bulk page-table operations).
        assert 0 < counters.usb_reads < 64
        assert 0 < counters.usb_writes < 32

        root_after = tuple(memory.read_entry(root, index) for index in range(PAGE_TABLE_ENTRIES))
        assert memory.read_table(root) == root_after
        leaf = result.walk.entries[-1]
        leaf_after = memory.read_entry(leaf.table_physical_address, leaf.index)
        vm_after = read_vmid0_state(session, discovery, bars=bars)
        live_after = read_amd_state(session, discovery, bars=bars)

    selected = result.carve_out.selected_free_range
    assert selected in result.carve_out.free_ranges
    assert selected.size >= SCRATCH_MINIMUM_FREE_RANGE_SIZE
    assert result.root_physical_address == root
    assert result.mapping.virtual_address == SCRATCH_VIRTUAL_ADDRESS
    assert result.mapping.physical_address == selected.physical_address
    assert result.walk.physical_address == selected.physical_address
    assert result.walk.mapping == result.mapping
    allocated = [result.mapping.physical_address]
    allocated.extend(entry.table_physical_address for entry in result.walk.entries[1:])
    assert all(selected.physical_address <= address < selected.end for address in allocated)
    occupied = (
        *result.carve_out.table_physical_ranges,
        *result.carve_out.mapped_physical_ranges,
    )
    assert all(
        selected.end <= existing.physical_address or existing.end <= selected.physical_address
        for existing in occupied
    )
    assert result.remaining_table_physical_addresses == (root,)
    assert root_after == root_before
    assert leaf_after == 0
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
