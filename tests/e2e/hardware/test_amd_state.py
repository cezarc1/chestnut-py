from dataclasses import replace

from chestnut_runtime import (
    AmdStateSnapshot,
    discover_amd,
    discover_usb_devices,
    open_usb_session,
    read_amd_state,
    setup_pci_bars,
)

_UNIMPLEMENTED_REGISTER = 0xFFFFFFFF


def _register_values(snapshot: AmdStateSnapshot) -> tuple[int, ...]:
    return (
        snapshot.scratch_reg5,
        snapshot.scratch_reg6,
        snapshot.scratch_reg7,
        snapshot.grbm_status,
        snapshot.cp_status,
        snapshot.gc_protection_fault_status,
        snapshot.mm_protection_fault_status,
        snapshot.psp_sos_status,
        snapshot.smu_message,
        snapshot.smu_parameter,
        snapshot.smu_response,
    )


def _print_snapshot(label: str, snapshot: AmdStateSnapshot) -> None:
    fields = (
        "scratch_reg5",
        "scratch_reg6",
        "scratch_reg7",
        "grbm_status",
        "cp_status",
        "gc_protection_fault_status",
        "mm_protection_fault_status",
        "psp_sos_status",
        "smu_message",
        "smu_parameter",
        "smu_response",
    )
    lines = [f"{label}.boot_state={snapshot.boot_state.value}"]
    lines.extend(
        f"{label}.{name}=0x{value:08X}"
        for name, value in zip(fields, _register_values(snapshot), strict=True)
    )
    print("\n".join(lines))  # noqa: T201 - opted-in hardware runs report raw evidence


def test_amd_state_two_snapshots_are_present_and_stable() -> None:
    devices = discover_usb_devices()
    assert devices, "No accessible Chestnut USB adapter discovered"

    with open_usb_session(devices[0]) as session:
        bars = setup_pci_bars(session)
        discovery = discover_amd(session, bars=bars)
        first = read_amd_state(session, discovery, bars=bars)
        second = read_amd_state(session, discovery, bars=bars)

    _print_snapshot("first", first)
    _print_snapshot("second", second)
    # The PSP's secure OS counts its uptime here, about a hundred times a second, so this
    # one register moves between two reads; everything else must hold still.
    assert replace(second, psp_sos_status=first.psp_sos_status) == first
    assert second.psp_sos_status >= first.psp_sos_status > 0
    assert all(value != _UNIMPLEMENTED_REGISTER for value in _register_values(first))
    assert all(value != _UNIMPLEMENTED_REGISTER for value in _register_values(second))
