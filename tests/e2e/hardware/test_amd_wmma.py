import json
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING

import numpy as np

from chestnut_runtime import (
    GFX1200_FIRMWARE_CATALOG,
    AmdGfxHealth,
    AmdGfxReadiness,
    AmdWmmaResult,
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
    run_amd_wmma,
    setup_pci_bars,
)
from chestnut_runtime.amd_page_tables import PAGE_TABLE_ENTRIES

if TYPE_CHECKING:
    from collections.abc import Sequence

    from chestnut_runtime.amd_discovery import AmdDiscovery
    from chestnut_runtime.pci import PciBarInfo
    from chestnut_runtime.usb_session import UsbSession

_ROOT_PHYSICAL_ADDRESS_MASK = 0x0000FFFFFFFFF000
_MEC_PIPE0_RESET = 1 << 16
_MEC_PIPE0_ACTIVE = 1 << 26
_MEC_HALT = 1 << 30
_SMALL_N = 128
_PERFORMANCE_N = 4096
_WARMUPS = 3
_ITERATIONS = 7
_MINIMUM_TFLOPS = 35.0
_MAX_RELATIVE_ERROR = 1e-2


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


def _run_and_check(  # noqa: PLR0913 - explicit independent benchmark controls
    session: "UsbSession",
    discovery: "AmdDiscovery",
    bars: "Sequence[PciBarInfo]",
    *,
    n: int,
    seed: int,
    warmups: int,
    iterations: int,
) -> AmdWmmaResult:
    generator = np.random.default_rng(seed)
    a = generator.standard_normal((n, n), dtype=np.float32).astype(np.float16)
    b = generator.standard_normal((n, n), dtype=np.float32).astype(np.float16)
    bt = np.ascontiguousarray(b.T)
    c = np.zeros((n, n), dtype=np.float16)
    result = run_amd_wmma(
        session,
        discovery,
        a.tobytes(),
        bt.tobytes(),
        c.tobytes(),
        n=n,
        bars=bars,
        timeout=30.0,
        warmups=warmups,
        iterations=iterations,
    )
    reference = a[:64].astype(np.float32) @ b.astype(np.float32)
    output = np.asarray(result.output, dtype=np.float32).reshape(64, n)
    relative_error = float(np.abs(output - reference).max() / np.abs(reference).max())
    assert relative_error < _MAX_RELATIVE_ERROR, (
        f"WMMA N={n} relative error was {relative_error:.3e}"
    )
    return result


def test_wmma_small_correctness_then_n4096_gpu_performance() -> None:
    pfp = load_firmware(GFX1200_FIRMWARE_CATALOG.require(FirmwareKind.PFP), timeout=60.0)
    me = load_firmware(GFX1200_FIRMWARE_CATALOG.require(FirmwareKind.ME), timeout=60.0)
    mec = load_firmware(GFX1200_FIRMWARE_CATALOG.require(FirmwareKind.MEC), timeout=60.0)
    devices = discover_usb_devices()
    assert devices, "No accessible Chestnut USB adapter discovered"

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

        small = _run_and_check(
            session,
            discovery,
            bars,
            n=_SMALL_N,
            seed=0xC0FFEE,
            warmups=0,
            iterations=1,
        )
        wall_started = perf_counter()
        result = _run_and_check(
            session,
            discovery,
            bars,
            n=_PERFORMANCE_N,
            seed=0xB16B00B5,
            warmups=_WARMUPS,
            iterations=_ITERATIONS,
        )
        wall_seconds = perf_counter() - wall_started

        root_after = tuple(memory.read_entry(root, index) for index in range(PAGE_TABLE_ENTRIES))
        vm_after = read_vmid0_state(session, discovery, bars=bars)
        health_after = read_amd_gfx(session, discovery, bars=bars)

    assert small.dispatch.workgroup_counts == (1, 1, 1)
    assert result.dispatch.workgroup_counts == (32, 32, 1)
    assert result.dispatch.local_size == (128, 1, 1)
    assert len(result.warmup_timings) == _WARMUPS
    assert len(result.timings) == _ITERATIONS
    best = result.best_timing
    print(  # noqa: T201 - emit the opted-in hardware benchmark result
        f"WMMA N={_PERFORMANCE_N} ticks/us=100 best={best.elapsed_ticks} ticks "
        f"({best.elapsed_microseconds:.3f} us), {result.best_tflops:.2f} TFLOPS; "
        f"warmups={len(result.warmup_timings)}, measured={len(result.timings)}; "
        f"end_to_end_wall={wall_seconds:.3f}s (compile/allocation/transfers/readback)"
    )
    artifact = Path("artifacts/v0.1/wmma-4096.json")
    artifact.parent.mkdir(parents=True, exist_ok=True)
    artifact.write_text(
        json.dumps(
            {
                "n": result.n,
                "seed": 0xB16B00B5,
                "gpu_clock_ticks_per_microsecond": 100,
                "warmup_ticks": [timing.elapsed_ticks for timing in result.warmup_timings],
                "measured_ticks": [timing.elapsed_ticks for timing in result.timings],
                "best_ticks": best.elapsed_ticks,
                "best_microseconds": best.elapsed_microseconds,
                "best_tflops": result.best_tflops,
                "wall_seconds": wall_seconds,
                "wall_includes": "compilation, allocation, transfers, dispatch, and readback",
                "correctness_rows": 64,
                "maximum_relative_error_limit": _MAX_RELATIVE_ERROR,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    assert result.best_tflops >= _MINIMUM_TFLOPS
    assert root_after == root_before
    assert vm_after == vm_before
    assert health_after.reset_readiness is AmdGfxReadiness.READY
    assert not health_after.hqd_active
    assert health_after.grbm_gfx_control == 0
