import traceback
from dataclasses import replace
from typing import TYPE_CHECKING

import pytest
import torch

from chestnut_py import register_device
from chestnut_runtime import (
    AMD_SDMA_MIN_TRANSFER_BYTES,
    ASM24_D2H_CHUNK_SIZE,
    ASM24_H2D_CHUNK_SIZE,
    MemoryContext,
    StreamOptions,
    read_amd_state,
)

if TYPE_CHECKING:
    from collections.abc import Callable

_DEV = "chestnut"
_GUARD_LEN = 32
_GUARD_BYTE = 0xA5


def _sdma_options(*, in_stream_visibility: bool = True) -> StreamOptions:
    base = StreamOptions.from_environment()
    return replace(
        base,
        synchronous=False,
        sdma_transfers=True,
        in_stream_visibility=in_stream_visibility,
    )


def _assert_zero_protection_faults(context: MemoryContext) -> None:
    snapshot = read_amd_state(context._session, context._discovery, bars=context._bars)
    assert snapshot.gc_protection_fault_status == 0
    assert snapshot.mm_protection_fault_status == 0


def _run_with_pytorch(options: StreamOptions, body: "Callable[[MemoryContext], None]") -> None:
    with MemoryContext.open(stream_options=options) as context:
        register_device(context)
        failure = None
        try:
            body(context)
            _assert_zero_protection_faults(context)
        except Exception:  # noqa: BLE001
            failure = traceback.format_exc()
        if failure is not None:
            raise AssertionError(failure)


def _pattern_bytes(length: int, seed: int) -> bytes:
    block = bytes(((idx * 131 + seed) & 0xFF) for idx in range(4099))
    repeats = (length // len(block)) + 1
    return (block * repeats)[:length]


def test_sdma_size_and_alignment_sweep_across_boundary_thresholds() -> None:
    sizes = (
        1,
        3,
        511,
        512,
        513,
        AMD_SDMA_MIN_TRANSFER_BYTES - 1,
        AMD_SDMA_MIN_TRANSFER_BYTES,
        AMD_SDMA_MIN_TRANSFER_BYTES + 1,
        ASM24_H2D_CHUNK_SIZE - 1,
        ASM24_H2D_CHUNK_SIZE,
        ASM24_H2D_CHUNK_SIZE + 1,
        2 * ASM24_H2D_CHUNK_SIZE - 1,
        2 * ASM24_H2D_CHUNK_SIZE,
        2 * ASM24_H2D_CHUNK_SIZE + 1,
        ASM24_D2H_CHUNK_SIZE - 1,
        ASM24_D2H_CHUNK_SIZE,
        ASM24_D2H_CHUNK_SIZE + 1,
        2 * ASM24_D2H_CHUNK_SIZE - 1,
        2 * ASM24_D2H_CHUNK_SIZE,
        2 * ASM24_D2H_CHUNK_SIZE + 1,
        (2 << 20) + 17,
    )
    offsets = (0, 1, 2, 3, 7)
    max_alloc = max(sizes) + max(offsets) + 2 * _GUARD_LEN
    guard = bytes([_GUARD_BYTE]) * _GUARD_LEN

    with MemoryContext.open(stream_options=_sdma_options()) as context:
        va = context.allocate(max_alloc)
        try:
            for idx, size in enumerate(sizes):
                active_offsets = offsets if size <= (ASM24_H2D_CHUNK_SIZE + 1) else (0, 3, 7)
                payload = _pattern_bytes(size, seed=17 + idx * 29)
                for off in active_offsets:
                    span = _GUARD_LEN + off + size + _GUARD_LEN
                    context.write_va(va, bytes([_GUARD_BYTE]) * span)
                    target = va + _GUARD_LEN + off
                    context.write_va(target, payload)
                    assert context.read_va(target, size) == payload
                    full = bytearray(span)
                    assert context.read_va_into(va, full) == span
                    assert bytes(full[: _GUARD_LEN + off]) == bytes([_GUARD_BYTE]) * (
                        _GUARD_LEN + off
                    )
                    assert bytes(full[_GUARD_LEN + off : _GUARD_LEN + off + size]) == payload
                    assert bytes(full[_GUARD_LEN + off + size :]) == guard
            _assert_zero_protection_faults(context)
        finally:
            if not context._poisoned:
                context.free(va)


def _build_dtype_pair(
    dtype: torch.dtype,
    total_elems: int,
    gen: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    idx = torch.arange(total_elems, dtype=torch.int64)
    if dtype in (torch.bfloat16, torch.float16, torch.float32):
        sentinel = ((idx % 97) - 200).to(dtype)
        payload = torch.randn(total_elems, generator=gen, dtype=torch.float32).to(dtype)
        return sentinel, payload
    if dtype is torch.uint8:
        sentinel = ((idx * 41 + 0x5A) & 0xFF).to(torch.uint8)
        payload = torch.randint(0, 256, (total_elems,), generator=gen, dtype=torch.int64).to(
            torch.uint8
        )
        return sentinel, payload
    if dtype is torch.int64:
        sentinel = (idx * 65537) ^ 0x1234_5678_9ABC_DEF0
        payload = torch.randint(
            -(1 << 40),
            1 << 40,
            (total_elems,),
            generator=gen,
            dtype=torch.int64,
        )
        return sentinel, payload
    msg = f"Unsupported test dtype {dtype}"
    raise AssertionError(msg)


def test_sdma_pytorch_non_zero_storage_offset_slices_all_dtypes() -> None:
    def body(_context: MemoryContext) -> None:
        gen = torch.Generator(device="cpu").manual_seed(20261216)
        dtypes = (torch.bfloat16, torch.float16, torch.float32, torch.uint8, torch.int64)
        target_bytes = (
            AMD_SDMA_MIN_TRANSFER_BYTES,
            ASM24_H2D_CHUNK_SIZE + 37,
            ASM24_D2H_CHUNK_SIZE + 53,
        )
        for dtype in dtypes:
            itemsize = dtype.itemsize
            for nbytes in target_bytes:
                count = (nbytes + itemsize - 1) // itemsize
                lead = 5
                tail = 7
                sentinel, cpu_src = _build_dtype_pair(dtype, count + lead + tail, gen)
                dev_full = sentinel.to(_DEV)
                dev_slice = dev_full[lead : lead + count]
                cpu_slice = cpu_src[3 : 3 + count]
                dev_slice.copy_(cpu_slice)
                assert torch.equal(dev_slice.cpu(), cpu_slice)
                assert torch.equal(dev_full[:lead].cpu(), sentinel[:lead])
                assert torch.equal(dev_full[lead + count :].cpu(), sentinel[lead + count :])
                del dev_slice, dev_full

    _run_with_pytorch(_sdma_options(), body)


def test_sdma_adversarial_sentinel_collision_payload() -> None:
    def body(_context: MemoryContext) -> None:
        dword_count = (2 << 20) // 4
        idx = torch.arange(dword_count, dtype=torch.int64)
        # Every dword carries the 0x51000000 ASM24 sentinel prefix.
        first_words = ((0x5100_0000 | (idx & 0xFFFF)) - (1 << 31)).to(torch.int32)
        second_words = ((0x5100_0000 | ((idx + 1) & 0xFFFF)) - (1 << 31)).to(torch.int32)

        dev = first_words.to(_DEV)
        assert torch.equal(dev.cpu(), first_words)
        dev.add_(1)
        assert torch.equal(dev.cpu(), first_words + 1)
        dev.copy_(second_words)
        assert torch.equal(dev.cpu(), second_words)
        del dev

    _run_with_pytorch(_sdma_options(), body)


def test_sdma_uint8_usb_fence_wrap_96mib_and_sdma_ring_wrap() -> None:
    def body(context: MemoryContext) -> None:
        # 96 MiB = 386 H2D chunks (> 256 -> wraps 8-bit 0xE0FD fence) and 193 D2H chunks.
        elems = (96 << 20) // 2
        idx = torch.arange(elems, dtype=torch.int64)
        cpu_bf16 = ((idx % 127) - 63).to(torch.bfloat16)

        dev = cpu_bf16.to(_DEV)
        assert torch.equal(dev.cpu(), cpu_bf16)
        # Second 96 MiB D2H crosses 386 cumulative D2H chunks (> 256).
        assert torch.equal(dev.cpu(), cpu_bf16)

        # Drive > 1 MiB of SDMA0 ring commands (> 11,400 H2D chunks = 28 x 96 MiB H2D copies)
        # to exercise physical 1 MiB SDMA0 ring wraparound with NOP tail padding on silicon.
        sdma = context._sdma
        assert sdma is not None
        while sdma._wptr_bytes <= (1 << 20) + (128 << 10):
            dev.copy_(cpu_bf16)
        mutated = (cpu_bf16 + 1.0).to(torch.bfloat16)
        dev.copy_(mutated)
        assert torch.equal(dev.cpu(), mutated)
        del dev

    _run_with_pytorch(_sdma_options(), body)


@pytest.mark.parametrize("in_stream_visibility", [True, False], ids=["in-stream-vis", "host-vis"])
def test_sdma_4way_mixed_pio_sdma_compute_coherency(*, in_stream_visibility: bool) -> None:
    def body(context: MemoryContext) -> None:
        # 1. SDMA H2D -> immediate compute -> < 16 KiB PIO slice read & full SDMA D2H read.
        count = (1 << 20) // 4
        cpu_x = torch.linspace(-3.0, 3.0, count, dtype=torch.float32)
        dev_x = cpu_x.to(_DEV)
        dev_y = dev_x * 2.0 + 3.0
        expected_y = cpu_x * 2.0 + 3.0
        assert torch.equal(dev_y[:128].cpu(), expected_y[:128])
        assert torch.equal(dev_y.cpu(), expected_y)

        # 2. SDMA H2D -> immediate < 16 KiB PIO read + unaligned < 16 KiB PIO RMW -> SDMA D2H.
        raw_len = 64 * 1024
        va = context.allocate(raw_len)
        try:
            base_bytes = _pattern_bytes(raw_len, seed=91)
            context.write_va(va, base_bytes)
            assert context.read_va(va, 64) == base_bytes[:64]
            assert context.read_va(va + raw_len - 64, 64) == base_bytes[-64:]
            patch = b"\xfe\xed\xfa\xce\x11\x22\x33"
            context.write_va(va + 3, patch)
            expected_patched = base_bytes[:3] + patch + base_bytes[3 + len(patch) :]
            assert context.read_va(va, raw_len) == expected_patched

            # 3. < 16 KiB PIO write -> SDMA H2D overwrite -> < 16 KiB PIO read.
            context.write_va(va, b"\x99\x88\x77\x66")
            replacement = _pattern_bytes(raw_len, seed=203)
            context.write_va(va, replacement)
            assert context.read_va(va, 32) == replacement[:32]
            assert context.read_va(va, raw_len) == replacement
        finally:
            context.free(va)

        # 4. Compute WMMA BF16 write -> immediate 2 MiB SDMA D2H .cpu() readback.
        gen = torch.Generator(device="cpu").manual_seed(20261217)
        a_cpu = torch.randn(1024, 1024, generator=gen, dtype=torch.bfloat16)
        b_cpu = torch.randn(1024, 1024, generator=gen, dtype=torch.bfloat16)
        c_dev = torch.matmul(a_cpu.to(_DEV), b_cpu.to(_DEV))
        c_ref = torch.matmul(a_cpu.float(), b_cpu.float()).to(torch.bfloat16)
        torch.testing.assert_close(c_dev.cpu(), c_ref, rtol=1e-2, atol=2e-2)
        del dev_x, dev_y, c_dev

    _run_with_pytorch(_sdma_options(in_stream_visibility=in_stream_visibility), body)


def test_sdma_two_context_warm_reopen_and_clean_pdb2_163_teardown() -> None:
    options = _sdma_options()
    gen = torch.Generator(device="cpu").manual_seed(20261218)
    for round_idx in range(2):
        with MemoryContext.open(stream_options=options) as context:
            register_device(context)
            failure = None
            try:
                src = torch.randn(512, 512, generator=gen, dtype=torch.bfloat16) + float(round_idx)
                dev = src.to(_DEV)
                doubled = dev * 2.0
                assert torch.equal(doubled.cpu(), src * 2.0)
                del dev, doubled
                context.empty_cache()
                _assert_zero_protection_faults(context)
            except Exception:  # noqa: BLE001
                failure = traceback.format_exc()
            if failure is not None:
                raise AssertionError(failure)
