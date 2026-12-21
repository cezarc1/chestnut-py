from dataclasses import replace

import pytest

from chestnut_runtime.amd_pm4 import (
    DispatchSpec,
    RingWrite,
    encode_acquire_mem,
    encode_cs_partial_flush,
    encode_dispatch,
    encode_dispatch_body,
    encode_dispatch_direct,
    encode_full_acquire_mem,
    encode_indirect_buffer,
    encode_light_acquire_mem,
    encode_release_mem,
    encode_wait_reg_mem_memory,
    encode_wait_reg_mem_register,
    write_ring,
)

_PROGRAM_BASE = 0x12345678000
_ENTRY_POINT = 0x100
_KERNARG_ADDRESS = 0x23456789AB00
_COMPLETION_ADDRESS = 0x3456789ABC00
_COMPLETION_VALUE = 0xDEADBEEF
_INDIRECT_BUFFER_DWORDS = 4


def _spec(**changes: object) -> DispatchSpec:
    spec = DispatchSpec(
        program_base=_PROGRAM_BASE,
        entry_point=_ENTRY_POINT,
        kernarg_address=_KERNARG_ADDRESS,
        completion_address=_COMPLETION_ADDRESS,
        rsrc1=0x00110022,
        rsrc2=0x00330084,
        rsrc3=0x00550066,
        global_size=(1024, 128, 64),
        local_size=(256, 1, 1),
        wave32=True,
        completion_value=_COMPLETION_VALUE,
    )
    return replace(spec, **changes)


def test_acquire_mem_after_uploads_exact_packet() -> None:
    assert encode_acquire_mem() == (
        0xC0065800,  # PACKET3(ACQUIRE_MEM, count=6)
        0,
        0xFFFFFFFF,  # Entire 64-bit coherency range, low then masked high
        0xFF,
        0,
        0,
        0,
        0x000003F0,  # GLM/GLK writeback+invalidate; GLV/GL1 invalidate
    )


def test_dispatch_exact_decoded_packet_trace() -> None:
    assert encode_dispatch(_spec()) == (
        # Make uploaded code and argument data visible to the shader.
        0xC0065800,
        0,
        0xFFFFFFFF,
        0xFF,
        0,
        0,
        0,
        0x000003F0,
        # COMPUTE_PGM_LO/HI = (program_base + entry_point) >> 8.
        0xC0027600,
        0x20C,
        0x23456781,
        0x1,
        # COMPUTE_PGM_RSRC1 and RSRC2.
        0xC0027600,
        0x212,
        0x00110022,
        0x00330084,
        # COMPUTE_PGM_RSRC3.
        0xC0017600,
        0x228,
        0x00550066,
        # Clear COMPUTE_RESTART_X/Y/Z so every workgroup is dispatched.
        0xC0037600,
        0x201,
        0,
        0,
        0,
        # COMPUTE_USER_DATA_0/1 points at the vector-add kernarg buffer.
        0xC0027600,
        0x240,
        0x6789AB00,
        0x2345,
        # Clear COMPUTE_RESOURCE_LIMITS before thread dimensions and dispatch.
        0xC0017600,
        0x215,
        0,
        # Start x/y/z, local x/y/z, then reserved zeroes.
        0xC0087600,
        0x204,
        0,
        0,
        0,
        256,
        1,
        1,
        0,
        0,
        # Four by 128 by 64 workgroups; compute, force-start, wave32.
        0xC0031500,
        4,
        128,
        64,
        0x8005,
        # End-of-pipe flush/invalidate event with all release cache actions.
        0xC0064900,
        0x0070F514,
        0x22000000,  # Write low 32 bits; interrupt after write confirmation.
        0x789ABC00,
        0x3456,
        _COMPLETION_VALUE,
        0,
        0,
    )


def test_wave64_initiator_does_not_set_wave32_bit() -> None:
    packet = encode_dispatch_direct(
        _spec(global_size=(128, 1, 1), local_size=(64, 1, 1), wave32=False)
    )
    assert packet == (0xC0031500, 2, 1, 1, 0x0005)


def test_release_mem_has_ordered_completion_semantics() -> None:
    event_type = 20
    end_of_pipe = 5
    cache_flags = 0x0070F000
    packet = encode_release_mem(_spec())
    assert packet[1] & 0x3F == event_type  # CACHE_FLUSH_AND_INV_TS_EVENT
    assert (packet[1] >> 8) & 0xF == end_of_pipe
    assert packet[1] & cache_flags == cache_flags
    assert packet[2] == (1 << 29) | (2 << 24)
    assert packet[3:7] == (0x789ABC00, 0x3456, _COMPLETION_VALUE, 0)


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"program_base": 0x101}, "program_base.*aligned"),
        ({"program_base": 1 << 48}, "program_base.*must be in"),
        ({"entry_point": -4}, "entry_point"),
        ({"entry_point": 2}, "entry_point.*4-byte aligned"),
        ({"entry_point": 4}, "program address.*aligned"),
        ({"entry_point": 1 << 48}, "program address.*must be in"),
        ({"kernarg_address": 0}, "kernarg_address.*must be in"),
        ({"kernarg_address": 4}, "kernarg_address.*aligned"),
        ({"completion_address": 2}, "completion_address.*aligned"),
        ({"rsrc1": -1}, "rsrc1"),
        ({"rsrc2": 1 << 32}, "rsrc2"),
        ({"rsrc3": 1 << 32}, "rsrc3"),
        ({"completion_value": 1 << 32}, "completion_value"),
        ({"local_size": (0, 1, 1)}, "local_size dimensions"),
        ({"local_size": (33, 1, 1)}, "multiple of 32"),
        ({"local_size": (1024, 2, 1)}, "maximum is 1024"),
        ({"global_size": (0, 1, 1)}, "global_size.*positive"),
        ({"global_size": (1023, 128, 64)}, "must be divisible"),
        (
            {"global_size": ((1 << 32) * 256, 1, 1)},
            "workgroup count for axis 0",
        ),
    ],
)
def test_invalid_dispatch_spec(changes: dict[str, object], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        _spec(**changes)


def test_ring_writer_splits_at_wrap_and_preserves_order() -> None:
    next_wptr = 19
    plan = write_ring(range(5), ring_dwords=8, wptr=14)
    assert plan.ring_writes == (
        RingWrite(offset=6, words=(0, 1)),
        RingWrite(offset=0, words=(2, 3, 4)),
    )
    assert plan.wptr == next_wptr
    assert plan.doorbell_value == next_wptr


def test_ring_writer_keeps_exact_fit_in_one_write() -> None:
    next_wptr = 8
    plan = write_ring((7, 8), ring_dwords=8, wptr=6)
    assert plan.ring_writes == (RingWrite(offset=6, words=(7, 8)),)
    assert plan.wptr == next_wptr
    assert plan.doorbell_value == next_wptr


def test_ring_writer_empty_stream_does_not_move_pointer() -> None:
    next_wptr = 11
    plan = write_ring((), ring_dwords=8, wptr=11)
    assert plan.ring_writes == ()
    assert plan.wptr == next_wptr
    assert plan.doorbell_value == next_wptr


@pytest.mark.parametrize(
    ("commands", "ring_dwords", "wptr", "match"),
    [
        ((1,), 0, 0, "ring_dwords.*positive"),
        ((1,), 8, -1, "wptr.*unsigned 64-bit"),
        ((1, 2), 1, 0, "ring capacity"),
        ((-1,), 8, 0, "ring command word"),
        ((1 << 32,), 8, 0, "ring command word"),
        ((1,), 8, (1 << 64) - 1, "overflow 64 bits"),
    ],
)
def test_invalid_ring_write(
    commands: tuple[int, ...], ring_dwords: int, wptr: int, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        write_ring(commands, ring_dwords=ring_dwords, wptr=wptr)


def _header(opcode: int, count: int) -> int:
    return (3 << 30) | (opcode << 8) | ((count - 1) << 16)


def test_wait_reg_mem_register_write_wait_words() -> None:
    assert encode_wait_reg_mem_register(0x1234, 0x1235, 4, 4) == (
        _header(0x3C, 6),
        (1 << 6) | 3,
        0x1234,
        0x1235,
        4,
        4,
        4,
    )


def test_wait_reg_mem_memory_geq_words() -> None:
    assert encode_wait_reg_mem_memory(0x1_2345_6780, 9) == (
        _header(0x3C, 6),
        (1 << 4) | 5,
        0x2345_6780,
        0x1,
        9,
        0xFFFF_FFFF,
        4,
    )
    with pytest.raises(ValueError, match="aligned"):
        encode_wait_reg_mem_memory(0x1002, 1)


def test_indirect_buffer_is_four_aligned_dwords() -> None:
    words = encode_indirect_buffer(0x7100_0010_0000, 54)
    assert words == (_header(0x3F, 3), 0x0010_0000, 0x7100, 54 | (1 << 23))
    assert len(words) == _INDIRECT_BUFFER_DWORDS
    with pytest.raises(ValueError, match="aligned"):
        encode_indirect_buffer(0x7100_0010_0002, 54)
    with pytest.raises(ValueError, match="dword_count"):
        encode_indirect_buffer(0x7100_0010_0000, 0)
    with pytest.raises(ValueError, match="dword_count"):
        encode_indirect_buffer(0x7100_0010_0000, 1 << 20)


def test_full_acquire_mem_sets_every_gcr_invalidate() -> None:
    assert encode_full_acquire_mem() == (_header(0x58, 7), 0, 0xFFFF_FFFF, 0xFF, 0, 0, 0, 0xC3F1)


def test_light_acquire_mem_omits_gli_and_gl2() -> None:
    assert encode_light_acquire_mem() == (_header(0x58, 7), 0, 0xFFFF_FFFF, 0xFF, 0, 0, 0, 0x03F0)
    assert encode_light_acquire_mem() == encode_acquire_mem()


def test_cs_partial_flush_event_words() -> None:
    assert encode_cs_partial_flush() == (_header(0x46, 1), 7 | (4 << 8))


def test_dispatch_body_matches_encode_dispatch_without_acquire_and_release() -> None:
    spec = _spec()
    assert encode_dispatch(spec) == (
        *encode_acquire_mem(),
        *encode_dispatch_body(spec),
        *encode_release_mem(spec),
    )
