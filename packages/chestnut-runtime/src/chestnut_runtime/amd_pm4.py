from dataclasses import dataclass
from enum import IntFlag
from typing import TYPE_CHECKING, TypeAlias

if TYPE_CHECKING:
    from collections.abc import Iterable

U32Tuple: TypeAlias = tuple[int, ...]

_U32_LIMIT = 1 << 32
_U64_LIMIT = 1 << 64
_VA_LIMIT = 1 << 48
_PROGRAM_ALIGNMENT = 1 << 8
_ENTRY_ALIGNMENT = 4
_KERNARG_ALIGNMENT = 8
_COMPLETION_ALIGNMENT = 4
_TIMESTAMP_ALIGNMENT = 8
_MAX_LOCAL_THREADS = 1024
_WAVE64_SIZE = 64
_WAVE32_SIZE = 32

_PACKET_TYPE3 = 3 << 30
_PACKET3_NOP = 0x10
_PACKET3_SET_SH_REG = 0x76
_PACKET3_DISPATCH_DIRECT = 0x15
_PACKET3_RELEASE_MEM = 0x49
_PACKET3_ACQUIRE_MEM = 0x58
_PACKET3_WAIT_REG_MEM = 0x3C
_PACKET3_INDIRECT_BUFFER = 0x3F
_PACKET3_EVENT_WRITE = 0x46
_SET_SH_REG_START = 0x2C00
_GC_BASE = 0x1260

_COMPUTE_RESTART_X = 0x1BA1 + _GC_BASE - _SET_SH_REG_START
_COMPUTE_START_X = 0x1BA4 + _GC_BASE - _SET_SH_REG_START
_COMPUTE_PGM_LO = 0x1BAC + _GC_BASE - _SET_SH_REG_START
_COMPUTE_PGM_RSRC1 = 0x1BB2 + _GC_BASE - _SET_SH_REG_START
_COMPUTE_RESOURCE_LIMITS = 0x1BB5 + _GC_BASE - _SET_SH_REG_START
_COMPUTE_PGM_RSRC3 = 0x1BC8 + _GC_BASE - _SET_SH_REG_START
_COMPUTE_USER_DATA_0 = 0x1BE0 + _GC_BASE - _SET_SH_REG_START

_COMPUTE_SHADER_EN = 1 << 0
_FORCE_START_AT_000 = 1 << 2
_CS_W32_EN = 1 << 15


class _AcquireCacheFlags(IntFlag):
    GLI_INV = 1 << 0
    GLM_WB = 1 << 4
    GLM_INV = 1 << 5
    GLK_WB = 1 << 6
    GLK_INV = 1 << 7
    GLV_INV = 1 << 8
    GL1_INV = 1 << 9
    GL2_INV = 1 << 14
    GL2_WB = 1 << 15


_ACQUIRE_MEM_FLAGS = (
    _AcquireCacheFlags.GLM_WB
    | _AcquireCacheFlags.GLM_INV
    | _AcquireCacheFlags.GLK_WB
    | _AcquireCacheFlags.GLK_INV
    | _AcquireCacheFlags.GLV_INV
    | _AcquireCacheFlags.GL1_INV
)
_FULL_ACQUIRE_MEM_FLAGS = (
    _ACQUIRE_MEM_FLAGS
    | _AcquireCacheFlags.GLI_INV
    | _AcquireCacheFlags.GL2_INV
    | _AcquireCacheFlags.GL2_WB
)

_WAIT_REG_MEM_FUNCTION_EQ = 3
_WAIT_REG_MEM_FUNCTION_GEQ = 5
_WAIT_REG_MEM_MEM_SPACE = 1 << 4
_WAIT_REG_MEM_WRITE_WAIT = 1 << 6
_WAIT_REG_MEM_POLL_INTERVAL = 4
_INDIRECT_BUFFER_VALID = 1 << 23
_INDIRECT_BUFFER_MAX_DWORDS = (1 << 20) - 1
_CS_PARTIAL_FLUSH_EVENT = 7
_PARTIAL_FLUSH_EVENT_INDEX = 4

_CACHE_FLUSH_AND_INV_TS_EVENT = 20
_END_OF_PIPE_EVENT_INDEX = 5


class _ReleaseCacheFlags(IntFlag):
    GLM_WB = 1 << 12
    GLM_INV = 1 << 13
    GLV_INV = 1 << 14
    GL1_INV = 1 << 15
    GL2_INV = 1 << 20
    GL2_WB = 1 << 21
    SEQ = 1 << 22


_RELEASE_CACHE_FLAGS = (
    _ReleaseCacheFlags.GLM_WB
    | _ReleaseCacheFlags.GLM_INV
    | _ReleaseCacheFlags.GLV_INV
    | _ReleaseCacheFlags.GL1_INV
    | _ReleaseCacheFlags.GL2_INV
    | _ReleaseCacheFlags.GL2_WB
    | _ReleaseCacheFlags.SEQ
)
_RELEASE_SEND_32_BIT_LOW = 1 << 29
_RELEASE_SEND_GPU_CLOCK_COUNTER = 3 << 29
_RELEASE_INTERRUPT_AFTER_WRITE_CONFIRM = 2 << 24


def _require_u32(name: str, value: int) -> None:
    if not 0 <= value < _U32_LIMIT:
        msg = f"{name} must be an unsigned 32-bit value, got {value}"
        raise ValueError(msg)


def _require_va(name: str, value: int, alignment: int, *, nonzero: bool = False) -> None:
    if not 0 <= value < _VA_LIMIT or (nonzero and value == 0):
        interval = "(0x0, 0x1000000000000)" if nonzero else "[0x0, 0x1000000000000)"
        msg = f"{name} must be in {interval}, got 0x{value:X}"
        raise ValueError(msg)
    if value % alignment:
        msg = f"{name} 0x{value:X} must be aligned to {alignment} bytes"
        raise ValueError(msg)


_DISPATCH_DIMS = 3


def _validate_dimensions(spec: "DispatchSpec") -> None:
    if len(spec.local_size) != _DISPATCH_DIMS or len(spec.global_size) != _DISPATCH_DIMS:
        msg = "local_size and global_size must each contain exactly three dimensions"
        raise ValueError(msg)
    if any(size <= 0 or size > _MAX_LOCAL_THREADS for size in spec.local_size):
        msg = f"local_size dimensions must be in [1, 1024], got {spec.local_size}"
        raise ValueError(msg)
    local_threads = spec.local_size[0] * spec.local_size[1] * spec.local_size[2]
    if local_threads > _MAX_LOCAL_THREADS:
        msg = f"local_size contains {local_threads} threads; the maximum is 1024"
        raise ValueError(msg)
    wave_size = _WAVE32_SIZE if spec.wave32 else _WAVE64_SIZE
    if local_threads % wave_size:
        msg = f"local_size contains {local_threads} threads; expected a multiple of {wave_size}"
        raise ValueError(msg)
    for axis, (global_threads, local_threads) in enumerate(
        zip(spec.global_size, spec.local_size, strict=True)
    ):
        if global_threads <= 0:
            msg = f"global_size[{axis}] must be positive, got {global_threads}"
            raise ValueError(msg)
        if global_threads % local_threads:
            msg = (
                f"global_size[{axis}]={global_threads} must be divisible by "
                f"local_size[{axis}]={local_threads}"
            )
            raise ValueError(msg)
        _require_u32(f"workgroup count for axis {axis}", global_threads // local_threads)


@dataclass(frozen=True, slots=True)
class DispatchSpec:
    program_base: int
    entry_point: int
    kernarg_address: int
    completion_address: int
    rsrc1: int
    rsrc2: int
    rsrc3: int
    global_size: tuple[int, int, int]
    local_size: tuple[int, int, int]
    wave32: bool
    completion_value: int = 1

    def __post_init__(self) -> None:
        _require_va("program_base", self.program_base, _PROGRAM_ALIGNMENT)
        if self.entry_point < 0 or self.entry_point % _ENTRY_ALIGNMENT:
            msg = f"entry_point must be non-negative and 4-byte aligned, got {self.entry_point}"
            raise ValueError(msg)
        _require_va("program address", self.program_address, _PROGRAM_ALIGNMENT)
        _require_va("kernarg_address", self.kernarg_address, _KERNARG_ALIGNMENT, nonzero=True)
        _require_va(
            "completion_address",
            self.completion_address,
            _COMPLETION_ALIGNMENT,
            nonzero=True,
        )
        _require_u32("rsrc1", self.rsrc1)
        _require_u32("rsrc2", self.rsrc2)
        _require_u32("rsrc3", self.rsrc3)
        _require_u32("completion_value", self.completion_value)
        _validate_dimensions(self)

    @property
    def program_address(self) -> int:
        return self.program_base + self.entry_point

    @property
    def workgroup_counts(self) -> tuple[int, int, int]:
        return (
            self.global_size[0] // self.local_size[0],
            self.global_size[1] // self.local_size[1],
            self.global_size[2] // self.local_size[2],
        )


@dataclass(frozen=True, slots=True)
class RingWrite:
    offset: int
    words: U32Tuple


@dataclass(frozen=True, slots=True)
class SubmissionPlan:
    ring_writes: tuple[RingWrite, ...]
    wptr: int
    doorbell_value: int


def _packet3(opcode: int, values: U32Tuple) -> U32Tuple:
    for value in values:
        _require_u32("PM4 packet value", value)
    return ((_PACKET_TYPE3 | (opcode << 8) | ((len(values) - 1) << 16)), *values)


def _set_sh_reg(register: int, values: U32Tuple) -> U32Tuple:
    return _packet3(_PACKET3_SET_SH_REG, (register, *values))


def _u64_words(value: int) -> tuple[int, int]:
    return value & 0xFFFFFFFF, value >> 32


def encode_acquire_mem() -> U32Tuple:
    return _packet3(
        _PACKET3_ACQUIRE_MEM,
        (0, 0xFFFFFFFF, 0xFF, 0, 0, 0, _ACQUIRE_MEM_FLAGS),
    )


def encode_light_acquire_mem() -> U32Tuple:
    return encode_acquire_mem()


def encode_full_acquire_mem() -> U32Tuple:
    return _packet3(
        _PACKET3_ACQUIRE_MEM,
        (0, 0xFFFFFFFF, 0xFF, 0, 0, 0, _FULL_ACQUIRE_MEM_FLAGS),
    )


def encode_wait_reg_mem_register(
    write_register: int, done_register: int, value: int, mask: int
) -> U32Tuple:
    for name, word in (
        ("write_register", write_register),
        ("done_register", done_register),
        ("value", value),
        ("mask", mask),
    ):
        _require_u32(name, word)
    return _packet3(
        _PACKET3_WAIT_REG_MEM,
        (
            _WAIT_REG_MEM_WRITE_WAIT | _WAIT_REG_MEM_FUNCTION_EQ,
            write_register,
            done_register,
            value,
            mask,
            _WAIT_REG_MEM_POLL_INTERVAL,
        ),
    )


def encode_wait_reg_mem_memory(address: int, value: int, mask: int = 0xFFFFFFFF) -> U32Tuple:
    _require_va("address", address, _COMPLETION_ALIGNMENT, nonzero=True)
    _require_u32("value", value)
    _require_u32("mask", mask)
    return _packet3(
        _PACKET3_WAIT_REG_MEM,
        (
            _WAIT_REG_MEM_MEM_SPACE | _WAIT_REG_MEM_FUNCTION_GEQ,
            *_u64_words(address),
            value,
            mask,
            _WAIT_REG_MEM_POLL_INTERVAL,
        ),
    )


def encode_indirect_buffer(address: int, dword_count: int) -> U32Tuple:
    _require_va("address", address, _ENTRY_ALIGNMENT, nonzero=True)
    if not 0 < dword_count <= _INDIRECT_BUFFER_MAX_DWORDS:
        msg = f"dword_count must be in 1..{_INDIRECT_BUFFER_MAX_DWORDS}, got {dword_count}"
        raise ValueError(msg)
    return _packet3(
        _PACKET3_INDIRECT_BUFFER,
        (*_u64_words(address), dword_count | _INDIRECT_BUFFER_VALID),
    )


def encode_cs_partial_flush() -> U32Tuple:
    return _packet3(
        _PACKET3_EVENT_WRITE,
        (_CS_PARTIAL_FLUSH_EVENT | (_PARTIAL_FLUSH_EVENT_INDEX << 8),),
    )


def encode_program_state(spec: DispatchSpec) -> U32Tuple:
    program_words = _u64_words(spec.program_address >> 8)
    return (
        *_set_sh_reg(_COMPUTE_PGM_LO, program_words),
        *_set_sh_reg(_COMPUTE_PGM_RSRC1, (spec.rsrc1, spec.rsrc2)),
        *_set_sh_reg(_COMPUTE_PGM_RSRC3, (spec.rsrc3,)),
        *_set_sh_reg(_COMPUTE_RESTART_X, (0, 0, 0)),
        *_set_sh_reg(_COMPUTE_USER_DATA_0, _u64_words(spec.kernarg_address)),
        *_set_sh_reg(_COMPUTE_RESOURCE_LIMITS, (0,)),
    )


def encode_thread_dimensions(spec: DispatchSpec) -> U32Tuple:
    return _set_sh_reg(
        _COMPUTE_START_X,
        (0, 0, 0, *spec.local_size, 0, 0),
    )


def encode_dispatch_direct(spec: DispatchSpec) -> U32Tuple:
    initiator = _COMPUTE_SHADER_EN | _FORCE_START_AT_000
    if spec.wave32:
        initiator |= _CS_W32_EN
    return _packet3(
        _PACKET3_DISPATCH_DIRECT,
        (*spec.workgroup_counts, initiator),
    )


def _encode_release_mem(completion_address: int, completion_value: int) -> U32Tuple:
    event_and_cache = (
        _CACHE_FLUSH_AND_INV_TS_EVENT | (_END_OF_PIPE_EVENT_INDEX << 8) | _RELEASE_CACHE_FLAGS
    )
    data_and_interrupt = _RELEASE_SEND_32_BIT_LOW | _RELEASE_INTERRUPT_AFTER_WRITE_CONFIRM
    return _packet3(
        _PACKET3_RELEASE_MEM,
        (
            event_and_cache,
            data_and_interrupt,
            *_u64_words(completion_address),
            completion_value,
            0,
            0,
        ),
    )


def encode_release_mem(spec: DispatchSpec) -> U32Tuple:
    return _encode_release_mem(spec.completion_address, spec.completion_value)


def encode_gpu_timestamp(address: int) -> U32Tuple:
    _require_va("timestamp_address", address, _TIMESTAMP_ALIGNMENT, nonzero=True)
    event = _CACHE_FLUSH_AND_INV_TS_EVENT | (_END_OF_PIPE_EVENT_INDEX << 8)
    return _packet3(
        _PACKET3_RELEASE_MEM,
        (event, _RELEASE_SEND_GPU_CLOCK_COUNTER, *_u64_words(address), 0, 0, 0),
    )


def encode_nop(*, completion_address: int, completion_value: int = 1) -> U32Tuple:
    _require_va("completion_address", completion_address, _COMPLETION_ALIGNMENT, nonzero=True)
    _require_u32("completion_value", completion_value)
    return (
        *_packet3(_PACKET3_NOP, (0,)),
        *_encode_release_mem(completion_address, completion_value),
    )


def encode_dispatch_body(spec: DispatchSpec) -> U32Tuple:
    return (
        *encode_program_state(spec),
        *encode_thread_dimensions(spec),
        *encode_dispatch_direct(spec),
    )


def encode_dispatch(spec: DispatchSpec) -> U32Tuple:
    return (
        *encode_acquire_mem(),
        *encode_dispatch_body(spec),
        *encode_release_mem(spec),
    )


def encode_timed_dispatch(spec: DispatchSpec, *, start_address: int, end_address: int) -> U32Tuple:
    return (
        *encode_acquire_mem(),
        *encode_program_state(spec),
        *encode_thread_dimensions(spec),
        *encode_gpu_timestamp(start_address),
        *encode_dispatch_direct(spec),
        *encode_gpu_timestamp(end_address),
        *encode_release_mem(spec),
    )


def write_ring(commands: "Iterable[int]", *, ring_dwords: int, wptr: int) -> SubmissionPlan:
    if ring_dwords <= 0:
        msg = f"ring_dwords must be positive, got {ring_dwords}"
        raise ValueError(msg)
    if not 0 <= wptr < _U64_LIMIT:
        msg = f"wptr must be an unsigned 64-bit dword position, got {wptr}"
        raise ValueError(msg)
    words = tuple(commands)
    for word in words:
        _require_u32("ring command word", word)
    if len(words) > ring_dwords:
        msg = f"command stream has {len(words)} dwords; ring capacity is {ring_dwords}"
        raise ValueError(msg)
    next_wptr = wptr + len(words)
    if next_wptr >= _U64_LIMIT:
        msg = "cumulative ring write pointer would overflow 64 bits"
        raise ValueError(msg)

    offset = wptr % ring_dwords
    first_count = min(len(words), ring_dwords - offset)
    ring_writes = []
    if first_count:
        ring_writes.append(RingWrite(offset, words[:first_count]))
    if first_count < len(words):
        ring_writes.append(RingWrite(0, words[first_count:]))
    return SubmissionPlan(tuple(ring_writes), next_wptr, next_wptr)
