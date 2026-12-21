import struct
from dataclasses import dataclass

MQD_SIZE = 1 << 12
DOORBELL_DWORD_OFFSET = 6
DOORBELL_BAR2_BYTE_OFFSET = 24

_MQD_REGISTER_WINDOW_OFFSET = 0x200
_CP_MQD_BASE_ADDR_OFFSET = 0x1FA9
_GRBM_GFX_CNTL_OFFSET = 0x900
_GRBM_ME1_PIPE0_QUEUE0_VMID0 = 1 << 2
_ADDRESS_LIMIT = 1 << 48
_DWORD_MASK = (1 << 32) - 1
_MQD_ALIGNMENT = MQD_SIZE
_RING_AND_EOP_ALIGNMENT = 1 << 8
_POINTER_ALIGNMENT = 8
_QUEUE_SIZE_FIELD_MAX = 0x3F

_THREAD_MASK_OFFSETS = (92, 96, 104, 108, 176, 180, 184, 188)
_ZERO_POINTER_OFFSETS = (552, 592, 672, 676, 680, 720, 728, 732)

_CP_WINDOW_REGISTER_NAMES = (
    "CP_MQD_BASE_ADDR",
    "CP_MQD_BASE_ADDR_HI",
    "CP_HQD_ACTIVE",
    "CP_HQD_VMID",
    "CP_HQD_PERSISTENT_STATE",
    "CP_HQD_PIPE_PRIORITY",
    "CP_HQD_QUEUE_PRIORITY",
    "CP_HQD_QUANTUM",
    "CP_HQD_PQ_BASE",
    "CP_HQD_PQ_BASE_HI",
    "CP_HQD_PQ_RPTR",
    "CP_HQD_PQ_RPTR_REPORT_ADDR",
    "CP_HQD_PQ_RPTR_REPORT_ADDR_HI",
    "CP_HQD_PQ_WPTR_POLL_ADDR",
    "CP_HQD_PQ_WPTR_POLL_ADDR_HI",
    "CP_HQD_PQ_DOORBELL_CONTROL",
    "RESERVED_144",
    "CP_HQD_PQ_CONTROL",
    "CP_HQD_IB_BASE_ADDR",
    "CP_HQD_IB_BASE_ADDR_HI",
    "CP_HQD_IB_RPTR",
    "CP_HQD_IB_CONTROL",
    "CP_HQD_IQ_TIMER",
    "CP_HQD_IQ_RPTR",
    "CP_HQD_DEQUEUE_REQUEST",
    "CP_HQD_DMA_OFFLOAD",
    "CP_HQD_SEMA_CMD",
    "CP_HQD_MSG_TYPE",
    "CP_HQD_ATOMIC0_PREOP_LO",
    "CP_HQD_ATOMIC0_PREOP_HI",
    "CP_HQD_ATOMIC1_PREOP_LO",
    "CP_HQD_ATOMIC1_PREOP_HI",
    "CP_HQD_HQ_STATUS0",
    "CP_HQD_HQ_CONTROL0",
    "CP_MQD_CONTROL",
    "CP_HQD_HQ_STATUS1",
    "CP_HQD_HQ_CONTROL1",
    "CP_HQD_EOP_BASE_ADDR",
    "CP_HQD_EOP_BASE_ADDR_HI",
    "CP_HQD_EOP_CONTROL",
    "CP_HQD_EOP_RPTR",
    "CP_HQD_EOP_WPTR",
    "CP_HQD_EOP_EVENTS",
    "CP_HQD_CTX_SAVE_BASE_ADDR_LO",
    "CP_HQD_CTX_SAVE_BASE_ADDR_HI",
    "CP_HQD_CTX_SAVE_CONTROL",
    "CP_HQD_CNTL_STACK_OFFSET",
    "CP_HQD_CNTL_STACK_SIZE",
    "CP_HQD_WG_STATE_OFFSET",
    "CP_HQD_CTX_SAVE_SIZE",
    "RESERVED_178",
    "CP_HQD_ERROR",
    "CP_HQD_EOP_WPTR_MEM",
    "CP_HQD_AQL_CONTROL",
    "CP_HQD_PQ_WPTR_LO",
    "CP_HQD_PQ_WPTR_HI",
)


@dataclass(frozen=True, slots=True)
class QueueAddresses:
    mqd_mc_address: int
    ring_virtual_address: int
    rptr_virtual_address: int
    wptr_virtual_address: int
    eop_virtual_address: int


@dataclass(frozen=True, slots=True)
class RegisterWrite:
    name: str
    offset: int
    value: int
    base_index: int = 0


@dataclass(frozen=True, slots=True)
class HdpFlush:
    pass


@dataclass(frozen=True, slots=True)
class MqdPlan:
    mqd: bytes
    operations: tuple[RegisterWrite | HdpFlush, ...]
    doorbell_dword_offset: int = DOORBELL_DWORD_OFFSET
    doorbell_bar2_byte_offset: int = DOORBELL_BAR2_BYTE_OFFSET

    @property
    def register_writes(self) -> tuple[RegisterWrite, ...]:
        return tuple(
            operation for operation in self.operations if isinstance(operation, RegisterWrite)
        )


def _validate_address(name: str, value: int, alignment: int) -> None:
    if value < 0 or value >= _ADDRESS_LIMIT:
        msg = f"{name} 0x{value:X} is outside the 48-bit address space"
        raise ValueError(msg)
    if value % alignment:
        msg = f"{name} 0x{value:X} is not aligned to 0x{alignment:X}"
        raise ValueError(msg)


def _queue_size_encoding(name: str, size: int, *, bias: int = 0) -> int:
    if size <= 0 or size & (size - 1):
        msg = f"{name} must be a positive power of two, got {size}"
        raise ValueError(msg)
    base_encoded = size.bit_length() - 4
    encoded = base_encoded + bias
    if base_encoded < 0 or encoded > _QUEUE_SIZE_FIELD_MAX:
        msg = f"{name} {size} cannot be represented by the gfx1200 size field"
        raise ValueError(msg)
    return encoded


def _split_address(address: int) -> tuple[int, int]:
    return address & _DWORD_MASK, (address >> 32) & _DWORD_MASK


def _store_u64(mqd: bytearray, offset: int, value: int) -> None:
    low, high = _split_address(value)
    struct.pack_into("<II", mqd, offset, low, high)


def _build_mqd(addresses: QueueAddresses, ring_size_encoding: int, eop_size_encoding: int) -> bytes:
    mqd = bytearray(MQD_SIZE)
    struct.pack_into("<I", mqd, 0, 0xC0310800)
    for offset in _THREAD_MASK_OFFSETS:
        struct.pack_into("<I", mqd, offset, _DWORD_MASK)

    _store_u64(mqd, 512, addresses.mqd_mc_address)
    struct.pack_into("<I", mqd, 528, 1 | (0x55 << 8))
    struct.pack_into("<I", mqd, 532, 0x2)
    struct.pack_into("<I", mqd, 536, 0xF)
    struct.pack_into("<I", mqd, 540, 0x111)
    _store_u64(mqd, 544, addresses.ring_virtual_address >> 8)
    _store_u64(mqd, 556, addresses.rptr_virtual_address)
    _store_u64(mqd, 564, addresses.wptr_virtual_address)
    # A working TinyGrad non-AQL gfx1200 dump sets both high doorbell control bits.
    struct.pack_into("<I", mqd, 572, 0xC0000000 | (DOORBELL_DWORD_OFFSET << 2))
    # The dump encodes a 4 KiB ring as 0x11; retain logarithmic steps and its default bits.
    struct.pack_into("<I", mqd, 580, 0x10008500 | ring_size_encoding)
    struct.pack_into("<I", mqd, 596, 3 << 20)
    # Working-dump HQ status includes the 0x60004040 non-AQL defaults.
    struct.pack_into("<I", mqd, 640, 0x60004040)
    # The same dump retains priv_state=1 in CP_MQD_CONTROL.
    struct.pack_into("<I", mqd, 648, 1 << 8)
    _store_u64(mqd, 660, addresses.eop_virtual_address >> 8)
    struct.pack_into("<I", mqd, 668, eop_size_encoding)

    for offset in _ZERO_POINTER_OFFSETS:
        struct.pack_into("<I", mqd, offset, 0)
    return bytes(mqd)


def plan_mqd(addresses: QueueAddresses, *, ring_size: int, eop_size: int) -> MqdPlan:
    _validate_address("MQD MC address", addresses.mqd_mc_address, _MQD_ALIGNMENT)
    _validate_address(
        "Ring virtual address", addresses.ring_virtual_address, _RING_AND_EOP_ALIGNMENT
    )
    _validate_address(
        "Read-pointer virtual address", addresses.rptr_virtual_address, _POINTER_ALIGNMENT
    )
    _validate_address(
        "Write-pointer virtual address", addresses.wptr_virtual_address, _POINTER_ALIGNMENT
    )
    _validate_address("EOP virtual address", addresses.eop_virtual_address, _RING_AND_EOP_ALIGNMENT)
    ring_size_encoding = _queue_size_encoding("Ring size", ring_size, bias=8)
    eop_size_encoding = _queue_size_encoding("EOP size", eop_size)

    mqd = _build_mqd(addresses, ring_size_encoding, eop_size_encoding)
    operations: list[RegisterWrite | HdpFlush] = [
        RegisterWrite(
            "GRBM_GFX_CNTL",
            _GRBM_GFX_CNTL_OFFSET,
            _GRBM_ME1_PIPE0_QUEUE0_VMID0,
            base_index=1,
        )
    ]
    operations.extend(
        RegisterWrite(
            name,
            _CP_MQD_BASE_ADDR_OFFSET + index,
            struct.unpack_from("<I", mqd, _MQD_REGISTER_WINDOW_OFFSET + index * 4)[0],
        )
        for index, name in enumerate(_CP_WINDOW_REGISTER_NAMES)
    )
    operations.extend(
        (
            RegisterWrite("CP_HQD_ACTIVE", 0x1FAB, 1),
            HdpFlush(),
            RegisterWrite("GRBM_GFX_CNTL", _GRBM_GFX_CNTL_OFFSET, 0, base_index=1),
        )
    )
    return MqdPlan(mqd=mqd, operations=tuple(operations))
