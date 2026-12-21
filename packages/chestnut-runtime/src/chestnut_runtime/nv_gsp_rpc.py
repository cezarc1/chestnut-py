"""Messages to and from the GSP firmware: framing, the status queue, and the boot's requests.

A message occupies one or more 4 KB entries of a queue. Each starts with a queue element (a
checksum, a sequence number and the entry count), then an RPC header (signature, length,
function, result), then the payload. The checksum is the XOR of the element and message as
64-bit words, folded to 32 bits.
"""

import struct
from dataclasses import dataclass
from enum import IntEnum
from typing import Final

from chestnut_pci.errors import ChestnutError
from chestnut_runtime.nv_gsp_structs import QUEUE_MESSAGE_BYTES, QueueTxHeader

ELEMENT_BYTES: Final = 48
RPC_HEADER_BYTES: Final = 32
RPC_SIGNATURE: Final = 0x43505256  # "VRPC"
RPC_HEADER_VERSION: Final = 3 << 24
RPC_RESULT_PENDING: Final = 0xFFFFFFFF
MAX_ELEMENTS_PER_RECORD: Final = 16
MAX_RECORD_PAYLOAD: Final = (
    QUEUE_MESSAGE_BYTES * MAX_ELEMENTS_PER_RECORD - ELEMENT_BYTES - RPC_HEADER_BYTES
)
PRIV_ROOT_CLIENT: Final = 0xC1E00004
FIRST_OBJECT_HANDLE: Final = 0xCF000000
NV01_ROOT: Final = 0x0
NV01_DEVICE_0: Final = 0x80
NV20_SUBDEVICE_0: Final = 0x2080
ROOT_ALLOC_PARAMS_BYTES: Final = 120
DEVICE_ALLOC_PARAMS_BYTES: Final = 56
SUBDEVICE_ALLOC_PARAMS_BYTES: Final = 4
INIT_USER_SHARED_DATA: Final = 0x20800AFE
USER_SHARED_DATA_SET_DATA_POLL: Final = 0x20800AFF
POLL_ALL_SECTIONS: Final = 0x3F
_ELEMENT = struct.Struct("<16s16sIIII")
_ELEMENT_COUNT_AT = 40
_RPC_HEADER = struct.Struct("<8I")
_RM_ALLOC = struct.Struct("<IIIIIII4x")
_RM_CONTROL = struct.Struct("<IIIIII")
_DEVICE_ALLOC = struct.Struct("<II")
_SET_DATA_POLL = struct.Struct("<QI4x")
_HALF = 32
_LOW32 = 0xFFFFFFFF
_WORD = 8


class GspFunction(IntEnum):
    CONTINUATION_RECORD = 71
    GSP_SET_SYSTEM_INFO = 72
    SET_REGISTRY = 73
    GSP_RM_CONTROL = 76
    GSP_RM_ALLOC = 103
    GSP_INIT_DONE = 4097
    GSP_RUN_CPU_SEQUENCER = 4098
    MMU_FAULT_QUEUED = 4101
    OS_ERROR_LOG = 4102
    UCODE_LIBOS_PRINT = 4108


class GspMessageError(ChestnutError):
    """A message is malformed, or the firmware reported that a request failed."""


def checksum(data: bytes) -> int:
    """XOR of ``data`` as little-endian 64-bit words (zero-padded), high half XOR low half."""
    padded = data + bytes(-len(data) % _WORD)
    total = 0
    for (word,) in struct.iter_unpack("<Q", padded):
        total ^= int(word)
    return (total >> _HALF) ^ (total & _LOW32)


def frame_record(function: int, payload: bytes, *, sequence: int) -> bytes:
    """One record as it goes in the queue, padded to whole entries."""
    if len(payload) > MAX_RECORD_PAYLOAD:
        msg = f"a record holds at most {MAX_RECORD_PAYLOAD} payload bytes, got {len(payload)}"
        raise GspMessageError(msg)
    message = _RPC_HEADER.pack(
        RPC_HEADER_VERSION,
        RPC_SIGNATURE,
        len(payload) + RPC_HEADER_BYTES,
        function,
        RPC_RESULT_PENDING,
        RPC_RESULT_PENDING,
        0,
        0,
    ) + bytes(payload)
    elements = -(-(len(message) + ELEMENT_BYTES) // QUEUE_MESSAGE_BYTES)
    unsummed = _ELEMENT.pack(bytes(16), bytes(16), 0, sequence, elements, 0)
    element = _ELEMENT.pack(
        bytes(16), bytes(16), checksum(unsummed + message), sequence, elements, 0
    )
    return (element + message).ljust(elements * QUEUE_MESSAGE_BYTES, b"\x00")


def frame_rpc(function: int, payload: bytes, *, first_sequence: int) -> tuple[bytes, ...]:
    """Split a request into records: the first carries ``function``, the rest continue it."""
    records = [frame_record(function, payload[:MAX_RECORD_PAYLOAD], sequence=first_sequence)]
    for index, start in enumerate(range(MAX_RECORD_PAYLOAD, len(payload), MAX_RECORD_PAYLOAD), 1):
        records.append(
            frame_record(
                GspFunction.CONTINUATION_RECORD,
                payload[start : start + MAX_RECORD_PAYLOAD],
                sequence=first_sequence + index,
            )
        )
    return tuple(records)


@dataclass(frozen=True, slots=True)
class QueueWrite:
    """Bytes for the queue's entry area at ``offset`` (from the first entry)."""

    offset: int
    data: bytes


def place_record(
    record: bytes, *, write_ptr: int, msg_count: int
) -> tuple[tuple[QueueWrite, ...], int]:
    """Where a record goes in a queue of ``msg_count`` entries, wrapping; and the next pointer."""
    entries = len(record) // QUEUE_MESSAGE_BYTES
    if len(record) % QUEUE_MESSAGE_BYTES or not 0 < entries < msg_count:
        msg = f"a record of {len(record)} bytes does not fit a queue of {msg_count} entries"
        raise GspMessageError(msg)
    if not 0 <= write_ptr < msg_count:
        msg = f"write pointer {write_ptr} is outside a queue of {msg_count} entries"
        raise GspMessageError(msg)
    first = min(entries, msg_count - write_ptr) * QUEUE_MESSAGE_BYTES
    writes = [QueueWrite(write_ptr * QUEUE_MESSAGE_BYTES, record[:first])]
    if first < len(record):
        writes.append(QueueWrite(0, record[first:]))
    return tuple(writes), (write_ptr + entries) % msg_count


@dataclass(frozen=True, slots=True)
class GspMessage:
    """One message the firmware wrote. ``length`` is the RPC header's, which counts the header."""

    function: int
    length: int
    result: int
    sequence: int
    elements: int
    payload: bytes

    @property
    def name(self) -> str:
        try:
            return GspFunction(self.function).name
        except ValueError:
            return f"0x{self.function:X}"


@dataclass(frozen=True, slots=True)
class StatusQueueRead:
    messages: tuple[GspMessage, ...]
    read_ptr: int


def _entries(entry_area: bytes, start: int, count: int, msg_count: int) -> bytes:
    out = bytearray()
    for index in range(count):
        at = (start + index) % msg_count * QUEUE_MESSAGE_BYTES
        out += entry_area[at : at + QUEUE_MESSAGE_BYTES]
    return bytes(out)


def decode_message(entries: bytes) -> GspMessage:
    """Decode one message from its entries (already unwrapped), checking its checksum."""
    if len(entries) < ELEMENT_BYTES + RPC_HEADER_BYTES:
        msg = f"a message needs {ELEMENT_BYTES + RPC_HEADER_BYTES} bytes, got {len(entries)}"
        raise GspMessageError(msg)
    _auth, _aad, summed, sequence, elements, _pad = _ELEMENT.unpack_from(entries)
    _version, signature, length, function, result, _private, _seq, _u = _RPC_HEADER.unpack_from(
        entries, ELEMENT_BYTES
    )
    if signature != RPC_SIGNATURE:
        msg = f"message signature 0x{signature:08X} is not 0x{RPC_SIGNATURE:08X}"
        raise GspMessageError(msg)
    end = ELEMENT_BYTES + length
    if length < RPC_HEADER_BYTES or end > elements * QUEUE_MESSAGE_BYTES or end > len(entries):
        msg = f"message length {length} does not fit its {elements} entries"
        raise GspMessageError(msg)
    unsummed = _ELEMENT.pack(bytes(16), bytes(16), 0, sequence, elements, 0)
    expected = checksum(unsummed + entries[ELEMENT_BYTES:end])
    if summed != expected:
        msg = f"message checksum 0x{summed:08X} differs from 0x{expected:08X} (sequence {sequence})"
        raise GspMessageError(msg)
    return GspMessage(
        function=function,
        length=length,
        result=result,
        sequence=sequence,
        elements=elements,
        payload=entries[ELEMENT_BYTES + RPC_HEADER_BYTES : end],
    )


def _status_area(queue: bytes) -> tuple[QueueTxHeader, bytes]:
    header = QueueTxHeader.decode(queue)
    if header.entry_offset + header.msg_count * header.msg_size > len(queue):
        msg = f"the status queue's header describes more than the {len(queue)} bytes read"
        raise GspMessageError(msg)
    if header.msg_size != QUEUE_MESSAGE_BYTES or not 0 <= header.write_ptr < header.msg_count:
        msg = f"the status queue's header is not usable: {header}"
        raise GspMessageError(msg)
    area = queue[header.entry_offset : header.entry_offset + header.msg_count * header.msg_size]
    return header, area


def _message_at(area: bytes, pointer: int, msg_count: int) -> tuple[GspMessage, int]:
    (elements,) = struct.unpack_from("<I", area, pointer * QUEUE_MESSAGE_BYTES + _ELEMENT_COUNT_AT)
    if not 0 < elements < msg_count:
        msg = f"the message at entry {pointer} claims {elements} entries"
        raise GspMessageError(msg)
    message = decode_message(_entries(area, pointer, elements, msg_count))
    return message, (pointer + elements) % msg_count


def read_status_message(queue: bytes, read_ptr: int) -> tuple[GspMessage, int]:
    """Return the one message at ``read_ptr`` and the read pointer after it.

    ``queue`` is the whole status queue as the card left it. Raises if the queue's write
    pointer says there is no message at ``read_ptr``.
    """
    header, area = _status_area(queue)
    if read_ptr == header.write_ptr:
        msg = f"there is no message at entry {read_ptr}: the write pointer is there too"
        raise GspMessageError(msg)
    return _message_at(area, read_ptr, header.msg_count)


def read_status_queue(queue: bytes, read_ptr: int) -> StatusQueueRead:
    """Every message between ``read_ptr`` and the queue's write pointer, and the new read pointer.

    ``queue`` is the whole status queue as the card left it: its header page, then its entries.
    """
    header, area = _status_area(queue)
    messages = []
    pointer = read_ptr
    while pointer != header.write_ptr:
        message, pointer = _message_at(area, pointer, header.msg_count)
        messages.append(message)
    return StatusQueueRead(messages=tuple(messages), read_ptr=pointer)


def check_result(message: GspMessage) -> GspMessage:
    """Raise if the firmware reported failure for the request this message answers."""
    if message.result != 0:
        msg = f"the firmware answered {message.name} with result 0x{message.result:X}"
        raise GspMessageError(msg)
    return message


# Requests -------------------------------------------------------------------------------


def rm_alloc(*, client: int, parent: int, handle: int, class_id: int, params: bytes) -> bytes:
    """``rpc_gsp_rm_alloc``: make object ``handle`` of ``class_id`` under ``parent``."""
    return _RM_ALLOC.pack(client, parent, handle, class_id, 0, len(params), 0) + params


def rm_control(*, client: int, handle: int, command: int, params: bytes) -> bytes:
    """``rpc_gsp_rm_control``: run control ``command`` on object ``handle``."""
    return _RM_CONTROL.pack(client, handle, command, 0, len(params), 0) + params


def root_alloc_params() -> bytes:
    return bytes(ROOT_ALLOC_PARAMS_BYTES)


def device_alloc_params(*, client_share: int) -> bytes:
    return _DEVICE_ALLOC.pack(0, client_share).ljust(DEVICE_ALLOC_PARAMS_BYTES, b"\x00")


def subdevice_alloc_params() -> bytes:
    return bytes(SUBDEVICE_ALLOC_PARAMS_BYTES)


def init_user_shared_data_params(page_bus: int) -> bytes:
    return struct.pack("<Q", page_bus)


def set_data_poll_params(*, mask: int = POLL_ALL_SECTIONS, period_ms: int = 1000) -> bytes:
    return _SET_DATA_POLL.pack(mask, period_ms)


@dataclass(frozen=True, slots=True)
class RmReply:
    """The status the firmware put in an alloc or control reply, and the parameters after it."""

    status: int
    params: bytes


def decode_rm_alloc_reply(message: GspMessage) -> RmReply:
    if message.function != GspFunction.GSP_RM_ALLOC or len(message.payload) < _RM_ALLOC.size:
        msg = f"{message.name} ({len(message.payload)} bytes) is not an alloc reply"
        raise GspMessageError(msg)
    status = _RM_ALLOC.unpack_from(message.payload)[4]
    return RmReply(status=status, params=message.payload[_RM_ALLOC.size :])


def decode_rm_control_reply(message: GspMessage) -> RmReply:
    if message.function != GspFunction.GSP_RM_CONTROL or len(message.payload) < _RM_CONTROL.size:
        msg = f"{message.name} ({len(message.payload)} bytes) is not a control reply"
        raise GspMessageError(msg)
    status = _RM_CONTROL.unpack_from(message.payload)[3]
    return RmReply(status=status, params=message.payload[_RM_CONTROL.size :])


@dataclass(frozen=True, slots=True)
class TelemetryRequests:
    """The five requests that make the firmware publish readings into a page of the dock."""

    payloads: tuple[tuple[GspFunction, bytes], ...]
    device: int
    subdevice: int


def telemetry_requests(page_bus: int, *, poll_period_ms: int = 1000) -> TelemetryRequests:
    """Root client, device, subdevice, then hand over the page and ask for every section polled."""
    device, subdevice = FIRST_OBJECT_HANDLE + 1, FIRST_OBJECT_HANDLE + 2
    alloc = GspFunction.GSP_RM_ALLOC
    control = GspFunction.GSP_RM_CONTROL
    payloads = (
        (
            alloc,
            rm_alloc(
                client=PRIV_ROOT_CLIENT,
                parent=0,
                handle=FIRST_OBJECT_HANDLE,
                class_id=NV01_ROOT,
                params=root_alloc_params(),
            ),
        ),
        (
            alloc,
            rm_alloc(
                client=PRIV_ROOT_CLIENT,
                parent=PRIV_ROOT_CLIENT,
                handle=device,
                class_id=NV01_DEVICE_0,
                params=device_alloc_params(client_share=PRIV_ROOT_CLIENT),
            ),
        ),
        (
            alloc,
            rm_alloc(
                client=PRIV_ROOT_CLIENT,
                parent=device,
                handle=subdevice,
                class_id=NV20_SUBDEVICE_0,
                params=subdevice_alloc_params(),
            ),
        ),
        (
            control,
            rm_control(
                client=PRIV_ROOT_CLIENT,
                handle=subdevice,
                command=INIT_USER_SHARED_DATA,
                params=init_user_shared_data_params(page_bus),
            ),
        ),
        (
            control,
            rm_control(
                client=PRIV_ROOT_CLIENT,
                handle=subdevice,
                command=USER_SHARED_DATA_SET_DATA_POLL,
                params=set_data_poll_params(period_ms=poll_period_ms),
            ),
        ),
    )
    return TelemetryRequests(payloads=payloads, device=device, subdevice=subdevice)
