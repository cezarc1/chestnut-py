import struct

import pytest

from chestnut_runtime.nv_gsp_rpc import (
    ELEMENT_BYTES,
    FIRST_OBJECT_HANDLE,
    INIT_USER_SHARED_DATA,
    MAX_RECORD_PAYLOAD,
    PRIV_ROOT_CLIENT,
    RPC_SIGNATURE,
    USER_SHARED_DATA_SET_DATA_POLL,
    GspFunction,
    GspMessage,
    GspMessageError,
    check_result,
    checksum,
    decode_message,
    decode_rm_alloc_reply,
    decode_rm_control_reply,
    frame_record,
    frame_rpc,
    place_record,
    read_status_message,
    read_status_queue,
    rm_alloc,
    rm_control,
    telemetry_requests,
)
from chestnut_runtime.nv_gsp_structs import QueueTxHeader

MSG = 0x1000


def test_the_checksum_folds_the_xor_of_64_bit_words() -> None:
    assert checksum(struct.pack("<QQ", 0x1111_2222_3333_4444, 0x0000_0001_0000_0002)) == (
        (0x1111_2222 ^ 0x1) ^ (0x3333_4444 ^ 0x2)
    )
    assert checksum(b"\x01") == 1  # padded with zeros to a word


def test_a_record_is_element_header_and_payload_padded_to_entries() -> None:
    record = frame_record(GspFunction.SET_REGISTRY, b"abc", sequence=5)
    assert len(record) == MSG
    _auth, _aad, summed, sequence, elements, _ = struct.unpack_from("<16s16sIIII", record)
    assert (sequence, elements) == (5, 1)
    header = struct.unpack_from("<8I", record, ELEMENT_BYTES)
    assert header == (3 << 24, RPC_SIGNATURE, 35, 73, 0xFFFFFFFF, 0xFFFFFFFF, 0, 0)
    assert record[80:83] == b"abc"
    assert not any(record[83:])
    unsummed = record[:32] + b"\x00" * 4 + record[36:ELEMENT_BYTES] + record[ELEMENT_BYTES:83]
    assert summed == checksum(unsummed)


def test_a_record_spans_as_many_entries_as_it_needs() -> None:
    assert len(frame_record(1, bytes(MSG - 80), sequence=0)) == MSG
    assert len(frame_record(1, bytes(MSG - 79), sequence=0)) == 2 * MSG
    with pytest.raises(GspMessageError, match="at most"):
        frame_record(1, bytes(MAX_RECORD_PAYLOAD + 1), sequence=0)


def test_a_long_request_continues_in_continuation_records() -> None:
    payload = bytes(range(256)) * ((2 * MAX_RECORD_PAYLOAD + 10) // 256 + 1)
    payload = payload[: 2 * MAX_RECORD_PAYLOAD + 10]
    records = frame_rpc(GspFunction.GSP_RM_CONTROL, payload, first_sequence=7)
    decoded = [decode_message(record) for record in records]
    assert [m.function for m in decoded] == [76, 71, 71]
    assert [m.sequence for m in decoded] == [7, 8, 9]
    assert b"".join(m.payload for m in decoded) == payload


def test_placing_a_record_wraps_at_the_end_of_the_queue() -> None:
    record = frame_record(1, bytes(2 * MSG - 100), sequence=0)
    writes, pointer = place_record(record, write_ptr=16, msg_count=17)
    assert [(w.offset, len(w.data)) for w in writes] == [(16 * MSG, MSG), (0, MSG)]
    assert pointer == 1
    writes, pointer = place_record(record, write_ptr=3, msg_count=17)
    assert [(w.offset, len(w.data)) for w in writes] == [(3 * MSG, 2 * MSG)]
    assert pointer == 5
    with pytest.raises(GspMessageError, match="outside"):
        place_record(record, write_ptr=17, msg_count=17)
    with pytest.raises(GspMessageError, match="does not fit"):
        place_record(b"x", write_ptr=0, msg_count=17)


def status_queue(records: list[bytes], *, start: int = 0) -> bytes:
    header = QueueTxHeader.for_queue(0x12000)
    area = bytearray(header.msg_count * MSG)
    pointer = start
    for record in records:
        writes, pointer = place_record(record, write_ptr=pointer, msg_count=header.msg_count)
        for write in writes:
            area[write.offset : write.offset + len(write.data)] = write.data
    head = (
        QueueTxHeader(header.size, MSG, header.msg_count, pointer, 1, 32, MSG)
        .encode()
        .ljust(MSG, b"\x00")
    )
    return head + bytes(area)


def test_the_status_queue_is_read_from_the_read_pointer_to_the_write_pointer_wrapping() -> None:
    records = [
        frame_record(GspFunction.UCODE_LIBOS_PRINT, b"hi", sequence=0),
        frame_record(GspFunction.GSP_RUN_CPU_SEQUENCER, bytes(range(256)) * 20, sequence=1),
        frame_record(GspFunction.GSP_INIT_DONE, b"", sequence=2),
    ]
    queue = status_queue(records, start=15)
    read = read_status_queue(queue, 15)
    assert [m.name for m in read.messages] == [
        "UCODE_LIBOS_PRINT",
        "GSP_RUN_CPU_SEQUENCER",
        "GSP_INIT_DONE",
    ]
    assert read.messages[1].payload == bytes(range(256)) * 20
    assert read.messages[1].length == 5120 + 32
    assert read.messages[1].elements == 2
    assert read.read_ptr == 2
    assert read_status_queue(queue, 2).messages == ()


def test_one_message_is_read_at_the_read_pointer_with_the_pointer_after_it() -> None:
    records = [
        frame_record(GspFunction.GSP_RUN_CPU_SEQUENCER, bytes(range(256)) * 20, sequence=0),
        frame_record(GspFunction.GSP_INIT_DONE, b"", sequence=1),
    ]
    queue = status_queue(records, start=16)
    message, pointer = read_status_message(queue, 16)
    assert (message.name, message.elements, pointer) == ("GSP_RUN_CPU_SEQUENCER", 2, 1)
    message, pointer = read_status_message(queue, pointer)
    assert (message.name, pointer) == ("GSP_INIT_DONE", 2)
    with pytest.raises(GspMessageError, match="no message at entry 2"):
        read_status_message(queue, 2)


def test_a_corrupt_message_is_refused() -> None:
    record = bytearray(frame_record(GspFunction.GSP_INIT_DONE, b"abcd", sequence=0))
    record[81] ^= 1
    with pytest.raises(GspMessageError, match="checksum"):
        decode_message(bytes(record))
    record = bytearray(frame_record(GspFunction.GSP_INIT_DONE, b"abcd", sequence=0))
    struct.pack_into("<I", record, ELEMENT_BYTES + 4, 0x1234)
    with pytest.raises(GspMessageError, match="signature"):
        decode_message(bytes(record))
    record = bytearray(frame_record(GspFunction.GSP_INIT_DONE, b"abcd", sequence=0))
    struct.pack_into("<I", record, ELEMENT_BYTES + 8, 2 * MSG)
    with pytest.raises(GspMessageError, match="does not fit"):
        decode_message(bytes(record))
    with pytest.raises(GspMessageError, match="needs"):
        decode_message(b"\x00" * 10)


def test_a_status_queue_with_an_impossible_entry_count_is_refused() -> None:
    queue = bytearray(status_queue([frame_record(1, b"", sequence=0)]))
    struct.pack_into("<I", queue, MSG + 40, 40)
    with pytest.raises(GspMessageError, match="claims 40 entries"):
        read_status_queue(bytes(queue), 0)
    with pytest.raises(GspMessageError, match="describes more"):
        read_status_queue(bytes(queue[: 2 * MSG]), 0)


def test_a_failed_request_raises() -> None:
    ok = GspMessage(76, 32, 0, 0, 1, b"")
    assert check_result(ok) is ok
    with pytest.raises(GspMessageError, match="result 0x3"):
        check_result(GspMessage(76, 32, 3, 0, 1, b""))
    assert GspMessage(0x9999, 32, 0, 0, 1, b"").name == "0x9999"


def test_alloc_and_control_requests_and_their_replies() -> None:
    alloc = rm_alloc(client=1, parent=2, handle=3, class_id=0x80, params=b"\x07" * 4)
    assert struct.unpack_from("<7I", alloc) == (1, 2, 3, 0x80, 0, 4, 0)
    assert len(alloc) == 32 + 4
    control = rm_control(client=1, handle=3, command=0x20800AFE, params=b"\x01" * 8)
    assert struct.unpack_from("<6I", control) == (1, 3, 0x20800AFE, 0, 8, 0)
    reply = decode_rm_control_reply(
        GspMessage(76, 0, 0, 0, 1, control[:12] + struct.pack("<I", 5) + control[16:])
    )
    assert (reply.status, reply.params) == (5, b"\x01" * 8)
    assert decode_rm_alloc_reply(GspMessage(103, 0, 0, 0, 1, alloc)).params == b"\x07" * 4
    with pytest.raises(GspMessageError, match="not an alloc reply"):
        decode_rm_alloc_reply(GspMessage(76, 0, 0, 0, 1, alloc))
    with pytest.raises(GspMessageError, match="not a control reply"):
        decode_rm_control_reply(GspMessage(76, 0, 0, 0, 1, b"\x00" * 4))


def test_the_telemetry_requests_make_a_client_device_subdevice_then_hand_over_the_page() -> None:
    requests = telemetry_requests(0x27F000)
    assert (requests.device, requests.subdevice) == (
        FIRST_OBJECT_HANDLE + 1,
        FIRST_OBJECT_HANDLE + 2,
    )
    functions = [function for function, _ in requests.payloads]
    assert functions == [103, 103, 103, 76, 76]
    root, device, subdevice, init, poll = (payload for _, payload in requests.payloads)
    assert struct.unpack_from("<6I", root) == (PRIV_ROOT_CLIENT, 0, FIRST_OBJECT_HANDLE, 0, 0, 120)
    assert struct.unpack_from("<6I", device)[1:] == (
        PRIV_ROOT_CLIENT,
        FIRST_OBJECT_HANDLE + 1,
        0x80,
        0,
        56,
    )
    assert struct.unpack_from("<II", device, 32) == (0, PRIV_ROOT_CLIENT)
    assert struct.unpack_from("<6I", subdevice)[1:] == (
        FIRST_OBJECT_HANDLE + 1,
        FIRST_OBJECT_HANDLE + 2,
        0x2080,
        0,
        4,
    )
    assert struct.unpack_from("<5I", init)[1:] == (
        FIRST_OBJECT_HANDLE + 2,
        INIT_USER_SHARED_DATA,
        0,
        8,
    )
    assert struct.unpack_from("<Q", init, 24)[0] == 0x27F000
    assert struct.unpack_from("<3I", poll)[2] == USER_SHARED_DATA_SET_DATA_POLL
    assert struct.unpack_from("<QI4x", poll, 24) == (0x3F, 1000)
