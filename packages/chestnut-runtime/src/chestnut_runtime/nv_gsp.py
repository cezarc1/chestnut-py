"""The running GSP firmware: its message queues in the dock, and ``NvGsp``, the handle to it.

``NvGspChannel`` writes requests into the command queue and reads the firmware's messages from
the status queue, both in the dock's memory, running the CPU sequencer the firmware asks for.
``NvGsp`` is what ``nv_boot.boot_nv_gsp`` returns: requests to the firmware, reads of the dock's
memory, and the close that puts the card back.
"""

import itertools
import struct
from typing import TYPE_CHECKING, Final, Self

from chestnut_runtime.nv_boot_plan import NvBootPlan
from chestnut_runtime.nv_boot_report import NvStreamReport
from chestnut_runtime.nv_card import (
    NV_PGSP_QUEUE_HEAD_0,
    NvBootError,
    NvBootStage,
    NvGspRequestError,
)
from chestnut_runtime.nv_card_reset import put_back_error
from chestnut_runtime.nv_dock_layout import (
    COMMAND_QUEUE,
    DOCK_BYTES,
    DOCK_WINDOW,
    PAGE,
    QUEUE_BYTES,
)
from chestnut_runtime.nv_gsp_rpc import (
    FIRST_OBJECT_HANDLE,
    PRIV_ROOT_CLIENT,
    GspFunction,
    GspMessage,
    GspMessageError,
    check_result,
    decode_rm_alloc_reply,
    decode_rm_control_reply,
    frame_rpc,
    place_record,
    read_status_message,
    rm_alloc,
    rm_control,
)
from chestnut_runtime.nv_gsp_sequencer import decode_cpu_sequencer
from chestnut_runtime.nv_gsp_structs import QUEUE_HEADER_BYTES, QueueTxHeader

if TYPE_CHECKING:
    from chestnut_runtime.nv_boot import NvBootAttempt  # which makes the channel: not at import


DEFAULT_REPLY_TIMEOUT_S: Final = 10.0
_U32 = struct.Struct("<I")
_STATUS_WRITE_PTR_AT = 0x10  # msgqTxHeader.writePtr
_STATUS_ENTRY_OFFSET_AT = 0x1C  # msgqTxHeader.entryOff: set once the firmware set the queue up
_ELEMENT_COUNT_AT = 40  # GSP_MSG_QUEUE_ELEMENT.elemCount
_COMMAND_WRITE_PTR = COMMAND_QUEUE + _STATUS_WRITE_PTR_AT
_STATUS_READ_PTR = COMMAND_QUEUE + QUEUE_HEADER_BYTES  # where the firmware looks for it
_COMMAND_ENTRIES = COMMAND_QUEUE + PAGE
_RECENT_MESSAGES = 6


def _u32(data: bytes, offset: int = 0) -> int:
    return int(_U32.unpack_from(data, offset)[0])


class NvGspChannel:
    """The two message queues in the dock's memory, as the host uses them."""

    def __init__(self, boot: "NvBootAttempt", plan: NvBootPlan) -> None:
        self.boot = boot
        self.sequence = plan.command_queue.next_sequence
        self.write_ptr = plan.command_queue.write_ptr
        self.command_count = plan.command_queue.msg_count
        self.status_count = 0
        self.read_ptr = 0
        self.recent: list[str] = []

    def pull(self, size: int) -> bytes:
        return self.boot.pull(size)

    def _window_u32(self, offset: int) -> int:
        return _u32(self.boot.session.xdata_read(DOCK_WINDOW + offset, 4))

    def wait_until_set_up(self) -> None:
        """Wait for the firmware to set the status queue up, then check its header."""
        deadline = self.boot.deadline
        while (entry_offset := self._window_u32(_STATUS_ENTRY_OFFSET_AT)) != PAGE:
            deadline.check(
                f"the firmware never set up its status queue (entry offset {entry_offset})"
            )
        header = QueueTxHeader.decode(self.boot.session.xdata_read(DOCK_WINDOW, QUEUE_HEADER_BYTES))
        if header.msg_size != PAGE or header.entry_offset + header.msg_count * PAGE > QUEUE_BYTES:
            msg = f"the status queue's header does not fit the dock's layout: {header}"
            raise NvBootError(deadline.stage, msg)
        self.status_count = header.msg_count

    def send(self, function: GspFunction, payload: bytes) -> None:
        memory, card = self.boot.require_memory(), self.boot.card
        for record in frame_rpc(function, payload, first_sequence=self.sequence):
            writes, self.write_ptr = place_record(
                record, write_ptr=self.write_ptr, msg_count=self.command_count
            )
            for write in writes:
                memory.write(_COMMAND_ENTRIES + write.offset, write.data)
            memory.write(_COMMAND_WRITE_PTR, _U32.pack(self.write_ptr))
            self.sequence += 1
            card.write(NV_PGSP_QUEUE_HEAD_0, 0)

    def wait_for(self, function: GspFunction) -> GspMessage:
        """Handle the firmware's messages in order until one is ``function``; return it.

        Each message is read in two reads of the dock's memory: its entry header, then the
        whole message once its size is known.
        """
        deadline = self.boot.deadline
        write_ptr = self.read_ptr
        while True:
            deadline.check(
                f"no {function.name} from the firmware (status queue read at "
                f"{self.read_ptr}, written to {write_ptr}; recent messages: "
                f"{', '.join(self.recent) or 'none'})"
            )
            write_ptr = self._window_u32(_STATUS_WRITE_PTR_AT)
            if write_ptr == self.read_ptr:
                continue
            if not 0 <= write_ptr < self.status_count:
                msg = f"the status queue's write pointer is {write_ptr} of {self.status_count}"
                raise NvBootError(deadline.stage, msg)
            entry = self.pull(QUEUE_BYTES)
            elements = _u32(entry, PAGE + self.read_ptr * PAGE + _ELEMENT_COUNT_AT)
            if not 0 < elements < self.status_count:
                msg = f"the message at status entry {self.read_ptr} claims {elements} entries"
                raise NvBootError(deadline.stage, msg)
            try:
                message, after = read_status_message(self.pull(QUEUE_BYTES), self.read_ptr)
            except GspMessageError as error:
                raise NvBootError(deadline.stage, str(error)) from error
            self.recent = [*self.recent[1 - _RECENT_MESSAGES :], message.name]
            if message.function == GspFunction.GSP_RUN_CPU_SEQUENCER:
                self.boot.run_sequence(decode_cpu_sequencer(message.payload))
            self.read_ptr = after
            self.boot.require_memory().write(_STATUS_READ_PTR, _U32.pack(after))
            try:
                check_result(message)
            except GspMessageError as error:
                raise NvGspRequestError(deadline.stage, str(error)) from error
            if message.function == function:
                return message


class NvGsp:
    """The card's GSP firmware, running: requests to it, the dock's memory, and ``close``."""

    def __init__(
        self,
        boot: "NvBootAttempt",
        channel: NvGspChannel,
        report: NvStreamReport,
        reply_timeout_s: float,
    ) -> None:
        self._boot, self._channel = boot, channel
        self.stream_report = report
        self.reply_timeout_s = reply_timeout_s
        self.closed = False
        self._handles = itertools.count(FIRST_OBJECT_HANDLE)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _open(self, what: str) -> None:
        if self.closed:
            msg = f"{what}: the firmware handle is closed"
            raise NvBootError(NvBootStage.REQUEST, msg)

    def _request(self, function: GspFunction, payload: bytes) -> GspMessage:
        self._boot.deadline.restart(self.reply_timeout_s, NvBootStage.REQUEST)
        self._channel.send(function, payload)
        return self._channel.wait_for(function)

    def rm_alloc(
        self, *, parent: int, class_id: int, params: bytes, client: int = PRIV_ROOT_CLIENT
    ) -> int:
        """Make an object of ``class_id`` under ``parent``; return its new handle."""
        self._open(f"alloc of class 0x{class_id:X}")
        handle = next(self._handles)
        payload = rm_alloc(
            client=client, parent=parent, handle=handle, class_id=class_id, params=params
        )
        status = decode_rm_alloc_reply(self._request(GspFunction.GSP_RM_ALLOC, payload)).status
        if status:
            msg = f"alloc of class 0x{class_id:X} under 0x{parent:X} refused: status 0x{status:08X}"
            raise NvGspRequestError(NvBootStage.REQUEST, msg)
        return handle

    def rm_control(
        self, *, handle: int, command: int, params: bytes, client: int = PRIV_ROOT_CLIENT
    ) -> bytes:
        """Run control ``command`` on object ``handle``; return the parameters it sent back."""
        self._open(f"control 0x{command:08X}")
        payload = rm_control(client=client, handle=handle, command=command, params=params)
        reply = decode_rm_control_reply(self._request(GspFunction.GSP_RM_CONTROL, payload))
        if reply.status:
            msg = f"control 0x{command:08X} on 0x{handle:X} refused: status 0x{reply.status:08X}"
            raise NvGspRequestError(NvBootStage.REQUEST, msg)
        return reply.params

    def read_dock_memory(self, size: int = DOCK_BYTES) -> bytes:
        """Read ``size`` bytes of the dock's memory from offset 0 (the card writes it too)."""
        self._open("read of the dock's memory")
        return self._channel.pull(size)

    def close(self) -> None:
        """Put the card's settings back and reset it. The handle is unusable after."""
        if self.closed:
            return
        self.closed = True
        failures = self._boot.put_back()
        if failures:
            raise put_back_error(failures)
