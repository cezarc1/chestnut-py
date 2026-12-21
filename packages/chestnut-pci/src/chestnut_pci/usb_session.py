import contextlib
import ctypes
import math
import struct
import threading
import time
import traceback
from ctypes import _Pointer
from dataclasses import dataclass, field
from typing import (
    TYPE_CHECKING,
    Never,
    Protocol,
    Self,
    TypeAlias,
    assert_never,
    cast,
    runtime_checkable,
)

from chestnut_pci.errors import ChestnutError, DeviceDisconnectedError, UsbTransferError
from chestnut_pci.usb import (
    LibUsbError,
    LibusbErrorCode,
    LibusbTransferStatus,
    LibusbTransferType,
    UsbDeviceInfo,
    _check,
    _ContextPointer,
    _DeviceListPointer,
    _HandlePointer,
    _LibusbApi,
    _LibusbContext,
    _LibusbDevice,
    _LibusbDeviceHandle,
    _LibusbTransfer,
    _load_libusb,
    _Timeval,
    _TransferCallback,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Sequence
    from types import TracebackType

    _AsyncTransferResult: TypeAlias = tuple[
        tuple[_Pointer[_LibusbTransfer], _Pointer[_LibusbTransfer]],
        Callable[[_Pointer[_LibusbTransfer]], None],
    ]


ReadableBuffer: TypeAlias = bytes | bytearray | memoryview
WritableBuffer: TypeAlias = bytearray | memoryview

ASM24_SRAM_DMA_BASE = 0x200000
ASM24_SYS_DMA_BASE = 0x820000
ASM24_CQ_DMA_BASE = 0x822000
ASM24_FENCE_XDATA_ADDR = 0xA800
ASM24_SRAM_SIZE = 0x80000
ASM24_SRAM_HALF_SIZE = 0x40000
ASM24_SRAM_SECTOR_SIZE = 512
ASM24_SRAM_SLOT_SIZE = 0x4000
ASM24_H2D_CHUNK_SIZE = ASM24_SRAM_HALF_SIZE - ASM24_SRAM_SECTOR_SIZE
ASM24_D2H_CHUNK_SIZE = 2 * ASM24_H2D_CHUNK_SIZE

_XDATA_MAX_ADDR = 0xFFFF
_XDATA_LIMIT = 0x10000
_U32_MAX = 0xFFFF_FFFF
_USEC_PER_SEC = 1_000_000
_SENTINEL_PREFIX = 0x51000000
_SENTINEL_INDEX_MASK = 0x00FFFFFF
_ASYNC_EVENT_STEP_SECONDS = 0.1
_ASYNC_CANCEL_DRAIN_SECONDS = 2.0

_LTSSM_ADDRESS = 0xB450
_LTSSM_LINK_UP = 0x78
_PCIE_RETRIES = 10
_RETRY_DELAY_SECONDS = 0.001
_CONTROL_TIMEOUT_MS = 1000
_BULK_WRITE_TIMEOUT_MS = 1000
_PCIE_TIMEOUT_MS = 5000
_POWER_TIMEOUT_MS = 10000
_BULK_READ_TIMEOUT_MS = 30000
_CTRL_BUFFER_SIZE = 64
_MEMORY_CHUNK_SIZE = 1 << 20
_FOUR_GIB = 1 << 32
_BULK_OUT_ENDPOINT = 0x02
_BULK_IN_ENDPOINT = 0x81
_SRAM_SLOTS = ASM24_SRAM_SIZE // ASM24_SRAM_SLOT_SIZE
_SECTORS_PER_SLOT = ASM24_SRAM_SLOT_SIZE // ASM24_SRAM_SECTOR_SIZE
_SRAM_READ_DIRECTION = 0x8000
_PCIE_SINGLE_REQUEST = 0xF0
# The dock's single-request status register: bit 0 error, bit 1 complete. Reading it does not
# collect the reply, so the host can tell an unanswered request from a slow one.
_REQUEST_STATUS_XDATA = 0xB296
_REQUEST_ANSWERED = 0x03
_REPLY_NOT_COMPLETED = 0xFF
# Holding a booting card's read for about 50 ms made its boot fail (1 of 9 passed); about 10 ms
# did not (6 of 6 passed). Do not raise the default.
DEFAULT_PCIE_QUIET_S = 0.010
_DEFAULT_SETTLE_TRIES = 5


@contextlib.contextmanager
def _open_byte_view(buf: ReadableBuffer, *, writable: bool) -> "Generator[memoryview]":
    raw = memoryview(buf)
    try:
        if not raw.c_contiguous:
            msg = "buffer must be C-contiguous"
            raise TypeError(msg)
        if "O" in raw.format:
            msg = "object-pointer buffers are not supported"
            raise TypeError(msg)
        if writable and raw.readonly:
            msg = "destination buffer must be writable"
            raise TypeError(msg)
        if raw.nbytes == 0:
            empty_view = memoryview(bytearray() if writable else b"")
            try:
                yield empty_view
            finally:
                empty_view.release()
            return
        if raw.ndim == 1 and raw.format == "B":
            yield raw
            return
        cast_view = raw.cast("B")
        try:
            yield cast_view
        finally:
            cast_view.release()
    finally:
        raw.release()


@dataclass(frozen=True, slots=True)
class PciIdentity:
    vendor_id: int
    device_id: int
    revision_id: int = 0
    class_code: int = 0

    @property
    def base_class(self) -> int:
        return (self.class_code >> 16) & 0xFF

    @property
    def subclass(self) -> int:
        return (self.class_code >> 8) & 0xFF

    @property
    def prog_if(self) -> int:
        return self.class_code & 0xFF


class UsbDeviceNotFoundError(ChestnutError):
    def __init__(self, device_info: UsbDeviceInfo) -> None:
        self.device_info = device_info
        super().__init__(f"Chestnut USB device not found at {device_info.location}")


class UsbSessionClosedError(ChestnutError):
    def __init__(self) -> None:
        super().__init__("USB session is closed")


class UsbBulkTransferError(ChestnutError):
    def __init__(self, endpoint: int, expected: int, actual: int) -> None:
        self.endpoint = endpoint
        self.expected = expected
        self.actual = actual
        super().__init__(
            f"USB bulk endpoint 0x{endpoint:02X} transferred {actual} bytes; expected {expected}",
        )


CARD_SEATED_ADVICE = (
    "Check that a card is seated in the dock, that every power connector on the card is "
    "plugged in, and that the dock has power."
)


class PcieLinkError(ChestnutError):
    def __init__(self, ltssm: int) -> None:
        self.ltssm = ltssm
        super().__init__(f"PCIe link not up (LTSSM=0x{ltssm:02X})")
        self.add_note(CARD_SEATED_ADVICE)


class PcieRequestError(ChestnutError):
    def __init__(self, return_status: int) -> None:
        self.return_status = return_status
        super().__init__(f"PCIe request failed with return status 0x{return_status:02X}")


class PcieCompletionError(ChestnutError):
    def __init__(self, completion_status: int) -> None:
        self.completion_status = completion_status
        status_names = {
            0b001: "Unsupported Request",
            0b010: "Configuration Request Retry Status",
            0b100: "Completer Abort",
        }
        status = status_names.get(completion_status, "Reserved")
        super().__init__(f"PCIe completion failed: {status} (0b{completion_status:03b})")


class PcieReplyOwedError(ChestnutError):
    def __init__(self, owed: str) -> None:
        self.owed = owed
        super().__init__(
            f"the card still owes the reply to {owed}: collect it with pcie_settle before "
            "any other request to the card",
        )


class PciConfigError(ChestnutError):
    pass


class PciMemoryError(ChestnutError):
    pass


class PciTransport(Protocol):
    def pcie_mem_read(self, address: int, size: int) -> bytes: ...

    def pcie_mem_read_into(self, address: int, buffer: WritableBuffer) -> int: ...

    def pcie_mem_write(self, address: int, data: ReadableBuffer) -> None: ...

    def pci_config_read(
        self,
        bus: int,
        device: int,
        function: int,
        offset: int,
        size: int = 4,
    ) -> int: ...

    def pci_config_write(  # noqa: PLR0913, PLR0917
        self,
        bus: int,
        device: int,
        function: int,
        offset: int,
        value: int,
        size: int = 4,
    ) -> None: ...

    def verify_link(self) -> None: ...

    def close(self) -> None: ...


@runtime_checkable
class BridgeDmaScratch(Protocol):
    @property
    def sram_dma_base(self) -> int: ...

    @property
    def sram_size(self) -> int: ...

    def sram_write(self, data: ReadableBuffer, *, slot_start: int = 0) -> None: ...

    def sram_read(self, size: int, *, slot_start: int = 0) -> bytes: ...


@runtime_checkable
class SramRingTransport(Protocol):
    """Dock operations for streaming through armed SRAM slots while the card is held.

    A write arm reserves whole slots for host data without sending it; fills go to the oldest
    outstanding arms first. A card read of an armed slot that has no data yet is held by the dock,
    and while it is held the dock answers no other request to the card: the ``*_or_silence``
    reads then return None and the reply stays owed until ``pcie_settle`` collects it.

    While slots are armed, or a read of the dock's memory is armed and not yet collected, the
    bulk pipes belong to those arms: every bulk transfer (``pcie_mem_*``, ``sram_write`` and the
    rest) is refused, and card registers are reached with ``pcie_peek_u32`` and
    ``pcie_poke_u32``, single-dword requests on the control pipe.
    """

    @property
    def sram_pending_slots(self) -> int: ...

    @property
    def pcie_reply_owed(self) -> bool: ...

    @property
    def sram_read_armed(self) -> int: ...

    def sram_arm(self, slot_start: int, slots: int) -> None: ...

    def sram_fill(self, data: ReadableBuffer) -> None: ...

    def sram_read_released_by(
        self,
        size: int,
        release: "Callable[[], None]",
        *,
        timeout_ms: int,
    ) -> bytes: ...

    def pcie_mem_read32_or_silence(
        self,
        address: int,
        *,
        quiet_s: float = DEFAULT_PCIE_QUIET_S,
    ) -> int | None: ...

    def pci_config_read_or_silence(
        self,
        bus: int,
        device: int,
        function: int,
        offset: int,
        *,
        quiet_s: float = DEFAULT_PCIE_QUIET_S,
    ) -> int | None: ...

    def pcie_settle(self, *, tries: int = _DEFAULT_SETTLE_TRIES) -> int | None: ...

    def pcie_peek_u32(self, address: int) -> int: ...

    def pcie_poke_u32(self, address: int, value: int) -> None: ...


def _require_nonneg_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        msg = f"{name} must be an int, got {type(value).__name__}"
        raise TypeError(msg)
    if value < 0:
        msg = f"{name} must be nonnegative, got {value}"
        raise ValueError(msg)
    return value


_MAX_TIMEOUT_MS = 0xFFFF_FFFF


def _require_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        msg = f"{name} must be an int, got {type(value).__name__}"
        raise TypeError(msg)
    return value


def _require_quiet_s(quiet_s: float) -> float:
    if isinstance(quiet_s, bool) or not isinstance(quiet_s, (int, float)):
        msg = f"quiet_s must be a number of seconds, got {type(quiet_s).__name__}"
        raise TypeError(msg)
    if not math.isfinite(quiet_s) or quiet_s <= 0:
        msg = f"quiet_s must be a positive, finite number of seconds, got {quiet_s!r}"
        raise ValueError(msg)
    return float(quiet_s)


def _require_positive_timeout(timeout_ms: int) -> int:
    if isinstance(timeout_ms, bool) or not isinstance(timeout_ms, int):
        msg = f"timeout_ms must be an int, got {type(timeout_ms).__name__}"
        raise TypeError(msg)
    if timeout_ms <= 0 or timeout_ms > _MAX_TIMEOUT_MS:
        msg = f"timeout_ms must be in 1..{_MAX_TIMEOUT_MS}, got {timeout_ms}"
        raise ValueError(msg)
    return timeout_ms


def asm24_sentinel(chunk_index: int) -> int:
    idx = _require_nonneg_int(chunk_index, "chunk_index")
    return _SENTINEL_PREFIX | (idx & _SENTINEL_INDEX_MASK)


@dataclass(frozen=True, slots=True)
class Asm24H2dChunk:
    index: int
    offset: int
    size: int
    wire_size: int
    sram_offset: int
    sentinel_offset: int
    sentinel: int


@dataclass(frozen=True, slots=True)
class Asm24D2hChunk:
    index: int
    offset: int
    first_size: int
    second_size: int
    wire_size: int
    slot_count: int


def plan_asm24_h2d_chunks(
    total_size: int,
    *,
    base_index: int = 0,
) -> tuple[Asm24H2dChunk, ...]:
    remaining_total = _require_nonneg_int(total_size, "total_size")
    base = _require_nonneg_int(base_index, "base_index")
    if remaining_total == 0:
        return ()
    chunks: list[Asm24H2dChunk] = []
    offset = 0
    step = 0
    while offset < remaining_total:
        size = min(ASM24_H2D_CHUNK_SIZE, remaining_total - offset)
        index = base + step
        half = index & 1
        end = (half + 1) * ASM24_SRAM_HALF_SIZE
        wire_size = (
            (size + ASM24_SRAM_SECTOR_SIZE + ASM24_SRAM_SLOT_SIZE - 1) // ASM24_SRAM_SLOT_SIZE
        ) * ASM24_SRAM_SLOT_SIZE
        chunks.append(
            Asm24H2dChunk(
                index=index,
                offset=offset,
                size=size,
                wire_size=wire_size,
                sram_offset=end - wire_size,
                sentinel_offset=end - 4,
                sentinel=asm24_sentinel(index),
            )
        )
        offset += size
        step += 1
    return tuple(chunks)


def plan_asm24_d2h_chunks(
    total_size: int,
    *,
    base_index: int = 0,
) -> tuple[Asm24D2hChunk, ...]:
    remaining_total = _require_nonneg_int(total_size, "total_size")
    base = _require_nonneg_int(base_index, "base_index")
    if remaining_total == 0:
        return ()
    chunks: list[Asm24D2hChunk] = []
    offset = 0
    step = 0
    while offset < remaining_total:
        size = min(ASM24_D2H_CHUNK_SIZE, remaining_total - offset)
        index = base + step
        first_size = min(size, ASM24_H2D_CHUNK_SIZE)
        second_size = max(size - ASM24_H2D_CHUNK_SIZE, 0)
        gap = ASM24_SRAM_SECTOR_SIZE if second_size > 0 else 0
        wire_size = (
            (size + gap + ASM24_SRAM_SECTOR_SIZE - 1) // ASM24_SRAM_SECTOR_SIZE
        ) * ASM24_SRAM_SECTOR_SIZE
        slot_count = (wire_size + ASM24_SRAM_SLOT_SIZE - 1) // ASM24_SRAM_SLOT_SIZE
        chunks.append(
            Asm24D2hChunk(
                index=index,
                offset=offset,
                first_size=first_size,
                second_size=second_size,
                wire_size=wire_size,
                slot_count=slot_count,
            )
        )
        offset += size
        step += 1
    return tuple(chunks)


@runtime_checkable
class Asm24BulkDma(BridgeDmaScratch, Protocol):
    def pcie_poke_u32(self, address: int, value: int) -> None: ...

    def xdata_read(self, address: int, size: int) -> bytes: ...

    def xdata_write(self, address: int, data: ReadableBuffer) -> None: ...

    def sram_stream_write(
        self,
        data: ReadableBuffer,
        chunks: "Sequence[Asm24H2dChunk]",
        *,
        on_armed: "Callable[[], None]",
        timeout_ms: int = 10000,
    ) -> None: ...

    def sram_stream_read_into(
        self,
        buffer: WritableBuffer,
        chunks: "Sequence[Asm24D2hChunk]",
        *,
        on_armed: "Callable[[], None]",
        release_chunk: "Callable[[int], None]",
        timeout_ms: int = 30000,
    ) -> int: ...


_DISCONNECT_ERROR_CODES = frozenset({LibusbErrorCode.NO_DEVICE, LibusbErrorCode.PIPE})
_RELEASE_IGNORE_ERROR_CODES = frozenset(
    {LibusbErrorCode.NO_DEVICE, LibusbErrorCode.PIPE, LibusbErrorCode.NOT_FOUND}
)


@dataclass(slots=True)
class _AsyncTransferSlot:
    pending: bool = False
    completed: ctypes.c_int = field(default_factory=lambda: ctypes.c_int(1))
    status: int = LibusbTransferStatus.COMPLETED
    actual_length: int = 0
    expected_length: int = 0


class UsbSession:
    def __init__(
        self,
        device_info: UsbDeviceInfo,
        libusb: _LibusbApi,
        context: "_Pointer[_LibusbContext]",
        devices: "_Pointer[_Pointer[_LibusbDevice]]",
        handle: "_Pointer[_LibusbDeviceHandle]",
    ) -> None:
        self.device_info = device_info
        self._libusb = libusb
        self._context = context
        self._devices = devices
        self._handle = handle
        self._claimed = True
        self._closed = False
        self._transfer_lock = threading.RLock()
        self._ctrl_buf = (ctypes.c_ubyte * _CTRL_BUFFER_SIZE)()
        self._ctrl_mv: memoryview | None = memoryview(self._ctrl_buf).cast("B")
        self._stage_buf: ctypes.Array[ctypes.c_ubyte] | None = None
        self._stage_mv: memoryview | None = None
        self._sram_stage_buf: ctypes.Array[ctypes.c_ubyte] | None = None
        self._sram_stage_mv: memoryview | None = None
        self._async_xfers: (
            tuple[_Pointer[_LibusbTransfer], _Pointer[_LibusbTransfer]] | tuple[()]
        ) = ()
        self._async_slots: tuple[_AsyncTransferSlot, _AsyncTransferSlot] = (
            _AsyncTransferSlot(),
            _AsyncTransferSlot(),
        )
        self._c_callback: Callable[[_Pointer[_LibusbTransfer]], None] | None = None
        self._async_poisoned = False
        self._disconnect_cause: tuple[str, int] | None = None
        self._sram_pending_slots = 0
        self._owed_reply: str | None = None
        # Bytes of a read of the dock's memory that is armed (bulk IN) and not yet collected.
        self._released_read_armed = 0

    @property
    def sram_dma_base(self) -> int:
        return ASM24_SRAM_DMA_BASE

    @property
    def sram_size(self) -> int:
        return ASM24_SRAM_SIZE

    @property
    def sram_pending_slots(self) -> int:
        """Slots armed with ``sram_arm`` that no ``sram_fill`` has sent data to yet."""
        return self._sram_pending_slots

    @property
    def pcie_reply_owed(self) -> bool:
        """Whether a ``*_or_silence`` read went unanswered and ``pcie_settle`` must collect it."""
        return self._owed_reply is not None

    @property
    def sram_read_armed(self) -> int:
        """Bytes of a read of the dock's memory armed and never collected; 0 when there is none.

        ``sram_read_released_by`` leaves it set when the release or the collection fails. The
        dock may still hold that read: only the control pipe can be used, and putting the card
        back may need the dock power-cycled.
        """
        return self._released_read_armed

    def __enter__(self) -> Self:
        with self._transfer_lock:
            self._ensure_open()
            return self

    def __exit__(
        self,
        exception_type: type[BaseException] | None,
        exception: BaseException | None,
        traceback: "TracebackType | None",
    ) -> None:
        if exception is not None:
            with contextlib.suppress(Exception):
                self.close()
            return
        self.close()

    def _ensure_open(self) -> None:
        if self._closed:
            raise UsbSessionClosedError
        if self._disconnect_cause is not None:
            operation, code = self._disconnect_cause
            raise DeviceDisconnectedError(operation, code)
        if self._async_poisoned:
            msg = "USB session is poisoned after an unretired async transfer"
            raise PciMemoryError(msg)

    def _raise_usb_error(self, operation: str, code: int) -> Never:
        if code in _DISCONNECT_ERROR_CODES:
            self._disconnect_cause = (operation, code)
            raise DeviceDisconnectedError(operation, code)
        raise LibUsbError(operation, code)

    def _check_usb(self, operation: str, code: int) -> int:
        if code < 0:
            self._raise_usb_error(operation, code)
        return code

    def _ensure_stage_buffer(self) -> tuple[ctypes.Array[ctypes.c_ubyte], memoryview]:
        if self._stage_buf is None or self._stage_mv is None:
            buf = (ctypes.c_ubyte * _MEMORY_CHUNK_SIZE)()
            self._stage_buf = buf
            self._stage_mv = memoryview(buf).cast("B")
        return self._stage_buf, self._stage_mv

    def _ensure_sram_stage_buffer(self) -> tuple[ctypes.Array[ctypes.c_ubyte], memoryview]:
        if self._sram_stage_buf is None or self._sram_stage_mv is None:
            buf = (ctypes.c_ubyte * ASM24_SRAM_SIZE)()
            self._sram_stage_buf = buf
            self._sram_stage_mv = memoryview(buf).cast("B")
        return self._sram_stage_buf, self._sram_stage_mv

    def _ensure_async_transfers(
        self,
    ) -> "_AsyncTransferResult":
        if self._async_xfers and self._c_callback is not None:
            return self._async_xfers, self._c_callback
        slots = self._async_slots

        def _on_complete(xfer_ptr: "_Pointer[_LibusbTransfer]") -> None:
            xfer = xfer_ptr.contents
            raw_slot = xfer.user_data
            slot_idx = 0 if raw_slot is None else int(raw_slot)
            slot = slots[slot_idx]
            slot.status = int(xfer.status)
            slot.actual_length = int(xfer.actual_length)
            slot.completed.value = 1

        callback = cast(
            "Callable[[_Pointer[_LibusbTransfer]], None]", _TransferCallback(_on_complete)
        )
        op = "libusb_alloc_transfer"
        xfer0 = self._libusb.libusb_alloc_transfer(0)
        if not xfer0:
            raise LibUsbError(op, LibusbErrorCode.NO_MEM)
        xfer1 = self._libusb.libusb_alloc_transfer(0)
        if not xfer1:
            self._libusb.libusb_free_transfer(xfer0)
            raise LibUsbError(op, LibusbErrorCode.NO_MEM)
        pair = (xfer0, xfer1)
        self._c_callback = callback
        self._async_xfers = pair
        return pair, callback

    @staticmethod
    def _step_timeval(remaining_seconds: float) -> _Timeval:
        step = min(_ASYNC_EVENT_STEP_SECONDS, max(0.0, remaining_seconds))
        sec = int(step)
        usec = max(1, int((step - sec) * _USEC_PER_SEC))
        if usec >= _USEC_PER_SEC:
            sec += 1
            usec -= _USEC_PER_SEC
        return _Timeval(tv_sec=sec, tv_usec=usec)

    def _cancel_pending_slots(self) -> tuple[bool, bool]:
        has_in_flight = False
        disconnected = False
        for half, xfer in enumerate(self._async_xfers):
            slot = self._async_slots[half]
            if not (slot.pending and slot.completed.value == 0):
                continue
            has_in_flight = True
            rc = self._libusb.libusb_cancel_transfer(xfer)
            if rc == LibusbErrorCode.NO_DEVICE:
                disconnected = True
                if self._disconnect_cause is None:
                    self._disconnect_cause = ("libusb_cancel_transfer", LibusbErrorCode.NO_DEVICE)
        return has_in_flight, disconnected

    def _drain_cancelled_slot(self, slot: _AsyncTransferSlot, deadline: float) -> bool:
        while slot.pending and slot.completed.value == 0:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            tv = self._step_timeval(remaining)
            rc = self._libusb.libusb_handle_events_timeout_completed(
                self._context,
                ctypes.byref(tv),
                ctypes.byref(slot.completed),
            )
            if rc == LibusbErrorCode.INTERRUPTED:
                continue
            if rc < 0:
                if rc == LibusbErrorCode.NO_DEVICE and self._disconnect_cause is None:
                    self._disconnect_cause = (
                        "libusb_handle_events_timeout_completed",
                        LibusbErrorCode.NO_DEVICE,
                    )
                return rc == LibusbErrorCode.NO_DEVICE
        return False

    def _finalize_cancelled_slots(self, *, disconnected: bool) -> bool:
        if disconnected:
            for slot in self._async_slots:
                slot.completed.value = 1
                slot.pending = False
            return True
        all_retired = True
        for slot in self._async_slots:
            if slot.completed.value != 0:
                slot.pending = False
            elif slot.pending:
                all_retired = False
        return all_retired

    def _clear_halt_if_connected(self, endpoint: int) -> None:
        if self._disconnect_cause is not None or self._closed or not bool(self._handle):
            return
        rc = self._libusb.libusb_clear_halt(self._handle, endpoint)
        if rc in _DISCONNECT_ERROR_CODES:
            self._disconnect_cause = ("libusb_clear_halt", rc)

    def _cancel_and_reap_async_transfers(self, *, clear_halt: bool) -> bool:
        if not self._async_xfers:
            return True
        has_in_flight, disconnected = self._cancel_pending_slots()
        if has_in_flight and not disconnected and bool(self._context):
            deadline = time.monotonic() + _ASYNC_CANCEL_DRAIN_SECONDS
            disconnected = any(
                self._drain_cancelled_slot(slot, deadline) for slot in self._async_slots
            )
        all_retired = self._finalize_cancelled_slots(disconnected=disconnected)
        if not all_retired:
            self._async_poisoned = True
        elif clear_halt and not disconnected:
            self._clear_halt_if_connected(_BULK_OUT_ENDPOINT)
        return all_retired

    def _free_buffers_and_transfers(self, *, all_retired: bool) -> None:
        if all_retired:
            for xfer in self._async_xfers:
                self._libusb.libusb_free_transfer(xfer)
            self._async_xfers = ()
            self._c_callback = None
            if self._sram_stage_mv is not None:
                self._sram_stage_mv.release()
                self._sram_stage_mv = None
                self._sram_stage_buf = None
        if self._stage_mv is not None:
            self._stage_mv.release()
            self._stage_mv = None
            self._stage_buf = None
        if self._ctrl_mv is not None:
            self._ctrl_mv.release()
            self._ctrl_mv = None

    def _release_claimed_interface(self) -> LibUsbError | None:
        if not self._claimed:
            return None
        self._claimed = False
        try:
            _check(
                "libusb_release_interface",
                self._libusb.libusb_release_interface(self._handle, 0),
            )
        except LibUsbError as error:
            if self._disconnect_cause is None and error.code not in _RELEASE_IGNORE_ERROR_CODES:
                return error
        return None

    def close(self) -> None:
        with self._transfer_lock:
            if self._closed:
                return
            all_retired = self._cancel_and_reap_async_transfers(clear_halt=False)
            self._closed = True
            self._free_buffers_and_transfers(all_retired=all_retired)
            failure = self._release_claimed_interface()
            if all_retired:
                if self._handle:
                    self._libusb.libusb_close(self._handle)
                    self._handle = _HandlePointer()
                if self._devices:
                    self._libusb.libusb_free_device_list(self._devices, 1)
                    self._devices = _DeviceListPointer()
                if self._context:
                    self._libusb.libusb_exit(self._context)
                    self._context = _ContextPointer()
            if failure is not None:
                raise failure

    def _control_read(
        self,
        request: int,
        length: int,
        value: int = 0,
        index: int = 0,
        timeout: int = _CONTROL_TIMEOUT_MS,
    ) -> bytes:
        self._ensure_open()
        ctrl_mv = self._ctrl_mv
        if length <= _CTRL_BUFFER_SIZE and ctrl_mv is not None:
            ctypes.memset(self._ctrl_buf, 0, length)
            buffer: ctypes.Array[ctypes.c_ubyte] = self._ctrl_buf
        else:
            buffer = (ctypes.c_ubyte * length)()
            ctrl_mv = None
        transferred = self._check_usb(
            "libusb_control_transfer",
            self._libusb.libusb_control_transfer(
                self._handle,
                0xC0,
                request,
                value,
                index,
                buffer,
                length,
                timeout,
            ),
        )
        if transferred != length:
            raise UsbTransferError(request, length, transferred)
        if ctrl_mv is not None:
            return bytes(ctrl_mv[:length])
        return bytes(buffer)

    def _control_write(
        self,
        request: int,
        value: int = 0,
        index: int = 0,
        data: bytes = b"",
        timeout: int = _CONTROL_TIMEOUT_MS,
    ) -> None:
        self._ensure_open()
        if request == _PCIE_SINGLE_REQUEST and self._owed_reply is not None:
            # A request started now would be answered after the held one, and its collect would
            # return the owed reply instead of its own.
            raise PcieReplyOwedError(self._owed_reply)
        length = len(data)
        ctrl_mv = self._ctrl_mv
        if length <= _CTRL_BUFFER_SIZE and ctrl_mv is not None:
            ctrl_mv[:length] = data
            buffer: ctypes.Array[ctypes.c_ubyte] = self._ctrl_buf
        else:
            buffer = (ctypes.c_ubyte * length).from_buffer_copy(data)
        transferred = self._check_usb(
            "libusb_control_transfer",
            self._libusb.libusb_control_transfer(
                self._handle,
                0x40,
                request,
                value,
                index,
                buffer,
                length,
                timeout,
            ),
        )
        if transferred != length:
            raise UsbTransferError(request, length, transferred)

    def _bulk_transfer_array(
        self,
        endpoint: int,
        buffer: ctypes.Array[ctypes.c_ubyte],
        length: int,
        timeout: int,
    ) -> None:
        self._ensure_open()
        transferred = ctypes.c_int(0)
        self._check_usb(
            "libusb_bulk_transfer",
            self._libusb.libusb_bulk_transfer(
                self._handle,
                endpoint,
                buffer,
                length,
                ctypes.byref(transferred),
                timeout,
            ),
        )
        if transferred.value != length:
            raise UsbBulkTransferError(endpoint, length, transferred.value)

    def _read_ltssm(self) -> int:
        return self._control_read(0xE4, 1, value=_LTSSM_ADDRESS)[0]

    def verify_link(self) -> None:
        with self._transfer_lock:
            self._ensure_open()
            if self._read_ltssm() != _LTSSM_LINK_UP:
                self._control_write(0xF3, value=1, timeout=_POWER_TIMEOUT_MS)
            ltssm = self._read_ltssm()
            if ltssm != _LTSSM_LINK_UP:
                raise PcieLinkError(ltssm)

    def _pcie_request(
        self,
        format_type: int,
        address: int,
        value: int | None,
        size: int,
    ) -> int | None:
        byte_offset = address & 0x3
        byte_enable = ((1 << size) - 1) << byte_offset
        request_value = (value << (8 * byte_offset)) if value is not None else 0
        request = struct.pack(
            "<III",
            address & 0xFFFFFFFC,
            address >> 32,
            request_value,
        )
        for attempt in range(_PCIE_RETRIES + 1):
            self._control_write(
                0xF0,
                value=format_type | (byte_enable << 8),
                data=request,
                timeout=_PCIE_TIMEOUT_MS,
            )
            response = self._control_read(0xF0, 8, timeout=_PCIE_TIMEOUT_MS)
            data = int(struct.unpack_from("<I", response)[0])
            completion_status = (response[4] >> 5) & 0x7
            return_status = response[7]
            if return_status == 0:
                break
            if attempt < _PCIE_RETRIES:
                time.sleep(_RETRY_DELAY_SECONDS)
        else:
            raise PcieRequestError(return_status)
        if completion_status != 0:
            raise PcieCompletionError(completion_status)
        if value is None:
            return (data >> (8 * byte_offset)) & ((1 << (8 * size)) - 1)
        return None

    @staticmethod
    def _validate_memory_request(address: int, size: int) -> None:
        address_limit = 1 << 64
        if not 0 <= address < address_limit:
            msg = f"PCI memory address must fit in 64 bits, got 0x{address:X}"
            raise PciMemoryError(msg)
        if size < 0:
            msg = f"PCI memory size must be nonnegative, got {size}"
            raise PciMemoryError(msg)
        if address & 0x3 or size & 0x3:
            msg = f"PCI memory address and size must be 4-byte aligned, got 0x{address:X}, {size}"
            raise PciMemoryError(msg)
        if address + size > address_limit:
            msg = f"PCI memory request at 0x{address:X} with size {size} exceeds 64 bits"
            raise PciMemoryError(msg)
        # Below 4 GiB PCIe needs the 32-bit format; the dock sets the format once per request and
        # steps the address per dword, so a request straddling 4 GiB would wrap silently.
        if address < _FOUR_GIB < address + size:
            msg = f"PCI memory request at 0x{address:X} with size {size} crosses 4 GiB"
            raise PciMemoryError(msg)

    def _pcie_memory_header(self, format_type: int, address: int, size: int, mode: int) -> None:
        request = struct.pack("<III", address & 0xFFFFFFFF, address >> 32, size // 4)
        self._control_write(
            0xF0,
            value=format_type | (0x0F << 8),
            index=mode,
            data=request,
            timeout=_PCIE_TIMEOUT_MS,
        )

    def pcie_poke_u32(self, address: int, value: int) -> None:
        # ASM24xx 0xF0 mode 0 posted 1-dword Memory Write TLP over EP0 control pipe;
        # avoids touching the USB bulk DMA engine while 0xF2 | 0x8000 is armed.
        with self._transfer_lock:
            self._ensure_open()
            self._validate_memory_request(address, 4)
            if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= _U32_MAX:
                msg = f"pcie_poke_u32 value must be an unsigned 32-bit int, got {value!r}"
                raise ValueError(msg)
            format_type = 0x60 if (address >> 32) else 0x40
            request = struct.pack("<III", address & _U32_MAX, address >> 32, value)
            self._control_write(
                0xF0,
                value=format_type | (0x0F << 8),
                index=0,
                data=request,
                timeout=_PCIE_TIMEOUT_MS,
            )

    def pcie_peek_u32(self, address: int) -> int:
        """Read one dword of card memory with a single request on the control pipe.

        The counterpart of ``pcie_poke_u32``: it never touches the bulk pipes, so it may be
        sent while dock slots are armed or a read of the dock's memory waits for its release.
        """
        with self._transfer_lock:
            self._ensure_open()
            _require_int(address, "address")
            self._validate_memory_request(address, 4)
            value = self._pcie_request(0x20 if (address >> 32) else 0x00, address, None, 4)
            if value is None:
                msg = f"PCIe memory read of 0x{address:X} did not return data"
                raise PciMemoryError(msg)
            return value

    def pcie_mem_write(self, address: int, data: ReadableBuffer) -> None:
        with self._transfer_lock:
            self._ensure_open()
            self._require_bulk_pipe_free("pcie_mem_write")
            with _open_byte_view(data, writable=False) as view:
                size = len(view)
                self._validate_memory_request(address, size)
                format_type = 0x60 if (address >> 32) else 0x40
                for offset in range(0, size, _MEMORY_CHUNK_SIZE):
                    chunk_size = min(_MEMORY_CHUNK_SIZE, size - offset)
                    self._pcie_memory_header(format_type, address + offset, chunk_size, mode=1)
                    chunk_view = view[offset : offset + chunk_size]
                    c_buf: ctypes.Array[ctypes.c_ubyte] | None = None
                    try:
                        if not chunk_view.readonly:
                            c_buf = (ctypes.c_ubyte * chunk_size).from_buffer(chunk_view)
                        else:
                            stage_buf, stage_mv = self._ensure_stage_buffer()
                            stage_mv[:chunk_size] = chunk_view
                            c_buf = stage_buf
                        self._bulk_transfer_array(
                            _BULK_OUT_ENDPOINT,
                            c_buf,
                            chunk_size,
                            _BULK_WRITE_TIMEOUT_MS,
                        )
                    except BaseException as err:
                        c_buf = None
                        if err.__traceback__ is not None:
                            traceback.clear_frames(err.__traceback__)
                        raise
                    finally:
                        c_buf = None
                        chunk_view.release()

    def pcie_mem_read_into(self, address: int, buffer: WritableBuffer) -> int:
        with self._transfer_lock:
            self._ensure_open()
            self._require_bulk_pipe_free("pcie_mem_read_into")
            with _open_byte_view(buffer, writable=True) as view:
                size = len(view)
                self._validate_memory_request(address, size)
                format_type = 0x20 if (address >> 32) else 0x00
                for offset in range(0, size, _MEMORY_CHUNK_SIZE):
                    chunk_size = min(_MEMORY_CHUNK_SIZE, size - offset)
                    self._pcie_memory_header(format_type, address + offset, chunk_size, mode=2)
                    chunk_view = view[offset : offset + chunk_size]
                    c_buf: ctypes.Array[ctypes.c_ubyte] | None = None
                    try:
                        c_buf = (ctypes.c_ubyte * chunk_size).from_buffer(chunk_view)
                        self._bulk_transfer_array(
                            _BULK_IN_ENDPOINT,
                            c_buf,
                            chunk_size,
                            _BULK_READ_TIMEOUT_MS,
                        )
                    except BaseException as err:
                        c_buf = None
                        if err.__traceback__ is not None:
                            traceback.clear_frames(err.__traceback__)
                        raise
                    finally:
                        c_buf = None
                        chunk_view.release()
                return size

    def pcie_mem_read(self, address: int, size: int) -> bytes:
        with self._transfer_lock:
            self._ensure_open()
            self._require_bulk_pipe_free("pcie_mem_read")
            self._validate_memory_request(address, size)
            if size == 0:
                return b""
            out = bytearray(size)
            self.pcie_mem_read_into(address, out)
            return bytes(out)

    @staticmethod
    def _validate_sram_window(raw_size: int, slot_start: int) -> tuple[int, int]:
        max_slot = 0xFF
        if not 0 <= slot_start <= max_slot:
            msg = f"SRAM slot_start must be in 0..255, got {slot_start}"
            raise PciMemoryError(msg)
        if raw_size < 0:
            msg = f"SRAM transfer size must be nonnegative, got {raw_size}"
            raise PciMemoryError(msg)
        slot_offset = slot_start * ASM24_SRAM_SLOT_SIZE
        if slot_offset > ASM24_SRAM_SIZE:
            msg = (
                f"SRAM slot_start {slot_start} (offset 0x{slot_offset:X}) "
                f"exceeds 0x{ASM24_SRAM_SIZE:X}-byte ASM24 SRAM"
            )
            raise PciMemoryError(msg)
        if raw_size == 0:
            return 0, 0
        padded_len = (raw_size + ASM24_SRAM_SECTOR_SIZE - 1) & -ASM24_SRAM_SECTOR_SIZE
        if slot_offset + padded_len > ASM24_SRAM_SIZE:
            msg = (
                f"SRAM transfer of {padded_len} bytes at slot {slot_start} "
                f"(offset 0x{slot_offset:X}) exceeds 0x{ASM24_SRAM_SIZE:X}-byte ASM24 SRAM"
            )
            raise PciMemoryError(msg)
        slots = (padded_len + ASM24_SRAM_SLOT_SIZE - 1) // ASM24_SRAM_SLOT_SIZE
        return padded_len, slots

    def _require_no_armed_read(self, operation: str) -> None:
        armed = self._released_read_armed
        if armed:
            msg = (
                f"{operation} refused: a read of the dock's memory is armed ({armed} bytes) and "
                "was never collected, so the bulk pipe belongs to it; only single-dword control "
                "requests (pcie_peek_u32, pcie_poke_u32, configuration) may be sent. If its "
                "release never came, close the session: the dock may need a power-cycle"
            )
            raise PciMemoryError(msg)

    def _require_bulk_pipe_free(self, operation: str) -> None:
        """Refuse a transfer on a bulk pipe while an arm in the dock would take or give its data."""
        self._require_no_armed_read(operation)
        self._require_no_pending_sram_arms(operation)

    def _require_no_pending_sram_arms(self, operation: str) -> None:
        pending = self._sram_pending_slots
        if pending:
            plural = "" if pending == 1 else "s"
            msg = (
                f"{operation} refused: {pending} armed slot{plural} still wait for data from "
                "sram_fill, and the dock would give this transfer's data to them"
            )
            raise PciMemoryError(msg)

    def _arm_sram(self, *, sectors: int, slot_start: int, slots: int, read: bool) -> None:
        # ASM24xx 0xF2: wValue bit 15 = IN, bits 0-14 = 512-byte sectors; wIndex low byte = first
        # slot, high byte = slot count.
        self._control_write(
            0xF2,
            value=sectors | (_SRAM_READ_DIRECTION if read else 0),
            index=(slot_start & 0xFF) | (slots << 8),
        )

    def _send_sram(self, view: memoryview, padded_len: int) -> None:
        # Always copy into the stage buffer and zero-pad: the AMD write path has only been
        # validated on hardware sending from the stage buffer.
        raw_len = len(view)
        stage_buf, stage_mv = self._ensure_stage_buffer()
        stage_mv[:raw_len] = view
        if padded_len > raw_len:
            stage_mv[raw_len:padded_len] = b"\x00" * (padded_len - raw_len)
        self._bulk_transfer_array(_BULK_OUT_ENDPOINT, stage_buf, padded_len, _BULK_WRITE_TIMEOUT_MS)

    def sram_write(self, data: ReadableBuffer, *, slot_start: int = 0) -> None:
        # ASM24xx scsi_write framing (0xF2 + bulk OUT): pad to 512-byte sectors within 512 KiB SRAM.
        with self._transfer_lock:
            self._ensure_open()
            with _open_byte_view(data, writable=False) as view:
                padded_len, slots = self._validate_sram_window(len(view), slot_start)
                if padded_len == 0:
                    return
                self._require_bulk_pipe_free("sram_write")
                self._arm_sram(
                    sectors=padded_len // ASM24_SRAM_SECTOR_SIZE,
                    slot_start=slot_start,
                    slots=slots,
                    read=False,
                )
                self._send_sram(view, padded_len)

    def sram_arm(self, slot_start: int, slots: int) -> None:
        """Arm ``slots`` whole slots from ``slot_start`` for a later ``sram_fill``; send no data.

        Arms queue in the dock and are filled in the order they were armed. A card read of an
        armed slot that has no data yet is held by the dock until its data arrives.
        """
        with self._transfer_lock:
            self._ensure_open()
            self._require_no_armed_read("sram_arm")
            _require_int(slot_start, "slot_start")
            _require_int(slots, "slots")
            if not 0 <= slot_start < _SRAM_SLOTS:
                msg = f"SRAM slot_start must be in 0..{_SRAM_SLOTS - 1}, got {slot_start}"
                raise PciMemoryError(msg)
            if not 1 <= slots <= _SRAM_SLOTS - slot_start:
                msg = (
                    f"SRAM arm of {slots} slots at slot {slot_start} must cover 1.."
                    f"{_SRAM_SLOTS - slot_start} slots inside the 0x{ASM24_SRAM_SIZE:X}-byte SRAM"
                )
                raise PciMemoryError(msg)
            self._arm_sram(
                sectors=slots * _SECTORS_PER_SLOT,
                slot_start=slot_start,
                slots=slots,
                read=False,
            )
            self._sram_pending_slots += slots

    def sram_fill(self, data: ReadableBuffer) -> None:
        """Send whole slots of data in one bulk OUT to the oldest outstanding arms."""
        with self._transfer_lock:
            self._ensure_open()
            self._require_no_armed_read("sram_fill")
            with _open_byte_view(data, writable=False) as view:
                size = len(view)
                if size == 0 or size % ASM24_SRAM_SLOT_SIZE:
                    msg = (
                        f"sram_fill needs a whole number of 0x{ASM24_SRAM_SLOT_SIZE:X}-byte "
                        f"slots, got {size} bytes"
                    )
                    raise PciMemoryError(msg)
                slots = size // ASM24_SRAM_SLOT_SIZE
                if slots > self._sram_pending_slots:
                    msg = (
                        f"sram_fill of {slots} slots refused: only {self._sram_pending_slots} "
                        "are armed (sram_arm)"
                    )
                    raise PciMemoryError(msg)
                self._send_sram(view, size)
                self._sram_pending_slots -= slots

    def sram_read(self, size: int, *, slot_start: int = 0) -> bytes:
        # ASM24xx scsi_read framing (0xF2 with bit 15 armed + bulk IN 0x81).
        with self._transfer_lock:
            self._ensure_open()
            padded_len, slots = self._validate_sram_window(size, slot_start)
            if padded_len == 0:
                return b""
            self._require_bulk_pipe_free("sram_read")
            self._arm_sram(
                sectors=padded_len // ASM24_SRAM_SECTOR_SIZE,
                slot_start=slot_start,
                slots=slots,
                read=True,
            )
            stage_buf, stage_mv = self._ensure_stage_buffer()
            self._bulk_transfer_array(
                _BULK_IN_ENDPOINT,
                stage_buf,
                padded_len,
                _BULK_READ_TIMEOUT_MS,
            )
            return bytes(stage_mv[:size])

    def sram_read_released_by(
        self,
        size: int,
        release: "Callable[[], None]",
        *,
        timeout_ms: int,
    ) -> bytes:
        """Read ``size`` bytes of dock SRAM from offset 0, released by an action of the card.

        The dock sends an armed read only after the card writes the dock's trigger address.
        This arms the read, calls ``release`` (which must make the card do that write), then
        collects the data, waiting at most ``timeout_ms``. A ``size`` of 0 calls nothing.
        """
        with self._transfer_lock:
            self._ensure_open()
            timeout = _require_positive_timeout(timeout_ms)
            padded_len, slots = self._validate_sram_window(size, 0)
            if padded_len == 0:
                return b""
            self._require_bulk_pipe_free("sram_read_released_by")
            self._arm_sram(
                sectors=padded_len // ASM24_SRAM_SECTOR_SIZE,
                slot_start=0,
                slots=slots,
                read=True,
            )
            self._released_read_armed = padded_len
            try:
                release()
            except BaseException as err:
                err.add_note(
                    f"a read of {padded_len} bytes of dock SRAM is still armed in the dock: "
                    "nothing collected it"
                )
                raise
            stage_buf, stage_mv = self._ensure_stage_buffer()
            try:
                self._bulk_transfer_array(_BULK_IN_ENDPOINT, stage_buf, padded_len, timeout)
            except (LibUsbError, UsbBulkTransferError):
                self._clear_halt_if_connected(_BULK_IN_ENDPOINT)
                raise
            self._released_read_armed = 0
            return bytes(stage_mv[:size])

    def _start_single_request(self, format_type: int, address: int) -> None:
        self._control_write(
            _PCIE_SINGLE_REQUEST,
            value=format_type | (0x0F << 8),
            index=0,
            data=struct.pack("<III", address & 0xFFFFFFFC, address >> 32, 0),
            timeout=_PCIE_TIMEOUT_MS,
        )

    def _collect_single_reply(self) -> int | None:
        response = self._control_read(_PCIE_SINGLE_REQUEST, 8, timeout=_PCIE_TIMEOUT_MS)
        return_status = response[7]
        if return_status == _REPLY_NOT_COMPLETED:
            return None
        if return_status != 0:
            raise PcieRequestError(return_status)
        completion_status = (response[4] >> 5) & 0x7
        if completion_status != 0:
            raise PcieCompletionError(completion_status)
        return int(struct.unpack_from("<I", response)[0])

    def _answer_or_silence(self, owed: str, quiet_s: float) -> int | None:
        deadline = time.monotonic() + quiet_s
        while True:
            status = self._control_read(0xE4, 1, value=_REQUEST_STATUS_XDATA)[0]
            if status & _REQUEST_ANSWERED:
                value = self._collect_single_reply()
                if value is None:
                    raise PcieRequestError(_REPLY_NOT_COMPLETED)
                return value
            if time.monotonic() >= deadline:
                self._owed_reply = owed
                return None

    def pcie_mem_read32_or_silence(
        self,
        address: int,
        *,
        quiet_s: float = DEFAULT_PCIE_QUIET_S,
    ) -> int | None:
        """Read 4 bytes of card memory, or return None if no answer came within ``quiet_s``.

        After None the reply is still owed: ``pcie_settle`` must collect it before any other
        request to the card, and every other request is refused until then.
        """
        with self._transfer_lock:
            self._ensure_open()
            _require_int(address, "address")
            self._validate_memory_request(address, 4)
            quiet = _require_quiet_s(quiet_s)
            self._start_single_request(0x20 if (address >> 32) else 0x00, address)
            return self._answer_or_silence(f"a memory read of 0x{address:X}", quiet)

    def pci_config_read_or_silence(
        self,
        bus: int,
        device: int,
        function: int,
        offset: int,
        *,
        quiet_s: float = DEFAULT_PCIE_QUIET_S,
    ) -> int | None:
        """As ``pcie_mem_read32_or_silence``, for one dword of configuration space."""
        with self._transfer_lock:
            self._ensure_open()
            self._validate_config_request(bus, device, function, offset, 4)
            quiet = _require_quiet_s(quiet_s)
            address = (bus << 24) | (device << 19) | (function << 16) | offset
            self._start_single_request(0x04 | int(bus > 0), address)
            return self._answer_or_silence(
                f"a config read of {bus:02X}:{device:02X}.{function} at 0x{offset:X}", quiet
            )

    def pcie_settle(self, *, tries: int = _DEFAULT_SETTLE_TRIES) -> int | None:
        """Collect the reply a ``*_or_silence`` read left owed; None if it still has not come.

        Each try is one collect, which the dock answers after its own wait. A reply that comes
        back failed raises, and is no longer owed.
        """
        with self._transfer_lock:
            self._ensure_open()
            _require_int(tries, "tries")
            if tries < 1:
                msg = f"pcie_settle tries must be at least 1, got {tries}"
                raise ValueError(msg)
            if self._owed_reply is None:
                msg = "pcie_settle: no PCIe reply is owed"
                raise PciMemoryError(msg)
            for _ in range(tries):
                try:
                    value = self._collect_single_reply()
                except (PcieRequestError, PcieCompletionError):
                    self._owed_reply = None
                    raise
                if value is not None:
                    self._owed_reply = None
                    return value
            return None

    @staticmethod
    def _validate_xdata_range(address: int, size: int) -> None:
        if isinstance(address, bool) or not isinstance(address, int):
            msg = f"XDATA address must be an int, got {type(address).__name__}"
            raise TypeError(msg)
        if isinstance(size, bool) or not isinstance(size, int):
            msg = f"XDATA size must be an int, got {type(size).__name__}"
            raise TypeError(msg)
        if not 0 <= address <= _XDATA_MAX_ADDR:
            msg = f"XDATA address must be in 0x0000..0xFFFF, got 0x{address:X}"
            raise PciMemoryError(msg)
        if size < 0:
            msg = f"XDATA size must be nonnegative, got {size}"
            raise PciMemoryError(msg)
        if address + size > _XDATA_LIMIT:
            msg = f"XDATA access at 0x{address:X} with size {size} exceeds 0x{_XDATA_LIMIT:X}"
            raise PciMemoryError(msg)

    def xdata_read(self, address: int, size: int) -> bytes:
        with self._transfer_lock:
            self._ensure_open()
            self._validate_xdata_range(address, size)
            if size == 0:
                return b""
            if size <= _CTRL_BUFFER_SIZE:
                return self._control_read(0xE4, size, value=address)
            out = bytearray(size)
            for offset in range(0, size, _CTRL_BUFFER_SIZE):
                chunk = min(_CTRL_BUFFER_SIZE, size - offset)
                out[offset : offset + chunk] = self._control_read(
                    0xE4,
                    chunk,
                    value=address + offset,
                )
            return bytes(out)

    def xdata_write(self, address: int, data: ReadableBuffer) -> None:
        with self._transfer_lock:
            self._ensure_open()
            if isinstance(address, bool) or not isinstance(address, int):
                msg = f"XDATA address must be an int, got {type(address).__name__}"
                raise TypeError(msg)
            with _open_byte_view(data, writable=False) as view:
                nbytes = view.nbytes
                self._validate_xdata_range(address, nbytes)
                for offset in range(nbytes):
                    self._control_write(
                        0xE5,
                        value=address + offset,
                        index=view[offset],
                    )

    @staticmethod
    def _validate_single_h2d_chunk(
        chunk: Asm24H2dChunk,
        expected_offset: int,
        prev_index: int | None,
    ) -> None:
        if chunk.index < 0 or (prev_index is not None and chunk.index != prev_index + 1):
            msg = f"H2D chunk index sequence is invalid at {chunk.index}"
            raise PciMemoryError(msg)
        if chunk.offset != expected_offset:
            msg = f"H2D chunk offset {chunk.offset} != expected {expected_offset}"
            raise PciMemoryError(msg)
        if not 1 <= chunk.size <= ASM24_H2D_CHUNK_SIZE:
            msg = f"H2D chunk size {chunk.size} is outside 1..{ASM24_H2D_CHUNK_SIZE}"
            raise PciMemoryError(msg)
        half_end = ((chunk.index & 1) + 1) * ASM24_SRAM_HALF_SIZE
        if (
            chunk.wire_size <= 0
            or chunk.wire_size > ASM24_SRAM_HALF_SIZE
            or chunk.wire_size % ASM24_SRAM_SLOT_SIZE != 0
        ):
            msg = f"H2D chunk wire_size {chunk.wire_size} is invalid for 256 KiB SRAM half"
            raise PciMemoryError(msg)
        if chunk.sram_offset != half_end - chunk.wire_size:
            msg = (
                f"H2D chunk sram_offset 0x{chunk.sram_offset:X} != "
                f"expected 0x{half_end - chunk.wire_size:X}"
            )
            raise PciMemoryError(msg)
        if chunk.sram_offset + chunk.size > half_end - ASM24_SRAM_SECTOR_SIZE:
            msg = "H2D chunk payload intrudes into trailing 512-byte sentinel sector"
            raise PciMemoryError(msg)
        if chunk.sentinel_offset != half_end - 4:
            msg = (
                f"H2D chunk sentinel_offset 0x{chunk.sentinel_offset:X} != "
                f"expected 0x{half_end - 4:X}"
            )
            raise PciMemoryError(msg)
        if not 0 <= chunk.sentinel <= _U32_MAX:
            msg = f"H2D chunk sentinel 0x{chunk.sentinel:X} does not fit in u32"
            raise PciMemoryError(msg)

    @classmethod
    def _validate_h2d_chunks(cls, chunks: "Sequence[Asm24H2dChunk]", total_bytes: int) -> None:
        if not chunks:
            if total_bytes != 0:
                msg = f"Empty H2D chunk sequence cannot cover {total_bytes} bytes"
                raise PciMemoryError(msg)
            return
        expected_offset = 0
        prev_index: int | None = None
        for chunk in chunks:
            cls._validate_single_h2d_chunk(chunk, expected_offset, prev_index)
            expected_offset += chunk.size
            prev_index = chunk.index
        if expected_offset != total_bytes:
            msg = f"H2D chunks cover {expected_offset} bytes, expected {total_bytes}"
            raise PciMemoryError(msg)

    @staticmethod
    def _validate_single_d2h_chunk(
        chunk: Asm24D2hChunk,
        expected_offset: int,
        prev_index: int | None,
    ) -> int:
        if chunk.index < 0 or (prev_index is not None and chunk.index != prev_index + 1):
            msg = f"D2H chunk index sequence is invalid at {chunk.index}"
            raise PciMemoryError(msg)
        if chunk.offset != expected_offset:
            msg = f"D2H chunk offset {chunk.offset} != expected {expected_offset}"
            raise PciMemoryError(msg)
        if not 1 <= chunk.first_size <= ASM24_H2D_CHUNK_SIZE:
            msg = f"D2H chunk first_size {chunk.first_size} is outside 1..{ASM24_H2D_CHUNK_SIZE}"
            raise PciMemoryError(msg)
        if not 0 <= chunk.second_size <= ASM24_H2D_CHUNK_SIZE:
            msg = f"D2H chunk second_size {chunk.second_size} is outside 0..{ASM24_H2D_CHUNK_SIZE}"
            raise PciMemoryError(msg)
        if chunk.second_size > 0 and chunk.first_size != ASM24_H2D_CHUNK_SIZE:
            msg = "D2H chunk with second_size > 0 must fill first half (0x3FE00 bytes)"
            raise PciMemoryError(msg)
        size = chunk.first_size + chunk.second_size
        gap = ASM24_SRAM_SECTOR_SIZE if chunk.second_size > 0 else 0
        max_wire = (
            ASM24_SRAM_SIZE - ASM24_SRAM_SECTOR_SIZE
            if chunk.second_size > 0
            else ASM24_H2D_CHUNK_SIZE
        )
        if (
            chunk.wire_size < size + gap
            or chunk.wire_size > max_wire
            or chunk.wire_size % ASM24_SRAM_SECTOR_SIZE != 0
        ):
            msg = f"D2H chunk wire_size {chunk.wire_size} is invalid for size {size}"
            raise PciMemoryError(msg)
        expected_slots = (chunk.wire_size + ASM24_SRAM_SLOT_SIZE - 1) // ASM24_SRAM_SLOT_SIZE
        if chunk.slot_count != expected_slots:
            msg = f"D2H chunk slot_count {chunk.slot_count} != expected {expected_slots}"
            raise PciMemoryError(msg)
        return size

    @classmethod
    def _validate_d2h_chunks(cls, chunks: "Sequence[Asm24D2hChunk]", total_bytes: int) -> None:
        if not chunks:
            if total_bytes != 0:
                msg = f"Empty D2H chunk sequence cannot cover {total_bytes} bytes"
                raise PciMemoryError(msg)
            return
        expected_offset = 0
        prev_index: int | None = None
        for chunk in chunks:
            size = cls._validate_single_d2h_chunk(chunk, expected_offset, prev_index)
            expected_offset += size
            prev_index = chunk.index
        if expected_offset != total_bytes:
            msg = f"D2H chunks cover {expected_offset} bytes, expected {total_bytes}"
            raise PciMemoryError(msg)

    @staticmethod
    def _async_status_error_code(raw_status: int) -> LibusbErrorCode:
        try:
            status = LibusbTransferStatus(raw_status)
        except ValueError:
            return LibusbErrorCode.IO
        match status:
            case LibusbTransferStatus.STALL:
                return LibusbErrorCode.PIPE
            case LibusbTransferStatus.TIMED_OUT:
                return LibusbErrorCode.TIMEOUT
            case LibusbTransferStatus.NO_DEVICE:
                return LibusbErrorCode.NO_DEVICE
            case LibusbTransferStatus.OVERFLOW:
                return LibusbErrorCode.OVERFLOW
            case (
                LibusbTransferStatus.COMPLETED
                | LibusbTransferStatus.ERROR
                | LibusbTransferStatus.CANCELLED
            ):
                return LibusbErrorCode.IO
            case unreachable:
                assert_never(unreachable)

    def _reap_async_slot(self, half: int, timeout_ms: int) -> None:
        slot = self._async_slots[half]
        if not slot.pending:
            return
        deadline: float | None = None
        while slot.completed.value == 0:
            if deadline is None:
                deadline = time.monotonic() + (timeout_ms / 1000.0)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                op = "libusb_bulk_out_async"
                raise LibUsbError(op, LibusbErrorCode.TIMEOUT)
            tv = self._step_timeval(remaining)
            rc = self._libusb.libusb_handle_events_timeout_completed(
                self._context,
                ctypes.byref(tv),
                ctypes.byref(slot.completed),
            )
            if rc < 0 and rc != LibusbErrorCode.INTERRUPTED:
                self._check_usb("libusb_handle_events_timeout_completed", rc)

        slot.pending = False
        if slot.status != LibusbTransferStatus.COMPLETED:
            op = "libusb_bulk_out_transfer"
            self._raise_usb_error(op, self._async_status_error_code(slot.status))
        if slot.actual_length != slot.expected_length:
            raise UsbBulkTransferError(
                _BULK_OUT_ENDPOINT,
                slot.expected_length,
                slot.actual_length,
            )

    def _wait_sram_fence(self, chunk_index: int, timeout_ms: int) -> None:
        deadline = time.monotonic() + (timeout_ms / 1000.0)
        ctrl_timeout = min(_CONTROL_TIMEOUT_MS, timeout_ms)
        while True:
            fence_u8 = self._control_read(
                0xE4,
                1,
                value=ASM24_FENCE_XDATA_ADDR,
                timeout=ctrl_timeout,
            )[0]
            # Modulo-256 unsigned lag allows at most 1 unconsumed chunk ahead of SDMA0.
            if ((chunk_index - fence_u8) & 0xFF) <= 1:
                return
            if time.monotonic() >= deadline:
                op = "asm24_fence_drain"
                raise LibUsbError(op, LibusbErrorCode.TIMEOUT)

    def _submit_h2d_chunk(
        self,
        chunk: Asm24H2dChunk,
        base_addr: int,
        xfer: "_Pointer[_LibusbTransfer]",
        callback: "Callable[[_Pointer[_LibusbTransfer]], None]",
        timeout_ms: int,
    ) -> None:
        half = chunk.index & 1
        slot_start = chunk.sram_offset // ASM24_SRAM_SLOT_SIZE
        slots = chunk.wire_size // ASM24_SRAM_SLOT_SIZE
        self._control_write(
            0xF2,
            value=chunk.wire_size // ASM24_SRAM_SECTOR_SIZE,
            index=(slot_start & 0xFF) | (slots << 8),
        )

        xfer_struct = xfer.contents
        xfer_struct.dev_handle = self._handle
        xfer_struct.flags = 0
        xfer_struct.endpoint = _BULK_OUT_ENDPOINT
        xfer_struct.type = LibusbTransferType.BULK
        xfer_struct.timeout = timeout_ms
        xfer_struct.buffer = ctypes.cast(
            base_addr + chunk.sram_offset,
            ctypes.POINTER(ctypes.c_ubyte),
        )
        xfer_struct.length = chunk.wire_size
        xfer_struct.callback = callback
        xfer_struct.user_data = half
        xfer_struct.num_iso_packets = 0

        slot = self._async_slots[half]
        slot.pending = True
        slot.completed.value = 0
        slot.status = LibusbTransferStatus.COMPLETED
        slot.actual_length = 0
        slot.expected_length = chunk.wire_size

        rc = self._libusb.libusb_submit_transfer(xfer)
        if rc < 0:
            slot.pending = False
            slot.completed.value = 1
            self._raise_usb_error("libusb_submit_transfer", rc)

    def sram_stream_write(
        self,
        data: ReadableBuffer,
        chunks: "Sequence[Asm24H2dChunk]",
        *,
        on_armed: "Callable[[], None]",
        timeout_ms: int = _POWER_TIMEOUT_MS,
    ) -> None:
        with self._transfer_lock:
            self._ensure_open()
            _require_positive_timeout(timeout_ms)
            with _open_byte_view(data, writable=False) as view:
                self._validate_h2d_chunks(chunks, view.nbytes)
                if not chunks:
                    return
                self._require_bulk_pipe_free("sram_stream_write")
                sram_stage_buf, sram_stage_mv = self._ensure_sram_stage_buffer()
                xfers, callback = self._ensure_async_transfers()
                base_addr = ctypes.addressof(sram_stage_buf)

                self._control_write(
                    0xE5,
                    value=ASM24_FENCE_XDATA_ADDR,
                    index=chunks[0].index & 0xFF,
                )
                on_armed()
                try:
                    for chunk in chunks:
                        half = chunk.index & 1
                        self._reap_async_slot(half, timeout_ms)

                        src_slice = view[chunk.offset : chunk.offset + chunk.size]
                        try:
                            sram_stage_mv[chunk.sram_offset : chunk.sram_offset + chunk.size] = (
                                src_slice
                            )
                        finally:
                            src_slice.release()

                        pad_start = chunk.sram_offset + chunk.size
                        pad_len = chunk.sentinel_offset - pad_start
                        if pad_len > 0:
                            ctypes.memset(base_addr + pad_start, 0, pad_len)
                        struct.pack_into("<I", sram_stage_mv, chunk.sentinel_offset, chunk.sentinel)

                        self._wait_sram_fence(chunk.index, timeout_ms)
                        self._submit_h2d_chunk(chunk, base_addr, xfers[half], callback, timeout_ms)

                    last_half = chunks[-1].index & 1
                    self._reap_async_slot(last_half ^ 1, timeout_ms)
                    self._reap_async_slot(last_half, timeout_ms)
                except BaseException as err:
                    self._cancel_and_reap_async_transfers(clear_halt=True)
                    if err.__traceback__ is not None:
                        traceback.clear_frames(err.__traceback__)
                    raise

    def sram_stream_read_into(
        self,
        buffer: WritableBuffer,
        chunks: "Sequence[Asm24D2hChunk]",
        *,
        on_armed: "Callable[[], None]",
        release_chunk: "Callable[[int], None]",
        timeout_ms: int = _BULK_READ_TIMEOUT_MS,
    ) -> int:
        with self._transfer_lock:
            self._ensure_open()
            _require_positive_timeout(timeout_ms)
            with _open_byte_view(buffer, writable=True) as view:
                self._validate_d2h_chunks(chunks, view.nbytes)
                if not chunks:
                    return 0
                self._require_bulk_pipe_free("sram_stream_read_into")
                sram_stage_buf, sram_stage_mv = self._ensure_sram_stage_buffer()

                self._control_write(
                    0xE5,
                    value=ASM24_FENCE_XDATA_ADDR,
                    index=chunks[0].index & 0xFF,
                )
                on_armed()
                try:
                    for chunk in chunks:
                        self._control_write(
                            0xF2,
                            value=(chunk.wire_size // ASM24_SRAM_SECTOR_SIZE) | 0x8000,
                            index=chunk.slot_count << 8,
                        )
                        release_chunk(chunk.index + 1)
                        try:
                            self._bulk_transfer_array(
                                _BULK_IN_ENDPOINT,
                                sram_stage_buf,
                                chunk.wire_size,
                                timeout_ms,
                            )
                        except (LibUsbError, UsbBulkTransferError):
                            self._clear_halt_if_connected(_BULK_IN_ENDPOINT)
                            raise

                        first_slice = sram_stage_mv[0 : chunk.first_size]
                        try:
                            view[chunk.offset : chunk.offset + chunk.first_size] = first_slice
                        finally:
                            first_slice.release()

                        if chunk.second_size > 0:
                            second_dst = chunk.offset + ASM24_H2D_CHUNK_SIZE
                            second_slice = sram_stage_mv[
                                ASM24_SRAM_HALF_SIZE : ASM24_SRAM_HALF_SIZE + chunk.second_size
                            ]
                            try:
                                view[second_dst : second_dst + chunk.second_size] = second_slice
                            finally:
                                second_slice.release()
                except BaseException as err:
                    if err.__traceback__ is not None:
                        traceback.clear_frames(err.__traceback__)
                    raise
                return view.nbytes

    @staticmethod
    def _validate_config_request(
        bus: int,
        device: int,
        function: int,
        offset: int,
        size: int,
    ) -> None:
        max_bus = 0xFF
        max_device = 0x1F
        max_function = 0x7
        max_offset = 0xFFF
        dword_size = 4
        if not 0 <= bus <= max_bus:
            msg = f"PCI bus must be in 0..255, got {bus}"
            raise PciConfigError(msg)
        if not 0 <= device <= max_device:
            msg = f"PCI device must be in 0..31, got {device}"
            raise PciConfigError(msg)
        if not 0 <= function <= max_function:
            msg = f"PCI function must be in 0..7, got {function}"
            raise PciConfigError(msg)
        if not 0 <= offset <= max_offset:
            msg = f"PCI config offset must be in 0..4095, got {offset}"
            raise PciConfigError(msg)
        if size not in (1, 2, dword_size):
            msg = f"PCI config size must be 1, 2, or 4 bytes, got {size}"
            raise PciConfigError(msg)
        if (offset & 0x3) + size > dword_size:
            msg = f"PCI config request at offset 0x{offset:X} with size {size} crosses a dword"
            raise PciConfigError(msg)

    def pci_config_read(
        self,
        bus: int,
        device: int,
        function: int,
        offset: int,
        size: int = 4,
    ) -> int:
        with self._transfer_lock:
            self._ensure_open()
            self._validate_config_request(bus, device, function, offset, size)
            format_type = 0x04 | int(bus > 0)
            address = (bus << 24) | (device << 19) | (function << 16) | offset
            value = self._pcie_request(format_type, address, None, size)
            if value is None:
                msg = "PCI config read did not return data"
                raise PciConfigError(msg)
            return value

    def pci_config_write(  # noqa: PLR0913, PLR0917
        self,
        bus: int,
        device: int,
        function: int,
        offset: int,
        value: int,
        size: int = 4,
    ) -> None:
        with self._transfer_lock:
            self._ensure_open()
            self._validate_config_request(bus, device, function, offset, size)
            if not 0 <= value < 1 << (8 * size):
                msg = f"Value 0x{value:X} does not fit in {size} bytes"
                raise PciConfigError(msg)
            format_type = 0x44 | int(bus > 0)
            address = (bus << 24) | (device << 19) | (function << 16) | offset
            self._pcie_request(format_type, address, value, size)

    def read_identity(self) -> PciIdentity:
        with self._transfer_lock:
            self._ensure_open()
            self.verify_link()
            identity = self.pci_config_read(4, 0, 0, 0)
            return PciIdentity(vendor_id=identity & 0xFFFF, device_id=identity >> 16)


# A process that lists USB devices holds each one open for a few milliseconds to read its
# name and serial number. An open that lands inside that window does not get the device to
# itself, and macOS then refuses to configure it as "not open", which libusb reports as
# NO_DEVICE. The device is still there, and opening it again a moment later works.
_OPEN_ATTEMPTS = 50
_OPEN_RETRY_SECONDS = 0.01


def _open_configured(
    libusb: _LibusbApi, device: "_Pointer[_LibusbDevice]"
) -> "_Pointer[_LibusbDeviceHandle]":
    """Open the device and select its configuration, trying again if another process had it."""
    for attempt in range(_OPEN_ATTEMPTS):
        handle = _HandlePointer()
        _check("libusb_open", libusb.libusb_open(device, ctypes.byref(handle)))
        code = libusb.libusb_set_configuration(handle, 1)
        if code == 0:
            return handle
        libusb.libusb_close(handle)
        if code != LibusbErrorCode.NO_DEVICE or attempt == _OPEN_ATTEMPTS - 1:
            break
        time.sleep(_OPEN_RETRY_SECONDS)
    operation = "libusb_set_configuration"
    raise LibUsbError(operation, code)


def open_usb_session(device_info: UsbDeviceInfo) -> UsbSession:
    libusb = _load_libusb()
    context = _ContextPointer()
    _check("libusb_init", libusb.libusb_init(ctypes.byref(context)))
    devices = _DeviceListPointer()
    handle = _HandlePointer()
    claimed = False
    session: UsbSession | None = None
    try:
        count = _check(
            "libusb_get_device_list",
            libusb.libusb_get_device_list(context, ctypes.byref(devices)),
        )
        selected: _Pointer[_LibusbDevice] | None = None
        for index in range(count):
            device = cast("_Pointer[_LibusbDevice]", devices[index])
            if (
                libusb.libusb_get_bus_number(device) == device_info.bus_number
                and libusb.libusb_get_device_address(device) == device_info.device_address
            ):
                selected = device
                break
        if selected is None:
            raise UsbDeviceNotFoundError(device_info)

        handle = _open_configured(libusb, selected)
        _check("libusb_claim_interface", libusb.libusb_claim_interface(handle, 0))
        claimed = True
        _check(
            "libusb_set_interface_alt_setting",
            libusb.libusb_set_interface_alt_setting(handle, 0, 0),
        )
        session = UsbSession(device_info, libusb, context, devices, handle)
        return session
    finally:
        if session is None:
            if claimed:
                with contextlib.suppress(LibUsbError):
                    _check(
                        "libusb_release_interface",
                        libusb.libusb_release_interface(handle, 0),
                    )
            if handle:
                libusb.libusb_close(handle)
            if devices:
                libusb.libusb_free_device_list(devices, 1)
            libusb.libusb_exit(context)


__all__ = [
    "ASM24_CQ_DMA_BASE",
    "ASM24_D2H_CHUNK_SIZE",
    "ASM24_FENCE_XDATA_ADDR",
    "ASM24_H2D_CHUNK_SIZE",
    "ASM24_SRAM_DMA_BASE",
    "ASM24_SRAM_HALF_SIZE",
    "ASM24_SRAM_SECTOR_SIZE",
    "ASM24_SRAM_SIZE",
    "ASM24_SRAM_SLOT_SIZE",
    "ASM24_SYS_DMA_BASE",
    "DEFAULT_PCIE_QUIET_S",
    "Asm24BulkDma",
    "Asm24D2hChunk",
    "Asm24H2dChunk",
    "BridgeDmaScratch",
    "DeviceDisconnectedError",
    "PciConfigError",
    "PciIdentity",
    "PciMemoryError",
    "PciTransport",
    "PcieCompletionError",
    "PcieLinkError",
    "PcieReplyOwedError",
    "PcieRequestError",
    "ReadableBuffer",
    "SramRingTransport",
    "UsbBulkTransferError",
    "UsbDeviceNotFoundError",
    "UsbSession",
    "UsbSessionClosedError",
    "UsbTransferError",
    "WritableBuffer",
    "asm24_sentinel",
    "open_usb_session",
    "plan_asm24_d2h_chunks",
    "plan_asm24_h2d_chunks",
]
