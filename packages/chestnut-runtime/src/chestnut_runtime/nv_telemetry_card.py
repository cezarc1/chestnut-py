"""An RTX 4090 in the dock, held for telemetry: the lock, the session, the firmware, the page.

``chestnut-smi`` uses this for the one NVIDIA card it reads. Entering takes the device's
lock, opens the dock, routes it to the card (any card but the RTX 4090 is refused before
anything is written to it) and reads the dock once, so the dock and the card's identity are
known at once. ``start`` boots the firmware (about 7 s; task 3's ``boot_nv_gsp``, with its
one reset and retry) and sets up the telemetry page; ``sample`` reads it. Leaving, whatever
the reason (a normal end, Ctrl-C, an error), closes the firmware handle, which puts the card's
settings back and resets it, so the card is never left running firmware.

``hold_rtx_4090`` (the lock, the dock, the card, one read of the dock) and ``let_go`` (every
step of putting the card back, then the lock) are shared with ``nv_context.NvContext``.
"""

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Self

from chestnut_pci import PciEndpoint, open_pci_endpoint
from chestnut_pci.telemetry import ChestnutDockTelemetry, read_chestnut_dock_telemetry
from chestnut_pci.usb_session import open_usb_session
from chestnut_runtime.device_lock import DeviceLock
from chestnut_runtime.gpu_telemetry import GpuTelemetry
from chestnut_runtime.nv_boot import boot_nv_gsp
from chestnut_runtime.nv_boot_report import NvBootProgress
from chestnut_runtime.nv_card import (
    NVIDIA_VENDOR_ID,
    NvCloseInterruptedError,
    NvDockUnresponsiveError,
)
from chestnut_runtime.nv_firmware import load_nv_firmware
from chestnut_runtime.nv_telemetry import (
    FIRST_WRITE_WAIT_S,
    POLL_PERIOD_MS,
    NvStartStep,
    NvTelemetryError,
    NvTelemetrySource,
)
from chestnut_runtime.supported_card import refuse_unsupported_telemetry_card

if TYPE_CHECKING:
    from chestnut_pci.usb import UsbDeviceInfo
    from chestnut_pci.usb_session import UsbSession
    from chestnut_runtime.nv_gsp import NvGsp

_FIRST_WRITE_POLL_S = 0.25
# The firmware writes the temperature and power sections every period. If neither stamp has
# moved for longer than three periods, it has stopped writing, and the page's values are old.
STALE_AFTER_S = 3 * POLL_PERIOD_MS / 1000


def _has_power(gpu: GpuTelemetry) -> bool:
    return gpu.power_w is not None


class NvTelemetryCard:
    """The RTX 4090's telemetry, from opening the dock to the reset that ends it."""

    def __init__(
        self,
        device: "UsbDeviceInfo",
        *,
        lock_dir: str | Path | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._device = device
        self._lock_dir = lock_dir
        self._clock, self._sleep = clock, sleep
        self._lock: DeviceLock | None = None
        self._session: UsbSession | None = None
        self._endpoint: PciEndpoint | None = None
        self._gsp: NvGsp | None = None
        self._source: NvTelemetrySource | None = None
        self._dock: ChestnutDockTelemetry | None = None
        self._clean = True
        self._stamps: tuple[int, int] | None = None
        self._stamps_moved_at = 0.0

    @property
    def dock(self) -> ChestnutDockTelemetry:
        """The dock and the card in it, as read once on opening, before the firmware ran."""
        if self._dock is None:
            msg = "the card is not open"
            raise RuntimeError(msg)
        return self._dock

    @property
    def needs_power_cycle(self) -> bool:
        """Whether a read of the dock's memory was left armed: then only a power-cycle helps."""
        return self._session is not None and self._session.sram_read_armed > 0

    def __enter__(self) -> Self:
        held = hold_rtx_4090(self._device, lock_dir=self._lock_dir)
        self._lock, self._session, self._endpoint, self._dock = (
            held.lock,
            held.session,
            held.endpoint,
            held.dock,
        )
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def start(self, progress: Callable[[NvBootProgress | NvStartStep], None]) -> None:
        """Boot the firmware, set up its telemetry page, and wait up to 3 s for a measured power.

        If the wait runs out, the readings go on without power (shown as not available).
        ``progress`` hears each step: the firmware's loading (a download on first use), each
        boot stage, the page's set-up and the wait.

        A boot that fails twice has already reset the card; its error is raised as it is.
        """
        session, endpoint = self._session, self._endpoint
        if session is None or endpoint is None:
            msg = "the card is not open"
            raise RuntimeError(msg)

        def reopen() -> PciEndpoint:
            self._endpoint = open_pci_endpoint(
                session,
                vendor_id=NVIDIA_VENDOR_ID,
                check_endpoint=refuse_unsupported_telemetry_card,
            )
            return self._endpoint

        progress(NvStartStep.LOADING_FIRMWARE)
        firmware = load_nv_firmware()
        try:
            self._gsp = gsp = boot_nv_gsp(
                session, endpoint, reopen=reopen, firmware=firmware, progress=progress
            )
        except NvDockUnresponsiveError:
            self._clean = False
            raise
        progress(NvStartStep.SETTING_UP_TELEMETRY)
        source = NvTelemetrySource(gsp)
        source.start()
        self._source = source
        progress(NvStartStep.WAITING_FOR_POWER)
        deadline = self._clock() + FIRST_WRITE_WAIT_S
        while not _has_power(source.sample()) and self._clock() < deadline:
            self._sleep(_FIRST_WRITE_POLL_S)

    def sample(self) -> GpuTelemetry:
        """Read the telemetry page once.

        Raises ``NvTelemetryError`` when the read fails, or when neither the temperature nor
        the power stamp has moved for more than ``STALE_AFTER_S``: the firmware has stopped
        writing, and the values on the page are not current.
        """
        if self._source is None:
            msg = "the firmware's telemetry is not started"
            raise RuntimeError(msg)
        gpu = self._source.sample()
        page = gpu.nvidia
        stamps = (0, 0) if page is None else (page.temperature_stamp, page.power_stamp)
        now = self._clock()
        if stamps != self._stamps:
            self._stamps, self._stamps_moved_at = stamps, now
        elif now - self._stamps_moved_at > STALE_AFTER_S:
            msg = (
                f"the card's firmware has not written its readings for "
                f"{now - self._stamps_moved_at:.0f} s, so it may have stopped: they are not "
                "shown as current"
            )
            raise NvTelemetryError(msg)
        return gpu

    def close(self) -> None:
        """Reset the card if its firmware ran, close the dock, hand the lock back (``let_go``)."""
        gsp, self._gsp, self._source = self._gsp, None, None
        session, self._session = self._session, None
        lock, self._lock = self._lock, None
        steps = [step.close for step in (gsp, session) if step is not None]
        let_go(lock, steps, clean=self._clean)


@dataclass(frozen=True, slots=True)
class HeldRtx4090:
    """The RTX 4090 in the dock, held: lock, session, place on the bus, the dock as first read."""

    lock: DeviceLock
    session: "UsbSession"
    endpoint: PciEndpoint
    dock: ChestnutDockTelemetry


def hold_rtx_4090(device: "UsbDeviceInfo", *, lock_dir: str | Path | None = None) -> HeldRtx4090:
    """Take the device's lock, open the dock, route it to the card and read the dock once.

    Any card but the RTX 4090 is refused before anything is written to it. A failure closes
    the dock and hands the lock back before it is raised.
    """
    lock = DeviceLock.acquire(device, lock_dir=lock_dir)
    session = None
    try:
        session = open_usb_session(device)
        endpoint = open_pci_endpoint(
            session, vendor_id=NVIDIA_VENDOR_ID, check_endpoint=refuse_unsupported_telemetry_card
        )
        dock = read_chestnut_dock_telemetry(session, endpoint=endpoint, usb_device=device)
    except BaseException as failure:
        try:
            let_go(lock, [] if session is None else [session.close], clean=True)
        except BaseException as cleanup:  # noqa: BLE001 - the first failure is the one raised
            failure.add_note(f"closing after it: {type(cleanup).__name__}: {cleanup}")
        raise
    return HeldRtx4090(lock=lock, session=session, endpoint=endpoint, dock=dock)


def let_go(lock: DeviceLock | None, steps: Sequence[Callable[[], None]], *, clean: bool) -> None:
    """Run every step of putting the card back (the reset, closing the dock), then free the lock.

    Every step is tried, even after a Ctrl-C in an earlier one. A failure is raised once the
    lock is released, which is then left marked, as a crash would leave it; an error is raised
    before a Ctrl-C (it says the card may not be reset), and the others are added to it as
    notes. A Ctrl-C alone, after which every step finished, leaves the lock clean (``clean``
    allowing) and is raised as it is.
    """
    failures: list[BaseException] = []
    for step in steps:
        try:
            step()
        except BaseException as failure:  # noqa: BLE001 - every step runs; raised below
            failures.append(failure)
    # A close a Ctrl-C interrupted and that then finished left the card reset: no error.
    errors = [
        failure
        for failure in failures
        if isinstance(failure, Exception) and not isinstance(failure, NvCloseInterruptedError)
    ]
    if lock is not None:
        try:
            lock.release(clean=clean and not errors)
        except OSError as error:
            failures.append(error)
            errors.append(error)
    if failures:
        first = errors[0] if errors else failures[0]  # an error, then the interruption
        for later in failures:
            if later is not first:
                first.add_note(f"also: {type(later).__name__}: {later}")
        raise first


__all__ = [
    "FIRST_WRITE_WAIT_S",
    "STALE_AFTER_S",
    "HeldRtx4090",
    "NvStartStep",
    "NvTelemetryCard",
    "hold_rtx_4090",
    "let_go",
]
