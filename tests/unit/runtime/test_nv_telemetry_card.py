"""Holding the RTX 4090 for telemetry: open, boot, sample and the reset on every way out.

The model card (``tests/fakes/nv_card.py``) stands in for the dock session and the card; the
dock read and the card search are replaced by what the rig gave. Nothing opens the dock.
"""

import functools
from pathlib import Path

import pytest

from chestnut_pci import PciIdentity
from chestnut_pci.pci import PciBdf
from chestnut_pci.usb import UsbDeviceInfo
from chestnut_runtime import nv_boot, nv_card_reset, nv_telemetry_card
from chestnut_runtime.device_lock import LockState, inspect_device_lock
from chestnut_runtime.nv_boot_report import NvBootProgress
from chestnut_runtime.nv_card import (
    NvBootError,
    NvBootStage,
    NvCloseInterruptedError,
    NvDockUnresponsiveError,
)
from chestnut_runtime.nv_dock_layout import TELEMETRY_PAGE
from chestnut_runtime.nv_gsp import NvGsp
from chestnut_runtime.nv_telemetry import NvStartStep, NvTelemetryError
from chestnut_runtime.nv_telemetry_card import NvTelemetryCard
from chestnut_runtime.supported_card import UnsupportedCardError
from tests.fakes.nv_card import FakeClock, FakeNvCard
from tests.unit.runtime.telemetry_samples import sample_dock
from tests.unit.runtime.test_nv_boot import FIRMWARE, interrupt_once, make_card
from tests.unit.runtime.test_nv_telemetry import idle_page

DEVICE = UsbDeviceInfo(0xADD1, 0x0001, 1, 2, "Chestnut Fake", serial_number="fake0001")


class Rig:
    """The model card behind the module's collaborators, and what each was asked."""

    def __init__(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, card: FakeNvCard | None = None
    ) -> None:
        self.card: FakeNvCard = card if card is not None else make_card()
        self.clock = FakeClock()
        self.lock_dir = tmp_path / "locks"
        self.searches = 0
        self.progress: list[NvBootProgress | NvStartStep] = []
        monkeypatch.setattr(nv_telemetry_card, "open_usb_session", lambda _device: self.card)
        monkeypatch.setattr(nv_telemetry_card, "open_pci_endpoint", self.find)
        monkeypatch.setattr(
            nv_telemetry_card, "read_chestnut_dock_telemetry", lambda *_a, **_k: sample_dock()
        )
        monkeypatch.setattr(nv_telemetry_card, "load_nv_firmware", lambda: FIRMWARE)
        monkeypatch.setattr(
            nv_telemetry_card,
            "boot_nv_gsp",
            functools.partial(nv_boot.boot_nv_gsp, clock=self.clock, sleep=self.clock.sleep),
        )

    def find(self, _session: object, **options: object) -> FakeNvCard:
        self.searches += 1
        check = options["check_endpoint"]
        assert callable(check)
        identity = PciIdentity(0x10DE, self.card.pci_ids >> 16, revision_id=0xA1)
        check(PciBdf(2, 0, 0), identity)
        return self.card

    def held(self) -> NvTelemetryCard:
        return NvTelemetryCard(
            DEVICE, lock_dir=self.lock_dir, clock=self.clock, sleep=self.clock.sleep
        )

    def lock_state(self) -> LockState:
        return inspect_device_lock(DEVICE, lock_dir=self.lock_dir).state


def test_open_boot_sample_and_close_resets_the_card_and_frees_the_dock(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    rig = Rig(monkeypatch, tmp_path)

    def firmware_writes_its_page(progress: NvBootProgress | NvStartStep) -> None:
        rig.progress.append(progress)
        if isinstance(progress, NvBootProgress) and progress.stage == NvBootStage.FIRMWARE_READY:
            rig.card.dock[TELEMETRY_PAGE : TELEMETRY_PAGE + len(idle_page())] = idle_page()

    with rig.held() as held:
        assert held.dock == sample_dock()
        assert rig.lock_state() is LockState.IN_USE
        before = rig.clock.now
        held.start(firmware_writes_its_page)
        assert rig.clock.now - before < 1.0  # a written page is not waited for
        gpu = held.sample()
        assert rig.card.resets == 0

    assert gpu.power_w == 52.3
    steps = [step for step in rig.progress if isinstance(step, NvStartStep)]
    assert steps == [
        NvStartStep.LOADING_FIRMWARE,
        NvStartStep.SETTING_UP_TELEMETRY,
        NvStartStep.WAITING_FOR_POWER,
    ]
    assert rig.progress[0] is NvStartStep.LOADING_FIRMWARE
    assert NvBootStage.FIRMWARE_READY in {
        step.stage for step in rig.progress if isinstance(step, NvBootProgress)
    }
    assert rig.card.resets == 1
    assert rig.card.closed
    assert rig.lock_state() is LockState.FREE


def test_a_page_not_yet_written_is_waited_for_three_seconds_at_most(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    rig = Rig(monkeypatch, tmp_path)

    with rig.held() as held:
        before = rig.clock.now
        held.start(rig.progress.append)
        waited = rig.clock.now - before
        assert held.sample().power_w is None  # still not written: shown as not available

    assert 3.0 <= waited < 3.75  # the bound, one poll past it, and the boot itself
    assert rig.card.resets == 1


@pytest.mark.parametrize("way_out", [KeyboardInterrupt, RuntimeError])
def test_ctrl_c_or_an_error_while_running_still_resets_the_card(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, way_out: type[BaseException]
) -> None:
    rig = Rig(monkeypatch, tmp_path)

    def run_then_stop() -> None:
        with rig.held() as held:
            held.start(rig.progress.append)
            raise way_out

    with pytest.raises(way_out):
        run_then_stop()

    assert rig.card.resets == 1
    assert rig.card.closed
    assert rig.lock_state() is LockState.FREE


def test_ctrl_c_during_the_boot_resets_the_card(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    rig = Rig(monkeypatch, tmp_path)

    def interrupt(progress: NvBootProgress | NvStartStep) -> None:
        if isinstance(progress, NvBootProgress) and (progress.fraction or 0) > 0.5:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt), rig.held() as held:
        held.start(interrupt)

    assert rig.card.resets == 1
    assert rig.card.closed


def test_a_firmware_that_does_not_start_is_reset_by_the_boot_and_not_again(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    rig = Rig(monkeypatch, tmp_path, make_card(booter_failures=2))

    with pytest.raises(NvBootError, match="booter failed"), rig.held() as held:
        held.start(rig.progress.append)

    assert (rig.card.boots, rig.card.resets) == (2, 2)
    assert rig.searches == 2  # opened, then found again after the first attempt's reset
    assert rig.card.closed
    assert rig.lock_state() is LockState.FREE


def test_a_telemetry_set_up_the_firmware_refuses_is_an_error_and_the_card_is_reset(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    rig = Rig(monkeypatch, tmp_path, make_card(request_status=0x57))

    with pytest.raises(NvTelemetryError, match="the root object"), rig.held() as held:
        held.start(rig.progress.append)

    assert rig.card.resets == 1


def test_another_nvidia_card_is_refused_before_anything_is_written(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    rig = Rig(monkeypatch, tmp_path, make_card(pci_ids=0x1E0710DE))

    with pytest.raises(
        UnsupportedCardError, match="NVIDIA card \\(Ampere, the RTX 30 series, or later\\)"
    ):
        rig.held().__enter__()

    assert rig.card.written == []
    assert rig.card.closed
    assert rig.lock_state() is LockState.FREE


class _FailingClose:
    def __init__(self, gsp: NvGsp) -> None:
        self.gsp = gsp

    def __getattr__(self, name: str) -> object:
        return getattr(self.gsp, name)

    def close(self) -> None:
        self.gsp.close()
        msg = "the card could not be put back"
        raise NvBootError(NvBootStage.RESET, msg)


def test_a_reset_that_fails_is_raised_after_the_dock_is_closed_and_marks_the_lock(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    rig = Rig(monkeypatch, tmp_path)
    booting = nv_telemetry_card.boot_nv_gsp
    monkeypatch.setattr(
        nv_telemetry_card, "boot_nv_gsp", lambda *a, **k: _FailingClose(booting(*a, **k))
    )

    with pytest.raises(NvBootError, match="could not be put back"), rig.held() as held:
        held.start(rig.progress.append)

    assert rig.card.closed
    assert rig.lock_state() is LockState.DIRTY


def test_the_dock_is_read_once_on_the_path_to_the_card_it_found(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    rig = Rig(monkeypatch, tmp_path)
    asked: list[dict[str, object]] = []

    def read_dock(_session: object, **options: object) -> object:
        asked.append(options)
        return sample_dock()

    monkeypatch.setattr(nv_telemetry_card, "read_chestnut_dock_telemetry", read_dock)
    with rig.held():
        pass

    assert asked == [{"endpoint": rig.card, "usb_device": DEVICE}]


def test_the_start_waits_until_the_page_holds_a_measured_power(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Seen on the card: the first write of the power section said 0 mW with a trusted stamp.
    rig = Rig(monkeypatch, tmp_path)
    at = slice(TELEMETRY_PAGE, TELEMETRY_PAGE + len(idle_page()))
    slept: list[float] = []

    def firmware_writes_zero_first(progress: NvBootProgress | NvStartStep) -> None:
        if isinstance(progress, NvBootProgress) and progress.stage == NvBootStage.FIRMWARE_READY:
            rig.card.dock[at] = idle_page(power_mw=0)

    def sleep(seconds: float) -> None:
        slept.append(seconds)
        rig.clock.sleep(seconds)
        if len(slept) == 2:  # the firmware's next write, half a second in
            rig.card.dock[at] = idle_page(power_mw=47_421)

    held = NvTelemetryCard(DEVICE, lock_dir=rig.lock_dir, clock=rig.clock, sleep=sleep)
    with held:
        held.start(firmware_writes_zero_first)
        assert held.sample().power_w == 47.421

    assert slept == [0.25, 0.25]
    assert rig.card.resets == 1


def test_a_dock_read_left_armed_leaves_the_card_alone_and_the_lock_marked(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    rig = Rig(monkeypatch, tmp_path)

    def run() -> None:
        with rig.held() as held:
            held.start(rig.progress.append)
            assert not held.needs_power_cycle
            rig.card.releases_stop = True
            with pytest.raises(NvTelemetryError, match="not released"):
                held.sample()
            assert held.needs_power_cycle
            raise NvTelemetryError(NvTelemetryError.__name__)

    # Closing fails, and its error (the dock needs a power-cycle) is the one raised.
    with pytest.raises(NvDockUnresponsiveError, match="power-cycle the dock") as failed:
        run()

    assert isinstance(failed.value.__context__, NvTelemetryError)
    assert rig.card.resets == 0
    assert rig.card.closed
    assert rig.lock_state() is LockState.DIRTY


def test_a_ctrl_c_that_stops_the_reset_is_an_error_and_the_dock_is_still_closed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    rig = Rig(monkeypatch, tmp_path)
    resets: list[int] = []

    def interrupted_reset(*_args: object, **_kwargs: object) -> None:
        resets.append(1)
        raise KeyboardInterrupt

    def run() -> None:
        with rig.held() as held:
            held.start(rig.progress.append)
            monkeypatch.setattr(nv_card_reset, "secondary_bus_reset", interrupted_reset)
            raise KeyboardInterrupt  # the first Ctrl-C; the second lands in the reset

    with pytest.raises(NvBootError, match="not reset"):
        run()

    assert resets == [1, 1, 1]  # started three times, stopped every time
    assert rig.card.resets == 0
    assert rig.card.closed
    assert rig.lock_state() is LockState.DIRTY


def test_a_ctrl_c_in_closing_the_dock_still_releases_the_lock(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    rig = Rig(monkeypatch, tmp_path)

    def interrupted_close() -> None:
        raise KeyboardInterrupt

    def run() -> None:
        with rig.held() as held:
            held.start(rig.progress.append)
            monkeypatch.setattr(rig.card, "close", interrupted_close)

    with pytest.raises(KeyboardInterrupt):
        run()

    assert rig.card.resets == 1  # the card was reset before the dock's close was stopped
    assert rig.lock_state() is LockState.FREE


def _running(rig: Rig, held: NvTelemetryCard) -> None:
    at = slice(TELEMETRY_PAGE, TELEMETRY_PAGE + len(idle_page()))

    def firmware_writes_its_page(progress: NvBootProgress | NvStartStep) -> None:
        if isinstance(progress, NvBootProgress) and progress.stage == NvBootStage.FIRMWARE_READY:
            rig.card.dock[at] = idle_page()

    held.start(firmware_writes_its_page)


def test_readings_whose_stamps_advance_stay_current(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    rig = Rig(monkeypatch, tmp_path)
    at = slice(TELEMETRY_PAGE, TELEMETRY_PAGE + len(idle_page()))

    with rig.held() as held:
        _running(rig, held)
        for second in range(1, 6):
            rig.clock.sleep(5.0)  # a slow loop: every reading still finds a new write
            rig.card.dock[at] = idle_page(stamp=1_000 + second * 1_000_000)
            assert held.sample().power_w == 52.3


def test_stamps_that_stand_still_for_two_seconds_are_still_current(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    rig = Rig(monkeypatch, tmp_path)

    with rig.held() as held:
        _running(rig, held)
        held.sample()
        rig.clock.sleep(2.0)
        assert held.sample().power_w == 52.3


def test_stamps_frozen_past_three_firmware_periods_are_not_shown_as_current(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    rig = Rig(monkeypatch, tmp_path)

    with rig.held() as held:
        _running(rig, held)
        held.sample()
        rig.clock.sleep(2.0)
        held.sample()
        rig.clock.sleep(1.5)
        with pytest.raises(NvTelemetryError, match="has not written its readings for 4 s"):
            held.sample()

    assert rig.card.resets == 1


def test_a_refusal_is_kept_when_closing_the_dock_after_it_also_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    rig = Rig(monkeypatch, tmp_path, make_card(pci_ids=0x1E0710DE))

    def failing_close() -> None:
        msg = "libusb_close failed"
        raise OSError(msg)

    monkeypatch.setattr(rig.card, "close", failing_close)

    with pytest.raises(UnsupportedCardError) as refused:
        rig.held().__enter__()

    assert any("libusb_close failed" in note for note in refused.value.__notes__)
    assert rig.lock_state() is LockState.DIRTY


def test_a_reset_done_again_after_a_ctrl_c_is_reported_and_leaves_the_lock_clean(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    rig = Rig(monkeypatch, tmp_path)
    stopped_once = interrupt_once(nv_card_reset.secondary_bus_reset)

    def run() -> None:
        with rig.held() as held:
            held.start(rig.progress.append)
            monkeypatch.setattr(nv_card_reset, "secondary_bus_reset", stopped_once)

    with pytest.raises(NvCloseInterruptedError):
        run()

    assert rig.card.resets == 1
    assert not rig.card.bus_held_in_reset
    assert rig.lock_state() is LockState.FREE
