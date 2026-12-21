"""``chestnut-smi`` with the RTX 4090: the table at once, the status line, readings, the reset.

A fake stands in for ``NvTelemetryCard``; it records what was asked of it. Nothing opens
the dock.
"""

from collections.abc import Callable
from pathlib import Path
from typing import Self

import pytest
from typing_extensions import override

from chestnut_pci import PciIdentity
from chestnut_pci.pci import PciBdf, PciRollbackError
from chestnut_pci.telemetry import ChestnutDockTelemetry
from chestnut_pci.usb import UsbDeviceInfo
from chestnut_pci.usb_session import PcieLinkError
from chestnut_runtime import _cli, smi
from chestnut_runtime.gpu_telemetry import GpuTelemetry
from chestnut_runtime.nv_boot_report import NvBootProgress
from chestnut_runtime.nv_card import (
    NvBootError,
    NvBootStage,
    NvCloseInterruptedError,
    NvDockUnresponsiveError,
)
from chestnut_runtime.nv_telemetry import NvStartStep, NvTelemetryError
from chestnut_runtime.smi_snapshot import (
    nvidia_firmware_starting,
    nvidia_snapshot,
)
from chestnut_runtime.supported_card import UnsupportedCardError
from tests.unit.runtime.test_smi import NOW, VIEWER, rtx_4090_dock, rtx_4090_idle

DEVICE = UsbDeviceInfo(0xADD1, 0x0001, 1, 2, "Chestnut Fake", serial_number="fake0001")
PLAIN_STATUS = (
    "NVIDIA GeForce RTX 4090: starting firmware (about 7 s; a boot attempt gives up after "
    "15 s, and a failed one is tried once more)\n"
)


class FakeCard:
    """Stands in for ``NvTelemetryCard``: what it does at each step, and what it was asked."""

    def __init__(
        self,
        *,
        open_error: Exception | None = None,
        start_error: BaseException | None = None,
        sample_errors: dict[int, BaseException] | None = None,
        close_error: BaseException | None = None,
    ) -> None:
        self.open_error, self.start_error, self.close_error = open_error, start_error, close_error
        self.sample_errors = sample_errors or {}
        self.events: list[str] = []
        self.samples = 0
        self.advance: Callable[[float], None] = lambda _seconds: None
        self.needs_power_cycle = False

    @property
    def dock(self) -> ChestnutDockTelemetry:
        return rtx_4090_dock()

    def __enter__(self) -> Self:
        if self.open_error is not None:
            raise self.open_error
        self.events.append("open")
        return self

    def __exit__(self, *_exc: object) -> None:
        self.events.append("close")
        if self.close_error is not None:
            raise self.close_error

    def start(self, progress: Callable[[NvBootProgress | NvStartStep], None]) -> None:
        self.events.append("start")
        progress(NvStartStep.LOADING_FIRMWARE)
        progress(NvBootProgress(NvBootStage.CARD_SETUP))
        self.advance(4.0)
        progress(NvBootProgress(NvBootStage.STREAMING_IMAGE, 0.37))
        self.advance(3.2)
        progress(NvBootProgress(NvBootStage.FIRMWARE_READY))
        if self.start_error is not None:
            raise self.start_error
        progress(NvStartStep.SETTING_UP_TELEMETRY)
        progress(NvStartStep.WAITING_FOR_POWER)

    def sample(self) -> GpuTelemetry:
        self.samples += 1
        self.events.append("sample")
        error = self.sample_errors.get(self.samples)
        if error is not None:
            raise error
        return rtx_4090_idle()


class NvidiaRun:
    """Run ``chestnut-smi`` with the RTX 4090 in the dock."""

    def __init__(self, card: FakeCard, *, live: bool = False, terminal: bool = True) -> None:
        self.card = card
        self.live = live  # standard error is a terminal
        self.terminal = terminal  # standard output is a terminal
        self.out: list[str] = []
        self.err: list[str] = []
        self.sleeps: list[float] = []
        self.opened: list[UsbDeviceInfo] = []
        self.clock = NOW
        self.stop_after = 3
        card.advance = self._advance

    def _advance(self, seconds: float) -> None:
        self.clock += seconds

    def read(self, _timeout: float) -> None:
        raise smi.NvidiaCardFound(DEVICE)

    def open(self, device: UsbDeviceInfo) -> FakeCard:
        self.opened.append(device)
        return self.card

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.clock += seconds
        if len(self.sleeps) >= self.stop_after:
            raise KeyboardInterrupt

    def __call__(self, *argv: str) -> int:
        return smi.run(
            argv,
            read=self.read,
            out=self.out.append,
            err=self.err.append,
            sleep=self.sleep,
            now=lambda: self.clock,
            nvidia=self.open,
            live=self.live,
            terminal=self.terminal,
        )

    @property
    def text(self) -> str:
        return "".join(self.out)


def _tables(text: str) -> list[str]:
    """Split the output into its tables, each from its date line."""
    lines = text.splitlines(keepends=True)
    starts = [i - 2 for i, line in enumerate(lines) if line.startswith("| CHESTNUT-SMI")]
    return ["".join(lines[a:b]) for a, b in zip(starts, [*starts[1:], len(lines)], strict=True)]


def test_the_table_comes_at_once_then_one_plain_status_line_then_the_readings() -> None:
    run = NvidiaRun(FakeCard())

    assert run() == 0

    starting, running = _tables(run.text)
    assert starting == smi.render_table(
        nvidia_snapshot(
            rtx_4090_dock(), None, source=VIEWER, taken_at=NOW, why=nvidia_firmware_starting()
        ),
        now=NOW,
    )
    assert "| N/A   33C    P8             52W /  450W |" in running
    assert "firmware is starting" not in running
    # Not a terminal: one plain line, no in-place updates.
    assert run.err == [PLAIN_STATUS]
    assert run.opened == [DEVICE]
    assert run.card.events == ["open", "start", "sample", "close"]


def test_on_a_terminal_the_status_line_is_updated_in_place_and_ends_with_the_outcome() -> None:
    run = NvidiaRun(FakeCard(), live=True)

    assert run() == 0

    line = "\r\x1b[KNVIDIA GeForce RTX 4090: starting firmware "
    assert run.err == [
        line + "(0 s)",
        line + "(loading firmware, 0 s)",
        line + "(card setup, 0 s of up to 15 s)",
        line + "(streaming image 37 %, 4 s of up to 15 s)",
        line + "(firmware ready, 7 s of up to 15 s)",
        line + "(setting up telemetry, 7 s)",
        line + "(waiting for the first power reading, up to 3 s)",
        "\r\x1b[KNVIDIA GeForce RTX 4090: firmware running after 7 s\n",
    ]
    assert len(_tables(run.text)) == 2


def test_a_firmware_that_does_not_start_keeps_the_identity_says_why_and_fails() -> None:
    error = NvBootError(NvBootStage.SECOND_LOADER, "the booter failed: mailbox 0x00000BAD")
    run = NvidiaRun(FakeCard(start_error=error), live=True)

    assert run() == 9

    _starting, failed = _tables(run.text)
    assert "NVIDIA GeForce RTX 4090" in failed
    assert "| N/A   N/A    N/A            N/A /   N/A |" in failed
    assert "Error: The card's firmware did not start: NVIDIA boot, second loader: the" in failed
    assert "Fix: Run chestnut-smi again: the card was reset." in failed
    assert run.err[-1] == "\r\x1b[KNVIDIA GeForce RTX 4090: firmware did not start after 7 s\n"
    assert run.card.events == ["open", "start", "close"]


def test_a_dock_that_stops_answering_is_named_for_a_power_cycle() -> None:
    error = NvDockUnresponsiveError(NvBootStage.CLOSING, "the dock answers nothing")
    run = NvidiaRun(FakeCard(start_error=error))

    assert run() == 9

    assert "Fix: Power-cycle the dock (switch its power off and on), then run" in run.text
    assert "the card was reset" not in run.text


def test_a_telemetry_set_up_the_firmware_refuses_is_a_failure_to_start() -> None:
    error = NvTelemetryError("setting up the telemetry page failed at the root object: refused")
    run = NvidiaRun(FakeCard(start_error=error))

    assert run() == 9

    assert "Error: The card's firmware did not start: setting up the telemetry page" in run.text
    assert run.card.events[-1] == "close"


def test_looping_keeps_the_firmware_running_and_ctrl_c_resets_the_card() -> None:
    run = NvidiaRun(FakeCard())

    assert run("-l", "1") == 0

    assert len(_tables(run.text)) == 4  # starting, then one a second until Ctrl-C
    assert run.sleeps == [1.0, 1.0, 1.0]
    assert run.card.events == ["open", "start", "sample", "sample", "sample", "close"]
    assert run.err == [PLAIN_STATUS]


def test_a_read_that_fails_mid_run_shows_why_ends_with_an_error_and_resets_the_card() -> None:
    error = NvTelemetryError("reading the telemetry page failed: the read was not released")
    run = NvidiaRun(FakeCard(sample_errors={2: error}))

    assert run("-l", "1") == 9

    *_, failed = _tables(run.text)
    assert "Error: The card's telemetry stopped: reading the telemetry page failed: the" in failed
    assert "| N/A   N/A    N/A            N/A /   N/A |" in failed
    assert run.card.events[-1] == "close"


def test_an_unexpected_error_still_resets_the_card_on_its_way_out() -> None:
    run = NvidiaRun(FakeCard(sample_errors={1: RuntimeError("a bug")}))

    with pytest.raises(RuntimeError, match="a bug"):
        run()

    assert run.card.events[-1] == "close"


def test_a_script_gets_rows_and_no_starting_table() -> None:
    run = NvidiaRun(FakeCard())

    assert run("--query-gpu=name,temperature.gpu,power.draw,pstate", "--format=csv") == 0

    assert run.text == (
        "name, temperature.gpu, power.draw [W], pstate\nNVIDIA GeForce RTX 4090, 33, 52.30 W, P8\n"
    )
    assert run.err == [PLAIN_STATUS]


def test_a_script_gets_no_row_when_the_firmware_does_not_start() -> None:
    error = NvBootError(NvBootStage.WAITING_FOR_FIRMWARE, "gave up after 15 s")
    run = NvidiaRun(FakeCard(start_error=error))

    assert run("--query-gpu=power.draw", "--format=csv,noheader") == 9

    assert run.text == ""
    assert run.err == [PLAIN_STATUS, "The card's firmware did not start: " + str(error) + "\n"]


def test_the_list_waits_for_nothing_but_the_card() -> None:
    run = NvidiaRun(FakeCard())

    assert run("-L") == 0

    assert run.text == "GPU 0: NVIDIA GeForce RTX 4090 (UUID: N/A)\n"
    assert run.card.events == ["open", "close"]
    assert run.err == []


def test_a_card_that_cannot_be_opened_is_an_error_with_the_reason() -> None:
    refusal = UnsupportedCardError(PciBdf(2, 0, 0), PciIdentity(0x10DE, 0x1E07))
    run = NvidiaRun(FakeCard(open_error=refusal))

    assert run() == 9

    assert run.out == []
    assert run.err == [f"{refusal}\n"]
    assert "an NVIDIA card (Ampere, the RTX 30 series, or later)" in run.err[0]


def test_a_reset_that_fails_after_the_readings_is_an_error() -> None:
    error = NvBootError(NvBootStage.RESET, "the card could not be put back: no answer")
    run = NvidiaRun(FakeCard(close_error=error))

    assert run() == 9

    assert len(_tables(run.text)) == 2
    assert run.err[-1] == f"Putting the card back failed: {error}\n"


def test_ctrl_c_while_the_firmware_starts_ends_the_status_line_and_resets_the_card() -> None:
    run = NvidiaRun(FakeCard(start_error=KeyboardInterrupt()), live=True)

    assert run() == 0

    assert run.err[-1] == "\r\x1b[KNVIDIA GeForce RTX 4090: firmware did not start after 7 s\n"
    assert run.card.events == ["open", "start", "close"]


def test_output_that_is_not_a_terminal_gets_only_the_result() -> None:
    run = NvidiaRun(FakeCard(), terminal=False)

    assert run() == 0

    (running,) = _tables(run.text)
    assert "| N/A   33C    P8             52W /  450W |" in running
    assert "firmware is starting" not in run.text
    assert run.err == [PLAIN_STATUS]


def test_output_that_is_not_a_terminal_gets_only_the_failed_table_when_the_start_fails() -> None:
    error = NvBootError(NvBootStage.SECOND_LOADER, "the booter failed: mailbox 0x00000BAD")
    run = NvidiaRun(FakeCard(start_error=error), terminal=False)

    assert run() == 9

    (failed,) = _tables(run.text)
    assert "Error: The card's firmware did not start: NVIDIA boot, second loader" in failed
    assert "firmware is starting" not in run.text


def test_a_loop_into_a_pipe_prints_one_table_a_reading_and_no_starting_table() -> None:
    run = NvidiaRun(FakeCard(), terminal=False)

    assert run("-l", "1") == 0

    assert len(_tables(run.text)) == 3
    assert "firmware is starting" not in run.text


def test_output_to_a_file_gets_only_the_result(tmp_path: Path) -> None:
    run = NvidiaRun(FakeCard(), live=True, terminal=True)
    target = tmp_path / "smi.txt"

    assert run("-f", str(target)) == 0

    assert run.out == []
    (running,) = _tables(target.read_text())
    assert "P8" in running
    # Standard error is still a terminal, so the status line is still live there.
    assert run.err[-1] == "\r\x1b[KNVIDIA GeForce RTX 4090: firmware running after 7 s\n"


def test_a_read_left_armed_in_the_dock_asks_for_a_power_cycle_not_a_rerun() -> None:
    card = FakeCard(
        sample_errors={1: NvTelemetryError("reading the telemetry page failed: not released")}
    )
    card.needs_power_cycle = True
    run = NvidiaRun(card)

    assert run() == 9

    assert "Fix: Power-cycle the dock (switch its power off and on), then run" in run.text
    assert "the card was reset" not in run.text


def test_ctrl_c_then_a_reset_that_did_not_finish_is_never_a_clean_exit() -> None:
    error = NvBootError(NvBootStage.RESET, "the card at 0000:02:00.0 was not reset")
    run = NvidiaRun(FakeCard(close_error=error))

    assert run("-l", "1") == 9  # the loop ends with Ctrl-C, the reset with an error

    assert run.err[-1] == f"Putting the card back failed: {error}\n"


def test_a_lock_that_cannot_be_released_is_reported_not_a_traceback() -> None:
    error = PermissionError(13, "Permission denied", "the device lock")
    run = NvidiaRun(FakeCard(close_error=error))

    assert run() == 9

    assert run.err[-1] == f"Putting the card back failed: {error}\n"


_RTX_4090_ID = PciIdentity(0x10DE, 0x2684, revision_id=0xA1)
_RTX_2080_TI_ID = PciIdentity(0x10DE, 0x1E07, revision_id=0xA1)


def _refused_by_the_compute_path(monkeypatch: pytest.MonkeyPatch, open_error: Exception) -> None:
    """Make the compute path's open fail with ``open_error``, as ``take_reading`` raises it."""

    def take_reading(_devices: object, **_kwargs: object) -> None:
        result = _cli.TelemetryResult(status=_cli.CheckStatus.FAIL, summary=str(open_error))
        raise _cli.UnreadableError(result) from open_error

    monkeypatch.setattr("chestnut_pci.usb.discover_usb_devices", lambda: (DEVICE,))
    monkeypatch.setattr(_cli, "take_reading", take_reading)


@pytest.mark.parametrize(
    "open_error",
    [
        UnsupportedCardError(PciBdf(2, 0, 0), _RTX_4090_ID),
        PciRollbackError(
            UnsupportedCardError(PciBdf(2, 0, 0), _RTX_4090_ID), (PcieLinkError(0x00),)
        ),
    ],
    ids=["refused", "refused, and the bridges could not be put back"],
)
def test_the_rtx_4090_refused_by_the_compute_path_is_handed_to_its_telemetry(
    monkeypatch: pytest.MonkeyPatch, open_error: Exception
) -> None:
    _refused_by_the_compute_path(monkeypatch, open_error)

    with pytest.raises(smi.NvidiaCardFound) as found:
        smi.read_snapshot(2.0)

    assert found.value.device == DEVICE


def test_another_nvidia_card_refused_by_the_compute_path_stays_an_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    refusal = UnsupportedCardError(PciBdf(2, 0, 0), _RTX_2080_TI_ID)
    _refused_by_the_compute_path(monkeypatch, refusal)

    with pytest.raises(smi.SmiError) as caught:
        smi.read_snapshot(2.0)

    assert caught.value.code == 9
    assert "an NVIDIA card (Ampere, the RTX 30 series, or later)" in str(caught.value)


def test_main_reads_the_rtx_4090_end_to_end_through_the_conversion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _refused_by_the_compute_path(monkeypatch, UnsupportedCardError(PciBdf(2, 0, 0), _RTX_4090_ID))
    card = FakeCard()
    out: list[str] = []

    code = smi.run(
        [],
        read=smi.read_snapshot,
        out=out.append,
        err=lambda _text: None,
        sleep=lambda _seconds: None,
        now=lambda: NOW,
        nvidia=lambda _device: card,
    )

    assert code == 0
    assert "| N/A   33C    P8             52W /  450W |" in "".join(out)
    assert card.events == ["open", "start", "sample", "close"]


class _RetriedCard(FakeCard):
    """A first attempt that fails at its deadline, then a second one."""

    @override
    def start(self, progress: Callable[[NvBootProgress | NvStartStep], None]) -> None:
        self.events.append("start")
        progress(NvBootProgress(NvBootStage.CARD_SETUP))
        self.advance(15.0)
        progress(NvBootProgress(NvBootStage.RESET))
        self.advance(1.5)
        progress(NvBootProgress(NvBootStage.CARD_SETUP, attempt=2))
        self.advance(2.0)
        progress(NvBootProgress(NvBootStage.STREAMING_IMAGE, 0.5, attempt=2))


def test_each_boot_attempt_counts_against_its_own_deadline() -> None:
    run = NvidiaRun(_RetriedCard(), live=True)

    assert run() == 0

    line = "\r\x1b[KNVIDIA GeForce RTX 4090: starting firmware "
    assert run.err[1:5] == [
        line + "(card setup, 0 s of up to 15 s)",
        line + "(card reset, 15 s of up to 15 s)",
        line + "(card setup (attempt 2), 0 s of up to 15 s)",
        line + "(streaming image 50 % (attempt 2), 2 s of up to 15 s)",
    ]
    assert run.err[-1] == "\r\x1b[KNVIDIA GeForce RTX 4090: firmware running after 18 s\n"


def test_a_close_a_ctrl_c_interrupted_but_finished_says_so_and_fails() -> None:
    error = NvCloseInterruptedError(
        NvBootStage.CLOSING,
        "KeyboardInterrupt stopped putting the card back; every step was then finished and "
        "the card at 0000:02:00.0 was reset",
    )
    run = NvidiaRun(FakeCard(close_error=error))

    assert run("-l", "1") == 9

    assert run.err[-1] == f"Putting the card back was interrupted: {error}\n"
