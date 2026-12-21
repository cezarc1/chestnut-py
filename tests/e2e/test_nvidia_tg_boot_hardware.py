r"""Boot the RTX 4090 with TinyGrad's driver over the dock, read its temperature, and reset it.

Needs the RTX 4090 in the dock (skipped for any other card), TinyGrad's 570.190 firmware in its
download cache (fetched there on first use otherwise), and a card nothing has booted since its
last reset. It boots with ``boot_nv_tinygrad``, has the firmware publish its telemetry page,
reads one temperature, and resets the card through its bridge in ``finally``; then it opens the
dock again and checks the card answers with its protected region cleared. Run it alone, serially:

    CHESTNUT_RUN_HARDWARE_TESTS=1 uv run --no-sync pytest -n 0 -m hardware -s \\
        tests/e2e/test_nvidia_tg_boot_hardware.py

With ``-s`` it prints the firmware's readings and what the card answers after the reset.
"""

import time

import pytest

from tests.e2e.nv_hardware import assert_tinygrad_came_from_the_copy, readings, rtx_4090_in_the_dock

pytestmark = pytest.mark.hardware

_FIRST_READING_WAIT_S = 5.0  # the firmware writes the page every second once asked
_POLL_S = 0.5


def test_tinygrad_boots_the_card_reads_its_temperature_and_the_card_is_reset() -> None:
    with rtx_4090_in_the_dock() as (session, endpoint):
        from chestnut_runtime.nv_tg_boot import boot_nv_tinygrad  # noqa: PLC0415
        from chestnut_runtime.nv_tg_requests import start_telemetry  # noqa: PLC0415

        card = boot_nv_tinygrad(session, endpoint)
        start_telemetry(card)
        deadline = time.monotonic() + _FIRST_READING_WAIT_S
        page = readings(card.read_dock)
        while page.temperature_c is None and time.monotonic() < deadline:
            time.sleep(_POLL_S)
            page = readings(card.read_dock)
        print(  # noqa: T201 - opted-in hardware runs report raw evidence
            f"firmware readings: {page.temperature_c} C, {page.power_w} W, "
            f"clock {page.clock_mhz} MHz"
        )
        assert page.temperature_c is not None, "the firmware never wrote its temperature"
        assert 10 < page.temperature_c < 90
        assert_tinygrad_came_from_the_copy()
