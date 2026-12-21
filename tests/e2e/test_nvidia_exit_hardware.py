r"""A process that uses the RTX 4090 and exits without closing leaves the card reset.

On 2026-12-20, commit ``0367f45``, PyTorch's lazy first use (``torch.arange(8, device=
"chestnut")``, a multiply, ``.cpu()``) in a process that then exited left the card booted (the
next open refused it, WPR2 0x05FF2E00) and the device lock marked. ``nv_context`` now closes, at
interpreter exit, every context its process opened and left open.

A child process makes that lazy first use and exits without closing. The parent then checks,
from outside: the child exited 0 with the right numbers and no warning from the exit close; the
device lock is free and clean (not marked as a crash leaves it); and the card's WPR2 reads 0,
so it was reset and a fresh open will boot it. ``rtx_4090_in_the_dock`` resets the card again
when it lets go, whatever happened, a child that timed out included. Skipped with no dock, or
with any card but the RTX 4090.
Run alone:

    CHESTNUT_RUN_HARDWARE_TESTS=1 uv run --no-sync pytest -n 0 -m hardware -s \
        tests/e2e/test_nvidia_exit_hardware.py
"""

import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

from chestnut_pci.usb import discover_usb_devices
from chestnut_runtime.device_lock import LockState, inspect_device_lock
from chestnut_runtime.nv_card import NV_PFB_PRI_MMU_WPR2_ADDR_HI
from tests.e2e.nv_hardware import rtx_4090_in_the_dock

pytestmark = pytest.mark.hardware

_ROOT = Path(__file__).resolve().parents[2]
_CHILD = """
    import torch
    import chestnut_py
    x = torch.arange(8, dtype=torch.float32, device="chestnut")
    print((x * 2 + 1).cpu().tolist())
    print(type(chestnut_py.current_context()).__name__)
    # no close: the interpreter's exit must put the card back
"""


def test_a_process_that_exits_without_closing_leaves_the_card_reset_and_the_lock_clean() -> None:
    devices = discover_usb_devices()
    if not devices:
        pytest.skip("no Chestnut dock is connected")
    with rtx_4090_in_the_dock() as (session, endpoint):  # skips any other card
        wpr2 = session.pcie_peek_u32(endpoint.bar(0).base + NV_PFB_PRI_MMU_WPR2_ADDR_HI)
        print(f"before: WPR2 0x{wpr2:08X} (reset on letting go)")  # noqa: T201
    began = time.perf_counter()
    wpr2, lock = None, None
    # A child that times out is killed (subprocess.run waits for it); the card is reset anyway.
    try:
        child = subprocess.run(  # noqa: S603 - fixed interpreter and test-owned source
            [sys.executable, "-c", textwrap.dedent(_CHILD)],
            check=False,
            capture_output=True,
            text=True,
            cwd=_ROOT,
            timeout=300,
        )
        print(f"child: exit {child.returncode} in {time.perf_counter() - began:.1f} s")  # noqa: T201
        print(child.stdout)  # noqa: T201
        print(child.stderr)  # noqa: T201
        lock = inspect_device_lock(devices[0])
        print(f"lock after the child: {lock.state}")  # noqa: T201
    finally:
        with rtx_4090_in_the_dock() as (session, endpoint):  # resets the card on letting go
            wpr2 = session.pcie_peek_u32(endpoint.bar(0).base + NV_PFB_PRI_MMU_WPR2_ADDR_HI)
            print(f"after the child: WPR2 0x{wpr2:08X}")  # noqa: T201
    assert child.returncode == 0
    assert child.stdout.split("\n")[:2] == [
        "[1.0, 3.0, 5.0, 7.0, 9.0, 11.0, 13.0, 15.0]",
        "NvMemoryContext",
    ]
    assert "could not be closed at exit" not in child.stderr
    assert lock is not None
    assert lock.state is LockState.FREE, "the child left the lock marked"
    assert wpr2 == 0, "the child's exit left the card booted"
