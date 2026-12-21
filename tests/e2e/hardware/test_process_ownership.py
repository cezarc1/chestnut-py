import subprocess
import sys
import threading

_FIRST_PROCESS = """
import time
import torch
from chestnut_py import register_device
from chestnut_runtime import MemoryContext

with MemoryContext.open() as context:
    register_device(context)
    value = torch.ones(4, device="chestnut")
    print("CONTEXT_READY", flush=True)
    time.sleep(8)
    del value
"""

_SECOND_PROCESS = """
from chestnut_runtime import LibUsbError, MemoryContext, MemoryContextError

try:
    with MemoryContext.open():
        print("UNEXPECTED_SECOND_CONTEXT", flush=True)
except (LibUsbError, MemoryContextError) as error:
    print(f"EXPECTED_FAILURE={type(error).__name__}: {error}", flush=True)
"""


def test_second_process_cannot_open_live_adapter() -> None:
    first = subprocess.Popen(  # noqa: S603 - fixed interpreter and test-owned source
        [sys.executable, "-u", "-c", _FIRST_PROCESS],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    watchdog = threading.Timer(20.0, first.kill)
    watchdog.start()
    try:
        assert first.stdout is not None
        ready = first.stdout.readline()
        watchdog.cancel()
        assert "CONTEXT_READY" in ready, ready

        second = subprocess.run(  # noqa: S603 - fixed interpreter and test-owned source
            [sys.executable, "-c", _SECOND_PROCESS],
            check=False,
            capture_output=True,
            text=True,
            timeout=20,
        )
        assert second.returncode == 0, second.stdout + second.stderr
        assert "EXPECTED_FAILURE=" in second.stdout
        assert "UNEXPECTED_SECOND_CONTEXT" not in second.stdout
    finally:
        watchdog.cancel()
        first.stdout.close()
        try:
            first.wait(timeout=12)
        except subprocess.TimeoutExpired:
            first.kill()
            first.wait(timeout=10)
    assert first.returncode == 0
