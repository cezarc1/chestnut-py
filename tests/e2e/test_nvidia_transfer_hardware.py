r"""Transfers through the dock's ring on the RTX 4090: 64 MiB, then 1 GiB, each way, verified.

Each size is one boot, ending with the card reset (``tests/e2e/nv_hardware.py``):

* up: the transfer pattern (``kernels/nv/xfer_pattern.cuh``) is uploaded and checked on the card
  by ``xfer_pattern_check``, first with the wrong seed (every word must count as wrong: the check
  ran and counts) and then with the right one (no word may be wrong);
* down: ``xfer_pattern_fill`` writes the pattern on the card, its first page is read back through
  the memory window, and the download is compared word for word on the Mac;
* odd spans: 300,001 bytes at an odd address and 1 byte, up and back, compared on the Mac.

``check`` and the firmware's readings are taken before and after. Each direction prints its
MB/s (10^6 bytes) and must reach ``UP_MB_S`` and ``DOWN_MB_S``: the spike moved 1 GiB at 131 MB/s
up and 38 to 48 down on the same card and dock. The kernels must be compiled or cached.

Run alone, serially, 64 MiB first; the 1 GiB run is marked ``slow``:

    CHESTNUT_RUN_HARDWARE_TESTS=1 uv run --no-sync pytest -n 0 -m 'hardware and not slow' -s \\
        tests/e2e/test_nvidia_transfer_hardware.py
    CHESTNUT_RUN_HARDWARE_TESTS=1 uv run --no-sync pytest -n 0 -m 'hardware and slow' -s \\
        tests/e2e/test_nvidia_transfer_hardware.py
"""

import time
from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
import pytest

from chestnut_runtime.nv_kernels import KERNELS, compile_kernel
from tests.e2e.nv_hardware import assert_tinygrad_came_from_the_copy, readings, rtx_4090_in_the_dock

if TYPE_CHECKING:
    from chestnut_runtime.nv_compute import NvAlloc
    from chestnut_runtime.nv_launch import NvLauncher
    from chestnut_runtime.nv_queue import NvQueue
    from chestnut_runtime.nv_transfer import NvTransfer

pytestmark = pytest.mark.hardware

UP_SEED, DOWN_SEED = 0x5EED0003, 0x5EED0004  # the spike's X3 and X4
UP_MB_S, DOWN_MB_S = 100.0, 30.0  # below the spike's 131 and 38 to 48: a regression, not noise
_CHUNK_WORDS = 1 << 24  # the pattern is made and compared 64 MiB at a time
_NO_WORD = 0xFFFFFFFF


def _mix32(x: npt.NDArray[np.uint32]) -> npt.NDArray[np.uint32]:
    """xfer_pattern.cuh's mix32 ("lowbias32"), wrapping at 32 bits, in place."""
    x ^= x >> np.uint32(16)
    x *= np.uint32(0x7FEB352D)
    x ^= x >> np.uint32(15)
    x *= np.uint32(0x846CA68B)
    x ^= x >> np.uint32(16)
    return x


def pattern(seed: int, start: int, count: int) -> npt.NDArray[np.uint32]:
    """Words ``start`` to ``start + count`` of the pattern: mix32(g ^ mix32(seed ^ 0x9E3779B9))."""
    key = _mix32(np.array([(seed ^ 0x9E3779B9) & _NO_WORD], dtype=np.uint32))[0]
    words = np.arange(start, start + count, dtype=np.uint64).astype(np.uint32)
    words ^= key
    return _mix32(words)


def _whole(seed: int, words: int) -> npt.NDArray[np.uint32]:
    out = np.empty(words, dtype=np.uint32)
    for at in range(0, words, _CHUNK_WORDS):
        out[at : at + _CHUNK_WORDS] = pattern(seed, at, min(_CHUNK_WORDS, words - at))
    return out


def _timed(what: str, nbytes: int, move: Callable[[], None]) -> float:
    began = time.perf_counter()
    move()
    seconds = time.perf_counter() - began
    speed = nbytes / 1e6 / seconds
    rounds = -(-nbytes // 0x18000)
    print(f"{what}: {nbytes >> 20} MiB in {rounds} rounds, {seconds:.2f} s, {speed:.1f} MB/s")  # noqa: T201
    return speed


def _health(compute: "NvLauncher", read_dock: Callable[[int], bytes], when: str) -> None:
    compute.check()  # on the bus, below 80 C, its readings moving
    page = readings(read_dock)
    print(f"{when}: {page.temperature_c} C, {page.power_w} W")  # noqa: T201


def _launch(queue: "NvQueue", kernel: str, args: list[int], words: int) -> None:
    """Launch as ``NvContext.launch`` does, a flush of one: 256 threads a block over ``words``."""
    queue.enqueue(kernel, args, grid=(-(-words // 256), 1, 1), block=(256, 1, 1))
    queue.flush()


def _up(
    compute: "NvLauncher", queue: "NvQueue", transfer: "NvTransfer", buffer: "NvAlloc", words: int
) -> float:
    """Upload the pattern, check it on the card with the wrong seed and then the right one."""
    data = _whole(UP_SEED, words)
    speed = _timed("upload", 4 * words, lambda: transfer.upload(buffer.va, data.data))
    result = compute.alloc(0x1000)

    def check_on_card(seed: int) -> tuple[int, int]:
        compute.poke(result.paddr, np.array([0, _NO_WORD], dtype=np.uint32).tobytes())
        args = [buffer.va, result.va, words, seed, 0]
        _launch(queue, "xfer_pattern_check", args, words)
        wrong, first = np.frombuffer(compute.peek(result.paddr, 8), dtype=np.uint32)
        return int(wrong), int(first)

    control, (wrong, first) = check_on_card(UP_SEED ^ 1), check_on_card(UP_SEED)
    print(  # noqa: T201
        f"on the card: the wrong seed counted {control[0]} of {words} words wrong (first "
        f"{control[1]}); the right seed {wrong} wrong (first {first:#x})"
    )
    assert control == (words, 0), "the check kernel did not count the wrong seed's words"
    assert (wrong, first) == (0, _NO_WORD)
    return speed


def _down(
    compute: "NvLauncher", queue: "NvQueue", transfer: "NvTransfer", buffer: "NvAlloc", words: int
) -> float:
    """Fill the pattern on the card, download it and compare every word on the Mac."""
    _launch(queue, "xfer_pattern_fill", [buffer.va, words, DOWN_SEED, 0], words)
    head = np.frombuffer(compute.peek(buffer.paddr, 0x1000), dtype=np.uint32)
    assert (head == pattern(DOWN_SEED, 0, 0x400)).all(), "the fill did not write the pattern"
    back = np.empty(words, dtype=np.uint32)
    speed = _timed("download", 4 * words, lambda: transfer.download(buffer.va, back.data))
    wrong = 0
    for at in range(0, words, _CHUNK_WORDS):
        got = back[at : at + _CHUNK_WORDS]
        wrong += int((got != pattern(DOWN_SEED, at, len(got))).sum())
    print(f"on the Mac: {wrong} of {words} words wrong")  # noqa: T201
    assert wrong == 0
    return speed


def _odd_spans(compute: "NvLauncher", transfer: "NvTransfer", buffer: "NvAlloc") -> None:
    """300,001 bytes at an odd address (a short last round) and 1 byte, up and back."""
    odd = np.random.default_rng(300_001).integers(0, 256, 300_001, dtype=np.uint8).tobytes()
    odd_back, one_back = bytearray(len(odd)), bytearray(1)
    transfer.upload(buffer.va + 3, odd)
    transfer.download(buffer.va + 3, memoryview(odd_back))
    window = compute.peek(buffer.paddr + 3, len(odd))
    transfer.upload(buffer.va + 0x100001, b"\x7e")
    transfer.download(buffer.va + 0x100001, memoryview(one_back))
    print(  # noqa: T201
        f"odd spans: 300,001 bytes at +3 back {'identical' if odd_back == odd else 'DIFFERENT'}, "
        f"through the window {'identical' if window == odd else 'DIFFERENT'}; 1 byte {one_back!r}"
    )
    assert (bytes(odd_back), window, bytes(one_back)) == (odd, odd, b"\x7e")


@pytest.mark.parametrize(
    "mib", [64, pytest.param(1024, marks=pytest.mark.slow)], ids=["64 MiB", "1 GiB"]
)
def test_upload_and_download_through_the_ring_are_exact(mib: int) -> None:
    for kernel in ("xfer_pattern_check", "xfer_pattern_fill"):
        compile_kernel(KERNELS[kernel])  # before the dock is opened: a missing image fails here
    with rtx_4090_in_the_dock() as (session, endpoint):
        from chestnut_runtime.nv_launch import NvLauncher  # noqa: PLC0415 - loads TinyGrad
        from chestnut_runtime.nv_queue import NvQueue  # noqa: PLC0415
        from chestnut_runtime.nv_tg_boot import boot_nv_tinygrad  # noqa: PLC0415
        from chestnut_runtime.nv_transfer import NvTransfer  # noqa: PLC0415

        card = boot_nv_tinygrad(session, endpoint)
        compute = NvLauncher(card)
        compute.load("xfer_pattern_check")
        compute.load("xfer_pattern_fill")
        transfer = NvTransfer(compute)
        queue = NvQueue(compute, transfer)  # one a boot, as NvContext makes it
        buffer = compute.alloc(mib << 20)
        _health(compute, card.read_dock, "before")
        up = _up(compute, queue, transfer, buffer, mib << 18)
        down = _down(compute, queue, transfer, buffer, mib << 18)
        _odd_spans(compute, transfer, buffer)
        _health(compute, card.read_dock, "after")
        assert_tinygrad_came_from_the_copy()
    assert up >= UP_MB_S, f"upload at {up:.1f} MB/s"
    assert down >= DOWN_MB_S, f"download at {down:.1f} MB/s"
