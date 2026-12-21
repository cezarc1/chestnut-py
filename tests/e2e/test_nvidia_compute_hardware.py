r"""Compute on the RTX 4090 in the dock: set-up, then CUDA kernels checked against NumPy.

The spike's levels, smallest first, each on its own boot and each ending with the card reset
(``tests/e2e/nv_hardware.py``): L1 ``fill_affine`` over 1,024 values, on three boots; L2
``gemm_f32_plain`` at 64 x 64 x 64; L3 ``gemm_f16_wmma`` at 256 x 256 x 256. Inputs go in and
results come out through the memory window (``poke`` and ``peek``), which is slow, so the sizes
are small on purpose. ``check`` reads the card's temperature before and after every launch and
stops the test at 80 C. Every element of every output is compared.

Needs what the boot's hardware test needs, and the kernels compiled: build the compiler image
(``docker build -t chestnut-nvcc:12.8 docker/nvcc``) or have them cached. Each kernel is compiled
before the dock is opened. Run alone, serially:

    CHESTNUT_RUN_HARDWARE_TESTS=1 uv run --no-sync pytest -n 0 -m hardware -s \\
        tests/e2e/test_nvidia_compute_hardware.py

With ``-s`` it prints the temperature around each launch, the values read back or the error
against NumPy, and what the card answers after its reset.
"""

from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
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

pytestmark = pytest.mark.hardware

N = 1024
SENTINEL = 0xA5A5A5A5
GEMM_F32 = 64
GEMM_F16 = 256
_F32_ROUNDING = 2.0**-24
_F16_ROUNDING = 2.0**-10

ReadDock = Callable[[int], bytes]


@contextmanager
def _compute_with(kernel: str) -> Generator[tuple["NvLauncher", "NvQueue", ReadDock]]:
    """Boot the card, set compute and its queue up, load ``kernel``; reset on the way out.

    One queue a boot, as ``NvContext`` makes it: on the transfer ring (``NvTransfer``, which
    binds the copy engine) for its ring path, which a flush of one never takes.
    """
    compile_kernel(
        KERNELS[kernel]
    )  # before the dock is opened: a missing image fails here, not mid-boot
    with rtx_4090_in_the_dock() as (session, endpoint):
        from chestnut_runtime.nv_launch import NvLauncher  # noqa: PLC0415 - loads TinyGrad
        from chestnut_runtime.nv_queue import NvQueue  # noqa: PLC0415
        from chestnut_runtime.nv_tg_boot import boot_nv_tinygrad  # noqa: PLC0415
        from chestnut_runtime.nv_transfer import NvTransfer  # noqa: PLC0415

        card = boot_nv_tinygrad(session, endpoint)
        compute = NvLauncher(card)
        compute.load(kernel)
        yield compute, NvQueue(compute, NvTransfer(compute)), card.read_dock
        assert_tinygrad_came_from_the_copy()


def _launch_checked(  # noqa: PLR0913 - a launch and what it is checked with
    compute: "NvLauncher",
    queue: "NvQueue",
    read_dock: ReadDock,
    kernel: str,
    args: Sequence[int],
    *,
    grid: tuple[int, int, int],
    block: tuple[int, int, int],
) -> None:
    """Launch with the card's health checked, and its temperature printed, before and after.

    A launch is a flush of one through the boot's ``NvQueue``, as ``NvContext.launch`` sends it.
    """
    for when in ("before", "after"):
        if when == "after":
            queue.enqueue(kernel, args, grid=grid, block=block)
            queue.flush()
        compute.check()
        page = readings(read_dock)
        print(f"{when} {kernel}: {page.temperature_c} C, {page.power_w} W")  # noqa: T201


def _upload(compute: "NvLauncher", array: npt.NDArray[np.generic]) -> "NvAlloc":
    made = compute.alloc(array.nbytes)
    compute.poke(made.paddr, array.tobytes())
    return made


@pytest.mark.parametrize("boot", [1, 2, 3])
def test_l1_fill_affine_writes_every_one_of_1024_values(boot: int) -> None:
    with _compute_with("fill_affine") as (compute, queue, read_dock):
        out = _upload(compute, np.full(N, SENTINEL, dtype=np.uint32))
        before = np.frombuffer(compute.peek(out.paddr, N * 4), dtype=np.uint32)
        assert (before == SENTINEL).all(), "the sentinel did not read back: the check means nothing"
        grid, block = (N // 256, 1, 1), (256, 1, 1)
        _launch_checked(
            compute, queue, read_dock, "fill_affine", [out.va, N], grid=grid, block=block
        )
        got = np.frombuffer(compute.peek(out.paddr, N * 4), dtype=np.uint32)
    want = (np.arange(N, dtype=np.uint64) * 3 + 7).astype(np.uint32)
    wrong = np.flatnonzero(got != want)
    print(  # noqa: T201 - opted-in hardware runs report raw evidence
        f"boot {boot}: out[0:4] {got[:4].tolist()}, out[1020:1024] {got[-4:].tolist()}, "
        f"{len(wrong)} wrong, {int((got == SENTINEL).sum())} still the sentinel"
    )
    assert len(wrong) == 0


def _report(error: npt.NDArray[np.float64], tolerance: npt.NDArray[np.float64]) -> None:
    worst = float(np.nanmax(error / tolerance)) if np.isfinite(error).any() else float("nan")
    print(  # noqa: T201 - opted-in hardware runs report raw evidence
        f"max error {float(np.nanmax(error)):.3g}, max error / tolerance {worst:.3g}, "
        f"{int(np.isnan(error).sum())} not written (NaN)"
    )


def test_l2_gemm_f32_plain_matches_numpy_at_64() -> None:
    m = n = k = GEMM_F32
    rng = np.random.default_rng(GEMM_F32)
    a = rng.standard_normal((m, k), dtype=np.float32)
    b = rng.standard_normal((k, n), dtype=np.float32)
    with _compute_with("gemm_f32_plain") as (compute, queue, read_dock):
        c = _upload(compute, np.full((m, n), np.nan, dtype=np.float32))
        args = [c.va, _upload(compute, a).va, _upload(compute, b).va, m, n, k]
        grid, block = (-(-n // 16), -(-m // 16), 1), (16, 16, 1)
        _launch_checked(compute, queue, read_dock, "gemm_f32_plain", args, grid=grid, block=block)
        got = np.frombuffer(compute.peek(c.paddr, m * n * 4), dtype=np.float32).reshape(m, n)
    a64, b64 = a.astype(np.float64), b.astype(np.float64)
    # A float32 sum of k products in order is within (k + 2) roundings of sum |a*b|.
    tolerance = _F32_ROUNDING * (k + 2) * (np.abs(a64) @ np.abs(b64)) + 1e-30
    error = np.abs(got.astype(np.float64) - a64 @ b64)
    _report(error, tolerance)
    assert (error <= tolerance).all()


def test_l3_gemm_f16_wmma_matches_numpy_within_fp16_tolerance_at_256() -> None:
    m = n = k = GEMM_F16
    rng = np.random.default_rng(GEMM_F16 + 1)
    a = rng.standard_normal((m, k)).astype(np.float16)
    bt = rng.standard_normal((n, k)).astype(np.float16)  # B passed as Bt: N x K, row-major
    with _compute_with("gemm_f16_wmma") as (compute, queue, read_dock):
        c = _upload(compute, np.full((m, n), np.nan, dtype=np.float16))
        args = [c.va, _upload(compute, a).va, _upload(compute, bt).va, m, n, k]
        grid, block = (n // 16, m // 16, 1), (32, 1, 1)  # one warp per 16 x 16 tile
        _launch_checked(compute, queue, read_dock, "gemm_f16_wmma", args, grid=grid, block=block)
        got = np.frombuffer(compute.peek(c.paddr, m * n * 2), dtype=np.float16).reshape(m, n)
    a64, bt64 = a.astype(np.float64), bt.astype(np.float64)
    reference = a64 @ bt64.T
    # One rounding to fp16 (taken as a whole ulp), float32 accumulation in the tensor cores'
    # order, and fp16's smallest subnormal step: the spike's tolerance (kernels/reference.py).
    accumulation = _F32_ROUNDING * (k + 2) * (np.abs(a64) @ np.abs(bt64).T)
    tolerance = _F16_ROUNDING * np.abs(reference) + accumulation + 2.0**-24
    error = np.abs(got.astype(np.float64) - reference)
    _report(error, tolerance)
    assert (error <= tolerance).all()
