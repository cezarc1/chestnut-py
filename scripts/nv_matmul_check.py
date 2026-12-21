"""Multiply two random fp16 1024 x 1024 matrices on the RTX 4090 in the dock; check with NumPy.

Hardware: this opens the dock, boots the card (about 7 s), sets compute up (about 16 s), uploads
A and Bt, runs `gemm_f16_wmma_tiled` (C = A @ Bt.T, float32 accumulation, fp16 out), downloads C
and compares every element with NumPy within the spike's fp16 tolerance (one fp16 rounding,
float32 accumulation in the tensor cores' order, fp16's smallest subnormal step). `NvContext` is
used as a context manager, so the card is reset and the lock released on every way out. Run it
alone, with nothing else holding the dock, from the repository's root:

    uv run --no-sync python scripts/nv_matmul_check.py

The kernel is compiled first (Docker and `docker build -t chestnut-nvcc:12.8 docker/nvcc`), or
taken from the cache. It prints the sizes, the seconds of each step, the card's temperature and
power before and after, and the largest error; it exits 1 if any element is outside tolerance.
"""

import sys
import time
from collections.abc import Callable
from typing import TypeVar

import numpy as np

from chestnut_runtime.nv_context import NvContext
from chestnut_runtime.nv_kernels import KERNELS, compile_kernel

N = 1024  # M = N = K
KERNEL = "gemm_f16_wmma_tiled"
TILE, THREADS = 128, 256  # the kernel's contract (wmma_tiled.cuh): grid (N/128, M/128), 256
_F16_ROUNDING, _F32_ROUNDING, _F16_SUBNORMAL = 2.0**-10, 2.0**-24, 2.0**-24
_T = TypeVar("_T")


def _say(text: str) -> None:
    print(text, flush=True)  # noqa: T201 - a hardware check reports to its terminal


def _timed(what: str, step: Callable[[], _T]) -> _T:
    began = time.perf_counter()
    result = step()
    _say(f"{what}: {time.perf_counter() - began:.2f} s")
    return result


def _health(context: NvContext, when: str) -> None:
    gpu = context.read_telemetry().gpu
    temperature, power = (None, None) if gpu is None else (gpu.temperature_c, gpu.power_w)
    _say(f"card {when}: {temperature} C, {power} W")


def main() -> int:
    _timed(f"{KERNEL} compiled or cached", lambda: compile_kernel(KERNELS[KERNEL]))
    rng = np.random.default_rng(N)
    a = rng.standard_normal((N, N)).astype(np.float16)
    bt = rng.standard_normal((N, N)).astype(np.float16)  # B passed as Bt: N x K, row-major
    nan = np.full((N, N), np.nan, dtype=np.float16)  # an element the kernel misses stays NaN
    _say(f"A, Bt and C: {N} x {N} fp16, {a.nbytes} bytes each")
    with _timed("open (boot and compute set-up)", NvContext.open) as context:
        _health(context, "before")
        va_a, va_bt, va_c = (context.allocate(m.nbytes) for m in (a, bt, nan))

        def upload() -> None:
            for va, matrix in ((va_a, a), (va_bt, bt), (va_c, nan)):
                context.write_va(va, matrix.data)

        _timed("upload A, Bt and C's NaN", upload)
        _timed(
            f"launch {KERNEL}",
            lambda: context.launch(
                KERNEL,
                [va_c, va_a, va_bt, N, N, N],
                grid=(N // TILE, N // TILE, 1),
                block=(THREADS, 1, 1),
            ),
        )
        got = np.empty((N, N), dtype=np.float16)
        _timed("download C", lambda: context.read_va_into(va_c, got.data))
        _health(context, "after")
        closing = time.perf_counter()
    _say(f"closed (card reset, lock released): {time.perf_counter() - closing:.2f} s")
    a64, bt64 = a.astype(np.float64), bt.astype(np.float64)
    reference = a64 @ bt64.T
    accumulation = _F32_ROUNDING * (N + 2) * (np.abs(a64) @ np.abs(bt64).T)
    tolerance = _F16_ROUNDING * np.abs(reference) + accumulation + _F16_SUBNORMAL
    error = np.abs(got.astype(np.float64) - reference)
    wrong = int((~(error <= tolerance)).sum())  # NaN counts as wrong
    _say(
        f"largest error {float(np.nanmax(error)):.4g}, largest error / tolerance "
        f"{float(np.nanmax(error / tolerance)):.3g}, {int(np.isnan(error).sum())} NaN, "
        f"{wrong} of {N * N} outside tolerance"
    )
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())
