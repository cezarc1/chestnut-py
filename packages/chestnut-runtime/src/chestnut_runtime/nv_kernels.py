"""The CUDA kernels NVIDIA compute runs, compiled by ``nvcc`` in Docker and cached on disk.

The packaged sources live in ``kernels/nv``; a caller's kernel brings its own text, which may
include the packaged headers. No compiled kernel is kept in git. ``compile_kernel`` returns the
cached ``.cubin`` when there is one (no Docker needed), and otherwise runs ``nvcc`` once in the
image ``docker/nvcc/Dockerfile`` builds, with no network, and caches what it wrote under the same
root as AMD's compiled kernels. The key covers everything that changes the output: the kernel's
source, every packaged header, AMD's ``chestnut_common.hip.h``, the image and the flags.

``amd_kernel`` makes a kernel of the text an AMD module builds (``generic_kernel_source``,
``reduce_kernel_source``, ...): that text unchanged after one ``#include`` of
``kernels/nv/chestnut_cuda_compat.cuh``, which maps what nvcc does not know, and with no declared
kinds: its parameters go to the launch as one block of bytes, the AMD packer's.

``KERNELS`` gives each kernel's parameters in order. The launch finds where each one goes in
constants buffer 0 from their kinds, and ``nv_launch.checked_cubin`` refuses any kernel, packaged
or a caller's, whose ``EIATTR_KPARAM_INFO`` records (nvcc's, in the cubin) disagree with those
places in count, offset or size.
"""

import hashlib
import os
import re
import shlex
import shutil
import subprocess
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from types import MappingProxyType

from chestnut_runtime.amd_compiler import kernel_cache_dir

KERNEL_DIR = Path(__file__).resolve().parent / "kernels" / "nv"
# The AMD kernels' own header, which their text includes; mounted beside the packaged ones.
AMD_HEADER = Path(__file__).resolve().parent / "kernels" / "chestnut_common.hip.h"
_COMPAT_HEADER = "chestnut_cuda_compat.cuh"
NVCC_IMAGE: str = "chestnut-nvcc:12.8"
NVCC_FLAGS: tuple[str, ...] = ("-arch=sm_89", "-cubin", "-O3")  # the RTX 4090 is sm_89
_NO_IMAGE = "No such image"  # what `docker run --pull never` says when the image is not built


class NvParam(StrEnum):
    PTR = "ptr"  # a card virtual address, 8 bytes
    U32 = "u32"
    I32 = "i32"


@dataclass(frozen=True, slots=True)
class NvKernelSource:
    """A CUDA kernel: ``source`` defines ``extern "C"`` entry ``name``.

    An empty ``source`` is the packaged ``kernels/nv/<name>.cu``.
    """

    name: str
    params: tuple[NvParam, ...]
    source: str = ""

    def __post_init__(self) -> None:
        # The name becomes a file name in nvcc's container and the symbol looked up in the cubin.
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", self.name):
            msg = f"a kernel's name must be a C identifier, got {self.name!r}"
            raise ValueError(msg)


def amd_kernel(name: str, amd_source: str) -> NvKernelSource:
    """AMD kernel text ``amd_source`` defining entry ``name``, for nvcc behind the header."""
    return NvKernelSource(name, (), f'#include "{_COMPAT_HEADER}"\n{amd_source}')


def _kernels(*kernels: NvKernelSource) -> Mapping[str, NvKernelSource]:
    return MappingProxyType({kernel.name: kernel for kernel in kernels})


_P, _U, _I = NvParam.PTR, NvParam.U32, NvParam.I32
_GEMM = (_P, _P, _P, _I, _I, _I)  # C, A, B, M, N, K
KERNELS: Mapping[str, NvKernelSource] = _kernels(
    NvKernelSource("fill_affine", (_P, _U)),  # out, n
    NvKernelSource("fill_random_f16", (_P, _U, _U)),  # out, n, seed
    NvKernelSource("fill_random_bf16", (_P, _U, _U)),
    NvKernelSource("gemm_f32_plain", _GEMM),
    NvKernelSource("gemm_f16_wmma", _GEMM),
    NvKernelSource("gemm_bf16_wmma", _GEMM),
    NvKernelSource("gemm_f16_wmma_tiled", _GEMM),
    NvKernelSource("gemm_bf16_wmma_tiled", _GEMM),
    NvKernelSource("xfer_pattern_fill", (_P, _U, _U, _U)),  # out, n, seed, base
    NvKernelSource("xfer_pattern_check", (_P, _P, _U, _U, _U)),  # data, result, n, seed, base
)


class NvKernelBuildError(RuntimeError):
    pass


def _build_command() -> str:
    return f"docker build -t {NVCC_IMAGE} docker/nvcc"


def _source(kernel: NvKernelSource) -> bytes:
    if kernel.source:
        return kernel.source.encode()
    if kernel.name not in KERNELS:
        msg = f"no NVIDIA kernel named {kernel.name!r}; the kernels are {', '.join(KERNELS)}"
        raise NvKernelBuildError(msg)
    return (KERNEL_DIR / f"{kernel.name}.cu").read_bytes()


def kernel_cache_key(kernel: NvKernelSource) -> str:
    digest = hashlib.sha256()
    files = [(f"{kernel.name}.cu", _source(kernel))]
    files += [(path.name, path.read_bytes()) for path in sorted(KERNEL_DIR.glob("*.cuh"))]
    files += [(AMD_HEADER.name, AMD_HEADER.read_bytes())]
    for file_name, text in files:
        digest.update(f"{file_name}\0{len(text)}\0".encode())
        digest.update(text)
    digest.update("\0".join((NVCC_IMAGE, *NVCC_FLAGS)).encode())
    return digest.hexdigest()


def compile_kernel(kernel: NvKernelSource) -> bytes:
    """Return the kernel's ``.cubin``: from the cache, or compiled once by ``nvcc`` in Docker."""
    name = kernel.name
    cached = kernel_cache_dir() / "nv" / f"{name}-{kernel_cache_key(kernel)}.cubin"
    if cached.is_file():
        return cached.read_bytes()
    docker = shutil.which("docker")
    if docker is None:
        msg = (
            f"compiling {name} needs Docker, and `docker` is not on PATH: install Docker, then "
            f"build the compiler image from the repository's root with `{_build_command()}`"
        )
        raise NvKernelBuildError(msg)
    with tempfile.TemporaryDirectory() as out:
        # The source goes beside the output, so the packaged directories stay read-only; nvcc
        # finds the packaged headers and AMD's through -I. A packaged kernel compiles to the same
        # bytes.
        (Path(out) / f"{name}.cu").write_bytes(_source(kernel))
        command = [docker, "run", "--rm", "--network", "none", "--pull", "never"]
        command += ["--user", f"{os.getuid()}:{os.getgid()}", "-e", "HOME=/tmp"]
        command += ["-v", f"{KERNEL_DIR}:/src:ro", "-v", f"{AMD_HEADER.parent}:/amd:ro"]
        command += ["-v", f"{out}:/out", NVCC_IMAGE, "nvcc", *NVCC_FLAGS]
        command += ["-o", f"/out/{name}.cubin", "-I/src", "-I/amd", f"/out/{name}.cu"]
        run = subprocess.run(command, capture_output=True, text=True, check=False)  # noqa: S603
        if run.returncode:
            if _NO_IMAGE in run.stderr:
                msg = (
                    f"the compiler image {NVCC_IMAGE} is not built ({run.stderr.strip()}): "
                    f"build it from the repository's root with `{_build_command()}`"
                )
                raise NvKernelBuildError(msg)
            # Docker's own failures (a stopped daemon) and nvcc's come back the same way.
            msg = (
                f"compiling {name}.cu: `{shlex.join(command)}` exited {run.returncode}: "
                f"{run.stderr.strip()}"
            )
            raise NvKernelBuildError(msg)
        cubin = (Path(out) / f"{name}.cubin").read_bytes()
    cached.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=cached.parent, delete=False) as part:
        part.write(cubin)
    Path(part.name).replace(cached)  # whole or absent, for a process reading at the same time
    return cubin
