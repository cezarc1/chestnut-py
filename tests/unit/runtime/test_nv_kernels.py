"""CUDA kernel sources, their compile by ``nvcc`` in Docker, and the disk cache.

Docker is replaced by a script on ``PATH`` that answers as ``docker run`` would, except in the
last test, which compiles for real once ``docker build -t chestnut-nvcc:12.8 docker/nvcc`` has
made the image (it skips until then). Nothing here opens the dock.
"""

import shutil
import struct
import subprocess
from pathlib import Path

import pytest

from chestnut_runtime import nv_kernels
from chestnut_runtime.nv_kernels import (
    KERNEL_DIR,
    KERNELS,
    NVCC_IMAGE,
    NvKernelBuildError,
    NvKernelSource,
    NvParam,
    compile_kernel,
    kernel_cache_key,
)

BUILD_COMMAND = "docker build -t chestnut-nvcc:12.8 docker/nvcc"
_EM_CUDA = 190  # ELF e_machine of a CUDA binary
_FAKE_DOCKER = r"""#!/bin/sh
# Answers `docker run ... -v <dir>:/out ... nvcc ... -o /out/<name>.cubin ... /out/<name>.cu`
# as nvcc would, and keeps the source it was given beside its log.
echo "$@" >> "${0%/*}/calls"
[ -n "$FAKE_DOCKER_FAIL" ] && { echo "$FAKE_DOCKER_FAIL" >&2; exit 125; }
out=""; target=""; prev=""
for arg in "$@"; do
  case "$arg" in *:/out) out="${arg%:/out}";; esac
  [ "$prev" = "-o" ] && target="${arg#/out/}"
  prev="$arg"
done
printf '\177ELF compiled %s' "$target" > "$out/$target"
# The source nvcc was given (the last argument); PATH holds only this script, so no `cp`.
while IFS= read -r line || [ -n "$line" ]; do printf '%s\n' "$line"; done \
  < "$out/${arg#/out/}" > "${0%/*}/source.cu"
"""


@pytest.fixture
def cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    directory = tmp_path / "cache"
    monkeypatch.setenv("CHESTNUT_KERNEL_CACHE_DIR", str(directory))
    return directory


@pytest.fixture
def fake_docker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Put a ``docker`` alone on ``PATH``; return the file its calls are logged to."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    script = bin_dir / "docker"
    script.write_text(_FAKE_DOCKER)
    script.chmod(0o755)
    monkeypatch.setenv("PATH", str(bin_dir))
    return bin_dir / "calls"


def _no_docker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    empty = tmp_path / "empty-bin"
    empty.mkdir(exist_ok=True)
    monkeypatch.setenv("PATH", str(empty))


@pytest.fixture
def sources(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Copy the kernel sources for a test to change."""
    directory = tmp_path / "nv"
    shutil.copytree(KERNEL_DIR, directory)
    monkeypatch.setattr(nv_kernels, "KERNEL_DIR", directory)
    return directory


def test_every_kernel_has_its_source_and_the_sources_have_no_compiled_files() -> None:
    assert set(KERNELS) == {
        "fill_affine",
        "fill_random_f16",
        "fill_random_bf16",
        "gemm_f32_plain",
        "gemm_f16_wmma",
        "gemm_bf16_wmma",
        "gemm_f16_wmma_tiled",
        "gemm_bf16_wmma_tiled",
        "xfer_pattern_fill",
        "xfer_pattern_check",
    }
    assert all(KERNELS[name].name == name for name in KERNELS)
    shipped = {path.name for path in KERNEL_DIR.iterdir()}
    assert shipped == {f"{name}.cu" for name in KERNELS} | {
        "fill_random.cuh",
        "wmma_simple.cuh",
        "wmma_tiled.cuh",
        "xfer_pattern.cuh",
        "chestnut_cuda_compat.cuh",  # what AMD kernel text needs under nvcc (nv_kernels.amd_kernel)
    }


def test_the_cache_key_follows_source_headers_image_and_flags(
    sources: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = kernel_cache_key(KERNELS["fill_affine"])
    assert kernel_cache_key(KERNELS["fill_affine"]) == first
    (sources / "fill_affine.cu").write_bytes((sources / "fill_affine.cu").read_bytes())
    assert kernel_cache_key(KERNELS["fill_affine"]) == first  # rewritten, same bytes: same key
    assert kernel_cache_key(KERNELS["gemm_f32_plain"]) != first

    source = sources / "fill_affine.cu"
    original = source.read_bytes()
    source.write_bytes(original + b"\n")
    assert kernel_cache_key(KERNELS["fill_affine"]) != first
    source.write_bytes(original)

    header = sources / "wmma_tiled.cuh"  # every header beside the kernel counts
    header.write_bytes(header.read_bytes() + b"// changed\n")
    changed_header = kernel_cache_key(KERNELS["fill_affine"])
    assert changed_header != first

    monkeypatch.setattr(nv_kernels, "NVCC_IMAGE", "chestnut-nvcc:12.9")
    changed_image = kernel_cache_key(KERNELS["fill_affine"])
    assert changed_image not in {first, changed_header}

    monkeypatch.setattr(nv_kernels, "NVCC_FLAGS", ("-arch=sm_89", "-cubin", "-O2"))
    assert kernel_cache_key(KERNELS["fill_affine"]) not in {first, changed_header, changed_image}


def test_a_compile_runs_nvcc_once_in_docker_and_is_then_read_from_the_cache(
    cache: Path, fake_docker: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cubin = compile_kernel(KERNELS["fill_affine"])
    assert cubin == b"\x7fELF compiled fill_affine.cubin"
    (call,) = fake_docker.read_text().splitlines()
    assert call.startswith("run --rm --network none")
    assert f"{NVCC_IMAGE} nvcc -arch=sm_89 -cubin -O3 -o /out/fill_affine.cubin" in call
    assert any(path.is_file() for path in cache.rglob("*"))

    _no_docker(tmp_path, monkeypatch)
    assert shutil.which("docker") is None
    assert compile_kernel(KERNELS["fill_affine"]) == cubin  # from the cache, Docker gone
    assert len(fake_docker.read_text().splitlines()) == 1


def test_with_no_cache_and_no_docker_the_error_names_the_build_command(
    cache: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    del cache
    _no_docker(tmp_path, monkeypatch)
    with pytest.raises(NvKernelBuildError, match="Docker") as raised:
        compile_kernel(KERNELS["fill_affine"])
    assert BUILD_COMMAND in str(raised.value)


def test_a_missing_compiler_image_is_an_error_that_names_the_build_command(
    cache: Path, fake_docker: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    del cache, fake_docker
    monkeypatch.setenv(
        "FAKE_DOCKER_FAIL", f"Error response from daemon: No such image: {NVCC_IMAGE}"
    )
    with pytest.raises(NvKernelBuildError, match="No such image") as raised:
        compile_kernel(KERNELS["fill_affine"])
    assert BUILD_COMMAND in str(raised.value)


def test_a_failed_compile_is_an_error_with_the_compiler_output_and_nothing_is_cached(
    cache: Path, fake_docker: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    del fake_docker
    monkeypatch.setenv("FAKE_DOCKER_FAIL", "fill_affine.cu(5): error: expected a ';'")
    with pytest.raises(NvKernelBuildError, match=r"fill_affine.*expected a ';'"):
        compile_kernel(KERNELS["fill_affine"])
    assert not cache.exists() or not any(path.is_file() for path in cache.rglob("*"))


def test_a_stopped_docker_daemon_is_an_error_that_says_what_was_run_and_what_docker_said(
    cache: Path, fake_docker: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    del cache, fake_docker
    stopped = "Cannot connect to the Docker daemon at unix:///var/run/docker.sock."
    monkeypatch.setenv("FAKE_DOCKER_FAIL", stopped)
    with pytest.raises(NvKernelBuildError) as raised:
        compile_kernel(KERNELS["fill_affine"])
    text = str(raised.value)
    assert stopped in text
    assert "run --rm --network none --pull never" in text
    assert f"{NVCC_IMAGE} nvcc -arch=sm_89" in text
    assert "nvcc failed" not in text  # nvcc never ran


_DOUBLE = """extern "C" __global__ void double_all(float *x, unsigned n) {
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) x[i] *= 2.0f;
}
"""


def _double(source: str = _DOUBLE) -> NvKernelSource:
    return NvKernelSource("double_all", (NvParam.PTR, NvParam.U32), source)


def test_a_callers_kernel_is_compiled_by_the_same_docker_run_and_then_read_from_the_cache(
    cache: Path, fake_docker: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    packaged = sorted(path.name for path in KERNEL_DIR.iterdir())
    cubin = compile_kernel(_double())
    assert cubin == b"\x7fELF compiled double_all.cubin"
    (call,) = fake_docker.read_text().splitlines()
    assert call.startswith("run --rm --network none --pull never")
    assert f"{KERNEL_DIR}:/src:ro" in call  # the packaged headers, read-only
    assert f"{nv_kernels.AMD_HEADER.parent}:/amd:ro" in call  # chestnut_common.hip.h, read-only
    nvcc = "nvcc -arch=sm_89 -cubin -O3 -o /out/double_all.cubin -I/src -I/amd /out/double_all.cu"
    assert call.endswith(f"{NVCC_IMAGE} {nvcc}")
    assert (fake_docker.parent / "source.cu").read_text() == _DOUBLE  # the caller's text
    assert sorted(path.name for path in KERNEL_DIR.iterdir()) == packaged  # nothing written there
    assert [path.name for path in cache.rglob("*.cubin")] == [
        f"double_all-{kernel_cache_key(_double())}.cubin"
    ]

    _no_docker(tmp_path, monkeypatch)
    assert compile_kernel(_double()) == cubin  # from the cache, Docker gone


def test_the_cache_key_of_a_callers_kernel_follows_its_text_not_its_parameters(
    sources: Path,
) -> None:
    first = kernel_cache_key(_double())
    assert kernel_cache_key(_double(_DOUBLE + "\n")) != first
    assert kernel_cache_key(NvKernelSource("double_all", (NvParam.PTR,), _DOUBLE)) == first
    header = sources / "fill_random.cuh"  # a caller's kernel may include the packaged headers
    header.write_bytes(header.read_bytes() + b"// changed\n")
    assert kernel_cache_key(_double()) != first
    # The packaged kernel's own text, given as a caller's: the same key, so the same cubin.
    text = (sources / "fill_affine.cu").read_text()
    as_callers = NvKernelSource("fill_affine", KERNELS["fill_affine"].params, text)
    assert kernel_cache_key(as_callers) == kernel_cache_key(KERNELS["fill_affine"])


@pytest.mark.parametrize(
    "name", ["", "1x", "a b", "../x", "x.cu", "x/y", "x;y", "caf\u00e9", "x\0"], ids=repr
)
def test_a_kernel_name_that_is_not_a_c_identifier_is_refused_when_the_kernel_is_made(
    name: str,
) -> None:
    with pytest.raises(ValueError, match="C identifier"):
        NvKernelSource(name, (NvParam.PTR,), _DOUBLE)


def test_an_unknown_kernel_is_refused_before_docker_is_asked(
    cache: Path, fake_docker: Path
) -> None:
    del cache
    with pytest.raises(NvKernelBuildError, match="no_such_kernel"):
        compile_kernel(NvKernelSource("no_such_kernel", ()))
    assert not fake_docker.exists()


def _image_built() -> bool:
    docker = shutil.which("docker")
    if docker is None:
        return False
    probe = [docker, "image", "inspect", NVCC_IMAGE]
    return subprocess.run(probe, capture_output=True, check=False).returncode == 0  # noqa: S603


@pytest.mark.skipif(not _image_built(), reason=f"build the compiler image: {BUILD_COMMAND}")
def test_fill_affine_compiles_for_real_to_a_cuda_elf(cache: Path) -> None:
    cubin = compile_kernel(KERNELS["fill_affine"])
    assert cubin[:4] == b"\x7fELF"
    (machine,) = struct.unpack_from("<H", cubin, 18)
    assert machine == _EM_CUDA
    assert any(path.is_file() for path in cache.rglob("*.cubin"))


@pytest.mark.skipif(not _image_built(), reason=f"build the compiler image: {BUILD_COMMAND}")
def test_a_callers_kernel_that_includes_a_packaged_header_compiles_for_real(cache: Path) -> None:
    source = """#define ELEM float
#define KNAME my_fill
#define SHIFT 21
#define HALFRANGE 1024
#define TO_ELEM(x) (x)
#include "fill_random.cuh"
"""
    cubin = compile_kernel(
        NvKernelSource("my_fill", (NvParam.PTR, NvParam.U32, NvParam.U32), source)
    )
    assert cubin[:4] == b"\x7fELF"
    assert b".text.my_fill\0" in cubin
    del cache


@pytest.mark.skipif(not _image_built(), reason=f"build the compiler image: {BUILD_COMMAND}")
@pytest.mark.parametrize("name", sorted(KERNELS))
def test_each_packaged_kernels_declared_parameters_agree_with_what_nvcc_compiled(
    name: str,
) -> None:
    # The proof that KERNELS matches the sources: nvcc's parameter records against the kinds.
    from chestnut_runtime import nv_launch  # noqa: PLC0415 - loads TinyGrad

    assert nv_launch.checked_cubin(KERNELS[name]).cubin == compile_kernel(KERNELS[name])


# fill_affine's .nv.info.fill_affine, as nvcc 12.8 writes it: entries <format, attribute, size>,
# its two parameter records (EIATTR_KPARAM_INFO, 12 bytes each) at 24 and 40, its last at 72.
@pytest.mark.parametrize(
    ("at", "value", "error"),
    [
        (26, 8, r"record at byte 24 holds 8 bytes, not 12"),  # a record cut short
        (74, 16, r"cut short at byte 72"),  # the last entry steps past the section's end
        (74, 10, r"cut short at byte 86"),  # a header of 2 bytes after the last entry
        (32, 0, r"two records for parameter 0"),  # the first record's ordinal 1 made 0
    ],
    ids=["a short record", "past the end", "a short header", "one ordinal twice"],
)
def test_parameter_records_that_cannot_be_read_whole_are_refused_naming_the_kernel(
    monkeypatch: pytest.MonkeyPatch, at: int, value: int, error: str
) -> None:
    from chestnut_runtime import nv_launch  # noqa: PLC0415 - loads TinyGrad
    from chestnut_runtime.nv_tinygrad import load  # noqa: PLC0415

    kernel = KERNELS["fill_affine"]
    try:
        cubin = compile_kernel(kernel)
    except NvKernelBuildError as missing:
        pytest.skip(f"fill_affine is neither cached nor compilable: {missing}")
    (info,) = (
        bytes(s.content)
        for s in load("tinygrad.runtime.support.elf").elf_loader(cubin)[1]
        if s.name == ".nv.info.fill_affine"
    )
    assert len(info) == 88
    assert struct.unpack_from("<BBHIHH", info, 24) == (4, 0x17, 12, 0, 1, 8)
    changed = bytearray(info)
    struct.pack_into("<H", changed, at, value)
    start = cubin.index(info)
    damaged = cubin[:start] + bytes(changed) + cubin[start + len(info) :]
    monkeypatch.setattr(nv_launch, "compile_kernel", lambda _kernel: damaged)
    with pytest.raises(nv_launch.NvLaunchError, match=r"^fill_affine: .*\.nv\.info\.fill_affine"):
        nv_launch.checked_cubin(kernel)
    with pytest.raises(nv_launch.NvLaunchError, match=error):
        nv_launch.checked_cubin(kernel)
