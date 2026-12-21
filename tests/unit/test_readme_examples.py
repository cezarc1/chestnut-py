"""The README's two "Write, build and run your own kernel" scripts, run as written, with no card.

The Python blocks are taken from the README by their place under that heading, the AMD one first,
and executed unchanged; what each prints is compared with its trailing ``# ...`` comment. Neither
touches hardware, so neither proves a value the card computes:

* AMD: ``MemoryContext.open`` returns ``_AmdRecorder``. The kernel is compiled for real by
  ``lint_hip_kernel`` (skipped without AMD's compiler library) and the spec the script builds goes
  through the real ``validate_custom_launch_spec``. The recorder doubles the floats itself, so the
  printed line checks the script's Python and its comment, not the kernel.
* CUDA: ``NvContext.open`` returns a context on the recorded boot and the stand-in card
  (``tests/fakes/nv_card_model.py``; skipped without ``CHESTNUT_NV_BOOT_TRACE`` and a compiled or
  compilable kernel). The kernel is compiled by the real ``nvcc`` (or taken from the cache), loaded
  and its launch written; the stand-in cannot run it, and its emulator doubles the floats. The
  printed values are checked only on the real card.

A README edit that breaks either script, or its expected output, fails here.
"""

import re
import struct
from pathlib import Path
from typing import Any, Self

import pytest

from chestnut_runtime import (
    AmdCustomLaunchSpec,
    MemoryContext,
    MemoryContextLiveAllocationsError,
    lint_hip_kernel,
    validate_custom_launch_spec,
)
from chestnut_runtime.nv_kernels import KERNELS, NvKernelBuildError, compile_kernel

README = Path(__file__).resolve().parents[2] / "README.md"
HEADING = "### Write, build and run your own kernel"


def _examples() -> list[str]:
    """Return the Python blocks under the heading, up to the next section."""
    text = README.read_text()
    assert HEADING in text, f"the README has no {HEADING!r}"
    section = text.split(HEADING, 1)[1].split("\n## ", 1)[0]
    pattern = re.compile(r"```python\n(.*?)```", flags=re.DOTALL)
    blocks = [str(found.group(1)) for found in pattern.finditer(section)]
    assert len(blocks) == 2, f"expected the AMD and the CUDA script, found {len(blocks)} blocks"
    return blocks


def _run(block: str, capsys: pytest.CaptureFixture[str]) -> dict[str, Any]:
    """Execute ``block`` as a saved script would run; check it prints its trailing comment."""
    namespace: dict[str, Any] = {"__name__": "__main__"}
    exec(compile(block, str(README), "exec"), namespace)  # noqa: S102 - the README's own script
    expected = block.rstrip().splitlines()[-1]
    assert expected.startswith("# ")
    assert capsys.readouterr().out == expected.removeprefix("# ") + "\n"
    return namespace


class _AmdRecorder:
    """``MemoryContext`` as the AMD script uses it: memory in byte arrays, every call recorded."""

    def __init__(self) -> None:
        self.memory: dict[int, bytearray] = {}
        self.calls: list[str] = []
        self.specs: list[AmdCustomLaunchSpec] = []

    def __enter__(self) -> Self:
        return self

    def __exit__(self, failed: object, *_exc: object) -> None:
        self.calls.append("close")
        if self.memory and failed is None:  # as MemoryContext.close; a failure says more
            raise MemoryContextLiveAllocationsError(len(self.memory))

    def _inside(self, va: int, nbytes: int) -> tuple[bytearray, int]:
        for start, buffer in self.memory.items():
            if start <= va and va + nbytes <= start + len(buffer):
                return buffer, va - start
        pytest.fail(f"{nbytes} bytes at 0x{va:X} are not inside one allocation")

    def allocate(self, nbytes: int) -> int:
        va = 0x1000_0000 + 0x10_0000 * len(self.calls)
        self.memory[va] = bytearray(nbytes)
        self.calls.append(f"allocate {nbytes}")
        return va

    def free(self, va: int) -> None:
        del self.memory[va]
        self.calls.append("free")

    def write_va(self, va: int, data: bytes) -> None:
        buffer, at = self._inside(va, len(data))
        buffer[at : at + len(data)] = data
        self.calls.append(f"write {len(data)}")

    def read_va(self, va: int, nbytes: int) -> bytes:
        buffer, at = self._inside(va, nbytes)
        self.calls.append(f"read {nbytes}")
        return bytes(buffer[at : at + nbytes])

    def run_amd_custom_kernel(self, spec: AmdCustomLaunchSpec) -> None:
        for span in validate_custom_launch_spec(spec):  # the real host-side checks
            self._inside(span.va, span.size)
        self.specs.append(spec)
        self.calls.append("run")
        x, n = struct.unpack("<QI", spec.kernargs)  # what double_all would do, done here
        buffer, at = self._inside(x, n * 4)
        values = struct.unpack(f"<{n}f", buffer[at : at + n * 4])
        buffer[at : at + n * 4] = struct.pack(f"<{n}f", *(2 * value for value in values))


def test_the_readme_has_an_amd_and_a_cuda_script() -> None:
    amd, cuda = _examples()
    assert "lint_hip_kernel" in amd
    assert "run_amd_custom_kernel" in amd
    assert "NvContext" in cuda
    assert "NvKernelSource" in cuda


def test_the_amd_script_compiles_its_kernel_and_builds_a_spec_the_runtime_accepts(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    probe = 'extern "C" __attribute__((global)) void probe(void) {}'
    try:
        lint_hip_kernel(probe, kernel_name="probe")
    except Exception as error:  # noqa: BLE001 - only a missing compiler library skips
        pytest.skip(f"AMD's compiler library cannot compile gfx1200 kernels here: {error}")
    recorder = _AmdRecorder()
    monkeypatch.setattr(MemoryContext, "open", lambda: recorder)
    amd, _cuda = _examples()
    namespace = _run(amd, capsys)
    assert recorder.calls == [
        "allocate 4096",
        "write 4096",
        "run",
        "read 4096",
        "free",
        "close",
    ]
    (spec,) = recorder.specs
    assert spec.kernel is namespace["kernel"]
    assert struct.unpack("<QI", spec.kernargs) == (namespace["x"], 1024)
    assert (spec.global_threads, spec.local_threads) == (1024, 256)


def test_the_cuda_script_compiles_loads_and_launches_its_kernel_on_the_stand_in(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    try:
        compile_kernel(KERNELS["fill_affine"])
    except NvKernelBuildError as missing:
        pytest.skip(f"no kernel is cached or compilable here: {missing}")
    from chestnut_runtime import nv_launch  # noqa: PLC0415 - loads TinyGrad
    from chestnut_runtime.nv_context import NvContext, NvContextError  # noqa: PLC0415
    from tests.unit.runtime.test_nv_compute import scaling  # noqa: PLC0415
    from tests.unit.runtime.test_nv_context import context_on_the_stand_in  # noqa: PLC0415

    context, model = context_on_the_stand_in(monkeypatch, tmp_path)  # skips without the boot
    compiled = []

    def compile_and_register(kernel: Any) -> bytes:  # noqa: ANN401 - an NvKernelSource
        """Compile for real; the stand-in then knows the kernel by its code and doubles."""
        cubin = compile_kernel(kernel)
        compiled.append(kernel)
        model.register(kernel.name, cubin, scaling(2.0))
        return cubin

    monkeypatch.setattr(nv_launch, "compile_kernel", compile_and_register)
    monkeypatch.setattr(NvContext, "open", lambda: context)
    _amd, cuda = _examples()
    namespace = _run(cuda, capsys)
    assert compiled == [namespace["kernel"]]  # compiled and loaded once
    (launch,) = model.launches
    assert (launch.name, launch.grid, launch.block) == ("double_all", (4, 1, 1), (256, 1, 1))
    assert struct.unpack_from("<QI", launch.constants, 0x160) == (namespace["x"], 1024)
    with pytest.raises(NvContextError, match="closed"):  # the script's `with` closed it
        context.allocate(1)
