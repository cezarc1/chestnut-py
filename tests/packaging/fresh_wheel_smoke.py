import os
import shutil
import sys
from importlib.metadata import entry_points, requires
from pathlib import Path
from typing import TYPE_CHECKING, cast

import torch
import torchvision

import chestnut_pci
import chestnut_py
import chestnut_runtime
from chestnut_py import MemoryContext

if TYPE_CHECKING:
    from collections.abc import Callable


class FakeContext:
    def __init__(self) -> None:
        self.storage: dict[int, bytearray] = {}
        self._next_va = 0x10000

    def allocate(self, nbytes: int) -> int:
        va = self._next_va
        self._next_va += max(256, (nbytes + 255) & ~255)
        self.storage[va] = bytearray(nbytes)
        return va

    def free(self, va: int) -> None:
        self.storage.pop(va, None)

    def read_va(self, va: int, nbytes: int) -> bytes:
        return bytes(self.storage[va][:nbytes])

    def write_va(self, va: int, data: bytes) -> None:
        self.storage[va][: len(data)] = data

    def record_event(self) -> int:
        return 0

    def event_query(self, token: int) -> bool:
        return token == 0

    def event_wait(self, token: int) -> None:
        assert token == 0

    def synchronize(self) -> None:
        pass

    def query(self) -> bool:
        return True

    def empty_cache(self) -> None:
        pass

    def __getattr__(self, name: str) -> "Callable[..., object]":
        def unsupported(*_args: object, **_kwargs: object) -> object:
            msg = f"unexpected fake-context call: {name}"
            raise AssertionError(msg)

        return unsupported


def main() -> None:
    pci_file = Path(chestnut_pci.__file__ or "").resolve()
    package_file = Path(chestnut_py.__file__ or "").resolve()
    runtime_file = Path(chestnut_runtime.__file__ or "").resolve()
    assert "site-packages" in pci_file.parts, pci_file
    assert "site-packages" in package_file.parts, package_file
    assert "site-packages" in runtime_file.parts, runtime_file
    assert (pci_file.parent / "py.typed").is_file()
    assert (runtime_file.parent / "py.typed").is_file()
    assert (package_file.parent / "py.typed").is_file()
    assert chestnut_pci.__version__ == "0.1.0.dev0"
    assert chestnut_runtime.__version__ == "0.1.0.dev0"
    assert chestnut_py.__version__ == "0.1.0.dev0"
    assert len(list((package_file.parent / "native").glob("*.hpp"))) == 8
    assert (runtime_file.parent / "kernels" / "chestnut_common.hip.h").is_file()
    assert chestnut_py._state.extension is None
    assert "tinygrad" not in sys.modules
    assert requires("chestnut-pci") in (None, [])
    runtime_requirements = [
        requirement.replace(" ", "") for requirement in (requires("chestnut-runtime") or [])
    ]
    assert runtime_requirements == ["chestnut-pci==0.1.0.dev0"], runtime_requirements
    requirements = [requirement.replace(" ", "") for requirement in (requires("chestnut-py") or [])]
    assert "chestnut-runtime==0.1.0.dev0" in requirements, requirements
    assert not any(requirement.lower().startswith("tinygrad") for requirement in requirements)

    bundled_ninja = Path(sys.executable).with_name("ninja")
    assert bundled_ninja.is_file(), bundled_ninja
    bundled_doctor = Path(sys.executable).with_name("chestnut-doctor")
    assert bundled_doctor.is_file(), bundled_doctor
    backend_eps = entry_points(group="torch.backends", name="chestnut")
    assert [ep.value for ep in backend_eps] == ["chestnut_py._autoload:autoload"]
    assert shutil.which("ninja") is None, "the smoke test requires the venv bin directory off PATH"
    assert torch._C._get_privateuse1_backend_name() == "chestnut"
    assert not chestnut_py._state.initialized

    context = FakeContext()
    chestnut_py.register_device(cast("MemoryContext", context))
    assert os.environ["PATH"] == "/usr/bin:/bin"
    assert chestnut_py._state.extension is not None
    assert chestnut_py.is_available()
    assert chestnut_py._state.initialized

    expected = torch.tensor([0.0, 1.5, -2.0, 7.0], dtype=torch.float32)
    device_value = expected.to(device="chestnut")
    assert device_value.device.type == "chestnut"
    assert context.storage
    actual = device_value.cpu()
    assert actual.device.type == "cpu"
    assert actual.tolist() == expected.tolist()

    sys.stdout.write(
        f"wheel smoke passed: Python {sys.version.split()[0]}, torch {torch.__version__}, "
        f"torchvision {torchvision.__version__}, package {package_file}, ninja {bundled_ninja}\n"
    )


if __name__ == "__main__":
    main()
