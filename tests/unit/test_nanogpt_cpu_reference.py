import importlib.util
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest
import torch

_SCRIPT = Path(__file__).resolve().parents[2] / "examples" / "nanogpt" / "chestnut_nanogpt.py"


def _script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("_chestnut_nanogpt_script", _SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_train_cpu_bf16_autocast_sees_in_place_weight_updates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _script()
    seen: dict[str, object] = {}

    def fake_run_path(path: str, run_name: str) -> dict[str, object]:
        assert (path, run_name) == ("train.py", "__main__")
        seen["enabled"] = torch.is_autocast_enabled("cpu")
        seen["dtype"] = torch.get_autocast_dtype("cpu")
        layer = torch.nn.Linear(8, 8, bias=False)
        x = torch.ones(2, 8)
        first = layer(x)
        with torch.no_grad():
            layer.weight.mul_(10)
        seen["changed"] = not torch.equal(first, layer(x))
        return {}

    monkeypatch.setattr(module.runpy, "run_path", fake_run_path)
    monkeypatch.chdir(Path.cwd())  # train_cpu changes directory; restore afterwards
    module.train_cpu(["--dtype=bfloat16"])
    assert seen == {"enabled": True, "dtype": torch.bfloat16, "changed": True}


def test_train_mps_bf16_autocast_is_enabled_and_uncached(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not torch.backends.mps.is_available():
        pytest.skip("MPS is not available")
    module = _script()
    seen: dict[str, object] = {}

    def fake_run_path(path: str, run_name: str) -> dict[str, object]:
        assert (path, run_name) == ("train.py", "__main__")
        seen["enabled"] = torch.is_autocast_enabled("mps")
        seen["dtype"] = torch.get_autocast_dtype("mps")
        seen["argv"] = list(module.sys.argv[2:4])
        layer = torch.nn.Linear(8, 8, bias=False).to("mps")
        x = torch.ones(2, 8, device="mps")
        first = layer(x)
        with torch.no_grad():
            layer.weight.mul_(10)
        seen["output"] = first.dtype
        seen["changed"] = not torch.equal(first.cpu(), layer(x).cpu())
        return {}

    monkeypatch.setattr(module.runpy, "run_path", fake_run_path)
    monkeypatch.chdir(Path.cwd())  # train_mps changes directory; restore afterwards
    module.train_mps(["--dtype=bfloat16"])
    assert seen["enabled"] is True
    assert seen["dtype"] == torch.bfloat16
    assert seen["output"] == torch.bfloat16
    assert seen["changed"] is True
    assert seen["argv"] == ["--device=mps", "--compile=False"]


def test_train_mps_refuses_without_mps(monkeypatch: pytest.MonkeyPatch) -> None:
    module = _script()
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="MPS"):
        module.train_mps(["--dtype=bfloat16"])


def test_script_import_does_not_load_the_chestnut_backend() -> None:
    code = (
        "import importlib.util, sys;"
        f"spec = importlib.util.spec_from_file_location('s', {str(_SCRIPT)!r});"
        "m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m);"
        "sys.exit(any(n.startswith('chestnut_') for n in sys.modules))"
    )
    result = subprocess.run(  # noqa: S603 - fixed code
        [sys.executable, "-c", code],
        env={**os.environ, "TORCH_DEVICE_BACKEND_AUTOLOAD": "0"},
        check=False,
    )
    assert result.returncode == 0


def test_reexec_without_autoload_runs_when_chestnut_was_autoloaded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _script()
    monkeypatch.setitem(sys.modules, "chestnut_py", ModuleType("chestnut_py"))
    monkeypatch.delenv("TORCH_DEVICE_BACKEND_AUTOLOAD", raising=False)
    monkeypatch.setattr(sys, "argv", ["chestnut_nanogpt.py", "train-mps", "--max_iters=1"])
    # The dataset is git-ignored, so a clean clone has none; this test is about the re-exec.
    monkeypatch.setattr(module, "_require_dataset", lambda: None)

    recorded: dict[str, object] = {}

    class _ReexecInterceptedError(Exception):
        pass

    def fake_execve(path: str, argv: list[str], env: dict[str, str]) -> None:
        recorded["path"] = path
        recorded["argv"] = argv
        recorded["env"] = env
        raise _ReexecInterceptedError

    monkeypatch.setattr(os, "execve", fake_execve)
    with pytest.raises(_ReexecInterceptedError):
        module.main()

    assert recorded["path"] == sys.executable
    assert recorded["argv"] == [sys.executable, "chestnut_nanogpt.py", "train-mps", "--max_iters=1"]
    env = recorded["env"]
    assert isinstance(env, dict)
    assert env["TORCH_DEVICE_BACKEND_AUTOLOAD"] == "0"

    recorded.clear()
    monkeypatch.setenv("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
    module._reexec_without_autoload_if_needed()
    assert recorded == {}


@pytest.mark.parametrize("command", ["train", "train-cpu", "train-mps"])
def test_training_without_a_prepared_dataset_says_how_to_prepare_one(
    command: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    module = _script()
    monkeypatch.setattr(module, "DATA", tmp_path / "shakespeare_char")
    monkeypatch.setattr(sys, "argv", ["chestnut_nanogpt.py", command])

    def fail_if_run(*_args: object, **_kwargs: object) -> None:
        pytest.fail("ran before checking for the dataset")

    for name in ("_run_on_device", "_reexec_without_autoload_if_needed"):
        monkeypatch.setattr(module, name, fail_if_run)
    monkeypatch.setattr(module.runpy, "run_path", fail_if_run)

    with pytest.raises(SystemExit) as raised:
        module.main()

    message = str(raised.value)
    assert "chestnut_nanogpt.py prepare" in message
    assert "train.bin" in message
