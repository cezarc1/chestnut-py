import os
import subprocess
import sys
import textwrap


def _run_python(code: str, *, env_overrides: dict[str, str | None] | None = None) -> None:
    env = os.environ.copy()
    env.pop("TORCH_DEVICE_BACKEND_AUTOLOAD", None)
    env.pop("CHESTNUT_AUTOLOAD", None)
    if env_overrides is not None:
        for key, value in env_overrides.items():
            if value is None:
                env.pop(key, None)
            else:
                env[key] = value
    result = subprocess.run(  # noqa: S603 - fixed interpreter invocation
        [sys.executable, "-c", textwrap.dedent(code)],
        env=env,
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"


def test_default_torch_import_does_not_load_chestnut_runtime() -> None:
    _run_python(
        """
        import sys
        import torch

        assert "chestnut_py" in sys.modules
        assert hasattr(torch, "chestnut")
        assert not torch.chestnut.is_initialized()
        assert "chestnut_pci" not in sys.modules
        assert [m for m in sys.modules if m.startswith("chestnut_pci.")] == []
        assert "chestnut_runtime" not in sys.modules
        assert [m for m in sys.modules if m.startswith("chestnut_runtime.")] == []

        torch.manual_seed(2026)
        assert "chestnut_pci" not in sys.modules
        assert [m for m in sys.modules if m.startswith("chestnut_pci.")] == []
        assert "chestnut_runtime" not in sys.modules
        assert [m for m in sys.modules if m.startswith("chestnut_runtime.")] == []

        _ = torch.chestnut.is_available()
        assert "chestnut_pci" in sys.modules
        assert "chestnut_runtime" not in sys.modules
        assert [m for m in sys.modules if m.startswith("chestnut_runtime.")] == []
        assert not torch.chestnut.is_initialized()
        """
    )


def test_direct_chestnut_py_and_autoload_imports_keep_runtime_unloaded() -> None:
    _run_python(
        """
        import sys
        import chestnut_py
        import torch

        assert hasattr(torch, "chestnut")
        assert not torch.chestnut.is_initialized()
        assert "chestnut_runtime" not in sys.modules
        assert [m for m in sys.modules if m.startswith("chestnut_runtime.")] == []
        """
    )
    _run_python(
        """
        import sys
        import chestnut_py._autoload

        assert "chestnut_runtime" not in sys.modules
        assert [m for m in sys.modules if m.startswith("chestnut_runtime.")] == []
        """,
        env_overrides={"TORCH_DEVICE_BACKEND_AUTOLOAD": "0"},
    )


def test_chestnut_autoload_opt_out_leaves_sys_modules_clean_and_allows_explicit_import() -> None:
    _run_python(
        """
        import sys
        import torch

        assert "chestnut_py" not in sys.modules
        assert [m for m in sys.modules if m.startswith("chestnut_py.")] == []
        assert "chestnut_runtime" not in sys.modules
        assert [m for m in sys.modules if m.startswith("chestnut_runtime.")] == []
        assert not hasattr(torch, "chestnut")
        assert torch._C._get_privateuse1_backend_name() == "privateuseone"
        """,
        env_overrides={"CHESTNUT_AUTOLOAD": "0"},
    )
    _run_python(
        """
        import sys
        import torch

        assert "chestnut_py" not in sys.modules
        assert "chestnut_runtime" not in sys.modules

        import chestnut_py

        assert "chestnut_py" in sys.modules
        assert hasattr(torch, "chestnut")
        assert "chestnut_runtime" not in sys.modules
        """,
        env_overrides={"CHESTNUT_AUTOLOAD": "0"},
    )
    _run_python(
        """
        import sys
        import chestnut_py
        import torch

        assert "chestnut_py" in sys.modules
        assert hasattr(torch, "chestnut")
        assert "chestnut_runtime" not in sys.modules
        """,
        env_overrides={"CHESTNUT_AUTOLOAD": "0"},
    )
