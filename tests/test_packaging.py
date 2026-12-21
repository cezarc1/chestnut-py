import ast
import importlib
import os
import shutil
import subprocess
import sys
import zipfile
from importlib.metadata import entry_points, metadata, requires
from pathlib import Path

import pytest
import torch

SUPPORTED_PYTORCH_MAJOR = 2
MINIMUM_PYTORCH_MINOR = 15
MAXIMUM_PYTORCH_MINOR = 15
REPO_ROOT = Path(__file__).resolve().parents[1]
_PACKAGE_DIRS = (
    REPO_ROOT / "packages" / "chestnut-pci",
    REPO_ROOT / "packages" / "chestnut-runtime",
    REPO_ROOT,
)
_DIST_WHEEL_PREFIXES = ("chestnut_pci", "chestnut_runtime", "chestnut_py")


def test_package_version_is_exposed() -> None:
    pci = importlib.import_module("chestnut_pci")
    runtime = importlib.import_module("chestnut_runtime")
    package = importlib.import_module("chestnut_py")
    assert pci.__version__ == "0.1.0.dev0"
    assert runtime.__version__ == "0.1.0.dev0"
    assert package.__version__ == "0.1.0.dev0"

    pci_dir = Path(pci.__file__ or "").parent
    runtime_dir = Path(runtime.__file__ or "").parent
    package_dir = Path(package.__file__ or "").parent
    assert (pci_dir / "py.typed").is_file()
    assert (runtime_dir / "py.typed").is_file()
    assert (package_dir / "py.typed").is_file()

    native_dir = package_dir / "native"
    assert (native_dir / "chestnut_device.cpp").is_file()
    assert len(list(native_dir.glob("*.hpp"))) == 8
    assert (runtime_dir / "kernels" / "chestnut_common.hip.h").is_file()


def test_runtime_import_does_not_load_tinygrad() -> None:
    sys.modules.pop("tinygrad", None)
    importlib.import_module("chestnut_pci")
    importlib.import_module("chestnut_runtime")
    assert "tinygrad" not in sys.modules

    env = os.environ.copy()
    env["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
    pci_result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, chestnut_pci; "
                "assert 'chestnut_runtime' not in sys.modules; "
                "assert 'chestnut_py' not in sys.modules; "
                "assert 'torch' not in sys.modules; "
                "assert 'tinygrad' not in sys.modules"
            ),
        ],
        env=env,
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert pci_result.returncode == 0, f"stdout:\n{pci_result.stdout}\nstderr:\n{pci_result.stderr}"

    runtime_result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, chestnut_runtime; "
                "chestnut_runtime.open_card_context; "
                "assert 'chestnut_runtime.nv_memory_context' not in sys.modules; "
                "assert 'chestnut_py' not in sys.modules; "
                "assert 'torch' not in sys.modules; "
                "assert 'tinygrad' not in sys.modules"
            ),
        ],
        env=env,
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert runtime_result.returncode == 0, (
        f"stdout:\n{runtime_result.stdout}\nstderr:\n{runtime_result.stderr}"
    )


def test_pytorch_satisfies_the_supported_version_range() -> None:
    major, minor = (int(part) for part in torch.__version__.split(".")[:2])
    assert (major, minor) >= (SUPPORTED_PYTORCH_MAJOR, MINIMUM_PYTORCH_MINOR)
    assert (major, minor) <= (SUPPORTED_PYTORCH_MAJOR, MAXIMUM_PYTORCH_MINOR)


def test_distribution_declares_the_validated_runtime_dependencies() -> None:
    for dist_name in ("chestnut-pci", "chestnut-runtime", "chestnut-py"):
        dist_metadata = metadata(dist_name)
        requires_python = dist_metadata["Requires-Python"].replace(" ", "")
        assert ">=3.11" in requires_python
        assert "<3.14" in requires_python

    assert requires("chestnut-pci") in (None, [])

    runtime_requirements = [
        requirement.replace(" ", "") for requirement in (requires("chestnut-runtime") or [])
    ]
    assert runtime_requirements == ["chestnut-pci==0.1.0.dev0"]

    requirements = [requirement.replace(" ", "") for requirement in (requires("chestnut-py") or [])]
    assert "chestnut-runtime==0.1.0.dev0" in requirements
    assert any(requirement.startswith("ninja>=") for requirement in requirements)
    assert any(requirement.startswith("setuptools>=") for requirement in requirements)
    torch_requirement = next(
        requirement for requirement in requirements if requirement.startswith("torch")
    )
    assert ">=2.15" in torch_requirement
    assert "<2.16" in torch_requirement
    assert not any(requirement.lower().startswith("tinygrad") for requirement in requirements)


def _extract_imported_roots(tree: ast.AST) -> list[tuple[int, str]]:
    roots: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots.extend((node.lineno, alias.name.split(".")[0]) for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            roots.append((node.lineno, node.module.split(".")[0]))
        elif isinstance(node, ast.Call):
            func_name = (
                node.func.id
                if isinstance(node.func, ast.Name)
                else (node.func.attr if isinstance(node.func, ast.Attribute) else None)
            )
            if func_name == "import_module" and node.args:
                arg0 = node.args[0]
                if (
                    isinstance(arg0, ast.Constant)
                    and isinstance(arg0.value, str)
                    and not arg0.value.startswith(".")
                ):
                    roots.append((node.lineno, arg0.value.split(".")[0]))
    return roots


_TINYGRADS_DOOR = Path("packages/chestnut-runtime/src/chestnut_runtime/nv_tinygrad.py")


def _is_tinygrads_door(rel_path: Path, imported_root: str) -> bool:
    """`nv_tinygrad.py` in `chestnut_runtime` is TinyGrad's one door, and only it."""
    return rel_path == _TINYGRADS_DOOR and imported_root == "tinygrad"


def test_only_chestnut_runtimes_nv_tinygrad_may_import_tinygrad() -> None:
    assert _is_tinygrads_door(_TINYGRADS_DOOR, "tinygrad")
    assert not _is_tinygrads_door(_TINYGRADS_DOOR, "torch")
    assert not _is_tinygrads_door(Path("src/chestnut_py/nv_tinygrad.py"), "tinygrad")
    assert not _is_tinygrads_door(
        Path("packages/chestnut-runtime/src/chestnut_runtime/kernels/nv_tinygrad.py"), "tinygrad"
    )


def test_package_ast_import_boundaries() -> None:
    boundary_rules: tuple[tuple[Path, frozenset[str]], ...] = (
        (
            REPO_ROOT / "packages" / "chestnut-pci" / "src" / "chestnut_pci",
            frozenset(
                {
                    "chestnut_runtime",
                    "chestnut_py",
                    "torch",
                    "torchvision",
                    "ninja",
                    "setuptools",
                    "typing_extensions",
                    "tinygrad",
                }
            ),
        ),
        (
            REPO_ROOT / "packages" / "chestnut-runtime" / "src" / "chestnut_runtime",
            frozenset(
                {
                    "chestnut_py",
                    "torch",
                    "torchvision",
                    "ninja",
                    "setuptools",
                    "typing_extensions",
                    "tinygrad",
                }
            ),
        ),
        (
            REPO_ROOT / "src" / "chestnut_py",
            frozenset({"tinygrad"}),
        ),
    )

    violations: list[str] = []
    for package_root, forbidden_roots in boundary_rules:
        # `_vendor/tinygrad` is TinyGrad itself, not our code; `nv_tinygrad.py` is its one door.
        py_files = sorted(p for p in package_root.rglob("*.py") if "_vendor" not in p.parts)
        assert py_files, f"no Python modules found under {package_root}"
        for py_path in py_files:
            rel_path = py_path.relative_to(REPO_ROOT)
            tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
            for lineno, imported_root in _extract_imported_roots(tree):
                if imported_root in forbidden_roots and not _is_tinygrads_door(
                    rel_path, imported_root
                ):
                    violations.append(f"{rel_path}:{lineno} imports forbidden {imported_root!r}")
    assert violations == []


def _assert_wheel_triplet_disjoint(wheel_dir: Path) -> None:
    pci_wheels = sorted(wheel_dir.glob("chestnut_pci-*.whl"))
    runtime_wheels = sorted(wheel_dir.glob("chestnut_runtime-*.whl"))
    pytorch_wheels = sorted(wheel_dir.glob("chestnut_py-*.whl"))
    assert len(pci_wheels) == 1, pci_wheels
    assert len(runtime_wheels) == 1, runtime_wheels
    assert len(pytorch_wheels) == 1, pytorch_wheels

    entries_by_pkg: dict[str, set[str]] = {}
    for pkg_name, wheel_path in (
        ("chestnut_pci", pci_wheels[0]),
        ("chestnut_runtime", runtime_wheels[0]),
        ("chestnut_py", pytorch_wheels[0]),
    ):
        with zipfile.ZipFile(wheel_path) as archive:
            entries = {name for name in archive.namelist() if not name.endswith("/")}
        assert entries, wheel_path
        entries_by_pkg[pkg_name] = entries

    pci_entries = entries_by_pkg["chestnut_pci"]
    runtime_entries = entries_by_pkg["chestnut_runtime"]
    pytorch_entries = entries_by_pkg["chestnut_py"]

    assert pci_entries.isdisjoint(runtime_entries)
    assert pci_entries.isdisjoint(pytorch_entries)
    assert runtime_entries.isdisjoint(pytorch_entries)

    assert "chestnut_pci/__init__.py" in pci_entries
    assert "chestnut_pci/py.typed" in pci_entries
    assert not any(name.startswith(("chestnut_runtime/", "chestnut_py/")) for name in pci_entries)

    assert "chestnut_runtime/__init__.py" in runtime_entries
    assert "chestnut_runtime/py.typed" in runtime_entries
    assert "chestnut_runtime/kernels/chestnut_common.hip.h" in runtime_entries
    nv_kernel_sources = {
        name.rsplit("/", 1)[1]
        for name in runtime_entries
        if name.startswith("chestnut_runtime/kernels/nv/")
    }
    assert "fill_affine.cu" in nv_kernel_sources
    assert "wmma_tiled.cuh" in nv_kernel_sources
    assert "chestnut_cuda_compat.cuh" in nv_kernel_sources  # nv_kernels.amd_kernel's header
    # Queued launches and PyTorch's context on the RTX 4090; imported only when that card is
    # opened.
    assert {
        "chestnut_runtime/nv_queue.py",
        "chestnut_runtime/nv_memory_context.py",
        "chestnut_runtime/nv_kernel_calls.py",
        "chestnut_runtime/nv_elementwise_calls.py",
        "chestnut_runtime/nv_coverage_calls.py",
        "chestnut_runtime/nv_memory_pool.py",
        "chestnut_runtime/nv_unsupported.py",
    } <= runtime_entries
    # open_card_context: not an NVIDIA compute module; it imports nv_memory_context only when
    # the card in the dock is the RTX 4090.
    assert "chestnut_runtime/card_context.py" in runtime_entries
    assert not any(name.endswith(".cubin") for name in runtime_entries)
    # The TinyGrad copy NvContext runs on, and what remakes and licenses it.
    assert {
        f"chestnut_runtime/_vendor/{name}"
        for name in (
            "tinygrad/runtime/support/nv/program.py",
            "tinygrad.patch",
            "tinygrad.keep",
            "tinygrad.manifest",
            "TINYGRAD_LICENSE",
        )
    } <= runtime_entries
    assert not any(name.startswith(("chestnut_pci/", "chestnut_py/")) for name in runtime_entries)

    assert "chestnut_py/__init__.py" in pytorch_entries
    assert "chestnut_py/py.typed" in pytorch_entries
    assert "chestnut_py/native/chestnut_device.cpp" in pytorch_entries
    hpp_entries = [
        name
        for name in pytorch_entries
        if name.startswith("chestnut_py/native/") and name.endswith(".hpp")
    ]
    assert len(hpp_entries) == 8
    assert not any(
        name.startswith(("chestnut_pci/", "chestnut_runtime/")) for name in pytorch_entries
    )


def _is_packaged_source(relative_path: Path) -> bool:
    """Whether a file under a package's `src/` is packaged, not bytecode or an install record.

    The native extension builds into PyTorch's extension cache, outside `src/`, so nothing else
    is written there at run time.
    """
    return relative_path.suffix != ".pyc" and not any(
        part == "__pycache__" or part.endswith(".egg-info") for part in relative_path.parts
    )


def _why_dist_wheels_are_not_current(dist_dir: Path, package_dirs: tuple[Path, ...]) -> str | None:
    """Say why the wheels in `dist_dir` are missing or older than their sources; None if current."""
    rebuild = "run `uv build --all-packages --clear` to rebuild them"
    if not dist_dir.is_dir():
        return f"{dist_dir} does not exist; {rebuild}"
    wheels_by_prefix = {
        prefix: list(dist_dir.glob(f"{prefix}-*.whl")) for prefix in _DIST_WHEEL_PREFIXES
    }
    missing = [prefix for prefix, wheels in wheels_by_prefix.items() if not wheels]
    if missing:
        return f"{dist_dir} lacks the {', '.join(missing)} wheel; {rebuild}"
    sources = [package_dir / "pyproject.toml" for package_dir in package_dirs]
    for package_dir in package_dirs:
        src_dir = package_dir / "src"
        sources.extend(
            path
            for path in src_dir.rglob("*")
            if path.is_file() and _is_packaged_source(path.relative_to(src_dir))
        )
    wheels = [wheel for wheels in wheels_by_prefix.values() for wheel in wheels]
    oldest_wheel = min(wheels, key=lambda path: path.stat().st_mtime)
    newest_source = max(sources, key=lambda path: path.stat().st_mtime)
    if oldest_wheel.stat().st_mtime < newest_source.stat().st_mtime:
        return f"{oldest_wheel.name} in {dist_dir} is older than {newest_source}; {rebuild}"
    return None


def test_wheel_archives_are_disjoint_and_complete(tmp_path: Path) -> None:
    wheel_out = tmp_path / "wheels"
    wheel_out.mkdir()
    for idx, pkg_dir in enumerate(_PACKAGE_DIRS):
        staged_dir = tmp_path / f"pkg_{idx}"
        staged_dir.mkdir()
        for meta_file in ("pyproject.toml", "README.md", "LICENSE", "THIRD_PARTY_NOTICES.md"):
            if (pkg_dir / meta_file).exists():
                shutil.copy2(pkg_dir / meta_file, staged_dir / meta_file)
        shutil.copytree(
            pkg_dir / "src",
            staged_dir / "src",
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.egg-info"),
        )
        result = subprocess.run(  # noqa: S603 - fixed local wheel build probe
            [
                sys.executable,
                "-c",
                (
                    "import sys; from setuptools.build_meta import build_wheel; "
                    "build_wheel(sys.argv[1])"
                ),
                str(wheel_out),
            ],
            cwd=staged_dir,
            check=False,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert result.returncode == 0, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"

    _assert_wheel_triplet_disjoint(wheel_out)
    for wheel_prefix in ("chestnut_pci-", "chestnut_runtime-"):
        (wheel_path,) = wheel_out.glob(f"{wheel_prefix}*.whl")
        with zipfile.ZipFile(wheel_path) as archive:
            assert any(
                name.endswith(".dist-info/licenses/THIRD_PARTY_NOTICES.md")
                for name in archive.namelist()
            ), wheel_path


def _make_package_sources(root: Path) -> tuple[Path, ...]:
    package_dirs = (root / "pci", root / "runtime", root / "pytorch")
    for package_dir in package_dirs:
        (package_dir / "src" / "pkg").mkdir(parents=True)
        (package_dir / "pyproject.toml").write_text("[project]\n")
        (package_dir / "src" / "pkg" / "__init__.py").write_text("")
        os.utime(package_dir / "pyproject.toml", (1_000, 1_000))
        os.utime(package_dir / "src" / "pkg" / "__init__.py", (1_000, 1_000))
    return package_dirs


def _make_dist_wheels(dist_dir: Path) -> None:
    dist_dir.mkdir()
    for prefix in _DIST_WHEEL_PREFIXES:
        wheel = dist_dir / f"{prefix}-0.1.0-py3-none-any.whl"
        wheel.write_bytes(b"")
        os.utime(wheel, (2_000, 2_000))


def test_dist_wheels_newer_than_every_source_are_current(tmp_path: Path) -> None:
    package_dirs = _make_package_sources(tmp_path)
    _make_dist_wheels(tmp_path / "dist")
    assert _why_dist_wheels_are_not_current(tmp_path / "dist", package_dirs) is None


def test_a_dist_wheel_older_than_a_source_file_is_stale(tmp_path: Path) -> None:
    package_dirs = _make_package_sources(tmp_path)
    _make_dist_wheels(tmp_path / "dist")
    changed = package_dirs[1] / "src" / "pkg" / "__init__.py"
    os.utime(changed, (3_000, 3_000))
    reason = _why_dist_wheels_are_not_current(tmp_path / "dist", package_dirs)
    assert reason is not None
    assert str(changed) in reason
    assert "uv build --all-packages --clear" in reason


def test_a_missing_dist_wheel_is_not_current(tmp_path: Path) -> None:
    package_dirs = _make_package_sources(tmp_path)
    _make_dist_wheels(tmp_path / "dist")
    (tmp_path / "dist" / "chestnut_runtime-0.1.0-py3-none-any.whl").unlink()
    reason = _why_dist_wheels_are_not_current(tmp_path / "dist", package_dirs)
    assert reason is not None
    assert "chestnut_runtime" in reason
    assert "uv build --all-packages --clear" in reason


def test_no_dist_directory_is_not_current(tmp_path: Path) -> None:
    package_dirs = _make_package_sources(tmp_path)
    reason = _why_dist_wheels_are_not_current(tmp_path / "dist", package_dirs)
    assert reason is not None
    assert "uv build --all-packages --clear" in reason


def test_caches_newer_than_the_dist_wheels_do_not_make_them_stale(tmp_path: Path) -> None:
    package_dirs = _make_package_sources(tmp_path)
    _make_dist_wheels(tmp_path / "dist")
    src_dir = package_dirs[2] / "src"
    ignored = (
        src_dir / "pkg" / "__pycache__" / "__init__.cpython-313.pyc",
        src_dir / "pkg" / "stray.pyc",
        src_dir / "pkg.egg-info" / "PKG-INFO",
    )
    for path in ignored:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"")
        os.utime(path, (3_000, 3_000))
    assert _why_dist_wheels_are_not_current(tmp_path / "dist", package_dirs) is None


def test_wheels_uv_build_left_in_dist_are_disjoint_and_complete() -> None:
    # `uv build` makes each wheel from an sdist, a path the fresh build above does not take.
    dist_dir = REPO_ROOT / "dist"
    reason = _why_dist_wheels_are_not_current(dist_dir, _PACKAGE_DIRS)
    if reason is not None:
        pytest.skip(reason)
    _assert_wheel_triplet_disjoint(dist_dir)


def test_native_build_path_preserves_user_path(monkeypatch: pytest.MonkeyPatch) -> None:
    package = importlib.import_module("chestnut_py")
    monkeypatch.setattr(sys, "executable", "/venv/bin/python")
    monkeypatch.setenv("PATH", "/user/bin:/usr/bin")
    expected_path = f"/venv/bin{os.pathsep}/user/bin:/usr/bin"
    assert package._native_build_path() == expected_path
    assert os.environ["PATH"] == "/user/bin:/usr/bin"


def test_native_extension_cache_is_specific_to_the_torch_version(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    package = importlib.import_module("chestnut_py")
    monkeypatch.setattr(torch, "__version__", "2.15.0")
    current = package._native_extension_name()
    monkeypatch.setattr(torch, "__version__", "2.15.1+cpu")
    upgraded = package._native_extension_name()
    assert current != upgraded
    assert current.isidentifier()
    assert upgraded.isidentifier()


def test_missing_native_compiler_has_an_actionable_error(monkeypatch: pytest.MonkeyPatch) -> None:
    package = importlib.import_module("chestnut_py")
    monkeypatch.setenv("CXX", "chestnut-compiler-that-does-not-exist")
    with pytest.raises(
        RuntimeError, match=r"C\+\+ compiler.*chestnut-compiler-that-does-not-exist"
    ):
        package._check_native_compiler("/missing")


def test_native_compiler_check_accepts_a_wrapped_cxx_command(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    package = importlib.import_module("chestnut_py")
    launcher = tmp_path / "ccache"
    launcher.write_text("#!/bin/sh\n")
    launcher.chmod(0o755)
    monkeypatch.setenv("CXX", "ccache clang++ -O2")
    package._check_native_compiler(str(tmp_path))


def test_import_registers_device_without_opening_hardware() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import torch, chestnut_py; "
                "assert torch._C._get_privateuse1_backend_name() == 'chestnut'; "
                "assert hasattr(torch, 'chestnut'); "
                "assert not torch.chestnut.is_initialized(); "
                "assert chestnut_py._state.extension is None"
            ),
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"


def test_distribution_declares_autoload_and_doctor_entry_points() -> None:
    backend_eps = entry_points(group="torch.backends", name="chestnut")
    assert [ep.value for ep in backend_eps] == ["chestnut_py._autoload:autoload"]
    script_eps = entry_points(group="console_scripts", name="chestnut-doctor")
    assert [ep.value for ep in script_eps] == ["chestnut_runtime._cli:main"]
    doctor_eps = entry_points(group="chestnut.doctor", name="pytorch")
    assert [ep.value for ep in doctor_eps] == ["chestnut_py._cli:pytorch_doctor_hooks"]


def test_torch_import_autoloads_chestnut_lazily_and_honors_opt_outs() -> None:
    base_env = os.environ.copy()
    base_env.pop("TORCH_DEVICE_BACKEND_AUTOLOAD", None)
    base_env.pop("CHESTNUT_AUTOLOAD", None)

    cases: tuple[tuple[dict[str, str], str], ...] = (
        (
            base_env,
            (
                "import sys, torch; "
                "assert 'chestnut_py' in sys.modules; "
                "assert hasattr(torch, 'chestnut'); "
                "assert not torch.chestnut.is_initialized(); "
                "assert sys.modules['chestnut_py']._state.extension is None"
            ),
        ),
        (
            {**base_env, "TORCH_DEVICE_BACKEND_AUTOLOAD": "0"},
            (
                "import sys, torch; "
                "assert 'chestnut_py' not in sys.modules; "
                "assert not hasattr(torch, 'chestnut')"
            ),
        ),
        (
            {**base_env, "CHESTNUT_AUTOLOAD": "0"},
            (
                "import sys, torch; "
                "assert 'chestnut_py' not in sys.modules; "
                "assert not hasattr(torch, 'chestnut')"
            ),
        ),
    )

    for env, code in cases:
        result = subprocess.run(  # noqa: S603 - fixed interpreter invocation
            [sys.executable, "-c", code],
            env=env,
            check=False,
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert result.returncode == 0, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"


def test_chestnut_first_import_and_cli_subprocesses_do_not_circular_crash() -> None:
    base_env = os.environ.copy()
    base_env.pop("TORCH_DEVICE_BACKEND_AUTOLOAD", None)
    base_env.pop("CHESTNUT_AUTOLOAD", None)

    chestnut_first = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import chestnut_py, torch; "
                "assert hasattr(torch, 'chestnut'); "
                "assert not torch.chestnut.is_initialized(); "
                "assert chestnut_py._state.extension is None"
            ),
        ],
        env=base_env,
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert chestnut_first.returncode == 0, (
        f"stdout:\n{chestnut_first.stdout}\nstderr:\n{chestnut_first.stderr}"
    )

    module_help = subprocess.run(
        [sys.executable, "-m", "chestnut_py", "--help"],
        env=base_env,
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert module_help.returncode == 0, (
        f"stdout:\n{module_help.stdout}\nstderr:\n{module_help.stderr}"
    )

    runtime_module_help = subprocess.run(
        [sys.executable, "-m", "chestnut_runtime", "--help"],
        env=base_env,
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert runtime_module_help.returncode == 0, (
        f"stdout:\n{runtime_module_help.stdout}\nstderr:\n{runtime_module_help.stderr}"
    )

    doctor_bin = Path(sys.executable).with_name("chestnut-doctor")
    script_help = subprocess.run(  # noqa: S603 - venv console_script binary
        [str(doctor_bin), "--help"],
        env=base_env,
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert script_help.returncode == 0, (
        f"stdout:\n{script_help.stdout}\nstderr:\n{script_help.stderr}"
    )
