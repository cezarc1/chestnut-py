import hashlib
import importlib
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

from chestnut_runtime.nv_tinygrad import TINYGRAD_COMMIT, VENDOR_DIR

# TinyGrad is only ever imported in a child process, so this worker's sys.modules never holds it.
_PROBE = "from chestnut_runtime.nv_tinygrad import VENDOR_DIR, NvTinygradConflictError, load\n"
_SCRIPTS = Path(__file__).resolve().parents[3] / "scripts"
_CHECKOUT = Path(os.environ.get("TINYGRAD_CHECKOUT", "~/Code/tinygrad")).expanduser()
# Our NVIDIA modules, and the TinyGrad files importing them loads (printed one per line).
_IMPORT_OURS = (
    "import sys\n"
    "from pathlib import Path\n"
    "from chestnut_runtime import nv_context, nv_compute, nv_kernels, nv_tg_boot, nv_tg_requests\n"
    "from chestnut_runtime import nv_launch, nv_memory_context, nv_queue, nv_tg_card, nv_transfer\n"
    "from chestnut_runtime.nv_tinygrad import VENDOR_DIR\n"
    "mods = [m for n, m in sys.modules.items() if n.split('.')[0] == 'tinygrad']\n"
    "print('\\n'.join(Path(m.__file__).relative_to(VENDOR_DIR).as_posix() for m in mods))\n"
)
# What importing TinyGrad's NVIDIA driver used to drag in: its tensor, scheduler, code generation
# and renderers, and the device registry that opens them.
_COMPILER = ("tensor", "engine", "codegen", "schedule", "nn", "uop", "mixin", "renderer", "device")


def _run(script: str) -> str:
    completed = subprocess.run(  # noqa: S603 - fixed local python -c probe
        [sys.executable, "-c", script],
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


@pytest.fixture
def scripts(monkeypatch: pytest.MonkeyPatch) -> tuple[ModuleType, ModuleType]:
    monkeypatch.syspath_prepend(str(_SCRIPTS))  # the scripts import each other by name
    return importlib.import_module("vendor_tinygrad"), importlib.import_module(
        "vendor_tinygrad_closure"
    )


def _manifest() -> dict[str, tuple[str, str]]:
    """`path: (upstream sha256, copy sha256)` from the manifest, after checking its commit."""
    commit_line, *file_lines = (VENDOR_DIR / "tinygrad.manifest").read_text().splitlines()
    assert commit_line == f"commit {TINYGRAD_COMMIT}"
    return {path: (up, copy) for up, copy, path in (line.split("  ") for line in file_lines)}


def test_copy_matches_manifest() -> None:
    listed = _manifest()
    sha256 = {p: hashlib.sha256((VENDOR_DIR / p).read_bytes()).hexdigest() for p in listed}
    assert sha256 == {path: copy for path, (_, copy) in listed.items()}
    on_disk = {f.relative_to(VENDOR_DIR).as_posix() for f in VENDOR_DIR.glob("tinygrad/**/*.py")}
    assert on_disk == listed.keys()
    assert len(listed) == 35  # the files the closure keeps (scripts/vendor_tinygrad_closure.py)


def test_our_modules_load_none_of_tinygrads_compiler() -> None:
    loaded = _run(_IMPORT_OURS).splitlines()
    assert "tinygrad/runtime/support/nv/nvdev.py" in loaded
    assert [f for f in loaded if f.split("/")[1].removesuffix(".py") in _COMPILER] == []


def test_the_copy_holds_only_files_our_modules_load_and_register_tables() -> None:
    # The register tables are read by chip name when the card boots (`NVDev.include`).
    loaded = set(_run(_IMPORT_OURS).splitlines())
    tables = "tinygrad/runtime/autogen/nv_regs/"
    on_disk = {f.relative_to(VENDOR_DIR).as_posix() for f in VENDOR_DIR.glob("tinygrad/**/*.py")}
    assert {f for f in on_disk - loaded if not f.startswith(tables)} == set()
    assert loaded <= on_disk


def test_the_keep_list_is_what_the_closure_computes(
    scripts: tuple[ModuleType, ModuleType],
) -> None:
    # Breaks when our code or kept TinyGrad code reads a generated name the keep-list lacks (run
    # `scripts/vendor_tinygrad_closure.py --write-keep`, then the vendoring script), or when a file
    # the closure keeps is missing from the manifest.
    vendor, closure = scripts
    kept = closure.closure()
    keep_text = (VENDOR_DIR / "tinygrad.keep").read_text()
    assert closure.keep_text(kept, keep_text) == keep_text
    assert kept.files == _manifest().keys()
    for path, names in vendor.read_keep(keep_text).items():
        defined = vendor.defined_names((VENDOR_DIR / path).read_text())
        missing = [n for n in names if not any(d.startswith(n.removesuffix("*")) for d in defined)]
        assert missing == [], path
        assert [n for n in names if not n.endswith("*") and n not in defined] == [], path


def test_trim_keeps_a_definition_with_what_it_names_and_refuses_an_unknown_name(
    scripts: tuple[ModuleType, ModuleType],
) -> None:
    vendor, _ = scripts
    source = (
        "# generated\n"
        "import ctypes\n"
        "u8 = ctypes.c_uint8\n"
        "unused = 1\n"
        "_e: dict[int, str] = {(A_ONE:=1): 'A_ONE', (A_TWO:=2): 'A_TWO'}\n"
        "@c.record\n"
        "class S(c.Struct):\n"
        "  SIZE = 1\n"
        "S.register_fields([('x', u8, 0)])\n"
        "B = A_TWO\n"
    )
    assert vendor.trim(source, ["S", "B"], "m.py") == source.replace("unused = 1\n", "")
    enum = "_e: dict[int, str] = {(A_ONE:=1): 'A_ONE', (A_TWO:=2): 'A_TWO'}\n"
    assert vendor.trim(source, ["A_*"], "m.py") == "# generated\nimport ctypes\n" + enum
    with pytest.raises(vendor.VendorError, match="defines no 'C'"):
        vendor.trim(source, ["C"], "m.py")
    with pytest.raises(vendor.VendorError, match="defines no 'Z_\\*'"):
        vendor.trim(source, ["Z_*"], "m.py")


_HAS_CHECKOUT = (
    subprocess.run(  # noqa: S603 - a fixed git query on a local path
        ["git", "-C", str(_CHECKOUT), "cat-file", "-e", f"{TINYGRAD_COMMIT}^{{commit}}"],  # noqa: S607
        capture_output=True,
        check=False,
    ).returncode
    == 0
    if shutil.which("git") is not None and _CHECKOUT.is_dir()
    else False
)
_needs_checkout = pytest.mark.skipif(
    not _HAS_CHECKOUT, reason=f"no TinyGrad checkout with {TINYGRAD_COMMIT} at {_CHECKOUT}"
)


@_needs_checkout
def test_the_script_reproduces_the_copy_byte_for_byte(
    scripts: tuple[ModuleType, ModuleType], tmp_path: Path
) -> None:
    vendor, _ = scripts
    vendor.stage(_CHECKOUT, tmp_path, VENDOR_DIR)
    made = {f.relative_to(tmp_path).as_posix(): f.read_bytes() for f in tmp_path.rglob("*.py")}
    have = {f.relative_to(VENDOR_DIR).as_posix(): f.read_bytes() for f in VENDOR_DIR.rglob("*.py")}
    assert made == have
    assert (tmp_path / "TINYGRAD_LICENSE").read_bytes() == (
        VENDOR_DIR / "TINYGRAD_LICENSE"
    ).read_bytes()


@_needs_checkout
@pytest.mark.parametrize("damage", ["patch", "keep", "manifest"])
def test_the_script_refuses_and_changes_nothing(
    scripts: tuple[ModuleType, ModuleType], tmp_path: Path, damage: str
) -> None:
    vendor, _ = scripts
    for name in ("tinygrad.manifest", "tinygrad.patch", "tinygrad.keep"):
        shutil.copyfile(VENDOR_DIR / name, tmp_path / name)
    (tmp_path / "tinygrad").mkdir()
    (tmp_path / "tinygrad" / "sentinel.py").write_text("untouched\n")
    damaged = tmp_path / f"tinygrad.{damage}"
    if damage == "patch":  # a hunk removing a line upstream does not have
        damaged.write_text(
            damaged.read_text().replace("-from tinygrad.tensor", "-from tinygrad.tensors")
        )
    elif damage == "keep":
        damaged.write_text(damaged.read_text() + "NO_SUCH_NAME_IN_UPSTREAM\n")
    else:  # an upstream file that is not what the manifest pinned
        first = damaged.read_text().splitlines()[1]
        damaged.write_text(damaged.read_text().replace(first, "0" * 64 + first[64:], 1))
    with pytest.raises(vendor.VendorError):
        vendor.vendor(_CHECKOUT, tmp_path)
    assert [f.name for f in (tmp_path / "tinygrad").iterdir()] == ["sentinel.py"]
    assert not (tmp_path / "TINYGRAD_LICENSE").exists()


def test_load_returns_the_copy() -> None:
    out = _run(
        _PROBE + "import sys\n"
        "from pathlib import Path\n"
        "load('tinygrad.runtime.support.nv.nvdev')\n"
        "names = [n for n in sys.modules if n == 'tinygrad' or n.startswith('tinygrad.')]\n"
        "assert 'tinygrad.runtime.support.nv.nvdev' in names, names\n"
        "files = [Path(sys.modules[n].__file__) for n in names]\n"
        "print([str(f) for f in files if not f.resolve().is_relative_to(VENDOR_DIR)])\n"
    )
    assert out == "[]"


def test_foreign_tinygrad_is_refused(tmp_path: Path) -> None:
    (tmp_path / "tinygrad").mkdir()
    (tmp_path / "tinygrad" / "__init__.py").write_text("")
    out = _run(
        _PROBE + f"import sys\nsys.path.insert(0, {str(tmp_path)!r})\nimport tinygrad\n"
        "try:\n"
        "    load('tinygrad.runtime.support.nv.nvdev')\n"
        "except NvTinygradConflictError as e:\n"
        "    print(e)\n"
    )
    assert str((tmp_path / "tinygrad" / "__init__.py").resolve()) in out
    assert str(VENDOR_DIR) in out


def test_a_foreign_namespace_tinygrad_is_refused_naming_where_it_came_from(tmp_path: Path) -> None:
    # A namespace package has no __file__: the refusal must not name the current directory.
    (tmp_path / "tinygrad").mkdir()  # no __init__.py
    out = _run(
        _PROBE + f"import sys\nsys.path.insert(0, {str(tmp_path)!r})\nimport tinygrad\n"
        "try:\n"
        "    load('tinygrad.runtime.support.nv.nvdev')\n"
        "except NvTinygradConflictError as e:\n"
        "    print(e)\n"
    )
    assert str((tmp_path / "tinygrad").resolve()) in out
    assert f"from {Path.cwd()};" not in out


def test_the_users_dev_and_gmmu_cannot_change_what_the_copy_builds() -> None:
    # DEV picks the renderer, arch and launch-block layout; GMMU=0 skips the page tables in
    # mm.valloc. Both are ours, whatever the shell set before the first load.
    out = _run(
        _PROBE + "import os\n"
        "os.environ['DEV'], os.environ['GMMU'] = 'AMD', '0'\n"
        "program = load('tinygrad.runtime.support.nv.program')\n"
        "helpers = load('tinygrad.helpers')\n"
        "print(program.target_for('NV') == helpers.Target('NV', 'CC', 'sm_89'),\n"
        "      helpers.getenv('GMMU', 1))\n"
    )
    assert out == "True 1"


# The NVIDIA compute modules, loaded only when an NVIDIA card is opened (plan, Global
# constraints), as `sys.modules` prefixes: those allowed to reach TinyGrad, and above them
# `nv_memory_context`, its family mixins (`nv_kernel_calls`, `nv_elementwise_calls`,
# `nv_coverage_calls`) and its `nv_memory_pool` and `nv_unsupported`.
_NV_COMPUTE = tuple(
    f"chestnut_runtime.{m}"
    for m in (
        "nv_tinygrad",
        "nv_tg_",
        "nv_compute",
        "nv_launch",
        "nv_queue",
        "nv_transfer",
        "nv_kernels",
        "nv_context",
        "nv_memory_context",
        "nv_kernel_calls",
        "nv_elementwise_calls",
        "nv_coverage_calls",
        "nv_memory_pool",
        "nv_unsupported",
    )
)


def test_default_imports_and_smi_help_load_no_tinygrad() -> None:
    # Breaks if smi, _cli, the AMD path, card_context (open_card_context, which imports
    # nv_memory_context only for an RTX 4090) or chestnut_py imports an NVIDIA compute module
    # at import time. `chestnut-smi --help` exits in argparse before any device access.
    out = _run(
        "import contextlib, io, sys\n"
        "import chestnut_runtime, chestnut_runtime._cli, chestnut_runtime.memory_context\n"
        "import chestnut_runtime.card_context, chestnut_py._device_module\n"
        "assert callable(chestnut_runtime.open_card_context)\n"
        "import chestnut_pci, chestnut_py\n"
        "from chestnut_runtime.smi import main\n"
        "with contextlib.redirect_stdout(out := io.StringIO()), contextlib.suppress(SystemExit):\n"
        "    main(['--help'])\n"
        "assert out.getvalue().startswith('usage: chestnut-smi'), out.getvalue()\n"
        f"nv = {_NV_COMPUTE!r} + ('tinygrad.',)\n"
        "print(sorted(n for n in sys.modules if n == 'tinygrad' or n.startswith(nv)))\n"
    )
    assert out == "[]"


def test_a_refusal_leaves_the_import_path_and_the_environment_as_they_were(
    tmp_path: Path,
) -> None:
    # Breaks if `load` changes anything before it knows it will refuse.
    (tmp_path / "tinygrad").mkdir()
    (tmp_path / "tinygrad" / "__init__.py").write_text("")
    out = _run(
        _PROBE + f"import os, sys\nsys.path.insert(0, {str(tmp_path)!r})\nimport tinygrad\n"
        "os.environ.pop('NV_OVERRIDE', None), os.environ.pop('DEV', None)\n"
        "path, env = list(sys.path), dict(os.environ)\n"
        "try:\n"
        "    load('tinygrad.helpers')\n"
        "except NvTinygradConflictError:\n"
        "    print(sys.path == path, dict(os.environ) == env)\n"
    )
    assert out == "True True"


def test_a_foreign_tinygrad_on_the_path_but_not_imported_loses_to_the_copy(
    tmp_path: Path,
) -> None:
    (tmp_path / "tinygrad").mkdir()
    (tmp_path / "tinygrad" / "__init__.py").write_text("")
    out = _run(
        _PROBE + f"import sys\nsys.path.insert(0, {str(tmp_path)!r})\n"
        "helpers = load('tinygrad.helpers')\n"
        "print(sys.modules['tinygrad'].__file__.startswith(str(VENDOR_DIR)), helpers.__name__)\n"
    )
    assert out == "True tinygrad.helpers"


def test_load_twice_returns_the_same_module_and_changes_nothing_the_second_time() -> None:
    out = _run(
        _PROBE + "import os, sys\n"
        "first = load('tinygrad.helpers')\n"
        "path, env = list(sys.path), dict(os.environ)\n"
        "second = load('tinygrad.helpers')\n"
        "print(first is second, sys.path == path, dict(os.environ) == env,\n"
        "      sys.path.count(str(VENDOR_DIR)), os.environ['NV_OVERRIDE'])\n"
    )
    assert out == "True True True 1 0"


def test_a_failing_git_in_the_vendoring_script_shows_what_git_said(
    scripts: tuple[ModuleType, ModuleType], tmp_path: Path
) -> None:
    vendor, _ = scripts
    with pytest.raises(vendor.VendorError, match="not a git repository"):
        vendor.stage(tmp_path, tmp_path / "staged", VENDOR_DIR)
