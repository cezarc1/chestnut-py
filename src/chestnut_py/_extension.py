import contextlib
import hashlib
import importlib.util
import os
import re
import shlex
import shutil
import sys
import threading
from importlib import import_module
from importlib.machinery import EXTENSION_SUFFIXES
from pathlib import Path
from typing import TYPE_CHECKING, cast

import torch

import chestnut_py as _pkg
from chestnut_py import _compat

if TYPE_CHECKING:
    from chestnut_py._protocol import MemoryContext, _NativeExtension
    from chestnut_runtime import MemoryContext as RealMemoryContext
    from chestnut_runtime.nv_memory_context import NvMemoryContext

_EXTENSION_NAME = "_chestnut_device_native"
_NATIVE_EXTRA_CFLAGS: tuple[str, ...] = ("-std=c++20", "-fvisibility=hidden")
_MODULE_PID = os.getpid()
_extension_lock = threading.RLock()
_init_lock = threading.RLock()
_fork_hook_registered = False


class _RegistrationState:
    def __init__(self) -> None:
        self.extension: _NativeExtension | None = None
        self.methods_generated: bool = False
        self.initialized: bool = False
        self.lazy_initializing: bool = False
        self.in_bad_fork: bool = False
        self.context: MemoryContext | None = None
        self.auto_context: RealMemoryContext | NvMemoryContext | None = None
        self.pending_seed: int | None = None
        self.pending_rng_state: torch.Tensor | None = None


_state = _RegistrationState()


def _current_state() -> _RegistrationState:
    return _pkg._state  # noqa: SLF001


def _current_init_lock() -> threading.RLock:
    return _pkg._init_lock  # noqa: SLF001


def _current_extension_lock() -> threading.RLock:
    return _pkg._extension_lock  # noqa: SLF001


def _get_module_pid() -> int:
    return _pkg._MODULE_PID  # noqa: SLF001


def _set_module_pid(pid: int) -> None:
    _pkg._MODULE_PID = pid  # noqa: SLF001


def _call_load_extension() -> "_NativeExtension":
    return _pkg._load_extension()  # noqa: SLF001


def _after_fork_in_child() -> None:
    state = _current_state()
    was_active = state.initialized or state.extension is not None
    _pkg._extension_lock = threading.RLock()  # noqa: SLF001
    _pkg._init_lock = threading.RLock()  # noqa: SLF001
    state.lazy_initializing = False
    state.initialized = False
    state.context = None
    state.auto_context = None
    if was_active:
        state.in_bad_fork = True
    else:
        state.in_bad_fork = False
        _set_module_pid(_pkg.os.getpid())


def _ensure_fork_hook_registered() -> None:
    global _fork_hook_registered  # noqa: PLW0603 - one-time os.register_at_fork guard
    if not _fork_hook_registered and hasattr(_pkg.os, "register_at_fork"):
        _pkg.os.register_at_fork(after_in_child=_after_fork_in_child)
        _fork_hook_registered = True


def _native_extension_name() -> str:
    torch_version = re.sub(r"\W", "_", torch.__version__)
    return f"{_EXTENSION_NAME}_torch{torch_version}"


def _native_build_path() -> str:
    scripts_directory = Path(sys.executable).parent
    user_path = _pkg.os.environ.get("PATH")
    if user_path is not None and user_path != "":
        return _pkg.os.pathsep.join((str(scripts_directory), user_path))
    return str(scripts_directory)


def _split_compiler_command(raw_cxx: str) -> list[str]:
    try:
        parts = shlex.split(raw_cxx)
    except ValueError as exc:
        msg = f"Invalid CXX compiler command {raw_cxx!r}: {exc}"
        raise RuntimeError(msg) from exc
    return parts or ["c++"]


def _check_native_compiler(build_path: str) -> None:
    compiler = _split_compiler_command(_pkg.os.environ.get("CXX", "c++"))[0]
    if shutil.which(compiler, path=build_path) is None:
        msg = (
            f"Chestnut native extension requires a C++ compiler; {compiler!r} was not found. "
            "Install Xcode Command Line Tools with `xcode-select --install`, or set CXX to "
            "a working C++ compiler."
        )
        raise RuntimeError(msg)


def _extension_fingerprint(source: Path, build_path: str = "") -> str:
    hasher = hashlib.sha256()
    native_files = sorted(
        {source, *source.parent.glob("*.cpp"), *source.parent.glob("*.hpp")},
        key=lambda path: path.name,
    )
    hasher.update(len(native_files).to_bytes(8, "little"))
    for native_file in native_files:
        encoded_name = native_file.name.encode("utf-8")
        hasher.update(len(encoded_name).to_bytes(8, "little"))
        hasher.update(encoded_name)
        payload = native_file.read_bytes()
        hasher.update(len(payload).to_bytes(8, "little"))
        hasher.update(payload)

    cxx = _pkg.os.environ.get("CXX", "c++")
    try:
        compiler = _split_compiler_command(cxx)[0]
    except RuntimeError:
        compiler = ""
    resolved_cxx = shutil.which(compiler, path=build_path or None) or "" if compiler else ""
    cxx_stat = ""
    if resolved_cxx:
        with contextlib.suppress(OSError):
            stat_result = Path(resolved_cxx).stat()
            cxx_stat = f"{stat_result.st_mtime_ns}:{stat_result.st_size}"
    torch_root = (
        str(Path(torch.__file__).resolve().parent) if getattr(torch, "__file__", None) else ""
    )
    torch_git = str(getattr(getattr(torch, "version", None), "git_version", "") or "")
    metadata = (
        torch.__version__,
        torch_git,
        torch_root,
        f"{sys.version_info[0]}.{sys.version_info[1]}",
        getattr(sys, "abiflags", ""),
        sys.platform,
        cxx,
        resolved_cxx,
        cxx_stat,
        *_NATIVE_EXTRA_CFLAGS,
        _pkg.os.environ.get("CFLAGS", ""),
        _pkg.os.environ.get("CXXFLAGS", ""),
        _pkg.os.environ.get("LDFLAGS", ""),
        _pkg.os.environ.get("MACOSX_DEPLOYMENT_TARGET", ""),
        _pkg.os.environ.get("SDKROOT", ""),
    )
    for item in metadata:
        encoded = item.encode("utf-8")
        hasher.update(len(encoded).to_bytes(8, "little"))
        hasher.update(encoded)
    return hasher.hexdigest()


def _find_built_extension(build_dir: Path, ext_name: str) -> Path | None:
    candidates = [build_dir / f"{ext_name}{suffix}" for suffix in EXTENSION_SUFFIXES]
    so_candidate = build_dir / f"{ext_name}.so"
    if so_candidate not in candidates:
        candidates.append(so_candidate)
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    for candidate in sorted(build_dir.glob(f"{ext_name}*.so")):
        if candidate.is_file():
            return candidate
    return None


def _load_prebuilt_extension(ext_name: str, candidate: Path) -> "_NativeExtension | None":
    spec = importlib.util.spec_from_file_location(ext_name, candidate)
    if spec is None or spec.loader is None:
        return None
    module = importlib.util.module_from_spec(spec)
    previous = sys.modules.get(ext_name)
    sys.modules[ext_name] = module
    try:
        spec.loader.exec_module(module)
    except (ImportError, OSError):
        if previous is None:
            sys.modules.pop(ext_name, None)
        else:
            sys.modules[ext_name] = previous
        return None
    return cast("_NativeExtension", module)


def _write_extension_stamp(stamp_path: Path, digest: str) -> None:
    temp_path = stamp_path.with_name(
        f".{stamp_path.name}.{_pkg.os.getpid()}.{threading.get_ident()}.tmp"
    )
    try:
        stamp_path.parent.mkdir(parents=True, exist_ok=True)
        temp_path.write_text(f"{digest}\n", encoding="utf-8")
        temp_path.replace(stamp_path)
    except OSError:
        with contextlib.suppress(OSError):
            temp_path.unlink()


def _try_load_warm_extension(
    ext_name: str,
    digest: str,
) -> "tuple[_NativeExtension | None, Path | None]":
    try:
        build_dir = _compat.default_cpp_extension_build_directory(ext_name)
    except Exception:  # noqa: BLE001 - fall back to cpp_extension.load if lookup fails
        return None, None
    stamp_path = build_dir / f"{ext_name}.sha256"
    if not stamp_path.is_file():
        return None, stamp_path
    try:
        stamped = stamp_path.read_text(encoding="utf-8").strip()
    except OSError:
        return None, stamp_path
    if stamped != digest:
        with contextlib.suppress(OSError):
            stamp_path.unlink()
        return None, stamp_path
    candidate = _find_built_extension(build_dir, ext_name)
    if candidate is None:
        return None, stamp_path
    return _pkg._load_prebuilt_extension(ext_name, candidate), stamp_path  # noqa: SLF001


def _load_extension() -> "_NativeExtension":
    state = _current_state()
    extension = state.extension
    if extension is not None:
        return extension
    with _current_extension_lock():
        state = _current_state()
        extension = state.extension
        if extension is not None:
            return extension
        source = Path(__file__).parent / "native" / "chestnut_device.cpp"
        if not source.is_file():
            msg = f"Chestnut native extension source is unavailable at {source}"
            raise RuntimeError(msg)
        ext_name = _pkg._native_extension_name()  # noqa: SLF001
        build_path = _pkg._native_build_path()  # noqa: SLF001
        digest = _pkg._extension_fingerprint(source, build_path)  # noqa: SLF001
        warm, stamp_path = _try_load_warm_extension(ext_name, digest)
        if warm is not None:
            state.extension = warm
            return warm

        _pkg._check_native_compiler(build_path)  # noqa: SLF001
        previous_path = _pkg.os.environ.get("PATH")
        try:
            _pkg.os.environ["PATH"] = build_path
            load = import_module("torch.utils.cpp_extension").load
            extension = cast(
                "_NativeExtension",
                load(
                    name=ext_name,
                    sources=[str(source)],
                    extra_cflags=list(_NATIVE_EXTRA_CFLAGS),
                    verbose=False,
                ),
            )
        finally:
            if previous_path is None:
                _pkg.os.environ.pop("PATH", None)
            else:
                _pkg.os.environ["PATH"] = previous_path
        if stamp_path is not None:
            _write_extension_stamp(stamp_path, digest)
        state.extension = extension
    return extension
