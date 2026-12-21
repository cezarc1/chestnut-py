import contextlib
import os
import sys
from importlib.metadata import version
from typing import TYPE_CHECKING

import torch

_preloaded_submodules = frozenset(name for name in sys.modules if name.startswith("chestnut_py."))

from chestnut_py import _compat  # noqa: E402 - snapshot preloaded submodules first
from chestnut_py._device_module import (  # noqa: E402
    _check_not_forked,
    _ChestnutDeviceModule,
    _has_usb_adapter,
    _is_initialized,
    _resolve_open_options,
)
from chestnut_py._extension import (  # noqa: E402, F401 - package-level re-exports
    _MODULE_PID,
    _NATIVE_EXTRA_CFLAGS,
    _check_native_compiler,
    _ensure_fork_hook_registered,
    _extension_fingerprint,
    _extension_lock,
    _init_lock,
    _load_extension,
    _load_prebuilt_extension,
    _native_build_path,
    _native_extension_name,
    _RegistrationState,
    _state,
)
from chestnut_py._protocol import (  # noqa: E402, F401 - package-level re-exports
    MemoryContext,
    _NativeExtension,
)

if TYPE_CHECKING:
    from chestnut_runtime import MemoryContext as RealMemoryContext
    from chestnut_runtime.nv_memory_context import NvMemoryContext
    from chestnut_runtime.stream_options import StreamOptions

__version__ = version("chestnut-py")


def _register_torch_backend() -> None:
    with _init_lock:
        _ensure_fork_hook_registered()
        backend_name = _compat.get_privateuse1_backend_name()
        if backend_name == "privateuseone":
            torch.utils.rename_privateuse1_backend("chestnut")
        elif backend_name != "chestnut":
            msg = f"PrivateUse1 is already registered as {backend_name!r}"
            raise RuntimeError(msg)
        if not _state.methods_generated and not hasattr(torch.Tensor, "is_chestnut"):
            torch.utils.generate_methods_for_privateuse1_backend(for_storage=True)
        _state.methods_generated = True
        if not hasattr(torch, "chestnut"):
            _compat.register_device_module("chestnut", _ChestnutDeviceModule())


def _clear_native_context_locked() -> None:
    extension = _state.extension
    if extension is not None:
        clear_fn = getattr(extension, "clear_context", None)
        if callable(clear_fn):
            clear_fn()


def _close_auto_context_locked(*, exclude: MemoryContext | None = None) -> None:
    auto_to_close = _state.auto_context
    if auto_to_close is None or auto_to_close is exclude:
        return
    try:
        auto_to_close.close()
    finally:
        if getattr(auto_to_close, "_closed", False) or getattr(auto_to_close, "closed", False):
            _clear_native_context_locked()
            _state.auto_context = None
            _state.context = None
            _state.initialized = False
    _clear_native_context_locked()
    _state.auto_context = None
    _state.context = None
    _state.initialized = False


def register_device(context: MemoryContext) -> None:
    """Register the dense ``chestnut`` device and its memory context."""
    global _MODULE_PID  # noqa: PLW0603 - adopt child PID when registering a fresh context
    current_pid = os.getpid()
    with _init_lock:
        _close_auto_context_locked(exclude=context)
        previous_lazy = _state.lazy_initializing
        _state.lazy_initializing = True
        try:
            extension = _load_extension()
            extension.set_context(context)
            if _state.pending_rng_state is not None:
                pending_rng_state = _state.pending_rng_state
                _state.pending_rng_state = None
                _state.pending_seed = None
                extension.set_rng_state(pending_rng_state)
            elif _state.pending_seed is not None:
                pending_seed = _state.pending_seed
                _state.pending_seed = None
                extension.manual_seed_all(pending_seed)
            _register_torch_backend()
            from chestnut_py import (  # noqa: PLC0415 - needs torch backend
                _attention,
                _coverage,
                _decompositions,
                _generic,
            )

            _generic.register()
            _coverage.register()
            _attention.register()
            _decompositions.install()
            # Module.to moves CUDA parameters in place via ``param.data =``, which PyTorch refuses
            # for PrivateUse1 tensors. Swapping keeps each Parameter object, so tied weights and
            # optimizers built before the move keep working, as on CUDA.
            torch.__future__.set_swap_module_params_on_conversion(True)
            _state.in_bad_fork = False
            _MODULE_PID = current_pid
            _state.context = context
            _state.initialized = True
        finally:
            _state.lazy_initializing = previous_lazy


def init(
    *,
    timeout: float | None = None,
    high_performance: bool | None = None,
    stream_options: "StreamOptions | None" = None,
) -> "RealMemoryContext | NvMemoryContext":
    """Open and register the context of the card in the dock (``open_card_context``)."""
    _check_not_forked()
    resolved_timeout, resolved_high_performance = _resolve_open_options(
        timeout=timeout,
        high_performance=high_performance,
    )
    from chestnut_runtime import (  # noqa: PLC0415 - open hardware only when requested
        open_card_context,
    )

    with _init_lock:
        _close_auto_context_locked()
        previous_lazy = _state.lazy_initializing
        _state.lazy_initializing = True
        try:
            # Passes stream_options to MemoryContext.open only when given, as this did.
            ctx = open_card_context(
                timeout=resolved_timeout,
                high_performance=resolved_high_performance,
                stream_options=stream_options,
            )
            try:
                register_device(ctx)
            except BaseException:
                with contextlib.suppress(Exception):
                    ctx.close()
                raise
            _state.auto_context = ctx
            return ctx
        finally:
            _state.lazy_initializing = previous_lazy


def current_context() -> MemoryContext | None:
    """Return the currently registered Chestnut memory context, or ``None``."""
    return _state.context


def _tensor_context(tensor: torch.Tensor) -> MemoryContext:
    return _load_extension().tensor_context(tensor)


def _reserve_rng_state(count: int) -> tuple[int, int]:
    return _load_extension().reserve_rng_state(count)


def is_available() -> bool:
    """Return whether Chestnut has an active context or a discoverable USB adapter."""
    if _is_initialized() and _state.context is not None:
        return True
    return _has_usb_adapter()


from chestnut_py import _autoload as _autoload  # noqa: E402 - expose autoload module

_loaded_only_for_autoload = (
    os.environ.get("CHESTNUT_AUTOLOAD", "1") == "0" and _compat.in_torch_backend_autoload()
)
if not _loaded_only_for_autoload:
    _register_torch_backend()

__all__ = [
    "MemoryContext",
    "__version__",
    "current_context",
    "init",
    "is_available",
    "register_device",
]
