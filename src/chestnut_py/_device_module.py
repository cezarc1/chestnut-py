import contextlib
import math
import struct
from types import ModuleType
from typing import TYPE_CHECKING

import torch

import chestnut_py as _pkg
from chestnut_py import _compat
from chestnut_py._extension import (
    _call_load_extension,
    _current_init_lock,
    _current_state,
    _get_module_pid,
    _set_module_pid,
)

if TYPE_CHECKING:
    from collections.abc import Generator

    from chestnut_py._protocol import MemoryContext
    from chestnut_runtime import MemoryContext as RealMemoryContext
    from chestnut_runtime.gpu_telemetry import DeviceTelemetry, GpuTelemetry
    from chestnut_runtime.nv_memory_context import NvMemoryContext
    from chestnut_runtime.stream_options import StreamOptions

_RNG_STATE_BYTES = 16
_DEFAULT_TIMEOUT_SECONDS = 60.0
_MIN_INT64_SEED = -(1 << 63)
_MAX_UINT64_SEED = (1 << 64) - 1


def _has_usb_adapter() -> bool:
    from chestnut_pci import usb  # noqa: PLC0415 - avoid eager USB discovery at import
    from chestnut_pci.errors import ChestnutError  # noqa: PLC0415

    try:
        return bool(usb.discover_usb_devices())
    except (ChestnutError, OSError):
        return False


def _is_in_bad_fork() -> bool:
    return _current_state().in_bad_fork or _pkg.os.getpid() != _get_module_pid()


def _is_initialized() -> bool:
    return _current_state().initialized and not _is_in_bad_fork()


def _has_native_child_context() -> bool:
    extension = _current_state().extension
    if extension is None:
        return False
    probe = getattr(extension, "has_current_process_context", None)
    return bool(probe()) if callable(probe) else False


def _check_not_forked() -> None:
    if _is_in_bad_fork():
        msg = (
            "Chestnut memory context cannot be inherited across a fork; "
            "register a new context in this process"
        )
        raise RuntimeError(msg)


def _resolve_open_options(
    *,
    timeout: float | None = None,
    high_performance: bool | None = None,
) -> tuple[float, bool]:
    resolved_timeout = (
        float(_pkg.os.environ.get("CHESTNUT_TIMEOUT", str(_DEFAULT_TIMEOUT_SECONDS)))
        if timeout is None
        else float(timeout)
    )
    if not math.isfinite(resolved_timeout) or resolved_timeout <= 0:
        msg = f"Chestnut timeout must be finite and positive, got {resolved_timeout!r}"
        raise ValueError(msg)
    resolved_high_performance = (
        _pkg.os.environ.get("CHESTNUT_HIGH_PERFORMANCE", "1") != "0"
        if high_performance is None
        else high_performance
    )
    return resolved_timeout, resolved_high_performance


def _pack_rng_state(seed: int, offset: int = 0) -> torch.Tensor:
    packed = struct.pack("<QQ", seed & _MAX_UINT64_SEED, offset & _MAX_UINT64_SEED)
    return torch.frombuffer(bytearray(packed), dtype=torch.uint8).clone()


def _validate_rng_state_tensor(state: torch.Tensor) -> torch.Tensor:
    if not isinstance(state, torch.Tensor):
        msg = "Chestnut RNG state must be a torch.Tensor"
        raise TypeError(msg)
    if state.device.type != "cpu" or state.dtype != torch.uint8:
        msg = "Chestnut RNG state must be a CPU torch.uint8 tensor"
        raise RuntimeError(msg)
    if state.numel() != _RNG_STATE_BYTES:
        msg = f"Chestnut RNG state must contain exactly {_RNG_STATE_BYTES} bytes"
        raise RuntimeError(msg)
    return state.contiguous()


def _validate_seed(seed: int) -> int:
    if isinstance(seed, bool) or not isinstance(seed, int):
        msg = "Chestnut manual_seed_all expected an integer seed"
        raise TypeError(msg)
    if seed < _MIN_INT64_SEED or seed > _MAX_UINT64_SEED:
        msg = "Chestnut manual_seed_all seed is out of 64-bit integer range"
        raise OverflowError(msg)
    return seed


def _validate_chestnut_device_index(
    device: int | str | torch.device | None,
    *,
    allow_none: bool,
) -> int:
    if device is None:
        if allow_none:
            return 0
        msg = "Expected a chestnut device or integer index, got None"
        raise ValueError(msg)
    if isinstance(device, bool):
        msg = f"Expected a chestnut device or integer index, got {device!r}"
        raise TypeError(msg)
    if isinstance(device, int):
        return device
    try:
        parsed = torch.device(device)
    except RuntimeError as error:
        raise ValueError(str(error)) from error
    if parsed.type != "chestnut":
        msg = f"Expected a chestnut device, got {parsed}"
        raise ValueError(msg)
    return parsed.index or 0


class _ChestnutDeviceModule(ModuleType):
    def __init__(self) -> None:
        super().__init__("chestnut")

    @staticmethod
    def is_available() -> bool:
        return _pkg.is_available()

    @staticmethod
    def is_initialized() -> bool:
        return _is_initialized()

    @staticmethod
    def _lazy_init() -> None:
        if _is_initialized():
            return
        if _is_in_bad_fork() and _has_native_child_context():
            with _current_init_lock():
                state = _current_state()
                state.in_bad_fork = False
                _set_module_pid(_pkg.os.getpid())
                state.initialized = True
            return
        _check_not_forked()
        with _current_init_lock():
            state = _current_state()
            if _is_initialized() or state.lazy_initializing:
                return
            previous_lazy = state.lazy_initializing
            state.lazy_initializing = True
            try:
                resolved_timeout, resolved_high_performance = _resolve_open_options()
                from chestnut_runtime import (  # noqa: PLC0415 - open hardware lazily
                    open_card_context,
                )

                ctx = open_card_context(
                    timeout=resolved_timeout,
                    high_performance=resolved_high_performance,
                )
                try:
                    _pkg.register_device(ctx)
                except BaseException:
                    with contextlib.suppress(Exception):
                        ctx.close()
                    raise
                state.auto_context = ctx
            finally:
                state.lazy_initializing = previous_lazy

    @staticmethod
    def init(
        *,
        timeout: float | None = None,
        high_performance: bool | None = None,
        stream_options: "StreamOptions | None" = None,
    ) -> "RealMemoryContext | NvMemoryContext":
        return _pkg.init(
            timeout=timeout,
            high_performance=high_performance,
            stream_options=stream_options,
        )

    @staticmethod
    def current_context() -> "MemoryContext | None":
        return _pkg.current_context()

    @staticmethod
    def get_amp_supported_dtype() -> list[torch.dtype]:
        return [torch.bfloat16, torch.float16]

    @staticmethod
    def _is_in_bad_fork() -> bool:
        return _is_in_bad_fork()

    @staticmethod
    def device_count() -> int:
        return 1 if _pkg.is_available() else 0

    @staticmethod
    def current_device() -> int:
        state = _current_state()
        if state.extension is None:
            return 0
        return int(state.extension.current_device())

    @staticmethod
    def set_device(device: int | str | torch.device) -> None:
        index = _validate_chestnut_device_index(device, allow_none=False)
        if index != 0:
            msg = "Chestnut supports only device index 0"
            raise RuntimeError(msg)
        state = _current_state()
        if _is_initialized() and state.extension is not None:
            state.extension.set_device(index)

    @staticmethod
    @contextlib.contextmanager
    def device(device: int | str | torch.device | None) -> "Generator[None]":
        if device is not None:
            index = _validate_chestnut_device_index(device, allow_none=False)
            if index != 0:
                msg = "Chestnut supports only device index 0"
                raise RuntimeError(msg)
        yield

    @staticmethod
    def get_device_name(device: int | str | torch.device | None = None) -> str:
        index = _validate_chestnut_device_index(device, allow_none=True)
        if index != 0:
            msg = f"Chestnut supports only device index 0, got {index}"
            raise ValueError(msg)
        product = ""
        from chestnut_pci import usb  # noqa: PLC0415 - passive USB lookup
        from chestnut_pci.errors import ChestnutError  # noqa: PLC0415

        try:
            devices = usb.discover_usb_devices()
        except (ChestnutError, OSError):
            devices = ()
        if devices:
            raw_product = getattr(devices[0], "product", None)
            if isinstance(raw_product, str):
                product = raw_product.strip()
        # The open card's own name (NvMemoryContext's), else the AMD card's, as before.
        name = getattr(_current_state().context, "device_name", None)
        card = name if isinstance(name, str) else "AMD gfx1200"
        if product:
            return f"{product} ({card})"
        return f"Chestnut {card}"

    @staticmethod
    def empty_cache() -> None:
        state = _current_state()
        if (
            _is_initialized()
            and state.context is not None
            and hasattr(state.context, "empty_cache")
        ):
            state.context.empty_cache()

    @staticmethod
    def telemetry(device: int | str | torch.device | None = None) -> "DeviceTelemetry":
        """Snapshot the dock, the PCIe link and the GPU: one read, every value consistent.

        Returns a ``chestnut_runtime.DeviceTelemetry``. Pass it to
        ``chestnut_runtime.assess_telemetry`` for findings such as a downgraded slot link.
        Opens the device if it is not open yet. It does not wait for queued GPU work, so
        the readings describe the card while that work runs. Each call costs a few
        milliseconds of USB traffic; read several values from one snapshot rather than
        calling the single-value getters in a row.
        """
        index = _validate_chestnut_device_index(device, allow_none=True)
        if index != 0:
            msg = f"Chestnut supports only device index 0, got {index}"
            raise ValueError(msg)
        if not _is_initialized():
            _ChestnutDeviceModule._lazy_init()
        context = _current_state().context
        if context is None or not hasattr(context, "read_telemetry"):
            msg = "The registered Chestnut memory context does not report telemetry"
            raise RuntimeError(msg)
        return context.read_telemetry()

    @staticmethod
    def _gpu_telemetry(device: int | str | torch.device | None) -> "GpuTelemetry":
        snapshot = _ChestnutDeviceModule.telemetry(device)
        if snapshot.gpu is None:
            msg = f"Chestnut GPU metrics are unavailable: {snapshot.gpu_unavailable_reason}"
            raise RuntimeError(msg)
        return snapshot.gpu

    @staticmethod
    def _reading(value: float | None, name: str) -> float:
        if value is None:
            msg = f"The card did not report its {name}"
            raise RuntimeError(msg)
        return value

    @staticmethod
    def temperature(device: int | str | torch.device | None = None) -> int:
        """Return the GPU junction (hotspot) temperature in degrees C, like ``torch.cuda``."""
        gpu = _ChestnutDeviceModule._gpu_telemetry(device)
        return round(
            _ChestnutDeviceModule._reading(gpu.hotspot_temperature_c, "hotspot temperature")
        )

    @staticmethod
    def power_draw(device: int | str | torch.device | None = None) -> int:
        """Return the card's average power draw in mW (milliwatts), like ``torch.cuda``."""
        gpu = _ChestnutDeviceModule._gpu_telemetry(device)
        return round(_ChestnutDeviceModule._reading(gpu.power_w, "power draw") * 1000)

    @staticmethod
    def utilization(device: int | str | torch.device | None = None) -> int:
        """Return the percent of time the graphics engine was busy, like ``torch.cuda``."""
        gpu = _ChestnutDeviceModule._gpu_telemetry(device)
        return int(_ChestnutDeviceModule._reading(gpu.utilization_percent, "utilization"))

    @staticmethod
    def memory_usage(device: int | str | torch.device | None = None) -> int:
        """Return the percent of time device memory was being read or written.

        This is memory controller activity, as in ``torch.cuda.memory_usage``, not bytes in
        use. Byte counts are on ``telemetry()`` as ``vram_allocated_bytes`` and friends.
        """
        gpu = _ChestnutDeviceModule._gpu_telemetry(device)
        busy = gpu.memory_utilization_percent
        return int(_ChestnutDeviceModule._reading(busy, "memory utilization"))

    @staticmethod
    def clock_rate(device: int | str | torch.device | None = None) -> int:
        """Return the graphics clock in MHz (megahertz), like ``torch.cuda``."""
        gpu = _ChestnutDeviceModule._gpu_telemetry(device)
        return int(_ChestnutDeviceModule._reading(gpu.clock_mhz, "graphics clock"))

    @staticmethod
    def Event(  # noqa: N802 - match PyTorch's device-module event factory
        *,
        enable_timing: bool = False,
        blocking: bool = False,
        interprocess: bool = False,
    ) -> torch.Event:
        if not _is_initialized():
            _ChestnutDeviceModule._lazy_init()
        return torch.Event(
            device="chestnut",
            enable_timing=enable_timing,
            blocking=blocking,
            interprocess=interprocess,
        )

    @staticmethod
    def synchronize() -> None:
        if not _is_initialized():
            _ChestnutDeviceModule._lazy_init()
        _call_load_extension().synchronize()

    @staticmethod
    def manual_seed(seed: int) -> None:
        _ChestnutDeviceModule.manual_seed_all(seed)

    @staticmethod
    def manual_seed_all(seed: int) -> None:
        if not _is_initialized():
            if _compat.called_from_torch_random():
                validated = _validate_seed(seed)
                with _current_init_lock():
                    state = _current_state()
                    if not _is_initialized():
                        state.pending_seed = validated
                        state.pending_rng_state = None
                        if state.extension is not None:
                            state.extension.manual_seed_all(validated)
                        return
            else:
                _ChestnutDeviceModule._lazy_init()
        with _current_init_lock():
            state = _current_state()
            state.pending_seed = None
            state.pending_rng_state = None
        _call_load_extension().manual_seed_all(seed)

    @staticmethod
    def get_rng_state(device: int | str | torch.device | None = None) -> torch.Tensor:
        index = _validate_chestnut_device_index(device, allow_none=True)
        if index != 0:
            msg = "Chestnut supports only device index 0"
            raise RuntimeError(msg)
        if not _is_initialized():
            if _compat.called_from_torch_random():
                with _current_init_lock():
                    state = _current_state()
                    if not _is_initialized():
                        if state.extension is not None:
                            return state.extension.get_rng_state()
                        if state.pending_rng_state is None:
                            seed = (
                                state.pending_seed
                                if state.pending_seed is not None
                                else int.from_bytes(_pkg.os.urandom(8), "little")
                            )
                            state.pending_rng_state = _pack_rng_state(seed, 0)
                            state.pending_seed = None
                        return state.pending_rng_state.clone()
            else:
                _ChestnutDeviceModule._lazy_init()
        return _call_load_extension().get_rng_state()

    @staticmethod
    def set_rng_state(
        new_state: torch.Tensor,
        device: int | str | torch.device | None = None,
    ) -> None:
        index = _validate_chestnut_device_index(device, allow_none=True)
        if index != 0:
            msg = "Chestnut supports only device index 0"
            raise RuntimeError(msg)
        validated_state = _validate_rng_state_tensor(new_state)
        if not _is_initialized():
            if _compat.called_from_torch_random():
                with _current_init_lock():
                    state = _current_state()
                    if not _is_initialized():
                        state.pending_rng_state = validated_state.clone()
                        state.pending_seed = None
                        if state.extension is not None:
                            state.extension.set_rng_state(validated_state)
                        return
            else:
                _ChestnutDeviceModule._lazy_init()
        with _current_init_lock():
            state = _current_state()
            state.pending_rng_state = None
            state.pending_seed = None
        _call_load_extension().set_rng_state(validated_state)
