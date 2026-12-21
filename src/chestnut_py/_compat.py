import sys
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable
    from types import ModuleType
    from typing import TypeAlias

    import torch

    OpOverload: TypeAlias = torch._ops.OpOverload  # noqa: SLF001


def __getattr__(name: str) -> object:
    if name == "OpOverload":
        import torch  # noqa: PLC0415 - only needed at call time

        return torch._ops.OpOverload  # noqa: SLF001
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)


def get_privateuse1_backend_name() -> str:
    import torch  # noqa: PLC0415 - only needed at call time

    return str(torch._C._get_privateuse1_backend_name())  # noqa: SLF001


def register_device_module(name: str, module: "ModuleType") -> None:
    import torch  # noqa: PLC0415 - only needed at call time

    torch._register_device_module(name, module)  # noqa: SLF001


def default_cpp_extension_build_directory(name: str) -> Path:
    from torch.utils import cpp_extension  # noqa: PLC0415 - heavy build-system import

    return Path(cpp_extension._get_build_directory(name, verbose=False))  # noqa: SLF001


def tree_flatten(tree: object) -> tuple[list[object], object]:
    from torch.utils._pytree import tree_flatten as _tree_flatten  # noqa: PLC0415

    leaves, spec = _tree_flatten(tree)
    return list(leaves), spec


def decomposition_for(op: "OpOverload") -> "Callable[..., object] | None":
    from torch._decomp import (  # noqa: PLC0415 - private module, imported lazily
        core_aten_decompositions,
        decomposition_table,
    )

    core = _core_table(core_aten_decompositions)
    return core.get(op) or decomposition_table.get(op)


_CORE_TABLE: "dict[object, Callable[..., object]]" = {}


def _core_table(factory: "Callable[[], object]") -> "dict[object, Callable[..., object]]":
    if not _CORE_TABLE:
        _CORE_TABLE.update(dict(factory()))  # ty: ignore[no-matching-overload]
    return _CORE_TABLE


def register_backend_fallback(
    library: "torch.library.Library", fallback: "Callable[..., object]"
) -> None:
    library.fallback(fallback, "PrivateUse1")


def dispatch_op_names() -> list[str]:
    import torch  # noqa: PLC0415 - only needed at call time

    return list(torch._C._dispatch_get_all_op_names())  # noqa: SLF001


def dispatch_dump(name: str) -> str:
    import torch  # noqa: PLC0415 - only needed at call time

    return str(torch._C._dispatch_dump(name))  # noqa: SLF001


def called_from_torch_random() -> bool:
    try:
        frame = sys._getframe(1)  # noqa: SLF001 - inspect caller to keep CPU RNG hooks lazy
    except ValueError:
        return False
    while frame is not None:
        if frame.f_globals.get("__name__") == "torch.random" and frame.f_code.co_name in {
            "_seed_custom_device",
            "fork_rng",
            "manual_seed",
            "seed",
        }:
            return True
        frame = frame.f_back
    return False


def in_torch_backend_autoload() -> bool:
    try:
        frame = sys._getframe(1)  # noqa: SLF001 - detect torch.backends entry-point import
    except ValueError:
        return False
    while frame is not None:
        if frame.f_code.co_name == "_import_device_backends":
            return True
        if frame.f_code.co_name == "load":
            entry_point = frame.f_locals.get("self")
            if getattr(entry_point, "group", None) == "torch.backends":
                return True
        frame = frame.f_back
    return False
