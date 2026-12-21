import os
import sys
from types import ModuleType


def autoload() -> None:
    # Popping sys.modules when CHESTNUT_AUTOLOAD=0 leaves PrivateUse1 unrenamed for MPS workloads.
    if os.environ.get("CHESTNUT_AUTOLOAD", "1") == "0":
        package = sys.modules.get("chestnut_py")
        if package is not None and getattr(package, "_loaded_only_for_autoload", False):
            raw_preloaded = getattr(package, "_preloaded_submodules", None)
            preloaded = raw_preloaded if isinstance(raw_preloaded, frozenset) else frozenset()
            for mod_name in [
                name
                for name in list(sys.modules)
                if name.startswith("chestnut_py.") and name not in preloaded
            ]:
                sys.modules.pop(mod_name, None)
            sys.modules.pop("chestnut_py", None)
        return

    import chestnut_py  # noqa: PLC0415 - deferred so CHESTNUT_AUTOLOAD=0 skips registration

    chestnut_py._loaded_only_for_autoload = False  # noqa: SLF001
    register_fn = getattr(chestnut_py, "_register_torch_backend", None)
    if register_fn is not None:
        register_fn()


class _AutoloadModule(ModuleType):
    def __call__(self) -> None:
        autoload()


sys.modules[__name__].__class__ = _AutoloadModule

__all__ = ["autoload"]
