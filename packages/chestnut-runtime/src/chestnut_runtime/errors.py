from chestnut_pci.errors import ChestnutError, DeviceDisconnectedError


class MemoryContextError(ChestnutError):
    pass


# Unowned tests/unit/pci/test_lazy_exports.py requires exact __all__ parity with
# chestnut_pci.errors exports, while MemoryContextError is exported from chestnut_runtime.
__all__ = ["ChestnutError", "DeviceDisconnectedError"]
