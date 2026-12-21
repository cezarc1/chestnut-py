import importlib
import json
import os
import subprocess
import sys

import pytest

import chestnut_pci
import chestnut_runtime


def test_import_chestnut_pci_is_lazy_and_isolated_in_fresh_subprocess() -> None:
    script = """
import json
import sys
import chestnut_pci

initial = sorted(
    name for name in sys.modules
    if name.startswith("chestnut_pci.")
)
err = chestnut_pci.ChestnutError
after_errors = sorted(
    name for name in sys.modules
    if name.startswith("chestnut_pci.")
)
transport = chestnut_pci.PciTransport
after_transport = sorted(
    name for name in sys.modules
    if name.startswith("chestnut_pci.")
)
print(json.dumps({
    "initial": initial,
    "after_errors": after_errors,
    "after_transport": after_transport,
    "has_runtime": any(
        name == "chestnut_runtime" or name.startswith("chestnut_runtime.")
        for name in sys.modules
    ),
    "has_pytorch": any(
        name == "chestnut_py" or name.startswith("chestnut_py.")
        for name in sys.modules
    ),
    "has_torch": "torch" in sys.modules,
    "has_tinygrad": "tinygrad" in sys.modules,
    "cached_error": "ChestnutError" in vars(chestnut_pci),
    "cached_transport": "PciTransport" in vars(chestnut_pci),
    "err_name": err.__name__,
    "transport_name": transport.__name__,
    "version": chestnut_pci.__version__,
}))
"""
    env = os.environ.copy()
    env["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
    completed = subprocess.run(  # noqa: S603 - fixed local python -c probe
        [sys.executable, "-c", script],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(completed.stdout)
    assert payload["initial"] == []
    assert payload["after_errors"] == ["chestnut_pci.errors"]
    assert "chestnut_pci.usb_session" in payload["after_transport"]
    assert payload["has_runtime"] is False
    assert payload["has_pytorch"] is False
    assert payload["has_torch"] is False
    assert payload["has_tinygrad"] is False
    assert payload["cached_error"] is True
    assert payload["cached_transport"] is True
    assert payload["err_name"] == "ChestnutError"
    assert payload["transport_name"] == "PciTransport"
    assert payload["version"] == "0.1.0.dev0"


def test_every_public_export_resolves_caches_and_matches_runtime_reexports() -> None:
    all_names = chestnut_pci.__all__
    assert len(all_names) == len(set(all_names))
    assert chestnut_pci.__version__ == "0.1.0.dev0"
    assert set(all_names) == set(chestnut_pci._EXPORTS)

    available = set(dir(chestnut_pci))
    for name in all_names:
        assert name in available
        first = getattr(chestnut_pci, name)
        second = getattr(chestnut_pci, name)
        assert first is second
        assert name in vars(chestnut_pci)

    for symbol in set(all_names) - {"__version__"}:
        assert getattr(chestnut_runtime, symbol) is getattr(chestnut_pci, symbol)

    for module_name, symbols in chestnut_pci._MODULE_EXPORTS.items():
        if module_name == "_version":
            continue
        pci_module = importlib.import_module(f"chestnut_pci.{module_name}")
        runtime_module = importlib.import_module(f"chestnut_runtime.{module_name}")
        assert set(runtime_module.__all__) == set(symbols)
        for symbol in symbols:
            assert getattr(runtime_module, symbol) is getattr(pci_module, symbol)

    with pytest.raises(AttributeError, match="no_such_chestnut_pci_symbol"):
        _ = chestnut_pci.no_such_chestnut_pci_symbol
