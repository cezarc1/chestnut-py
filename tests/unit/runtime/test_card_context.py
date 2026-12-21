"""``open_card_context``: the card in the dock picks the context, never an argument.

Both contexts' ``open`` are replaced by recorders; where the card matters the real
``MemoryContext.open`` runs on the simulated dock (``tests/unit/pci/fabric_sim.py``) up to its
refusal, so what decides is the code PyTorch runs, and nothing reaches the card.
"""

import subprocess
import sys
import warnings
from pathlib import Path
from typing import Any

import pytest

import chestnut_pci.debug_uart
import chestnut_pci.usb
import chestnut_pci.usb_session
import chestnut_runtime.memory_context as memory_context_module
from chestnut_pci.pci import PciBdf, PciRollbackError
from chestnut_pci.usb import UsbDeviceInfo
from chestnut_pci.usb_session import PciIdentity
from chestnut_runtime import open_card_context
from chestnut_runtime.memory_context import MemoryContext
from chestnut_runtime.nv_memory_context import NvMemoryContext
from chestnut_runtime.stream_options import StreamOptions
from chestnut_runtime.supported_card import UnsupportedCardError, unsupported_card_text
from tests.unit.pci.fabric_sim import SimDockSession, nvidia_rtx4090_dock_session

_ROOT = Path(__file__).resolve().parents[3]
_DEVICE = UsbDeviceInfo(0xADD1, 0x0001, 1, 2, "Chestnut Fake", serial_number="fake0001")
_BDF = PciBdf(2, 0, 0)
_RTX_4090 = PciIdentity(0x10DE, 0x2684)


class Recorder:
    """Stands in for a context class's ``open``: records the keywords, returns a marker."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.calls: list[dict[str, Any]] = []

    def __call__(self, **kwargs: Any) -> str:  # noqa: ANN401 - whatever the opener passes
        self.calls.append(kwargs)
        return self.name


@pytest.fixture(autouse=True)
def no_usb(monkeypatch: pytest.MonkeyPatch) -> None:
    """Any use of libusb fails the test: nothing here may reach the dock."""

    def refuse() -> object:
        msg = "a unit test reached libusb (the dock)"
        raise AssertionError(msg)

    for module in (chestnut_pci.usb, chestnut_pci.usb_session, chestnut_pci.debug_uart):
        monkeypatch.setattr(module, "_load_libusb", refuse)


@pytest.fixture
def amd(monkeypatch: pytest.MonkeyPatch) -> Recorder:
    recorder = Recorder("amd context")
    monkeypatch.setattr(MemoryContext, "open", recorder)
    return recorder


@pytest.fixture
def nv(monkeypatch: pytest.MonkeyPatch) -> Recorder:
    recorder = Recorder("nv context")
    monkeypatch.setattr(NvMemoryContext, "open", recorder)
    return recorder


def _dock(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, session: SimDockSession) -> None:
    """Put ``session`` in the (simulated) dock that the real ``MemoryContext.open`` finds."""
    monkeypatch.setenv("CHESTNUT_LOCK_DIR", str(tmp_path / "locks"))
    monkeypatch.setattr(memory_context_module, "discover_usb_devices", lambda: (_DEVICE,))
    monkeypatch.setattr(memory_context_module, "open_usb_session", lambda _device: session)


def _refusing(error: BaseException) -> Any:  # noqa: ANN401 - stands in for MemoryContext.open
    def refuse(**_kwargs: object) -> object:
        raise error

    return refuse


def test_an_amd_card_gets_memorycontext_open_with_todays_keywords(
    amd: Recorder, nv: Recorder
) -> None:
    assert open_card_context(timeout=60.0, high_performance=False) == "amd context"
    assert open_card_context() == "amd context"
    options = StreamOptions(synchronous=True)
    assert open_card_context(timeout=2.0, stream_options=options) == "amd context"
    # stream_options is passed only when given, as chestnut_py's open sites did.
    assert amd.calls == [
        {"timeout": 60.0, "high_performance": False},
        {"timeout": 1.0, "high_performance": True},
        {"timeout": 2.0, "high_performance": True, "stream_options": options},
    ]
    assert nv.calls == []


def test_an_amd_card_is_opened_once_with_no_warning(amd: Recorder, nv: Recorder) -> None:
    # The RTX 4090's one more open after a booted card's refusal is NvMemoryContext.open's own.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert open_card_context() == "amd context"
    assert caught == []
    assert len(amd.calls) == 1
    assert nv.calls == []


def test_the_rtx_4090_is_refused_untouched_by_the_amd_open_then_opened_as_nvidia(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, nv: Recorder
) -> None:
    session = nvidia_rtx4090_dock_session()
    _dock(monkeypatch, tmp_path, session)
    assert open_card_context(timeout=60.0, high_performance=True) == "nv context"
    # Only the launch wait reaches the RTX 4090: it has no clocks to pin.
    assert nv.calls == [{"timeout": 60.0}]
    assert [write for write in session.writes if write[0] == 2] == []  # nothing on the card
    assert session.closed  # the dock let go before NvMemoryContext.open takes it again


@pytest.mark.parametrize(
    ("vendor", "device"),
    [(0x10DE, 0x1E07), (0x10DE, 0x21FF), (0x8086, 0x56A0), (0x1234, 0x2684)],
)
def test_any_other_card_gets_todays_refusal_unchanged_and_nothing_nvidia_is_opened(
    monkeypatch: pytest.MonkeyPatch, nv: Recorder, vendor: int, device: int
) -> None:
    refusal = UnsupportedCardError(_BDF, PciIdentity(vendor, device))
    monkeypatch.setattr(MemoryContext, "open", _refusing(refusal))
    with pytest.raises(UnsupportedCardError) as caught:
        open_card_context()
    assert caught.value is refusal
    text = unsupported_card_text(_BDF, refusal.identity)
    assert str(caught.value) == f"{text} The card was left as it was found."
    assert nv.calls == []


def test_another_nvidia_card_through_the_real_open_is_refused_as_today(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, nv: Recorder
) -> None:
    session = nvidia_rtx4090_dock_session(device_id=0x1E07)
    _dock(monkeypatch, tmp_path, session)
    with pytest.raises(UnsupportedCardError) as caught:
        open_card_context()
    assert type(caught.value) is UnsupportedCardError
    assert caught.value.identity == PciIdentity(0x10DE, 0x1E07, 0xA1, 0x030000)
    assert "which Chestnut does not support" in str(caught.value)
    assert [write for write in session.writes if write[0] == 2] == []
    assert nv.calls == []


def test_stream_options_on_the_rtx_4090_are_refused_before_it_is_opened(
    monkeypatch: pytest.MonkeyPatch, nv: Recorder
) -> None:
    amd = Recorder("unused")
    refusal = UnsupportedCardError(_BDF, _RTX_4090)

    def refuse(**kwargs: object) -> object:
        amd(**kwargs)
        raise refusal

    monkeypatch.setattr(MemoryContext, "open", refuse)
    options = StreamOptions(synchronous=True)
    with pytest.raises(
        ValueError, match=r"stream_options .* the NVIDIA card in the dock"
    ) as caught:
        open_card_context(stream_options=options)
    assert caught.value.__context__ is None  # not raised inside the refusal's handler
    assert amd.calls == [{"timeout": 1.0, "high_performance": True, "stream_options": options}]
    assert nv.calls == []


def test_a_refusal_whose_bridge_rollback_failed_is_raised_as_it_is(
    monkeypatch: pytest.MonkeyPatch, nv: Recorder
) -> None:
    # The bridges were not put back as found: the RTX 4090 is not opened on top of that.
    failure = PciRollbackError(UnsupportedCardError(_BDF, _RTX_4090), (OSError("stuck"),))
    monkeypatch.setattr(MemoryContext, "open", _refusing(failure))
    with pytest.raises(PciRollbackError) as caught:
        open_card_context()
    assert caught.value is failure
    assert nv.calls == []


def test_the_rtx_4090s_own_failure_is_not_chained_to_the_amd_refusal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(MemoryContext, "open", _refusing(UnsupportedCardError(_BDF, _RTX_4090)))
    boot = RuntimeError("boot failed")
    monkeypatch.setattr(NvMemoryContext, "open", _refusing(boot))
    with pytest.raises(RuntimeError, match="boot failed") as caught:
        open_card_context()
    assert caught.value.__context__ is None


def test_other_errors_of_the_amd_open_are_raised_as_they_are(
    monkeypatch: pytest.MonkeyPatch, nv: Recorder
) -> None:
    failure = OSError("no dock")
    monkeypatch.setattr(MemoryContext, "open", _refusing(failure))
    with pytest.raises(OSError, match="no dock"):
        open_card_context()
    assert nv.calls == []


_NV_COMPUTE_PREFIXES = (
    "tinygrad",
    *(
        f"chestnut_runtime.{m}"
        for m in (
            "nv_tinygrad",
            "nv_tg_",
            "nv_compute",
            "nv_launch",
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
    ),
)


def _nv_modules_after(script: str) -> str:
    completed = subprocess.run(  # noqa: S603 - fixed local python -c probe
        [
            sys.executable,
            "-c",
            script
            + f"print(sorted(n for n in sys.modules if n.startswith({_NV_COMPUTE_PREFIXES!r})))\n",
        ],
        check=True,
        capture_output=True,
        text=True,
        cwd=_ROOT,
    )
    return completed.stdout.strip().splitlines()[-1]


def test_the_amd_branch_and_a_refused_card_load_no_nvidia_compute_module() -> None:
    # Breaks if card_context imports nv_memory_context (or anything NVIDIA's) outside the RTX
    # 4090's branch: the AMD card's open, and any other card's refusal, must not load TinyGrad.
    out = _nv_modules_after(
        "import sys\n"
        "import chestnut_pci.usb\n"
        "chestnut_pci.usb._load_libusb = None  # calling it fails: no dock here\n"
        "import chestnut_runtime\n"
        "from chestnut_pci.pci import PciBdf\n"
        "from chestnut_pci.usb_session import PciIdentity\n"
        "from chestnut_runtime import MemoryContext, UnsupportedCardError\n"
        "opener = chestnut_runtime.open_card_context\n"
        "MemoryContext.open = lambda **kw: 'amd'\n"
        "assert opener(timeout=5.0) == 'amd'\n"
        "def refuse(**kw):\n"
        "    raise UnsupportedCardError(PciBdf(2, 0, 0), PciIdentity(0x10DE, 0x1E07))\n"
        "MemoryContext.open = refuse\n"
        "try:\n"
        "    opener()\n"
        "except UnsupportedCardError:\n"
        "    pass\n"
        "else:\n"
        "    raise AssertionError('not refused')\n"
    )
    assert out == "[]"
