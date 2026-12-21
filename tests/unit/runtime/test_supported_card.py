from typing import TYPE_CHECKING

import pytest

import chestnut_runtime.memory_context as memory_context_module
from chestnut_pci.pci import PciBdf, PciRollbackError
from chestnut_pci.usb import UsbDeviceInfo
from chestnut_pci.usb_session import CARD_SEATED_ADVICE, PciIdentity
from chestnut_runtime import (
    DeviceLock,
    LockState,
    MemoryContext,
    UnsupportedCardError,
    inspect_device_lock,
)
from chestnut_runtime.nv_card_names import NV_CARD_NAMES, nv_card_name
from chestnut_runtime.supported_card import (
    TELEMETRY_CARD,
    UNSUPPORTED_CARD_ADVICE,
    is_telemetry_card,
    refuse_unsupported_card,
    refuse_unsupported_telemetry_card,
    unsupported_card_in,
)
from tests.unit.pci.fabric_sim import nvidia_rtx4090_dock_session

if TYPE_CHECKING:
    from pathlib import Path

_SLOT = PciBdf(2, 0, 0)
_RTX_4090 = PciIdentity(0x10DE, 0x2684, revision_id=0xA1, class_code=0x030000)
_RTX_3090 = PciIdentity(0x10DE, 0x2204, revision_id=0xA1, class_code=0x030000)
_RTX_5090 = PciIdentity(0x10DE, 0x2B85, revision_id=0xA1, class_code=0x030000)
# Turing: the RTX 2080 Ti, tried in the dock, and the family's highest consumer device ID.
_RTX_2080_TI = PciIdentity(0x10DE, 0x1E07, revision_id=0xA1, class_code=0x030000)
_GTX_1660_TI_MOBILE = PciIdentity(0x10DE, 0x21D1, revision_id=0xA1, class_code=0x030000)
_RX_9060 = PciIdentity(0x1002, 0x7590, revision_id=0xC0, class_code=0x030000)


def test_an_rtx_4090_is_refused_by_the_amd_context_and_told_how_it_is_opened() -> None:
    with pytest.raises(UnsupportedCardError) as caught:
        refuse_unsupported_card(_SLOT, _RTX_4090)

    error = caught.value
    assert error.identity == _RTX_4090
    assert error.bdf == _SLOT
    assert str(error) == (
        "The card in the dock is an NVIDIA card (vendor 0x10DE, device 0x2684) at 0000:02:00.0. "
        "This context is the AMD card's; PyTorch opens this "
        "card through `chestnut_runtime.open_card_context`, CUDA kernels run on it through "
        "`chestnut_runtime.nv_context.NvContext`, and `chestnut-smi` reads its telemetry. "
        "The card was left as it was found."
    )


def test_an_nvidia_card_older_than_ampere_is_refused_naming_the_families_let_in() -> None:
    with pytest.raises(UnsupportedCardError) as caught:
        refuse_unsupported_card(_SLOT, _RTX_2080_TI)

    assert str(caught.value) == (
        "The card in the dock is an NVIDIA card (vendor 0x10DE, device 0x1E07) at 0000:02:00.0, "
        "which Chestnut does not support: it needs an AMD card (RDNA3 or later) or an NVIDIA card "
        "(Ampere, the RTX 30 series, or later). The "
        "card was left as it was found."
    )


def test_every_nvidia_card_with_a_retail_name_is_one_the_check_lets_in() -> None:
    assert NV_CARD_NAMES[0x2684] == "4090"
    assert nv_card_name(0x2684) == TELEMETRY_CARD
    for device_id in NV_CARD_NAMES:
        assert is_telemetry_card(PciIdentity(0x10DE, device_id)), hex(device_id)
    assert nv_card_name(0x1E07) == "NVIDIA card (device 0x1E07)"  # the RTX 2080 Ti: not named


def test_nvidia_cards_from_ampere_on_are_let_in_and_older_ones_are_refused() -> None:
    assert is_telemetry_card(_RTX_4090)
    assert is_telemetry_card(PciIdentity(0x10DE, 0x2684, revision_id=0xA2))
    assert is_telemetry_card(_RTX_3090)
    assert is_telemetry_card(_RTX_5090)
    assert not is_telemetry_card(_RTX_2080_TI)
    assert not is_telemetry_card(_GTX_1660_TI_MOBILE)
    assert not is_telemetry_card(_RX_9060)
    for let_in in (_RTX_3090, _RTX_4090, _RTX_5090):
        refuse_unsupported_telemetry_card(_SLOT, let_in)
    with pytest.raises(
        UnsupportedCardError, match="NVIDIA card \\(Ampere, the RTX 30 series, or later\\)"
    ):
        refuse_unsupported_telemetry_card(_SLOT, _RTX_2080_TI)


@pytest.mark.parametrize(
    ("identity", "described"),
    [
        (PciIdentity(0x8086, 0x56A0, class_code=0x030000), "an Intel card (vendor 0x8086, "),
        (PciIdentity(0x1A03, 0x2000, class_code=0x030000), "a card from vendor 0x1A03 ("),
    ],
)
def test_other_vendors_are_named_or_given_in_hex(identity: PciIdentity, described: str) -> None:
    with pytest.raises(UnsupportedCardError, match="an AMD card \\(RDNA3 or later\\)") as caught:
        refuse_unsupported_card(_SLOT, identity)
    assert f"The card in the dock is {described}" in str(caught.value)
    # Every refusal names both families let in, whatever the vendor of the one refused.
    assert "an NVIDIA card (Ampere, the RTX 30 series, or later)" in str(caught.value)
    assert f"device 0x{identity.device_id:04X}) at 0000:02:00.0" in str(caught.value)


def test_an_amd_card_passes_and_the_advice_names_the_supported_card() -> None:
    refuse_unsupported_card(_SLOT, _RX_9060)
    assert "AMD Radeon RX 9060 (gfx1200)" in UNSUPPORTED_CARD_ADVICE
    assert CARD_SEATED_ADVICE not in UNSUPPORTED_CARD_ADVICE


def test_the_refusal_is_found_behind_a_failed_rollback() -> None:
    refusal = UnsupportedCardError(_SLOT, _RTX_4090)
    assert unsupported_card_in(refusal) is refusal
    assert unsupported_card_in(PciRollbackError(refusal, (OSError("write"),))) is refusal
    assert unsupported_card_in(RuntimeError("other")) is None


def _device() -> UsbDeviceInfo:
    return UsbDeviceInfo(0xADD1, 0x0001, 1, 2, "Chestnut Fake", serial_number="fake0001")


def test_open_refuses_an_rtx_4090_before_writing_to_it_and_puts_the_bridges_back(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: "Path",
) -> None:
    session = nvidia_rtx4090_dock_session()
    initial = {bus: bytes(config) for bus, config in session.functions.items()}
    monkeypatch.setattr(memory_context_module, "open_usb_session", lambda _device: session)
    lock_dir = tmp_path / "locks"

    with pytest.raises(UnsupportedCardError) as caught:
        MemoryContext.open(_device(), high_performance=False, lock_dir=lock_dir)

    assert (caught.value.bdf, caught.value.identity) == (_SLOT, _RTX_4090)
    assert session.link_checks == 1
    # The walk routed the two dock ports to the card; the card itself got no write at all.
    assert {bus for bus, *_ in session.writes} == {0, 1}
    assert [write for write in session.writes if write[0] == _SLOT.bus] == []
    assert {bus: bytes(config) for bus, config in session.functions.items()} == initial
    assert session.closed is True
    assert inspect_device_lock(_device(), lock_dir=lock_dir).state is LockState.FREE


def test_refusing_a_card_leaves_an_earlier_crash_marker_in_place(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: "Path",
) -> None:
    lock_dir = tmp_path / "locks"
    crashed = DeviceLock.acquire(_device(), lock_dir=lock_dir)
    crashed.update_saved_scratch_reg5(0x1122_3344)
    crashed.release(clean=False)
    monkeypatch.setattr(
        memory_context_module, "open_usb_session", lambda _device: nvidia_rtx4090_dock_session()
    )

    with pytest.raises(UnsupportedCardError):
        MemoryContext.open(_device(), high_performance=False, lock_dir=lock_dir)

    status = inspect_device_lock(_device(), lock_dir=lock_dir)
    assert status.state is LockState.DIRTY
    assert status.owner is not None
    assert status.owner.saved_scratch_reg5 == 0x1122_3344
