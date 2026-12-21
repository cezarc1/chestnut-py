from typing import TYPE_CHECKING

import pytest
from typing_extensions import override

from chestnut_runtime import (
    MP0_HW_ID,
    MP1_HW_ID,
    AmdDiscovery,
    IpInstance,
    IpVersion,
    PciBarInfo,
)
from chestnut_runtime.amd_smu import (
    AmdSmuClock,
    AmdSmuClockFrequency,
    AmdSmuError,
    AmdSmuTimeoutError,
    restore_amd_default_clocks,
    set_amd_high_performance,
)
from tests.unit.runtime import StubPciTransport

if TYPE_CHECKING:
    from chestnut_runtime.usb_session import PciTransport, ReadableBuffer

_BAR5_BASE = 0x1_0000_0000
_BAR5_SIZE = 0x400_0000
_MP0_BASE0 = 0x0006_0000
_MP1_BASE1 = 0x0007_0000
_DWORD_SIZE = 4
_MESSAGE_GET_DPM_FREQUENCY = 0x1F
_DPM_COUNT_INDEX = 0xFF
_MESSAGE_OFFSET = (_MP1_BASE1 + 130) * _DWORD_SIZE
_PARAMETER_OFFSET = (_MP1_BASE1 + 146) * _DWORD_SIZE
_RESPONSE_OFFSET = (_MP1_BASE1 + 154) * _DWORD_SIZE
_FREQUENCIES = {
    0: (500, 3500),
    1: (417, 1476),
    2: (96, 456, 772, 875, 1124),
    3: (307, 2400),
}


def _ip(hw_id: int, version: IpVersion, bases: tuple[int, ...]) -> IpInstance:
    return IpInstance(die=0, hw_id=hw_id, instance=0, version=version, bases=bases)


def _discovery() -> AmdDiscovery:
    return AmdDiscovery(
        vram_size=16 << 20,
        discovery_offset=(16 << 20) - (64 << 10),
        version=4,
        base64=True,
        instances=(
            _ip(MP0_HW_ID, IpVersion(14, 0, 2), (_MP0_BASE0,)),
            _ip(MP1_HW_ID, IpVersion(14, 0, 2), (0x0001_0000, _MP1_BASE1)),
        ),
        arch="gfx1200",
    )


def _bars() -> tuple[PciBarInfo, ...]:
    return (PciBarInfo(5, _BAR5_BASE, _BAR5_SIZE, prefetch=False, is_64bit=False),)


class _FakeSession(StubPciTransport):
    def __init__(self, *, respond: bool = True, fail: tuple[int, int] | None = None) -> None:
        self.values: dict[int, int] = {}
        self.messages: list[tuple[int, int]] = []
        self.respond = respond
        self.fail = fail

    @override
    def pcie_mem_read(self, address: int, size: int) -> bytes:
        assert size == _DWORD_SIZE
        return self.values.get(address - _BAR5_BASE, 0).to_bytes(_DWORD_SIZE, "little")

    @override
    def pcie_mem_write(self, address: int, data: "ReadableBuffer") -> None:
        raw = self._to_bytes(data)
        assert len(raw) == _DWORD_SIZE
        value = int.from_bytes(raw, "little")
        relative = address - _BAR5_BASE
        self.values[relative] = value
        if relative != _MESSAGE_OFFSET:
            return
        parameter = self.values[_PARAMETER_OFFSET]
        self.messages.append((value, parameter))
        if (value, parameter) == self.fail:
            msg = f"injected transfer failure on message 0x{value:02X}"
            raise OSError(msg)
        if value == _MESSAGE_GET_DPM_FREQUENCY:
            clock_id = parameter >> 16
            index = parameter & 0xFFFF
            frequencies = _FREQUENCIES[clock_id]
            result = len(frequencies) if index == _DPM_COUNT_INDEX else frequencies[index]
            self.values[_PARAMETER_OFFSET] = result
        if self.respond:
            self.values[_RESPONSE_OFFSET] = 1


def _session(fake: _FakeSession) -> "PciTransport":
    return fake


def test_high_performance_selects_and_pins_highest_dpm_frequencies() -> None:
    fake = _FakeSession()
    result = set_amd_high_performance(_session(fake), _discovery(), bars=_bars())

    assert result == (
        AmdSmuClockFrequency(AmdSmuClock.UCLK, 1124),
        AmdSmuClockFrequency(AmdSmuClock.FCLK, 2400),
        AmdSmuClockFrequency(AmdSmuClock.SOCCLK, 1476),
        AmdSmuClockFrequency(AmdSmuClock.GFXCLK, 3500),
    )
    expected = []
    for clock_id in (2, 3, 1, 0):
        frequencies = _FREQUENCIES[clock_id]
        highest = (clock_id << 16) | frequencies[-1]
        expected.extend(
            (
                (0x1F, (clock_id << 16) | 0xFF),
                (0x1F, (clock_id << 16) | (len(frequencies) - 1)),
                (0x19, highest),
                (0x1A, highest),
            )
        )
    assert fake.messages == expected


def test_smu_timeout_is_bounded_and_explicit() -> None:
    fake = _FakeSession(respond=False)
    with pytest.raises(AmdSmuTimeoutError, match="message 0x1F"):
        set_amd_high_performance(_session(fake), _discovery(), bars=_bars(), timeout=0.001)


def test_invalid_timeout_has_no_device_side_effects() -> None:
    fake = _FakeSession()
    with pytest.raises(AmdSmuError, match="finite and positive"):
        set_amd_high_performance(_session(fake), _discovery(), bars=_bars(), timeout=0)
    assert fake.values == {}
    assert fake.messages == []


def _restore_messages(clock_ids: tuple[int, ...] = (2, 3, 1, 0)) -> list[tuple[int, int]]:
    messages = []
    for clock_id in clock_ids:
        messages.extend(((0x19, clock_id << 16), (0x1A, (clock_id << 16) | 0xFFFF)))
    return messages


def test_restore_returns_every_domain_to_the_full_dpm_range() -> None:
    fake = _FakeSession()
    restore_amd_default_clocks(_session(fake), _discovery(), bars=_bars())
    assert fake.messages == _restore_messages()


def test_restore_attempts_every_domain_and_then_raises_the_first_failure() -> None:
    fake = _FakeSession(fail=(0x1A, (3 << 16) | 0xFFFF))
    with pytest.raises(AmdSmuError, match="fclk") as raised:
        restore_amd_default_clocks(_session(fake), _discovery(), bars=_bars())
    assert isinstance(raised.value.__cause__, OSError)
    assert fake.messages == _restore_messages()


def test_restore_timeout_is_bounded_and_explicit() -> None:
    fake = _FakeSession(respond=False)
    with pytest.raises(AmdSmuError, match="uclk"):
        restore_amd_default_clocks(_session(fake), _discovery(), bars=_bars(), timeout=0.001)
    assert [message for message, _ in fake.messages] == [0x19, 0x1A] * 4


def test_restore_rejects_an_unsupported_smu_before_touching_the_mailbox() -> None:
    fake = _FakeSession()
    discovery = _discovery()
    discovery = AmdDiscovery(
        vram_size=discovery.vram_size,
        discovery_offset=discovery.discovery_offset,
        version=discovery.version,
        base64=discovery.base64,
        instances=(
            _ip(MP0_HW_ID, IpVersion(13, 0, 0), (_MP0_BASE0,)),
            _ip(MP1_HW_ID, IpVersion(13, 0, 0), (0x0001_0000, _MP1_BASE1)),
        ),
        arch="gfx1200",
    )
    with pytest.raises(AmdSmuError, match=r"14\.0\.2"):
        restore_amd_default_clocks(_session(fake), discovery, bars=_bars())
    assert fake.messages == []
