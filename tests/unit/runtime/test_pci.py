from dataclasses import FrozenInstanceError

import pytest
from typing_extensions import override

from chestnut_runtime import (
    PCI_MEMORY_BASE,
    PCI_PREFETCH_MEMORY_BASE,
    PciBarError,
    PciBarInfo,
    PciCapabilityError,
    PciConfigError,
    PcieCompletionError,
    PciRollbackError,
    setup_pci_bars,
)
from tests.unit.runtime import StubPciTransport

_GPU_BUS = 4
_BAR0_OFFSET = 0x10
_EXTENDED_CAPABILITY_START = 0x100
_SIZING_WRITE = 0xFFFFFFFF
_COMPLETER_ABORT = 0b100
_ConfigKey = tuple[int, int]
_ConfigWrite = tuple[int, int, int, int, int, int]


class _FakePciSession(StubPciTransport):
    def __init__(
        self,
        *,
        config: dict[_ConfigKey, int] | None = None,
        size_masks: dict[int, int] | None = None,
        fail_write: _ConfigKey | None = None,
        fail_value: int | None = None,
        persistent_failure: bool = False,
    ) -> None:
        self.config = config or {}
        self.size_masks = size_masks or {}
        self.fail_write = fail_write
        self.fail_value = fail_value
        self.persistent_failure = persistent_failure
        self.link_checks = 0
        self.reads: list[tuple[int, int, int, int, int]] = []
        self.writes: list[_ConfigWrite] = []

    @override
    def verify_link(self) -> None:
        self.link_checks += 1

    @override
    def pci_config_read(
        self,
        bus: int,
        device: int,
        function: int,
        offset: int,
        size: int = 4,
    ) -> int:
        assert (device, function) == (0, 0)
        self.reads.append((bus, device, function, offset, size))
        return self.config.get((bus, offset), 0)

    @override
    def pci_config_write(
        self,
        bus: int,
        device: int,
        function: int,
        offset: int,
        value: int,
        size: int = 4,
    ) -> None:
        assert (device, function) == (0, 0)
        self.writes.append((bus, device, function, offset, value, size))
        if (bus, offset) == self.fail_write and (
            self.fail_value is None or value == self.fail_value
        ):
            if not self.persistent_failure:
                self.fail_write = None
            raise PcieCompletionError(_COMPLETER_ABORT)
        bar5_offset = 0x24
        if bus == _GPU_BUS and value == _SIZING_WRITE and _BAR0_OFFSET <= offset <= bar5_offset:
            self.config[(bus, offset)] = self.size_masks.get(offset, 0)
        else:
            self.config[(bus, offset)] = value


def _setup(fake: _FakePciSession, *, gpu_bus: int = _GPU_BUS) -> tuple[PciBarInfo, ...]:
    return setup_pci_bars(fake, gpu_bus=gpu_bus)


def _expected_bridge_writes() -> list[_ConfigWrite]:
    expected: list[_ConfigWrite] = []
    for bus in range(_GPU_BUS):
        expected.extend(
            [
                (bus, 0, 0, 0x18, ((bus + 1) << 8) | (_GPU_BUS << 16), 4),
                (bus, 0, 0, 0x20, PCI_MEMORY_BASE >> 16, 2),
                (bus, 0, 0, 0x22, 0xFFFF, 2),
                (bus, 0, 0, 0x24, (PCI_PREFETCH_MEMORY_BASE >> 16) & 0xFFFF, 2),
                (bus, 0, 0, 0x26, 0xFFFF, 2),
                (bus, 0, 0, 0x28, PCI_PREFETCH_MEMORY_BASE >> 32, 4),
                (bus, 0, 0, 0x2C, 0xFFFFFFFF, 4),
                (bus, 0, 0, 0x04, 0x07, 1),
            ],
        )
    return expected


def _transaction_config() -> dict[_ConfigKey, int]:
    config: dict[_ConfigKey, int] = {}
    for bus in range(_GPU_BUS):
        config.update(
            {
                (bus, 0x04): 0x03,
                (bus, 0x18): 0x00110000 | bus,
                (bus, 0x20): 0x2000 + bus,
                (bus, 0x22): 0x2FFF - bus,
                (bus, 0x24): 0x3000 + bus,
                (bus, 0x26): 0x3FFF - bus,
                (bus, 0x28): 0x11 + bus,
                (bus, 0x2C): 0x22 + bus,
            },
        )
    config.update(
        {
            (_GPU_BUS, 0x04): 0x07,
            (_GPU_BUS, 0x10): 0x2000000C,
            (_GPU_BUS, 0x14): 0x1,
            (_GPU_BUS, 0x18): 0x30000000,
            (_GPU_BUS, 0x1C): 0x101,
            (_GPU_BUS, 0x20): 0x40000004,
            (_GPU_BUS, 0x24): 0x2,
            (_GPU_BUS, 0x100): 0x0015,
            (_GPU_BUS, 0x104): 0b11 << 4,
            (_GPU_BUS, 0x108): 0xA5A51F22,
        },
    )
    return config


def _transaction_size_masks() -> dict[int, int]:
    return {
        0x10: 0xFFF00000,
        0x14: 0xFFFFFFFF,
        0x18: 0xFFE00000,
        0x20: 0xFFC00000,
        0x24: 0xFFFFFFFF,
    }


def test_bridge_setup_writes_all_bus_numbers_windows_and_command_flags() -> None:
    fake = _FakePciSession()

    bars = _setup(fake)

    assert bars == ()
    assert fake.link_checks == 1
    bar_probes = [
        (_GPU_BUS, 0, 0, _BAR0_OFFSET + 4 * index, _SIZING_WRITE, 4) for index in range(6)
    ]
    assert fake.writes == [
        (_GPU_BUS, 0, 0, 0x04, 0x00, 1),
        *_expected_bridge_writes(),
        *bar_probes,
        (_GPU_BUS, 0, 0, 0x04, 0x07, 1),
    ]


def test_bridge_completion_failure_rolls_back_partial_bridge_writes() -> None:
    fake = _FakePciSession(config=_transaction_config(), fail_write=(1, 0x20))
    original = dict(fake.config)

    with pytest.raises(PcieCompletionError):
        _setup(fake)

    assert fake.config == original
    assert not any(
        bus == _GPU_BUS and offset == _BAR0_OFFSET and value == _SIZING_WRITE
        for bus, _, _, offset, value, _ in fake.writes
    )


def test_rebar_walk_resizes_every_bar0_capability_and_preserves_control_bits() -> None:
    fake = _FakePciSession(
        config={
            (_GPU_BUS, 0x100): 0x0015 | (0x200 << 20),
            (_GPU_BUS, 0x104): (0b101 << 4) | 0xF,
            (_GPU_BUS, 0x108): 0xA5A5_3F23,
            (_GPU_BUS, 0x200): 0x0015,
            (_GPU_BUS, 0x204): 1 << 4,
            (_GPU_BUS, 0x208): 0x5A5A_3F20,
        },
    )

    _setup(fake)

    rebar_writes = [write for write in fake.writes if write[3] in (0x108, 0x208)]
    assert rebar_writes == [
        (_GPU_BUS, 0, 0, 0x108, 0xA5A5_0223, 4),
        (_GPU_BUS, 0, 0, 0x208, 0x5A5A_0020, 4),
    ]


@pytest.mark.parametrize("next_pointer", [0x100, 0x102, 0x080])
def test_invalid_rebar_capability_chains_raise_typed_errors(next_pointer: int) -> None:
    fake = _FakePciSession(config={(_GPU_BUS, 0x100): 0x1234 | (next_pointer << 20)})
    original = dict(fake.config)

    with pytest.raises(PciCapabilityError):
        _setup(fake)

    assert fake.config == original
    assert fake.writes == []


def test_rebar_without_supported_sizes_raises_typed_error() -> None:
    fake = _FakePciSession(
        config={(_GPU_BUS, 0x100): 0x0015, (_GPU_BUS, 0x104): 0xF, (_GPU_BUS, 0x108): 0x20},
    )

    with pytest.raises(PciCapabilityError, match="has no sizes"):
        _setup(fake)


def test_truncated_rebar_capability_raises_typed_error() -> None:
    fake = _FakePciSession(
        config={
            (_GPU_BUS, 0x100): 0x1234 | (0xFFC << 20),
            (_GPU_BUS, 0xFFC): 0x0015,
        },
    )

    with pytest.raises(PciCapabilityError, match="Truncated"):
        _setup(fake)


def test_bar_assignment_handles_32_and_64_bit_bars_with_immutable_metadata() -> None:
    fake = _FakePciSession(
        config={
            (_GPU_BUS, 0x10): 0x10000000,
            (_GPU_BUS, 0x14): 0x1,
            (_GPU_BUS, 0x18): 0xC,
            (_GPU_BUS, 0x20): 0x20000000,
            (_GPU_BUS, 0x24): 0x30000000,
        },
        size_masks={
            0x10: 0xFFF00000,
            0x18: 0xFF800000,
            0x1C: 0xFFFFFFFF,
            0x20: 0xFFE00000,
            0x24: 0xFFE00000,
        },
    )

    bars = _setup(fake)

    assert bars == (
        PciBarInfo(0, PCI_MEMORY_BASE, 1 << 20, prefetch=False, is_64bit=False),
        PciBarInfo(2, PCI_PREFETCH_MEMORY_BASE, 8 << 20, prefetch=True, is_64bit=True),
        PciBarInfo(
            4,
            PCI_MEMORY_BASE + (2 << 20),
            2 << 20,
            prefetch=False,
            is_64bit=False,
        ),
        PciBarInfo(
            5,
            PCI_MEMORY_BASE + (4 << 20),
            2 << 20,
            prefetch=False,
            is_64bit=False,
        ),
    )
    assert all(bar.base % (2 << 20) == 0 for bar in bars)
    assert fake.config[(_GPU_BUS, 0x10)] == PCI_MEMORY_BASE
    assert fake.config[(_GPU_BUS, 0x18)] == PCI_PREFETCH_MEMORY_BASE & 0xFFFFFFFF
    assert fake.config[(_GPU_BUS, 0x1C)] == PCI_PREFETCH_MEMORY_BASE >> 32
    assert fake.config[(_GPU_BUS, 0x20)] == PCI_MEMORY_BASE + (2 << 20)
    assert fake.config[(_GPU_BUS, 0x24)] == PCI_MEMORY_BASE + (4 << 20)
    expected_command = 0x07
    assert fake.config[(_GPU_BUS, 0x04)] == expected_command
    assert not hasattr(bars[0], "__dict__")
    with pytest.raises(FrozenInstanceError):
        setattr(bars[0], "base", 0)  # noqa: B010 - verify runtime immutability


def test_failure_after_bar_probe_restores_every_snapshot_in_safe_reverse_order() -> None:
    fake = _FakePciSession(
        config=_transaction_config(),
        size_masks=_transaction_size_masks(),
        fail_write=(_GPU_BUS, 0x04),
        fail_value=0x07,
    )
    original = dict(fake.config)

    with pytest.raises(PcieCompletionError):
        _setup(fake)

    assert fake.config == original
    assert any(
        bus == _GPU_BUS and offset == _BAR0_OFFSET and value == _SIZING_WRITE
        for bus, _, _, offset, value, _ in fake.writes
    )
    final_command = (_GPU_BUS, 0, 0, 0x04, 0x07, 1)
    failure_index = fake.writes.index(final_command)
    rollback = fake.writes[failure_index + 1 :]
    assert rollback[0] == (_GPU_BUS, 0, 0, 0x04, 0x00, 1)
    assert rollback[1] == (_GPU_BUS, 0, 0, 0x108, original[(_GPU_BUS, 0x108)], 4)
    assert [write[3] for write in rollback[2:8]] == [0x24, 0x20, 0x1C, 0x18, 0x14, 0x10]
    assert rollback[8] == final_command
    bridge_order = [
        (bus, offset)
        for bus in range(_GPU_BUS)
        for offset in (0x18, 0x20, 0x22, 0x24, 0x26, 0x28, 0x2C, 0x04)
    ]
    assert [(write[0], write[3]) for write in rollback[9:41]] == list(
        reversed(bridge_order),
    )


def test_rollback_failure_is_typed_and_chains_the_setup_error() -> None:
    fake = _FakePciSession(
        config=_transaction_config(),
        fail_write=(0, 0x20),
        persistent_failure=True,
    )
    original = dict(fake.config)

    with pytest.raises(PciRollbackError, match="rollback had") as caught:
        _setup(fake)

    error = caught.value
    assert isinstance(error.setup_error, PcieCompletionError)
    assert error.__cause__ is error.setup_error
    assert error.rollback_errors
    assert all(isinstance(item, PcieCompletionError) for item in error.rollback_errors)
    assert fake.config == original


@pytest.mark.parametrize("config", [0x2, 0x6])
def test_reserved_bar_memory_types_raise_typed_errors(config: int) -> None:
    fake = _FakePciSession(config={(_GPU_BUS, _BAR0_OFFSET): config})

    with pytest.raises(PciBarError, match="unsupported memory type"):
        _setup(fake)


def test_zero_bar_size_mask_raises_typed_error() -> None:
    fake = _FakePciSession(
        config={(_GPU_BUS, _BAR0_OFFSET): 0x8},
        size_masks={_BAR0_OFFSET: 0},
    )

    with pytest.raises(PciBarError, match="invalid size mask"):
        _setup(fake)


def test_64_bit_bar5_is_rejected() -> None:
    fake = _FakePciSession(config={(_GPU_BUS, 0x24): 0x4})

    with pytest.raises(PciBarError, match="BAR5"):
        _setup(fake)


def test_32_bit_prefetchable_bar_cannot_be_truncated_to_default_window() -> None:
    fake = _FakePciSession(
        config={(_GPU_BUS, _BAR0_OFFSET): 0x8},
        size_masks={_BAR0_OFFSET: 0xFFE00000},
    )

    with pytest.raises(PciBarError, match="32-bit window"):
        _setup(fake)


@pytest.mark.parametrize("gpu_bus", [0, -1, 256])
def test_invalid_gpu_bus_is_rejected_before_link_or_config_access(gpu_bus: int) -> None:
    fake = _FakePciSession()

    with pytest.raises(PciConfigError):
        _setup(fake, gpu_bus=gpu_bus)

    assert fake.link_checks == 0
    assert fake.writes == []


class _ColdBridgeSession(_FakePciSession):
    def __init__(
        self,
        *,
        config: dict[_ConfigKey, int] | None = None,
        size_masks: dict[int, int] | None = None,
        fail_write: _ConfigKey | None = None,
        fail_value: int | None = None,
    ) -> None:
        super().__init__(
            config=config,
            size_masks=size_masks,
            fail_write=fail_write,
            fail_value=fail_value,
        )

    def _is_routed(self, target_bus: int) -> bool:
        for bus in range(target_bus):
            bus_nums = self.config.get((bus, 0x18), 0)
            secondary = (bus_nums >> 8) & 0xFF
            subordinate = (bus_nums >> 16) & 0xFF
            if not (secondary <= target_bus <= subordinate):
                return False
        return True

    @override
    def pci_config_read(
        self,
        bus: int,
        device: int,
        function: int,
        offset: int,
        size: int = 4,
    ) -> int:
        if bus > 0 and not self._is_routed(bus):
            raise PcieCompletionError(0b001)
        return super().pci_config_read(bus, device, function, offset, size)

    @override
    def pci_config_write(
        self,
        bus: int,
        device: int,
        function: int,
        offset: int,
        value: int,
        size: int = 4,
    ) -> None:
        if bus > 0 and not self._is_routed(bus):
            raise PcieCompletionError(0b001)
        super().pci_config_write(bus, device, function, offset, value, size)


def test_cold_unrouted_bridges_are_configured_progressively_and_aspm_disabled() -> None:
    fake = _ColdBridgeSession(
        config={
            (_GPU_BUS, 0x34): 0x60,
            (_GPU_BUS, 0x60): 0x10,
            (_GPU_BUS, 0x70): 0x0043,
            (_GPU_BUS, 0x10): 0x0000000C,
            (_GPU_BUS, 0x14): 0x0,
            # Unprogrammed 32-bit non-prefetchable BAR5 reads 0 at power-on.
            (_GPU_BUS, 0x24): 0x0,
        },
        size_masks={0x10: 0xFF000000, 0x14: 0xFFFFFFFF, 0x24: 0xFFF00000},
    )

    bars = _setup(fake)

    expected_link_control = 0x0040
    expected_command = 0x07
    assert bars == (
        PciBarInfo(0, PCI_PREFETCH_MEMORY_BASE, 16 << 20, prefetch=True, is_64bit=True),
        PciBarInfo(5, PCI_MEMORY_BASE, 1 << 20, prefetch=False, is_64bit=False),
    )
    assert fake.config[(_GPU_BUS, 0x70)] == expected_link_control
    assert fake.config[(_GPU_BUS, 0x04)] == expected_command


def test_cold_bridge_failure_rolls_back_already_configured_bridges() -> None:
    fake = _ColdBridgeSession(fail_write=(2, 0x20))
    original = dict(fake.config)

    with pytest.raises(PcieCompletionError):
        _setup(fake)

    for key in ((0, 0x18), (0, 0x04), (1, 0x18), (1, 0x04), (2, 0x18)):
        assert fake.config.get(key, 0) == original.get(key, 0)


def test_cold_endpoint_failure_restores_endpoint_before_unrouting_bridges() -> None:
    fake = _ColdBridgeSession(
        config={
            (_GPU_BUS, 0x04): 0x05,
            (_GPU_BUS, 0x34): 0x60,
            (_GPU_BUS, 0x60): 0x10,
            (_GPU_BUS, 0x70): 0x0043,
            (_GPU_BUS, 0x10): 0x2000_000C,
            (_GPU_BUS, 0x14): 0x0000_0001,
            (_GPU_BUS, 0x100): 0x0015,
            (_GPU_BUS, 0x104): 0b11 << 4,
            (_GPU_BUS, 0x108): 0xA5A5_0020,
        },
        size_masks={0x10: 0xFF00_0000, 0x14: 0xFFFF_FFFF},
        fail_write=(_GPU_BUS, 0x04),
        fail_value=0x07,
    )
    original = dict(fake.config)

    with pytest.raises(PcieCompletionError) as caught:
        _setup(fake)

    assert caught.value.completion_status == _COMPLETER_ABORT
    for key, val in original.items():
        assert fake.config[key] == val
    for bus in range(_GPU_BUS):
        assert fake.config.get((bus, 0x18), 0) == 0
        assert fake.config.get((bus, 0x04), 0) == 0
