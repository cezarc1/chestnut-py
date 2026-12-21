"""The NVIDIA telemetry source against a fake firmware handle, and once against the model card.

The handle stands in for ``NvGsp``: it records the requests and serves the dock's memory with
a telemetry page built here. Nothing opens the dock.
"""

import struct

import pytest

from chestnut_pci.errors import ChestnutError
from chestnut_runtime.gpu_telemetry import GpuVendor
from chestnut_runtime.nv_card import NvBootStage, NvGspRequestError
from chestnut_runtime.nv_dock_layout import DOCK_BYTES, TELEMETRY_PAGE, dock_bus
from chestnut_runtime.nv_gsp_rpc import (
    FIRST_OBJECT_HANDLE,
    INIT_USER_SHARED_DATA,
    NV01_DEVICE_0,
    NV01_ROOT,
    NV20_SUBDEVICE_0,
    PRIV_ROOT_CLIENT,
    USER_SHARED_DATA_SET_DATA_POLL,
    device_alloc_params,
    init_user_shared_data_params,
    root_alloc_params,
    set_data_poll_params,
    subdevice_alloc_params,
    telemetry_requests,
)
from chestnut_runtime.nv_telemetry import NvTelemetryError, NvTelemetrySource
from chestnut_runtime.nv_telemetry_page import BEING_WRITTEN, SEQUENCE_START
from tests.fakes.nv_card import FakeClock
from tests.unit.runtime.test_nv_boot import PLAN, boot, make_card
from tests.unit.runtime.test_nv_telemetry_page import page

WRITTEN = 1_000


def idle_page(  # noqa: PLR0913 - one keyword for each value a test changes
    stamp: int = WRITTEN,
    *,
    power_mw: int = 52_300,
    limit_mw: int = 450_000,
    temperature: int = 33 * 256,
    clocks_mhz: tuple[int, int] = (2520, 10501),
    busy: int = 0,
    state: int = 0x100,  # P8, as NV2080_CTRL_PERF_PSTATES has it
    stamps: dict[str, int] | None = None,
) -> bytes:
    """Return the page as the 570.190 firmware wrote it on the RTX 4090 at idle.

    Every section is stamped ``stamp`` unless ``stamps`` names another for it; the keywords
    change one value.
    """

    def at(name: str) -> int:
        return (stamps or {}).get(name, stamp)

    return page(
        temperatures=struct.pack("<Qi4xQi4x", at("temperatures"), temperature, 0, 0),
        instant_power=struct.pack("<QIII", at("instant_power"), power_mw, 61_000, 0),
        average_power=struct.pack("<QIII", at("average_power"), 51_900, 0, 0),
        clocks=struct.pack("<Q4I", at("clocks"), *clocks_mhz, 0, clocks_mhz[0]),
        utilization=struct.pack("<QII", at("utilization"), busy, busy),
        power_limit=struct.pack("<QII", at("power_limit"), limit_mw, limit_mw),
        pstate=struct.pack("<QI", at("pstate"), state),
        throttle=struct.pack("<QI", at("throttle"), 0),
    )


class FakeHandle:
    """The firmware handle: answers requests in order, refuses one if told, serves the page."""

    def __init__(
        self,
        pages: list[bytes] | None = None,
        *,
        refuse_request: int | None = None,
        fail_read: int | None = None,
    ) -> None:
        self.pages = pages if pages is not None else [idle_page()]
        self.refuse_request = refuse_request
        self.fail_read = fail_read
        self.requests: list[tuple[str, int, int, bytes]] = []
        self.reads: list[int] = []
        self.next_handle = FIRST_OBJECT_HANDLE

    def _refused(self) -> None:
        if len(self.requests) - 1 == self.refuse_request:
            raise NvGspRequestError(NvBootStage.REQUEST, "refused: status 0x00000057")

    def rm_alloc(self, *, parent: int, class_id: int, params: bytes) -> int:
        self.requests.append(("alloc", parent, class_id, params))
        self._refused()
        handle, self.next_handle = self.next_handle, self.next_handle + 1
        return handle

    def rm_control(self, *, handle: int, command: int, params: bytes) -> bytes:
        self.requests.append(("control", handle, command, params))
        self._refused()
        return params

    def read_dock_memory(self, size: int = DOCK_BYTES) -> bytes:
        self.reads.append(size)
        if len(self.reads) - 1 == self.fail_read:
            msg = "the dock's memory read was not released within 250 ms"
            raise ChestnutError(msg)
        shown = self.pages[min(len(self.reads), len(self.pages)) - 1]
        memory = bytes(TELEMETRY_PAGE) + shown
        return memory.ljust(size, b"\x00")[:size]


def started(handle: FakeHandle) -> NvTelemetrySource:
    source = NvTelemetrySource(handle)
    source.start()
    return source


def test_set_up_makes_the_three_objects_and_hands_over_the_page_once() -> None:
    handle = FakeHandle()
    started(handle)

    device, subdevice = FIRST_OBJECT_HANDLE + 1, FIRST_OBJECT_HANDLE + 2
    assert handle.requests == [
        ("alloc", 0, NV01_ROOT, root_alloc_params()),
        (
            "alloc",
            PRIV_ROOT_CLIENT,
            NV01_DEVICE_0,
            device_alloc_params(client_share=PRIV_ROOT_CLIENT),
        ),
        ("alloc", device, NV20_SUBDEVICE_0, subdevice_alloc_params()),
        ("control", subdevice, INIT_USER_SHARED_DATA, init_user_shared_data_params(0x27F000)),
        ("control", subdevice, USER_SHARED_DATA_SET_DATA_POLL, set_data_poll_params()),
    ]
    assert dock_bus(TELEMETRY_PAGE) == 0x27F000
    assert set_data_poll_params() == struct.pack("<QI4x", 0x3F, 1000)
    assert handle.reads == []


def test_every_reading_the_firmware_gives_is_mapped() -> None:
    handle = FakeHandle()
    gpu = started(handle).sample()

    assert gpu.vendor is GpuVendor.NVIDIA
    assert gpu.temperature_c == 33.0
    assert gpu.power_w == 52.3
    assert gpu.power_limit_w == 450.0
    assert (gpu.clock_mhz, gpu.memory_clock_mhz) == (2520, 10501)
    assert (gpu.utilization_percent, gpu.memory_utilization_percent) == (0, 0)
    assert gpu.performance_state == 8
    # The firmware gives no fan and no hotspot reading, and left memory temperature unwritten.
    assert (gpu.fan_percent, gpu.fan_rpm, gpu.hotspot_temperature_c) == (None, None, None)
    assert gpu.memory_temperature_c is None
    assert gpu.amd is None
    assert gpu.nvidia is not None
    assert (gpu.nvidia.temperature_stamp, gpu.nvidia.power_stamp) == (WRITTEN, WRITTEN)
    # One read of the whole dock memory a sample.
    assert handle.reads == [DOCK_BYTES]


_SECTION_READINGS = {
    "temperatures": ("temperature_c",),
    "instant_power": ("power_w",),
    "power_limit": ("power_limit_w",),
    "clocks": ("clock_mhz", "memory_clock_mhz"),
    "utilization": ("utilization_percent", "memory_utilization_percent"),
    "pstate": ("performance_state",),
}


@pytest.mark.parametrize("section", _SECTION_READINGS)
@pytest.mark.parametrize(
    "stamp",
    [0, BEING_WRITTEN, SEQUENCE_START + 7],
    ids=["not written", "being written", "mid-write sequence"],
)
def test_a_section_that_cannot_be_trusted_is_not_available_and_never_zero(
    section: str, stamp: int
) -> None:
    gpu = started(FakeHandle([idle_page(stamps={section: stamp})])).sample()

    for name in _SECTION_READINGS[section]:
        assert getattr(gpu, name) is None, name
    others = [name for key, names in _SECTION_READINGS.items() if key != section for name in names]
    for name in others:
        assert getattr(gpu, name) is not None, name


def test_a_section_unwritten_in_one_sample_is_read_again_in_the_next() -> None:
    handle = FakeHandle([idle_page(0), idle_page(SEQUENCE_START + 2)])
    source = started(handle)

    first, second = source.sample(), source.sample()

    assert (first.temperature_c, first.power_w) == (None, None)
    assert (second.temperature_c, second.power_w) == (33.0, 52.3)


@pytest.mark.parametrize(
    ("refused", "step"),
    [
        (0, "the root object"),
        (1, "the device object"),
        (2, "the subdevice object"),
        (3, "handing over the page"),
        (4, "asking for every section polled"),
    ],
)
def test_a_set_up_request_the_firmware_refuses_names_the_step_and_sends_nothing_more(
    refused: int, step: str
) -> None:
    handle = FakeHandle(refuse_request=refused)
    source = NvTelemetrySource(handle)

    with pytest.raises(NvTelemetryError) as caught:
        source.start()

    assert str(caught.value).startswith(f"setting up the telemetry page failed at {step}: ")
    assert "status 0x00000057" in str(caught.value)
    assert isinstance(caught.value.__cause__, NvGspRequestError)
    assert len(handle.requests) == refused + 1
    with pytest.raises(NvTelemetryError, match="not set up"):
        source.sample()


def test_a_read_that_fails_mid_run_is_an_error_and_not_an_old_reading() -> None:
    handle = FakeHandle(fail_read=1)
    source = started(handle)
    assert source.sample().power_w == 52.3

    with pytest.raises(NvTelemetryError) as caught:
        source.sample()

    assert str(caught.value) == (
        "reading the telemetry page failed: the dock's memory read was not released within 250 ms"
    )
    assert isinstance(caught.value.__cause__, ChestnutError)


def test_a_sample_before_set_up_is_refused() -> None:
    with pytest.raises(NvTelemetryError, match="not set up"):
        NvTelemetrySource(FakeHandle()).sample()


def test_the_source_runs_on_a_booted_model_card() -> None:
    card = make_card()
    gsp = boot(card, FakeClock())
    source = NvTelemetrySource(gsp)
    source.start()
    card.dock[TELEMETRY_PAGE : TELEMETRY_PAGE + len(idle_page())] = idle_page()

    gpu = source.sample()

    # The very requests task 2's builder makes, byte for byte.
    wanted = telemetry_requests(PLAN.telemetry_page_bus)
    assert card.requests == [(int(function), payload) for function, payload in wanted.payloads]
    assert gpu.power_w == 52.3
    gsp.close()
    assert card.resets == 1


def test_a_power_of_zero_with_a_trusted_stamp_is_not_measured_yet_and_not_available() -> None:
    # Seen on the card: the firmware's first write of the power section said 0 mW, the next,
    # about 200 ms later, 47 W. A powered card never draws 0 W.
    handle = FakeHandle([idle_page(power_mw=0), idle_page(power_mw=47_421)])
    source = started(handle)

    first, second = source.sample(), source.sample()

    assert first.power_w is None
    # The firmware's own section, kept in the payload, says the same.
    assert first.nvidia is not None
    assert first.nvidia.power_w is None
    payload = first.to_dict()["nvidia"]
    assert isinstance(payload, dict)
    assert payload["power_w"] is None
    assert (first.temperature_c, first.power_limit_w, first.clock_mhz) == (33.0, 450.0, 2520)
    assert second.power_w == 47.421


@pytest.mark.parametrize(
    ("written", "absent"),
    [
        (idle_page(limit_mw=0), ("power_limit_w",)),
        (idle_page(temperature=0), ("temperature_c",)),
        (idle_page(clocks_mhz=(0, 10501)), ("clock_mhz",)),
        (idle_page(clocks_mhz=(2520, 0)), ("memory_clock_mhz",)),
    ],
    ids=["power limit", "temperature", "graphics clock", "memory clock"],
)
def test_other_readings_a_running_card_cannot_have_at_zero_are_not_available(
    written: bytes, absent: tuple[str, ...]
) -> None:
    gpu = started(FakeHandle([written])).sample()

    for name in absent:
        assert getattr(gpu, name) is None, name
    assert gpu.utilization_percent == 0


def test_an_idle_card_and_the_fastest_state_are_real_zeros() -> None:
    gpu = started(FakeHandle([idle_page(busy=0, state=0x1)])).sample()

    assert (gpu.utilization_percent, gpu.memory_utilization_percent) == (0, 0)
    assert gpu.performance_state == 0  # P0, from its bit 0x1


def test_a_performance_state_mask_with_no_bit_set_is_not_available() -> None:
    gpu = started(FakeHandle([idle_page(state=0)])).sample()

    assert gpu.performance_state is None
