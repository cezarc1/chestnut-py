"""Readings from an RTX 4090's running firmware: the page it fills in the dock's memory.

Once the firmware runs (``nv_boot.boot_nv_gsp``), ``NvTelemetrySource.start`` makes the three
objects the firmware needs and hands it the dock's telemetry page with every section polled
once a second. Each ``sample`` is then one read of the dock's memory, decoded by
``nv_telemetry_page``. A section whose stamp says it is not written or being written gives
None for that sample, never zero and never an older value.

The source uses only the firmware handle's own requests and reads: while the dock has slots
or a read armed, nothing may use the USB bulk pipe, and the handle keeps to that rule.
"""

from dataclasses import replace
from enum import StrEnum
from typing import Protocol, TypeVar

from chestnut_pci.errors import ChestnutError
from chestnut_runtime.gpu_telemetry import GpuTelemetry, GpuVendor
from chestnut_runtime.nv_dock_layout import DOCK_BYTES, TELEMETRY_PAGE, dock_bus
from chestnut_runtime.nv_gsp_rpc import (
    INIT_USER_SHARED_DATA,
    NV01_DEVICE_0,
    NV01_ROOT,
    NV20_SUBDEVICE_0,
    POLL_ALL_SECTIONS,
    PRIV_ROOT_CLIENT,
    USER_SHARED_DATA_SET_DATA_POLL,
    device_alloc_params,
    init_user_shared_data_params,
    root_alloc_params,
    set_data_poll_params,
    subdevice_alloc_params,
)
from chestnut_runtime.nv_telemetry_page import (
    SHARED_DATA_BYTES,
    NvSharedReadings,
    decode_shared_data,
)

POLL_PERIOD_MS = 1000
_Reading = TypeVar("_Reading", int, float)

# The firmware writes the page on its own one-second timer, and its first write of the power
# section can be 0 mW, not measured yet (seen on the card: 47 W came about 200 ms later). Wait
# up to three of its periods for a measured power, so the first reading shown has one.
FIRST_WRITE_WAIT_S = 3 * POLL_PERIOD_MS / 1000


class NvStartStep(StrEnum):
    """The steps of a start that are not the boot's own stages."""

    LOADING_FIRMWARE = "loading firmware"  # from the verified cache; downloaded on first use
    SETTING_UP_TELEMETRY = "setting up telemetry"
    WAITING_FOR_POWER = "waiting for the first power reading"


class NvTelemetryError(ChestnutError):
    """The telemetry page could not be set up, or a sample of it could not be read."""


class NvTelemetryHandle(Protocol):
    """What the source needs of the running firmware (``nv_gsp.NvGsp``)."""

    def rm_alloc(self, *, parent: int, class_id: int, params: bytes) -> int: ...

    def rm_control(self, *, handle: int, command: int, params: bytes) -> bytes: ...

    def read_dock_memory(self, size: int = DOCK_BYTES) -> bytes: ...


def _measured(value: _Reading | None) -> _Reading | None:
    """Return a reading a running card can never give as zero, or None when it is zero.

    The firmware's first write of a section can carry a trusted stamp before it has measured
    (seen on the card: 0 mW, then 47 W about 200 ms later). A powered, running card never
    draws 0 W, has no 0 W limit, never runs a clock at 0 MHz, and is never at exactly 0 C.
    """
    return None if value == 0 else value


def nv_gpu_telemetry(readings: NvSharedReadings) -> GpuTelemetry:
    """Map the page's readings onto the shared ones. The firmware has no fan or hotspot reading.

    Power, its limit, the temperatures and the clocks are None when zero: not measured yet.
    Utilization 0 % (idle) and performance state P0 (fastest) are real and kept.
    """
    # The page's own section, kept in the payload, says the same as the shared readings.
    readings = replace(
        readings,
        power_w=_measured(readings.power_w),
        power_limit_w=_measured(readings.power_limit_w),
        temperature_c=_measured(readings.temperature_c),
        memory_temperature_c=_measured(readings.memory_temperature_c),
        clock_mhz=_measured(readings.clock_mhz),
        memory_clock_mhz=_measured(readings.memory_clock_mhz),
    )
    return GpuTelemetry(
        power_w=readings.power_w,
        power_limit_w=readings.power_limit_w,
        temperature_c=readings.temperature_c,
        hotspot_temperature_c=None,
        memory_temperature_c=readings.memory_temperature_c,
        utilization_percent=readings.utilization_percent,
        memory_utilization_percent=readings.memory_utilization_percent,
        clock_mhz=readings.clock_mhz,
        memory_clock_mhz=readings.memory_clock_mhz,
        fan_percent=None,
        fan_rpm=None,
        vendor=GpuVendor.NVIDIA,
        nvidia=readings,
    )


class NvTelemetrySource:
    """The firmware's telemetry page: set up once, then read one sample at a time."""

    def __init__(self, gsp: NvTelemetryHandle) -> None:
        self._gsp = gsp
        self._ready = False

    def start(self) -> None:
        """Make the root, device and subdevice objects, then hand the firmware the page.

        Raises ``NvTelemetryError`` naming the step the firmware refused or did not answer;
        nothing more is sent after it.
        """
        gsp = self._gsp
        step = "the root object"
        try:
            gsp.rm_alloc(parent=0, class_id=NV01_ROOT, params=root_alloc_params())
            step = "the device object"
            device = gsp.rm_alloc(
                parent=PRIV_ROOT_CLIENT,
                class_id=NV01_DEVICE_0,
                params=device_alloc_params(client_share=PRIV_ROOT_CLIENT),
            )
            step = "the subdevice object"
            subdevice = gsp.rm_alloc(
                parent=device, class_id=NV20_SUBDEVICE_0, params=subdevice_alloc_params()
            )
            step = "handing over the page"
            gsp.rm_control(
                handle=subdevice,
                command=INIT_USER_SHARED_DATA,
                params=init_user_shared_data_params(dock_bus(TELEMETRY_PAGE)),
            )
            step = "asking for every section polled"
            gsp.rm_control(
                handle=subdevice,
                command=USER_SHARED_DATA_SET_DATA_POLL,
                params=set_data_poll_params(mask=POLL_ALL_SECTIONS, period_ms=POLL_PERIOD_MS),
            )
        except ChestnutError as error:
            msg = f"setting up the telemetry page failed at {step}: {error}"
            raise NvTelemetryError(msg) from error
        self._ready = True

    def sample(self) -> GpuTelemetry:
        """Read the dock's memory once and return the readings its telemetry page holds now."""
        if not self._ready:
            msg = "the telemetry page is not set up: call start() first"
            raise NvTelemetryError(msg)
        try:
            memory = self._gsp.read_dock_memory()
            readings = decode_shared_data(
                memory[TELEMETRY_PAGE : TELEMETRY_PAGE + SHARED_DATA_BYTES]
            )
        except ChestnutError as error:
            msg = f"reading the telemetry page failed: {error}"
            raise NvTelemetryError(msg) from error
        return nv_gpu_telemetry(readings)


__all__ = [
    "FIRST_WRITE_WAIT_S",
    "POLL_PERIOD_MS",
    "NvStartStep",
    "NvTelemetryError",
    "NvTelemetryHandle",
    "NvTelemetrySource",
    "nv_gpu_telemetry",
]
