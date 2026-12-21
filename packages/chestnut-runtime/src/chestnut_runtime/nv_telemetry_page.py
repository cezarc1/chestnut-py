"""The firmware's shared telemetry page: ``NV00DE_SHARED_DATA`` as the 570.190 firmware lays it out.

The driver hands the firmware one page; the firmware writes readings there on its own timer.
Each section starts with a 64-bit stamp that says whether the section can be trusted. The
layout has no version field: it is fixed by the header the firmware was built with.
"""

import struct
from dataclasses import dataclass
from typing import Final

from chestnut_pci.errors import ChestnutError

SEQUENCE_START: Final = 0xFF00_0000_0000_0000  # stamps from here up count writes (odd: mid-write)
BEING_WRITTEN: Final = 0xFFFF_FFFF_FFFF_FFFF
SHARED_DATA_BYTES: Final = 464
PMA_OFFSET: Final = 16
CLOCKS_OFFSET: Final = 72
THROTTLE_OFFSET: Final = 96
UTILIZATION_OFFSET: Final = 112
PSTATE_OFFSET: Final = 264
POWER_LIMIT_OFFSET: Final = 280
TEMPERATURES_OFFSET: Final = 296
TEMPERATURE_SECTION_BYTES: Final = 16
AVERAGE_POWER_OFFSET: Final = 368
INSTANT_POWER_OFFSET: Final = 392
PCI_OFFSET: Final = 416
_STAMP = struct.Struct("<Q")
_TEMPERATURE_SCALE = 256
_MILLI = 1000
_MIB_SHIFT = 20


class TelemetryPageError(ChestnutError):
    pass


def trusted(stamp: int) -> bool:
    """Whether a section with this stamp holds a finished write."""
    if stamp in {0, BEING_WRITTEN}:
        return False
    return stamp < SEQUENCE_START or stamp % 2 == 0


@dataclass(frozen=True, slots=True)
class NvSharedReadings:
    """Readings from the page; None where the firmware has written nothing that can be trusted."""

    temperature_c: float | None
    memory_temperature_c: float | None
    power_w: float | None
    module_power_w: float | None
    average_power_w: float | None
    power_limit_w: float | None
    clock_mhz: int | None
    memory_clock_mhz: int | None
    utilization_percent: int | None
    memory_utilization_percent: int | None
    pstate: int | None  # the P-number, decoded from the firmware's one-bit-a-state mask
    throttle_reasons: int | None
    memory_total_mib: int | None
    memory_free_mib: int | None
    temperature_stamp: int
    power_stamp: int


_HIGHEST_PSTATE = 15


def performance_state(mask: int) -> int | None:
    """Return the P-number of an ``NV2080_CTRL_PERF_PSTATES`` mask, or None.

    The firmware sets one bit for the state (P0 = 0x1, P8 = 0x100, P15 = 0x8000). No bit, more
    than one, or a bit past P15 is not a state.
    """
    if mask <= 0 or mask & (mask - 1):
        return None
    state = mask.bit_length() - 1
    return state if state <= _HIGHEST_PSTATE else None


def _section(page: bytes, offset: int, fields: str) -> tuple[int, ...] | None:
    (stamp,) = _STAMP.unpack_from(page, offset)
    if not trusted(stamp):
        return None
    return tuple(
        int(value) for value in struct.unpack_from(f"<{fields}", page, offset + _STAMP.size)
    )


def decode_shared_data(page: bytes) -> NvSharedReadings:
    if len(page) < SHARED_DATA_BYTES:
        msg = f"the shared data is {SHARED_DATA_BYTES} bytes; got {len(page)}"
        raise TelemetryPageError(msg)
    temperature = _section(page, TEMPERATURES_OFFSET, "i")
    memory_temperature = _section(page, TEMPERATURES_OFFSET + TEMPERATURE_SECTION_BYTES, "i")
    instant = _section(page, INSTANT_POWER_OFFSET, "III")
    average = _section(page, AVERAGE_POWER_OFFSET, "III")
    limit = _section(page, POWER_LIMIT_OFFSET, "II")
    clocks = _section(page, CLOCKS_OFFSET, "4I")
    utilization = _section(page, UTILIZATION_OFFSET, "II")
    pstate = _section(page, PSTATE_OFFSET, "I")
    throttle = _section(page, THROTTLE_OFFSET, "I")
    pma = _section(page, PMA_OFFSET, "QQ")
    return NvSharedReadings(
        temperature_c=None if temperature is None else temperature[0] / _TEMPERATURE_SCALE,
        memory_temperature_c=(
            None if memory_temperature is None else memory_temperature[0] / _TEMPERATURE_SCALE
        ),
        power_w=None if instant is None else instant[0] / _MILLI,
        module_power_w=None if instant is None else instant[1] / _MILLI,
        average_power_w=None if average is None else average[0] / _MILLI,
        power_limit_w=None if limit is None else limit[1] / _MILLI,
        clock_mhz=None if clocks is None else clocks[0],
        memory_clock_mhz=None if clocks is None else clocks[1],
        utilization_percent=None if utilization is None else utilization[0],
        memory_utilization_percent=None if utilization is None else utilization[1],
        pstate=None if pstate is None else performance_state(pstate[0]),
        throttle_reasons=None if throttle is None else throttle[0],
        memory_total_mib=None if pma is None else pma[0] >> _MIB_SHIFT,
        memory_free_mib=None if pma is None else pma[1] >> _MIB_SHIFT,
        temperature_stamp=_STAMP.unpack_from(page, TEMPERATURES_OFFSET)[0],
        power_stamp=_STAMP.unpack_from(page, INSTANT_POWER_OFFSET)[0],
    )
