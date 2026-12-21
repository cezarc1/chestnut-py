import struct

import pytest

from chestnut_runtime import nv_telemetry_page as page_module
from chestnut_runtime.nv_telemetry_page import (
    SEQUENCE_START,
    SHARED_DATA_BYTES,
    TelemetryPageError,
    decode_shared_data,
    trusted,
)


def page(**sections: bytes) -> bytes:
    offsets = {
        "pma": page_module.PMA_OFFSET,
        "clocks": page_module.CLOCKS_OFFSET,
        "throttle": page_module.THROTTLE_OFFSET,
        "utilization": page_module.UTILIZATION_OFFSET,
        "pstate": page_module.PSTATE_OFFSET,
        "power_limit": page_module.POWER_LIMIT_OFFSET,
        "temperatures": page_module.TEMPERATURES_OFFSET,
        "average_power": page_module.AVERAGE_POWER_OFFSET,
        "instant_power": page_module.INSTANT_POWER_OFFSET,
    }
    buffer = bytearray(SHARED_DATA_BYTES)
    for name, data in sections.items():
        buffer[offsets[name] : offsets[name] + len(data)] = data
    return bytes(buffer)


def test_the_offsets_match_the_570_header() -> None:
    assert SHARED_DATA_BYTES == 464
    assert page_module.PMA_OFFSET == 16
    assert page_module.CLOCKS_OFFSET == 72
    assert page_module.UTILIZATION_OFFSET == 112
    assert page_module.POWER_LIMIT_OFFSET == 280
    assert page_module.TEMPERATURES_OFFSET == 296
    assert page_module.AVERAGE_POWER_OFFSET == 368
    assert page_module.INSTANT_POWER_OFFSET == 392
    assert page_module.PCI_OFFSET == 416


def test_a_polled_section_is_decoded_once_it_has_a_timestamp() -> None:
    readings = decode_shared_data(
        page(
            temperatures=struct.pack("<Qi4xQi4x", 1_000, int(41.5 * 256), 1_000, 50 * 256),
            instant_power=struct.pack("<QIII", 1_000, 23_500, 30_900, 0),
            average_power=struct.pack("<QIII", 1_000, 22_000, 0, 0),
            clocks=struct.pack("<Q4I", 1_000, 1065, 810, 540, 1065),
            utilization=struct.pack("<QII", 1_000, 7, 2),
            power_limit=struct.pack("<QII", 1_000, 400_000, 450_000),
            pstate=struct.pack("<QI", 1_000, 0x100),
            throttle=struct.pack("<QI", 1_000, 0x4),
        )
    )
    assert readings.temperature_c == 41.5
    assert readings.memory_temperature_c == 50.0
    assert readings.power_w == 23.5
    assert readings.module_power_w == 30.9
    assert readings.average_power_w == 22.0
    assert readings.clock_mhz == 1065
    assert readings.memory_clock_mhz == 810
    assert readings.utilization_percent == 7
    assert readings.memory_utilization_percent == 2
    assert readings.power_limit_w == 450.0
    assert readings.pstate == 8
    assert readings.throttle_reasons == 4
    assert readings.temperature_stamp == 1_000


def test_a_section_the_firmware_has_not_written_reads_as_absent() -> None:
    readings = decode_shared_data(page())
    assert readings.temperature_c is None
    assert readings.power_w is None
    assert readings.memory_total_mib is None


def test_a_section_caught_mid_write_reads_as_absent() -> None:
    readings = decode_shared_data(
        page(temperatures=struct.pack("<Qi4x", 0xFFFF_FFFF_FFFF_FFFF, 10_000))
    )
    assert readings.temperature_c is None


def test_memory_totals_use_the_sequence_form_of_timestamp() -> None:
    even, odd = SEQUENCE_START + 2, SEQUENCE_START + 3
    closed = decode_shared_data(page(pma=struct.pack("<QQQ", even, 24 << 30, 23 << 30)))
    assert (closed.memory_total_mib, closed.memory_free_mib) == (24 * 1024, 23 * 1024)
    assert (
        decode_shared_data(page(pma=struct.pack("<QQQ", odd, 24 << 30, 0))).memory_total_mib is None
    )
    assert trusted(1)
    assert not trusted(0)
    assert not trusted(odd)


def test_a_short_page_is_refused() -> None:
    with pytest.raises(TelemetryPageError, match="464"):
        decode_shared_data(bytes(100))


@pytest.mark.parametrize(
    ("raw", "state"),
    [(0x1, 0), (0x2, 1), (0x8, 3), (0x20, 5), (0x100, 8), (0x8000, 15)],
)
def test_the_performance_state_is_the_one_bit_the_firmware_sets(raw: int, state: int) -> None:
    # NV2080_CTRL_PERF_PSTATES: one bit a state. Seen on the card: 1, 8, 32 and 256 (idle).
    readings = decode_shared_data(page(pstate=struct.pack("<QI", 1_000, raw)))
    assert readings.pstate == state


@pytest.mark.parametrize("raw", [0, 0x3, 0x101, 0xFFFF_FFFF, 0x1_0000])
def test_no_bit_or_more_than_one_bit_or_a_bit_past_p15_is_not_a_performance_state(
    raw: int,
) -> None:
    readings = decode_shared_data(page(pstate=struct.pack("<QI", 1_000, raw)))
    assert readings.pstate is None
