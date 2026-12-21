r"""Read the RTX 4090's telemetry through its firmware, as ``chestnut-smi`` does, and check it.

Needs the RTX 4090 in the dock (skipped for any other card), the 570.190 firmware in the
verified cache, and a card nothing has booted since its last reset. It holds the card with
``NvTelemetryCard``, the same code ``chestnut-smi`` uses: boot, set up the telemetry page,
take three samples a second apart, and leave, which resets the card. Then it opens the dock
again and checks the card answers with its protected region cleared. Run it alone, serially:

    CHESTNUT_RUN_HARDWARE_TESTS=1 uv run --no-sync pytest -n 0 -m hardware -s \\
        tests/e2e/test_nvidia_telemetry_hardware.py

With ``-s`` it prints each boot stage once, each sample's readings and stamps, and what the
card answers after the reset.
"""

import itertools
import time

import pytest

from chestnut_pci import PciTopologyError, open_pci_endpoint
from chestnut_pci.usb import UsbDeviceInfo
from chestnut_runtime import discover_usb_devices, open_usb_session
from chestnut_runtime.device_lock import DeviceLock
from chestnut_runtime.gpu_telemetry import GpuTelemetry, GpuVendor
from chestnut_runtime.nv_boot_report import NvBootProgress
from chestnut_runtime.nv_card import NV_PFB_PRI_MMU_WPR2_ADDR_HI, NV_PMC_BOOT_0, NVIDIA_VENDOR_ID
from chestnut_runtime.nv_firmware import nv_firmware_cached
from chestnut_runtime.nv_telemetry import NvStartStep
from chestnut_runtime.nv_telemetry_card import NvTelemetryCard
from chestnut_runtime.supported_card import UnsupportedCardError

pytestmark = pytest.mark.hardware

_AD102_IDS = 0x268410DE
_AD102_BOOT_0 = 0x192000A1
_SAMPLES = 3
_SAMPLE_SPACING_S = 1.0


class _Stages:
    """Print each boot stage once (the stream's percentages are left out)."""

    def __init__(self) -> None:
        self.seen: list[str] = []

    def __call__(self, progress: NvBootProgress | NvStartStep) -> None:
        stage = str(progress.stage if isinstance(progress, NvBootProgress) else progress)
        if stage not in self.seen:
            self.seen.append(stage)
            shown = progress.text if isinstance(progress, NvBootProgress) else stage
            print(f"  {shown}", flush=True)  # noqa: T201 - the boot's stages are evidence


def _check_ranges(gpu: GpuTelemetry) -> None:
    assert gpu.vendor is GpuVendor.NVIDIA
    assert gpu.temperature_c is not None
    assert 10.0 <= gpu.temperature_c <= 95.0
    assert gpu.power_w is not None
    assert 5.0 <= gpu.power_w <= 600.0
    assert gpu.power_limit_w is not None
    assert 100.0 <= gpu.power_limit_w <= 600.0
    assert gpu.clock_mhz is not None
    assert gpu.clock_mhz > 0
    assert gpu.memory_clock_mhz is not None
    assert gpu.memory_clock_mhz > 0
    assert gpu.utilization_percent is not None
    assert 0 <= gpu.utilization_percent <= 100
    assert gpu.memory_utilization_percent is not None
    assert 0 <= gpu.memory_utilization_percent <= 100
    # Not provided by the 570.190 firmware: shown as not available, never made up.
    assert (gpu.fan_percent, gpu.fan_rpm, gpu.hotspot_temperature_c) == (None, None, None)


def _pstate(gpu: GpuTelemetry) -> str:
    state = gpu.performance_state
    return "P-state N/A" if state is None else f"P{state}"


def _stamps(gpu: GpuTelemetry) -> tuple[int, int]:
    assert gpu.nvidia is not None
    return gpu.nvidia.temperature_stamp, gpu.nvidia.power_stamp


def test_three_samples_a_second_apart_are_sane_and_their_stamps_advance() -> None:
    devices = discover_usb_devices()
    if not devices:
        pytest.skip("no Chestnut dock is connected")
    if not nv_firmware_cached():
        pytest.skip("the NVIDIA 570.190 firmware is not in the verified cache")
    card = NvTelemetryCard(devices[0])
    try:
        card.__enter__()
    except PciTopologyError:
        pytest.skip("the card in the dock is not an NVIDIA card")
    except UnsupportedCardError:
        pytest.skip("the NVIDIA card in the dock is not an RTX 4090")
    samples: list[GpuTelemetry] = []
    try:
        card.start(_Stages())
        for index in range(_SAMPLES):
            if index:
                time.sleep(_SAMPLE_SPACING_S)
            gpu = card.sample()
            print(  # noqa: T201 - opted-in hardware runs report raw evidence
                f"sample {index + 1}: {gpu.temperature_c} C, {gpu.power_w} W of "
                f"{gpu.power_limit_w} W, {gpu.clock_mhz}/{gpu.memory_clock_mhz} MHz, "
                f"{gpu.utilization_percent}%/{gpu.memory_utilization_percent}% busy, "
                f"{_pstate(gpu)}; stamps {_stamps(gpu)}"
            )
            samples.append(gpu)
    finally:
        card.close()  # resets the card, whatever happened above

    for gpu in samples:
        _check_ranges(gpu)
    stamps = [_stamps(gpu) for gpu in samples]
    for before, after in itertools.pairwise(stamps):
        assert after[0] >= before[0], stamps
        assert after[1] >= before[1], stamps
    assert stamps[-1][0] > stamps[0][0], stamps
    assert stamps[-1][1] > stamps[0][1], stamps
    _check_the_card_after_its_reset(devices[0])


def _check_the_card_after_its_reset(device: UsbDeviceInfo) -> None:
    lock = DeviceLock.acquire(device)
    clean = False
    try:
        with open_usb_session(device) as session:
            after = open_pci_endpoint(session, vendor_id=NVIDIA_VENDOR_ID)
            bdf, bar0 = after.bdf, after.bar(0).base
            ids = session.pci_config_read(bdf.bus, bdf.device, bdf.function, 0, 4)
            boot0 = int.from_bytes(session.pcie_mem_read(bar0 + NV_PMC_BOOT_0, 4), "little")
            wpr2 = int.from_bytes(
                session.pcie_mem_read(bar0 + NV_PFB_PRI_MMU_WPR2_ADDR_HI, 4), "little"
            )
            clean = True
    finally:
        lock.release(clean=clean)
    print(  # noqa: T201 - opted-in hardware runs report raw evidence
        f"after the reset: IDs 0x{ids:08X}, boot 0x{boot0:08X}, WPR2 0x{wpr2:08X}"
    )
    assert (ids, boot0) == (_AD102_IDS, _AD102_BOOT_0)
    assert wpr2 == 0, "the reset left the protected region set up"
