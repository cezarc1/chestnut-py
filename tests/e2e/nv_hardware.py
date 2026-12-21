"""What the NVIDIA hardware tests share: the RTX 4090 in the dock, held and always reset after.

``rtx_4090_in_the_dock`` takes the device's lock, opens the dock and routes it to the card; a test
with no dock, or with another card in it, is skipped. Leaving, however the test ends, resets the
card through its bridge (which always releases the bridge's reset bit), opens the dock again and
checks the card answers with its protected region cleared; then the lock is released, marked as a
crash would leave it if anything failed.
"""

import sys
from collections.abc import Callable, Generator
from contextlib import contextmanager
from pathlib import Path

import pytest

from chestnut_pci import PciEndpoint, PciTopologyError, open_pci_endpoint
from chestnut_pci.usb_session import UsbSession
from chestnut_runtime import discover_usb_devices, open_usb_session
from chestnut_runtime.device_lock import DeviceLock
from chestnut_runtime.nv_boot_shared import release_dock
from chestnut_runtime.nv_card import NV_PFB_PRI_MMU_WPR2_ADDR_HI, NV_PMC_BOOT_0, NVIDIA_VENDOR_ID
from chestnut_runtime.nv_card_reset import secondary_bus_reset
from chestnut_runtime.nv_dock_layout import DOCK_BYTES, PAGE, TELEMETRY_PAGE
from chestnut_runtime.nv_telemetry_page import NvSharedReadings, decode_shared_data
from chestnut_runtime.nv_tinygrad import VENDOR_DIR

AD102_IDS = 0x268410DE
AD102_BOOT_0 = 0x192000A1


def _rtx_4090(session: UsbSession) -> PciEndpoint | None:
    """Open the card if it is an RTX 4090; None (bridges put back as found) if it is not."""
    try:
        endpoint = open_pci_endpoint(session, vendor_id=NVIDIA_VENDOR_ID)
    except PciTopologyError:
        return None
    bdf = endpoint.bdf
    ids = session.pci_config_read(bdf.bus, bdf.device, bdf.function, 0, 4)
    return endpoint if ids == AD102_IDS else None


def readings(read_dock: Callable[[int], bytes]) -> NvSharedReadings:
    """Read the firmware's telemetry page from the dock."""
    return decode_shared_data(read_dock(DOCK_BYTES)[TELEMETRY_PAGE : TELEMETRY_PAGE + PAGE])


def assert_tinygrad_came_from_the_copy() -> None:
    loaded = [m for n, m in sys.modules.items() if n == "tinygrad" or n.startswith("tinygrad.")]
    files = [Path(f).resolve() for m in loaded if (f := getattr(m, "__file__", None))]
    assert files, "no tinygrad module was loaded"
    assert [f for f in files if not f.is_relative_to(VENDOR_DIR)] == []


def _reset_and_check(session: UsbSession, endpoint: PciEndpoint) -> None:
    release_dock(session)  # slots a stopped transfer armed; refuses, sending nothing, a held read
    secondary_bus_reset(session, endpoint)  # always releases the bridge's reset bit
    after = open_pci_endpoint(session, vendor_id=NVIDIA_VENDOR_ID)
    bdf, bar0 = after.bdf, after.bar(0).base
    ids = session.pci_config_read(bdf.bus, bdf.device, bdf.function, 0, 4)
    boot0 = session.pcie_peek_u32(bar0 + NV_PMC_BOOT_0)
    wpr2 = session.pcie_peek_u32(bar0 + NV_PFB_PRI_MMU_WPR2_ADDR_HI)
    print(  # noqa: T201 - opted-in hardware runs report raw evidence
        f"after the reset: IDs 0x{ids:08X}, boot 0x{boot0:08X}, WPR2 0x{wpr2:08X}"
    )
    assert (ids, boot0) == (AD102_IDS, AD102_BOOT_0)
    assert wpr2 == 0, "the reset left the protected region set up"


@contextmanager
def rtx_4090_in_the_dock() -> Generator[tuple[UsbSession, PciEndpoint]]:
    """Hold the dock's session and the RTX 4090 in it, locked; reset and check it after."""
    devices = discover_usb_devices()
    if not devices:
        pytest.skip("no Chestnut dock is connected")
    lock = DeviceLock.acquire(devices[0])
    clean = False
    try:
        with open_usb_session(devices[0]) as session:
            endpoint = _rtx_4090(session)
            if endpoint is None:
                clean = True
                pytest.skip("the card in the dock is not an RTX 4090 (0x10DE:0x2684)")
            try:
                yield session, endpoint
            except BaseException as failure:
                try:  # the card is still reset; a failed check after it must not hide `failure`
                    _reset_and_check(session, endpoint)
                except BaseException as after:  # noqa: BLE001 - the body's failure is raised
                    failure.add_note(f"resetting after it: {type(after).__name__}: {after}")
                raise
            _reset_and_check(session, endpoint)
            clean = True
    finally:
        lock.release(clean=clean)  # a failed run leaves the lock marked, as any crash would
