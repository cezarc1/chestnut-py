r"""Boot the RTX 4090's firmware in the dock natively, make three objects, close, and check it.

Needs the NVIDIA card in the dock (skipped otherwise), the 570.190 firmware in the verified
cache, and a card nothing has booted since its last reset (the boot refuses one that has, then
resets it and tries once more). Run it alone, serially:

    CHESTNUT_RUN_HARDWARE_TESTS=1 uv run --no-sync pytest -n 0 -m hardware -s \\
        tests/e2e/test_nvidia_boot_hardware.py

With ``-s`` it prints each stage as the boot reaches it, the image stream's report (slots,
gates and how each was known, longest gap between gates, seconds), the three handles, and
what the card answers after the closing reset.
"""

import pytest

from chestnut_pci import PciEndpoint, PciTopologyError, open_pci_endpoint
from chestnut_pci.usb_session import UsbSession
from chestnut_runtime import discover_usb_devices, open_usb_session
from chestnut_runtime.device_lock import DeviceLock
from chestnut_runtime.nv_boot import boot_nv_gsp
from chestnut_runtime.nv_boot_report import NvBootProgress
from chestnut_runtime.nv_card import (
    NV_PFB_PRI_MMU_WPR2_ADDR_HI,
    NV_PMC_BOOT_0,
    NVIDIA_VENDOR_ID,
)
from chestnut_runtime.nv_firmware import nv_firmware_cached
from chestnut_runtime.nv_gsp_rpc import (
    FIRST_OBJECT_HANDLE,
    NV01_DEVICE_0,
    NV01_ROOT,
    NV20_SUBDEVICE_0,
    PRIV_ROOT_CLIENT,
    device_alloc_params,
    root_alloc_params,
    subdevice_alloc_params,
)

pytestmark = pytest.mark.hardware

_AD102_IDS = 0x268410DE
_AD102_BOOT_0 = 0x192000A1


class _StatusLine:
    """Print each stage once, and the stream in steps of ten percent."""

    def __init__(self) -> None:
        self.last = ""

    def __call__(self, progress: NvBootProgress) -> None:
        shown = progress.text
        if progress.fraction is not None and round(progress.fraction * 100) % 10:
            return
        if shown != self.last:
            self.last = shown
            print(f"  {shown}", flush=True)  # noqa: T201 - the boot's status line is evidence


def _nvidia_endpoint(session: UsbSession) -> PciEndpoint | None:
    """Open the card if it is NVIDIA's; None (bridges put back as found) if it is not."""
    try:
        return open_pci_endpoint(session, vendor_id=NVIDIA_VENDOR_ID)
    except PciTopologyError:
        return None


def _boot_and_check(session: UsbSession, endpoint: PciEndpoint) -> None:
    def reopen() -> PciEndpoint:
        return open_pci_endpoint(session, vendor_id=NVIDIA_VENDOR_ID)

    gsp = boot_nv_gsp(session, endpoint, reopen=reopen, progress=_StatusLine())
    try:
        print(gsp.stream_report.summary())  # noqa: T201 - the stream report is evidence
        root = gsp.rm_alloc(parent=0, class_id=NV01_ROOT, params=root_alloc_params())
        device = gsp.rm_alloc(
            parent=PRIV_ROOT_CLIENT,
            class_id=NV01_DEVICE_0,
            params=device_alloc_params(client_share=PRIV_ROOT_CLIENT),
        )
        subdevice = gsp.rm_alloc(
            parent=device, class_id=NV20_SUBDEVICE_0, params=subdevice_alloc_params()
        )
        print(  # noqa: T201 - opted-in hardware runs report raw evidence
            f"objects: root 0x{root:X}, device 0x{device:X}, subdevice 0x{subdevice:X}"
        )
        assert (root, device, subdevice) == (
            FIRST_OBJECT_HANDLE,
            FIRST_OBJECT_HANDLE + 1,
            FIRST_OBJECT_HANDLE + 2,
        )
        assert gsp.stream_report.sent == gsp.stream_report.slots
    finally:
        gsp.close()

    after = open_pci_endpoint(session, vendor_id=NVIDIA_VENDOR_ID)
    bdf, bar0 = after.bdf, after.bar(0).base
    ids = session.pci_config_read(bdf.bus, bdf.device, bdf.function, 0, 4)
    boot0 = int.from_bytes(session.pcie_mem_read(bar0 + NV_PMC_BOOT_0, 4), "little")
    wpr2 = int.from_bytes(session.pcie_mem_read(bar0 + NV_PFB_PRI_MMU_WPR2_ADDR_HI, 4), "little")
    print(  # noqa: T201 - opted-in hardware runs report raw evidence
        f"after the reset: IDs 0x{ids:08X}, boot 0x{boot0:08X}, WPR2 0x{wpr2:08X}"
    )
    assert (ids, boot0) == (_AD102_IDS, _AD102_BOOT_0)
    assert wpr2 == 0, "the reset left the protected region set up"


def test_the_card_boots_makes_three_objects_and_answers_after_its_reset() -> None:
    devices = discover_usb_devices()
    if not devices:
        pytest.skip("no Chestnut dock is connected")
    if not nv_firmware_cached():
        pytest.skip("the NVIDIA 570.190 firmware is not in the verified cache")
    lock = DeviceLock.acquire(devices[0])
    clean = False
    try:
        with open_usb_session(devices[0]) as session:
            endpoint = _nvidia_endpoint(session)
            if endpoint is not None:
                _boot_and_check(session, endpoint)
            clean = True
    finally:
        lock.release(clean=clean)  # a failed run leaves the lock marked, as any crash would
    if endpoint is None:
        pytest.skip("the card in the dock is not an NVIDIA card")
