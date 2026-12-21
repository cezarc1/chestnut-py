import base64
import dataclasses
from pathlib import Path

from chestnut_pci import PciIdentity
from chestnut_pci.pci import PciBdf, PciLinkHealth
from chestnut_pci.telemetry import (
    Asm24BridgeTelemetry,
    ChestnutDockTelemetry,
    PciAerStatus,
    PciFabricTelemetry,
    PciHopTelemetry,
    SlotState,
)
from chestnut_pci.usb import UsbDeviceInfo, UsbLinkSpeed
from chestnut_runtime.amd_smu import AmdSmuMetrics, decode_amd_smu_metrics
from chestnut_runtime.gpu_telemetry import (
    DeviceTelemetry,
    GpuTelemetry,
    amd_smu_to_gpu_telemetry,
)

GOLDEN = Path(__file__).parent / "golden"
BAD_TLP = 0x40
REPLAY_TIMER_TIMEOUT = 0x1000
ADVISORY_NON_FATAL = 0x2000
COMPLETION_TIMEOUT = 0x4000
GIB = 1 << 30
FULL_SLOT = PciLinkHealth(current_speed=3, max_speed=3, current_width=4, max_width=4)
RIG_SLOT = PciLinkHealth(current_speed=3, max_speed=3, current_width=2, max_width=4)
CRAWLING_SLOT = PciLinkHealth(current_speed=1, max_speed=3, current_width=1, max_width=4)


def sample_metrics(name: str) -> AmdSmuMetrics:
    raw = bytes.fromhex((GOLDEN / f"smu_metrics_if33_{name}.hex").read_text())
    return decode_amd_smu_metrics(raw, driver_interface_version=0x33)


def sample_usb(speed: UsbLinkSpeed = UsbLinkSpeed.SUPER_PLUS_10G_20G) -> UsbDeviceInfo:
    return UsbDeviceInfo(
        vendor_id=0x3801,
        product_id=0x0001,
        bus_number=0,
        device_address=1,
        product="custom 8516b768-CLEAN",
        serial_number="1a2b3c4d",
        usb_speed=speed,
    )


def sample_aer(
    *, correctable: int = 0, correctable_mask: int = 0, uncorrectable: int = 0
) -> PciAerStatus:
    return PciAerStatus(
        cap_offset=0x100,
        uncorrectable_raw=uncorrectable,
        uncorrectable_mask=0,
        uncorrectable_severity=0x0046_2030,
        correctable_raw=correctable,
        correctable_mask=correctable_mask,
    )


def sample_hop(bus: int, aer: PciAerStatus | None, *, is_bridge: bool = True) -> PciHopTelemetry:
    return PciHopTelemetry(
        bdf=PciBdf(bus, 0, 0),
        identity=PciIdentity(vendor_id=0x1B21, device_id=0x2464),
        is_bridge=is_bridge,
        link=FULL_SLOT,
        eq_complete=True,
        dll_link_active=None,
        presence_detect=None,
        aer=aer,
    )


def sample_dock(  # noqa: PLR0913
    *,
    usb: UsbDeviceInfo | None = None,
    usb_speed: UsbLinkSpeed = UsbLinkSpeed.SUPER_PLUS_10G_20G,
    slot_state: SlotState = SlotState.ENDPOINT_PRESENT,
    slot_link: PciLinkHealth | None = FULL_SLOT,
    slot_aer: PciAerStatus | None = None,
    bridge_ltssm: int | None = 0x78,
    anonymous: bool = False,
) -> ChestnutDockTelemetry:
    hops = (
        sample_hop(0, sample_aer()),
        sample_hop(1, slot_aer if slot_aer is not None else sample_aer()),
        sample_hop(2, sample_aer(), is_bridge=False),
    )
    bridge = (
        None
        if bridge_ltssm is None
        else Asm24BridgeTelemetry(
            firmware_version="8516b768-CLEAN",
            ltssm_state=bridge_ltssm,
            link_up=bridge_ltssm == 0x78,
            bridge_vendor_id=0x1B21,
            bridge_device_id=0x2464,
            dma_fence_counter=0,
        )
    )
    return ChestnutDockTelemetry(
        usb=None if anonymous else (usb if usb is not None else sample_usb(usb_speed)),
        bridge=bridge,
        fabric=PciFabricTelemetry(
            hops=hops,
            slot_state=slot_state,
            slot_link=slot_link,
            endpoint_link=PciLinkHealth(5, 5, 16, 16),
        ),
        bridge_unavailable_reason=None if bridge is not None else "not verified",
    )


def sample_device(
    dock: ChestnutDockTelemetry | None = None,
    *,
    gpu: GpuTelemetry | None = None,
    gpu_unavailable_reason: str | None = None,
    gpu_read_failed: bool = False,
) -> DeviceTelemetry:
    resolved_gpu = (
        None
        if gpu_unavailable_reason is not None
        else (gpu if gpu is not None else amd_smu_to_gpu_telemetry(sample_metrics("idle")))
    )
    return DeviceTelemetry(
        dock=sample_dock() if dock is None else dock,
        gpu=resolved_gpu,
        vram_total_bytes=16 * GIB,
        vram_allocated_bytes=GIB,
        vram_cached_bytes=GIB // 2,
        gpu_unavailable_reason=gpu_unavailable_reason,
        gpu_read_failed=gpu_read_failed,
    )


# Stands in for the card's serial number, which lives in the raw SMU table.
SERIAL_CANARY = b"SN-CANARY-7Q4ZK9W2"


def with_serial_canary(telemetry: DeviceTelemetry) -> DeviceTelemetry:
    """Return the telemetry with the canary as its raw SMU table."""
    gpu = telemetry.gpu
    assert gpu is not None
    assert gpu.amd is not None
    marked = dataclasses.replace(gpu, amd=dataclasses.replace(gpu.amd, raw=SERIAL_CANARY))
    return dataclasses.replace(telemetry, gpu=marked)


def serial_canary_leaks(text: str) -> list[str]:
    """Return the encodings of the canary found in ``text``: none, if nothing leaked."""
    encodings = {
        "text": SERIAL_CANARY.decode(),
        "hex": SERIAL_CANARY.hex(),
        "upper hex": SERIAL_CANARY.hex().upper(),
        "spaced hex": SERIAL_CANARY.hex(" "),
        "base64": base64.b64encode(SERIAL_CANARY).decode(),
        "list of numbers": ", ".join(str(byte) for byte in SERIAL_CANARY),
        "packed numbers": ",".join(str(byte) for byte in SERIAL_CANARY),
    }
    return [name for name, encoded in encodings.items() if encoded in text]
