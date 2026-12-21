"""Everything an NVIDIA boot places, composed from the firmware, the card's ROM and card facts.

``compose_nv_boot`` is pure: it touches no hardware. Its ``NvBootPlan`` holds

* the 512 KB dock image as it must stand before any loader runs (queues set up, the two
  requests the firmware reads at start already queued);
* the images to stage in card memory, in order, each as "clear the reserved pages, then write
  the data", which is how the reference boot wrote them;
* how to start the two heavy-secure loaders (FWSEC, then the booter) and what goes in the
  mailboxes;
* the firmware image and the ring it is streamed through;
* where the command queue's writer stands, so later requests continue it.
"""

from dataclasses import dataclass
from typing import Final

from chestnut_runtime.nv_dock_layout import (
    ARGUMENTS_PAGE,
    COMMAND_QUEUE,
    DOCK_BYTES,
    FLUSH_PAGE,
    PAGE,
    QUEUE_BYTES,
    QUEUE_TABLE,
    REGION_LIST_PAGE,
    SLOT,
    STATUS_QUEUE,
    TELEMETRY_PAGE,
    NvDockLayout,
    dock_bus,
    image_slots,
    radix3_tables,
)
from chestnut_runtime.nv_firmware import HsLoadParameters, NvFirmwareSet
from chestnut_runtime.nv_gsp_rpc import GspFunction, frame_rpc, place_record
from chestnut_runtime.nv_gsp_structs import (
    LOG_REGION_BYTES,
    LOG_REGION_NAMES,
    BootMetadata,
    GspStructError,
    NvCardFacts,
    QueueTxHeader,
    WprPlan,
    boot_regions,
    gsp_arguments,
    registry_table,
    system_info,
)
from chestnut_runtime.nv_vbios import prepare_fwsec_frts

CARD_STAGING_BASE: Final = 0x200000  # card memory below this holds only the cleared first page
FIRST_PAGE_BYTES: Final = PAGE
_WRITE_PTR_AT = 16


@dataclass(frozen=True, slots=True)
class CardStage:
    """One image in card memory: clear ``reserved`` bytes at ``offset``, then write ``data``."""

    name: str
    offset: int
    reserved: int
    data: bytes

    def writes(self) -> tuple[tuple[int, bytes], ...]:
        clear = ((self.offset, bytes(self.reserved)),)
        return clear if not self.data else (*clear, (self.offset, self.data))


@dataclass(frozen=True, slots=True)
class HsLaunch:
    """A heavy-secure loader staged in card memory and how its boot ROM is to load it."""

    image_offset: int
    load: HsLoadParameters
    mailbox: int | None


@dataclass(frozen=True, slots=True)
class ImageStream:
    """The 64 MB image, sent one 16 KB slot at a time through the ring."""

    image: bytes
    slots: int
    ring_first_slot: int
    ring_slots: int

    def slot_data(self, index: int) -> bytes:
        if not 0 <= index < self.slots:
            msg = f"image slot {index} is outside 0..{self.slots - 1}"
            raise IndexError(msg)
        return self.image[index * SLOT : (index + 1) * SLOT].ljust(SLOT, b"\x00")

    def ring_slot(self, index: int) -> int:
        """Return the dock slot image slot ``index`` is read from."""
        return self.ring_first_slot + index % self.ring_slots

    def gate_bus(self, index: int) -> int:
        """Return the bus address at which the loader waits for image slot ``index``."""
        return dock_bus(self.ring_slot(index) * SLOT)


@dataclass(frozen=True, slots=True)
class CommandQueueState:
    """Where the next request goes: its sequence number and the queue's write pointer."""

    next_sequence: int
    write_ptr: int
    msg_count: int


@dataclass(frozen=True, slots=True)
class NvBootPlan:
    dock_image: bytes
    layout: NvDockLayout
    card_stages: tuple[CardStage, ...]
    fwsec: HsLaunch
    booter: HsLaunch
    frts_offset: int
    metadata: BootMetadata
    region_list_bus: int
    flush_page_bus: int
    telemetry_page_bus: int
    stream: ImageStream
    command_queue: CommandQueueState

    def card_writes(self) -> tuple[tuple[int, bytes], ...]:
        """Every write to card memory before the loaders run, in order: (card offset, bytes)."""
        return tuple(write for stage in self.card_stages for write in stage.writes())


def _round_up(value: int, multiple: int) -> int:
    return (value + multiple - 1) // multiple * multiple


class _CardAllocator:
    """Hands out card memory upward from ``CARD_STAGING_BASE``, page-aligned."""

    def __init__(self) -> None:
        self._next = CARD_STAGING_BASE
        self.stages: list[CardStage] = [CardStage("first page", 0, FIRST_PAGE_BYTES, b"")]

    def stage(self, name: str, data: bytes) -> int:
        offset, reserved = self._next, _round_up(len(data), PAGE)
        self.stages.append(CardStage(name, offset, reserved, data))
        self._next += reserved
        return offset


def _put(image: bytearray, offset: int, data: bytes) -> None:
    if offset + len(data) > len(image):
        msg = f"0x{len(data):X} bytes at 0x{offset:X} run past the dock's memory"
        raise GspStructError(msg)
    image[offset : offset + len(data)] = data


def compose_nv_boot(firmware: NvFirmwareSet, vbios: bytes, card: NvCardFacts) -> NvBootPlan:
    """Compose the whole boot. Raises if the ROM, firmware or card facts do not fit together."""
    gsp, bootloader = firmware.gsp, firmware.bootloader
    image_pages = -(-len(gsp.image) // PAGE)
    layout = NvDockLayout.for_boot(bootloader_bytes=len(bootloader.image), image_pages=image_pages)
    if len(gsp.signature) > PAGE:
        msg = f"the signature is 0x{len(gsp.signature):X} bytes; one page is laid out for it"
        raise GspStructError(msg)
    fwsec = prepare_fwsec_frts(vbios, vram_bytes=card.vram_bytes)
    wpr = WprPlan.for_card(
        vram_bytes=card.vram_bytes,
        bootloader_bytes=len(bootloader.image),
        image_bytes=len(gsp.image),
    )
    if wpr.frts_offset != fwsec.frts_offset:
        msg = f"FRTS at 0x{wpr.frts_offset:X} in the metadata but 0x{fwsec.frts_offset:X} in FWSEC"
        raise GspStructError(msg)

    card_memory = _CardAllocator()
    fwsec_offset = card_memory.stage("FWSEC (FRTS)", fwsec.image)
    booter_offset = card_memory.stage("booter", firmware.booter.image)
    log_bytes = LOG_REGION_BYTES * len(LOG_REGION_NAMES)
    log_offset = card_memory.stage("firmware logs", bytes(log_bytes))

    image = bytearray(DOCK_BYTES)
    queue_pages = QUEUE_BYTES // PAGE
    pages = [dock_bus(QUEUE_TABLE + i * PAGE) for i in range(1 + queue_pages)]
    pages += [dock_bus(STATUS_QUEUE + i * PAGE) for i in range(queue_pages)]
    if len(pages) * 8 > PAGE:
        msg = "the queues' page table does not fit one page"
        raise GspStructError(msg)
    _put(image, QUEUE_TABLE, b"".join(page.to_bytes(8, "little") for page in pages))
    header = QueueTxHeader.for_queue(QUEUE_BYTES)
    _put(
        image,
        ARGUMENTS_PAGE,
        gsp_arguments(queue_table_bus=pages[0], entry_count=len(pages), queue_bytes=QUEUE_BYTES),
    )
    regions = boot_regions(log_address=log_offset, arguments_bus=dock_bus(ARGUMENTS_PAGE))
    _put(image, REGION_LIST_PAGE, b"".join(region.encode() for region in regions))
    _put(image, layout.signature, gsp.signature)
    _put(image, layout.tables, radix3_tables(layout, image_pages))
    _put(image, layout.bootloader, bootloader.image)
    metadata = BootMetadata(
        radix3_bus=dock_bus(layout.tables),
        image_bytes=len(gsp.image),
        bootloader_bus=dock_bus(layout.bootloader),
        bootloader_bytes=len(bootloader.image),
        bootloader_code_offset=bootloader.code_offset,
        bootloader_data_offset=bootloader.data_offset,
        bootloader_manifest_offset=bootloader.manifest_offset,
        signature_bus=dock_bus(layout.signature),
        wpr=wpr,
    )
    _put(image, layout.metadata, metadata.encode())

    write_ptr, sequence = 0, 0
    entries_at = COMMAND_QUEUE + header.entry_offset
    for function, payload in (
        (GspFunction.GSP_SET_SYSTEM_INFO, system_info(card)),
        (GspFunction.SET_REGISTRY, registry_table()),
    ):
        for record in frame_rpc(function, payload, first_sequence=sequence):
            writes, write_ptr = place_record(
                record, write_ptr=write_ptr, msg_count=header.msg_count
            )
            for write in writes:
                _put(image, entries_at + write.offset, write.data)
            sequence += 1
    _put(image, COMMAND_QUEUE, header.encode())
    _put(image, COMMAND_QUEUE + _WRITE_PTR_AT, write_ptr.to_bytes(4, "little"))

    return NvBootPlan(
        dock_image=bytes(image),
        layout=layout,
        card_stages=tuple(card_memory.stages),
        fwsec=HsLaunch(image_offset=fwsec_offset, load=fwsec.load, mailbox=None),
        booter=HsLaunch(
            image_offset=booter_offset,
            load=firmware.booter.load,
            mailbox=dock_bus(layout.metadata),
        ),
        frts_offset=fwsec.frts_offset,
        metadata=metadata,
        region_list_bus=dock_bus(REGION_LIST_PAGE),
        flush_page_bus=dock_bus(FLUSH_PAGE),
        telemetry_page_bus=dock_bus(TELEMETRY_PAGE),
        stream=ImageStream(
            image=gsp.image,
            slots=image_slots(len(gsp.image)),
            ring_first_slot=layout.ring_first_slot,
            ring_slots=layout.ring_slots,
        ),
        command_queue=CommandQueueState(
            next_sequence=sequence, write_ptr=write_ptr, msg_count=header.msg_count
        ),
    )
