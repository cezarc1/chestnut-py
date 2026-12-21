"""TinyGrad's boot of an RTX 4090 in the dock, with the dock's memory layout and a streamed image.

TinyGrad's ``NVDev.__init__`` runs the whole boot. The dock gives the card no host memory, only
its own 512 KB (``nv_dock_layout``), so TinyGrad's two boot classes are subclassed to change where
things live, and nothing else:

* ``_DockGSP`` puts the message queues, the firmware's arguments and region list, the bootloader,
  the image's signature and page tables and the boot metadata in the dock, and the firmware's
  log buffers in card memory. Its ``init_hw`` stops at "init done": compute is set up later.
* ``_DockFLCN`` checks the dock holds what was written before any loader runs, then streams the
  64 MB image through the ring while the booter reads it, paced by the card's silence
  (``chestnut_pci.sram_ring``): no other request while a reply is owed.

Before TinyGrad starts, the card's completion timeout is switched off (the dock holds the card's
reads of an armed slot) and its flush register is pointed at the dock. The booted card keeps its
interrupt routed to the dock's trigger address, which is how the dock's memory is read; it is
closed by a bus reset (``nv_card_reset.secondary_bus_reset``). The order of every write is the
spike's (``rung4.py``), which booted the real card; ``test_nv_tg_boot_replay`` checks it against
a recording of that boot.
"""

import functools
import struct
from collections.abc import Callable

from chestnut_pci.sram_ring import GatePacer, stream_through_ring
from chestnut_runtime.nv_boot_plan import ImageStream
from chestnut_runtime.nv_boot_shared import (
    DEFAULT_DEADLINE_S,
    FIRST_GATE_WAIT_S,
    GATE_WAIT_S,
    booter_position,
    check_dock_layout,
    read_dock,
    refuse_unbootable,
    release_dock,
)
from chestnut_runtime.nv_card import (
    EXT_CAP_ID_AER,
    NV_PFB_NISO_FLUSH_SYSMEM_ADDR,
    NV_PFB_NISO_FLUSH_SYSMEM_ADDR_HI,
    PCI_COMMAND,
    PCI_COMMAND_MASTER,
    CompletionTimeout,
    DockInterrupt,
    NvBootError,
    NvBootSession,
    NvBootStage,
    NvCard,
    NvCardEndpoint,
    NvDeadline,
)
from chestnut_runtime.nv_dock_layout import (
    ARGUMENTS_PAGE,
    COMMAND_QUEUE,
    DOCK_BYTES,
    FLUSH_PAGE,
    PAGE,
    QUEUE_BYTES,
    QUEUE_TABLE,
    REGION_LIST_PAGE,
    STATUS_QUEUE,
    DockLayoutError,
    NvDockLayout,
    NvDockMemory,
    dock_bus,
    image_slots,
    radix3_tables,
)
from chestnut_runtime.nv_falcon import FALCON_CPUCTL, FALCON_MAILBOX0
from chestnut_runtime.nv_firmware import NvFirmwareKind, nv_firmware_entry, parse_nv_gsp_firmware
from chestnut_runtime.nv_gsp_structs import (
    LOG_REGION_BYTES,
    LOG_REGION_NAMES,
    QueueTxHeader,
    boot_regions,
    gsp_arguments,
)
from chestnut_runtime.nv_tg_card import NvTgCard, NvTgPciDevice, View
from chestnut_runtime.nv_tg_requests import status_messages
from chestnut_runtime.nv_tinygrad import load

_nvdev = load("tinygrad.runtime.support.nv.nvdev")
_ip = load("tinygrad.runtime.support.nv.ip")
_helpers = load("tinygrad.helpers")
_nv = load("tinygrad.runtime.autogen.nv")


class _DockDevice(NvTgPciDevice):
    """The PCI device, with what the boot classes below need: the dock and the boot's stage."""

    session: NvBootSession  # the dock's session: the card, and the dock's memory and ring

    def __init__(
        self, session: NvBootSession, endpoint: NvCardEndpoint, interrupt: DockInterrupt, aer: int
    ) -> None:
        super().__init__(session, endpoint)
        self.interrupt, self.aer = interrupt, aer
        self.read_dock = functools.partial(read_dock, session, interrupt)
        self.memory = NvDockMemory(session, self.read_dock)
        self.stage = NvBootStage.CARD_SETUP
        self.notes: list[str] = []  # what the boot saw that explains a later failure


def _fetch(kind: NvFirmwareKind) -> bytes:
    """One firmware file from TinyGrad's download cache, checked against the catalog's hash."""
    entry = nv_firmware_entry(kind)
    path = _helpers.fetch(entry.source_url, subdir="fw", sha256=entry.expected_sha256)
    return bytes(path.read_bytes())


class _DockGSP(_ip.NV_GSP):
    def init_rm_args(self) -> None:
        memory = self.nvdev.pci_dev.memory
        queue_pages = QUEUE_BYTES // PAGE
        pages = [dock_bus(QUEUE_TABLE + i * PAGE) for i in range(1 + queue_pages)]  # + commands
        pages += [dock_bus(STATUS_QUEUE + i * PAGE) for i in range(queue_pages)]  # card-written
        memory.write(QUEUE_TABLE, struct.pack(f"<{len(pages)}Q", *pages))
        memory.write(COMMAND_QUEUE, QueueTxHeader.for_queue(QUEUE_BYTES).encode())
        arguments = gsp_arguments(
            queue_table_bus=pages[0], entry_count=len(pages), queue_bytes=QUEUE_BYTES
        )
        memory.write(ARGUMENTS_PAGE, arguments)
        self.rm_args_sysmem = dock_bus(ARGUMENTS_PAGE)
        self.cmd_q_view = View(memory, COMMAND_QUEUE, QUEUE_BYTES)
        self.stat_q_view = View(memory, STATUS_QUEUE, QUEUE_BYTES)
        self.cmd_q = _ip.NVRpcQueue(self, self.cmd_q_view, None)

    def init_libos_args(self) -> None:
        size = LOG_REGION_BYTES * len(LOG_REGION_NAMES)
        allocate = self.nvdev._alloc_boot_mem  # noqa: SLF001 - TinyGrad's card-memory allocator
        _, log_address, _ = allocate(size, data=bytes(size), sysmem=False)
        regions = boot_regions(log_address=log_address, arguments_bus=self.rm_args_sysmem)
        self.nvdev.pci_dev.memory.write(REGION_LIST_PAGE, b"".join(r.encode() for r in regions))
        self.libos_args_sysmem = dock_bus(REGION_LIST_PAGE)

    def init_gsp_image(self) -> None:
        memory = self.nvdev.pci_dev.memory
        gsp = parse_nv_gsp_firmware(_fetch(NvFirmwareKind.GSP))
        if len(gsp.signature) > PAGE:
            msg = f"the signature is 0x{len(gsp.signature):X} bytes; one page is laid out for it"
            raise DockLayoutError(msg)
        bootloader = _fetch(NvFirmwareKind.BOOTLOADER)
        header = _nv.struct_nvfw_bin_hdr.from_buffer_copy(bootloader)
        self.booter_image = bootloader[header.data_offset : header.data_offset + header.data_size]
        self.booter_desc = _nv.RM_RISCV_UCODE_DESC.from_buffer_copy(
            bootloader, header.header_offset
        )
        pages = -(-len(gsp.image) // PAGE)
        self.layout = NvDockLayout.for_boot(
            bootloader_bytes=len(self.booter_image), image_pages=pages
        )
        self.gsp_image = gsp.image  # never in the dock whole: ``_stream_image`` sends it
        memory.write(self.layout.signature, gsp.signature)
        memory.write(self.layout.tables, radix3_tables(self.layout, pages))
        self.gsp_radix3_addrs = [dock_bus(self.layout.tables)]
        self.gsp_signature_bar1 = dock_bus(self.layout.signature)

    def init_boot_binary_image(self) -> None:
        self.nvdev.pci_dev.memory.write(self.layout.bootloader, self.booter_image)
        self.booter_bar1 = dock_bus(self.layout.bootloader)

    def init_wpr_meta(self) -> None:
        """TinyGrad's own metadata, with its one allocation (the metadata's page) in the dock."""
        memory = self.nvdev.pci_dev.memory

        def into_the_dock(size: int, data: bytes, **_: object) -> tuple[View, None, list[int]]:
            view = View(memory, self.layout.metadata, PAGE)
            view[:size] = data
            return view, None, [dock_bus(self.layout.metadata)]

        self.nvdev._alloc_boot_mem = into_the_dock  # noqa: SLF001
        try:
            super().init_wpr_meta()
        finally:
            del self.nvdev._alloc_boot_mem  # noqa: SLF001

    def init_hw(self) -> None:
        device = self.nvdev.pci_dev
        device.stage = NvBootStage.WAITING_FOR_FIRMWARE
        device.interrupt.route()  # the firmware's replies are read through the card's interrupt
        self.stat_q = _ip.NVRpcQueue(self, self.stat_q_view, self.cmd_q_view)
        self.cmd_q.rx_view = self.stat_q_view.view(self.stat_q.tx.rxHdrOff, fmt="I")
        self.stat_q.wait_resp(_nv.NV_VGPU_MSG_EVENT_GSP_INIT_DONE)
        device.stage = NvBootStage.FIRMWARE_READY


class _DockFLCN(_ip.NV_FLCN):
    streamed = False

    def init_sw(self) -> None:
        self.nvdev.pci_dev.stage = NvBootStage.DOCK_LAYOUT
        super().init_sw()

    def init_hw(self) -> bool:
        device = self.nvdev.pci_dev
        check_dock_layout(device.session, device.interrupt, device.memory)
        device.stage = NvBootStage.FIRST_LOADER
        return bool(super().init_hw())

    def start_cpu(self, base: int) -> None:
        # Only the booter's first start streams: the firmware's CPU sequencer starts SEC2 again.
        if base != self.sec2 or self.streamed:
            super().start_cpu(base)
            return
        self.streamed = True
        start, device = super().start_cpu, self.nvdev.pci_dev
        gsp = self.nvdev.gsp
        _stream_image(device, gsp.layout, bytes(gsp.gsp_image), lambda: start(base))
        device.stage = NvBootStage.SECOND_LOADER
        # SEC2 as the last slot left it, for the error if the booter then fails (the recorded
        # boot read both here; its replay serves them in that order).
        mailbox, cpuctl = (self.nvdev.rreg(base + r) for r in (FALCON_MAILBOX0, FALCON_CPUCTL))
        device.notes.append(
            f"right after the image stream SEC2's mailbox read 0x{mailbox:08X} and its "
            f"processor control 0x{cpuctl:08X}"
        )


class _DockNVDev(_nvdev.NVDev):
    def _early_ip_init(self) -> None:
        """TinyGrad's, with the dock's boot classes, and without its WPR2 check.

        It mirrors ``NVDev._early_ip_init`` in the copy (``runtime/support/nv/nvdev.py``, lines
        95 to 116): compare the two when the copy moves to another TinyGrad commit.
        ``boot_nv_tinygrad`` refused a card a loader has run on before writing anything; TinyGrad
        would write to it first (bus mastering off) and read WPR2 a second time.
        """
        for name, arch in (("nv_ref", ""), ("dev_fb", "tu102"), ("dev_gc6_island", "ga102")):
            self.include(name, arch)
        command = self.pci_dev.read_config(PCI_COMMAND, 2)
        self.pci_dev.write_config_flush(PCI_COMMAND, command | PCI_COMMAND_MASTER, 2)
        self.chip_id = self.reg("NV_PMC_BOOT_0").read()
        self.chip_details = self.reg("NV_PMC_BOOT_42").read_bitfields()
        # What TinyGrad derives for an Ada card, the one family refuse_unbootable lets through:
        # the chip named by its implementation, the ad102 loaders, the older page tables, no FSP.
        self.chip_name = f"AD1{self.chip_details['implementation']:02d}"
        self.fw_name, self.mmu_ver, self.fmc_boot = "ad102", 2, False
        self.flcn, self.gsp = _DockFLCN(self), _DockGSP(self)
        self.flcn.wait_for_reset()


def _stream_image(
    device: _DockDevice, layout: NvDockLayout, image: bytes, start: Callable[[], None]
) -> None:
    """Start the booter and feed it the image through the ring, one 16 KB slot at a time."""
    device.stage = NvBootStage.STREAMING_IMAGE
    session = device.session
    stream = ImageStream(
        image=image,
        slots=image_slots(len(image)),
        ring_first_slot=layout.ring_first_slot,
        ring_slots=layout.ring_slots,
    )
    pacer = GatePacer(
        lambda: booter_position(session, device.endpoint, device.aer),
        session.pcie_settle,
        first_wait_s=FIRST_GATE_WAIT_S,
        wait_s=GATE_WAIT_S,
    )
    device.memory.freeze()  # from now on the card owns the status queue

    def arm(slot: int) -> None:
        session.sram_arm(stream.ring_slot(slot), 1)

    def send(slot: int) -> None:
        session.sram_fill(stream.slot_data(slot))
        pacer.released()  # a card held at the gate owes the answer to the look that found it

    def wait_for_gate(gate: int) -> None:
        pacer.wait(stream.gate_bus(gate))

    try:
        stream_through_ring(
            stream.slots,
            stream.ring_slots,
            arm=arm,
            send=send,
            wait_for_gate=wait_for_gate,
            start=start,
        )
    finally:
        release_dock(session)  # a stream that stopped leaves slots armed: fill them, settle


def boot_nv_tinygrad(session: NvBootSession, endpoint: NvCardEndpoint) -> NvTgCard:
    """Boot the card's firmware to "init done" with TinyGrad's driver and the dock's layout.

    A card that is not an Ada card, or that a loader has run on since its last reset
    (``NvCardNeedsResetError``), is refused before anything is written to it. Any other failure
    raises ``NvBootError`` naming the stage it stopped in; the card is then left as it is, with
    the dock's slots released: reset it before booting again.
    """
    stage = NvBootStage.CARD_SETUP
    card = NvCard(session, endpoint, NvDeadline(DEFAULT_DEADLINE_S, stage))
    refuse_unbootable(card)
    interrupt = DockInterrupt(card, stage)
    aer = card.find_extended_capability(EXT_CAP_ID_AER)
    CompletionTimeout(card, stage).switch_off(stage)
    device = _DockDevice(session, endpoint, interrupt, aer)
    device.memory.write(0, bytes(DOCK_BYTES))  # nothing an earlier boot left may pass for a reply
    card.write(NV_PFB_NISO_FLUSH_SYSMEM_ADDR, dock_bus(FLUSH_PAGE) >> 8)
    card.write(NV_PFB_NISO_FLUSH_SYSMEM_ADDR_HI, dock_bus(FLUSH_PAGE) >> 40)
    try:
        nvdev = _DockNVDev(device)
    except NvBootError:
        raise
    except Exception as error:
        failure = NvBootError(device.stage, f"{type(error).__name__}: {error}")
        for note in device.notes:
            failure.add_note(note)
        raise failure from error
    nvdev.gsp.stat_q.read_resp = functools.partial(status_messages, nvdev.gsp, device.read_dock)
    return NvTgCard(nvdev=nvdev, session=session, endpoint=endpoint, read_dock=device.read_dock)
