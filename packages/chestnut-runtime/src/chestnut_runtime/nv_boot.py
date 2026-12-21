"""Boot an RTX 4090's GSP firmware over the dock, and talk to it once it runs.

``boot_nv_gsp`` takes an open session and the card's endpoint and returns ``NvGsp``, a handle
to the running firmware. One attempt runs these stages, each reported through ``progress``:

1. **card setup**: refuse anything but an Ada card, or a card a loader has already run on (it
   must be reset first); read the ROM and compose the boot (``nv_boot_plan``); switch the
   card's completion timeout off, point its flush register at the dock, let it master the bus.
2. **dock layout**: stage the two loaders in card memory, write the 512 KB dock image, and
   read it back through the card's interrupt to check it arrived whole.
3. **first loader**: FWSEC on the GSP falcon sets up the protected region.
4. **second loader**: the booter on SEC2, handed the boot metadata.
5. **streaming image**: the 64 MB image through the ring while the booter reads it, paced by
   the card's silence (``chestnut_pci.sram_ring``): no other request while a reply is owed.
6. **waiting for firmware**: route the card's interrupt to the dock's trigger address, run
   the CPU sequencer the firmware asks for, and wait for "init done".

The whole attempt has a deadline (15 s by default). A failed attempt puts the card's settings
back, resets it through its bridge, opens it again and tries once more; a second failure is
raised. ``NvGsp.close`` puts the settings back and resets the card, so it is never left
running firmware.

The order of every write follows the project's proof of concept, which drove TinyGrad's
NVIDIA driver (MIT) as an external oracle; ``tests/unit/runtime/test_nv_boot_replay.py``
checks it against a recorded boot of the real card. No TinyGrad code is imported or copied.
"""

import time
from collections.abc import Callable

from chestnut_pci.errors import ChestnutError
from chestnut_pci.sram_ring import GatePacer, GateSighting, ReaderPosition, stream_through_ring
from chestnut_runtime.nv_boot_plan import NvBootPlan, compose_nv_boot
from chestnut_runtime.nv_boot_report import (
    PERCENT,
    NvBootProgress,
    NvStreamCount,
    NvStreamReport,
    ProgressCallback,
)
from chestnut_runtime.nv_boot_shared import (
    DEFAULT_DEADLINE_S,
    FIRST_GATE_WAIT_S,
    GATE_WAIT_S,
    NvCardNeedsResetError,
    booter_position,
    check_dock_layout,
    read_dock,
    refuse_unbootable,
)
from chestnut_runtime.nv_card import (
    BOOT_STAGE_3_HANDOFF,
    EXT_CAP_ID_AER,
    NV_PFB_NISO_FLUSH_SYSMEM_ADDR,
    NV_PFB_NISO_FLUSH_SYSMEM_ADDR_HI,
    NV_PFB_PRI_MMU_WPR2_ADDR_HI,
    NV_PGC6_AON_SECURE_SCRATCH_GROUP_05_0,
    NV_PGC6_AON_SECURE_SCRATCH_GROUP_05_PRIV_LEVEL_MASK,
    NV_PGC6_AON_SECURE_SCRATCH_GROUP_42,
    NV_PGC6_BSI_SECURE_SCRATCH_14,
    NV_PGSP_QUEUE_HEAD_0,
    PCI_COMMAND,
    PCI_COMMAND_MASTER,
    VBIOS_ROM_BAR0_OFFSET,
    CompletionTimeout,
    DockInterrupt,
    NvBootError,
    NvBootRefusedError,
    NvBootSession,
    NvBootStage,
    NvCard,
    NvCardEndpoint,
    NvDeadline,
    NvDockUnresponsiveError,
)
from chestnut_runtime.nv_card_reset import put_back_error, put_card_back
from chestnut_runtime.nv_dock_layout import SLOT, NvDockMemory
from chestnut_runtime.nv_falcon import (
    FALCON_CPUCTL,
    FALCON_MAILBOX0,
    FALCON_OS,
    GSP_FALCON,
    NV_PGSP_FALCON_ENGINE,
    NV_PSEC_FALCON_ENGINE,
    RISCV_CPUCTL,
    RISCV_CPUCTL_ACTIVE_STAT,
    SEC2_FALCON,
    NvFalcon,
)
from chestnut_runtime.nv_firmware import NvFirmwareSet, load_nv_firmware
from chestnut_runtime.nv_gsp import DEFAULT_REPLY_TIMEOUT_S, NvGsp, NvGspChannel
from chestnut_runtime.nv_gsp_rpc import GspFunction
from chestnut_runtime.nv_gsp_sequencer import (
    CoreReset,
    CoreResume,
    CoreStart,
    CoreWaitForHalt,
    CpuSequence,
    Delay,
    RegModify,
    RegPoll,
    RegSave,
    RegWrite,
)
from chestnut_runtime.nv_gsp_structs import NvCardFacts
from chestnut_runtime.nv_vbios import VBIOS_BYTES

_MB_SHIFT = 20
_GFW_BOOT_DONE = 0xFF  # the card's own boot progress, once its ROM code has finished


class NvBootAttempt:
    """One boot attempt, and the card state it must put back."""

    def __init__(  # noqa: PLR0913 - the boot's collaborators, all keyword-only past two
        self,
        session: NvBootSession,
        endpoint: NvCardEndpoint,
        *,
        firmware: NvFirmwareSet,
        progress: ProgressCallback,
        deadline_s: float,
        attempt: int,
        clock: Callable[[], float],
        sleep: Callable[[float], None],
    ) -> None:
        self.session, self.endpoint = session, endpoint
        self.firmware, self.progress, self.attempt = firmware, progress, attempt
        self.clock, self.sleep = clock, sleep
        self.deadline = NvDeadline(deadline_s, NvBootStage.CARD_SETUP, clock=clock)
        self.card = NvCard(session, endpoint, self.deadline, sleep=sleep)
        self.gsp = NvFalcon(self.card, GSP_FALCON, NV_PGSP_FALCON_ENGINE, "GSP")
        self.sec2 = NvFalcon(self.card, SEC2_FALCON, NV_PSEC_FALCON_ENGINE, "SEC2")
        self.timeout: CompletionTimeout | None = None
        self.interrupt: DockInterrupt | None = None
        self.memory: NvDockMemory | None = None
        self.plan: NvBootPlan | None = None
        self.aer = 0

    def stage(self, stage: NvBootStage, fraction: float | None = None) -> None:
        self.deadline.stage = stage
        self.progress(NvBootProgress(stage, fraction, self.attempt))

    def require_interrupt(self) -> DockInterrupt:
        if self.interrupt is None:
            msg = "the card's interrupt is not set up"
            raise NvBootError(self.deadline.stage, msg)
        return self.interrupt

    def require_memory(self) -> NvDockMemory:
        if self.memory is None:
            msg = "the dock's memory is not laid out"
            raise NvBootError(self.deadline.stage, msg)
        return self.memory

    # -- the stages ------------------------------------------------------------------------
    def run(self) -> tuple[NvGspChannel, NvStreamReport]:
        plan = self._card_setup()
        self._dock_layout(plan)
        self._first_loader(plan)
        report = self._second_loader(plan)
        self.stage(NvBootStage.WAITING_FOR_FIRMWARE)
        channel = NvGspChannel(self, plan)
        self.require_interrupt().route()
        channel.wait_until_set_up()
        channel.wait_for(GspFunction.GSP_INIT_DONE)
        self.stage(NvBootStage.FIRMWARE_READY)
        return channel, report

    def _card_setup(self) -> NvBootPlan:
        """Read and check everything first: nothing is written to a card that is refused."""
        stage = NvBootStage.CARD_SETUP
        self.stage(stage)
        card = self.card
        identity = refuse_unbootable(card)
        while not (
            card.read(NV_PGC6_AON_SECURE_SCRATCH_GROUP_05_PRIV_LEVEL_MASK) & 1
            and card.read(NV_PGC6_AON_SECURE_SCRATCH_GROUP_05_0) & _GFW_BOOT_DONE == _GFW_BOOT_DONE
        ):
            self.deadline.check("the card did not come out of its own reset")
        vram = card.read(NV_PGC6_AON_SECURE_SCRATCH_GROUP_42) << _MB_SHIFT
        rom = self.session.pcie_mem_read(card.bar0 + VBIOS_ROM_BAR0_OFFSET, VBIOS_BYTES)
        self.interrupt = DockInterrupt(card, stage)
        self.aer = card.find_extended_capability(EXT_CAP_ID_AER)
        self.timeout = CompletionTimeout(card, stage)
        facts = NvCardFacts(
            vram_bytes=vram,
            bar0_address=card.bar0,
            bar1_address=self.endpoint.bar(1).base,
            bar3_address=self.endpoint.bar(3).base,
            pci_ids=identity.pci_ids,
            pci_subsystem_ids=identity.pci_subsystem_ids,
            pci_revision=identity.pci_revision,
        )
        try:
            plan = compose_nv_boot(self.firmware, rom, facts)
        except ChestnutError as error:
            raise NvBootRefusedError(stage, f"the boot cannot be composed: {error}") from error
        self.timeout.switch_off(stage)
        card.write(NV_PFB_NISO_FLUSH_SYSMEM_ADDR, (plan.flush_page_bus >> 8) & 0xFFFFFFFF)
        card.write(NV_PFB_NISO_FLUSH_SYSMEM_ADDR_HI, plan.flush_page_bus >> 40)
        command = card.config_read(PCI_COMMAND, 2)
        card.config_write(PCI_COMMAND, command | PCI_COMMAND_MASTER, 2)
        card.config_read(PCI_COMMAND, 2)
        self.plan = plan
        return plan

    def _dock_layout(self, plan: NvBootPlan) -> None:
        stage = NvBootStage.DOCK_LAYOUT
        self.stage(stage)
        bar1 = self.endpoint.bar(1).base
        for offset, data in plan.card_writes():
            self.session.pcie_mem_write(bar1 + offset, data)
        self.memory = memory = NvDockMemory(self.session, self.pull)
        memory.write(0, plan.dock_image)
        for _ in range(plan.command_queue.next_sequence):  # one per request already queued
            self.card.write(NV_PGSP_QUEUE_HEAD_0, 0)
        check_dock_layout(self.session, self.require_interrupt(), memory)

    def pull(self, size: int) -> bytes:
        return read_dock(self.session, self.require_interrupt(), size)

    def _first_loader(self, plan: NvBootPlan) -> None:
        stage = NvBootStage.FIRST_LOADER
        self.stage(stage)
        gsp = self.gsp
        gsp.reset()
        gsp.load_hs(plan.fwsec.image_offset, plan.fwsec.load, mailbox=plan.fwsec.mailbox)
        gsp.start()
        gsp.wait_halted("FWSEC did not halt")
        if not self.card.read(NV_PFB_PRI_MMU_WPR2_ADDR_HI):
            msg = "FWSEC halted without setting up the protected region (WPR2 is 0)"
            raise NvBootError(stage, msg)
        gsp.reset(riscv=True)
        gsp.set_mailbox(plan.region_list_bus)

    def _second_loader(self, plan: NvBootPlan) -> NvStreamReport:
        self.stage(NvBootStage.SECOND_LOADER)
        sec2 = self.sec2
        sec2.reset()
        sec2.load_hs(plan.booter.image_offset, plan.booter.load, mailbox=plan.booter.mailbox)
        count = self._stream(plan)
        report = count.report(sec2.read(FALCON_MAILBOX0), sec2.read(FALCON_CPUCTL))
        self.deadline.stage = NvBootStage.SECOND_LOADER
        sec2.wait_halted("the booter did not halt after the image stream")
        mailbox = sec2.mailbox()
        if mailbox[0]:
            msg = f"the booter failed: mailbox 0x{mailbox[0]:08X} 0x{mailbox[1]:08X}"
            raise NvBootError(NvBootStage.SECOND_LOADER, msg)
        self.gsp.write(FALCON_OS, 0)
        active = self.gsp.read(RISCV_CPUCTL)
        if not active & RISCV_CPUCTL_ACTIVE_STAT:
            msg = f"the GSP core is not active after the booter (0x{active:08X})"
            raise NvBootError(NvBootStage.SECOND_LOADER, msg)
        return report

    def _stream(self, plan: NvBootPlan) -> NvStreamCount:
        stage = NvBootStage.STREAMING_IMAGE
        self.stage(stage, 0.0)
        session, stream = self.session, plan.stream
        count = NvStreamCount(stream.slots, self.clock)

        pacer = GatePacer(
            lambda: self._look(count),
            session.pcie_settle,
            first_wait_s=FIRST_GATE_WAIT_S,
            wait_s=GATE_WAIT_S,
            slot_size=SLOT,
            clock=self.clock,
        )
        self.require_memory().freeze()

        def arm(slot: int) -> None:
            session.sram_arm(stream.ring_slot(slot), 1)

        def send(slot: int) -> None:
            session.sram_fill(stream.slot_data(slot))
            count.sent += 1
            if pacer.pending:
                pacer.released()
                if count.owed_is_errors:
                    count.logged(pacer.owed_value)
            percent = count.sent * PERCENT // stream.slots
            if percent != count.percent:
                count.percent = percent
                self.progress(NvBootProgress(stage, percent / PERCENT, self.attempt))

        def wait_for_gate(gate: int) -> None:
            self.deadline.check(f"the booter was at image slot {gate} of {stream.slots}")
            count.gate(gate)
            if pacer.wait(stream.gate_bus(gate)) == GateSighting.SILENT:
                count.silent += 1
            else:
                count.seen += 1

        stream_through_ring(
            stream.slots,
            stream.ring_slots,
            arm=arm,
            send=send,
            wait_for_gate=wait_for_gate,
            start=self.sec2.start,
        )
        return count

    def _look(self, count: NvStreamCount) -> ReaderPosition | None:
        statuses: list[int] = []
        position = booter_position(self.session, self.endpoint, self.aer, statuses.append)
        count.owed_is_errors = bool(self.aer) and not statuses  # the status read was held
        for status in statuses:
            count.logged(status)
        return position

    def run_sequence(self, sequence: CpuSequence) -> None:
        """Perform the steps of a "run CPU sequencer" message, in order."""
        card = self.card
        for step in sequence.steps:
            match step:
                case RegWrite(address, value):
                    card.write(address, value)
                case RegModify(address, value, mask):
                    card.write(address, (card.read(address) & ~mask) | (value & mask))
                case RegPoll(address, mask, value, _timeout, _error):
                    card.poll(address, lambda v, m=mask, w=value: v & m == w, "a sequencer poll")
                case Delay(microseconds):
                    self.sleep(microseconds / 1e6)
                case RegSave(address, _index):
                    card.read(address)
                case CoreReset() | CoreStart() | CoreWaitForHalt() | CoreResume():
                    self._core_step(step)

    def _core_step(self, step: CoreReset | CoreStart | CoreWaitForHalt | CoreResume) -> None:
        gsp, sec2 = self.gsp, self.sec2
        match step:
            case CoreReset():
                gsp.reset()
                gsp.disable_context_requirement()
            case CoreStart():
                gsp.start()
            case CoreWaitForHalt():
                gsp.wait_halted("the sequencer's halt")
            case CoreResume():
                gsp.reset(riscv=True)
                gsp.set_mailbox(self.require_plan().region_list_bus)
                sec2.start()
                self.card.poll(
                    NV_PGC6_BSI_SECURE_SCRATCH_14,
                    lambda v: bool(v & BOOT_STAGE_3_HANDOFF),
                    "SEC2 did not hand the firmware over",
                )
                mailbox = sec2.read(FALCON_MAILBOX0)
                if mailbox:
                    msg = f"SEC2 failed to resume the firmware: mailbox 0x{mailbox:08X}"
                    raise NvBootError(self.deadline.stage, msg)

    def require_plan(self) -> NvBootPlan:
        if self.plan is None:
            msg = "the boot is not composed"
            raise NvBootError(self.deadline.stage, msg)
        return self.plan

    # -- putting the card back -------------------------------------------------------------
    def put_back(self) -> list[tuple[NvBootStage, BaseException]]:
        """Release the dock, put the card's settings back and reset it; return what failed."""
        return put_card_back(
            self.session,
            self.endpoint,
            [
                lambda: self.interrupt.off() if self.interrupt else None,
                lambda: self.timeout.restore() if self.timeout else None,
            ],
            sleep=self.sleep,
            clock=self.clock,
        )


def _attempt(boot: NvBootAttempt) -> tuple[NvGspChannel, NvStreamReport] | NvBootError:
    """Run one attempt; return its failure if a reset and another attempt may help."""
    try:
        return boot.run()
    except NvCardNeedsResetError as error:
        return error
    except NvBootRefusedError:
        raise  # nothing was written, and a reset would not change the answer
    except NvBootError as error:
        return error
    except ChestnutError as error:
        failure = NvBootError(boot.deadline.stage, f"{type(error).__name__}: {error}")
        failure.__cause__ = error
        return failure
    except BaseException as error:
        failures = boot.put_back()
        if failures:
            # The card may not be reset: that, not the interruption, is what the caller hears.
            raise put_back_error(failures) from error
        raise


def boot_nv_gsp(  # noqa: PLR0913 - the session, the card, and keyword-only options
    session: NvBootSession,
    endpoint: NvCardEndpoint,
    *,
    reopen: Callable[[], NvCardEndpoint],
    firmware: NvFirmwareSet | None = None,
    progress: ProgressCallback | None = None,
    deadline_s: float = DEFAULT_DEADLINE_S,
    reply_timeout_s: float = DEFAULT_REPLY_TIMEOUT_S,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> NvGsp:
    """Boot the card's firmware; after a failed attempt reset the card and try once more.

    ``reopen`` sets the card up again after a reset (its BARs are gone) and returns its
    endpoint. A card that cannot be booted as it is (another chip, a ROM that cannot be
    read) is refused before anything is written, without a reset.
    """
    firmware = load_nv_firmware() if firmware is None else firmware
    report_progress: ProgressCallback = progress if progress is not None else lambda _p: None
    first: NvBootError | None = None
    for attempt in (1, 2):
        boot = NvBootAttempt(
            session,
            endpoint,
            firmware=firmware,
            progress=report_progress,
            deadline_s=deadline_s,
            attempt=attempt,
            clock=clock,
            sleep=sleep,
        )
        outcome = _attempt(boot)
        if not isinstance(outcome, NvBootError):
            return NvGsp(boot, *outcome, reply_timeout_s)
        report_progress(NvBootProgress(NvBootStage.RESET, None, attempt))
        failures = boot.put_back()
        if first is not None:
            outcome.add_note(f"first attempt: {first}")
        if any(isinstance(e, NvDockUnresponsiveError) for _s, e in failures):
            dead = put_back_error(failures)
            raise dead from outcome
        if failures:
            outcome.add_note(str(put_back_error(failures)))
        if failures or first is not None:
            raise outcome
        first = outcome
        try:
            endpoint = reopen()
        except BaseException as error:
            error.add_note(f"opening the card again after a failed attempt: {first}")
            raise
    msg = "unreachable: the second attempt either returns or raises"
    raise AssertionError(msg)
