"""The NVIDIA boot's sequencing against a model card: stages, deadline, retry and refusals.

The model (``tests/fakes/nv_card.py``) checks orchestration only; the recorded boot of the
real card is replayed in ``test_nv_boot_replay.py``.
"""

import functools
import hashlib
from collections.abc import Callable
from typing import cast

import pytest

from chestnut_pci.errors import ChestnutError
from chestnut_pci.pci import PciBdf
from chestnut_runtime import nv_card as nv
from chestnut_runtime import nv_card_reset
from chestnut_runtime.nv_boot import boot_nv_gsp
from chestnut_runtime.nv_boot_plan import compose_nv_boot
from chestnut_runtime.nv_boot_report import NvBootProgress
from chestnut_runtime.nv_card import (
    NvBootError,
    NvBootRefusedError,
    NvBootSession,
    NvBootStage,
    NvBootTimeoutError,
    NvCloseInterruptedError,
    NvDockUnresponsiveError,
    NvGspRequestError,
)
from chestnut_runtime.nv_dock_layout import DOCK_BYTES, SLOT
from chestnut_runtime.nv_firmware import (
    NvFirmwareSet,
    parse_nv_booter_load,
    parse_nv_bootloader,
    parse_nv_gsp_firmware,
)
from chestnut_runtime.nv_gsp import NvGsp
from chestnut_runtime.nv_gsp_rpc import (
    INIT_USER_SHARED_DATA,
    NV01_DEVICE_0,
    NV01_ROOT,
    NV20_SUBDEVICE_0,
    PRIV_ROOT_CLIENT,
    USER_SHARED_DATA_SET_DATA_POLL,
    device_alloc_params,
    init_user_shared_data_params,
    root_alloc_params,
    set_data_poll_params,
    subdevice_alloc_params,
    telemetry_requests,
)
from chestnut_runtime.nv_gsp_structs import NvCardFacts
from tests.fakes.nv_card import BAR0, BAR1, BAR3, SCRATCH, VRAM_MB, FakeClock, FakeNvCard
from tests.unit.runtime.nv_samples import booter_blob, bootloader_blob, elf_blob, vbios_rom

IMAGE = bytes((i * 13) & 0xFF for i in range(25 * SLOT + 100))
ROM = vbios_rom()
FIRMWARE = NvFirmwareSet(
    booter=parse_nv_booter_load(booter_blob()),
    bootloader=parse_nv_bootloader(bootloader_blob()),
    gsp=parse_nv_gsp_firmware(elf_blob({".fwimage": IMAGE, ".fwsignature_ad10x": b"\x5c" * 64})),
)
FACTS = NvCardFacts(VRAM_MB << 20, BAR0, BAR1, BAR3, 0x268410DE, 0x51071028, 0xA1)
PLAN = compose_nv_boot(FIRMWARE, ROM.ljust(0x100000, b"\x00"), FACTS)


make_card = functools.partial(FakeNvCard, ROM, PLAN.stream.slots)


def boot(
    card: FakeNvCard, clock: FakeClock, seen: list[NvBootProgress] | None = None, **options: float
) -> NvGsp:
    def reopen() -> FakeNvCard:
        card.reopened += 1
        return card

    return boot_nv_gsp(
        card,
        card,
        reopen=reopen,
        firmware=FIRMWARE,
        progress=None if seen is None else seen.append,
        clock=clock,
        sleep=clock.sleep,
        **options,
    )


def telemetry(gsp: NvGsp) -> int:
    gsp.rm_alloc(parent=0, class_id=NV01_ROOT, params=root_alloc_params())
    device = gsp.rm_alloc(
        parent=PRIV_ROOT_CLIENT,
        class_id=NV01_DEVICE_0,
        params=device_alloc_params(client_share=PRIV_ROOT_CLIENT),
    )
    subdevice = gsp.rm_alloc(
        parent=device, class_id=NV20_SUBDEVICE_0, params=subdevice_alloc_params()
    )
    gsp.rm_control(
        handle=subdevice,
        command=INIT_USER_SHARED_DATA,
        params=init_user_shared_data_params(PLAN.telemetry_page_bus),
    )
    gsp.rm_control(
        handle=subdevice, command=USER_SHARED_DATA_SET_DATA_POLL, params=set_data_poll_params()
    )
    return subdevice


def put_back_before_reset(card: FakeNvCard) -> bool:
    """Whether the timeout switch and the interrupt were both off when the card was last reset."""
    control_2, msi = card.at_reset[-1]
    return not control_2 & nv.COMPLETION_TIMEOUT_DISABLE and not msi & 1


def test_the_card_boots_streams_its_image_and_answers_the_telemetry_requests() -> None:
    card, clock, seen = make_card(), FakeClock(), []
    gsp = boot(card, clock, seen)
    subdevice = telemetry(gsp)
    wanted = telemetry_requests(PLAN.telemetry_page_bus)
    assert subdevice == wanted.subdevice
    assert card.requests == [(int(f), p) for f, p in wanted.payloads]
    report = gsp.stream_report
    assert (report.slots, report.sent) == (PLAN.stream.slots, PLAN.stream.slots)
    assert report.gates == report.gates_silent > 0
    padded = b"".join(PLAN.stream.slot_data(i) for i in range(PLAN.stream.slots))
    assert card.image.hexdigest() == hashlib.sha256(padded).hexdigest()
    assert card.regs[SCRATCH] == 0x35  # the sequencer's write, then its modify
    stages = [p.stage for p in seen]
    order = [
        NvBootStage.CARD_SETUP,
        NvBootStage.DOCK_LAYOUT,
        NvBootStage.FIRST_LOADER,
        NvBootStage.SECOND_LOADER,
        NvBootStage.STREAMING_IMAGE,
        NvBootStage.WAITING_FOR_FIRMWARE,
        NvBootStage.FIRMWARE_READY,
    ]
    assert [s for i, s in enumerate(stages) if i == 0 or stages[i - 1] != s] == order
    streaming = [p for p in seen if p.stage == NvBootStage.STREAMING_IMAGE]
    assert streaming[-1].text == "streaming image 100 %"
    assert card.settings() == (nv.COMPLETION_TIMEOUT_DISABLE, 0x81)
    gsp.close()
    assert put_back_before_reset(card)
    assert card.resets == 1
    assert card.written[-1] == (nv.INTR_LEAF_ENABLE_CLEAR, 2)
    gsp.close()  # once closed, closing again does nothing
    assert card.resets == 1
    with pytest.raises(NvBootError, match="closed"):
        gsp.rm_alloc(parent=0, class_id=NV01_ROOT, params=root_alloc_params())


@pytest.mark.parametrize(
    ("boot42", "pci_ids", "said"),
    [
        (0x172A1000, 0x220410DE, r"an Ampere card \(RTX 30 series\) needs NVIDIA's ga102 loaders"),
        (0x1B2A1000, 0x2B8510DE, r"a Blackwell card \(RTX 50 series\) boots through FSP"),
        (0x162A1000, 0x1E0710DE, "the card is not an Ampere, Ada or Blackwell chip"),
    ],
    ids=["an RTX 3090", "an RTX 5090", "an RTX 2080 Ti"],
)
def test_a_card_this_boot_cannot_start_is_told_why_before_anything_is_written(
    boot42: int, pci_ids: int, said: str
) -> None:
    card = make_card(boot42=boot42, pci_ids=pci_ids)
    with pytest.raises(NvBootRefusedError, match=said) as refused:
        boot(card, FakeClock())
    assert f"PCI IDs 0x{pci_ids:08X}" in str(refused.value)
    assert refused.value.stage == NvBootStage.CARD_SETUP
    assert card.written == []
    assert card.resets == 0
    assert card.settings() == (0, 0x80)


def test_another_ada_card_boots_as_the_rtx_4090_does() -> None:
    # An RTX 4080 by its chip register (AD103) and PCI ID: the same loaders and signature.
    card = make_card(boot42=0x193A1000, pci_ids=0x270410DE)
    gsp = boot(card, FakeClock())
    assert telemetry(gsp) == telemetry_requests(PLAN.telemetry_page_bus).subdevice
    assert gsp.stream_report.sent == PLAN.stream.slots


def test_a_card_without_the_completion_timeout_switch_is_refused() -> None:
    card = make_card(timeout_off_supported=False)
    with pytest.raises(NvBootRefusedError, match="completion timeout"):
        boot(card, FakeClock())
    assert card.written == []


def test_a_card_that_already_ran_a_loader_is_reset_before_it_is_booted() -> None:
    card = make_card(wpr2_at_start=0x05FF2E00)
    gsp = boot(card, FakeClock())
    assert card.writes_at_reset == [0]  # refused, reset, and only then booted
    assert card.reopened == 1
    assert card.boots == 1
    gsp.close()


def test_a_failed_boot_is_reset_and_tried_once_more() -> None:
    card = make_card(booter_failures=1)
    gsp = boot(card, FakeClock())
    assert (card.boots, card.resets) == (2, 1)
    telemetry(gsp)
    gsp.close()
    assert card.resets == 2


def test_two_failed_boots_end_in_an_error_naming_the_stage_and_the_card_reset() -> None:
    card = make_card(booter_failures=2)
    with pytest.raises(NvBootError, match="mailbox 0x00000BAD") as failed:
        boot(card, FakeClock())
    assert failed.value.stage == NvBootStage.SECOND_LOADER
    assert any("first attempt" in note for note in failed.value.__notes__)
    assert (card.boots, card.resets) == (2, 2)
    assert put_back_before_reset(card)


def test_a_stage_that_never_completes_fails_at_the_deadline_naming_it() -> None:
    card, clock = make_card(fwsec_halts=False), FakeClock()
    with pytest.raises(NvBootTimeoutError, match="first loader") as timed_out:
        boot(card, clock, deadline_s=3.0)
    assert timed_out.value.stage == NvBootStage.FIRST_LOADER
    assert "gave up after 3 s" in str(timed_out.value)
    assert card.resets == 2
    assert put_back_before_reset(card)


def test_the_deadline_covers_the_whole_attempt_from_its_start() -> None:
    card, clock = make_card(firmware_starts=False), FakeClock()
    with pytest.raises(NvBootTimeoutError) as timed_out:
        boot(card, clock)
    assert timed_out.value.stage == NvBootStage.WAITING_FOR_FIRMWARE
    assert "gave up after 15 s" in str(timed_out.value)
    assert 30.0 < clock.now < 34.0  # two attempts of 15 s, plus the two resets' waits


def test_a_reply_that_never_comes_times_out_and_close_still_puts_the_card_back() -> None:
    card, clock = make_card(answer_requests=False), FakeClock()
    gsp = boot(card, clock, reply_timeout_s=2.0)
    with pytest.raises(NvBootTimeoutError, match="GSP_RM_ALLOC") as timed_out:
        gsp.rm_alloc(parent=0, class_id=NV01_ROOT, params=root_alloc_params())
    assert timed_out.value.stage == NvBootStage.REQUEST
    gsp.close()
    assert put_back_before_reset(card)
    assert card.resets == 1


def test_a_request_the_firmware_refuses_raises_with_its_status() -> None:
    card = make_card(request_status=0x1F)
    gsp = boot(card, FakeClock())
    with pytest.raises(NvGspRequestError, match="0x0000001F"):
        gsp.rm_alloc(parent=0, class_id=NV01_ROOT, params=root_alloc_params())
    gsp.close()


def test_the_dock_memory_is_read_released_by_the_card_interrupt() -> None:
    card = make_card()
    gsp = boot(card, FakeClock())
    card.dock[0x7F000:0x7F004] = b"\x01\x02\x03\x04"
    assert gsp.read_dock_memory()[0x7F000:0x7F004] == b"\x01\x02\x03\x04"
    gsp.close()


def test_a_dock_layout_read_back_with_one_byte_changed_stops_the_boot_and_resets_the_card(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every attempt fails at the dock layout, sends no image and resets the card.

    Replaced: the card's ``sram_read_released_by``, wrapped to flip one byte of the dock's
    memory before each read of the whole dock (the layout's read-back); the rest is real.
    """
    card, seen = FakeNvCard(ROM, PLAN.stream.slots), []
    flipped_at = 0x2_3456
    read = card.sram_read_released_by

    def corrupting(size: int, release: Callable[[], None], *, timeout_ms: int) -> bytes:
        if size == DOCK_BYTES:
            card.dock[flipped_at] ^= 0x40
        return read(size, release, timeout_ms=timeout_ms)

    monkeypatch.setattr(card, "sram_read_released_by", corrupting)
    with pytest.raises(NvBootError, match=f"first at 0x{flipped_at:05X}$") as failed:
        boot(card, FakeClock(), seen)
    assert failed.value.stage == NvBootStage.DOCK_LAYOUT
    assert "differs from what was written" in failed.value.detail
    assert NvBootStage.FIRST_LOADER not in {p.stage for p in seen}
    assert card.image.hexdigest() == hashlib.sha256().hexdigest()  # no image streamed
    assert card.boots == 0
    assert card.resets == 2  # each attempt's card reset on the way out
    assert put_back_before_reset(card)
    assert not card.bus_held_in_reset


def test_a_dock_that_stops_answering_is_left_alone_and_named_for_a_power_cycle() -> None:
    card = make_card(wedge_at_settle=True)
    with pytest.raises(NvDockUnresponsiveError, match="power-cycle the dock") as failed:
        boot(card, FakeClock())
    assert isinstance(failed.value.__cause__, NvBootError)
    assert failed.value.__cause__.stage == NvBootStage.STREAMING_IMAGE
    assert (card.boots, card.resets) == (1, 0)  # no reset sent into a dead dock, no retry
    assert card.requests_while_wedged <= 2  # at most the filler and one look at the root bridge


def test_registers_are_reached_only_on_the_control_pipe() -> None:
    card = make_card()
    gsp = boot(card, FakeClock())
    telemetry(gsp)
    gsp.close()
    assert card.bulk_memory_accesses == [("read", 0x300000, 0x100000)] + [
        ("write", offset, len(data)) for offset, data in PLAN.card_writes()
    ]


def test_a_clean_stream_reports_no_logged_error() -> None:
    gsp = boot(make_card(), FakeClock())
    assert gsp.stream_report.first_logged_error is None
    gsp.close()


def test_an_error_status_the_card_owed_at_a_gate_is_reported() -> None:
    gsp = boot(make_card(aer_status=0x4000), FakeClock())
    assert gsp.stream_report.first_logged_error == 0x4000
    gsp.close()


def test_a_register_owed_at_a_gate_is_not_reported_as_a_logged_error() -> None:
    # The card answered the error-status read and fell silent on a reader register: the reply
    # collected after the gate is that register's contents, not an error status.
    card = make_card(aer_answers_while_held=True)
    gsp = boot(card, FakeClock())
    report = gsp.stream_report
    assert report.gates == report.gates_silent > 0
    assert report.first_logged_error is None
    gsp.close()


def test_a_dock_read_left_armed_in_the_first_attempt_is_not_retried_and_not_reset() -> None:
    # The dock may still hold the read: a reset and a second attempt would only fail at the
    # ROM read, so nothing more is sent and the dock is named for a power-cycle.
    card = make_card(releases_stop=True)
    with pytest.raises(NvDockUnresponsiveError, match="power-cycle the dock") as failed:
        boot(card, FakeClock())
    assert "still armed" in str(failed.value)
    assert (card.resets, card.reopened) == (0, 0)
    assert card.read_armed > 0


def test_a_dock_read_left_armed_after_the_boot_stops_close_before_the_reset() -> None:
    card = make_card()
    gsp = boot(card, FakeClock())
    card.releases_stop = True
    with pytest.raises(ChestnutError, match="not released"):
        gsp.read_dock_memory()
    with pytest.raises(NvDockUnresponsiveError, match="power-cycle the dock"):
        gsp.close()
    assert card.resets == 0


def interrupt_once(original: Callable[..., None]) -> Callable[..., None]:
    """Wrap a close step so that its first call is a Ctrl-C (and does nothing)."""
    calls: list[int] = []

    def step(*args: object, **kwargs: object) -> None:
        calls.append(1)
        if len(calls) == 1:
            raise KeyboardInterrupt
        original(*args, **kwargs)

    return step


_CLOSE_STEPS = {
    "releasing the dock": (nv_card_reset, "release_dock"),
    "the interrupt off": (nv.DockInterrupt, "off"),
    "the completion timeout back": (nv.CompletionTimeout, "restore"),
}


@pytest.mark.parametrize("step", _CLOSE_STEPS)
def test_ctrl_c_in_a_close_step_still_runs_the_rest_and_resets_the_card(
    monkeypatch: pytest.MonkeyPatch, step: str
) -> None:
    card = make_card()
    gsp = boot(card, FakeClock())
    owner, name = _CLOSE_STEPS[step]
    monkeypatch.setattr(owner, name, interrupt_once(getattr(owner, name)))

    with pytest.raises(NvCloseInterruptedError, match=r"the card at 0000:02:00\.0 was reset"):
        gsp.close()

    assert card.resets == 1  # the reset ran to its end: the card runs no firmware


def test_a_reset_a_ctrl_c_stopped_is_done_again_and_the_interruption_reported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    card = make_card()
    gsp = boot(card, FakeClock())
    monkeypatch.setattr(
        nv_card_reset, "secondary_bus_reset", interrupt_once(nv_card_reset.secondary_bus_reset)
    )

    with pytest.raises(NvCloseInterruptedError) as interrupted:
        gsp.close()

    assert isinstance(interrupted.value.__cause__, KeyboardInterrupt)
    assert card.resets == 1
    assert not card.bus_held_in_reset


def test_a_reset_stopped_every_time_it_is_tried_asks_for_a_power_cycle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    card = make_card()
    gsp = boot(card, FakeClock())

    def never(*_args: object, **_kwargs: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(nv_card_reset, "secondary_bus_reset", never)

    with pytest.raises(NvBootError, match="was not reset") as failed:
        gsp.close()

    assert not isinstance(failed.value, NvCloseInterruptedError)
    assert "Power-cycle the dock" in str(failed.value)
    assert "Run the tool again" not in str(failed.value)
    assert card.settings() == (0, 0x80)  # every step before the reset was still done


def test_a_second_ctrl_c_during_the_reset_after_one_in_the_boot_is_never_a_clean_exit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    card = make_card()
    monkeypatch.setattr(
        nv_card_reset, "secondary_bus_reset", interrupt_once(nv_card_reset.secondary_bus_reset)
    )

    def stop(progress: NvBootProgress) -> None:
        if progress.stage == NvBootStage.STREAMING_IMAGE and (progress.fraction or 0) > 0:
            raise KeyboardInterrupt

    with pytest.raises(NvCloseInterruptedError, match="was reset") as failed:
        boot_nv_gsp(
            card, card, reopen=lambda: card, firmware=FIRMWARE, progress=stop,
            clock=FakeClock(), sleep=lambda _s: None,
        )  # fmt: skip

    assert isinstance(failed.value.__cause__, KeyboardInterrupt)
    assert card.resets == 1  # done again after the second Ctrl-C
    assert not card.bus_held_in_reset


def test_a_ctrl_c_in_the_boot_resets_the_card_and_stays_a_ctrl_c() -> None:
    card = make_card()

    def stop(progress: NvBootProgress) -> None:
        if progress.stage == NvBootStage.STREAMING_IMAGE and (progress.fraction or 0) > 0:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        boot_nv_gsp(
            card, card, reopen=lambda: card, firmware=FIRMWARE, progress=stop,
            clock=FakeClock(), sleep=lambda _s: None,
        )  # fmt: skip
    assert card.resets == 1


class _Interrupts:
    """A Ctrl-C after chosen calls of the close: every session call and every sleep counts."""

    def __init__(self, card: FakeNvCard, clock: FakeClock, at: tuple[int, ...]) -> None:
        self.at, self.count, self.armed = set(at), 0, False
        for name in (
            "pci_config_read",
            "pci_config_write",
            "pcie_peek_u32",
            "pcie_poke_u32",
            "pcie_settle",
            "sram_fill",
        ):
            setattr(card, name, self._after(getattr(card, name)))
        sleep = clock.sleep

        def interrupted_sleep(seconds: float) -> None:
            self._event()  # a Ctrl-C ends a sleep early
            sleep(seconds)

        setattr(clock, "sleep", interrupted_sleep)  # noqa: B010 - replaces a method on one clock

    def _event(self) -> None:
        if not self.armed:
            return
        index, self.count = self.count, self.count + 1
        if index in self.at:
            raise KeyboardInterrupt

    def _after(self, call: Callable[..., object]) -> Callable[..., object]:
        def wrapped(*args: object, **kwargs: object) -> object:
            result = call(*args, **kwargs)
            self._event()  # the request went out; the Ctrl-C lands as it returns
            return result

        return wrapped


def _close_with_interrupts(at: tuple[int, ...]) -> tuple[FakeNvCard, BaseException | None, int]:
    card = FakeNvCard(ROM, PLAN.stream.slots)
    clock = FakeClock()
    interrupts = _Interrupts(card, clock, at)
    gsp = boot(card, clock)
    interrupts.armed = True
    raised: BaseException | None = None
    try:
        gsp.close()
    except BaseException as error:  # noqa: BLE001 - every outcome is checked below
        raised = error
    interrupts.armed = False
    return card, raised, interrupts.count


def _reset_and_answering(card: FakeNvCard) -> bool:
    vendor = card.pci_config_read(card.bdf.bus, card.bdf.device, card.bdf.function, 0, 2)
    return not card.bus_held_in_reset and card.resets >= 1 and vendor == 0x10DE


def test_one_ctrl_c_anywhere_in_the_close_still_ends_with_the_card_reset_and_answering() -> None:
    _card, raised, calls = _close_with_interrupts(())
    assert raised is None
    for at in range(calls):
        card, raised, _calls = _close_with_interrupts((at,))
        assert _reset_and_answering(card), at
        assert raised is not None, at  # the interruption is still reported


def test_two_ctrl_c_anywhere_in_the_close_still_end_with_the_card_reset_and_answering() -> None:
    _card, _raised, calls = _close_with_interrupts(())
    for first in range(calls):
        for second in range(first + 1, calls + 8):
            card, raised, _calls = _close_with_interrupts((first, second))
            assert _reset_and_answering(card), (first, second)
            assert raised is not None, (first, second)


def test_a_ctrl_c_between_setting_and_clearing_the_reset_bit_still_clears_it() -> None:
    card = make_card()
    endpoint = card
    sleeps: list[float] = []

    def interrupted(seconds: float) -> None:
        sleeps.append(seconds)
        if len(sleeps) == 1:  # the 0.2 s with the bus held in reset
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        nv_card_reset.secondary_bus_reset(card, endpoint, sleep=interrupted, clock=FakeClock())

    assert card.resets == 1
    assert not card.bus_held_in_reset


@pytest.mark.parametrize("answer", ["0xFFFF", "an error"])
def test_a_card_that_never_answers_after_its_reset_fails_once_the_deadline_passes(
    answer: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The reset raises at its deadline, by the clock, naming the vendor ID it last read.

    Replaced: the clock and the sleep (fakes); for "an error" also the card's
    ``pci_config_read``, to raise for the card's own configuration space (bridges answer).
    """
    card, clock = FakeNvCard(ROM, PLAN.stream.slots), FakeClock()
    if answer == "0xFFFF":
        card.pci_ids = 0xFFFFFFFF  # what the card says once it is powered on again
    else:
        read = card.pci_config_read

        def failing(bus: int, device: int, function: int, offset: int, size: int = 4) -> int:
            if PciBdf(bus, device, function) == card.bdf:
                msg = "the card did not answer a configuration read"
                raise ChestnutError(msg)
            return read(bus, device, function, offset, size)

        monkeypatch.setattr(card, "pci_config_read", failing)
    with pytest.raises(NvBootError, match=r"did not answer within 5 s \(vendor 0xFFFF\)") as late:
        nv_card_reset.secondary_bus_reset(card, card, sleep=clock.sleep, clock=clock)
    assert late.value.stage == NvBootStage.RESET
    # 0.7 s of settling, then 5 s: raised at the first look past the deadline, not before.
    assert 5.7 < clock.now < 5.7 + 0.06
    assert card.resets == 1
    assert not card.bus_held_in_reset


class _Untouchable:
    """A session that fails on any use: a request sent to it is a test failure."""

    def __getattr__(self, name: str) -> object:
        pytest.fail(f"the session was used: {name}")


def test_a_card_with_no_bridge_above_it_is_refused_before_anything_is_sent() -> None:
    card, clock = make_card(bridge_bdfs=()), FakeClock()
    with pytest.raises(NvBootError, match="no bridge above the card") as refused:
        nv_card_reset.secondary_bus_reset(
            cast("NvBootSession", _Untouchable()), card, sleep=clock.sleep, clock=clock
        )
    assert refused.value.stage == NvBootStage.RESET
