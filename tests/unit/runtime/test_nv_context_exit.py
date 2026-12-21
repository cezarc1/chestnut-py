"""``NvContext`` closes itself at interpreter exit: the card is reset after every boot.

A process that opens the RTX 4090 and ends without closing it (PyTorch's lazy first use, a
script that forgets) must still leave the card reset and the lock clean: on 2026-12-20 one did
not, and the next open was refused with the card booted. ``nv_context`` keeps every context it
opened in a weak set and closes, at exit, each one still open that this process opened: its
queued launches dropped (nobody can read their results), then ``close``.

On the small stand-in of ``test_nv_context`` (``Rig``: the real lock and ``release_dock``,
recorders for the rest), and once end to end in a child process, which exits with a context
open and is checked from outside.
"""

import os
import subprocess
import sys
import textwrap
import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from chestnut_runtime import nv_context
from chestnut_runtime.device_lock import LockState, inspect_device_lock
from tests.unit.runtime.test_nv_context import DEVICE, Rig

if TYPE_CHECKING:
    from chestnut_runtime.nv_boot_shared import NvCardNeedsResetError

_ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture(autouse=True)
def _no_context_left_listed() -> Any:  # noqa: ANN401 - a generator fixture
    """Leave the live set as found: a test that fails part-way must not touch the next one's."""
    before = set(nv_context._live)
    yield
    for context in set(nv_context._live) - before:
        nv_context._live.discard(context)


@pytest.fixture
def rig(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> Rig:  # noqa: ANN401
    return Rig(monkeypatch, tmp_path)


def _queue_two(context: nv_context.NvContext) -> None:
    for _ in range(2):
        context.enqueue("fill_affine", [0x1000, 1], grid=(1, 1, 1), block=(1, 1, 1))


def test_a_context_left_open_is_reset_at_exit_its_queue_dropped_and_the_lock_clean(
    rig: Rig,
) -> None:
    context = rig.open()
    _queue_two(context)
    rig.sent.clear()
    assert context in nv_context._live
    nv_context._close_live_contexts()
    assert rig.sent == ["reset", "session closed"]  # no flush: the two launches were dropped
    assert rig.lock_state() is LockState.FREE
    assert context not in nv_context._live
    with pytest.raises(nv_context.NvContextError, match="closed"):
        context.synchronize()


def test_a_context_closed_by_its_caller_is_not_touched_again_at_exit(rig: Rig) -> None:
    context = rig.open()
    context.close()
    assert context not in nv_context._live
    rig.sent.clear()
    nv_context._close_live_contexts()
    context._close_at_exit()  # even if it were still listed
    assert rig.sent == []


def test_a_context_another_process_opened_is_left_alone_at_exit(rig: Rig) -> None:
    # A forked child must never reset its parent's card.
    context = rig.open()
    _queue_two(context)
    rig.sent.clear()
    context._owner_pid = os.getpid() + 1
    nv_context._close_live_contexts()
    assert rig.sent == []
    assert rig.lock_state() is LockState.IN_USE
    assert len(context._queue) == 2  # not even its queue is touched
    context._owner_pid = os.getpid()
    context.close()


def test_one_contexts_failed_close_is_a_warning_and_the_others_are_still_closed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    first_rig = Rig(monkeypatch, tmp_path / "first")
    first = first_rig.open()
    second_rig = Rig(monkeypatch, tmp_path / "second")  # its stand-ins serve the second open
    second = second_rig.open()

    def fails() -> None:
        msg = "the first card's reset failed"
        raise RuntimeError(msg)

    monkeypatch.setattr(first, "close", fails)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        nv_context._close_live_contexts()
    assert [str(w.message) for w in caught if w.category is RuntimeWarning] == [
        (
            "the NVIDIA card could not be closed at exit: the first card's reset "
            "failed. The card may still be booted: the next open finds it booted, resets it "
            "and is refused, and the open after that boots it; or run `chestnut-smi`, which "
            "resets a card it finds booted"
        )
    ]
    assert second_rig.sent == ["reset", "session closed"]
    assert second_rig.lock_state() is LockState.FREE
    assert second not in nv_context._live
    first._lock.release(clean=True)  # the stand-in's own reset is the second rig's now
    nv_context._live.discard(first)


def test_a_held_dock_read_at_exit_sends_nothing_marks_the_lock_and_says_to_power_cycle(
    rig: Rig,
) -> None:
    # A read of the dock's memory timed out and is still armed: close sends nothing, not even
    # the reset, and leaves the lock marked; then only a power-cycle of the dock helps, and the
    # warning must say that, not send the user to chestnut-smi, which would use the dock.
    context = rig.open()
    _queue_two(context)
    rig.session.sram_read_armed = 0x68000
    rig.sent.clear()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        nv_context._close_live_contexts()
    assert rig.sent == ["session closed"]  # no flush, no fill, no reset
    assert rig.lock_state() is LockState.DIRTY
    (message,) = [str(w.message) for w in caught if w.category is RuntimeWarning]
    assert "power-cycle the dock" in message
    assert "chestnut-smi" not in message
    assert "next open" not in message
    assert context not in nv_context._live


def test_a_ctrl_c_in_one_exit_close_still_closes_the_others_then_is_raised(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    first_rig = Rig(monkeypatch, tmp_path / "first")
    first = first_rig.open()
    second_rig = Rig(monkeypatch, tmp_path / "second")
    second = second_rig.open()

    def interrupted() -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(first, "close", interrupted)
    with pytest.raises(KeyboardInterrupt):
        nv_context._close_live_contexts()
    assert second_rig.sent == ["reset", "session closed"]  # attempted whatever the order
    assert second_rig.lock_state() is LockState.FREE
    assert second not in nv_context._live
    first._lock.release(clean=True)
    nv_context._live.discard(first)


def test_the_exit_function_is_registered_once_however_often_the_module_is_imported() -> None:
    out = subprocess.run(  # noqa: S603 - fixed interpreter and source
        [
            sys.executable,
            "-c",
            textwrap.dedent(
                """
                import atexit
                registered = []
                real = atexit.register
                def record(function, *args, **kwargs):
                    registered.append(f"{function.__module__}.{function.__qualname__}")
                    return real(function, *args, **kwargs)
                atexit.register = record
                import chestnut_runtime.nv_context
                import chestnut_runtime.nv_context
                import chestnut_runtime.nv_memory_context
                import importlib
                importlib.import_module("chestnut_runtime.nv_context")
                name = "chestnut_runtime.nv_context._close_live_contexts"
                print(registered.count(name))
                """
            ),
        ],
        check=True,
        capture_output=True,
        text=True,
        cwd=_ROOT,
    ).stdout
    assert out.strip() == "1"


def test_a_process_that_exits_with_a_context_open_resets_the_card_and_frees_the_lock(
    tmp_path: Path,
) -> None:
    # End to end: a child opens a context on the stand-in, queues two launches and exits with
    # it open. A function registered before nv_context is imported runs after its exit function
    # (atexit runs them last-in first-out) and prints what the stand-in saw.
    source = f"""
        import atexit, json
        from pathlib import Path
        rig = None
        atexit.register(lambda: print(json.dumps(rig.sent)))
        import pytest
        from tests.unit.pytorch.test_nv_device import no_usb
        no_usb()
        from tests.unit.runtime.test_nv_context import Rig
        rig = Rig(pytest.MonkeyPatch(), Path({str(tmp_path)!r}))
        context = rig.open()
        for _ in range(2):
            context.enqueue("fill_affine", [0x1000, 1], grid=(1, 1, 1), block=(1, 1, 1))
        rig.sent.clear()
    """
    result = subprocess.run(  # noqa: S603 - fixed interpreter and test-owned source
        [sys.executable, "-c", textwrap.dedent(source)],
        check=False,
        capture_output=True,
        text=True,
        cwd=_ROOT,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip().splitlines()[-1] == '["reset", "session closed"]'
    assert "Warning" not in result.stderr
    state = inspect_device_lock(DEVICE, lock_dir=tmp_path / "locks").state
    assert state is LockState.FREE


def test_an_open_that_finds_the_card_booted_resets_it_on_its_way_out_and_says_open_again(
    rig: Rig,
) -> None:
    # What a process that never closed leaves (killed, or before the exit close existed): the
    # TinyGrad boot refuses the booted card, and the open's failure path resets it and frees the
    # lock clean; on the card the open after that booted (2026-12-20, commit ffdda74).
    from chestnut_runtime.nv_boot_shared import NvCardNeedsResetError  # noqa: PLC0415
    from chestnut_runtime.nv_card import NvBootStage  # noqa: PLC0415

    rig.boot_fails = NvCardNeedsResetError(
        NvBootStage.CARD_SETUP, "a loader has already run on the card (WPR2 0x05FF2E00)"
    )
    with pytest.raises(NvCardNeedsResetError) as refused:
        rig.open()
    assert rig.sent == ["boot", "reset", "session closed"]
    assert rig.lock_state() is LockState.FREE
    assert refused.value.__notes__ == [
        "this open reset the card as it let it go: open it again, and it boots"
    ]
    rig.boot_fails = None
    rig.open().close()  # the next open boots


# -- PyTorch's open heals a card left booted: one reset, one warning, one more open -------------
_REOPENED = (
    "the NVIDIA card was left booted by an earlier process that did not close it: "
    "the refused open reset it, and it is being opened again"
)


def _booted() -> "NvCardNeedsResetError":
    """Return the TinyGrad boot's refusal of a card a loader has already run on."""
    from chestnut_runtime.nv_boot_shared import NvCardNeedsResetError  # noqa: PLC0415
    from chestnut_runtime.nv_card import NvBootStage  # noqa: PLC0415

    return NvCardNeedsResetError(
        NvBootStage.CARD_SETUP, "a loader has already run on the card (WPR2 0x05FF2E00)"
    )


def _dock_holds(
    rig: Rig, monkeypatch: pytest.MonkeyPatch, boots: list[BaseException | None]
) -> None:
    """Route ``NvContext.open`` to ``rig``: each boot fails with the next of ``boots`` in turn."""
    from chestnut_runtime.device_lock import DeviceLock  # noqa: PLC0415
    from chestnut_runtime.nv_telemetry_card import HeldRtx4090  # noqa: PLC0415
    from tests.unit.runtime.telemetry_samples import sample_dock  # noqa: PLC0415
    from tests.unit.runtime.test_nv_context import CARD, Session  # noqa: PLC0415

    def hold(device: object) -> HeldRtx4090:
        assert device == DEVICE
        lock, dock = DeviceLock.acquire(DEVICE, lock_dir=rig.lock_dir), sample_dock(usb=DEVICE)
        session, card = rig.session, CARD  # the stand-ins, as Rig.open hands them over
        return HeldRtx4090(lock=lock, session=session, endpoint=card, dock=dock)  # ty: ignore[invalid-argument-type]

    def boot(session: Session, endpoint: object) -> object:
        rig.boot_fails = boots.pop(0)
        return rig.boot(session, endpoint)

    monkeypatch.setattr(nv_context, "discover_usb_devices", lambda: (DEVICE,))
    monkeypatch.setattr(nv_context, "hold_rtx_4090", hold)
    monkeypatch.setattr(nv_context, "boot_nv_tinygrad", boot)


def test_pytorchs_open_of_a_booted_card_resets_it_warns_once_and_opens_it_again(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    from chestnut_runtime.nv_memory_context import NvMemoryContext  # noqa: PLC0415

    _dock_holds(rig, monkeypatch, [_booted(), None])
    with pytest.warns(RuntimeWarning) as caught:
        gpu = NvMemoryContext.open()
    assert [str(w.message) for w in caught] == [_REOPENED]
    assert rig.sent == ["boot", "reset", "session closed", "boot"]
    va = gpu.allocate(16)  # a working context on the second boot
    gpu.write_va(va, b"\x01" * 16)
    assert gpu.read_va(va, 16) == b"\x01" * 16
    gpu.close()
    assert rig.sent[-2:] == ["reset", "session closed"]
    assert rig.lock_state() is LockState.FREE


def test_a_card_refused_twice_raises_the_second_refusal_having_warned_once(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    from chestnut_runtime.nv_boot_shared import NvCardNeedsResetError  # noqa: PLC0415
    from chestnut_runtime.nv_memory_context import NvMemoryContext  # noqa: PLC0415

    first, second = _booted(), _booted()
    _dock_holds(rig, monkeypatch, [first, second])
    with pytest.warns(RuntimeWarning) as caught, pytest.raises(NvCardNeedsResetError) as raised:
        NvMemoryContext.open()
    assert raised.value is second
    assert raised.value.__context__ is None  # opened again outside the first refusal's handler
    assert [str(w.message) for w in caught] == [_REOPENED]
    assert rig.sent == ["boot", "reset", "session closed"] * 2  # exactly one more open
    assert rig.lock_state() is LockState.FREE


def test_a_refusal_whose_put_back_failed_is_raised_as_today_and_not_opened_again(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    from chestnut_runtime.nv_boot_shared import NvCardNeedsResetError  # noqa: PLC0415
    from chestnut_runtime.nv_memory_context import NvMemoryContext  # noqa: PLC0415

    refusal = _booted()
    _dock_holds(rig, monkeypatch, [refusal, None])
    rig.reset_fails = RuntimeError("the reset failed")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(NvCardNeedsResetError):
            NvMemoryContext.open()
    assert caught == []
    assert not refusal.card_reset
    assert rig.sent == ["boot", "reset", "session closed"]
    assert len(refusal.__notes__) == 1
    assert refusal.__notes__[0].startswith("closing after it: ")
    assert rig.lock_state() is LockState.DIRTY
    rig.reset_fails = None


@pytest.mark.parametrize("first_boot", ["boots", "fails otherwise"])
def test_a_card_not_left_booted_is_opened_once_with_no_warning(
    rig: Rig, monkeypatch: pytest.MonkeyPatch, first_boot: str
) -> None:
    from chestnut_runtime.nv_card import NvBootError, NvBootStage  # noqa: PLC0415
    from chestnut_runtime.nv_memory_context import NvMemoryContext  # noqa: PLC0415

    failure = NvBootError(NvBootStage.CARD_SETUP, "the falcon did not start")
    _dock_holds(rig, monkeypatch, [None if first_boot == "boots" else failure])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        if first_boot == "boots":
            NvMemoryContext.open().close()
            assert rig.sent[0] == "boot"
            assert rig.sent.count("boot") == 1
        else:
            with pytest.raises(NvBootError) as raised:
                NvMemoryContext.open()
            assert raised.value is failure
            assert rig.sent == ["boot", "reset", "session closed"]
    assert caught == []


def test_nv_context_open_called_directly_still_refuses_a_booted_card_once(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    from chestnut_runtime.nv_boot_shared import NvCardNeedsResetError  # noqa: PLC0415

    _dock_holds(rig, monkeypatch, [_booted(), None])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(NvCardNeedsResetError) as raised:
            nv_context.NvContext.open()
    assert caught == []
    assert raised.value.card_reset  # the signal PyTorch's open reads
    assert raised.value.__notes__ == [
        "this open reset the card as it let it go: open it again, and it boots"
    ]
    assert rig.sent == ["boot", "reset", "session closed"]
