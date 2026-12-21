"""``benchmarks/nv_launch_cost.py`` on the recorded boot and the stand-in card, never the card.

The stand-in (``tests/fakes/nv_card_model.py``) cannot run a kernel's code, but it matches a
launch to a registered kernel and runs its emulator, which writes what the kernel would. These
tests register ``fill_affine``'s emulator, so the script's output check is the same exact,
word-for-word check here as on the card: nothing in the script is made lenient or injectable
for the stand-in. A second test registers an emulator that writes one wrong word and expects
the error. Set ``CHESTNUT_NV_BOOT_TRACE`` to the recorded boot; without it, or without
``fill_affine`` compiled, these skip, as their neighbours in ``tests/unit/runtime`` do.

What passing shows: the wrappers count and time the phases the script names the stated number
of times in each of the three passes, the phases never overlap (no negative remainder), a queued
flush of 8 sends its launch blocks by one ring round without a health check of its own,
everything is put back, and the JSON carries no path or serial. It shows nothing about the
card's timings.
"""

import importlib.util
import json
import socket
import struct
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

from chestnut_runtime.nv_kernels import KERNELS

if TYPE_CHECKING:
    from types import ModuleType

_ROOT = Path(__file__).resolve().parents[2]
N = 6


def _load(name: str, path: Path) -> "ModuleType":
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


cost = _load("_nv_launch_cost", _ROOT / "benchmarks/nv_launch_cost.py")


def _context(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, emulate: Any) -> tuple[Any, Any]:  # noqa: ANN401
    from tests.unit.runtime.test_nv_compute import compiled  # noqa: PLC0415 - loads TinyGrad
    from tests.unit.runtime.test_nv_context import context_on_the_stand_in  # noqa: PLC0415

    context, model = context_on_the_stand_in(monkeypatch, tmp_path)  # skips without the trace
    model.register("fill_affine", compiled(KERNELS["fill_affine"]), emulate)
    return context, model


def _fill_affine_wrong(model: Any, constants: bytes, grid: list[int], block: list[int]) -> None:  # noqa: ANN401
    from tests.unit.runtime.test_nv_compute import _fill_affine  # noqa: PLC0415

    _fill_affine(model, constants, grid, block)
    out = struct.unpack_from("<Q", constants, 0x160)[0]
    model.va_write(out + 4 * 1000, struct.pack("<I", 0))  # word 1,000 should be 3,007


def _wrapped_names(context: Any) -> dict[str, Any]:  # noqa: ANN401
    """Each wrapped object's own attributes, and the module function, before the run."""
    from chestnut_runtime import nv_compute  # noqa: PLC0415

    return {
        "compute": set(vars(context._compute)),
        "session": set(vars(context._session)),
        "queue": set(vars(context._queue)),
        "transfer": set(vars(context._transfer)),
        "drain": nv_compute.drain_status_queue,
    }


def _assert_restored(context: Any, before: dict[str, Any]) -> None:  # noqa: ANN401
    from chestnut_runtime import nv_compute  # noqa: PLC0415
    from chestnut_runtime.nv_compute import NvCompute  # noqa: PLC0415
    from chestnut_runtime.nv_launch import NvLauncher  # noqa: PLC0415
    from chestnut_runtime.nv_queue import NvQueue  # noqa: PLC0415
    from chestnut_runtime.nv_transfer import NvTransfer  # noqa: PLC0415

    # No wrapper left as an instance attribute (values such as the stamp move: names only).
    assert set(vars(context._compute)) == before["compute"]
    assert set(vars(context._session)) == before["session"]
    assert vars(context._queue).keys() == before["queue"]
    assert vars(context._transfer).keys() == before["transfer"]
    assert nv_compute.drain_status_queue is before["drain"]
    assert context._compute.check.__func__ is NvCompute.check
    assert context._compute.pack.__func__ is NvLauncher.pack
    assert context._queue.flush.__func__ is NvQueue.flush
    assert context._transfer.upload_checked.__func__ is NvTransfer.upload_checked
    session_type = type(context._session)
    for name in cost.SESSION_METHODS:
        if hasattr(session_type, name):
            assert getattr(context._session, name).__func__ is getattr(session_type, name)


def _entered(flushes: Any) -> dict[str, int]:  # noqa: ANN401
    total: dict[str, int] = {}
    for flush in flushes:
        for name, times in flush.entered.items():
            total[name] = total.get(name, 0) + times
    return {name: times for name, times in total.items() if name != "drain_status_queue"}


# Each flush: its semaphore (a poke) and its launch blocks through the window (a poke), then the
# pushbuffer and its ring entry (``stage``'s two pokes), GPPut and the doorbell, the wait. From
# nv_queue.RING_FROM the launch blocks go by one ring round instead: a semaphore, a staged copy,
# its run and its wait of its own, and no health check.
def _a_flush(launches: int, *, by_ring: bool) -> dict[str, int]:
    rounds = 1 + by_ring
    return {
        "flush": 1,
        "semaphore": rounds,
        "poke": 4 + 2 * by_ring,  # the region's poke gives way to the round's semaphore and stage
        "stage": rounds,
        "run": rounds,
        "wait": rounds,
        **({"upload_checked": 1} if by_ring else {}),
        "enqueue": launches,
        "pack": launches,
    }


def _times(entered: dict[str, int], n: int) -> dict[str, int]:
    return {name: times * n for name, times in entered.items()}


@pytest.mark.parametrize("batch", [2, 8])
def test_the_three_passes_time_each_phase_the_stated_number_of_times_and_put_everything_back(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, batch: int
) -> None:
    from chestnut_runtime import nv_context, nv_queue  # noqa: PLC0415
    from tests.unit.runtime.test_nv_compute import _fill_affine  # noqa: PLC0415

    # The passes take under a second here: the context checks the card once, at its first launch.
    monkeypatch.setattr(nv_context, "time", SimpleNamespace(monotonic=lambda: 1000.0))
    context, _model = _context(monkeypatch, tmp_path, _fill_affine)
    launches = 3 * batch
    try:
        before = _wrapped_names(context)
        measured = cost.measure(context, "fill_affine", launches, batch)
        _assert_restored(context, before)
    finally:
        context.close()
    through_context, floor, queued = measured.passes
    assert [len(p.flushes) for p in measured.passes] == [launches, launches, 3]
    assert [p.per_flush for p in measured.passes] == [1, 1, batch]
    one = _a_flush(1, by_ring=False)
    # NvContext.enqueue refuses, checks once a second, loads (the first uploads the kernel: a
    # poke), then NvLauncher.pack refuses again before it builds the launch.
    context_pass = _times({**one, "refuse_launch": 2, "load": 1}, launches)
    context_pass["check"], context_pass["poke"] = 1, context_pass["poke"] + 1
    assert _entered(through_context.flushes) == context_pass
    # The floor: one health check before its launches, none in them, nothing loaded again.
    assert floor.before is not None
    assert _entered([floor.before]) == {"check": 1}
    assert _entered(floor.flushes) == _times({**one, "refuse_launch": 1}, launches)
    by_ring = batch * 0x300 >= nv_queue.RING_FROM
    each = {**_a_flush(batch, by_ring=by_ring), "refuse_launch": 2 * batch, "load": batch}
    assert _entered(queued.flushes) == _times(each, 3)
    for flush in (*through_context.flushes, *floor.flushes, *queued.flushes):
        assert sum(flush.phases_s.values()) == pytest.approx(flush.total_s, rel=1e-9, abs=1e-9)
        assert flush.phases_s["other"] >= -1e-9  # phases timed apart never overlap
        assert flush.usb_calls["pcie_poke_u32"]  # GPPut and the doorbell, at least
    # Each health check reads the whole dock once, released by the card: only the first flush of
    # the context pass and the floor's own check do; a ring round for launch blocks does not.
    reads = [
        len(flush.usb_calls.get("sram_read_released_by", ()))
        for flush in (*through_context.flushes, *floor.flushes, *queued.flushes)
    ]
    assert reads[0] >= 1
    assert reads[1:] == [0] * (len(reads) - 1)
    assert len(floor.before.usb_calls["sram_read_released_by"]) == 1


def test_the_json_carries_the_numbers_and_no_path_host_or_serial(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from tests.unit.runtime.test_nv_compute import _fill_affine  # noqa: PLC0415

    context, _model = _context(monkeypatch, tmp_path, _fill_affine)
    try:
        measured = cost.measure(context, "fill_affine", N, 2)
    finally:
        context.close()
    out = tmp_path / "cost.json"
    cost.write_json(measured, out)
    text = out.read_text(encoding="utf-8")
    for private in (str(Path.home()), str(tmp_path), socket.gethostname(), "fake0001"):
        assert private not in text
    assert "/Users/" not in text
    assert "/home/" not in text
    record = json.loads(text)
    assert [len(p["raw"]["total_ms"]) for p in record["passes"]] == [N, N, N // 2]
    assert [p["launches_per_flush"] for p in record["passes"]] == [1, 1, 2]
    assert "s for 1,500 launches" in cost.table(measured)


def test_a_wrong_word_is_an_error_and_the_wrappers_are_put_back(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    context, _model = _context(monkeypatch, tmp_path, _fill_affine_wrong)
    try:
        before = _wrapped_names(context)
        with pytest.raises(cost.WrongOutputError, match=r"word 1000: 0x0, not 0xBBF"):
            cost.measure(context, "fill_affine", N, 2)
        _assert_restored(context, before)
    finally:
        context.close()


def test_the_inputs_are_raw_with_defaults() -> None:
    arguments = cost.parse_arguments([])
    assert (arguments.launches, arguments.batch) == (200, 64)
    assert (arguments.kernel, arguments.json) == ("fill_affine", None)
    assert cost.parse_arguments(["--launches", "3", "--batch", "1"]).batch == 1
    for refused in (
        ["--launches", "191"],  # the queued pass needs three flushes of 64
        ["--batch", "65"],  # longer than any chain run on the card
        ["--batch", "0"],
    ):
        with pytest.raises(SystemExit):
            cost.parse_arguments(refused)
