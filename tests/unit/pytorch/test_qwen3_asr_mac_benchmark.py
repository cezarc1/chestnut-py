import importlib.util
import json
import platform
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

if TYPE_CHECKING:
    from types import ModuleType

_ROOT = Path(__file__).resolve().parents[3]
_END = frozenset({151643, 151645})


def _load(name: str, path: Path) -> "ModuleType":
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


mac = _load("_qwen3_asr_mac", _ROOT / "benchmarks/qwen3_asr_mac.py")


def test_the_arguments_default_to_one_stream_and_the_cards_sizes() -> None:
    arguments = mac.parse_arguments(["--output", "mac.json"])
    assert (arguments.batch, arguments.max_new, arguments.clips) == (1, 256, 73)
    assert arguments.output == Path("mac.json")
    given = ["--batch", "16", "--max-new", "64", "--clips", "20", "--output", "m.json"]
    arguments = mac.parse_arguments(given)
    assert (arguments.batch, arguments.max_new, arguments.clips) == (16, 64, 20)


@pytest.mark.parametrize(
    "given",
    [
        [],  # --output is required
        ["--batch", "0"],
        ["--max-new", "0"],
        ["--clips", "0"],
        ["--clips", "74"],
    ],
)
def test_the_arguments_refuse_what_cannot_run(given: list[str]) -> None:
    output = [] if not given else ["--output", "m.json"]
    with pytest.raises(SystemExit):
        mac.parse_arguments([*given, *output])


def test_batches_take_the_clips_in_order_of_length_with_a_short_last_batch() -> None:
    lengths = [50, 30, 90, 10, 70, 20, 80]
    batches = mac.length_batches(lengths, 3)
    assert batches == ((3, 5, 1), (0, 4, 6), (2,))
    assert [len(batch) for batch in batches] == [3, 3, 1]
    assert sorted(index for batch in batches for index in batch) == list(range(7))


def test_batches_of_one_are_every_clip_in_order_of_length_ties_in_dataset_order() -> None:
    assert mac.length_batches([20, 10, 20, 10], 1) == ((1,), (3,), (0,), (2,))
    assert mac.length_batches([20, 10], 16) == ((1, 0),)


def test_a_rows_new_tokens_stop_at_its_first_end_token_padding_dropped() -> None:
    assert mac.row_tokens([5, 6, 151645, 151645, 151645], _END) == (
        (5, 6, 151645),
        mac.ClipStatus.ENDED,
    )
    assert mac.row_tokens([5, 151643, 7], _END) == ((5, 151643), mac.ClipStatus.ENDED)
    assert mac.row_tokens([5, 6, 7], _END) == ((5, 6, 7), mac.ClipStatus.MAX_NEW)
    assert mac.row_tokens([151645, 151645], _END) == ((151645,), mac.ClipStatus.ENDED)


def test_the_text_is_decoded_without_the_end_token() -> None:
    assert mac.text_tokens((5, 6, 151645), mac.ClipStatus.ENDED) == (5, 6)
    assert mac.text_tokens((151645,), mac.ClipStatus.ENDED) == ()
    assert mac.text_tokens((5, 6, 7), mac.ClipStatus.MAX_NEW) == (5, 6, 7)


def _fake_batches() -> tuple[Any, ...]:
    ended, cut = mac.ClipStatus.ENDED, mac.ClipStatus.MAX_NEW
    first = mac.BatchResult(
        clips=(
            mac.MacClip(1, 1.0, 20, (5, 151645), ended, "Hello there.", 0),
            mac.MacClip(2, 2.0, 30, (5, 6, 151645), ended, "general kenobi", 0),
        ),
        seconds=0.5,
        prompt_tokens=30,
    )
    second = mac.BatchResult(
        clips=(mac.MacClip(0, 3.0, 40, (5, 6, 7, 8), cut, "you are", 1),),
        seconds=1.5,
        prompt_tokens=40,
    )
    return first, second


def _record() -> dict[str, Any]:
    return mac.assemble_record(
        mac.RunSettings(batch=2, max_new=4, clips=3),
        references=("YOU ARE A BOLD ONE", "HELLO THERE", "GENERAL KENOBI"),
        batches=_fake_batches(),
        measured=mac.Measured(word_error_rate=0.25, wall_seconds=2.5, load_seconds=7.0),
        environment={"machine": "arm64", "macos": "27.0", "python": "3.13.1"},
    )


def test_the_record_sums_the_batches_and_reports_clips_in_dataset_order() -> None:
    record = _record()
    assert record["benchmark"] == "qwen3_asr_mac"
    summary = record["summary"]
    assert summary["device"] == "mps"
    assert summary["dtype"] == "float16"
    assert (summary["batch"], summary["max_new"], summary["clips"]) == (2, 4, 3)
    assert summary["word_error_rate"] == 0.25
    assert summary["audio_seconds"] == 6.0
    assert summary["wall_seconds"] == 2.5
    assert summary["times_realtime"] == pytest.approx(6.0 / 2.5)
    assert summary["new_tokens"] == 9
    assert summary["cut_short"] == 1
    assert summary["batches"] == 2
    assert summary["batch_seconds"] == [0.5, 1.5]
    assert summary["batch_seconds_median"] == 1.0
    assert summary["batch_seconds_mean"] == 1.0
    assert (summary["batch_seconds_min"], summary["batch_seconds_max"]) == (0.5, 1.5)
    assert summary["load_seconds"] == 7.0
    assert summary["machine"] == "arm64"
    assert summary["macos"] == "27.0"
    assert summary["versions"] == {"python": "3.13.1"}
    assert "warm-up" in summary["wall_rule"]
    assert "model load" in summary["wall_rule"]
    assert summary["normalisation"] == mac.wer_benchmark.NORMALISATION

    clips = record["clips"]
    assert [clip["reference"] for clip in clips] == [
        "YOU ARE A BOLD ONE",
        "HELLO THERE",
        "GENERAL KENOBI",
    ]
    assert [clip["batch"] for clip in clips] == [1, 0, 0]
    assert [clip["batch_rows"] for clip in clips] == [1, 2, 2]
    assert [clip["new_tokens"] for clip in clips] == [4, 2, 3]
    assert clips[1]["normalised"] == "hello there"
    assert clips[0]["status"] == "max_new"
    assert clips[1]["prompt_tokens"] == 20
    assert clips[1]["batch_prompt_tokens"] == 30


def test_the_record_refuses_batches_that_do_not_cover_every_clip_once() -> None:
    first, _ = _fake_batches()
    with pytest.raises(ValueError, match="clips"):
        mac.assemble_record(
            mac.RunSettings(batch=2, max_new=4, clips=3),
            references=("a", "b", "c"),
            batches=(first,),
            measured=mac.Measured(word_error_rate=0.0, wall_seconds=1.0, load_seconds=1.0),
            environment={},
        )


def test_the_record_names_no_host_or_home_path() -> None:
    text = json.dumps(_record())
    assert platform.node() not in text
    assert str(Path.home()) not in text


def test_the_environment_names_the_machine_and_macos_and_no_host() -> None:
    environment = mac.environment({"torch": "2.10.0", "transformers": "5.13.0"})
    assert environment["machine"] == platform.machine()
    assert environment["macos"] == platform.mac_ver()[0]
    assert environment["python"] == platform.python_version()
    assert (environment["torch"], environment["transformers"]) == ("2.10.0", "5.13.0")
    assert platform.node() not in json.dumps(environment)


def test_loading_the_benchmark_imports_no_outside_package() -> None:
    for name in ("transformers", "datasets", "jiwer", "librosa"):
        assert name not in sys.modules
