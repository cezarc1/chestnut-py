import importlib.util
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
import torch

from chestnut_runtime.stream_stats import StreamCounters

if TYPE_CHECKING:
    from types import ModuleType

_ROOT = Path(__file__).resolve().parents[3]


def _load(name: str, path: Path) -> "ModuleType":
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


decoder_step = _load("_decoder_step", _ROOT / "benchmarks/decoder_step.py")


def test_check_is_refused_with_the_fused_engine_and_says_why(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit):
        decoder_step.parse_arguments(["--engine", "fused", "--check", "--output", "step.json"])
    error = " ".join(capsys.readouterr().err.split())
    assert "--check compares against a BF16 CPU step" in error
    assert "the fused step keeps FP32 between kernels" in error
    assert "tests/e2e/hardware/test_qwen3_engine.py" in error

    assert decoder_step.parse_arguments(["--check", "--output", "step.json"]).check
    fused = decoder_step.parse_arguments(["--engine", "fused", "--output", "step.json"])
    assert (fused.engine, fused.check) == ("fused", False)


def test_the_steps_help_says_what_each_engine_times(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        decoder_step.parse_arguments(["--help"])
    help_text = " ".join(capsys.readouterr().out.split())
    assert "timed replays of each graph" not in help_text
    assert "--engine reference: timed replays of the captured step" in help_text
    assert "--engine fused: steps in each of the 5 timed decodes" in help_text


def test_streams_default_to_one_and_need_the_fused_engine_for_more() -> None:
    assert decoder_step.parse_arguments(["--output", "step.json"]).streams == 1
    for streams in ("1", "16", "32"):
        arguments = ["--engine", "fused", "--streams", streams, "--output", "step.json"]
        assert decoder_step.parse_arguments(arguments).streams == int(streams)
    for argv in (
        ["--engine", "fused", "--streams", "0"],
        ["--engine", "fused", "--streams", "33"],
        ["--streams", "2"],  # the reference step decodes one stream
    ):
        with pytest.raises(SystemExit):
            decoder_step.parse_arguments([*argv, "--output", "step.json"])


def test_the_fused_step_record_names_per_step_figures_per_step() -> None:
    # 5 decodes of 50 steps of 16 streams: 250 replays of 200 launches, 4,000 tokens.
    delta = StreamCounters()
    delta.graph_replays, delta.graph_launches = 250, 250 * 200
    delta.usb_reads, delta.usb_writes = 250 * 90, 250 * 3
    delta.usb_read_seconds, delta.usb_write_seconds = 2.5, 0.25
    run = decoder_step._StepRun(
        walls=(0.019, 0.018, 0.020),
        delta=delta,
        timed_steps=250,
        gpu_ms=(),
        eager_records=(),
        tokens=torch.zeros(50, dtype=torch.long),
        first_logits=torch.zeros(4),
        timing="t",
    )
    step = decoder_step._step_record(run, streams=16)
    assert step["ms_per_step_median"] == pytest.approx(19.0)
    assert step["ms_per_token_median"] == pytest.approx(19.0 / 16)  # a step gives 16 tokens
    # A launch and a USB transfer belong to a step, which serves every stream.
    assert step["launches_per_step"] == 200
    assert step["usb_reads_per_step"] == 90
    assert step["usb_writes_per_step"] == 3
    assert step["usb_read_seconds_per_step"] == pytest.approx(0.01)
    assert step["usb_write_seconds_per_step"] == pytest.approx(0.001)
    assert not [name for name in step if "token" in name and name != "ms_per_token_median"]


@pytest.mark.parametrize("streams", [1, 16, 32])
def test_the_weights_graph_multiplies_one_row_per_stream_and_the_record_says_so(
    streams: int,
) -> None:
    rows = decoder_step._weight_rows({64, 96}, streams, torch.bfloat16)
    assert {width: tuple(row.shape) for width, row in rows.items()} == {
        64: (streams, 64),
        96: (streams, 96),
    }
    assert all(row.dtype == torch.bfloat16 for row in rows.values())
    delta = StreamCounters()
    delta.graph_replays, delta.graph_launches = 10, 10 * 197
    record = decoder_step._weights_only_record(
        streams, walls=(0.016, 0.017), weight_bytes=3_440_000_000, matrices=197, delta=delta
    )
    assert record["rows"] == streams
    kernel = "the one-row kernel" if streams == 1 else "the few-row kernel"
    assert f"by {streams} operand row" in str(record["timing"])
    assert kernel in str(record["timing"])
    assert record["ms_median"] == pytest.approx(16.5)
    assert record["launches_per_replay"] == 197


def test_one_stream_multiplies_the_row_it_always_did() -> None:
    # The committed one-stream records were made from one randn row per width off this seed.
    widths = {64, 96}
    generator = torch.Generator().manual_seed(decoder_step._PROMPT_SEED + 1)
    before = {w: torch.randn(1, w, generator=generator).to(torch.bfloat16) for w in widths}
    now = decoder_step._weight_rows(widths, 1, torch.bfloat16)
    assert all(torch.equal(now[w], before[w]) for w in widths)
