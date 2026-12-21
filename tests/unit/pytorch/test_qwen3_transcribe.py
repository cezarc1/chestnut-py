import importlib.util
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
import torch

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


transcribe = _load("_qwen3_transcribe", _ROOT / "examples/qwen3_asr/transcribe.py")
wer_benchmark = _load("_qwen3_asr_wer", _ROOT / "benchmarks/qwen3_asr_wer.py")


def _batch(**changes: object) -> Any:  # noqa: ANN401 - transcribe is loaded by path
    fields: dict[str, object] = {
        "index": 2,
        "clips": 16,
        "steps": 48,
        "longest": 44,
        "decode_seconds": 1.2,
        "prefill_seconds": 1.6,
        "copy_seconds": 0.016,
        "capture_seconds": 0.0,
        "launches": 48 * 200,
        "usb_reads": 96,
        "usb_writes": 4,
    }
    fields.update(changes)
    return transcribe.Batch(**fields)


def _clip(**changes: object) -> Any:  # noqa: ANN401 - transcribe is loaded by path
    fields: dict[str, object] = {
        "status": transcribe.ClipStatus.ENDED,
        "text": "Hello there.",
        "tokens": (11, 12, 13, 14),
        "audio_seconds": 5.86,
        "bucket_seconds": 10,
        "prompt_tokens": 148,
        "prefill_seconds": 0.1234,
        "copy_seconds": 0.00123,
        "batch": _batch(),
        "stream": 5,
    }
    fields.update(changes)
    return transcribe.Clip(**fields)


def test_the_arguments_are_audio_files_and_raw_values_with_defaults() -> None:
    arguments = transcribe.parse_arguments(["a.wav", "b.flac"])
    assert arguments == transcribe.Arguments(
        audio=(Path("a.wav"), Path("b.flac")),
        engine=transcribe.EngineName.FUSED,
        slots=512,
        max_new=256,
        buckets=(10, 20, 30),
        streams=16,
    )
    arguments = transcribe.parse_arguments(
        ["--engine", "reference", "--slots", "300", "--max-new", "40", "--streams", "1", "x.wav"]
    )
    assert arguments.engine is transcribe.EngineName.REFERENCE
    assert (arguments.slots, arguments.max_new, arguments.audio) == (300, 40, (Path("x.wav"),))
    assert transcribe.parse_arguments(["x.wav", "--buckets", "5"]).buckets == (5,)
    assert transcribe.parse_arguments(["x.wav", "--buckets", "8", "16"]).buckets == (8, 16)
    for streams in (1, 7, 32):
        assert transcribe.parse_arguments(["x.wav", "--streams", str(streams)]).streams == streams


@pytest.mark.parametrize(
    "argv",
    [
        [],
        ["--engine", "eager", "a.wav"],
        ["--slots", "0", "a.wav"],
        ["--max-new", "0", "a.wav"],
        ["--slots", "many", "a.wav"],
        ["a.wav", "--buckets"],  # empty
        ["a.wav", "--buckets", "20", "10"],  # unsorted
        ["a.wav", "--buckets", "10", "10"],  # not increasing
        ["a.wav", "--buckets", "0", "10"],  # not positive
        ["a.wav", "--buckets", "-10"],
        ["a.wav", "--buckets", "2.5"],
        ["a.wav", "--streams", "0"],
        ["a.wav", "--streams", "33"],  # the kernels take 1 to 32
        ["--engine", "reference", "a.wav"],  # the default 16 streams: the reference takes 1
        ["--engine", "reference", "--streams", "2", "a.wav"],
    ],
)
def test_the_arguments_refuse_no_audio_an_unknown_engine_sizes_below_one_and_bad_buckets(
    argv: list[str],
) -> None:
    with pytest.raises(SystemExit):
        transcribe.parse_arguments(argv)


@pytest.mark.parametrize(
    ("frames", "bucket"),
    [(100, 10), (1000, 10), (1100, 20), (2000, 20), (2100, 30), (3000, 30), (3100, None)],
)
def test_a_clip_goes_to_the_smallest_bucket_whose_frames_hold_its_features(
    frames: int, bucket: int | None
) -> None:
    chosen = transcribe.bucket_for(frames, _buckets())
    assert (chosen.seconds if chosen is not None else None) == bucket


def test_the_timing_line_gives_the_clips_prefill_and_copy_then_its_batchs_decode() -> None:
    # The decode is the batch's, shared by its 16 streams: 48 steps replayed, its longest
    # stream delivered 44 tokens, so 4 steps came after it; each per-step figure is over 48.
    assert transcribe.timing_line(_clip()) == (
        "5.9 s of audio in the 10 s bucket, 148 prompt tokens, 4 new tokens (ended); "
        "prefill 0.12 s; copy to stream 5 1.2 ms; batch 2 (16 clips), decoded together: "
        "48 steps replayed, 4 past its longest stream, in 1.20 s; per step: 25.00 ms, "
        "200 launches, 2.0 USB reads, 0.1 USB writes"
    )


def test_the_timing_line_of_a_clip_that_triggered_a_capture_says_how_long_it_took() -> None:
    clip = _clip(capture_seconds=2.156, batch=_batch(clips=1))
    assert transcribe.timing_line(clip) == (
        "5.9 s of audio in the 10 s bucket, 148 prompt tokens, 4 new tokens (ended); "
        "prefill 0.12 s, after capturing the bucket's graph in 2.16 s; copy to stream 5 1.2 ms; "
        "batch 2 (1 clip), decoded together: 48 steps replayed, 4 past its longest stream, "
        "in 1.20 s; per step: 25.00 ms, 200 launches, 2.0 USB reads, 0.1 USB writes"
    )


def test_a_batch_divides_its_decode_by_its_steps_and_a_clip_ends_at_its_token_count() -> None:
    batch = _batch()
    assert batch.steps_past_end == 4
    assert batch.ms_per_step == pytest.approx(25.0)
    assert batch.launches_per_step == 200
    assert batch.usb_reads_per_step == 2
    assert _clip().ended_at_step == 4
    empty = _batch(steps=0, longest=0)
    assert (empty.ms_per_step, empty.usb_reads_per_step) == (None, None)


def _too_long() -> Any:  # noqa: ANN401 - transcribe is loaded by path
    return transcribe.Clip(status=transcribe.ClipStatus.AUDIO_TOO_LONG, audio_seconds=31.0)


def test_the_timing_line_of_a_clip_longer_than_the_largest_bucket() -> None:
    too_long = _too_long()
    assert not too_long.transcribed
    assert (too_long.tokens, too_long.prefill_seconds, too_long.bucket_seconds) == ((), None, None)
    assert (too_long.batch, too_long.stream, too_long.ended_at_step) == (None, None, None)
    assert _clip().transcribed
    assert transcribe.timing_line(too_long) == (
        "31.0 s of audio: not transcribed, longer than the largest bucket "
        "(add a larger one to --buckets)"
    )


_PLACEHOLDER = 7
_BEFORE = (1, 4, 5)
_AFTER = (*(6,) * 14, 3)  # 18 text tokens: the real prompts of 148, 278 and 408 tokens
_AUDIO = transcribe.prefill.reference_audio.AudioConfig()


def _layout(frames: int) -> Any:  # noqa: ANN401 - prefill is loaded by path
    audio = transcribe.prefill.reference_audio.audio_tokens(_AUDIO, frames)
    tokens = (*_BEFORE, *(_PLACEHOLDER,) * audio, *_AFTER)
    first = len(_BEFORE)
    return transcribe.prefill.PromptLayout(
        tokens=tokens, audio_first=first, audio_last=first + audio, frames=frames
    )


_BUCKETS = (10, 20, 30)


def _buckets() -> tuple[Any, ...]:
    return tuple(transcribe.Bucket(seconds, _layout(seconds * 100)) for seconds in _BUCKETS)


def test_the_fake_buckets_have_the_real_prompt_sizes() -> None:
    assert [len(bucket.layout.tokens) for bucket in _buckets()] == [148, 278, 408]


def test_load_refuses_slots_that_cannot_hold_the_largest_prompt_and_one_token() -> None:
    buckets = _buckets()
    transcribe.check_slots(409, buckets)  # the 30 s prompt of 408 tokens and one new token
    for slots in (408, 300, 1):
        with pytest.raises(ValueError, match=r"--slots .* 30 s bucket's prompt of 408 tokens"):
            transcribe.check_slots(slots, buckets)
    transcribe.check_slots(149, buckets[:1])


class _Log(list[tuple[object, ...]]):
    pass


def _prompt(audio_tokens: int) -> tuple[int, ...]:
    return (*_BEFORE, *(_PLACEHOLDER,) * audio_tokens, *_AFTER)


class _Processor:
    """The real processor's shapes for a clip as it is.

    At least 0.5 s, 100 frames a second, the features padded to whole 100-frame chunks, and
    one placeholder per kept token.
    """

    def __init__(self, log: _Log, extra_placeholders: int = 0, silence: bool = False) -> None:
        self.log = log
        self.waves: list[torch.Tensor] = []
        self.extra = extra_placeholders
        self.silence = silence

    def apply_transcription_request(
        self, audio: list[Any], language: list[str]
    ) -> dict[str, torch.Tensor]:
        assert language == ["English"]
        (wave,) = audio
        self.log.append(("features", len(wave)))
        self.waves.append(torch.as_tensor(wave))
        valid = max(len(wave), 8000) // 160
        frames = -(-valid // 100) * 100
        tokens = transcribe.prefill.reference_audio.valid_tokens(_AUDIO, valid, frames)
        count = 0 if self.silence else tokens + self.extra
        mask = torch.zeros(1, frames, dtype=torch.long)
        mask[:, :valid] = 1
        return {
            "input_ids": torch.tensor([_prompt(count)]),
            "input_features": torch.zeros(1, 128, frames),
            "input_features_mask": mask,
        }

    def decode(self, tokens: torch.Tensor, return_format: str) -> list[str]:
        assert return_format == "transcription_only"
        return [" ".join(map(str, tokens[0].tolist()))]


class _Graph:
    def __init__(self, log: _Log, layout: Any) -> None:  # noqa: ANN401 - prefill.PromptLayout
        self.log = log
        self.layout = layout
        self.last_token = layout.tokens[-1]

    def run(self, features: torch.Tensor, valid_frames: int) -> int:
        """As ``PrefillGraph.run``: the clip's prompt tokens minus one."""
        self.log.append(("run", self.layout.frames, tuple(features.shape), valid_frames))
        frames = self.layout.frames
        tokens = transcribe.prefill.reference_audio.valid_tokens(_AUDIO, valid_frames, frames)
        return len(self.layout.tokens_for(tokens)) - 1


class _Prefill:
    def __init__(self, log: _Log, buckets: tuple[Any, ...]) -> None:
        self.log = log
        self.layouts = {bucket.layout.frames: bucket.layout for bucket in buckets}
        self.current: _Graph | None = None

    def graph_for(self, frames: int) -> _Graph:
        self.log.append(("graph_for", frames))
        if self.current is None or self.current.layout.frames != frames:
            self.current = _Graph(self.log, self.layouts[frames])
        return self.current


class _Staging:
    keys: tuple[torch.Tensor, ...] = ()
    values: tuple[torch.Tensor, ...] = ()


class _Engine:
    """Decodes each stream's scripted tokens up to its budget and its end token, ``99``.

    ``tokens`` is one script for every stream, or a script per stream.
    """

    def __init__(
        self, log: _Log, tokens: tuple[int, ...] | dict[int, tuple[int, ...]], streams: int
    ) -> None:
        self.log = log
        self.tokens = tokens
        self.streams = streams
        self.staging = _Staging()

    def place(self, stream: int, length: int) -> None:
        self.log.append(("place", stream, length))

    def begin(self, stream: int, first_token: int, length: int) -> None:
        self.log.append(("begin", stream, first_token, length))

    def idle(self, stream: int) -> None:
        self.log.append(("idle", stream))

    def decode(self, max_new: list[int], read_every: int) -> tuple[tuple[int, ...], ...]:
        self.log.append(("decode", tuple(max_new), read_every))
        decoded = []
        for stream, budget in enumerate(max_new):
            script = self.tokens if isinstance(self.tokens, tuple) else self.tokens[stream]
            tokens = script[:budget]
            if 99 in tokens:
                tokens = tokens[: tokens.index(99) + 1]
            decoded.append(tokens)
        return tuple(decoded)


class _Counters:
    def __init__(self, replays: int) -> None:
        self.graph_replays = replays
        self.launches = self.graph_launches = self.usb_reads = self.usb_writes = 0

    def diff(self, before: "_Counters") -> "_Counters":
        return _Counters(self.graph_replays - before.graph_replays)


class _Context:
    def __init__(self, log: _Log) -> None:
        self.log = log
        self.replays = 0

    def synchronize(self) -> None:
        self.log.append(("synchronize",))

    def stream_counters(self) -> _Counters:
        self.replays += 8
        return _Counters(self.replays)


def _transcriber(
    log: _Log,
    tokens: tuple[int, ...] | dict[int, tuple[int, ...]] = (5, 6, 99),
    processor: _Processor | None = None,
    streams: int = 1,
) -> Any:  # noqa: ANN401 - loaded by path
    buckets = _buckets()
    return transcribe.Transcriber(
        model=None,
        processor=_Processor(log) if processor is None else processor,
        engine=_Engine(log, tokens, streams),
        prefill=_Prefill(log, buckets),
        buckets=buckets,
        end=frozenset({99}),
        audio_token=_PLACEHOLDER,
        context=_Context(log),
    )


def test_a_clip_is_prefilled_as_it_is_by_one_replay_then_decoded_from_its_length() -> None:
    log = _Log()
    audio = torch.ones(16_000 * 12 + 5)  # 1200 frames: the 20 s bucket
    clip = transcribe.transcribe_clip(_transcriber(log, streams=3), audio, slots=512, max_new=256)
    assert clip.status is transcribe.ClipStatus.ENDED
    # 12 chunks give 156 audio tokens: 174 prompt tokens, 173 of them cached.
    assert (clip.bucket_seconds, clip.prompt_tokens, clip.tokens) == (20, 174, (5, 6, 99))
    assert clip.text == "5 6 99"
    assert clip.audio_seconds == pytest.approx(12.0003125)
    assert clip.prefill_seconds is not None
    assert clip.capture_seconds > 0  # the first clip of a bucket triggers its capture
    assert (clip.stream, clip.ended_at_step) == (0, 3)
    assert clip.batch is not None
    assert (clip.batch.index, clip.batch.clips, clip.batch.steps, clip.batch.longest) == (
        0,
        1,
        8,
        3,
    )
    # The processor runs on the clip as it is, and its feature frames pick the bucket. Then
    # the order is the hazard Task 2 found: building a bucket's graph overwrites the staging
    # cache's slots its prompt covers, so it comes before the replay, and the copy into the
    # clip's stream follows the replay. Every new token comes from the engine: the first
    # step consumes the prompt's last token at slot 173, the length the replay returned,
    # and the steps are capped by the slots left after it. The streams not used are idled.
    assert log == [
        ("features", 16_000 * 12 + 5),
        ("graph_for", 2000),
        ("run", 2000, (128, 1200), 1200),
        ("synchronize",),
        ("place", 0, 173),
        ("synchronize",),
        ("begin", 0, 3, 173),
        ("idle", 1),
        ("idle", 2),
        ("decode", (min(256, 512 - 173), 0, 0), 8),
    ]


def test_the_bucket_is_chosen_by_feature_frames_not_samples() -> None:
    log = _Log()
    # 100 samples past 10 s: 1000 frames, which the 10 s bucket holds.
    clip = transcribe.transcribe_clip(
        _transcriber(log), torch.ones(16_000 * 10 + 100), slots=512, max_new=4
    )
    assert clip.bucket_seconds == 10
    assert ("run", 1000, (128, 1000), 1000) in log


def test_the_waveform_is_not_padded_and_a_bucket_is_captured_once() -> None:
    log = _Log()
    transcriber = _transcriber(log)
    first = transcribe.transcribe_clip(transcriber, torch.ones(16_000), slots=512, max_new=4)
    second = transcribe.transcribe_clip(transcriber, torch.ones(16_000), slots=512, max_new=4)
    assert first.capture_seconds > 0
    assert second.capture_seconds == 0.0
    assert [len(wave) for wave in transcriber.processor.waves] == [16_000, 16_000]
    assert log.count(("run", 1000, (128, 100), 100)) == 2
    assert log.count(("graph_for", 1000)) == 2
    assert log.count(("decode", (4,), 8)) == 2
    # 1 s: 13 audio tokens, so 31 prompt tokens, not the bucket's 148.
    assert first.prompt_tokens == 31


def test_the_decode_is_capped_by_the_slots_left_after_the_clips_own_prompt() -> None:
    log = _Log()
    clip = transcribe.transcribe_clip(
        _transcriber(log, tokens=(5,) * 300), torch.ones(16_000 * 25), slots=420, max_new=256
    )
    # 25 s in the 30 s bucket: 325 audio tokens, 343 prompt tokens, 342 cached: 78 slots left.
    assert ("begin", 0, 3, 342) in log
    assert ("decode", (78,), 8) in log
    assert clip.status is transcribe.ClipStatus.SLOTS_FULL
    log = _Log()
    clip = transcribe.transcribe_clip(
        _transcriber(log, tokens=(5,) * 300), torch.ones(16_000), slots=149, max_new=256
    )
    # The fewest slots the 10 s bucket allows: its 1 s clip caches 30 and has 119 left.
    assert ("decode", (119,), 8) in log
    log = _Log()
    clip = transcribe.transcribe_clip(
        _transcriber(log, tokens=(5,) * 300), torch.ones(16_000), slots=512, max_new=6
    )
    assert clip.status is transcribe.ClipStatus.MAX_NEW
    assert clip.tokens == (5,) * 6


def test_a_clip_longer_than_the_largest_bucket_is_reported_and_runs_nothing_on_the_card() -> None:
    log = _Log()
    clip = transcribe.transcribe_clip(
        _transcriber(log), torch.ones(30 * 16_000 + 160), slots=512, max_new=256
    )
    assert clip.status is transcribe.ClipStatus.AUDIO_TOO_LONG
    assert (clip.text, clip.tokens, clip.bucket_seconds, clip.prefill_seconds) == (
        "",
        (),
        None,
        None,
    )
    assert not clip.transcribed
    assert log == [("features", 30 * 16_000 + 160)]  # 3001 frames: only the processor ran


def test_a_clip_without_an_audio_placeholder_is_refused_before_the_card() -> None:
    log = _Log()
    transcriber = _transcriber(log, processor=_Processor(log, silence=True))
    with pytest.raises(ValueError, match="no audio placeholder"):
        transcribe.transcribe_clip(transcriber, torch.ones(16_000), slots=512, max_new=4)
    assert log == [("features", 16_000)]


def test_a_placeholder_count_that_is_not_the_encoders_is_refused() -> None:
    log = _Log()
    transcriber = _transcriber(log, processor=_Processor(log, extra_placeholders=1))
    with pytest.raises(RuntimeError, match=r"14 audio placeholders.*13"):
        transcribe.transcribe_clip(transcriber, torch.ones(16_000), slots=512, max_new=4)
    assert not any(entry[0] in {"place", "begin"} for entry in log)


def test_the_audio_span_is_one_contiguous_run_of_placeholders() -> None:
    assert transcribe.audio_span(_prompt(4), _PLACEHOLDER) == (3, 7)
    with pytest.raises(ValueError, match="no audio placeholder"):
        transcribe.audio_span(_prompt(0), _PLACEHOLDER)
    with pytest.raises(ValueError, match="contiguous"):
        transcribe.audio_span((*_prompt(2), _PLACEHOLDER), _PLACEHOLDER)


class _SilenceProcessor:
    def __init__(self, placeholders: int) -> None:
        self.placeholders = placeholders

    def apply_transcription_request(
        self, audio: list[Any], language: list[str]
    ) -> dict[str, torch.Tensor]:
        del language
        frames = len(audio[0]) // 160
        return {
            "input_ids": torch.tensor([_prompt(self.placeholders)]),
            "input_features": torch.zeros(1, 128, frames),
            "input_features_mask": torch.ones(1, frames, dtype=torch.long),
        }


def test_a_bucket_layout_is_the_prompt_on_silence_and_refuses_one_without_audio() -> None:
    layout = transcribe.bucket_layout(_SilenceProcessor(130), _PLACEHOLDER, 10)
    assert layout == _layout(1000)
    with pytest.raises(ValueError, match="no audio placeholder"):
        transcribe.bucket_layout(_SilenceProcessor(0), _PLACEHOLDER, 10)


def test_clips_run_in_order_of_length_and_come_back_in_the_order_given() -> None:
    log = _Log()
    lengths = (25, 3, 12, 30, 7, 31, 18)  # seconds; 31 is longer than every bucket
    audio = [torch.ones(16_000 * seconds) for seconds in lengths]
    clips = transcribe.transcribe_all(_transcriber(log), audio, slots=512, max_new=256)
    assert tuple(round(clip.audio_seconds) for clip in clips) == lengths
    assert [clip.bucket_seconds for clip in clips] == [30, 10, 20, 30, 10, None, 20]
    order = [entry[1] for entry in log if entry[0] == "graph_for"]
    assert order == [1000, 1000, 2000, 2000, 3000, 3000]
    captured = [clip.capture_seconds > 0 for clip in clips]
    # The first clip of each bucket in length order captured it: 3 s, 12 s and 25 s.
    assert captured == [True, True, True, False, False, False, False]


def _kinds(log: _Log) -> list[tuple[object, ...]]:
    """Return the log without the processor's and the synchronisations' entries."""
    return [entry for entry in log if entry[0] not in {"features", "synchronize"}]


def test_clips_are_decoded_streams_at_a_time_in_length_order() -> None:
    log = _Log()
    lengths = (25, 3, 12, 30, 7, 31, 18)  # seconds; 31 is longer than every bucket
    audio = [torch.ones(16_000 * seconds) for seconds in lengths]
    # Each stream its own script: stream 0 ends at its 2nd token, stream 1 at its 4th, and
    # stream 2 never does, so it runs to the slots its prompt leaves or to --max-new.
    scripts = {0: (5, 99), 1: (5, 6, 7, 99), 2: (5,) * 300}
    transcriber = _transcriber(log, tokens=scripts, streams=3)
    clips = transcribe.transcribe_all(transcriber, audio, slots=512, max_new=256)
    # In length order: 3, 7, 12 s; then 18, 25, 30 s; then 31 s alone, which is too long.
    batches = [clip.batch.index if clip.batch else None for clip in clips]
    assert batches == [1, 0, 0, 1, 0, None, 1]
    assert [clip.stream for clip in clips] == [1, 0, 2, 2, 1, None, 0]
    assert [len(clip.tokens) for clip in clips] == [4, 2, 256, 105, 4, 0, 2]
    assert [clip.ended_at_step for clip in clips] == [4, 2, 256, 105, 4, None, 2]
    statuses = [str(clip.status) for clip in clips]
    assert statuses == [
        "ended",
        "ended",
        "max_new",
        "slots_full",
        "ended",
        "audio_too_long",
        "ended",
    ]
    # One Batch per decode, shared by its clips: the longest stream sets its length.
    first, second = clips[1].batch, clips[0].batch
    assert first is clips[4].batch is clips[2].batch
    assert second is clips[3].batch is clips[6].batch
    assert (first.clips, first.longest, second.clips, second.longest) == (3, 256, 3, 105)
    # The second batch straddles two buckets: its clips are prefilled one after another,
    # switching graphs where the bucket changes, each into its stream, before it decodes.
    # 18 s: 234 audio tokens, 252 prompt tokens; 25 s: 325 and 343; 30 s: 390 and 408.
    second_batch = _kinds(log)[_kinds(log).index(("decode", (256, 256, 256), 8)) + 1 :]
    assert second_batch == [
        ("graph_for", 2000),
        ("run", 2000, (128, 1800), 1800),
        ("place", 0, 251),
        ("begin", 0, 3, 251),
        ("graph_for", 3000),
        ("run", 3000, (128, 2500), 2500),
        ("place", 1, 342),
        ("begin", 1, 3, 342),
        ("graph_for", 3000),
        ("run", 3000, (128, 3000), 3000),
        ("place", 2, 407),
        ("begin", 2, 3, 407),
        ("decode", (256, 170, 105), 8),
    ]
    # The 31 s clip ran nothing on the card: no third decode.
    assert sum(entry[0] == "decode" for entry in log) == 2


def test_a_smaller_last_batch_idles_the_streams_it_does_not_use() -> None:
    log = _Log()
    audio = [torch.ones(16_000 * seconds) for seconds in (4, 1, 3, 2)]
    clips = transcribe.transcribe_all(_transcriber(log, streams=3), audio, slots=512, max_new=4)
    assert [clip.batch.index for clip in clips if clip.batch] == [1, 0, 0, 0]
    assert [clip.stream for clip in clips] == [0, 0, 2, 1]
    decodes = [entry for entry in log if entry[0] in {"begin", "idle", "decode"}]
    assert [entry[:2] for entry in decodes] == [
        ("begin", 0),
        ("begin", 1),
        ("begin", 2),
        ("decode", (4, 4, 4)),
        ("begin", 0),  # the last batch: one clip; streams 1 and 2 must not run again
        ("idle", 1),
        ("idle", 2),
        ("decode", (4, 0, 0)),
    ]


def test_a_batch_larger_than_the_streams_is_refused_before_the_card() -> None:
    log = _Log()
    with pytest.raises(ValueError, match="a batch of 3 clips for 2 streams"):
        transcribe.transcribe_batch(
            _transcriber(log, streams=2), [torch.ones(16_000)] * 3, index=0, slots=512, max_new=4
        )
    assert log == []


def test_the_benchmark_takes_the_streams_as_the_example_does() -> None:
    assert wer_benchmark.parse_arguments(["--output", "w.json"]).streams == 16
    arguments = wer_benchmark.parse_arguments(["--output", "w.json", "--streams", "1"])
    assert arguments.streams == 1
    reference = ["--engine", "reference", "--streams", "1", "--output", "w.json"]
    assert wer_benchmark.parse_arguments(reference).streams == 1
    for argv in (["--streams", "0"], ["--streams", "33"], ["--engine", "reference"]):
        with pytest.raises(SystemExit):
            wer_benchmark.parse_arguments([*argv, "--output", "w.json"])


def test_the_benchmark_takes_read_every_with_the_engines_default() -> None:
    arguments = wer_benchmark.parse_arguments(["--output", "wer.json"])
    assert arguments.read_every == transcribe.READ_EVERY == 8
    assert (
        wer_benchmark.parse_arguments(["--output", "w.json", "--read-every", "16"]).read_every == 16
    )
    with pytest.raises(SystemExit):
        wer_benchmark.parse_arguments(["--output", "w.json", "--read-every", "0"])


def test_the_benchmark_takes_the_buckets_as_the_example_does() -> None:
    assert wer_benchmark.parse_arguments(["--output", "w.json"]).buckets == (10, 20, 30)
    arguments = wer_benchmark.parse_arguments(["--output", "w.json", "--buckets", "15", "35"])
    assert arguments.buckets == (15, 35)
    for buckets in ([], ["20", "10"], ["0"]):
        with pytest.raises(SystemExit):
            wer_benchmark.parse_arguments(["--output", "w.json", "--buckets", *buckets])


def test_the_benchmark_loads_the_example_once_and_not_the_decode_step_benchmark() -> None:
    # Every module body run while loading the benchmark, by file name, from a fresh process.
    source = """
        import importlib.util
        import sys
        from pathlib import Path

        ran = []
        def hook(event, args):
            if event == "exec":
                ran.append(Path(getattr(args[0], "co_filename", "")).name)
        sys.addaudithook(hook)
        spec = importlib.util.spec_from_file_location("_wer", "benchmarks/qwen3_asr_wer.py")
        spec.loader.exec_module(importlib.util.module_from_spec(spec))
        print(" ".join(ran))
    """
    result = subprocess.run(  # noqa: S603 - fixed interpreter and test-owned source
        [sys.executable, "-c", textwrap.dedent(source)],
        check=False,
        capture_output=True,
        text=True,
        timeout=300,
        cwd=_ROOT,
    )
    assert result.returncode == 0, result.stderr
    ran = result.stdout.split()
    assert "decoder_step.py" not in ran
    names = ("transcribe.py", "engine.py", "decode_kernels.py", "prefill.py", "reference_audio.py")
    for name in names:
        assert ran.count(name) == 1, (name, ran)
    # engine.py and prefill.py each load reference.py by path, and neither is a package.
    assert ran.count("reference.py") == 2, ran


def test_word_error_rate_normalises_exactly_as_the_mac_benchmark_does() -> None:
    normalise = wer_benchmark.normalise
    assert normalise("Mr. Quilter's  BOOK, 1st-rate!\n") == "mr quilter's book st rate"
    assert normalise("") == ""
    assert normalise("...") == ""
    assert wer_benchmark.NORMALISATION == (
        're.sub(r"[^a-z\' ]+", " ", text.lower()).split(), joined by single spaces; '
        "then jiwer.wer(references, hypotheses) over the whole set"
    )


def test_a_clip_not_transcribed_counts_as_every_word_missed_and_is_counted() -> None:
    references = ["MISTER QUILTER IS HERE", "NOR IS HE", "IT IS"]
    clips = [
        _clip(text="Mister Quilter is here."),
        _too_long(),
        _clip(status=transcribe.ClipStatus.SLOTS_FULL, text="It"),
    ]
    normalised = wer_benchmark.wer_texts(references, clips)
    assert normalised == (
        ("mister quilter is here", "nor is he", "it is"),
        ("mister quilter is here", "", "it"),
    )
    counts = wer_benchmark.ClipCounts.of(clips)
    assert counts == wer_benchmark.ClipCounts(clips=3, not_transcribed=1, cut_short=1)
    with pytest.raises(ValueError, match="3 references for 2 clips"):
        wer_benchmark.wer_texts(references, clips[:2])


def test_no_module_in_the_example_directory_is_named_kernels() -> None:
    # Running a script from examples/qwen3_asr puts that directory first on sys.path, and
    # transformers imports the optional package ``kernels`` whenever it can find one. A file
    # named kernels.py here would be imported in its place and break every transformers import.
    names = {path.stem for path in (_ROOT / "examples/qwen3_asr").glob("*.py")}
    names |= {path.name for path in (_ROOT / "examples/qwen3_asr").iterdir() if path.is_dir()}
    assert "transcribe" in names
    assert "kernels" not in names


def test_the_summary_sums_each_batch_once_and_divides_totals_by_totals() -> None:
    # Two batches: 16 steps for 10 + 6 tokens (longest 10), 0.26 s; 8 steps for 8, 0.14 s.
    first = _batch(index=0, clips=2, steps=16, longest=10, decode_seconds=0.26, launches=3200)
    second = _batch(index=1, clips=1, steps=8, longest=8, decode_seconds=0.14, launches=1600)
    clips = [
        _clip(tokens=tuple(range(10)), batch=first, stream=0),
        _clip(tokens=tuple(range(8)), batch=second, stream=0),
        _clip(tokens=tuple(range(6)), batch=first, stream=1),
        _too_long(),
    ]
    assert wer_benchmark.batches_of(clips) == (first, second)
    totals = wer_benchmark.DecodeTotals.of(clips)
    assert (totals.batches, totals.steps, totals.tokens, totals.steps_past_end) == (2, 24, 24, 6)
    assert totals.seconds == pytest.approx(0.4)  # each batch once, not once per clip
    assert totals.ms_per_decode_step == pytest.approx(400 / 24)
    assert totals.ms_per_token == pytest.approx(400 / 24)
    assert totals.steps_past_end_per_batch == pytest.approx(3.0)
    assert totals.launches_per_decode_step == 200
    nothing = wer_benchmark.DecodeTotals.of([_too_long()])
    assert (nothing.batches, nothing.ms_per_token, nothing.steps_past_end_per_batch) == (
        0,
        None,
        None,
    )


def test_the_prefill_summary_counts_clips_and_captures_per_bucket() -> None:
    clips = [
        _clip(bucket_seconds=10, prefill_seconds=0.1, capture_seconds=2.0, copy_seconds=0.001),
        _clip(bucket_seconds=10, prefill_seconds=0.2, copy_seconds=0.003),
        _too_long(),
        _clip(bucket_seconds=30, prefill_seconds=0.6, capture_seconds=2.5, copy_seconds=0.002),
    ]
    totals = wer_benchmark.PrefillTotals.of((10, 20, 30), clips)
    assert totals.buckets == (
        wer_benchmark.BucketCount(seconds=10, clips=2, capture_seconds=2.0),
        wer_benchmark.BucketCount(seconds=20, clips=0, capture_seconds=0.0),
        wer_benchmark.BucketCount(seconds=30, clips=1, capture_seconds=2.5),
    )
    assert totals.prefill_seconds_median == pytest.approx(0.2)
    assert totals.prefill_seconds_mean == pytest.approx(0.3)
    assert totals.capture_seconds == pytest.approx(4.5)
    assert totals.copy_seconds_median == pytest.approx(0.002)
    assert totals.copy_seconds == pytest.approx(0.006)
    nothing = wer_benchmark.PrefillTotals.of((10,), [_too_long()])
    assert (nothing.prefill_seconds_median, nothing.prefill_seconds_mean) == (None, None)
    assert (nothing.copy_seconds_median, nothing.copy_seconds) == (None, 0)
