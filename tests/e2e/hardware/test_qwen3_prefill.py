import importlib.util
import time
import traceback
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
import torch

from chestnut_py import register_device
from chestnut_runtime import MemoryContext

if TYPE_CHECKING:
    from collections.abc import Callable
    from types import ModuleType

_EXAMPLE = Path(__file__).resolve().parents[3] / "examples/qwen3_asr"
_SEED = 20261218


def _load(name: str) -> "ModuleType":
    spec = importlib.util.spec_from_file_location(f"_qwen3_{name}", _EXAMPLE / f"{name}.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


reference_audio = _load("reference_audio")
reference = _load("reference")
engine_module = _load("engine")
prefill = _load("prefill")
# 100-frame chunks give 13 tokens each; n_window_infer 200 makes windows of 2 chunks.
_SMALL = reference_audio.AudioConfig(
    mel_bins=16,
    chunk_frames=100,
    channels=8,
    d_model=32,
    layers=2,
    heads=4,
    ffn=64,
    n_window_infer=200,
    positions=13,
    output_size=48,
)
_FRAMES = 500  # 65 tokens in windows (26, 26, 13)


def _on_device(body: "Callable[[MemoryContext], None]") -> None:
    with MemoryContext.open() as context:
        register_device(context)
        failure = None
        # Format failures as text so traceback frames do not retain device tensors across close().
        try:
            body(context)
        except Exception:  # noqa: BLE001 - re-raised below without the frames
            failure = traceback.format_exc()
        if failure is not None:
            raise AssertionError(failure)


def _modules() -> tuple[Any, Any]:
    encoder = reference_audio.ReferenceAudioEncoder(_SMALL)
    projector = reference_audio.ReferenceProjector(_SMALL)
    reference_audio.randomize_(encoder, _SEED)
    reference_audio.randomize_(projector, _SEED + 1)
    return encoder.to(torch.bfloat16), projector.to(torch.bfloat16)


def _features(seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(_SMALL.mel_bins, _FRAMES, generator=generator).to(torch.bfloat16)


def test_replayed_audio_encoder_matches_eager_and_cpu_bf16() -> None:
    def body(context: MemoryContext) -> None:
        del context
        first, second = _features(_SEED), _features(_SEED + 1)
        with torch.inference_mode():
            # CPU: BF16, and FP32 holding the same BF16 values (exact), to measure rounding.
            cpu_encoder, cpu_projector = _modules()
            cpu_bf16 = cpu_projector(cpu_encoder(second)).float()
            exact = cpu_projector.float()(cpu_encoder.float()(second.float()))

            encoder, projector = (module.to("chestnut") for module in _modules())
            static_features = first.to("chestnut")
            graph = torch.accelerator.Graph()
            with graph:
                static_output = projector(encoder(static_features))
            static_features.copy_(second.to("chestnut"))
            graph.replay()
            replayed = static_output.cpu()
            eager = projector(encoder(second.to("chestnut"))).cpu()
            graph.reset()
            del encoder, projector, static_features, static_output

        assert eager.shape == (reference_audio.audio_tokens(_SMALL, _FRAMES), _SMALL.output_size)
        assert torch.equal(replayed, eager), "the replayed graph differs from the eager forward"
        # BF16 keeps 8 significant bits and rounds every intermediate, so CPU BF16 is itself
        # some distance from the FP32 result on the same values. If the device's BF16 is no
        # further than that from FP32, the two BF16 runs are within twice that distance.
        cpu_error = (cpu_bf16 - exact).abs().max().item()
        difference = (eager.float() - cpu_bf16).abs().max().item()
        print(  # noqa: T201 - the measurement is this test's output
            f"audio encoder + projector: device vs CPU BF16 max |diff| {difference:.4f}, "
            f"CPU BF16 vs FP32 {cpu_error:.4f}, largest |value| {exact.abs().max().item():.4f}"
        )
        torch.testing.assert_close(eager.float(), cpu_bf16, rtol=0, atol=2 * cpu_error)

    _on_device(body)


# The prefill tests: the small audio encoder above, projecting to a small decoder's width.
_DECODER = reference.DecoderConfig(
    layers=2, hidden=64, intermediate=128, heads=4, kv_heads=2, head_dim=16, vocab=97, slots=64
)
_AUDIO = reference_audio.AudioConfig(
    mel_bins=16,
    chunk_frames=100,
    channels=8,
    d_model=32,
    layers=2,
    heads=4,
    ffn=64,
    n_window_infer=200,
    positions=13,
    output_size=_DECODER.hidden,
)
_STEPS = 12
_BUCKETS = (200, 300)  # 26 and 39 audio tokens: prompts of 33 and 46 tokens


def _layout(frames: int) -> Any:  # noqa: ANN401 - prefill.py is loaded by path
    """Three text tokens, the audio placeholders, four text tokens."""
    audio = reference_audio.audio_tokens(_AUDIO, frames)
    tokens = (11, 52, 3, *(7,) * audio, 60, 23, 89, 41)
    return prefill.PromptLayout(tokens=tokens, audio_first=3, audio_last=3 + audio, frames=frames)


def _bucket_features(frames: int, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(_AUDIO.mel_bins, frames, generator=generator)


def _setup() -> tuple[Any, Any]:
    """BF16 modules with random weights on the device, and a decode engine on the decoder."""
    encoder = reference_audio.ReferenceAudioEncoder(_AUDIO)
    projector = reference_audio.ReferenceProjector(_AUDIO)
    decoder = reference.ReferenceDecoder(_DECODER)
    reference_audio.randomize_(encoder, _SEED)
    reference_audio.randomize_(projector, _SEED + 1)
    reference.randomize_(decoder, _SEED + 2)
    on_device = [
        m.to(torch.bfloat16).to("chestnut").requires_grad_(False)
        for m in (encoder, projector, decoder)
    ]
    modules = prefill.PrefillModules(*on_device)
    weights = engine_module.DecoderWeights.from_reference(modules.decoder)
    return modules, engine_module.DecodeEngine(weights, _DECODER, 16, streams=2)


def _staging(engine: Any) -> tuple[Any, Any]:  # noqa: ANN401 - loaded by path
    """Return the engine's staging cache, per layer: where every prefill here writes."""
    return engine.staging.keys, engine.staging.values


def _cache(engine: Any, length: int, stream: int = 0) -> list[torch.Tensor]:  # noqa: ANN401 - loaded by path
    """Return the prompt slots of one stream's key and value caches, on the host."""
    caches = engine.buffers.keys + engine.buffers.values
    return [cache[stream, :length].cpu() for cache in caches]


def _eager(
    modules: Any,  # noqa: ANN401 - loaded by path
    engine: Any,  # noqa: ANN401 - loaded by path
    frames: int,
    features: torch.Tensor,
    valid_frames: int | None = None,
) -> list[torch.Tensor]:
    """Run the bucket's prefill eagerly into stream 0's caches; return every row it wrote."""
    forward = prefill.PrefillForward(modules, _layout(frames), *_staging(engine))
    forward.set_clip(features, features.shape[1] if valid_frames is None else valid_frames)
    forward.run()
    engine.place(0, forward.rows)
    return _cache(engine, forward.rows)


def _scribble(engine: Any) -> None:  # noqa: ANN401 - loaded by path
    """Overwrite the caches, so a result read after a replay is the replay's own."""
    engine.buffers.caches.fill_(3.0)
    engine.buffers.staging.fill_(3.0)


def _assert_same(got: list[torch.Tensor], want: list[torch.Tensor], what: str) -> None:
    for index, (g, w) in enumerate(zip(got, want, strict=True)):
        assert torch.equal(g, w), f"{what}: cache {index} differs"


def _replay_ms(graph: Any, engine: Any, features: torch.Tensor) -> float:  # noqa: ANN401 - loaded by path
    """Replay the graph into the staging cache, timed; then place it in stream 0."""
    torch.accelerator.synchronize()
    started = time.perf_counter()
    graph.run(features, features.shape[1])
    torch.accelerator.synchronize()
    elapsed = (time.perf_counter() - started) * 1e3
    engine.place(0, graph.rows)
    return elapsed


def test_replayed_prefill_then_decode_matches_eager_prefill_then_decode() -> None:
    def body(context: MemoryContext) -> None:
        del context
        frames = _BUCKETS[0]
        features = _bucket_features(frames, _SEED)
        modules, engine = _setup()
        graph = prefill.PrefillGraph(modules, _layout(frames), *_staging(engine))
        try:
            eager_cache = _eager(modules, engine, frames, features)
            engine.begin(0, graph.last_token, graph.rows)
            (eager_tokens, _) = engine.decode(_STEPS)

            _scribble(engine)
            replay_ms = _replay_ms(graph, engine, features)
            replayed_cache = _cache(engine, graph.rows)
            engine.begin(0, graph.last_token, graph.rows)
            (replayed_tokens, _) = engine.decode(_STEPS)
        finally:
            graph.reset()

        assert graph.rows == len(_layout(frames).tokens) - 1 == 32
        assert len(eager_tokens) == _STEPS
        _assert_same(replayed_cache, eager_cache, "replayed vs eager prefill")
        assert replayed_tokens == eager_tokens
        print(  # noqa: T201 - the measurement is this test's output
            f"prefill, {frames}-frame bucket: build {graph.build_seconds:.2f} s, "
            f"replay {replay_ms:.1f} ms; tokens {replayed_tokens}"
        )

    _on_device(body)


_FIRST_REPLAY_BUCKET = 400  # 52 audio tokens, 58 rows: no other test here runs this bucket


def test_the_first_replay_of_a_fresh_graph_is_the_eager_prefill() -> None:
    def body(context: MemoryContext) -> None:
        del context
        frames = _FIRST_REPLAY_BUCKET
        features = _bucket_features(frames, _SEED + frames)
        modules, engine = _setup()
        # The build is this bucket's first forward in the process, and the replay right after
        # it is the graph's first: nothing of this bucket ran eagerly before either.
        graph = prefill.PrefillGraph(modules, _layout(frames), *_staging(engine))
        try:
            _scribble(engine)
            replay_ms = _replay_ms(graph, engine, features)
            replayed = _cache(engine, graph.rows)
        finally:
            graph.reset()
        eager = _eager(modules, engine, frames, features)

        assert graph.rows == len(_layout(frames).tokens) - 1 == 58
        _assert_same(replayed, eager, "first replay vs eager prefill")
        print(  # noqa: T201 - the measurement is this test's output
            f"prefill, {frames}-frame bucket: build {graph.build_seconds:.2f} s, "
            f"first replay {replay_ms:.1f} ms"
        )

    _on_device(body)


def test_one_captured_prefill_follows_its_features() -> None:
    def body(context: MemoryContext) -> None:
        del context
        frames = _BUCKETS[0]
        first, second = _bucket_features(frames, _SEED), _bucket_features(frames, _SEED + 1)
        modules, engine = _setup()
        graph = prefill.PrefillGraph(modules, _layout(frames), *_staging(engine))
        try:
            replayed = []
            for features in (first, second):
                _scribble(engine)
                assert graph.run(features, frames) == graph.rows
                engine.place(0, graph.rows)
                replayed.append(_cache(engine, graph.rows))
            eager = [_eager(modules, engine, frames, features) for features in (first, second)]
            replay_ms = _replay_ms(graph, engine, second)
        finally:
            graph.reset()

        _assert_same(replayed[0], eager[0], "first features")
        _assert_same(replayed[1], eager[1], "second features")
        # Keys and values from the audio rows on must differ: the replay read new features.
        assert not all(torch.equal(a, b) for a, b in zip(*replayed, strict=True))
        print(  # noqa: T201 - the measurement is this test's output
            f"prefill, {frames}-frame bucket: build {graph.build_seconds:.2f} s, "
            f"replay {replay_ms:.1f} ms"
        )

    _on_device(body)


def test_a_second_bucket_resets_the_first_and_the_first_recaptures() -> None:
    def body(context: MemoryContext) -> None:
        del context
        small, large = _BUCKETS
        small_features, large_features = (_bucket_features(f, _SEED + f) for f in _BUCKETS)
        modules, engine = _setup()
        layouts = {frames: _layout(frames) for frames in _BUCKETS}
        buckets = prefill.Prefill(modules, layouts, *_staging(engine))
        try:
            first = buckets.graph_for(small)
            assert buckets.graph_for(small) is first
            _scribble(engine)
            first.run(small_features, small)
            engine.place(0, first.rows)
            first_result = _cache(engine, first.rows)

            second = buckets.graph_for(large)
            with pytest.raises(ValueError, match="reset"):
                first.run(small_features, small)
            _scribble(engine)
            large_ms = _replay_ms(second, engine, large_features)
            second_result = _cache(engine, second.rows)

            again = buckets.graph_for(small)
            assert again is not first
            with pytest.raises(ValueError, match="reset"):
                second.run(large_features, large)
            _scribble(engine)
            small_ms = _replay_ms(again, engine, small_features)
            again_result = _cache(engine, again.rows)

            eager_small = _eager(modules, engine, small, small_features)
            eager_large = _eager(modules, engine, large, large_features)
        finally:
            buckets.reset()

        assert (first.rows, second.rows) == (32, 45)
        _assert_same(first_result, eager_small, "first bucket")
        _assert_same(second_result, eager_large, "second bucket")
        _assert_same(again_result, first_result, "first bucket, recaptured")
        for graph, frames, ms in ((second, large, large_ms), (again, small, small_ms)):
            print(  # noqa: T201 - the measurement is this test's output
                f"prefill, {frames}-frame bucket: build {graph.build_seconds:.2f} s, "
                f"replay {ms:.1f} ms"
            )

    _on_device(body)


def _clip_features(valid_frames: int, seed: int) -> torch.Tensor:
    """Return the processor's features for a clip as it is: whole chunks, zeros after."""
    chunks = -(-valid_frames // _AUDIO.chunk_frames)
    features = _bucket_features(chunks * _AUDIO.chunk_frames, seed)
    features[:, valid_frames:] = 0
    return features


def test_one_captured_prefill_replays_shorter_clips_as_eager_with_finite_garbage() -> None:
    def body(context: MemoryContext) -> None:
        del context
        frames = _BUCKETS[1]  # 39 audio tokens in windows (26, 13), 45 rows
        # 250 frames keep 33 tokens: the second window partly valid. 120 frames keep 16: the
        # first window partly valid, the second wholly invalid.
        clips = ((250, 33), (120, 16))
        modules, engine = _setup()
        graph = prefill.PrefillGraph(modules, _layout(frames), *_staging(engine))
        results = []
        try:
            for index, (valid_frames, _) in enumerate(clips):
                features = _clip_features(valid_frames, _SEED + index)
                eager_cache = _eager(modules, engine, frames, features, valid_frames)
                eager_length = len(_layout(frames).tokens_for(clips[index][1])) - 1
                engine.begin(0, graph.last_token, eager_length)
                (eager_tokens, _) = engine.decode(_STEPS)

                _scribble(engine)
                length = graph.run(features, valid_frames)
                engine.place(0, graph.rows)
                replayed_cache = _cache(engine, graph.rows)
                engine.begin(0, graph.last_token, length)
                (replayed_tokens, _) = engine.decode(_STEPS)
                results.append((length, eager_cache, replayed_cache, eager_tokens, replayed_tokens))
        finally:
            graph.reset()

        for (valid_frames, audio_tokens), result in zip(clips, results, strict=True):
            length, eager_cache, replayed_cache, eager_tokens, replayed_tokens = result
            assert length == 3 + audio_tokens + 4 - 1
            _assert_same(replayed_cache, eager_cache, f"{valid_frames} valid frames")
            for index, cache in enumerate(replayed_cache):
                assert bool(torch.isfinite(cache).all()), f"cache {index} has a non-finite row"
            assert len(replayed_tokens) == _STEPS
            assert replayed_tokens == eager_tokens
            print(  # noqa: T201 - the measurement is this test's output
                f"prefill, {frames}-frame bucket, {valid_frames} valid frames: length {length}; "
                f"tokens {replayed_tokens}"
            )
        # The two clips differ: the replay read each one's features, mask and row order.
        (_, first, *_), (_, second, *_) = results
        shared = min(result[0] for result in results)
        assert not all(
            torch.equal(a[:shared], c[:shared]) for a, c in zip(first, second, strict=True)
        )

    _on_device(body)


def test_a_capture_leaves_the_streams_already_placed_and_two_streams_decode_as_each_alone() -> None:
    def body(context: MemoryContext) -> None:
        small, large = _BUCKETS
        clips = ((small, _bucket_features(small, _SEED)), (large, _bucket_features(large, _SEED)))
        modules, engine = _setup()
        alone = []
        for frames, features in clips:  # each clip eagerly in stream 0, decoded alone
            cache = _eager(modules, engine, frames, features)
            engine.begin(0, _layout(frames).tokens[-1], len(cache[0]))
            (tokens, _) = engine.decode(_STEPS)
            alone.append((cache, tokens))

        _scribble(engine)
        layouts = {frames: _layout(frames) for frames in _BUCKETS}
        buckets = prefill.Prefill(modules, layouts, *_staging(engine))
        placed = []
        try:
            for stream, (frames, features) in enumerate(clips):
                # The second graph_for captures the large bucket: its construction overwrites
                # the staging cache, after stream 0 was placed.
                graph = buckets.graph_for(frames)
                length = graph.run(features, frames)
                before = context.stream_counters()
                engine.place(stream, length)
                context.synchronize()
                placed.append(context.stream_counters().diff(before))
                engine.begin(stream, graph.last_token, length)
        finally:
            buckets.reset()
        for stream, (cache, _) in enumerate(alone):
            _assert_same(_cache(engine, len(cache[0]), stream), cache, f"stream {stream}")
        together = engine.decode(_STEPS)
        assert list(together) == [tokens for _, tokens in alone]
        launches = [delta.launches for delta in placed]
        writes = [delta.usb_writes for delta in placed]
        print(  # noqa: T201 - the measurement is this test's output
            f"place: {launches} launches, {writes} USB writes per prompt; tokens {together}"
        )
        assert launches == [1, 1]  # every layer's keys and values in one copy

    _on_device(body)
