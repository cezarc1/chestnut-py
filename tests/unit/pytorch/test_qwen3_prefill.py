import importlib.util
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
import torch
import torch.nn.functional as F  # noqa: N812 - PyTorch convention

from chestnut_runtime import AmdElementwiseDType, gemv_kernel
from tests.unit.pytorch.test_generic_ops import _run
from tests.unit.pytorch.test_qwen3_engine import _ENGINE

if TYPE_CHECKING:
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


reference = _load("reference")
reference_audio = _load("reference_audio")
prefill = _load("prefill")

DECODER = reference.DecoderConfig(
    layers=2, hidden=64, intermediate=128, heads=4, kv_heads=2, head_dim=16, vocab=97, slots=48
)
# 100-frame chunks give 13 tokens each; n_window_infer 200 makes windows of 2 chunks.
AUDIO = reference_audio.AudioConfig(
    mel_bins=16,
    chunk_frames=100,
    channels=8,
    d_model=32,
    layers=2,
    heads=4,
    ffn=64,
    n_window_infer=200,
    positions=13,
    output_size=DECODER.hidden,
)
_FRAMES = 300  # 39 audio tokens in windows (26, 13)
_AUDIO_TOKENS = 39
_PLACEHOLDER = 7
# Three text tokens, the audio placeholders, then four text tokens: 46 tokens, 45 in the cache.
_TOKENS = (11, 52, 3, *(_PLACEHOLDER,) * _AUDIO_TOKENS, 60, 23, 89, 41)


def _layout(
    tokens: tuple[int, ...] = _TOKENS, first: int = 3, last: int = 3 + _AUDIO_TOKENS
) -> Any:  # noqa: ANN401 - prefill.py is loaded by path
    return prefill.PromptLayout(tokens=tokens, audio_first=first, audio_last=last, frames=_FRAMES)


def _modules() -> Any:  # noqa: ANN401 - prefill.PrefillModules, loaded by path
    encoder = reference_audio.ReferenceAudioEncoder(AUDIO)
    projector = reference_audio.ReferenceProjector(AUDIO)
    decoder = reference.ReferenceDecoder(DECODER)
    reference_audio.randomize_(encoder, _SEED)
    reference_audio.randomize_(projector, _SEED + 1)
    reference.randomize_(decoder, _SEED + 2)
    return prefill.PrefillModules(encoder, projector, decoder)


def _caches(fill: float = 0.0) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    shape = (DECODER.slots, DECODER.kv_heads, DECODER.head_dim)

    def one() -> list[torch.Tensor]:
        return [torch.full(shape, fill) for _ in range(DECODER.layers)]

    return one(), one()


def _features(seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(AUDIO.mel_bins, _FRAMES, generator=generator)


def test_layout_refuses_a_span_outside_the_prompt_or_holding_its_last_token() -> None:
    n = len(_TOKENS)
    layout = _layout()
    assert (layout.audio_first, layout.audio_last, layout.frames) == (3, 42, _FRAMES)
    layout.check(AUDIO)
    for first, last in ((-1, 38), (3, n + 1), (10, 9)):
        with pytest.raises(ValueError, match="inside the prompt"):
            _layout(first=first, last=last)
    # Ending the span at the prompt's end puts the last position in it: the first decode step
    # consumes that token, so it must be text.
    with pytest.raises(ValueError, match="last position"):
        _layout(tokens=_TOKENS[:-4], first=3, last=n - 4)


def test_layout_refuses_a_span_that_is_not_the_encoders_token_count() -> None:
    for last in (3 + _AUDIO_TOKENS - 1, 3 + _AUDIO_TOKENS + 1):
        layout = _layout(last=last)
        with pytest.raises(ValueError, match=f"{_AUDIO_TOKENS} audio tokens"):
            layout.check(AUDIO)
    wrong_frames = prefill.PromptLayout(tokens=_TOKENS, audio_first=3, audio_last=42, frames=250)
    with pytest.raises(ValueError, match="multiple of 100"):
        wrong_frames.check(AUDIO)


@torch.inference_mode()
def test_run_embeddings_is_the_causal_pass_of_run() -> None:
    decoder = _modules().decoder
    tokens = torch.tensor(_TOKENS[:20])
    n = tokens.shape[0]
    cos, sin = reference.rope_tables(DECODER, n, torch.float32, "cpu")
    mask = torch.full((n, n), torch.finfo(torch.float32).min).triu(1)
    expected = decoder._run(tokens)
    actual = decoder.run_embeddings(
        F.embedding(tokens, decoder.embed_tokens.weight), cos, sin, mask
    )
    assert torch.equal(actual[0], expected[0])
    for got, want in zip((*actual[1], *actual[2]), (*expected[1], *expected[2]), strict=True):
        assert torch.equal(got, want)


def test_layout_gives_a_clips_prompt_with_its_own_audio_token_count() -> None:
    layout = _layout()
    assert layout.tokens_for(_AUDIO_TOKENS) == _TOKENS
    assert layout.tokens_for(2) == (11, 52, 3, _PLACEHOLDER, _PLACEHOLDER, 60, 23, 89, 41)
    for count in (0, _AUDIO_TOKENS + 1):
        with pytest.raises(ValueError, match="audio tokens"):
            layout.tokens_for(count)


def _expected_cache(
    modules: Any,  # noqa: ANN401 - prefill.PrefillModules, loaded by path
    audio: torch.Tensor,
) -> tuple[int, list[torch.Tensor]]:
    """Return the true prompt's cache length and keys and values.

    Its embeddings with ``audio`` in its placeholders' rows, then the reference decoder's
    ``load_prompt`` on them (its causal pass, from embeddings).
    """
    tokens = _layout().tokens_for(audio.shape[0])
    length = len(tokens) - 1
    weight = modules.decoder.embed_tokens.weight
    text = F.embedding(torch.tensor(tokens[:length]), weight)
    x = torch.cat((text[:3], audio, text[3 + audio.shape[0] :]))
    assert x.shape == (length, DECODER.hidden)
    cos, sin = reference.rope_tables(DECODER, length, torch.float32, "cpu")
    mask = torch.full((length, length), torch.finfo(torch.float32).min).triu(1)
    _, keys, values = modules.decoder.run_embeddings(x, cos, sin, mask)
    return length, [*keys, *values]


@torch.inference_mode()
def test_eager_prefill_writes_the_reference_cache_of_its_embeddings() -> None:
    modules = _modules()
    encoder, projector = modules.encoder, modules.projector
    sentinel = 123.0
    keys, values = _caches(sentinel)
    forward = prefill.PrefillForward(modules, _layout(), keys, values)
    rows = len(_TOKENS) - 1
    assert (forward.rows, forward.last_token) == (rows, _TOKENS[-1])

    for seed in (_SEED, _SEED + 1):  # a second input must not reuse the first one's audio
        features = _features(seed)
        assert forward.set_clip(features, _FRAMES) == rows
        forward.run()
        length, expected = _expected_cache(modules, projector(encoder(features)))
        assert length == rows
        for got, want in zip((*keys, *values), expected, strict=True):
            assert torch.equal(got[:length], want)
            # Slots from the length on are the first step's and later: the prefill leaves them.
            assert bool((got[length:] == sentinel).all())


@pytest.mark.parametrize(
    ("valid_frames", "audio_tokens"),
    [(200, 26), (100, 13), (300, 39)],  # a wholly invalid window; a partly valid one; full
)
@torch.inference_mode()
def test_a_shorter_clip_caches_its_true_prompt_and_finite_garbage_after_it(
    valid_frames: int, audio_tokens: int
) -> None:
    modules = _modules()
    encoder, projector = modules.encoder, modules.projector
    sentinel = 123.0
    keys, values = _caches(sentinel)
    forward = prefill.PrefillForward(modules, _layout(), keys, values)
    features = _features(_SEED)[:, :valid_frames]  # the processor's: whole chunks, no padding
    length = forward.set_clip(features, valid_frames)
    forward.run()
    # Whole chunks, so the model on the clip as it is is the encoder on the shorter features.
    expected_length, expected = _expected_cache(modules, projector(encoder(features)))
    assert length == expected_length == 3 + audio_tokens + 4 - 1
    for got, want in zip((*keys, *values), expected, strict=True):
        torch.testing.assert_close(got[:length], want, rtol=0, atol=1e-5)
        # The graph writes every row of the bucket: the true prompt, then the invalid audio.
        assert bool(torch.isfinite(got[: forward.rows]).all())
        assert bool((got[forward.rows :] == sentinel).all())


# 100 frames mask part of the first window and none of the second, 250 the reverse. After
# (100, 250) the larger clip overwrites every frame the smaller wrote, so that order alone
# cannot see a stale feature tail: after (250, 100) the frames from 100 on must be zeros again.
@pytest.mark.parametrize(("first", "second"), [(100, 250), (250, 100)])
@torch.inference_mode()
def test_a_clip_leaves_nothing_of_the_clip_before_it(first: int, second: int) -> None:
    features = _features(_SEED)

    def cache_after(valid_frames: tuple[int, ...]) -> list[torch.Tensor]:
        keys, values = _caches()
        forward = prefill.PrefillForward(_modules(), _layout(), keys, values)
        for frames in valid_frames:
            forward.set_clip(features[:, :frames], frames)
            forward.run()
        return [*keys, *values]

    for got, want in zip(cache_after((first, second)), cache_after((second,)), strict=True):
        assert torch.equal(got, want)


@torch.inference_mode()
def test_eager_prefill_refuses_inputs_it_cannot_place() -> None:
    modules = _modules()
    layout = _layout()
    keys, values = _caches()
    # As many slots as cached tokens leaves none for the first step.
    full = [torch.zeros(len(_TOKENS) - 1, DECODER.kv_heads, DECODER.head_dim)] * DECODER.layers
    refused = [
        (layout, keys[:1], values, "2 layers"),
        (layout, keys, [v[:, :1] for v in values], "shape"),
        (layout, keys, [v.double() for v in values], "dtype"),
        (layout, full, full, "slot"),
        (_layout(tokens=(*_TOKENS[:-1], DECODER.vocab)), keys, values, "vocab"),
        (_layout(tokens=(-1, *_TOKENS[1:])), keys, values, "vocab"),
        (_layout(last=3 + _AUDIO_TOKENS - 1), keys, values, "audio tokens"),
    ]
    for bad_layout, bad_keys, bad_values, message in refused:
        with pytest.raises(ValueError, match=message):
            prefill.PrefillForward(modules, bad_layout, bad_keys, bad_values)

    forward = prefill.PrefillForward(modules, layout, keys, values)
    for features, valid_frames, message in (
        (torch.zeros(AUDIO.mel_bins, _FRAMES + 100), 300, "features"),  # longer than the bucket
        (torch.zeros(AUDIO.mel_bins + 1, _FRAMES), 300, "features"),
        (torch.zeros(AUDIO.mel_bins, 200), 201, "valid frames"),  # more than the features hold
        (torch.zeros(AUDIO.mel_bins, 200), 0, "valid frames"),
    ):
        with pytest.raises(ValueError, match=message):
            forward.set_clip(features, valid_frames)


def test_begin_sets_the_state_without_touching_the_caches() -> None:
    try:
        gemv_kernel(AmdElementwiseDType.BF16)
    except Exception as error:  # noqa: BLE001 - any loader or device-library failure skips
        pytest.skip(f"COMGR cannot compile gfx1200 kernels here: {error}")
    _run(
        _ENGINE
        + """
generator = torch.Generator().manual_seed(3)
keys, values = caches(5, generator)
b = engine.buffers
for target, cache in zip(b.keys + b.values, keys + values):
    target[0, :5].copy_(cache)
b.state.copy_(torch.tensor([[7, 9, 3, 1]], dtype=torch.int32))  # a done flag from a decode
engine.begin(0, 41, 5)
assert b.state.cpu().tolist() == [[41, 5, 0, 0]]
for i in range(config.layers):
    assert torch.equal(b.keys[i][0, :5].cpu(), keys[i])
    assert torch.equal(b.values[i][0, :5].cpu(), values[i])
stepped, SCRIPTS[0] = engine, [1] * MAX_NEW  # the host model of a step, from the fixture
assert engine.decode(2, read_every=1) == ((1, 1),)
assert replays() == 2
engine.begin(0, 41, 5)
for arguments, message in [
    ((0, 1, 32), "length"),
    ((0, 1, -1), "length"),
    ((0, -1, 3), "token"),
    ((0, config.vocab, 3), "token"),
    ((1, 1, 3), "stream"),
]:
    with pytest.raises(ValueError, match=message):
        engine.begin(*arguments)
assert replays() == 2
"""
    )


class _CaptureFailedError(Exception):
    pass


@pytest.mark.parametrize("failure", ["forward", "capture", "synchronize"])
@torch.inference_mode()
def test_a_failed_capture_resets_the_half_captured_graph(
    failure: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[str] = []

    class _Graph:
        def __enter__(self) -> None:
            calls.append("capture")

        def __exit__(self, *_: object) -> None:
            if failure == "capture":  # as a capture refusing an operation does
                raise _CaptureFailedError

        def reset(self) -> None:
            calls.append("reset")

    def synchronize() -> None:
        calls.append("synchronize")
        if failure == "synchronize" and "capture" in calls:
            raise _CaptureFailedError

    def forward_fails(_forward: Any) -> None:  # noqa: ANN401 - prefill.PrefillForward
        calls.append("forward")
        raise _CaptureFailedError  # as an operation the forward runs inside the capture

    monkeypatch.setattr(torch.accelerator, "Graph", _Graph)
    monkeypatch.setattr(torch.accelerator, "synchronize", synchronize)
    if failure == "forward":
        monkeypatch.setattr(prefill.PrefillForward, "run", forward_fails)
    keys, values = _caches()
    with pytest.raises(_CaptureFailedError):
        prefill.PrefillGraph(_modules(), _layout(), keys, values)
    during = ["forward"] if failure == "forward" else []
    after = ["synchronize"] if failure == "synchronize" else []
    assert calls == ["capture", *during, *after, "reset"]


@torch.inference_mode()
def test_a_graph_runs_the_forward_once_under_capture_and_writes_only_its_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    capturing: list[bool] = []
    runs: list[bool] = []  # one entry per forward run: whether a capture was under way

    class _Graph:
        def __enter__(self) -> None:
            capturing.append(True)

        def __exit__(self, *_: object) -> None:
            capturing.clear()

        def reset(self) -> None:
            pass

    run = prefill.PrefillForward.run

    def counted(forward: Any) -> None:  # noqa: ANN401 - prefill.PrefillForward, loaded by path
        runs.append(bool(capturing))
        run(forward)

    monkeypatch.setattr(torch.accelerator, "Graph", _Graph)
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: None)
    monkeypatch.setattr(prefill.PrefillForward, "run", counted)
    sentinel = 123.0
    keys, values = _caches(sentinel)
    modules = _modules()
    graph = prefill.PrefillGraph(modules, _layout(), keys, values)
    # No eager run: the captured run is the only one, and it compiles the kernels.
    assert runs == [True]
    assert graph.build_seconds > 0
    # The fake capture ran the forward on the host: the prefill of all-zero features filling
    # the bucket, in slots 0..rows-1 and nowhere else.
    features = torch.zeros(AUDIO.mel_bins, _FRAMES)
    length, expected = _expected_cache(modules, modules.projector(modules.encoder(features)))
    assert length == graph.rows
    for got, want in zip((*keys, *values), expected, strict=True):
        assert torch.equal(got[:length], want)
        assert bool((got[length:] == sentinel).all())
