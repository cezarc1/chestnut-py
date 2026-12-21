import importlib.util
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import pytest
import torch
import torch.nn.functional as F  # noqa: N812 - PyTorch convention

if TYPE_CHECKING:
    from types import ModuleType

_REFERENCE_FILE = Path(__file__).resolve().parents[3] / "examples/qwen3_asr/reference_audio.py"
_SEED = 20261218


def _load_reference_audio() -> "ModuleType":
    spec = importlib.util.spec_from_file_location("_qwen3_reference_audio", _REFERENCE_FILE)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


reference_audio = _load_reference_audio()
# 100-frame chunks give 13 tokens each; n_window_infer 200 makes windows of 2 chunks (26 tokens).
SMALL = reference_audio.AudioConfig(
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
_FRAMES = 500  # 5 chunks, 65 tokens, windows (26, 26, 13)


def _encoder(seed: int = _SEED) -> Any:  # noqa: ANN401 - the reference module is loaded by path
    encoder = reference_audio.ReferenceAudioEncoder(SMALL)
    reference_audio.randomize_(encoder, seed)
    return encoder


def _projector(seed: int = _SEED) -> Any:  # noqa: ANN401 - loaded by path
    projector = reference_audio.ReferenceProjector(SMALL)
    reference_audio.randomize_(projector, seed)
    return projector


def _features(frames: int = _FRAMES) -> torch.Tensor:
    generator = torch.Generator().manual_seed(_SEED + frames)
    return torch.randn(SMALL.mel_bins, frames, generator=generator)


def test_defaults_are_the_qwen3_asr_audio_encoder() -> None:
    config = reference_audio.AudioConfig()
    assert (
        config.mel_bins,
        config.chunk_frames,
        config.channels,
        config.d_model,
        config.layers,
        config.heads,
        config.ffn,
        config.n_window_infer,
        config.positions,
        config.output_size,
    ) == (128, 100, 480, 1024, 24, 16, 4096, 800, 13, 2048)
    assert config.norm_eps == 1e-5


@pytest.mark.parametrize(
    ("frames", "tokens", "windows"),
    [(1000, 130, (104, 26)), (2000, 260, (104, 104, 52)), (3000, 390, (104, 104, 104, 78))],
)
def test_token_and_window_counts_match_the_real_model(
    frames: int, tokens: int, windows: tuple[int, ...]
) -> None:
    config = reference_audio.AudioConfig()
    assert reference_audio.audio_tokens(config, frames) == tokens
    assert reference_audio.window_lengths(config, frames) == windows


def test_window_lengths_of_an_exact_number_of_windows_have_no_remainder() -> None:
    assert reference_audio.window_lengths(SMALL, 400) == (26, 26)
    assert reference_audio.window_lengths(SMALL, 100) == (13,)


@pytest.mark.parametrize("frames", [0, -100, 150, 999])
def test_frames_that_are_not_a_positive_multiple_of_the_chunk_are_refused(frames: int) -> None:
    config = reference_audio.AudioConfig()
    with pytest.raises(ValueError, match="multiple of"):
        reference_audio.audio_tokens(config, frames)
    with pytest.raises(ValueError, match="multiple of"):
        reference_audio.window_lengths(config, frames)


@torch.inference_mode()
def test_forward_refuses_a_partial_chunk_and_the_wrong_mel_bins() -> None:
    encoder = _encoder()
    with pytest.raises(ValueError, match="multiple of"):
        encoder(torch.zeros(SMALL.mel_bins, 150))
    with pytest.raises(ValueError, match="mel bins"):
        encoder(torch.zeros(SMALL.mel_bins + 1, _FRAMES))


@torch.inference_mode()
def test_output_has_one_row_per_audio_token() -> None:
    encoder, projector = _encoder(), _projector()
    hidden = encoder(_features())
    assert hidden.shape == (reference_audio.audio_tokens(SMALL, _FRAMES), SMALL.d_model)
    projected = projector(hidden)
    assert projected.shape == (reference_audio.audio_tokens(SMALL, _FRAMES), SMALL.output_size)
    assert torch.isfinite(projected).all()


def _block_diagonal_attention(
    attention: Any,  # noqa: ANN401 - loaded by path
    h: torch.Tensor,
    windows: tuple[int, ...],
) -> torch.Tensor:
    """Full attention over every token, kept inside each window by an additive mask."""
    n, heads = h.shape[0], SMALL.heads
    size = SMALL.d_model // heads
    window_of = torch.repeat_interleave(torch.arange(len(windows)), torch.tensor(windows))
    same_window = window_of[:, None] == window_of[None, :]
    mask = torch.zeros(n, n).masked_fill(~same_window, float("-inf"))

    def split_heads(x: torch.Tensor) -> torch.Tensor:
        return x.view(n, heads, size).transpose(0, 1)  # (heads, n, size)

    q = split_heads(attention.q_proj(h))
    k = split_heads(attention.k_proj(h))
    v = split_heads(attention.v_proj(h))
    scores = q @ k.transpose(1, 2) / size**0.5 + mask
    out = torch.softmax(scores, dim=-1) @ v  # (heads, n, size)
    return F.linear(out.transpose(0, 1).reshape(n, heads * size), *_weights(attention.out_proj))


def _weights(linear: torch.nn.Module) -> tuple[torch.Tensor, torch.Tensor]:
    return linear.get_parameter("weight"), linear.get_parameter("bias")


@torch.inference_mode()
def test_windowed_attention_equals_full_attention_with_a_block_diagonal_mask() -> None:
    encoder = _encoder()
    windows = reference_audio.window_lengths(SMALL, _FRAMES)
    assert len(windows) >= 2
    tokens = reference_audio.audio_tokens(SMALL, _FRAMES)
    h = torch.randn(tokens, SMALL.d_model, generator=torch.Generator().manual_seed(_SEED))
    attention = encoder.layers[0].self_attn
    windowed = attention(h, windows)
    masked = _block_diagonal_attention(attention, h, windows)
    torch.testing.assert_close(windowed, masked, rtol=0, atol=1e-5)
    # The windows matter: attention over all tokens at once gives something else.
    unmasked = _block_diagonal_attention(attention, h, (tokens,))
    assert not torch.allclose(windowed, unmasked, atol=1e-3)


@torch.inference_mode()
def test_sharing_uses_the_source_tensors_without_copies() -> None:
    source, source_projector = _encoder(), _projector()
    encoder, projector = reference_audio.share_weights(SMALL, source, source_projector)
    shared = {**dict(encoder.named_parameters()), **dict(encoder.named_buffers())}
    sources = (*source.named_parameters(), *source.named_buffers())
    assert sorted(shared) == sorted(name for name, _ in sources)
    for name, tensor in sources:
        assert shared[name] is tensor, name
    for name, tensor in source_projector.named_parameters():
        assert projector.get_parameter(name) is tensor, name
    features = _features()
    assert torch.equal(projector(encoder(features)), source_projector(source(features)))


def test_randomize_depends_only_on_the_seed() -> None:
    first, second, other = _encoder(1), _encoder(1), _encoder(2)
    for (name, a), b, c in zip(
        first.named_parameters(), second.parameters(), other.parameters(), strict=True
    ):
        assert torch.equal(a, b), name
        assert not torch.equal(a, c), name


# The fixed-shape encoder on a clip shorter than its bucket. The bucket is _FRAMES (5 chunks,
# 65 tokens, windows 26, 26, 13); the clip's features fill its first frames, zeros after.
def _clip_features(valid_frames: int) -> torch.Tensor:
    features = torch.zeros(SMALL.mel_bins, _FRAMES)
    features[:, :valid_frames] = _features()[:, :valid_frames]
    return features


def _post_cnn(frames: int) -> int:
    """Return transformers' ``_post_cnn_length``: three stride-2 convolutions, 0 stays 0."""
    for _ in range(3):
        frames = (frames - 1) // 2 + 1 if frames > 0 else 0
    return frames


def _selected_then_windowed(
    encoder: Any,  # noqa: ANN401 - loaded by path
    features: torch.Tensor,
    valid_frames: int,
) -> torch.Tensor:
    """Independent reference: transformers' selection of valid tokens, then its windows.

    Every chunk through the convolutions, the first ``_post_cnn`` tokens of each chunk's
    valid frames kept, then the layers over only those tokens with windows of
    ``n_window_infer // chunk_frames`` chunks' worth of tokens from the start.
    """
    chunk = SMALL.chunk_frames
    chunks = features.shape[1] // chunk
    x = features.view(SMALL.mel_bins, chunks, chunk).permute(1, 0, 2)[:, None]
    for conv in (encoder.conv2d1, encoder.conv2d2, encoder.conv2d3):
        x = F.gelu(conv(x))
    steps = x.shape[3]
    x = encoder.conv_out(x.permute(0, 3, 1, 2).reshape(chunks, steps, -1))
    x = x + encoder.positional_embedding.positional_embedding[:steps]
    per_chunk = [_post_cnn(min(max(valid_frames - c * chunk, 0), chunk)) for c in range(chunks)]
    h = torch.cat([x[c, :kept] for c, kept in enumerate(per_chunk)])
    kept = h.shape[0]
    window = max(per_chunk) * (SMALL.n_window_infer // chunk)
    windows = (window,) * (kept // window) + ((kept % window,) if kept % window else ())
    for layer in encoder.layers:
        h = layer(h, windows)
    return cast("torch.Tensor", encoder.ln_post(h))


@pytest.mark.parametrize(
    ("valid_frames", "tokens"),
    [
        (450, 59),  # in the last chunk: the last window partly valid
        (300, 39),  # at a chunk boundary, inside the second window
        (200, 26),  # at a window boundary: the second and third windows wholly invalid
        (250, 33),  # in a middle chunk: the third window wholly invalid
        (1, 1),  # one frame: one valid key in the first window
        (_FRAMES, 65),  # the full bucket: nothing masked
    ],
)
@torch.inference_mode()
def test_the_masked_bucket_encoder_computes_the_clip_as_it_is(
    valid_frames: int, tokens: int
) -> None:
    encoder = _encoder()
    assert reference_audio.valid_tokens(SMALL, valid_frames, _FRAMES) == tokens
    features = _clip_features(valid_frames)
    mask = reference_audio.key_mask(SMALL, valid_frames, _FRAMES, torch.float32)
    assert mask.shape == (65,)
    masked = encoder(features, mask)
    assert masked.shape == (65, SMALL.d_model)
    assert bool(torch.isfinite(masked).all())  # the invalid rows too
    expected = _selected_then_windowed(encoder, features, valid_frames)
    torch.testing.assert_close(masked[:tokens], expected, rtol=0, atol=1e-5)
    if valid_frames % SMALL.chunk_frames == 0:  # a fully valid shorter input says the same
        shorter = encoder(features[:, :valid_frames])
        torch.testing.assert_close(masked[:tokens], shorter, rtol=0, atol=1e-5)


@torch.inference_mode()
def test_the_key_mask_hides_only_the_invalid_keys_of_the_partly_valid_window() -> None:
    lowest = torch.finfo(torch.bfloat16).min
    mask = reference_audio.key_mask(SMALL, 250, _FRAMES, torch.bfloat16)  # 33 valid tokens
    assert mask.dtype == torch.bfloat16
    assert bool((mask[:33] == 0).all())
    assert bool((mask[33:52] == lowest).all())  # the rest of the second window
    assert bool((mask[52:] == 0).all())  # the third window is wholly invalid: no mask
    for valid_frames in (200, _FRAMES):  # a window boundary, the full bucket: nothing hidden
        assert bool(
            (reference_audio.key_mask(SMALL, valid_frames, _FRAMES, torch.float32) == 0).all()
        )


@torch.inference_mode()
def test_without_a_key_mask_the_encoder_is_unchanged() -> None:
    encoder = _encoder()
    features = _features()
    zeros = torch.zeros(reference_audio.audio_tokens(SMALL, _FRAMES))
    torch.testing.assert_close(encoder(features, zeros), encoder(features), rtol=0, atol=1e-6)
    with pytest.raises(ValueError, match="key mask"):
        encoder(features, zeros[:-1])


@pytest.mark.parametrize(
    ("valid_frames", "frames", "tokens"),
    [(1000, 1000, 130), (420, 500, 55), (50, 100, 7), (1450, 1500, 189), (1001, 2000, 131)],
)
def test_valid_tokens_is_the_processors_placeholder_count(
    valid_frames: int, frames: int, tokens: int
) -> None:
    # transformers' Qwen3ASRProcessor._get_audio_token_length, written out.
    config = reference_audio.AudioConfig()
    remainder = valid_frames % 100
    after = (((remainder - 1) // 2 + 1 - 1) // 2 + 1 - 1) // 2 + 1
    assert after + valid_frames // 100 * 13 == tokens
    assert reference_audio.valid_tokens(config, valid_frames, frames) == tokens


@pytest.mark.parametrize(("valid_frames", "frames"), [(0, 500), (-1, 500), (501, 500)])
def test_valid_tokens_refuses_no_frames_and_more_than_the_bucket(
    valid_frames: int, frames: int
) -> None:
    with pytest.raises(ValueError, match="valid frames"):
        reference_audio.valid_tokens(SMALL, valid_frames, frames)
    with pytest.raises(ValueError, match="valid frames"):
        reference_audio.key_mask(SMALL, valid_frames, frames, torch.float32)
