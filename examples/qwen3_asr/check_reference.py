import importlib
import importlib.util
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    from types import ModuleType

_MODEL_ID = "Qwen/Qwen3-ASR-1.7B-hf"
_TOKENS = 48
_SEED = 20261218
_TOLERANCE = 1e-3
_SAMPLE_RATE = 16_000
_CLIP_SECONDS = (10, 30)
# The prefill's clips: (seconds of noise, the bucket it runs in). Shorter than the bucket in
# a partial chunk (0.5 s, 4.2 s, 14.5 s), the whole bucket (10 s); 4.2 s and 14.5 s leave a
# window of the bucket wholly invalid.
_PREFILL_CLIPS = ((0.5, 10), (4.2, 10), (10.0, 10), (14.5, 20))


def _load(name: str) -> "ModuleType":
    """Load a sibling file by path: the example directory is deliberately not a package."""
    path = Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(f"_qwen3_{name}", path)
    if spec is None or spec.loader is None:
        msg = f"cannot load {path}"
        raise RuntimeError(msg)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _check_decoder(model: Any) -> bool:  # noqa: ANN401 - transformers' model, untyped here
    """Compare the reference decoder's logits with transformers' on random tokens."""
    reference = _load("reference")
    language_model = model.model.language_model
    decoder = reference.from_qwen3(language_model, model.lm_head)
    generator = torch.Generator().manual_seed(_SEED)
    tokens = torch.randint(0, decoder.config.vocab, (_TOKENS,), generator=generator)
    with torch.inference_mode():
        hidden = language_model(input_ids=tokens[None]).last_hidden_state
        expected = model.lm_head(hidden)[0]
        actual = decoder(tokens)
    difference = float((actual - expected).abs().max())
    argmax_agrees = torch.equal(actual.argmax(-1), expected.argmax(-1))
    print(f"decoder: {_TOKENS} tokens (seed {_SEED})")
    print(f"  largest |reference - transformers| logit difference: {difference:.3e}")
    print(f"  argmax agrees at every position: {argmax_agrees}")
    return difference <= _TOLERANCE and argmax_agrees


def _noise_prompt(processor: Any, index: int, seconds: int) -> Any:  # noqa: ANN401 - transformers' objects
    """Return the processor's transcription prompt for seeded noise (seed ``_SEED + index``).

    The clips are whole seconds, so their frames fill whole chunks and every frame is real:
    the only input the reference encoder takes.
    """
    generator = torch.Generator().manual_seed(_SEED + index)
    wave = 0.1 * torch.randn(seconds * _SAMPLE_RATE, generator=generator)
    inputs = processor.apply_transcription_request(audio=[wave.numpy()], language=["English"])
    if not bool(inputs["input_features_mask"].all()):
        msg = f"the processor padded the {seconds} s clip: its feature mask is not all ones"
        raise RuntimeError(msg)
    return inputs


def _check_audio(model: Any, processor: Any) -> bool:  # noqa: ANN401 - transformers' objects
    """Compare the reference audio encoder and projector with transformers' on seeded noise."""
    reference_audio = _load("reference_audio")
    encoder, projector = reference_audio.from_qwen3(
        model.model.audio_tower, model.model.multi_modal_projector
    )
    passed = True
    for index, seconds in enumerate(_CLIP_SECONDS):
        inputs = _noise_prompt(processor, index, seconds)
        features = inputs["input_features"].to(torch.float32)
        mask = inputs["input_features_mask"]
        frames = features.shape[-1]
        tokens = int(reference_audio.audio_tokens(encoder.config, frames))
        placeholders = int((inputs["input_ids"] == model.config.audio_token_id).sum())
        with torch.inference_mode():
            expected = model.model.get_audio_features(features, mask).pooler_output
            actual = projector(encoder(features[0]))
        difference = float((actual - expected).abs().max())
        largest = float(expected.abs().max())
        print(f"audio: {seconds} s of noise (seed {_SEED + index}), {frames} frames")
        print(f"  audio tokens: reference {tokens}, processor placeholders {placeholders}")
        print(f"  largest |reference - transformers| difference: {difference:.3e}")
        print(f"  largest |transformers| value: {largest:.3e}")
        passed = passed and tokens == placeholders and difference <= _TOLERANCE
    return passed


def _bucket_layout(prefill: "ModuleType", processor: Any, audio_token: int, seconds: int) -> Any:  # noqa: ANN401 - transformers' processor; returns a prefill.PromptLayout
    """Build a bucket's layout as ``transcribe.bucket_layout`` does: the prompt on silence."""
    silence = torch.zeros(seconds * _SAMPLE_RATE).numpy()
    inputs = processor.apply_transcription_request(audio=[silence], language=["English"])
    if not bool(inputs["input_features_mask"].all()):
        msg = f"the processor padded the {seconds} s bucket: its feature mask is not all ones"
        raise RuntimeError(msg)
    ids = inputs["input_ids"][0]
    positions = (ids == audio_token).nonzero().flatten()
    first, last = int(positions[0]), int(positions[-1]) + 1
    if last - first != len(positions):
        msg = "the prompt's audio placeholders are not one contiguous span"
        raise RuntimeError(msg)
    frames = inputs["input_features"].shape[-1]
    return prefill.PromptLayout(
        tokens=tuple(ids.tolist()), audio_first=first, audio_last=last, frames=frames
    )


def _check_prefill(model: Any, processor: Any) -> bool:  # noqa: ANN401 - transformers' objects
    """Compare the eager fixed-shape prefill with transformers' forward on the clip as it is.

    Each clip of seeded noise runs in its bucket's prefill: the bucket's prompt layout (from
    silence of the bucket's length), the clip's own features and valid frames. Checked: the
    encoder's valid token count against the processor's placeholders, and the clip's prompt
    against the bucket's text around them; the prefill's keys and values for the clip's
    first ``length`` positions (all but the last token) against the cache of transformers'
    forward on the clip, per layer; then the first new token from one reference step after
    the prefill against the forward's last-position argmax.
    """
    prefill = _load("prefill")
    encoder, projector = prefill.reference_audio.from_qwen3(
        model.model.audio_tower, model.model.multi_modal_projector
    )
    decoder = prefill.reference.from_qwen3(model.model.language_model, model.lm_head)
    modules = prefill.PrefillModules(encoder, projector, decoder)
    audio_token = model.config.audio_token_id
    passed = True
    for index, (seconds, bucket) in enumerate(_PREFILL_CLIPS):
        layout = _bucket_layout(prefill, processor, audio_token, bucket)
        seed = _SEED + index
        generator = torch.Generator().manual_seed(seed)
        wave = 0.1 * torch.randn(round(seconds * _SAMPLE_RATE), generator=generator)
        inputs = processor.apply_transcription_request(audio=[wave.numpy()], language=["English"])
        ids = inputs["input_ids"][0]
        placeholders = int((ids == audio_token).sum())
        valid_frames = int(inputs["input_features_mask"].sum())
        features = inputs["input_features"][0].to(torch.float32)
        frames = layout.frames
        tokens = int(prefill.reference_audio.valid_tokens(encoder.config, valid_frames, frames))
        same_text = bool(tuple(ids.tolist()) == layout.tokens_for(placeholders))
        with torch.inference_mode():
            state = decoder.new_state()
            forward = prefill.PrefillForward(modules, layout, state.keys, state.values)
            length = int(forward.set_clip(features, valid_frames))
            forward.run()
            output = model(**inputs, use_cache=True)
            # The state after the prefill, as load_prompt leaves it: one step picks the first
            # token. Slots from length on hold the bucket's garbage rows, masked here.
            state.mask[:length].zero_()
            state.token.fill_(forward.last_token)
            state.position.fill_(length)
            state.host_position = length
            token = int(decoder.step(state).argmax())
        expected_token = int(output.logits[0, -1].argmax())
        print(
            f"prefill: {seconds} s of noise (seed {seed}) in the {bucket} s bucket, "
            f"{valid_frames} of {layout.frames} frames; {len(ids)} prompt tokens, {length} cached"
        )
        print(
            f"  audio tokens: valid_tokens {tokens}, processor placeholders {placeholders}; "
            f"the clip's prompt is the bucket's text around them: {same_text}"
        )
        print("  per layer, largest |reference - transformers| over the layer's largest |value|:")
        worst = 0.0
        for layer_index, layer in enumerate(output.cache.layers):
            parts = []
            for name, ours, theirs in (
                ("keys", state.keys[layer_index], layer.keys),
                ("values", state.values[layer_index], layer.values),
            ):
                expected = theirs[0].transpose(0, 1)[:length]
                difference = float((ours[:length] - expected).abs().max())
                largest = float(expected.abs().max())
                worst = max(worst, difference / largest)
                parts.append(
                    f"{name} {difference:.3e} of {largest:.3e} ({difference / largest:.1e})"
                )
            print(f"  layer {layer_index:2d}: " + ", ".join(parts))
        print(f"  largest relative difference: {worst:.3e}")
        print(f"  first new token: reference {token}, transformers {expected_token}")
        passed = (
            passed
            and tokens == placeholders
            and same_text
            and length == len(ids) - 1
            and worst <= _TOLERANCE
            and token == expected_token
        )
    return passed


def main() -> int:
    """Compare the reference decoder, audio encoder and prefill with transformers' on the model.

    Run outside the repo environment, which does not carry transformers:
    ``HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 uv run --no-sync --with 'transformers>=5.13'
    --with accelerate --with 'datasets<4' --with soundfile --with librosa --with jiwer
    python examples/qwen3_asr/check_reference.py``
    """
    # Imported by name: transformers is not a dependency of this repository.
    transformers = importlib.import_module("transformers")
    model = transformers.AutoModelForMultimodalLM.from_pretrained(
        _MODEL_ID, dtype=torch.float32, local_files_only=True
    ).eval()
    processor = transformers.AutoProcessor.from_pretrained(_MODEL_ID, local_files_only=True)
    print(f"{_MODEL_ID} FP32 on CPU")
    decoder_passed = _check_decoder(model)
    audio_passed = _check_audio(model, processor)
    prefill_passed = _check_prefill(model, processor)
    passed = decoder_passed and audio_passed and prefill_passed
    print("PASS" if passed else f"FAIL (tolerance {_TOLERANCE:g})")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
