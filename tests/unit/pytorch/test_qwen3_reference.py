import importlib.util
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
import torch

if TYPE_CHECKING:
    from types import ModuleType

_REFERENCE_FILE = Path(__file__).resolve().parents[3] / "examples/qwen3_asr/reference.py"
_SEED = 20261218
_PROMPT = 1


def _load_reference() -> "ModuleType":
    spec = importlib.util.spec_from_file_location("_qwen3_reference", _REFERENCE_FILE)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


reference = _load_reference()
SMALL = reference.DecoderConfig(
    layers=2,
    hidden=64,
    intermediate=128,
    heads=4,
    kv_heads=2,
    head_dim=16,
    vocab=97,
    slots=32,
)


def _decoder(seed: int = _SEED) -> Any:  # noqa: ANN401 - the reference module is loaded by path
    decoder = reference.ReferenceDecoder(SMALL)
    reference.randomize_(decoder, seed)
    return decoder


def test_defaults_are_the_qwen3_asr_decoder() -> None:
    config = reference.DecoderConfig()
    assert (
        config.layers,
        config.hidden,
        config.intermediate,
        config.heads,
        config.kv_heads,
        config.head_dim,
        config.vocab,
        config.slots,
    ) == (28, 2048, 6144, 16, 8, 128, 151_936, 512)
    assert config.rope_theta == 1_000_000.0
    assert config.norm_eps == 1e-6


@pytest.mark.parametrize("prompt", [1, 5])
@torch.inference_mode()
def test_steps_match_full_sequence_logits_up_to_the_last_slot(prompt: int) -> None:
    decoder = _decoder()
    generator = torch.Generator().manual_seed(_SEED + prompt)
    prompt_tokens = torch.randint(0, SMALL.vocab, (prompt,), generator=generator)
    state = decoder.new_state()
    decoder.load_prompt(state, prompt_tokens)
    step_logits = [decoder.step(state) for _ in range(SMALL.slots - prompt + 1)]

    # The first step consumes the prompt's last token; every step feeds its argmax forward.
    generated = state.outputs[: len(step_logits)]
    sequence = torch.cat((prompt_tokens, generated[:-1]))
    assert len(sequence) == SMALL.slots
    full = decoder(sequence)
    for index, logits in enumerate(step_logits):
        position = prompt - 1 + index
        torch.testing.assert_close(
            logits.view(-1), full[position], rtol=0, atol=1e-5, msg=f"position {position}"
        )
    assert torch.equal(generated, torch.stack([logits.view(-1).argmax() for logits in step_logits]))
    assert int(state.position) == SMALL.slots
    assert int(state.count) == len(step_logits)


@torch.inference_mode()
def test_step_past_the_last_slot_is_refused_before_it_runs() -> None:
    decoder = _decoder()
    state = decoder.new_state()
    decoder.load_prompt(state, torch.tensor([3, 1, 4]))
    for _ in range(SMALL.slots - 2):
        decoder.step(state)
    before = (state.outputs.clone(), state.position.clone(), state.count.clone())
    with pytest.raises(ValueError, match="slot"):
        decoder.step(state)
    assert torch.equal(state.outputs, before[0])
    assert torch.equal(state.position, before[1])
    assert torch.equal(state.count, before[2])


@torch.inference_mode()
def test_prompt_that_fills_every_slot_is_refused() -> None:
    decoder = _decoder()
    state = decoder.new_state()
    with pytest.raises(ValueError, match="slot"):
        decoder.load_prompt(state, torch.zeros(SMALL.slots + 1, dtype=torch.long))


def _attention_outputs_per_head(
    decoder: Any,  # noqa: ANN401 - loaded by path
    tokens: torch.Tensor,
) -> torch.Tensor:
    seen: list[torch.Tensor] = []
    o_proj = decoder.layers[0].self_attn.o_proj
    handle = o_proj.register_forward_pre_hook(lambda _, args: seen.append(args[0]))
    try:
        decoder(tokens)
    finally:
        handle.remove()
    return seen[0].view(len(tokens), SMALL.heads, SMALL.head_dim)[-1]


@torch.inference_mode()
def test_query_heads_use_their_own_rows_and_shared_kv_head() -> None:
    # heads 4, kv_heads 2: query heads 0 and 1 read KV head 0, heads 2 and 3 read KV head 1.
    tokens = torch.tensor([5, 17, 2, 88, 40, 9, 61, 33])
    decoder = _decoder()
    rows = decoder.layers[0].self_attn.q_proj.weight.view(SMALL.heads, SMALL.head_dim, -1)
    rows[1].copy_(rows[0])
    rows[2].copy_(rows[0])
    same_rows = _attention_outputs_per_head(decoder, tokens)
    # Same query, same KV head: same output. Same query, other KV head: different output.
    torch.testing.assert_close(same_rows[1], same_rows[0], rtol=0, atol=1e-6)
    assert not torch.allclose(same_rows[2], same_rows[0], atol=1e-3)

    rows[1].copy_(-rows[0])
    different_rows = _attention_outputs_per_head(decoder, tokens)
    assert not torch.allclose(different_rows[1], different_rows[0], atol=1e-3)
