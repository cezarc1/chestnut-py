import copy
import gc
import importlib.util
import itertools
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
import torch
import torch.nn.functional as F  # noqa: N812 - PyTorch convention

from chestnut_py import register_device
from chestnut_runtime import MemoryContext

if TYPE_CHECKING:
    from collections.abc import Callable, Generator
    from types import ModuleType

_EXAMPLE = Path(__file__).resolve().parents[3] / "examples/qwen3_asr"


def _load(name: str) -> "ModuleType":
    spec = importlib.util.spec_from_file_location(f"_qwen3_{name}", _EXAMPLE / f"{name}.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


reference = _load("reference")
kernels = _load("decode_kernels")
engine_module = _load("engine")

_CONFIG = reference.DecoderConfig(
    layers=2, hidden=64, intermediate=128, heads=4, kv_heads=2, head_dim=16, vocab=97, slots=32
)
_SEED = 20261218
_PROMPT = (5, 17, 2, 88, 40, 61)
_LENGTH = len(_PROMPT) - 1  # slots the prefill fills; the first step consumes _PROMPT[-1]
# A prompt of the same length whose first ten greedy tokens are all different (found by a
# search on the CPU reference; _PROMPT's repeat from the fourth), so an end token can be
# placed anywhere in the first read batch of eight and early in the second.
_VARIED_PROMPT = (31, 40, 78, 43, 65, 94)
_STEPS = 20
_MAX_NEW = 24
# How many times the reference's own FP32 error (its distance from FP64) the engine may be
# from FP64; see _Tolerance.
_ORDER_FACTOR = 16
_U = 2.0**-24  # FP32 unit roundoff


@pytest.fixture(scope="module")
def context() -> "Generator[MemoryContext]":
    with MemoryContext.open(timeout=60.0) as opened:
        register_device(opened)
        yield opened
        gc.collect()


@dataclass(frozen=True, slots=True)
class _Models:
    fp32: Any  # FP32 module holding BF16 weight values: the comparison target
    fp64: Any  # the same values in FP64: measures what FP32 rounding does to fp32's results
    bf16: Any  # the BF16 module, copied to chestnut for each engine


@pytest.fixture(scope="module")
def models() -> _Models:
    decoder = reference.ReferenceDecoder(_CONFIG)
    reference.randomize_(decoder, _SEED)
    bf16 = decoder.to(torch.bfloat16).requires_grad_(requires_grad=False)
    fp32 = reference.ReferenceDecoder(_CONFIG).requires_grad_(requires_grad=False)
    fp32.load_state_dict(bf16.state_dict())  # BF16 to FP32 is exact
    fp64 = reference.ReferenceDecoder(_CONFIG).double().requires_grad_(requires_grad=False)
    fp64.load_state_dict(bf16.state_dict())
    return _Models(fp32=fp32, fp64=fp64, bf16=bf16)


def _engine(models: _Models, end_tokens: tuple[int, ...] = (), streams: int = 1) -> Any:  # noqa: ANN401 - engine.py is loaded by path
    # A device copy per engine: the engine holds its tensors, so they go when it goes.
    weights = engine_module.DecoderWeights.from_reference(copy.deepcopy(models.bf16).to("chestnut"))
    return engine_module.DecodeEngine(weights, _CONFIG, _MAX_NEW, end_tokens, streams)


def _prefill(
    models: _Models, prompt: tuple[int, ...] = _PROMPT
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Return the prompt's cache from the FP32 reference, rounded once to BF16."""
    state = models.fp32.new_state()
    models.fp32.load_prompt(state, torch.tensor(prompt))
    length = len(prompt) - 1
    keys: list[torch.Tensor] = [k[:length].to(torch.bfloat16) for k in state.keys]
    values: list[torch.Tensor] = [v[:length].to(torch.bfloat16) for v in state.values]
    return keys, values


def _load_prompt(
    engine: Any,  # noqa: ANN401 - loaded by path
    models: _Models,
    prompt: tuple[int, ...] = _PROMPT,
    stream: int = 0,
) -> None:
    engine.load_prompt(stream, *_prefill(models, prompt), prompt[-1], len(prompt) - 1)


@dataclass(frozen=True, slots=True)
class _Step:
    logits: torch.Tensor  # [vocab]
    keys: tuple[torch.Tensor, ...]  # per layer, the slot's rotated key [kv_heads, head_dim]
    values: tuple[torch.Tensor, ...]


@dataclass(frozen=True, slots=True)
class _Rounding:
    """The engine's BF16 rounding of each multiply's operand, for the reference step.

    The kernels keep the residual stream in FP32 and round each multiply's operand to BF16
    once, where it is made: the normed residual before attn_in, mlp_in and head, attention's
    output before o_proj, and silu(gate) * up before down_proj. Called at each of those sites
    in order, this rounds the same way (to nearest even) and records the value it rounded.
    ``flips`` names elements of a site (by its call index) to round to the other BF16
    neighbour instead: what the engine does where its own FP32 value fell on the other side
    of a rounding boundary. ``given``, another run's roundings, makes this run use those
    operands instead of rounding its own: the FP64 run takes the FP32 run's, so the two
    differ by FP32 arithmetic alone, not by a rounding that went the other way.
    """

    seen: list[torch.Tensor] = field(default_factory=list)  # each site's value, unrounded
    rounded: list[torch.Tensor] = field(default_factory=list)  # each site's BF16 operand
    flips: dict[int, torch.Tensor] = field(default_factory=dict)
    given: tuple[torch.Tensor, ...] = ()

    def __call__(self, value: torch.Tensor) -> torch.Tensor:
        site = len(self.seen)
        self.seen.append(value.detach().clone())
        rounded = self.given[site] if self.given else value.to(torch.bfloat16)
        mask = self.flips.get(site)
        if mask is not None:
            toward = torch.where(rounded.to(value.dtype) > value, -torch.inf, torch.inf)
            other = torch.nextafter(rounded, toward.to(torch.bfloat16))
            rounded = torch.where(mask, other, rounded)
        self.rounded.append(rounded)
        return rounded.to(value.dtype)


def _reference_step(  # noqa: PLR0913, PLR0917 - the step's inputs and its roundings
    model: Any,  # noqa: ANN401 - loaded by path
    token: int,
    position: int,
    keys: list[torch.Tensor],
    values: list[torch.Tensor],
    rounding: _Rounding,
) -> _Step:
    """Run the reference step in the model's dtype over the cache the engine left.

    This is the kernel tests' reference (test_qwen3_kernels.py) for the whole step: the
    reference's own modules on FP32 activations, BF16 weight values, each multiply's operand
    rounded to BF16 by ``rounding`` where the engine rounds it, and a BF16 cache whose
    entries were rounded once, here the engine's own cache read back after the step (so slot
    ``position`` is the engine's rounding of its key and value). The reference's key and
    value for the slot are returned to be checked against that rounding.
    """
    dtype = model.embed_tokens.weight.dtype
    tables = reference.rope_tables(_CONFIG, _CONFIG.slots, torch.float32, "cpu")
    cos, sin = (table[position].to(dtype)[None, None] for table in tables)
    mask = torch.zeros(1, position + 1, dtype=dtype)

    def round_input(_module: torch.nn.Module, args: tuple[torch.Tensor]) -> tuple[torch.Tensor]:
        return (rounding(args[0]),)

    # o_proj's input is attention's output, down_proj's is silu(gate) * up.
    hooks = [
        module.register_forward_pre_hook(round_input)
        for layer in model.layers
        for module in (layer.self_attn.o_proj, layer.mlp.down_proj)
    ]
    try:
        x = model.embed_tokens.weight[token][None]
        new_keys, new_values = [], []
        for index, layer in enumerate(model.layers):
            h = rounding(layer.input_layernorm(x))
            q, k, v = layer.self_attn.project(h, cos, sin)
            new_keys.append(k[0])
            new_values.append(v[0])
            cache_k, cache_v = (c[index][: position + 1].to(dtype) for c in (keys, values))
            x = x + layer.self_attn.attend(q, cache_k, cache_v, mask)
            x = x + layer.mlp(rounding(layer.post_attention_layernorm(x)))
        logits = F.linear(rounding(model.norm(x)), model.embed_tokens.weight)[0]
    finally:
        for hook in hooks:
            hook.remove()
    return _Step(logits, tuple(new_keys), tuple(new_values))


def _assert_rounds(written: torch.Tensor, exact: torch.Tensor, bound: float) -> int:
    """``written`` (BF16) is ``exact`` (FP32) rounded to nearest even, bit for bit.

    The attend test's check, with one bound for the whole slot: where ``exact +- bound``
    straddles a BF16 rounding boundary, either neighbour is accepted. Returns how many
    elements were that close to a boundary.
    """
    low = (exact.double() - bound).float().to(torch.bfloat16)
    high = (exact.double() + bound).float().to(torch.bfloat16)
    determined = low == high
    nearest = exact.to(torch.bfloat16)
    assert torch.equal(written[determined].view(torch.int16), nearest[determined].view(torch.int16))
    assert bool(((written >= low) & (written <= high)).all())
    return int((~determined).sum())


@dataclass(frozen=True, slots=True)
class _Tolerance:
    """Each side's FP32 error, scaled by _ORDER_FACTOR, plus the BF16 roundings it could tip.

    Both the engine and the FP32 reference compute in FP32 from the same inputs (token,
    BF16 weights, BF16 cache) and round the same operands to BF16, in different orders. The
    reference's distance from the FP64 evaluation of the same math, on the same BF16
    operands, is its FP32 rounding error, E. A correct engine's error is of the same order;
    allowing it _ORDER_FACTOR * E, the two FP32 results are within (_ORDER_FACTOR + 1) * E of
    each other. E is taken as the largest error over the compared values (all logits; one
    slot's keys or values in a layer; one operand site's elements).

    The second part: where an operand element lies within (_ORDER_FACTOR + 1) times its own
    FP32 error (at least half an FP32 ulp) of a BF16 rounding boundary, the engine may round
    it to the other neighbour. The step is rerun with each such element
    flipped, one at a time, and the largest change each makes is added: to first order the
    effect of any set of flips is at most the sum. Most steps have none, and the tolerance
    is the FP32 one.
    """

    logits: float
    keys: tuple[float, ...]
    values: tuple[float, ...]
    flippable: int  # operand elements within the FP32 error of a BF16 rounding boundary

    @staticmethod
    def of(
        steps: tuple[_Step, _Step],
        roundings: tuple[_Rounding, _Rounding],
        rerun: "Callable[[_Rounding], _Step]",
    ) -> "_Tolerance":
        fp32, fp64 = steps

        def bound(a: torch.Tensor, b: torch.Tensor) -> float:
            return (_ORDER_FACTOR + 1) * float((a.double() - b).abs().max())

        logits = bound(fp32.logits, fp64.logits)
        keys = [bound(a, b) for a, b in zip(fp32.keys, fp64.keys, strict=True)]
        values = [bound(a, b) for a, b in zip(fp32.values, fp64.values, strict=True)]
        flippable = 0
        for site, (a, b) in enumerate(zip(*(r.seen for r in roundings), strict=True)):
            # Each element's own FP32 error, at least half an FP32 ulp, scaled as above.
            own = torch.maximum((a.double() - b).abs(), _U * a.double().abs())
            width = (_ORDER_FACTOR + 1) * own
            low = (a.double() - width).float().to(torch.bfloat16)
            high = (a.double() + width).float().to(torch.bfloat16)
            for element in (low != high).reshape(-1).nonzero().reshape(-1).tolist():
                flippable += 1
                mask = torch.zeros(a.numel(), dtype=torch.bool)
                mask[element] = True
                flipped = rerun(_Rounding(flips={site: mask.view(a.shape)}))
                logits += float((flipped.logits - fp32.logits).abs().max())
                for layer in range(len(keys)):
                    keys[layer] += float((flipped.keys[layer] - fp32.keys[layer]).abs().max())
                    values[layer] += float((flipped.values[layer] - fp32.values[layer]).abs().max())
        return _Tolerance(logits, tuple(keys), tuple(values), flippable)


def _set_token(engine: Any, token: int) -> None:  # noqa: ANN401 - loaded by path
    field = kernels.StateField.TOKEN
    engine.buffers.state[0, field : field + 1].copy_(torch.tensor([token], dtype=torch.int32))


def test_twenty_steps_match_the_reference_with_its_tokens_fed_in(
    context: MemoryContext, models: _Models
) -> None:
    del context
    engine = _engine(models)
    keys, values = _prefill(models)
    engine.load_prompt(0, keys, values, _PROMPT[-1], _LENGTH)
    token, ratios, gaps, ambiguous, flippable = _PROMPT[-1], [], [], 0, 0
    written_keys, written_values = [], []
    for step in range(_STEPS):
        position = _LENGTH + step
        ((picked,),) = engine.decode(1, read_every=1)
        logits = engine.buffers.logits[0].cpu()
        caches_k = [c[0].cpu() for c in engine.buffers.keys]
        caches_v = [c[0].cpu() for c in engine.buffers.values]
        rounding = _Rounding()
        fp32 = _reference_step(models.fp32, token, position, caches_k, caches_v, rounding)
        roundings = (rounding, _Rounding(given=tuple(rounding.rounded)))
        fp64 = _reference_step(models.fp64, token, position, caches_k, caches_v, roundings[1])
        tolerance = _Tolerance.of(
            (fp32, fp64),
            roundings,
            lambda r, t=token, p=position, k=caches_k, v=caches_v: _reference_step(
                models.fp32, t, p, k, v, r
            ),
        )
        flippable += tolerance.flippable

        error = float((logits.double() - fp32.logits.double()).abs().max())
        ratios.append(error / tolerance.logits)
        assert error <= tolerance.logits, (step, error, tolerance.logits)
        top2 = torch.topk(fp32.logits, 2).values
        gap = float(top2[0] - top2[1])
        expected = int(torch.argmax(fp32.logits))
        if gap > tolerance.logits:
            gaps.append(gap / tolerance.logits)
            assert picked == expected, (step, picked, expected, gap)
        for layer in range(_CONFIG.layers):
            ambiguous += _assert_rounds(
                caches_k[layer][position], fp32.keys[layer], tolerance.keys[layer]
            )
            ambiguous += _assert_rounds(
                caches_v[layer][position], fp32.values[layer], tolerance.values[layer]
            )
        written_keys.append([c[position].clone() for c in caches_k])
        written_values.append([c[position].clone() for c in caches_v])
        token = expected
        _set_token(engine, token)  # the reference's own token feeds the next step
    print(  # noqa: T201 - the measurement is this test's output
        f"{_STEPS} steps: |engine - reference| logits at most {max(ratios):.3f} of the "
        f"tolerance; argmax checked at {len(gaps)} steps (smallest gap {min(gaps):.1f} "
        f"tolerances); {ambiguous} cache elements within FP32 error of a BF16 boundary; "
        f"{flippable} operand elements within FP32 error of one (each step rerun with each "
        f"flipped, its effect added to the tolerance)"
    )
    assert len(gaps) >= _STEPS // 2

    # After 20 steps: the prompt's slots as loaded, each step's slot as that step wrote it
    # (checked against the reference above), and every later slot still zero.
    end = _LENGTH + _STEPS
    for layer in range(_CONFIG.layers):
        for cache, prompt, written in (
            (engine.buffers.keys[layer][0].cpu(), keys[layer], written_keys),
            (engine.buffers.values[layer][0].cpu(), values[layer], written_values),
        ):
            assert torch.equal(cache[:_LENGTH].view(torch.int16), prompt.view(torch.int16))
            steps = torch.stack([w[layer] for w in written])
            assert torch.equal(cache[_LENGTH:end].view(torch.int16), steps.view(torch.int16))
            assert not cache[end:].any()
    state = engine.buffers.state[0].cpu().tolist()
    assert state[1:] == [end, _STEPS, 0]


def test_read_every_one_and_eight_give_the_same_tokens(
    context: MemoryContext, models: _Models
) -> None:
    replays_before = context.stream_counters().graph_replays
    engine = _engine(models)
    runs = []
    for read_every in (1, 8):
        _load_prompt(engine, models)
        (tokens,) = engine.decode(_STEPS, read_every=read_every)
        runs.append(tokens)
    assert len(runs[0]) == _STEPS
    assert runs[0] == runs[1]
    assert engine.buffers.out[0].cpu().tolist()[:_STEPS] == list(runs[0])
    assert context.stream_counters().graph_replays - replays_before == 2 * _STEPS
    print(f"tokens: {runs[0]}")  # noqa: T201 - the measurement is this test's output


_OUT_SENTINEL = -5


# Where the end token falls: the first later token, the third and the eighth step of the
# first read batch of eight, and the second step of the second batch.
@pytest.mark.parametrize("target", [0, 2, 7, 9])
def test_the_device_stops_at_an_end_token(
    context: MemoryContext, models: _Models, target: int
) -> None:
    free = _engine(models)
    _load_prompt(free, models, _VARIED_PROMPT)
    (tokens,) = free.decode(_STEPS, read_every=1)
    del free
    # The end token must not occur before the place asked for, or the decode would end there.
    assert len(set(tokens[: target + 1])) == target + 1, tokens
    stop = target
    unseen = next(t for t in range(_CONFIG.vocab) if t not in tokens)  # a second end id
    engine = _engine(models, (unseen, tokens[stop]))
    _load_prompt(engine, models, _VARIED_PROMPT)
    b = engine.buffers
    b.out.fill_(_OUT_SENTINEL)
    keys_before = [c[0].cpu() for c in b.keys]
    values_before = [c[0].cpu() for c in b.values]
    before = context.stream_counters().graph_replays
    assert engine.decode(_STEPS, read_every=8) == (tokens[: stop + 1],)
    replays = context.stream_counters().graph_replays - before
    assert replays == -(-(stop + 1) // 8) * 8  # the host reads every 8 replays

    # The device state froze at the step that produced the end token: position and count
    # are the tokens delivered, as the host's copy says, and the flag is set.
    end_position = _LENGTH + stop  # the slot the end token's step wrote
    assert b.state[0].cpu().tolist() == [tokens[stop], end_position + 1, stop + 1, 1]
    assert engine.phase(0) is engine_module.StreamPhase.ENDED
    out = b.out[0].cpu().tolist()
    assert out[: stop + 1] == list(tokens[: stop + 1])
    assert out[stop + 1 :] == [_OUT_SENTINEL] * (_MAX_NEW - stop - 1)
    # No step after the end wrote the cache: every slot past the end position is as it was.
    for after, start in ((b.keys, keys_before), (b.values, values_before)):
        for cache, old in zip(after, start, strict=True):
            past = cache[0].cpu()[end_position + 1 :]
            assert torch.equal(past.view(torch.int16), old[end_position + 1 :].view(torch.int16))

    # Another decode is refused on the host, before any replay.
    with pytest.raises(ValueError, match="ended at an end token"):
        engine.decode(1)
    assert context.stream_counters().graph_replays - before == replays
    # A new prompt starts again and decodes as a fresh engine does.
    _load_prompt(engine, models, _VARIED_PROMPT)
    assert engine.decode(_STEPS, read_every=8) == (tokens[: stop + 1],)


def test_decodes_past_the_slots_or_max_new_are_refused_before_any_replay(
    context: MemoryContext, models: _Models
) -> None:
    engine = _engine(models)
    _load_prompt(engine, models)
    before = context.stream_counters().graph_replays
    with pytest.raises(ValueError, match="max_new"):
        engine.decode(_MAX_NEW + 1)
    last = _CONFIG.slots - 1
    keys, values = (
        [c[:1].expand(last, -1, -1).clone() for c in cache] for cache in _prefill(models)
    )
    engine.load_prompt(0, keys, values, _PROMPT[-1], last)
    with pytest.raises(ValueError, match="slots"):
        engine.decode(2)
    assert context.stream_counters().graph_replays == before
    assert len(engine.decode(1)[0]) == 1  # the last slot is still usable
    with pytest.raises(ValueError, match="slots"):
        engine.decode(1)
    assert context.stream_counters().graph_replays == before + 1
    assert engine.buffers.state[0].cpu().tolist()[1:3] == [_CONFIG.slots, 1]


# Four prompts of different lengths, so the streams sit at different cache positions.
_PROMPTS = (_PROMPT, _VARIED_PROMPT, (7, 3, 90, 12, 55, 21, 64, 30, 8), (60, 2, 33, 81))


def _alone(models: _Models, prompts: tuple[tuple[int, ...], ...]) -> list[tuple[int, ...]]:
    """Each prompt's first _STEPS tokens from a one-stream engine, no end token."""
    engine = _engine(models)
    runs: list[tuple[int, ...]] = []
    for prompt in prompts:
        _load_prompt(engine, models, prompt)
        (tokens,) = engine.decode(_STEPS)
        runs.append(tokens)
    return runs


def _caches_of(engine: Any, stream: int) -> list[torch.Tensor]:  # noqa: ANN401 - loaded by path
    return [cache[stream].cpu() for cache in engine.buffers.keys + engine.buffers.values]


def test_four_streams_give_exactly_the_tokens_of_four_one_stream_decodes(
    context: MemoryContext, models: _Models
) -> None:
    alone = _alone(models, _PROMPTS)
    one = _engine(models)
    alone_caches = []
    for prompt in _PROMPTS:
        _load_prompt(one, models, prompt)
        one.decode(_STEPS)
        alone_caches.append(_caches_of(one, 0))
    del one
    engine = _engine(models, streams=4)
    for stream, prompt in enumerate(_PROMPTS):
        _load_prompt(engine, models, prompt, stream)
    before = context.stream_counters()
    together = engine.decode(_STEPS)
    delta = context.stream_counters().diff(before)
    assert list(together) == alone
    # Every cache slot each stream wrote, bit for bit: a stream's step depends on its own
    # prompt alone. (The one-stream engine's later slots hold an earlier prompt's steps.)
    for stream, prompt in enumerate(_PROMPTS):
        end = len(prompt) - 1 + _STEPS
        for got, want in zip(_caches_of(engine, stream), alone_caches[stream], strict=True):
            assert torch.equal(got[:end].view(torch.int16), want[:end].view(torch.int16)), stream
    assert delta.graph_replays == _STEPS
    # One read of every stream's state every 8 replays, and one of the tokens.
    print(  # noqa: T201 - the measurement is this test's output
        f"4 streams, {_STEPS} steps: tokens equal one-stream decodes; "
        f"{delta.usb_reads / _STEPS:.2f} USB reads and {delta.usb_writes / _STEPS:.2f} writes "
        "per step"
    )


def _ends(runs: list[tuple[int, ...]], chosen: tuple[int, ...]) -> list[int]:
    """Return the step at which each run first picks one of ``chosen`` (``_STEPS``: never)."""
    return [next((i for i, t in enumerate(run) if t in chosen), _STEPS) for run in runs]


def test_streams_end_at_different_steps_and_the_decode_stops_when_all_have(
    context: MemoryContext, models: _Models
) -> None:
    alone = _alone(models, _PROMPTS)
    # Search for end tokens that end the four streams at four different steps, all in the
    # first two read batches; the search is deterministic for the seeded model.
    chosen = None
    for candidate in itertools.product(*(sorted(set(run[1:14])) for run in alone)):
        ends = _ends(alone, candidate)
        if len(set(ends)) == len(ends) and max(ends) < 2 * 8:  # within two read batches
            chosen = candidate
            break
    assert chosen is not None, alone
    ends = _ends(alone, chosen)
    engine = _engine(models, chosen, streams=4)
    for stream, prompt in enumerate(_PROMPTS):
        _load_prompt(engine, models, prompt, stream)
    b = engine.buffers
    before_keys = [[c.clone() for c in _caches_of(engine, s)] for s in range(4)]
    before = context.stream_counters().graph_replays
    together = engine.decode(_STEPS, read_every=8)
    replays = context.stream_counters().graph_replays - before
    assert [len(t) for t in together] == [end + 1 for end in ends]
    assert list(together) == [run[: end + 1] for run, end in zip(alone, ends, strict=True)]
    # The host reads every 8 replays and stops once every stream has ended.
    assert replays == -(-(max(ends) + 1) // 8) * 8
    state = b.state.cpu().tolist()
    for stream, (prompt, end) in enumerate(zip(_PROMPTS, ends, strict=True)):
        position = len(prompt) - 1 + end + 1
        assert state[stream] == [alone[stream][end], position, end + 1, 1]
        assert engine.phase(stream) is engine_module.StreamPhase.ENDED
        # No step after a stream's end wrote its cache.
        for got, old in zip(_caches_of(engine, stream), before_keys[stream], strict=True):
            assert torch.equal(got[position:].view(torch.int16), old[position:].view(torch.int16))
    print(f"end tokens {chosen}: streams end at steps {ends}, {replays} replays")  # noqa: T201 - the measurement is this test's output


def test_a_smaller_second_batch_on_the_same_engine_leaves_the_idle_streams_untouched(
    context: MemoryContext, models: _Models
) -> None:
    alone = _alone(models, _PROMPTS)
    engine = _engine(models, streams=4)
    for stream, prompt in enumerate(_PROMPTS):
        _load_prompt(engine, models, prompt, stream)
    assert list(engine.decode(_STEPS)) == alone
    # The second batch: two prompts, in streams 0 and 1 swapped; streams 2 and 3 idled.
    _load_prompt(engine, models, _PROMPTS[1], 0)
    _load_prompt(engine, models, _PROMPTS[0], 1)
    engine.idle(2)
    engine.idle(3)
    b = engine.buffers
    idle_before = [_caches_of(engine, s) for s in (2, 3)]
    out_before = b.out[2:].cpu()
    before = context.stream_counters().graph_replays
    second = engine.decode(_STEPS - 4)
    assert context.stream_counters().graph_replays - before == _STEPS - 4
    assert second == (alone[1][: _STEPS - 4], alone[0][: _STEPS - 4], (), ())
    assert b.state[2:].cpu().tolist() == [[0, 0, 0, 1], [0, 0, 0, 1]]
    assert torch.equal(b.out[2:].cpu(), out_before)
    for stream, old in zip((2, 3), idle_before, strict=True):
        for got, want in zip(_caches_of(engine, stream), old, strict=True):
            assert torch.equal(got.view(torch.int16), want.view(torch.int16)), stream


def test_more_tokens_than_a_streams_slots_are_refused_before_any_replay(
    context: MemoryContext, models: _Models
) -> None:
    engine = _engine(models, streams=3)
    last = _CONFIG.slots - 1
    keys, values = (
        [c[:1].expand(last, -1, -1).clone() for c in cache] for cache in _prefill(models)
    )
    engine.load_prompt(1, keys, values, _PROMPT[-1], last)  # one slot left
    _load_prompt(engine, models, _PROMPT, 0)
    before = context.stream_counters().graph_replays
    for budget in (2, (5, 2, 0)):
        with pytest.raises(ValueError, match="stream 1 from position 31 would run past 32 slots"):
            engine.decode(budget)
    assert context.stream_counters().graph_replays == before
    # Each stream's own budget: stream 1 takes its last slot, stream 0 goes on to 5 tokens.
    tokens = engine.decode((5, 1, 0))
    assert [len(t) for t in tokens] == [5, 1, 0]
    assert context.stream_counters().graph_replays == before + 5
    assert engine.phase(1) is engine_module.StreamPhase.OVERRUN  # replayed past its budget
    with pytest.raises(ValueError, match=r"streams \[1\] were replayed past their budget"):
        engine.decode((1, 0, 0))
    assert context.stream_counters().graph_replays == before + 5


def _all_caches(engine: Any) -> torch.Tensor:  # noqa: ANN401 - loaded by path
    """Every key and value as int16 bits: [2, layers, streams, slots, kv_heads, head_dim]."""
    caches = engine.buffers.caches
    assert isinstance(caches, torch.Tensor)
    return caches.cpu().view(torch.int16)


def _changed_slots(before: torch.Tensor, after: torch.Tensor) -> set[tuple[int, int]]:
    """Return each (stream, slot) whose key or value changed in any layer."""
    differs = (before != after).flatten(start_dim=4).any(dim=4).any(dim=1).any(dim=0)
    return {(int(s), int(slot)) for s, slot in differs.nonzero().tolist()}


def test_a_stream_replayed_past_the_last_slot_writes_only_its_own_buffers(
    context: MemoryContext, models: _Models
) -> None:
    # Stream 1 starts at the last slot with a budget of 1 while stream 0 decodes 5 tokens, so
    # stream 1 is replayed 4 steps past its budget and past its cache. Only the kernels'
    # guards bound those 4 steps. Stream 2, idle, sits right after it: in the caches, stream
    # 1's slot 32 would be stream 2's slot 0.
    del context
    (alone,) = _alone(models, (_PROMPT,))
    engine = _engine(models, streams=3)
    last = _CONFIG.slots - 1
    keys, values = (
        [c[:1].expand(last, -1, -1).clone() for c in cache] for cache in _prefill(models)
    )
    engine.load_prompt(1, keys, values, _PROMPT[-1], last)
    _load_prompt(engine, models, _PROMPT, 0)
    b = engine.buffers
    b.out.fill_(_OUT_SENTINEL)
    caches_before = _all_caches(engine)
    tokens = engine.decode((5, 1, 0))
    caches_after = _all_caches(engine)
    out = b.out.cpu().tolist()
    state = b.state.cpu().tolist()

    # Stream 0's tokens are its one-stream decode's: catches an overrun stream's rows (its
    # stale attention output, its argmax) leaking into another stream's.
    assert tokens[0] == alone[:5]
    assert len(tokens[1]) == 1
    assert engine.phase(1) is engine_module.StreamPhase.OVERRUN
    # Stream 1's row. begin wrote [first token, 31, 0, 0]. Each of the 5 replays runs finish
    # for it: its done flag stays clear (no end tokens) and its count stays below max_new
    # (24), so each writes out[1][count], the token, position + 1 and count + 1. Position:
    # 31 + 5 = 36, past the 32 slots; count 5; done 0; the token is the last one finish wrote,
    # out[1][4]. Catches finish not advancing (or advancing position and count apart), a
    # done flag set by anything but an end token, and a token that is not out's last entry.
    assert state[1] == [out[1][4], last + 5, 5, 0]
    assert out[1][:1] == list(tokens[1])
    # Entries 5 on are untouched: catches finish writing out at anything but its count.
    assert out[1][5:] == [_OUT_SENTINEL] * (_MAX_NEW - 5)
    # The idle stream: catches any kernel writing a done stream's state or out row.
    assert state[2] == [0, 0, 0, 1]
    assert out[2] == [_OUT_SENTINEL] * _MAX_NEW
    # The only cache slots that changed: stream 0's five (5 to 9) and stream 1's slot 31, the
    # one its first step wrote. Stream 1's slots below 31 are its prompt's, unchanged, and
    # its 4 steps past the cache wrote no slot. Catches attend dropping its `position >=
    # slots` guard (stream 1's positions 32 to 35 are stream 2's slots 0 to 3), attend
    # writing a slot other than the position, and any write to the idle stream's cache.
    expected = {(0, slot) for slot in range(_LENGTH, _LENGTH + 5)} | {(1, last)}
    assert _changed_slots(caches_before, caches_after) == expected


def test_a_stream_that_reaches_max_new_on_the_device_stops_while_another_goes_on(
    context: MemoryContext, models: _Models
) -> None:
    # Stream 0 decodes 20 tokens, then 4 more (to max_new, 24) while stream 2 decodes 10, so
    # it is replayed 6 steps past max_new. Stream 1, idle, sits right after it: stream 0's
    # out entry 24 would be stream 1's entry 0.
    del context
    one = _engine(models)
    _load_prompt(one, models, _PROMPT)
    (alone,) = one.decode(_MAX_NEW)
    _load_prompt(one, models, _VARIED_PROMPT)
    (alone_varied,) = one.decode(10)
    del one
    assert len(alone) == _MAX_NEW
    engine = _engine(models, streams=3)
    _load_prompt(engine, models, _PROMPT, 0)
    assert engine.decode((20, 0, 0)) == (alone[:20], (), ())
    _load_prompt(engine, models, _VARIED_PROMPT, 2)
    b = engine.buffers
    b.out[1:].fill_(_OUT_SENTINEL)
    caches_before = _all_caches(engine)
    tokens = engine.decode((4, 0, 10))
    caches_after = _all_caches(engine)
    out = b.out.cpu().tolist()
    state = b.state.cpu().tolist()

    # Each live stream's tokens are its one-stream decode's: catches a stream at max_new
    # leaking into another stream's rows. (On this seeded model _PROMPT's tokens repeat one
    # id from the fourth on, so stream 2's ten tokens, all different, carry most of this.)
    assert tokens == (alone[20:], (), alone_varied)
    assert engine.phase(0) is engine_module.StreamPhase.OVERRUN
    # Stream 0's out row holds exactly its 24 tokens (the row has max_new entries), and the
    # idle stream 1's row after it is untouched: catches finish dropping its `count <
    # max_new` guard, whose next write, out[0][24], is out[1][0].
    assert out[0] == list(alone)
    assert out[1] == [_OUT_SENTINEL] * _MAX_NEW
    # Stream 0's row. The first decode left [alone[19], 5 + 20, 20, 0]; its first 4 replays
    # here advance it to [alone[23], 29, 24, 0]; on the 6 after them finish returns at count
    # 24 >= max_new and no other kernel writes the row, so it stays. Catches finish
    # advancing position, count or token past max_new.
    assert state[0] == [alone[-1], _LENGTH + _MAX_NEW, _MAX_NEW, 0]
    # Stream 2 delivered its 10 tokens from position 5: [alone_varied[9], 15, 10, 0].
    assert state[2] == [alone_varied[-1], _LENGTH + 10, 10, 0]
    assert state[1] == [0, 0, 0, 1]
    # The only cache slots that changed: stream 0's 25 to 28 (its 4 tokens' steps) and 29
    # (the position it stopped at, which attend rewrites on each of the 6 later steps), and
    # stream 2's 5 to 14. Stream 0's slots 30 and 31 are untouched. Catches the position
    # advancing past max_new (attend would write 30 and 31), attend writing a slot other than
    # the position, and any write to the idle stream's cache.
    expected = {(0, slot) for slot in range(_LENGTH + 20, _LENGTH + _MAX_NEW + 1)}
    expected |= {(2, slot) for slot in range(_LENGTH, _LENGTH + 10)}
    assert _changed_slots(caches_before, caches_after) == expected
