r"""nanoGPT's ``sample`` on the RTX 4090: random numbers, sort, top-k, multinomial and generation.

Each check reads every output value back and compares it with a reference computed on the host,
prints ``name: N of M outside tolerance (tolerance); seconds``, and fails on any value outside.
The bodies (``rand_check`` and the rest) run on whatever context is registered:
``tests/unit/pytorch/test_nv_device.py`` runs them on ``NvMemoryContext`` over a stand-in card
off the card, which says what is called and with what bytes, nothing about the card's numbers.

What each part proves, and what it does not:

* ``torch.rand``: every value equals ``tests/fakes/random_reference.uniform`` for the generator's
  seed and offset, bit for bit (each is a 24-bit integer times 2**-24, a float32 exactly). That
  is the kernel's hash, scale, counter and indexing on the card. ``torch.randn`` is checked within
  rtol 1e-5, atol 1e-5 of the host model's Box-Muller (CUDA's ``logf`` and ``cosf`` round
  differently from the host's, and the host computes in float64: a few 1e-6 at most for
  ``|z| <= 5.8``), and against ``tests/e2e/hardware/test_rng.py``'s mean and deviation bounds.
  Neither is a test of randomness quality beyond those bounds.
* ``torch.sort`` and ``torch.topk`` at widths 65 (one ``SORT_LDS`` launch) and 4,096 (the merge
  path: ``SORT_BLOCK_INIT``, three ``SORT_MERGE_PASS`` launches, ``SORT_SCATTER_OUT``), FP32 with
  ties, NaN, both zeros and both infinities, and INT64 with ties, ascending and descending:
  values and indices exactly CPU PyTorch's stable sort (ties by index, NaN last ascending, first
  descending). ``topk`` is compared with the stable sort's first k, which is what the kernel
  gives; CPU ``topk`` itself orders ties by no rule. INT32, UINT8 and BOOL keys are left to the
  unit tests (same kernel text, other ``#define`` s); FP16 and BF16 keys are refused.
* ``torch.multinomial(probs, 1)``: the token is the CPU's Gumbel-max argmax for the same uniform
  draw (the generator's seed and offset through the host model, then the same float32 steps).
  It proves the draw, the ``log`` chain and the argmax on the card agree with the CPU wherever the
  two best scores are at least 1e-4 apart, which the test checks first on the CPU (the draw is
  fixed by the seed). It covers 4 rows of 65 categories, one draw each: 4 tokens, not a test
  of the distribution.
* Generation, with nanoGPT's own ``generate``: a model trained for 150 Adam steps on the CPU on a
  fixed corpus with a rule to learn (so greedy decoding does not repeat one token), moved to the
  card. (a) Greedy (``top_k=1``), 64 new tokens: exactly the CPU's ids. Sound because the CPU's
  two best logits differ by at least 1e-3 at every step (checked) while the card's logits are
  within 1e-5 of the CPU's (the last window's logits are compared at the training test's rtol
  1e-4, atol 1e-5). (b) Sampled with the example's defaults (``temperature=0.8``,
  ``top_k=min(200, vocabulary)``): two runs from the same device seed give the same ids, and
  every sampled token is in the CPU's top k for the CPU's logits of the same prefix. The card's
  generator is not CPU PyTorch's, so sampled ids are not compared with a CPU run. At the
  example's vocabulary (65) its top k is every token and that check proves nothing, so a third
  run there uses ``top_k=10``. That one is a probabilistic check, not a proof: a token outside
  the CPU's top 10 would show a missing or wrong mask (the ``topk`` threshold or the ``-inf``
  write), but a pass shows only that none of the 64 draws fell outside, which a broken mask
  could also give if the model put little weight outside its top 10 (the corpus's one-in-ten
  noise makes that weight real, so a broken mask would very likely show, not surely). At 2,048
  the example's top k is 200 of them, the same kind of check, and the sort is the merge path.
  Nothing here checks text quality.

Times: each sort is timed from a synchronize to the synchronize after it; the largest (width
4,096, 16 rows, the merge path, five launches in one flush) is printed for comparison with the
1 s flush wait. Generation prints tokens a second.

Skipped with no dock, or with any card but the RTX 4090 in it. After the close, the card is
checked reset. Run alone:

    CHESTNUT_RUN_HARDWARE_TESTS=1 uv run --no-sync pytest -n 0 -m hardware -s \
        tests/e2e/test_nvidia_sample_hardware.py
"""

import random
import time
import traceback
from collections.abc import Callable, Generator
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

import pytest
import torch

from chestnut_pci.usb import discover_usb_devices
from chestnut_py import register_device
from chestnut_runtime import open_card_context
from chestnut_runtime.nv_card import NV_PFB_PRI_MMU_WPR2_ADDR_HI
from tests.e2e.nv_hardware import assert_tinygrad_came_from_the_copy, rtx_4090_in_the_dock
from tests.e2e.test_nvidia_nanogpt_hardware import _nanogpt
from tests.fakes import random_reference

pytestmark = pytest.mark.hardware

D = "chestnut"
_GUMBEL_EPS = 2.0**-24  # _coverage.multinomial's
_MEAN_TOLERANCE = 0.05  # tests/e2e/hardware/test_rng.py's
_STDDEV_TOLERANCE = 0.05
_RTOL, _ATOL = 1e-4, 1e-5  # tests/e2e/hardware/test_nanogpt.py's, for the logits
_BLOCK = 16


@dataclass(frozen=True, slots=True)
class Check:
    """One comparison: how many of how many values were outside the tolerance, and the time."""

    name: str
    outside: int
    total: int
    tolerance: str
    seconds: float

    def line(self) -> str:
        return (
            f"{self.name}: {self.outside} of {self.total} outside tolerance ({self.tolerance}); "
            f"{self.seconds:.3f} s"
        )


def _report(check: Check) -> Check:
    print(check.line())  # noqa: T201 - opted-in runs report raw evidence
    return check


def _timed(call: Callable[[], Any]) -> tuple[Any, float]:
    torch.chestnut.synchronize()  # ty: ignore[missing-attribute]
    began = time.perf_counter()
    result = call()
    torch.chestnut.synchronize()  # ty: ignore[missing-attribute]
    return result, time.perf_counter() - began


def _state(generator: torch.Generator) -> tuple[int, int]:
    seed, offset = (int(word) for word in generator.get_state().view(torch.int64).tolist())
    return seed & (2**64 - 1), offset & (2**64 - 1)


# -- random numbers ----------------------------------------------------------------------------
def rand_check(count: int) -> Check:
    """``torch.rand`` on the card against the host model of the kernel's generator, exactly."""
    generator = torch.Generator(device=D).manual_seed(20261220)
    seed, offset = _state(generator)
    values, seconds = _timed(lambda: torch.rand(count, generator=generator, device=D))
    expected = torch.tensor(random_reference.uniform(seed, offset, count), dtype=torch.float32)
    outside = int((values.cpu() != expected).sum())
    return _report(Check(f"rand {count}", outside, count, "exact", seconds))


def randn_check(count: int) -> Check:
    """``torch.randn`` on the card against the host model, and test_rng's bounds."""
    generator = torch.Generator(device=D).manual_seed(20261221)
    seed, offset = _state(generator)
    values, seconds = _timed(lambda: torch.randn(count, generator=generator, device=D))
    got = values.cpu().double()
    expected = torch.tensor(random_reference.normal(seed, offset, count), dtype=torch.float64)
    close = torch.isclose(got, expected, rtol=1e-5, atol=1e-5)
    assert abs(got.mean().item()) < _MEAN_TOLERANCE
    assert abs(got.std().item() - 1.0) < _STDDEV_TOLERANCE
    outside = int((~close).sum())
    return _report(Check(f"randn {count}", outside, count, "rtol 1e-5, atol 1e-5", seconds))


# -- sort and topk -----------------------------------------------------------------------------
def _sort_keys(dtype: torch.dtype, rows: int, width: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(rows * 10_000 + width)
    if dtype is torch.int64:
        pool = torch.randint(-(2**62), 2**62, (width // 4 + 1,), generator=generator)
        return pool[torch.randint(0, pool.numel(), (rows, width), generator=generator)]
    keys = torch.randint(-width, width, (rows, width), generator=generator).float() / 8
    specials = torch.tensor([float("nan"), -0.0, 0.0, float("inf"), -float("inf"), float("nan")])
    keys[:, : len(specials)] = specials[:width]
    return keys[:, torch.randperm(width, generator=generator)]


def _same(got: torch.Tensor, expected: torch.Tensor) -> int:
    """Return how many elements differ, NaN equal to NaN."""
    if got.is_floating_point():
        both_nan = got.isnan() & expected.isnan()
        return int(((got != expected) & ~both_nan).sum())
    return int((got != expected).sum())


def sort_checks(widths: tuple[int, ...], rows: int) -> list[Check]:
    """``torch.sort`` and ``torch.topk`` on the card against CPU PyTorch's stable sort."""
    checks = []
    for dtype in (torch.float32, torch.int64):
        for width in widths:
            keys = _sort_keys(dtype, rows, width)
            on_card = keys.to(D)
            for descending in (False, True):
                (values, indices), seconds = _timed(
                    lambda x=on_card, d=descending: torch.sort(x, dim=-1, descending=d)
                )
                expected = torch.sort(keys, dim=-1, descending=descending, stable=True)
                outside = _same(values.cpu(), expected.values)
                outside += _same(indices.cpu(), expected.indices)
                order = "descending" if descending else "ascending"
                name = f"sort {dtype} {rows}x{width} {order}"
                checks.append(_report(Check(name, outside, 2 * keys.numel(), "exact", seconds)))
            k = min(200, width)
            (values, indices), seconds = _timed(lambda x=on_card, k=k: torch.topk(x, k))
            expected = torch.sort(keys, dim=-1, descending=True, stable=True)
            outside = _same(values.cpu(), expected.values[:, :k])
            outside += _same(indices.cpu(), expected.indices[:, :k])
            name = f"topk {k} of {dtype} {rows}x{width}"
            checks.append(_report(Check(name, outside, 2 * rows * k, "exact", seconds)))
    return checks


# -- multinomial ---------------------------------------------------------------------------------
def multinomial_check(rows: int, categories: int) -> Check:
    """``torch.multinomial(probs, 1)`` on the card against the CPU's Gumbel-max on the same draw."""
    probs = torch.softmax(
        torch.randn(rows, categories, generator=torch.Generator().manual_seed(9)), -1
    )
    generator = torch.Generator(device=D).manual_seed(20261222)
    seed, offset = _state(generator)
    on_card = probs.to(D)
    draws, seconds = _timed(lambda: torch.multinomial(on_card, 1, generator=generator))
    uniform = random_reference.uniform(seed, offset, rows * categories)
    noise = torch.tensor(uniform, dtype=torch.float32).view(rows, 1, categories)
    noise = noise * (1.0 - 2 * _GUMBEL_EPS) + _GUMBEL_EPS  # _generic.uniform_'s two steps
    scores = probs.log().unsqueeze(1) - noise.log().neg().log()
    best = scores.squeeze(1).topk(2).values
    assert bool(((best[:, 0] - best[:, 1]) > 1e-4).all()), "a near-tie: the check is unsound"
    expected = scores.argmax(-1)
    outside = int((draws.cpu() != expected).sum())
    return _report(Check(f"multinomial {rows}x{categories}", outside, rows, "exact", seconds))


# -- generation --------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class Trained:
    """A nanoGPT trained on the CPU, and the corpus it learned, for a prompt."""

    model: Any
    corpus: torch.Tensor


def trained_gpt(vocab: int) -> Trained:
    """Train nanoGPT 150 Adam steps on the CPU on a corpus with a rule, from a fixed seed."""
    module = _nanogpt()
    torch.manual_seed(20261104 + vocab)
    config = module.GPTConfig(
        block_size=_BLOCK, vocab_size=vocab, n_layer=2, n_head=2, n_embd=32, dropout=0.0, bias=True
    )
    model = module.GPT(config)
    draw = random.Random(vocab)  # noqa: S311 - a fixed corpus, not security
    corpus = [1]
    for _ in range(4095):  # the next token is 5 x + 3 mod 61, one time in ten any token
        rule = (corpus[-1] * 5 + 3) % 61
        corpus.append(rule if draw.random() > 0.1 else draw.randrange(vocab))
    data = torch.tensor(corpus)
    # Adam by hand: torch.optim's step asks PyTorch's current accelerator whether it is capturing,
    # which opens the card if chestnut is registered and no context is open yet. Training on the
    # CPU must never reach the dock.
    parameters = list(model.parameters())
    moments = [(torch.zeros_like(p), torch.zeros_like(p)) for p in parameters]
    for step in range(1, 151):
        starts = [draw.randrange(len(corpus) - _BLOCK - 1) for _ in range(16)]
        x = torch.stack([data[s : s + _BLOCK] for s in starts])
        y = torch.stack([data[s + 1 : s + _BLOCK + 1] for s in starts])
        _, loss = model(x, y)
        loss.backward()
        with torch.no_grad():
            for parameter, (mean, square) in zip(parameters, moments, strict=True):
                grad = parameter.grad
                assert grad is not None
                mean.mul_(0.9).add_(grad, alpha=0.1)
                square.mul_(0.999).addcmul_(grad, grad, value=0.001)
                rate = 3e-3 * (1 - 0.999**step) ** 0.5 / (1 - 0.9**step)
                parameter.sub_(rate * mean / (square.sqrt() + 1e-8))
                parameter.grad = None
    return Trained(model.eval(), data)


def _logits(model: Any, tokens: torch.Tensor) -> torch.Tensor:  # noqa: ANN401 - nanoGPT's GPT
    with torch.no_grad():
        logits, _ = model(tokens[:, -_BLOCK:])
    assert isinstance(logits, torch.Tensor)
    return logits[:, -1, :]


def greedy_check(trained: Trained, new_tokens: int) -> Check:
    """Greedy generation on the card gives exactly the CPU's token ids (see the top)."""
    prompt = trained.corpus[:8].view(1, 8)
    with torch.no_grad():
        cpu = trained.model.generate(prompt, new_tokens, top_k=1)
    for t in range(prompt.size(1), cpu.size(1)):
        best = _logits(trained.model, cpu[:, :t]).topk(2).values[0]
        assert best[0] - best[1] > 1e-3, f"step {t}: a near-tie, the exact check is unsound"
    on_card = deepcopy(trained.model).to(D)
    began = time.perf_counter()
    with torch.no_grad():
        tokens = on_card.generate(prompt.to(D), new_tokens, top_k=1).cpu()
    seconds = time.perf_counter() - began
    vocab = trained.model.config.vocab_size
    print(f"greedy, vocabulary {vocab}: {new_tokens / seconds:.1f} tokens/s")  # noqa: T201
    window = _logits(on_card, tokens.to(D)).cpu()
    expected = _logits(trained.model, tokens)
    error = (window - expected).abs().max().item()
    print(f"greedy, vocabulary {vocab}: last window's logits, max error {error:.2e}")  # noqa: T201
    torch.testing.assert_close(window, expected, rtol=_RTOL, atol=_ATOL)
    assert len(set(cpu[0, 8:].tolist())) > 1, "greedy repeats one token: a weak check"
    outside = int((tokens != cpu).sum())
    name = f"greedy {new_tokens} tokens, vocabulary {vocab}"
    return _report(Check(name, outside, new_tokens, "exact", seconds))


def sampled_check(trained: Trained, new_tokens: int, top_k: int = 200) -> Check:
    """Check sampled generation is reproducible from a seed, each token in the CPU's top k."""
    prompt = trained.corpus[:8].view(1, 8).to(D)
    on_card = deepcopy(trained.model).to(D)
    vocab = trained.model.config.vocab_size
    k = min(top_k, vocab)  # 200 is the example's top_k, capped as nanoGPT's generate caps it
    runs = []
    began = time.perf_counter()
    for _ in range(2):
        torch.chestnut.manual_seed(1337)  # ty: ignore[missing-attribute]
        with torch.no_grad():
            runs.append(on_card.generate(prompt, new_tokens, temperature=0.8, top_k=k).cpu())
    seconds = (time.perf_counter() - began) / 2
    print(f"sampled, vocabulary {vocab}: {new_tokens / seconds:.1f} tokens/s")  # noqa: T201
    assert torch.equal(runs[0], runs[1]), "two runs from one seed differ"
    tokens = runs[0]
    outside = 0
    for t in range(8, tokens.size(1)):
        top = set((_logits(trained.model, tokens[:, :t]) / 0.8).topk(k).indices[0].tolist())
        outside += int(tokens[0, t].item()) not in top
    name = f"sampled {new_tokens} tokens in the CPU's top {k} of {vocab}"
    return _report(Check(name, outside, new_tokens, "in the set", seconds))


# -- on the card ---------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def card() -> Generator[None]:
    """Hold the RTX 4090 as PyTorch's device for the module; check the card reset after."""
    if not discover_usb_devices():
        pytest.skip("no Chestnut dock is connected")
    with rtx_4090_in_the_dock():  # skips any other card; an AMD card is not written to
        pass
    from chestnut_runtime.nv_memory_context import NvMemoryContext  # noqa: PLC0415 - TinyGrad

    began = time.perf_counter()
    context = open_card_context()
    print(f"open_card_context: {time.perf_counter() - began:.1f} s")  # noqa: T201
    assert isinstance(context, NvMemoryContext)
    with context:
        register_device(context)
        yield
        assert_tinygrad_came_from_the_copy()
    with rtx_4090_in_the_dock() as (session, endpoint):
        wpr2 = session.pcie_peek_u32(endpoint.bar(0).base + NV_PFB_PRI_MMU_WPR2_ADDR_HI)
        print(f"after the context's close: WPR2 0x{wpr2:08X}")  # noqa: T201
        assert wpr2 == 0, "the context's close did not reset the card"


def _passes(checks: Callable[[], list[Check]]) -> None:
    # Format a failure as text so its frames do not keep device tensors past the close.
    failure, found = None, []
    try:
        found = checks()
    except Exception:  # noqa: BLE001 - re-raised below without the frames
        failure = traceback.format_exc()
    if failure is not None:
        raise AssertionError(failure)
    assert [c.line() for c in found if c.outside] == []


@pytest.mark.usefixtures("card")
def test_rand_and_randn_on_the_rtx_4090_are_the_generators() -> None:
    _passes(lambda: [rand_check(100_003), randn_check(100_003)])


@pytest.mark.usefixtures("card")
def test_sort_topk_and_multinomial_on_the_rtx_4090_match_cpu() -> None:
    def checks() -> list[Check]:
        found = sort_checks((65, 4096), rows=16)
        largest = max((c for c in found if "4096" in c.name), key=lambda c: c.seconds)
        print(f"largest sort (width 4096, merge path): {largest.seconds:.3f} s")  # noqa: T201
        return [*found, multinomial_check(rows=4, categories=65)]

    _passes(checks)


@pytest.mark.usefixtures("card")
def test_nanogpt_generation_on_the_rtx_4090() -> None:
    def checks() -> list[Check]:
        found: list[Check] = []
        for vocab in (65, 2048):
            trained = trained_gpt(vocab)
            found += [greedy_check(trained, 64), sampled_check(trained, 64)]
            if vocab == 65:  # the example's top_k covers all 65: also a top k that is not all
                found.append(sampled_check(trained, 64, top_k=10))
        return found

    _passes(checks)
