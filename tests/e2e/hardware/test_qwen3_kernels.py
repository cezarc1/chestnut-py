import gc
import importlib.util
import math
import statistics
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import pytest
import torch
import torch.nn.functional as F  # noqa: N812 - PyTorch convention

from chestnut_py import register_device
from chestnut_runtime import DEFAULT_STREAM_OPTIONS, MemoryContext

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Sequence
    from types import ModuleType

    from chestnut_runtime import AmdCustomLaunchSpec, StreamCounters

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
Norm = kernels.Norm

_CONFIGS = {
    "small": reference.DecoderConfig(
        layers=1, hidden=64, intermediate=128, heads=4, kv_heads=2, head_dim=16, vocab=97
    ),
    # The Qwen3-ASR decoder's shapes; one layer is enough to exercise every kernel.
    "full": reference.DecoderConfig(layers=1),
}
_SEED = 20261218
_U = 2.0**-24  # FP32 unit roundoff
_GUARD = 64  # elements of sentinel on each side of every buffer
# Guard and "never written" values: exact in BF16 and FP32 and not an integer, so no integer
# sum and no copied BF16 value of the tests' integer inputs can equal it. Integer buffers get
# -7, which no token, position or count here equals.
_SENTINEL = -7.25
_INT_SENTINEL = -7
_TICKS_PER_SECOND = 100_000_000
_COLD_BYTES = 160 << 20  # five times the 32 MB Infinity Cache: timed reads come from DRAM
_WARMUPS = 3
_ITERATIONS = 20
_FLOOR_GB_PER_SECOND = 150.0
_LAYERS = 28
# Stream counts that cover one stream, one tile of 16 and its edges, a second tile, the limit.
_STREAM_COUNTS = (1, 2, 16, 17, 32)


@pytest.fixture(scope="module")
def context() -> "Generator[MemoryContext]":
    with MemoryContext.open(
        timeout=60.0, stream_options=replace(DEFAULT_STREAM_OPTIONS, trace=True)
    ) as opened:
        register_device(opened)
        yield opened
        gc.collect()


@pytest.fixture(scope="module")
def compiled() -> Any:  # noqa: ANN401 - decode_kernels.py is loaded by path
    return kernels.compile_decode_kernels()


@pytest.fixture(scope="module")
def models() -> "Generator[dict[str, Any]]":
    """CPU decoders by size, built on first use: FP32 modules holding BF16 weight values."""
    cache: dict[str, Any] = {}
    yield cache
    cache.clear()


def _model(models: dict[str, Any], size: str) -> Any:  # noqa: ANN401 - loaded by path
    if size not in models:
        decoder = reference.ReferenceDecoder(_CONFIGS[size])
        reference.randomize_(decoder, _SEED)
        models[size] = decoder.to(torch.bfloat16).float().requires_grad_(requires_grad=False)
    return models[size]


def _vector(size: int, seed: int, scale: float = 1.0) -> torch.Tensor:
    return torch.randn(size, generator=torch.Generator().manual_seed(seed)) * scale


def _bf16(parameter: torch.Tensor) -> torch.Tensor:
    return parameter.detach().to(torch.bfloat16)


def _integers(shape: tuple[int, ...], bound: int, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(-bound, bound + 1, shape, generator=generator).float()


def _states(*rows: tuple[int, int, int, int]) -> torch.Tensor:
    """int32 [streams, STATE_SIZE]: (token, position, count, done) per stream."""
    return torch.tensor(rows, dtype=torch.int32)


def _done_streams(streams: int) -> tuple[int, ...]:
    """Streams marked done among live ones: one in each tile, and the last stream."""
    if streams == 1:
        return ()
    return tuple(sorted({1, streams - 1} | ({16} if streams > 16 else set())))


def _sentinel(dtype: torch.dtype) -> float:
    return float(_INT_SENTINEL) if dtype in {torch.int32, torch.int64} else _SENTINEL


@dataclass(frozen=True, slots=True)
class _Run:
    after: dict[str, torch.Tensor]  # every buffer read back, guard bands removed
    broken_guards: tuple[str, ...]  # buffers whose guard bands changed
    labels: tuple[str, ...]  # what the stream trace saw launched


def _launch_guarded(
    context: MemoryContext,
    build: "Callable[[dict[str, torch.Tensor]], Sequence[AmdCustomLaunchSpec]]",
    buffers: dict[str, torch.Tensor],
) -> _Run:
    """Run launches with every buffer between sentinel guard bands; return host copies."""
    padded = {}
    for name, tensor in buffers.items():
        guard = torch.full((_GUARD,), _sentinel(tensor.dtype), dtype=tensor.dtype)
        padded[name] = torch.cat((guard, tensor.reshape(-1), guard)).to("chestnut")
    views = {name: padded[name][_GUARD:-_GUARD].view(t.shape) for name, t in buffers.items()}
    specs = build(views)
    trace = context.stream_trace()  # None until the first launch of the context
    before = 0 if trace is None else len(trace.records())
    for spec in specs:
        context.run_amd_custom_kernel(spec)
    results = {name: tensor.cpu() for name, tensor in padded.items()}
    trace = context.stream_trace()
    assert trace is not None
    broken = tuple(
        name
        for name, result in results.items()
        if not bool(
            (torch.cat((result[:_GUARD], result[-_GUARD:])) == _sentinel(result.dtype)).all()
        )
    )
    del padded, views
    return _Run(
        after={name: results[name][_GUARD:-_GUARD].view(t.shape) for name, t in buffers.items()},
        broken_guards=broken,
        labels=tuple(record.kernel for record in trace.records()[before:]),
    )


def _bits(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.reshape(-1).view(torch.uint8)


def _same_bits(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Bit patterns equal, so a NaN counts as unchanged."""
    return torch.equal(_bits(a.contiguous()), _bits(b.contiguous()))


def _assert_unchanged(run: _Run, buffers: dict[str, torch.Tensor], names: "Sequence[str]") -> None:
    changed = [name for name in names if not _same_bits(run.after[name], buffers[name])]
    assert changed == [], f"changed {changed}"


def _assert_within(
    name: str, actual: torch.Tensor, expected: torch.Tensor, bound: torch.Tensor
) -> None:
    error = (actual.double() - expected.double()).abs().reshape(-1)
    ratio = error / bound.double().reshape(-1)
    worst = int(torch.argmax(ratio))
    print(  # noqa: T201 - the measurement is this test's output
        f"{name}: {expected.numel()} outputs, worst error {float(error[worst]):.3g} is "
        f"{float(ratio[worst]):.3f} of its bound (element {worst})"
    )
    assert bool((ratio <= 1.0).all()), (name, worst, float(error[worst]))


def _assert_rounds(
    name: str, written: torch.Tensor, exact: torch.Tensor, bound: torch.Tensor
) -> None:
    """Check ``written`` (BF16) is ``exact`` (FP32) rounded once to nearest even, bitwise.

    ``bound`` is how far the kernel's own FP32 value may be from ``exact``.

    Where the two FP32 values may lie on either side of a BF16 rounding boundary (``exact +-
    bound`` rounds to two neighbours), either neighbour is accepted; the count is printed.
    """
    low = (exact.double() - bound.double()).float().to(torch.bfloat16)
    high = (exact.double() + bound.double()).float().to(torch.bfloat16)
    nearest = exact.float().to(torch.bfloat16)
    determined = low == high
    differ = int((written.view(torch.int16) != nearest.view(torch.int16)).sum())
    print(  # noqa: T201 - the measurement is this test's output
        f"{name}: {exact.numel()} BF16 values, {int((~determined).sum())} within FP32 error "
        f"of a rounding boundary, {differ} differ from the reference's rounding"
    )
    assert torch.equal(written[determined].view(torch.int16), nearest[determined].view(torch.int16))
    assert bool(((written >= low) & (written <= high)).all())


def _normed_error(k: int) -> float:
    """Per side, |computed - exact| <= this * |h[i]| for one element of an RMSNorm.

    The sum of k squares (positive terms) is within k*u relative in any order; the mean,
    + eps, sqrt (which halves the relative error) and the reciprocal add a rounding each, so
    the scale is within (k/2 + 3)u, and gain * (x * scale) two more: (k/2 + 5)u. Three more
    cover a GPU sqrt or division up to 2 ulp off and the second-order terms.
    """
    return (k / 2 + 8) * _U


# Norm ------------------------------------------------------------------------------------


@pytest.mark.parametrize("size", list(_CONFIGS))
@pytest.mark.parametrize("streams", [1, 3, 32])
def test_norm_rounds_the_reference_rmsnorm_once_per_stream(
    context: MemoryContext,
    compiled: Any,  # noqa: ANN401 - loaded by path
    models: dict[str, Any],
    size: str,
    streams: int,
) -> None:
    model = _model(models, size)
    config = model.config
    norm = model.layers[0].input_layernorm
    # Each stream its own vector and scale, so a stream normed with another's sum shows.
    x = torch.stack([_vector(config.hidden, _SEED + s, 0.01 * 2.0**s) for s in range(streams)])
    done = _done_streams(streams)
    buffers = {
        "state": _states(*((5, 9, 4, int(s in done)) for s in range(streams))),
        "x": x,
        "gain": _bf16(norm.weight),
        "h": torch.full((streams, config.hidden), _SENTINEL, dtype=torch.bfloat16),
    }
    run = _launch_guarded(
        context,
        lambda d: [
            kernels.norm(
                compiled,
                d["state"],
                d["x"],
                d["gain"],
                d["h"],
                eps=config.norm_eps,
                label=Norm.ATTN,
            )
        ],
        buffers,
    )
    assert run.labels == ("attn_norm",)
    assert run.broken_guards == ()
    _assert_unchanged(run, buffers, ("state", "x", "gain"))
    for s in range(streams):
        if s in done:  # a done stream's row keeps its sentinels
            assert _same_bits(run.after["h"][s], buffers["h"][s]), s
            continue
        # Both sides FP32 (the reference's FP32 RMSNorm of the FP32 residual); the kernel then
        # rounds once to BF16, the operand the weight kernel reads.
        exact = norm(x[s][None])[0]
        bound = 2 * _normed_error(config.hidden) * exact.abs()
        _assert_rounds(f"attn_norm stream {s}", run.after["h"][s], exact, bound)


def test_norm_follows_eps(
    context: MemoryContext,
    compiled: Any,  # noqa: ANN401 - loaded by path
    models: dict[str, Any],
) -> None:
    # x of mean square near eps: the scale is 1 / sqrt(2 eps) rather than 1 / sqrt(eps), so a
    # kernel that dropped or changed eps would be off by order 1.
    model = _model(models, "small")
    config = model.config
    norm = model.layers[0].input_layernorm
    x = _vector(config.hidden, _SEED + 8, config.norm_eps**0.5)
    exact = norm(x[None])[0]
    without_eps = reference.RMSNorm(config.hidden, 1e-30)
    without_eps.weight.data.copy_(norm.weight)
    moved = without_eps(x[None])[0].detach() - exact
    bound = 2 * _normed_error(config.hidden) * exact.abs()
    assert bool((moved.abs() > 50 * (bound + 2.0**-8 * exact.abs())).any())
    buffers = {
        "state": _states((5, 9, 4, 0)),
        "x": x[None],
        "gain": _bf16(norm.weight),
        "h": torch.full((1, config.hidden), _SENTINEL, dtype=torch.bfloat16),
    }
    run = _launch_guarded(
        context,
        lambda d: [
            kernels.norm(
                compiled, d["state"], d["x"], d["gain"], d["h"], eps=config.norm_eps, label=Norm.MLP
            )
        ],
        buffers,
    )
    assert run.labels == ("mlp_norm",)
    assert run.broken_guards == ()
    _assert_rounds("mlp_norm near eps", run.after["h"][0], exact, bound)


# Weight kernels ----------------------------------------------------------------------------


def _silu_error(gate: torch.Tensor) -> torch.Tensor:
    """Return the relative error per side of silu(g) * up in FP32 from exact g and up.

    exp to 2 ulp, the add, the division, the product and one spare (6u), and the exponent's
    own range reduction, up to 2|g| ulp for large |g| (exp's error grows with its argument).
    """
    return (6 + 2 * gate.double().abs()) * _U


_WEIGHT_KERNELS = ("attn_in", "head", "mlp_in", "attn_out", "mlp_out")


def _weight_launch(
    compiled: Any,  # noqa: ANN401 - loaded by path
    kernel: str,
    d: dict[str, torch.Tensor],
) -> "AmdCustomLaunchSpec":
    """One weight kernel on the test's buffers: ``a`` the operand rows, ``out`` the output.

    All five take (state, all_done, operand rows, their weights, output) in that order.
    """
    weights = [d[name] for name in ("w0", "w1", "w2") if name in d]
    launch = _WEIGHT_LAUNCHES[kernel]
    spec = launch(compiled, d["state"], d["all_done"], d["a"], *weights, d["out"])
    return cast("AmdCustomLaunchSpec", spec)


_WEIGHT_LAUNCHES = {
    "attn_in": kernels.attn_in,
    "head": kernels.head,
    "mlp_in": kernels.mlp_in,
    "attn_out": kernels.attn_out,
    "mlp_out": kernels.mlp_out,
}


def _weight_buffers(
    kernel: str,
    weights: tuple[torch.Tensor, ...],
    operand: torch.Tensor,
    residual: torch.Tensor,
    done: tuple[int, ...],
) -> dict[str, torch.Tensor]:
    """Return the kernel's buffers, with ``done`` streams' flags set.

    BF16 weights and operand rows, and the output full of sentinels (for the residual
    kernels, the FP32 residual).
    """
    streams = operand.shape[0]
    rows = sum(w.shape[0] for w in weights) if kernel == "attn_in" else weights[0].shape[0]
    if kernel in {"attn_out", "mlp_out"}:
        out = residual
    elif kernel == "mlp_in":
        out = torch.full((streams, rows), _SENTINEL, dtype=torch.bfloat16)
    else:
        out = torch.full((streams, rows), _SENTINEL)
    buffers = {
        "state": _states(*((3, 7, 2, -1 if s in done else 0) for s in range(streams))),
        "all_done": torch.zeros(1, dtype=torch.int32),
        "a": operand.to(torch.bfloat16),
        "out": out,
    }
    buffers |= {f"w{i}": w.to(torch.bfloat16) for i, w in enumerate(weights)}
    return buffers


def _expected(kernel: str, buffers: dict[str, torch.Tensor], stream: int) -> torch.Tensor:
    """Return stream ``stream``'s output in FP32 on the CPU.

    The reference's ``F.linear`` (and its SiLU and residual add) on the same BF16 operand
    and weights.
    """
    a = buffers["a"][stream].float()
    weights = [buffers[f"w{i}"].float() for i in range(3) if f"w{i}" in buffers]
    match kernel:
        case "attn_in":
            return torch.cat([F.linear(a, w) for w in weights])
        case "head":
            return F.linear(a, weights[0])
        case "mlp_in":
            return F.silu(F.linear(a, weights[0])) * F.linear(a, weights[1])
        case _:
            return buffers["out"][stream] + F.linear(a, weights[0])


def _magnitude(kernel: str, buffers: dict[str, torch.Tensor], stream: int) -> torch.Tensor:
    """sum_i |W[r, i] a[i]| per output row: what an FP32 dot product's error scales with."""
    a = buffers["a"][stream].double().abs()
    weights = [buffers[f"w{i}"].double().abs() for i in range(3) if f"w{i}" in buffers]
    if kernel == "attn_in":
        return torch.cat([w @ a for w in weights])
    return weights[0] @ a


@pytest.mark.parametrize("k", [72, 67], ids=["vector-rows", "element-rows"])
@pytest.mark.parametrize("streams", _STREAM_COUNTS)
@pytest.mark.parametrize("kernel", _WEIGHT_KERNELS)
def test_weight_kernels_are_exact_on_integer_inputs_for_each_live_stream(
    context: MemoryContext,
    compiled: Any,  # noqa: ANN401 - loaded by path
    kernel: str,
    streams: int,
    k: int,
) -> None:
    # Small integers: every product and sum is exact in FP32 whatever the order, so each live
    # stream's row must equal the CPU's bit for bit, each done stream's row keep its values,
    # and no output may hold the non-integer sentinel (or an x + sentinel). Row counts are not
    # multiples of 16 (the last group's rows are partly real); k 67 takes the 2-byte loads.
    rows = {"attn_in": (40, 20, 20), "head": (97,), "mlp_in": (40, 40)}.get(kernel, (72,))
    seed = _SEED + 100 * streams + k
    # For mlp_in, |gate| <= k keeps exp(-gate) finite: no overflow to a silu of -0.
    bound = 1 if kernel == "mlp_in" else 3
    weights = tuple(_integers((n, k), bound, seed + i) for i, n in enumerate(rows))
    operand = _integers((streams, k), 1 if kernel == "mlp_in" else 2, seed + 7)
    residual = _integers((streams, rows[0]), 50, seed + 8) + 0.5
    done = _done_streams(streams)
    buffers = _weight_buffers(kernel, weights, operand, residual, done)
    run = _launch_guarded(context, lambda d: [_weight_launch(compiled, kernel, d)], buffers)
    assert run.labels == (kernel,)
    assert run.broken_guards == ()
    _assert_unchanged(run, buffers, [name for name in buffers if name != "out"])
    out = run.after["out"]
    for s in range(streams):
        if s in done:
            assert _same_bits(out[s], buffers["out"][s]), s
        elif kernel == "mlp_in":
            # gate and up are exact; silu and the product are FP32 on both sides
            # (_silu_error), then one BF16 rounding.
            exact = _expected(kernel, buffers, s)
            gate = F.linear(buffers["a"][s].float(), buffers["w0"].float())
            bound = 2 * _silu_error(gate) * exact.double().abs()
            _assert_rounds(f"mlp_in stream {s}", out[s], exact, bound)
        else:
            assert torch.equal(out[s], _expected(kernel, buffers, s)), s


@pytest.mark.parametrize("size", list(_CONFIGS))
@pytest.mark.parametrize("kernel", _WEIGHT_KERNELS)
def test_weight_kernels_match_the_reference_per_stream(
    context: MemoryContext,
    compiled: Any,  # noqa: ANN401 - loaded by path
    models: dict[str, Any],
    kernel: str,
    size: str,
) -> None:
    # The model's own weights; each stream its own operand row (the BF16 rounding of the
    # reference's norm of a random residual, or a random BF16 o or act) and residual. Stream
    # 1 is done among three live ones.
    model = _model(models, size)
    config, layer = model.config, model.layers[0]
    attn, mlp = layer.self_attn, layer.mlp
    weights = {
        "attn_in": (attn.q_proj.weight, attn.k_proj.weight, attn.v_proj.weight),
        "head": (model.embed_tokens.weight,),
        "mlp_in": (mlp.gate_proj.weight, mlp.up_proj.weight),
        "attn_out": (attn.o_proj.weight,),
        "mlp_out": (mlp.down_proj.weight,),
    }[kernel]
    streams, done = 4, (1,)
    k = weights[0].shape[1]
    if kernel in {"attn_out", "mlp_out"}:
        operand = torch.stack([_vector(k, _SEED + 30 + s) for s in range(streams)])
    else:
        norm = layer.input_layernorm
        operand = torch.stack(
            [norm(_vector(k, _SEED + 30 + s, 3.0)[None])[0] for s in range(streams)]
        )
    residual = torch.stack([_vector(config.hidden, _SEED + 40 + s, 3.0) for s in range(streams)])
    buffers = _weight_buffers(kernel, tuple(w.detach() for w in weights), operand, residual, done)
    run = _launch_guarded(context, lambda d: [_weight_launch(compiled, kernel, d)], buffers)
    assert run.labels == (kernel,)
    assert run.broken_guards == ()
    _assert_unchanged(run, buffers, [name for name in buffers if name != "out"])
    for s in range(streams):
        out = run.after["out"][s]
        if s in done:
            assert _same_bits(out, buffers["out"][s]), s
            continue
        # BF16 operand and weights on both sides, exact products, FP32 sums: each side within
        # k*u * sum |W a| of the exact dot product in any order, so 2 k u between them.
        expected = _expected(kernel, buffers, s)
        dot_error = 2 * k * _U * _magnitude(kernel, buffers, s)
        match kernel:
            case "mlp_in":
                # gate and up each within k u sum |W a| per side; silu's slope is at most 1.1
                # in magnitude; silu and the product add _silu_error. Then one BF16 rounding.
                a = buffers["a"][s].double()
                gate = F.linear(a, buffers["w0"].double())
                up = F.linear(a, buffers["w1"].double())
                per_side = (
                    1.1 * k * _U * (buffers["w0"].double().abs() @ a.abs()) * up.abs()
                    + F.silu(gate).abs() * k * _U * (buffers["w1"].double().abs() @ a.abs())
                    + _silu_error(gate) * expected.double().abs()
                )
                _assert_rounds(f"mlp_in stream {s}", out, expected, 2 * per_side)
            case "attn_out" | "mlp_out":
                # The add rounds once more: u |x + y| per side.
                bound = dot_error + 2 * _U * (expected.double().abs() + dot_error)
                _assert_within(f"{kernel} {size} stream {s}", out, expected, bound)
            case _:
                _assert_within(f"{kernel} {size} stream {s}", out, expected, dot_error)


@pytest.mark.parametrize("flags", ["word", "every_flag"])
@pytest.mark.parametrize("kernel", _WEIGHT_KERNELS)
def test_weight_kernels_write_nothing_once_every_stream_is_done(
    context: MemoryContext,
    compiled: Any,  # noqa: ANN401 - loaded by path
    kernel: str,
    flags: str,
) -> None:
    # "word": the done word set over live states, so a kernel that ignored the word would do
    # its normal work and store. "every_flag": every stream's flag set, the word clear: the
    # kernel computes but stores nothing.
    streams, k = 17, 72
    rows = {"attn_in": (40, 20, 20), "head": (97,), "mlp_in": (40, 40)}.get(kernel, (72,))
    weights = tuple(_integers((n, k), 3, _SEED + i) for i, n in enumerate(rows))
    operand = _integers((streams, k), 2, _SEED + 9)
    residual = _integers((streams, rows[0]), 50, _SEED + 10) + 0.5
    done = tuple(range(streams)) if flags == "every_flag" else ()
    buffers = _weight_buffers(kernel, weights, operand, residual, done)
    if flags == "word":
        buffers["all_done"] = torch.tensor([1], dtype=torch.int32)
    run = _launch_guarded(context, lambda d: [_weight_launch(compiled, kernel, d)], buffers)
    assert run.labels == (kernel,)
    assert run.broken_guards == ()
    _assert_unchanged(run, buffers, tuple(buffers))


# Embed -------------------------------------------------------------------------------------


@pytest.mark.parametrize("size", list(_CONFIGS))
def test_embed_copies_each_live_streams_row_and_keeps_the_done_word(
    context: MemoryContext,
    compiled: Any,  # noqa: ANN401 - loaded by path
    models: dict[str, Any],
    size: str,
) -> None:
    config = _CONFIGS[size]
    table = _bf16(_model(models, size).embed_tokens.weight)
    tokens = (0, config.vocab - 1, 5, config.vocab, -1)  # the last two outside the table
    done = (2,)
    buffers = {
        "state": _states(*((t, 9, 4, int(s in done)) for s, t in enumerate(tokens))),
        "all_done": torch.tensor([1], dtype=torch.int32),  # stale: four streams are live
        "embedding": table,
        "x": torch.full((len(tokens), config.hidden), _SENTINEL),
    }

    def launch(d: dict[str, torch.Tensor]) -> "list[AmdCustomLaunchSpec]":
        return [kernels.embed(compiled, d["state"], d["all_done"], d["embedding"], d["x"])]

    run = _launch_guarded(context, launch, buffers)
    assert run.labels == ("embed",)
    assert run.broken_guards == ()
    _assert_unchanged(run, buffers, ("state", "embedding"))
    assert run.after["all_done"].tolist() == [0]
    x = run.after["x"]
    assert torch.equal(x[0], table[0].float())  # BF16 to FP32 is exact
    assert torch.equal(x[1], table[config.vocab - 1].float())
    for s in (2, 3, 4):  # done, and two tokens outside the table: nothing written
        assert _same_bits(x[s], buffers["x"][s]), s

    # Every stream done (flags 1 and -1): the word becomes 1 and nothing else is written;
    # launched again, nothing at all changes.
    buffers["state"] = _states(*((t, 9, 4, 1 - 2 * (s % 2)) for s, t in enumerate(tokens)))
    buffers["all_done"] = torch.tensor([0], dtype=torch.int32)
    run = _launch_guarded(context, launch, buffers)
    assert run.broken_guards == ()
    assert run.after["all_done"].tolist() == [1]
    _assert_unchanged(run, buffers, ("state", "embedding", "x"))
    buffers["all_done"] = torch.tensor([1], dtype=torch.int32)
    run = _launch_guarded(context, launch, buffers)
    assert run.broken_guards == ()
    _assert_unchanged(run, buffers, tuple(buffers))


# Finish ------------------------------------------------------------------------------------

_FINISH_MAX_NEW = 8
_NO_END = torch.zeros(kernels.FINISH_MAX_END_TOKENS, dtype=torch.int32)
_FINISH_CASES = ("unique", "tie", "last", "negative", "nan")


def _end_tokens(*ids: int) -> torch.Tensor:
    """Return the end-token buffer: ``ids`` first, then -7, which no argmax can equal."""
    end = torch.full((kernels.FINISH_MAX_END_TOKENS,), -7, dtype=torch.int32)
    end[: len(ids)] = torch.tensor(ids, dtype=torch.int32)
    return end


def _finish_logits(case: str, vocab: int, seed: int) -> tuple[torch.Tensor, int]:
    """Logits for one ``finish`` case and the index torch.argmax picks, checked against plan."""
    logits = torch.randn(vocab, generator=torch.Generator().manual_seed(seed))
    # Indices chosen so the winner sits in a later wave than an equal value at a higher
    # index (4093 is thread 1023's second value, 4096 thread 0's next load), and in the
    # same 16-byte load as another equal value (4093 and 4095).
    spread = (4093, 4095, 4096, vocab - 7) if vocab > 4096 else (1, 2, 50, vocab - 2)
    match case:
        case "unique":
            planned = spread[2]
            logits[planned] = 10.0
        case "tie":
            planned = spread[0]
            logits[list(spread)] = 10.0
        case "last":
            planned = vocab - 1
            logits[spread[0]] = 9.0
            logits[planned] = 10.0
        case "negative":
            logits = -(logits.abs() + 0.5)
            planned = spread[1]
            logits[planned] = -0.25
        case "nan":  # torch.argmax takes the first NaN, above every number
            planned = spread[1]
            logits[spread[0]] = 10.0
            logits[[spread[1], spread[3]]] = float("nan")
        case _:
            raise AssertionError(case)
    assert int(torch.argmax(logits)) == planned
    return logits, planned


def _run_finish(
    context: MemoryContext,
    compiled: Any,  # noqa: ANN401 - loaded by path
    buffers: dict[str, torch.Tensor],
    end_count: int,
) -> _Run:
    return _launch_guarded(
        context,
        lambda d: [
            kernels.finish(
                compiled, d["logits"], d["state"], d["out"], d["end_tokens"], end_count=end_count
            )
        ],
        buffers,
    )


@pytest.mark.parametrize("size", list(_CONFIGS))
def test_finish_stores_each_streams_argmax_and_advances(
    context: MemoryContext,
    compiled: Any,  # noqa: ANN401 - loaded by path
    size: str,
) -> None:
    # One case per stream, plus a done stream and three whose count is past max_new. At the
    # small vocabulary (97) the rows of streams 1, 2 and 3 start 4, 8 and 12 bytes past a
    # 16-byte boundary: every misalignment.
    vocab = _CONFIGS[size].vocab
    picked = [_finish_logits(case, vocab, _SEED + 14 + i) for i, case in enumerate(_FINISH_CASES)]
    logits = torch.stack([p[0] for p in picked] + [picked[0][0]] * 4)
    counts = (2, 0, 5, 7, 3, 1, _FINISH_MAX_NEW, -1, 1 << 30)
    done = 5
    buffers = {
        "logits": logits,
        "state": _states(*((5, 37 + s, count, int(s == done)) for s, count in enumerate(counts))),
        "out": torch.full((len(counts), _FINISH_MAX_NEW), -7, dtype=torch.int32),
        "end_tokens": _NO_END,
    }
    run = _run_finish(context, compiled, buffers, 0)
    assert run.labels == ("finish",)
    assert run.broken_guards == ()
    _assert_unchanged(run, buffers, ("logits", "end_tokens"))
    for s, count in enumerate(counts):
        if s >= len(_FINISH_CASES):  # done, or no room left in out: nothing written
            assert run.after["state"][s].tolist() == buffers["state"][s].tolist(), s
            assert run.after["out"][s].tolist() == buffers["out"][s].tolist(), s
            continue
        index = picked[s][1]
        expected_out = buffers["out"][s].clone()
        expected_out[count] = index
        assert run.after["out"][s].tolist() == expected_out.tolist(), s
        assert run.after["state"][s].tolist() == [index, 38 + s, count + 1, 0], s


# (end ids, how many of them count, whether the argmax ends the decode). Stream 0's argmax
# is _ARGMAX; stream 1's is 13, never an end id; -7 fills the buffer past the ids.
_ARGMAX = 50
_END_CASES = {
    "only": ((_ARGMAX,), 1, True),
    "among_others": ((3, _ARGMAX, 96), 3, True),
    "last_of_the_most": ((*range(60, 67), _ARGMAX), kernels.FINISH_MAX_END_TOKENS, True),
    "other_tokens": ((3, 49, 51, 96), 4, False),
    "past_the_count": ((3, 49, 51, _ARGMAX), 3, False),
    "no_end_tokens": ((_ARGMAX,) * kernels.FINISH_MAX_END_TOKENS, 0, False),
}


@pytest.mark.parametrize("case", list(_END_CASES))
def test_finish_sets_a_streams_done_flag_on_an_end_token(
    context: MemoryContext,
    compiled: Any,  # noqa: ANN401 - loaded by path
    case: str,
) -> None:
    ids, end_count, ends = _END_CASES[case]
    vocab = _CONFIGS["small"].vocab
    logits, index = _finish_logits("unique", vocab, _SEED + 14)
    assert index == _ARGMAX
    other = logits.clone()
    other[13] = 20.0
    buffers = {
        "logits": torch.stack((logits, other)),
        "state": _states((5, 37, 2, 0), (6, 3, 0, 0)),
        "out": torch.full((2, _FINISH_MAX_NEW), -7, dtype=torch.int32),
        "end_tokens": _end_tokens(*ids),
    }
    run = _run_finish(context, compiled, buffers, end_count)
    assert run.labels == ("finish",)
    assert run.broken_guards == ()
    _assert_unchanged(run, buffers, ("logits", "end_tokens"))
    # The end token is written and the state advances exactly as for any other token.
    assert run.after["out"][0].tolist() == [-7, -7, _ARGMAX, -7, -7, -7, -7, -7]
    assert run.after["state"].tolist() == [[_ARGMAX, 38, 3, int(ends)], [13, 4, 1, 0]]


# Attend ------------------------------------------------------------------------------------

_ATTEND_INPUTS = ("qkv", "q_gain", "k_gain", "cos", "sin", "state")


@dataclass(frozen=True, slots=True)
class _Stream:
    """One attend stream: its position, its seed (its q, k, v and cache), whether done."""

    position: int
    seed: int
    done: bool = False


def _stream_inputs(model: Any, stream: _Stream) -> dict[str, torch.Tensor]:  # noqa: ANN401 - loaded by path
    """One stream's raw q, k, v (projections of a random h) and its filled caches.

    Slots before the position hold random BF16 keys and values. The slot itself holds a
    marker the kernel must overwrite, and later slots hold values large enough that reading
    one would move the output far outside its bound.
    """
    config = model.config
    attn = model.layers[0].self_attn
    h = _vector(config.hidden, stream.seed)[None]
    raw = torch.cat([proj(h)[0] for proj in (attn.q_proj, attn.k_proj, attn.v_proj)])
    generator = torch.Generator().manual_seed(stream.seed + 1)
    shape = (config.slots, config.kv_heads, config.head_dim)
    keys = torch.randn(shape, generator=generator).to(torch.bfloat16)
    values = torch.randn(shape, generator=generator).to(torch.bfloat16)
    position = stream.position
    if 0 <= position < config.slots:
        keys[position] = -3.0
        values[position] = -3.0
        keys[position + 1 :] = 100.0
        values[position + 1 :] = 1000.0
    return {"h": h, "qkv": raw.detach(), "k_cache": keys, "v_cache": values}


def _attend_buffers(model: Any, streams: "Sequence[_Stream]") -> dict[str, torch.Tensor]:  # noqa: ANN401 - loaded by path
    config = model.config
    attn = model.layers[0].self_attn
    inputs = [_stream_inputs(model, stream) for stream in streams]
    cos, sin = reference.rope_tables(config, config.slots, torch.float32, "cpu")
    return {
        "qkv": torch.stack([i["qkv"] for i in inputs]),
        "q_gain": _bf16(attn.q_norm.weight),
        "k_gain": _bf16(attn.k_norm.weight),
        "cos": cos,
        "sin": sin,
        "state": _states(*((5, s.position, 3, int(s.done)) for s in streams)),
        "k_cache": torch.stack([i["k_cache"] for i in inputs]),
        "v_cache": torch.stack([i["v_cache"] for i in inputs]),
        "o": torch.full(
            (len(streams), config.heads * config.head_dim), _SENTINEL, dtype=torch.bfloat16
        ),
    }


def _run_attend(
    context: MemoryContext,
    compiled: Any,  # noqa: ANN401 - loaded by path
    buffers: dict[str, torch.Tensor],
    eps: float,
) -> _Run:
    return _launch_guarded(
        context,
        lambda d: [
            kernels.attend(
                compiled,
                d["qkv"],
                d["q_gain"],
                d["k_gain"],
                d["cos"],
                d["sin"],
                d["state"],
                d["k_cache"],
                d["v_cache"],
                d["o"],
                eps=eps,
            )
        ],
        buffers,
    )


def _rope_rows(config: Any, position: int) -> tuple[torch.Tensor, torch.Tensor]:  # noqa: ANN401 - loaded by path
    tables = reference.rope_tables(config, config.slots, torch.float32, "cpu")
    cos, sin = cast("tuple[torch.Tensor, torch.Tensor]", tables)
    return cos[position], sin[position]


def _rope_magnitude(normed: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """|x cos| + |rotate_half(x) sin|: what the error of one rotated element scales with."""
    rotated = cast("torch.Tensor", reference.rotate_half(normed))
    return normed.abs() * cos.abs() + rotated.abs() * sin.abs()


def _rope_error(dim: int) -> float:
    """Per side, |rotated - exact| <= this * _rope_magnitude for one element of q or k.

    The per-head RMSNorm is (dim/2 + 5)u as in _normed_error; the two products and the add
    of the rotation add 2u, and one more u covers the GPU's sqrt or division up to 2 ulp off.
    """
    return (dim / 2 + 8) * _U


def _attend_bound(  # noqa: PLR0913, PLR0917 - the quantities the bound is built from
    model: Any,  # noqa: ANN401 - loaded by path
    q_normed: torch.Tensor,
    q_rotated: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    position: int,
    expected: torch.Tensor,
) -> torch.Tensor:
    """Bound on |GPU - CPU| for every element of o in FP32, both sides on the same cache.

    Scores: the rotated q is within e_q * M_t per element (M the rope magnitude), so a
    score scale * q . k_j is within delta_j = scale * (e_q + dim u) * sum_t M_t |k_jt| plus
    u |s_j| for the scaling, in any summation order. Softmax weights: s_j - max moves by at
    most 2 * max delta, so exp moves by a factor expm1(2 delta); exp itself, the subtraction
    and range reduction add (3 |s_j - max| + 3)u; the normalizing sum of n positive terms
    adds n u and the division u: each weight is within
    w = 2 (expm1(2 delta) + (3 max|s - max| + 3)u) + (n + 1)u of its exact relative value.
    The weighted sum of n BF16 values adds (n + 1)u, and the final division u |o|:
    per side (w + (n + 1)u) * sum_j p_j |v_jd| + u |o_d|. Doubled for the two sides. The
    kernel then rounds o once to BF16 (checked by _assert_rounds against this bound).
    """
    config = model.config
    heads, kv_heads, dim = int(config.heads), int(config.kv_heads), int(config.head_dim)
    n = position + 1
    scale = 1.0 / math.sqrt(dim)
    by_head = torch.arange(heads) // (heads // kv_heads)
    k = keys[:n].double()[:, by_head]  # (n, heads, dim)
    v = values[:n].double()[:, by_head]
    magnitude = _rope_magnitude(q_normed, *_rope_rows(config, position)).double()
    scores = scale * torch.einsum("hd,nhd->nh", q_rotated.double(), k)
    delta = scale * (_rope_error(dim) + dim * _U) * torch.einsum("hd,nhd->nh", magnitude, k.abs())
    delta = (delta + _U * scores.abs()).amax(0)  # (heads,)
    spread = (scores - scores.amax(0)).abs().amax(0)
    weight_error = 2 * (torch.expm1(2 * delta) + (3 * spread + 3) * _U) + (n + 1) * _U
    p = torch.softmax(scores, dim=0)
    magnitude_o = torch.einsum("nh,nhd->hd", p, v.abs())  # (heads, dim)
    per_side = (weight_error + (n + 1) * _U)[:, None] * magnitude_o
    return 2 * (per_side.reshape(-1) + _U * expected.double().abs())


def _check_attend_stream(
    model: Any,  # noqa: ANN401 - loaded by path
    run: _Run,
    buffers: dict[str, torch.Tensor],
    index: int,
    stream: _Stream,
) -> None:
    """Stream ``index`` against the reference run on it alone: its slot and its o."""
    config = model.config
    attn = model.layers[0].self_attn
    heads, kv_heads, dim, slots = config.heads, config.kv_heads, config.head_dim, config.slots
    at = stream.position
    h = _stream_inputs(model, stream)["h"]
    cos, sin = _rope_rows(config, at)
    q_rotated, k_rotated, v = attn.project(h, cos[None, None], sin[None, None])
    q_rotated, k_rotated, v = q_rotated[0], k_rotated[0], v[0]
    qkv = buffers["qkv"][index]
    k_normed = attn.k_norm(qkv[heads * dim : (heads + kv_heads) * dim].view(kv_heads, dim))
    q_normed = attn.q_norm(qkv[: heads * dim].view(heads, dim))

    # The slot at the stream's position is written once per KV head, and nothing else in
    # its caches.
    keys, values = run.after["k_cache"][index], run.after["v_cache"][index]
    others = torch.arange(slots) != at
    assert _same_bits(keys[others], buffers["k_cache"][index][others])
    assert _same_bits(values[others], buffers["v_cache"][index][others])
    assert _same_bits(values[at], v.to(torch.bfloat16))
    key_bound = 2 * _rope_error(dim) * _rope_magnitude(k_normed, cos, sin)
    _assert_rounds(f"stream {index} key slot {at}", keys[at], k_rotated, key_bound)

    # o against the reference's attention over this stream's cache as the kernel left it,
    # with an identity output projection (heads * head_dim equals hidden in both configs).
    identity = reference.Attention(config)
    identity.o_proj.weight.data.copy_(torch.eye(config.hidden))
    mask = torch.full((1, slots), torch.finfo(torch.float32).min)
    mask[0, : at + 1] = 0.0
    expected = identity.attend(q_rotated[None], keys.float(), values.float(), mask)[0].detach()
    bound = _attend_bound(model, q_normed, q_rotated, keys, values, at, expected)
    _assert_rounds(f"stream {index} o at {at}", run.after["o"][index], expected, bound)
    # Query heads 0 and 1 share KV head 0 but have their own q weights. At position 0 the
    # softmax of a single score is 1 and both outputs are that KV head's v.
    if at > 0:
        o = run.after["o"][index].float()
        assert not torch.allclose(o[:dim], o[dim : 2 * dim])


@pytest.mark.parametrize("size", list(_CONFIGS))
def test_attend_matches_the_reference_per_stream_at_its_own_position(
    context: MemoryContext,
    compiled: Any,  # noqa: ANN401 - loaded by path
    models: dict[str, Any],
    size: str,
) -> None:
    # Position 0, a middle one and the last slot, each stream its own q, k, v and caches;
    # a done stream and one at a position past the cache write nothing.
    model = _model(models, size)
    slots = model.config.slots
    streams = (
        _Stream(0, _SEED + 50),
        _Stream(200, _SEED + 60),
        _Stream(7, _SEED + 70, done=True),
        _Stream(slots - 1, _SEED + 80),
        _Stream(slots, _SEED + 90),
    )
    buffers = _attend_buffers(model, streams)
    run = _run_attend(context, compiled, buffers, model.config.norm_eps)
    assert run.labels == ("attend",)
    assert run.broken_guards == ()
    _assert_unchanged(run, buffers, _ATTEND_INPUTS)
    for index, stream in enumerate(streams):
        if stream.done or stream.position >= slots:
            for name in ("k_cache", "v_cache", "o"):
                assert _same_bits(run.after[name][index], buffers[name][index]), (index, name)
        else:
            _check_attend_stream(model, run, buffers, index, stream)


def test_attend_swapping_two_streams_swaps_their_outputs(
    context: MemoryContext,
    compiled: Any,  # noqa: ANN401 - loaded by path
    models: dict[str, Any],
) -> None:
    # Two streams at different positions with different caches, then the same two in the
    # other order: every output swaps, bit for bit. A stream index used on the wrong axis
    # (a stream reading the other's position, cache or q) breaks it.
    model = _model(models, "small")
    first, second = _Stream(30, _SEED + 100), _Stream(300, _SEED + 110)
    runs = []
    for order in ((first, second), (second, first)):
        buffers = _attend_buffers(model, order)
        run = _run_attend(context, compiled, buffers, model.config.norm_eps)
        assert run.broken_guards == ()
        runs.append(run)
    for name in ("k_cache", "v_cache", "o"):
        swapped = runs[1].after[name].flip(0)
        assert _same_bits(runs[0].after[name], swapped), name
    assert not _same_bits(runs[0].after["o"][0], runs[0].after["o"][1])


# Each per-stream kernel with every stream done (flags 1 and -1): nothing changes. The rest
# of each state is in range, so a kernel that ignored the flags would do its normal work.
@pytest.mark.parametrize("kernel", ["norm", "attend", "finish"])
def test_per_stream_kernels_write_nothing_for_done_streams(
    context: MemoryContext,
    compiled: Any,  # noqa: ANN401 - loaded by path
    models: dict[str, Any],
    kernel: str,
) -> None:
    model = _model(models, "small")
    config = model.config
    states = _states((3, 7, 2, 1), (4, 9, 1, -1), (5, 0, 0, 1))
    match kernel:
        case "norm":
            buffers = {
                "state": states,
                "x": torch.stack([_vector(config.hidden, _SEED + s) for s in range(3)]),
                "gain": _bf16(model.norm.weight),
                "h": torch.full((3, config.hidden), _SENTINEL, dtype=torch.bfloat16),
            }

            def build(d: dict[str, torch.Tensor]) -> "list[AmdCustomLaunchSpec]":
                return [
                    kernels.norm(
                        compiled,
                        d["state"],
                        d["x"],
                        d["gain"],
                        d["h"],
                        eps=config.norm_eps,
                        label=Norm.FINAL,
                    )
                ]

            run = _launch_guarded(context, build, buffers)
        case "attend":
            buffers = _attend_buffers(model, [_Stream(p, _SEED + p) for p in (7, 9, 0)])
            buffers["state"] = states
            run = _run_attend(context, compiled, buffers, config.norm_eps)
        case _:
            buffers = {
                "logits": torch.stack(
                    [_finish_logits("unique", config.vocab, _SEED + s)[0] for s in range(3)]
                ),
                "state": states,
                "out": torch.full((3, _FINISH_MAX_NEW), -7, dtype=torch.int32),
                "end_tokens": _NO_END,
            }
            run = _run_finish(context, compiled, buffers, 0)
    assert run.broken_guards == ()
    _assert_unchanged(run, buffers, tuple(buffers))


# A whole step ------------------------------------------------------------------------------

_STEP_CONFIG = reference.DecoderConfig(
    layers=2, hidden=64, intermediate=128, heads=4, kv_heads=2, head_dim=16, vocab=97, slots=40
)
_STEP_MAX_NEW = 4


def _step_weights() -> dict[str, torch.Tensor]:
    decoder = reference.ReferenceDecoder(_STEP_CONFIG)
    reference.randomize_(decoder, _SEED + 200)
    return {name: _bf16(p) for name, p in decoder.named_parameters()}


def _step_buffers(streams: int, seed: int) -> dict[str, torch.Tensor]:
    """Return a step's buffers for ``streams`` streams: random caches, tokens, positions."""
    config = _STEP_CONFIG
    generator = torch.Generator().manual_seed(seed)
    cache = (streams, config.slots, config.kv_heads, config.head_dim)
    width = (config.heads + 2 * config.kv_heads) * config.head_dim

    def fp32(*shape: int) -> torch.Tensor:
        return torch.full(shape, _SENTINEL)

    def bf16(*shape: int) -> torch.Tensor:
        return torch.full(shape, _SENTINEL, dtype=torch.bfloat16)

    tokens = torch.randint(0, config.vocab, (streams,), generator=generator).tolist()
    positions = torch.randint(0, config.slots - _STEP_MAX_NEW, (streams,), generator=generator)
    buffers = {
        "state": _states(*((t, int(p), 0, 0) for t, p in zip(tokens, positions, strict=True))),
        "all_done": torch.zeros(1, dtype=torch.int32),
        "out": torch.full((streams, _STEP_MAX_NEW), -7, dtype=torch.int32),
        "x": fp32(streams, config.hidden),
        "h": bf16(streams, config.hidden),
        "qkv": fp32(streams, width),
        "o": bf16(streams, config.heads * config.head_dim),
        "act": bf16(streams, config.intermediate),
        "logits": fp32(streams, config.vocab),
        # Shared by every stream: three ids, then -7, which no argmax equals.
        "end_tokens": _end_tokens(3, 40, 91),
    }
    for layer in range(config.layers):
        buffers[f"k{layer}"] = torch.randn(cache, generator=generator).to(torch.bfloat16)
        buffers[f"v{layer}"] = torch.randn(cache, generator=generator).to(torch.bfloat16)
    return buffers


def _step_specs(
    compiled: Any,  # noqa: ANN401 - loaded by path
    w: dict[str, torch.Tensor],
    b: dict[str, torch.Tensor],
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> "list[AmdCustomLaunchSpec]":
    """One step's launches on these buffers, in the engine's order."""
    eps = _STEP_CONFIG.norm_eps
    s, done, x, h = b["state"], b["all_done"], b["x"], b["h"]
    specs = [kernels.embed(compiled, s, done, w["embed_tokens.weight"], x)]
    for i in range(_STEP_CONFIG.layers):
        p = f"layers.{i}."

        def g(name: str, prefix: str = p) -> torch.Tensor:
            return w[f"{prefix}{name}.weight"]

        specs += [
            kernels.norm(compiled, s, x, g("input_layernorm"), h, eps=eps, label=Norm.ATTN),
            kernels.attn_in(
                compiled,
                s,
                done,
                h,
                g("self_attn.q_proj"),
                g("self_attn.k_proj"),
                g("self_attn.v_proj"),
                b["qkv"],
            ),
            kernels.attend(
                compiled,
                b["qkv"],
                g("self_attn.q_norm"),
                g("self_attn.k_norm"),
                cos,
                sin,
                s,
                b[f"k{i}"],
                b[f"v{i}"],
                b["o"],
                eps=eps,
            ),
            kernels.attn_out(compiled, s, done, b["o"], g("self_attn.o_proj"), x),
            kernels.norm(compiled, s, x, g("post_attention_layernorm"), h, eps=eps, label=Norm.MLP),
            kernels.mlp_in(compiled, s, done, h, g("mlp.gate_proj"), g("mlp.up_proj"), b["act"]),
            kernels.mlp_out(compiled, s, done, b["act"], g("mlp.down_proj"), x),
        ]
    specs += [
        kernels.norm(compiled, s, x, w["norm.weight"], h, eps=eps, label=Norm.FINAL),
        kernels.head(compiled, s, done, h, w["embed_tokens.weight"], b["logits"]),
        kernels.finish(compiled, b["logits"], s, b["out"], b["end_tokens"], end_count=3),
    ]
    return cast("list[AmdCustomLaunchSpec]", specs)


def _run_steps(
    context: MemoryContext,
    compiled: Any,  # noqa: ANN401 - loaded by path
    weights: dict[str, torch.Tensor],
    buffers: dict[str, torch.Tensor],
    steps: int,
) -> _Run:
    config = _STEP_CONFIG
    tables = reference.rope_tables(config, config.slots, torch.float32, "cpu")
    cos, sin = (t.to("chestnut") for t in tables)
    return _launch_guarded(
        context, lambda d: _step_specs(compiled, weights, d, cos, sin) * steps, buffers
    )


@pytest.fixture(scope="module")
def step_weights() -> "Generator[dict[str, torch.Tensor]]":
    weights = {name: w.to("chestnut") for name, w in _step_weights().items()}
    yield weights
    weights.clear()


def test_a_step_of_many_streams_equals_each_stream_stepped_alone(
    context: MemoryContext,
    compiled: Any,  # noqa: ANN401 - loaded by path
    step_weights: dict[str, torch.Tensor],
) -> None:
    # 17 streams (two tiles of the rows block), each at its own position with its own cache
    # and token, three of them done; three steps. Each live stream's every buffer must equal
    # the same stream stepped alone (one stream, the same kernels) bit for bit: streams do not
    # read each other, and one stream is the same code. Each done stream's rows stay as they
    # were. (test_qwen3_engine.py checks one stream's steps against the reference decoder.)
    streams, steps, done = 17, 3, (2, 9, 16)
    buffers = _step_buffers(streams, _SEED + 300)
    for s in done:
        buffers["state"][s, kernels.StateField.DONE] = 1
    together = _run_steps(context, compiled, step_weights, buffers, steps)
    assert together.broken_guards == ()
    assert together.labels.count("finish") == steps
    per_stream = [name for name in buffers if name not in {"all_done", "end_tokens"}]
    for s in range(streams):
        if s in done:
            for name in per_stream:
                assert _same_bits(together.after[name][s], buffers[name][s]), (s, name)
            continue
        alone_buffers = {name: buffers[name][s : s + 1].clone() for name in per_stream}
        alone_buffers |= {name: buffers[name].clone() for name in ("all_done", "end_tokens")}
        alone = _run_steps(context, compiled, step_weights, alone_buffers, steps)
        assert alone.broken_guards == ()
        for name in per_stream:
            assert _same_bits(together.after[name][s], alone.after[name][0]), (s, name)
        assert int(together.after["state"][s, kernels.StateField.COUNT]) >= 1


def test_a_replayed_step_after_every_stream_is_done_writes_nothing(
    context: MemoryContext,
    compiled: Any,  # noqa: ANN401 - loaded by path
    step_weights: dict[str, torch.Tensor],
) -> None:
    # The step captured once and replayed, every stream done (flags 1 and -1) with the word
    # still clear, as the step that ended the last stream leaves it. The first replay sets
    # the word and writes nothing else; every replay after it writes nothing at all.
    streams = 5
    buffers = _step_buffers(streams, _SEED + 400)
    buffers["state"][:, kernels.StateField.DONE] = torch.tensor([1, -1, 1, 1, -1])
    config = _STEP_CONFIG
    tables = reference.rope_tables(config, config.slots, torch.float32, "cpu")
    cos, sin = (t.to("chestnut") for t in tables)
    # Every buffer between a leading and a trailing guard band, as _launch_guarded pads them:
    # the whole padded buffer is compared below, so a write just before or just after a
    # buffer shows as a change.
    padded = {}
    for name, t in buffers.items():
        guard = torch.full((_GUARD,), _sentinel(t.dtype), dtype=t.dtype)
        padded[name] = torch.cat((guard, t.reshape(-1), guard)).to("chestnut")
    views = {name: padded[name][_GUARD:-_GUARD].view(t.shape) for name, t in buffers.items()}

    def broken_bands(results: dict[str, torch.Tensor]) -> list[str]:
        """Return the buffers whose leading or trailing guard band changed."""
        return [
            name
            for name, result in results.items()
            if not bool(
                (torch.cat((result[:_GUARD], result[-_GUARD:])) == _sentinel(result.dtype)).all()
            )
        ]

    graph = torch.accelerator.Graph()
    try:
        with graph:
            for spec in _step_specs(compiled, step_weights, views, cos, sin):
                context.run_amd_custom_kernel(spec)
        first = {name: t.cpu() for name, t in padded.items()}  # capture runs nothing
        assert all(_same_bits(first[n][_GUARD:-_GUARD], buffers[n]) for n in buffers)
        assert broken_bands(first) == []
        graph.replay()
        after_one = {name: t.cpu() for name, t in padded.items()}
        assert after_one["all_done"][_GUARD:-_GUARD].tolist() == [1]
        changed = [n for n in buffers if not _same_bits(after_one[n], first[n])]
        assert changed == ["all_done"], changed
        assert broken_bands(after_one) == []  # the word's own bands included
        for _ in range(3):
            graph.replay()
        after = {name: t.cpu() for name, t in padded.items()}
        changed = [n for n in buffers if not _same_bits(after[n], after_one[n])]
        assert changed == [], changed
        assert broken_bands(after) == []
    finally:
        graph.reset()
        del padded, views


# Speed -------------------------------------------------------------------------------------


def _median_seconds(context: MemoryContext, start: int, label: str, per_iteration: int) -> float:
    trace = context.stream_trace()
    assert trace is not None
    records = [record for record in trace.records()[start:] if record.kernel == label]
    assert len(records) == (_WARMUPS + _ITERATIONS) * per_iteration
    sums = []
    for iteration in range(_WARMUPS, _WARMUPS + _ITERATIONS):
        ticks = 0
        for record in records[iteration * per_iteration : (iteration + 1) * per_iteration]:
            assert record.gpu_start_ticks is not None
            assert record.gpu_end_ticks is not None
            ticks += record.gpu_end_ticks - record.gpu_start_ticks
        sums.append(ticks)
    return statistics.median(sums) / _TICKS_PER_SECOND


def _time_launches(
    context: MemoryContext, specs: "Sequence[AmdCustomLaunchSpec]", label: str
) -> "tuple[float, float, StreamCounters]":
    """Median GPU seconds of one pass over ``specs``, the wall time of all passes, counters."""
    context.synchronize()
    trace = context.stream_trace()  # None until the first launch of the context
    start = 0 if trace is None else len(trace.records())
    counters = context.stream_counters()
    started = time.perf_counter()
    for _ in range(_WARMUPS + _ITERATIONS):
        for spec in specs:
            context.run_amd_custom_kernel(spec)
    context.synchronize()
    wall = time.perf_counter() - started
    spent = context.stream_counters().diff(counters)
    return _median_seconds(context, start, label, len(specs)), wall, spent


@pytest.mark.parametrize("streams", [1, 16, 32])
def test_weight_kernels_gpu_time_at_full_shapes(
    context: MemoryContext,
    compiled: Any,  # noqa: ANN401 - loaded by path
    streams: int,
) -> None:
    # Weights read from several copies in turn, more bytes than the Infinity Cache holds, as
    # a decode step reads each weight once. GB/s is weight bytes over GPU time.
    config = _CONFIGS["full"]
    generator = torch.Generator().manual_seed(_SEED + streams)
    hidden, inter, vocab = config.hidden, config.intermediate, config.vocab
    state = torch.zeros(streams, 4, dtype=torch.int32, device="chestnut")
    done = torch.zeros(1, dtype=torch.int32, device="chestnut")
    h = torch.randint(-2, 3, (streams, hidden), generator=generator).to(torch.bfloat16)
    h = h.to("chestnut")
    act = torch.randint(-2, 3, (streams, inter), generator=generator).to(torch.bfloat16)
    act = act.to("chestnut")
    x = torch.zeros(streams, hidden, device="chestnut")
    gain = torch.ones(hidden, dtype=torch.bfloat16, device="chestnut")
    outputs = {
        "attn_in": torch.empty(streams, 4096, device="chestnut"),
        "mlp_in": torch.empty(streams, inter, dtype=torch.bfloat16, device="chestnut"),
        "head": torch.empty(streams, vocab, device="chestnut"),
    }
    width, kv_width = config.heads * config.head_dim, config.kv_heads * config.head_dim
    shapes = {
        "attn_in": ((width, hidden), (kv_width, hidden), (kv_width, hidden)),
        "attn_out": ((hidden, width),),
        "mlp_in": ((inter, hidden), (inter, hidden)),
        "mlp_out": ((hidden, inter),),
        "head": ((vocab, hidden),),
    }
    o = h[:, :width].contiguous()

    operands = {"attn_in": h, "attn_out": o, "mlp_in": h, "mlp_out": act, "head": h}

    def build(name: str, w: tuple[torch.Tensor, ...]) -> "AmdCustomLaunchSpec":
        out = x if name in {"attn_out", "mlp_out"} else outputs[name]
        spec = _WEIGHT_LAUNCHES[name](compiled, state, done, operands[name], *w, out)
        return cast("AmdCustomLaunchSpec", spec)

    seconds = {}
    for name, matrices in shapes.items():
        weight_bytes = sum(n * k * 2 for n, k in matrices)
        copies = max(1, -(-_COLD_BYTES // weight_bytes))
        first = tuple(
            torch.randint(-3, 4, shape, generator=generator).to(torch.bfloat16).to("chestnut")
            for shape in matrices
        )
        sets = [first, *(tuple(w.clone() for w in first) for _ in range(copies - 1))]
        specs = [build(name, weights) for weights in sets]
        context.synchronize()
        trace = context.stream_trace()  # None until the first launch of the context
        start = 0 if trace is None else len(trace.records())
        started = time.perf_counter()
        for index in range(_WARMUPS + _ITERATIONS):
            context.run_amd_custom_kernel(specs[index % copies])
        context.synchronize()
        wall = time.perf_counter() - started
        seconds[name] = _median_seconds(context, start, name, 1)
        rate = weight_bytes / seconds[name] / 1e9
        print(  # noqa: T201 - the measurement is this test's output
            f"{name} streams={streams}: {weight_bytes / 1e6:.1f} MB of weights, {copies} "
            f"copies; GPU median {seconds[name] * 1e6:.1f} us ({rate:.1f} GB/s); wall "
            f"{wall * 1e3:.1f} ms for {_WARMUPS + _ITERATIONS} launches"
        )
        if weight_bytes > hidden * hidden * 2:
            assert rate >= _FLOOR_GB_PER_SECOND
        del sets, specs, first
    norm_spec = kernels.norm(compiled, state, x, gain, h, eps=config.norm_eps, label=Norm.ATTN)
    norm_seconds, _, _ = _time_launches(context, [norm_spec], "attn_norm")
    layer = sum(seconds[name] for name in ("attn_in", "attn_out", "mlp_in", "mlp_out"))
    token = _LAYERS * (layer + 2 * norm_seconds) + norm_seconds + seconds["head"]
    print(  # noqa: T201 - the measurement is this test's output
        f"streams={streams}: norm {norm_seconds * 1e6:.1f} us per launch, "
        f"{(2 * _LAYERS + 1) * norm_seconds * 1e3:.3f} ms for the {2 * _LAYERS + 1} of a token; "
        f"one token's weight and norm launches {token * 1e3:.2f} ms (GPU medians summed)"
    )


def test_state_kernels_gpu_time_at_full_shapes(
    context: MemoryContext,
    compiled: Any,  # noqa: ANN401 - loaded by path
) -> None:
    config = _CONFIGS["full"]
    streams, heads, kv_heads, dim, slots = 16, config.heads, config.kv_heads, config.head_dim, 512
    generator = torch.Generator().manual_seed(_SEED + 17)
    shape = (streams, slots, kv_heads, dim)
    # Four layers' caches (134 MB, more than the 32 MB Infinity Cache), cycled over 28
    # launches, so each launch reads its caches from DRAM as the decode step does.
    caches = [
        tuple(
            torch.randn(shape, generator=generator).to(torch.bfloat16).to("chestnut") for _ in "kv"
        )
        for _ in range(4)
    ]
    qkv = torch.randn(streams, (heads + 2 * kv_heads) * dim, generator=generator).to("chestnut")
    gain = torch.ones(dim, dtype=torch.bfloat16).to("chestnut")
    tables = reference.rope_tables(config, slots, torch.float32, "cpu")
    cos, sin = (table.to("chestnut") for table in tables)
    o = torch.empty(streams, heads * dim, dtype=torch.bfloat16, device="chestnut")
    state = torch.zeros(streams, 4, dtype=torch.int32, device="chestnut")
    specs = [
        kernels.attend(
            compiled, qkv, gain, gain, cos, sin, state, *caches[i % 4], o, eps=config.norm_eps
        )
        for i in range(_LAYERS)
    ]
    attend_seconds = {}
    for position in (200, 400):
        state.copy_(_states(*((0, position, 0, 0),) * streams))
        seconds, wall, spent = _time_launches(context, specs, "attend")
        attend_seconds[position] = seconds
        print(  # noqa: T201 - the measurement is this test's output
            f"attend, {streams} streams at position {position}: {seconds / _LAYERS * 1e6:.1f} us "
            f"per launch, {seconds * 1e3:.3f} ms for {_LAYERS} layers (GPU median); wall "
            f"{wall * 1e3:.1f} ms for {spent.launches} launches"
        )
    table = torch.empty(config.vocab, config.hidden, dtype=torch.bfloat16, device="chestnut")
    x = torch.empty(streams, config.hidden, device="chestnut")
    done = torch.zeros(1, dtype=torch.int32, device="chestnut")
    state.copy_(_states(*((config.vocab - 1, 0, 0, 0),) * streams))
    embed_seconds, _, _ = _time_launches(
        context, [kernels.embed(compiled, state, done, table, x)], "embed"
    )
    logits = torch.randn(streams, config.vocab, generator=generator).to("chestnut")
    out = torch.empty(streams, _WARMUPS + _ITERATIONS, dtype=torch.int32, device="chestnut")
    end = _NO_END.to("chestnut")
    state.zero_()
    finish_seconds, _, _ = _time_launches(
        context, [kernels.finish(compiled, logits, state, out, end, end_count=0)], "finish"
    )
    # Every finish advanced each stream by one and stored its own argmax.
    host_state = state.cpu()
    assert host_state[:, 1:3].tolist() == [[_WARMUPS + _ITERATIONS] * 2] * streams
    argmax = torch.argmax(logits.cpu(), dim=1)
    assert torch.equal(out.cpu(), argmax[:, None].expand(-1, _WARMUPS + _ITERATIONS).int())
    print(  # noqa: T201 - the measurement is this test's output
        f"{streams} streams: embed {embed_seconds * 1e6:.1f} us, finish "
        f"{finish_seconds * 1e6:.1f} us ({streams * config.vocab * 4 / finish_seconds / 1e9:.1f} "
        f"GB/s of logits) (GPU medians)"
    )
    # 28 attends of 16 streams read 16 x 28 x 2 x (position + 1) x 2 KiB of cache: at 400,
    # 0.74 GB, under 7 ms at 110 GB/s. Embed and finish under 0.2 ms together.
    assert attend_seconds[400] < 7e-3
    assert embed_seconds + finish_seconds < 2e-4
