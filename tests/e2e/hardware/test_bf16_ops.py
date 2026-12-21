import gc
from typing import TYPE_CHECKING, Any

import pytest
import torch
import torch.nn.functional as F  # noqa: N812 - PyTorch's conventional alias

from chestnut_py import register_device
from chestnut_runtime import MemoryContext
from tests.unit.pytorch.test_bf16_ops import ALSO_COVERED, TRACE_OPS

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Iterator

D = "chestnut"
BF16 = torch.bfloat16
_RTOL = 1.6e-2
_ATOL = 1e-2
aten: Any = torch.ops.aten


@pytest.fixture(scope="module", autouse=True)
def context() -> "Generator[MemoryContext]":
    with MemoryContext.open(timeout=60.0) as opened:
        register_device(opened)
        yield opened
        # Frees reference cycles (failed-test tracebacks) only; a non-cyclic leak still raises.
        gc.collect()


def _same(device_value: torch.Tensor, cpu_value: torch.Tensor) -> None:
    assert device_value.device.type == "chestnut"
    assert device_value.dtype == cpu_value.dtype, (device_value.dtype, cpu_value.dtype)
    assert device_value.shape == cpu_value.shape
    torch.testing.assert_close(
        device_value.cpu(), cpu_value, rtol=_RTOL, atol=_ATOL, equal_nan=True
    )


def _bits(value: torch.Tensor) -> torch.Tensor:
    return value.contiguous().view(torch.int16)


def _assert_bitwise_equal(actual: torch.Tensor, expected: torch.Tensor) -> None:
    assert actual.dtype is BF16
    assert actual.shape == expected.shape
    nan = expected.isnan()
    assert torch.equal(actual.isnan(), nan)
    differing = (_bits(actual) != _bits(expected)) & ~nan
    assert not bool(differing.any()), actual[differing][:8].tolist()


def _conversion_inputs() -> torch.Tensor:
    edges = torch.tensor(
        [0.0, -0.0, 1.0, 1.00390625, 1.01171875, 3.4e38, 3.39e38, -3.4e38, 1e-40, 65504.0, 1e10]
    )
    edges = torch.cat([edges, torch.tensor([torch.inf, -torch.inf, torch.nan])])
    high = torch.arange(1 << 16, dtype=torch.int64) << 16
    lows = torch.tensor([0x0000, 0x7FFF, 0x8000, 0x8001, 0xFFFF], dtype=torch.int64)
    words = (high[:, None] | lows[None, :]).reshape(-1)
    words = torch.where(words >= 1 << 31, words - (1 << 32), words).to(torch.int32)
    return torch.cat([edges, words.view(torch.float32)])


def test_bf16_conversion_edges_match_cpu() -> None:
    values = _conversion_inputs()
    expected = values.to(BF16)
    device_values = values.to(D)
    converted = device_values.to(BF16)
    assert converted.dtype is BF16
    _assert_bitwise_equal(converted.cpu(), expected)

    # BF16 -> FP32 for all 65,536 patterns: exact, NaN stays NaN.
    patterns = torch.arange(1 << 16, dtype=torch.int32).to(torch.int16).view(BF16)
    widened = patterns.to(D).to(torch.float32).cpu()
    reference = patterns.to(torch.float32)
    assert torch.equal(widened.isnan(), reference.isnan())
    finite = ~reference.isnan()
    assert torch.equal(widened[finite].view(torch.int32), reference[finite].view(torch.int32))

    # The same values through the device's own FP32 buffer, and a strided destination.
    _assert_bitwise_equal(device_values.to(BF16).to(torch.float32).to(BF16).cpu(), expected)
    strided = torch.empty(2, values.numel(), dtype=BF16, device=D)[:, ::1]
    strided[0].copy_(device_values)
    _assert_bitwise_equal(strided[0].cpu(), expected)


def _layouts(generator: torch.Generator) -> "Iterator[tuple[torch.Tensor, torch.Tensor]]":
    contiguous = torch.randn(3, 4, generator=generator).to(BF16)
    yield contiguous, contiguous.to(D)
    transposed = torch.randn(4, 3, generator=generator).to(BF16)
    yield transposed.t(), transposed.to(D).t()
    padded = torch.randn(5, 6, generator=generator).to(BF16)
    yield padded[1:4, 2:6], padded.to(D)[1:4, 2:6]
    row = torch.randn(1, 4, generator=generator).to(BF16)
    yield row.expand(3, 4), row.to(D).expand(3, 4)


def _compare(device_value: object, cpu_value: object) -> None:
    if isinstance(cpu_value, list | tuple):
        assert isinstance(device_value, list | tuple)
        assert len(device_value) == len(cpu_value)
        for device_item, cpu_item in zip(device_value, cpu_value, strict=True):
            _compare(device_item, cpu_item)
    else:
        assert isinstance(device_value, torch.Tensor)
        assert isinstance(cpu_value, torch.Tensor)
        _same(device_value, cpu_value)


def _to_bf16(t: torch.Tensor) -> Any:  # noqa: ANN401 - aten returns Any
    return aten._to_copy(t.float() * 1.7, dtype=BF16)


def _add_mixed(t: torch.Tensor) -> list[torch.Tensor]:
    wide = t.float() * 0.37 + 0.11
    mask = torch.zeros(3, 4, dtype=t.dtype, device=t.device)
    return [
        aten.add(wide, t),
        aten.add(t, wide),
        aten.add(t, t, alpha=2),
        aten.add(t, 3),
        aten.add(t.unsqueeze(0).expand(2, 3, 4), mask),
    ]


def _log_softmax_backward(t: torch.Tensor) -> Any:  # noqa: ANN401 - aten returns Any
    output = aten._log_softmax(t, 1, False)
    return aten._log_softmax_backward_data(t * 0.5, output, 1, BF16)


def _detach(t: torch.Tensor) -> Any:  # noqa: ANN401 - aten returns Any
    detached = aten.detach(t)
    assert not detached.requires_grad
    return detached


_TRACE_CASES: "dict[str, list[Callable[[torch.Tensor], object]]]" = {
    "aten._log_softmax.default": [
        lambda t: [aten._log_softmax(t, 1, False), aten._log_softmax(t * 3, 0, False)]
    ],
    "aten._log_softmax_backward_data.default": [_log_softmax_backward],
    "aten.detach.default": [_detach],
    "aten._to_copy.default": [lambda t: aten._to_copy(t, dtype=torch.float32), _to_bf16],
    "aten._unsafe_view.default": [lambda t: aten._unsafe_view(t.contiguous(), [-1])],
    "aten.add.Tensor": [_add_mixed],
    "aten.cat.default": [
        lambda t: [aten.cat([t, t * 2, t + 1], 0), aten.cat([t, t], -1)],
    ],
    "aten.clone.default": [aten.clone, lambda t: aten.clone(t.t())],
    "aten.expand.default": [lambda t: aten.expand(t.unsqueeze(0), [2, 3, 4]).contiguous()],
    "aten.gelu.default": [aten.gelu],
    "aten.gelu_backward.default": [lambda t: aten.gelu_backward(t * 0.5, t)],
    "aten.split.Tensor": [lambda t: list(aten.split(t, 2, 1))],
    "aten.t.default": [aten.t],
    "aten.transpose.int": [lambda t: aten.transpose(t, 0, 1)],
    "aten.view.default": [lambda t: aten.view(t.contiguous(), [2, 6])],
}
# The matmuls are covered by the mm/addmm tests below and by test_wmma_matmul.py.
_MATMUL_OPS = {"aten.mm.default", "aten.bmm.default"}


def test_bf16_trace_list_is_fully_covered() -> None:
    assert set(_TRACE_CASES) | _MATMUL_OPS == {*TRACE_OPS, *ALSO_COVERED}


@pytest.mark.parametrize("name", list(_TRACE_CASES))
def test_bf16_trace_ops_match_cpu(name: str) -> None:
    generator = torch.Generator().manual_seed(3)
    for function in _TRACE_CASES[name]:
        for cpu, device in _layouts(generator):
            try:
                _compare(function(device), function(cpu))
            except Exception as error:
                message = f"{name} stride {tuple(cpu.stride())}"
                raise AssertionError(message) from error


def _network(
    x: torch.Tensor,
    w1: torch.Tensor,
    bias: torch.Tensor,
    w2: torch.Tensor,
    onehot: torch.Tensor,
) -> torch.Tensor:
    hidden = F.gelu(torch.addmm(bias, x, w1))
    parts = hidden.split(8, dim=1)
    mixed = torch.cat([*reversed(parts), hidden * 0.5], dim=1)
    logits = (mixed + mixed.t().contiguous().t()) @ w2
    logp = F.log_softmax(logits, dim=1)
    return -(logp * onehot).sum() / logp.shape[0]


def test_bf16_trace_ops_backward_match_cpu() -> None:
    generator = torch.Generator().manual_seed(21)
    batch, features, hidden, classes = 24, 40, 32, 17

    def leaf(*shape: int, scale: float = 1.0) -> torch.Tensor:
        return (torch.randn(*shape, generator=generator) * scale).to(BF16)

    cpu_leaves = [
        leaf(batch, features),
        leaf(features, hidden, scale=0.3),
        leaf(hidden, scale=0.1),
        leaf(hidden * 2, classes, scale=0.3),
    ]
    targets = torch.randint(0, classes, (batch,), generator=generator)
    onehot = F.one_hot(targets, classes).to(BF16)
    cpu_leaves = [t.requires_grad_() for t in cpu_leaves]
    device_leaves = [t.detach().to(D).requires_grad_() for t in cpu_leaves]
    cpu_loss = _network(*cpu_leaves, onehot)
    device_loss = _network(*device_leaves, onehot.to(D))
    cpu_loss.backward()
    device_loss.backward()
    _same(device_loss.detach(), cpu_loss.detach())
    for cpu_leaf, device_leaf in zip(cpu_leaves, device_leaves, strict=True):
        assert cpu_leaf.grad is not None
        assert device_leaf.grad is not None
        _same(device_leaf.grad, cpu_leaf.grad)


def _leaves(*shapes: tuple[int, ...], seed: int) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    generator = torch.Generator().manual_seed(seed)
    cpu = [torch.randn(*shape, generator=generator).to(BF16).requires_grad_() for shape in shapes]
    return cpu, [t.detach().to(D).requires_grad_() for t in cpu]


def _check_grads(cpu: list[torch.Tensor], device: list[torch.Tensor]) -> None:
    for cpu_leaf, device_leaf in zip(cpu, device, strict=True):
        assert cpu_leaf.grad is not None
        assert device_leaf.grad is not None
        _same(device_leaf.grad, cpu_leaf.grad)


@pytest.mark.parametrize("shape", [(65, 70, 33), (256, 64, 256), (1, 384, 1)], ids=str)
def test_bf16_mm_forward_backward_match_cpu(shape: tuple[int, int, int]) -> None:
    m, k, n = shape
    cpu, device = _leaves((m, k), (k, n), seed=m)
    gradient = torch.randn(m, n, generator=torch.Generator().manual_seed(1)).to(BF16)
    cpu_out = torch.mm(cpu[0], cpu[1])
    device_out = torch.mm(device[0], device[1])
    _same(device_out.detach(), cpu_out.detach())
    cpu_out.backward(gradient)
    device_out.backward(gradient.to(D))
    _check_grads(cpu, device)


@pytest.mark.parametrize("shape", [(65, 70, 33), (64, 384, 1152 // 8)], ids=str)
def test_bf16_addmm_forward_backward_match_cpu(shape: tuple[int, int, int]) -> None:
    m, k, n = shape
    cpu, device = _leaves((n,), (m, k), (k, n), seed=5)
    gradient = torch.randn(m, n, generator=torch.Generator().manual_seed(2)).to(BF16)
    cpu_out = torch.addmm(cpu[0], cpu[1], cpu[2])
    device_out = torch.addmm(device[0], device[1], device[2])
    _same(device_out.detach(), cpu_out.detach())
    cpu_out.backward(gradient)
    device_out.backward(gradient.to(D))
    _check_grads(cpu, device)


def test_bf16_addmm_outside_the_supported_form_raises() -> None:
    _, device = _leaves((65, 33), (65, 70), (70, 33), seed=6)
    with pytest.raises(RuntimeError, match="1-D bias"):
        torch.addmm(device[0], device[1], device[2])
    with pytest.raises(RuntimeError, match="beta=1 and alpha=1"):
        torch.addmm(device[0][0], device[1], device[2], beta=0.5, alpha=2)


def test_bf16_mm_backward_with_zero_stride_gradient() -> None:
    cpu, device = _leaves((48, 70), (70, 33), seed=9)
    seen: list[tuple[int, ...]] = []
    cpu_out = torch.mm(cpu[0], cpu[1])
    device_out = torch.mm(device[0], device[1])
    device_out.register_hook(lambda grad: seen.append(tuple(grad.stride())))
    cpu_out.sum().backward()
    device_out.sum().backward()
    assert seen == [(0, 0)]
    _check_grads(cpu, device)


def test_bf16_mm_with_all_zero_stride_operands() -> None:
    generator = torch.Generator().manual_seed(4)
    weight = torch.randn(33, 70, generator=generator).to(BF16)
    scalar = torch.tensor(1.5, dtype=BF16)
    device_scalar = torch.tensor(1.5, dtype=BF16, device=D)

    left = device_scalar.expand(48, 33)
    assert left.stride() == (0, 0)
    _same(torch.mm(left, weight.to(D)), torch.mm(scalar.expand(48, 33), weight))

    right = device_scalar.expand(70, 21)
    assert right.stride() == (0, 0)
    _same(torch.mm(weight.to(D), right), torch.mm(weight, scalar.expand(70, 21)))

    # The backward of an expanded sum feeds mm its gradient: grad.mm(w.t()).
    leaf = torch.randn(1, 33, generator=generator).to(BF16).requires_grad_()
    device_leaf = leaf.detach().to(D).requires_grad_()
    torch.mm(leaf.expand(48, 33), weight).sum().backward()
    torch.mm(device_leaf.expand(48, 33), weight.to(D)).sum().backward()
    assert leaf.grad is not None
    assert device_leaf.grad is not None
    _same(device_leaf.grad, leaf.grad)

    # An expanded gradient times a transposed weight, as the backward of ``x @ w.t()``.
    ones = torch.ones((), dtype=BF16, device=D).expand(48, 70)
    cpu_ones = torch.ones((), dtype=BF16).expand(48, 70)
    _same(torch.mm(ones, weight.to(D).t()), torch.mm(cpu_ones, weight.t()))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=str)
def test_reduced_float_mean_and_var_round_once_like_cpu(dtype: torch.dtype) -> None:
    rows = torch.randn(200, 37, generator=torch.Generator().manual_seed(37)).to(dtype)
    device = rows.to(D)
    for name, op in (
        ("mean(1)", lambda t: t.mean(1)),
        ("mean(0) of a transpose", lambda t: t.t().mean(0)),
        ("var(1)", lambda t: t.var(1)),
        ("var_mean mean", lambda t: torch.var_mean(t, 1)[1]),
    ):
        actual, expected = op(device).cpu(), op(rows)
        assert actual.dtype == dtype, name
        differ = int((actual != expected).sum())
        assert differ == 0, f"{name}: {differ} of {expected.numel()} differ"
    wide = device.mean(1, dtype=torch.float32).cpu()
    torch.testing.assert_close(wide, rows.mean(1, dtype=torch.float32), rtol=1e-5, atol=1e-5)
    # Accumulating 4096 ones in BF16 would stop at 256 (FP16: 2048); FP32 reaches 4096.
    ones = torch.ones(4096, dtype=dtype)
    assert float(ones.to(D).sum().cpu()) == 4096.0
    assert float(ones.to(D).mean().cpu()) == 1.0


def test_unsupported_dtypes_transfer_but_device_ops_raise() -> None:
    for dtype in (torch.int16, torch.int8, torch.float64):
        host = torch.arange(6, dtype=dtype).reshape(2, 3)
        device = host.to(D)
        assert device.dtype == dtype
        assert torch.equal(device.cpu(), host)
        assert torch.equal(device.t().cpu(), host.t())
        with pytest.raises(NotImplementedError, match="dtype"):
            device + 1
        with pytest.raises(NotImplementedError, match="dtype"):
            device.sum()
        with pytest.raises(RuntimeError, match="float32"):
            device @ device.t()
        del device

    for dtype in (torch.int32, torch.uint8):
        host = torch.arange(6, dtype=dtype).reshape(2, 3)
        device = host.to(D)
        assert torch.equal((device + 1).cpu(), host + 1)
        assert torch.equal(device.sum().cpu(), host.sum())
        with pytest.raises(RuntimeError, match="float32"):
            device @ device.t()
        del device
