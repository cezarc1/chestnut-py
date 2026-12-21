import traceback
from typing import TYPE_CHECKING

import pytest
import torch
import torch.nn.functional as F  # noqa: N812 - PyTorch convention

from chestnut_py import register_device
from chestnut_runtime import MemoryContext

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

_HALF = 0.5
_RTOL = 1e-4
_ATOL = 1e-5
D = "chestnut"


def _same(
    device: torch.Tensor, cpu: torch.Tensor, rtol: float = _RTOL, atol: float = _ATOL
) -> None:
    assert device.device.type == "chestnut"
    assert device.dtype == cpu.dtype, (device.dtype, cpu.dtype)
    torch.testing.assert_close(device.cpu(), cpu, rtol=rtol, atol=atol, equal_nan=True)


def _layouts(generator: torch.Generator) -> "Iterator[tuple[torch.Tensor, torch.Tensor]]":
    contiguous = torch.randn(3, 4, generator=generator)
    yield contiguous, contiguous.to(D)
    transposed = torch.randn(4, 3, generator=generator)
    yield transposed.t(), transposed.to(D).t()
    padded = torch.randn(5, 6, generator=generator)
    yield padded[1:4, 2:6], padded.to(D)[1:4, 2:6]
    row = torch.randn(1, 4, generator=generator)
    yield row.expand(3, 4), row.to(D).expand(3, 4)


def _on_device(body: "Callable[[], None]") -> None:
    with MemoryContext.open() as context:
        register_device(context)
        failure = None
        # Format failures as text so traceback frames do not retain device tensors across close().
        try:
            body()
        except Exception:  # noqa: BLE001 - re-raised below without the frames
            failure = traceback.format_exc()
        if failure is not None:
            raise AssertionError(failure)


def test_pointwise_ops_match_cpu_across_layouts_and_dtypes() -> None:
    def body() -> None:
        g = torch.Generator().manual_seed(20261102)
        unary: list[Callable[[torch.Tensor], torch.Tensor]] = [
            torch.exp,
            torch.sigmoid,
            torch.tanh,
            torch.sin,
            torch.cos,
            torch.abs,
            torch.neg,
            torch.erf,
            lambda t: t.pow(2),
            lambda t: t.pow(3),
            lambda t: t.pow(2.5),
            lambda t: t.abs().log(),
            lambda t: t.abs().sqrt(),
            lambda t: (t.abs() + 0.1).rsqrt(),
            lambda t: (t.abs() + 0.5).reciprocal(),
            lambda t: (t.abs() + 0.5).pow(-1.5),
        ]
        column = torch.randn(3, 1, generator=g)
        for cpu, device in _layouts(g):
            for op in unary:
                _same(op(device), op(cpu))
            other, other_device = column, column.to(D)
            _same(torch.add(device, other_device, alpha=-0.5), torch.add(cpu, other, alpha=-0.5))
            _same(device - other_device, cpu - other)
            _same(device * other_device, cpu * other)
            _same(device / (other_device.abs() + 0.5), cpu / (other.abs() + 0.5))
            _same(torch.maximum(device, other_device), torch.maximum(cpu, other))
            for compare in (torch.eq, torch.lt, torch.ge):
                _same(compare(device, other_device), compare(cpu, other))
            _same(torch.where(device > 0, device, other_device), torch.where(cpu > 0, cpu, other))
            _same(2.0 - device * 3, 2.0 - cpu * 3)

        integers = torch.tensor([-3, -1, 0, 2, 5, 2**40 + 1])
        device_integers = integers.to(D)
        _same(device_integers * 3 + 7, integers * 3 + 7)
        _same(device_integers < _HALF, integers < _HALF)
        _same(device_integers / 2, integers / 2)
        flags = torch.tensor([True, False, True, False])
        others = torch.tensor([True, True, False, False])
        _same(flags.to(D) & others.to(D), flags & others)
        _same(~flags.to(D) | others.to(D), ~flags | others)
        half = torch.randn(64, generator=g).half()
        _same(half.to(D)[::2] * 2 + 1, half[::2] * 2 + 1, rtol=1e-3, atol=1e-3)
        nan = torch.tensor([float("nan"), 1.0, -2.0, float("inf")])
        _same(torch.maximum(nan.to(D), torch.zeros(4).to(D)), torch.maximum(nan, torch.zeros(4)))
        _same(torch.sigmoid(nan.to(D) * 100), torch.sigmoid(nan * 100))

        signed = torch.tensor([-1.7, -0.2, 0.0, 0.6, 2.9])
        _same(signed.to(D).to(torch.int64), signed.to(torch.int64))
        _same(signed.to(D).to(torch.bool), signed.to(torch.bool))
        _same(signed.to(D).half(), signed.half())
        _same(integers.to(D).to(torch.float32), integers.to(torch.float32))
        for dtype in (torch.float32, torch.int64, torch.bool, torch.float16):
            _same(torch.full((3, 5), 1, dtype=dtype, device=D), torch.full((3, 5), 1, dtype=dtype))
        _same(torch.arange(2, 70, 3, device=D), torch.arange(2, 70, 3))
        _same(torch.arange(0.0, 1.0, 0.125, device=D), torch.arange(0.0, 1.0, 0.125))
        base = torch.randn(3, 4, generator=g)
        target = torch.zeros(4, 3).to(D)
        target.t().copy_(base.to(D))
        _same(target.t(), base)
        _same(torch.cat([base.to(D), base.t().to(D).t()], 1), torch.cat([base, base], 1))
        _same(
            torch.ones(5, 5, dtype=torch.bool, device=D).tril(),
            torch.ones(5, 5, dtype=torch.bool).tril(),
        )

    _on_device(body)


def test_reductions_and_matmul_match_cpu() -> None:
    def body() -> None:
        g = torch.Generator().manual_seed(20261102)
        cpu = torch.randn(4, 5, 6, generator=g)
        for source, device in ((cpu, cpu.to(D)), (cpu.transpose(0, 2), cpu.to(D).transpose(0, 2))):
            for dims in ((0,), (2,), (0, 2), (1, 2), (0, 1, 2)):
                _same(device.sum(dims), source.sum(dims))
                _same(device.mean(dims, keepdim=True), source.mean(dims, keepdim=True))
                _same(device.amax(dims), source.amax(dims))
                _same(device.amin(dims), source.amin(dims))
                _same(device.var(dims), source.var(dims))
            for dim in range(3):
                _same(device.argmax(dim), source.argmax(dim))
                _same(device.argmin(dim), source.argmin(dim))
        _same(cpu.to(D).sum(), cpu.sum())
        _same(cpu.to(D).argmax(), cpu.argmax())
        _same(torch.tensor([[3, -1], [7, 2]]).to(D).sum(0), torch.tensor([[3, -1], [7, 2]]).sum(0))
        left = torch.randn(3, 7, 9, generator=g)
        right = torch.randn(3, 5, 9, generator=g).transpose(1, 2)
        _same(torch.bmm(left.to(D), right.to(D)), torch.bmm(left, right))
        _same(left.to(D) @ right.to(D), left @ right)

    _on_device(body)


def test_indexing_matches_cpu_and_rejects_bad_indices_without_poisoning() -> None:
    def body() -> None:
        g = torch.Generator().manual_seed(20261102)
        source = torch.randn(6, 5, generator=g)
        index = torch.randint(0, 5, (6, 3), generator=g)
        _same(torch.gather(source.to(D), 1, index.to(D)), torch.gather(source, 1, index))
        columns = torch.tensor([4, 0, 4, 2])
        _same(source.to(D).index_select(1, columns.to(D)), source.index_select(1, columns))
        _same(
            source.to(D)[torch.tensor([[-1, 0], [3, -6]]).to(D)],
            source[torch.tensor([[-1, 0], [3, -6]])],
        )
        tokens = torch.tensor([[1, 5, 1], [0, 1, 4]])
        _same(F.embedding(tokens.to(D), source.to(D)), F.embedding(tokens, source))
        updates = torch.randn(6, 5, generator=g)
        duplicates = torch.tensor([1, 4, 1, 0, 1, 2])
        _same(
            torch.zeros(6, 5).to(D).index_put((duplicates.to(D),), updates.to(D), accumulate=True),
            torch.zeros(6, 5).index_put((duplicates,), updates, accumulate=True),
        )
        target = torch.tensor([[2], [0], [4], [1], [3], [0]])
        _same(
            torch.zeros(6, 5).to(D).scatter(1, target.to(D), -1.0),
            torch.zeros(6, 5).scatter(1, target, -1.0),
        )
        with pytest.raises(IndexError, match="out of bounds"):
            F.embedding(torch.tensor([6]).to(D), source.to(D))
        with pytest.raises(IndexError, match="out of bounds"):
            torch.gather(source.to(D), 1, torch.full((6, 1), -1).to(D))
        dev_vals, dev_idx = source.to(D).sort()
        cpu_vals, cpu_idx = source.sort()
        _same(dev_vals, cpu_vals)
        _same(dev_idx, cpu_idx)
        with pytest.raises(NotImplementedError, match="no decomposition"):
            torch.fft.rfft(source.to(D))
        moved = source.to(D)
        with pytest.raises(RuntimeError, match="single memory location"):
            moved[1:].copy_(moved[:-1])
        # The explicit errors above were host-side; the context must still compute.
        _same(source.to(D) * 2, source * 2)

    _on_device(body)


def test_decomposed_ops_forward_and_backward_match_cpu() -> None:
    def body() -> None:
        g = torch.Generator().manual_seed(20261102)

        def check(fn: "Callable[..., torch.Tensor]", *shapes: tuple[int, ...]) -> None:
            cpu_inputs = [torch.randn(*shape, generator=g).requires_grad_() for shape in shapes]
            device_inputs = [t.detach().to(D).requires_grad_() for t in cpu_inputs]
            expected, result = fn(*cpu_inputs), fn(*device_inputs)
            _same(result.detach(), expected.detach())
            upstream = torch.randn(expected.shape, generator=g)
            expected.backward(upstream)
            result.backward(upstream.to(D))
            for device_input, cpu_input in zip(device_inputs, cpu_inputs, strict=True):
                assert device_input.grad is not None
                assert cpu_input.grad is not None
                _same(device_input.grad, cpu_input.grad)

        check(F.silu, (4, 9))
        check(F.gelu, (4, 9))
        check(lambda t: F.gelu(t, approximate="tanh"), (4, 9))
        check(lambda t: t.softmax(-1), (2, 3, 7))
        check(lambda t: F.log_softmax(t, 1), (5, 6))
        check(lambda t, w: F.rms_norm(t, (6,), w), (4, 6), (6,))
        check(lambda t, w, b: F.layer_norm(t, (6,), w, b), (4, 6), (6,), (6,))
        check(
            lambda q, k: (
                (q @ k.transpose(-1, -2))
                .masked_fill(
                    torch.ones(5, 5, dtype=torch.bool, device=q.device).triu(1), float("-inf")
                )
                .softmax(-1)
            ),
            (2, 5, 4),
            (2, 5, 4),
        )

        logits = torch.randn(8, 7, generator=g, requires_grad=True)
        labels = torch.randint(0, 7, (8,), generator=g)
        device_logits = logits.detach().to(D).requires_grad_()
        expected = F.cross_entropy(logits, labels)
        result = F.cross_entropy(device_logits, labels.to(D))
        _same(result.detach(), expected.detach())
        expected.backward()
        result.backward()
        assert device_logits.grad is not None
        assert logits.grad is not None
        _same(device_logits.grad, logits.grad)

        masked = torch.full((2, 4), float("-inf"))
        masked[0, 1] = 0.0
        _same(masked.to(D).softmax(-1), masked.softmax(-1))

    _on_device(body)
