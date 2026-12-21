import subprocess
import sys
import textwrap
from pathlib import Path

_PRELUDE = """
import pytest
import torch
import torch.nn.functional as F

from chestnut_py import register_device
from tests.fakes.memory_context import FakeMemoryContext

context = FakeMemoryContext()
register_device(context)
D = "chestnut"


def same(device_value, cpu_value, rtol=1e-5, atol=1e-6):
    assert device_value.device.type == "chestnut"
    assert device_value.dtype == cpu_value.dtype, (device_value.dtype, cpu_value.dtype)
    torch.testing.assert_close(device_value.cpu(), cpu_value, rtol=rtol, atol=atol, equal_nan=True)


def layouts(generator):
    contiguous = torch.randn(3, 4, generator=generator)
    yield contiguous, contiguous.to(D)
    transposed = torch.randn(4, 3, generator=generator)
    yield transposed.t(), transposed.to(D).t()
    padded = torch.randn(5, 6, generator=generator)
    yield padded[1:4, 2:6], padded.to(D)[1:4, 2:6]
    row = torch.randn(1, 4, generator=generator)
    yield row.expand(3, 4), row.to(D).expand(3, 4)
"""


def _run(source: str) -> None:
    result = subprocess.run(  # noqa: S603 - fixed interpreter and test-owned source
        [sys.executable, "-c", _PRELUDE + textwrap.dedent(source)],
        check=False,
        capture_output=True,
        text=True,
        timeout=300,
        cwd=Path(__file__).resolve().parents[3],
    )
    assert result.returncode == 0, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"


def test_unary_ops_match_cpu_across_layouts() -> None:
    _run(
        """
        g = torch.Generator().manual_seed(1)
        ops = [
            torch.exp, torch.sigmoid, torch.tanh, torch.sin, torch.cos, torch.abs, torch.neg,
            torch.erf, lambda t: t.pow(2), lambda t: t.pow(3), lambda t: t.pow(-1),
            lambda t: t.abs().log(), lambda t: t.abs().sqrt(), lambda t: (t.abs() + 0.1).rsqrt(),
            lambda t: (t.abs() + 0.5).reciprocal(), lambda t: (t.abs() + 0.5).pow(-1.5),
            lambda t: t.abs().pow(0.5), lambda t: t.pow(2.5),
        ]
        for cpu, device in layouts(g):
            for op in ops:
                same(op(device), op(cpu))
        # Integer inputs promote to the default float dtype.
        integers = torch.arange(-3, 4)
        same(torch.exp(integers.to(D)), torch.exp(integers))
        same(torch.sqrt(integers.abs().to(D)), torch.sqrt(integers.abs()))
        # In-place on a strided column view writes through to the base tensor.
        cpu = torch.randn(3, 4, generator=g)
        device = cpu.to(D)
        cpu[:, 1].exp_()
        device[:, 1].exp_()
        same(device, cpu)
        with pytest.raises(NotImplementedError, match="floating"):
            torch.arange(3).to(D).pow(2)
        """
    )


def test_binary_ops_broadcast_promote_and_handle_scalars() -> None:
    _run(
        """
        g = torch.Generator().manual_seed(2)
        column = torch.randn(3, 1, generator=g)
        vector = torch.randn(4, generator=g)
        for cpu, device in layouts(g):
            for other in (column, vector, cpu.t().t()):
                other_device = other.to(D)
                same(device + other_device, cpu + other)
                same(torch.add(device, other_device, alpha=-0.5), torch.add(cpu, other, alpha=-0.5))
                same(device - other_device, cpu - other)
                same(device * other_device, cpu * other)
                same(device / (other_device.abs() + 0.5), cpu / (other.abs() + 0.5))
                same(torch.maximum(device, other_device), torch.maximum(cpu, other))
                same(torch.minimum(device, other_device), torch.minimum(cpu, other))
                for compare in (torch.eq, torch.ne, torch.lt, torch.le, torch.gt, torch.ge):
                    same(compare(device, other_device), compare(cpu, other))
                same(device.abs().pow(other_device), cpu.abs().pow(other))
            same(device + 2.5, cpu + 2.5)
            same(device * torch.tensor(-3.0), cpu * torch.tensor(-3.0))
            same(device / 4, cpu / 4)
            same(device > 0.25, cpu > 0.25)
            same(2.0 - device, 2.0 - cpu)

        # Integer tensors keep integer math; a float scalar promotes before comparing.
        integers = torch.tensor([-3, -1, 0, 2, 5])
        device_integers = integers.to(D)
        same(device_integers + 7, integers + 7)
        same(device_integers * device_integers, integers * integers)
        same(device_integers < 0.5, integers < 0.5)
        same(device_integers / 2, integers / 2)
        same(device_integers + 0.5, integers + 0.5)
        large = torch.tensor([2**40 + 1])
        same(large.to(D) + 1, large + 1)

        flags = torch.tensor([True, False, True, False])
        others = torch.tensor([True, True, False, False])
        same(torch.logical_and(flags.to(D), others.to(D)), torch.logical_and(flags, others))
        same(torch.logical_or(flags.to(D), others.to(D)), torch.logical_or(flags, others))
        same(flags.to(D) & others.to(D), flags & others)
        same(flags.to(D) | others.to(D), flags | others)
        same(~flags.to(D), ~flags)
        same(torch.logical_not(vector.to(D)), torch.logical_not(vector))

        nan = torch.tensor([float("nan"), 1.0, -2.0])
        same(torch.maximum(nan.to(D), torch.zeros(3).to(D)), torch.maximum(nan, torch.zeros(3)))
        same(torch.minimum(torch.zeros(3).to(D), nan.to(D)), torch.minimum(torch.zeros(3), nan))
        same(torch.relu(nan.to(D)[::2]), torch.relu(nan[::2]))

        half = torch.randn(5, generator=g).half()
        same(half.to(D) * 2 + half.to(D), half * 2 + half, rtol=1e-3, atol=1e-3)
        same(half.to(D) + vector[:1].to(D), half + vector[:1], rtol=1e-3, atol=1e-3)

        scalar = torch.tensor(2.0)
        same(scalar.to(D) * torch.tensor(3.0).to(D), scalar * 3.0)
        empty = torch.empty(0, 3)
        same(empty.to(D) + 1, empty + 1)

        # In-place broadcasting and strided destinations.
        cpu = torch.randn(3, 4, generator=g)
        device = cpu.to(D)
        cpu.add_(vector, alpha=2)
        device.add_(vector.to(D), alpha=2)
        cpu[:, 1:3].mul_(column)
        device[:, 1:3].mul_(column.to(D))
        same(device, cpu)
        with pytest.raises(RuntimeError, match="doesn't match the broadcast shape"):
            vector.to(D).add_(cpu.to(D))
        with pytest.raises(RuntimeError, match="Chestnut tensors"):
            device + torch.ones(3, 4)
        """
    )


def test_where_masked_fill_copy_fill_and_arange() -> None:
    _run(
        """
        g = torch.Generator().manual_seed(3)
        values = torch.randn(3, 4, generator=g)
        mask = values > 0
        same(
            torch.where(mask.to(D), values.to(D), -values.to(D)), torch.where(mask, values, -values)
        )
        same(torch.where(mask.to(D), values.to(D), 0.0), torch.where(mask, values, 0.0))
        same(
            values.to(D).masked_fill(mask.to(D), float("-inf")),
            values.masked_fill(mask, float("-inf")),
        )
        causal = torch.ones(4, 4, dtype=torch.bool).tril()
        same(torch.ones(4, 4, dtype=torch.bool, device=D).tril(), causal)
        same(torch.ones(4, 4, device=D).triu(1), torch.ones(4, 4).triu(1))

        signed = torch.tensor([-1.7, -0.2, 0.0, 0.6, 2.9])
        same(signed.to(D).to(torch.int64), signed.to(torch.int64))
        same(signed.to(D).to(torch.bool), signed.to(torch.bool))
        same(torch.tensor([3, -4]).to(D).to(torch.float32), torch.tensor([3.0, -4.0]))
        same(mask.to(D).to(torch.float32), mask.to(torch.float32))
        same(signed.to(D).half(), signed.half())

        target = torch.zeros(3, 4).to(D)
        target.t().copy_(values.t().to(D))
        same(target, values)
        target[1].copy_(torch.tensor(5.0).to(D))
        expected = values.clone()
        expected[1] = 5.0
        same(target, expected)

        for dtype in (torch.float32, torch.int64, torch.bool, torch.float16):
            same(torch.full((2, 3), 1, dtype=dtype, device=D), torch.full((2, 3), 1, dtype=dtype))
            same(torch.zeros(2, 3, dtype=dtype, device=D), torch.zeros(2, 3, dtype=dtype))
            same(torch.ones_like(values.to(D), dtype=dtype), torch.ones_like(values, dtype=dtype))
        strided = torch.zeros(4, 4).to(D)
        strided[:, ::2].fill_(7)
        cpu_strided = torch.zeros(4, 4)
        cpu_strided[:, ::2].fill_(7)
        same(strided, cpu_strided)

        same(torch.arange(5, device=D), torch.arange(5))
        same(torch.arange(2, 11, 3, device=D), torch.arange(2, 11, 3))
        same(torch.arange(0.0, 1.0, 0.25, device=D), torch.arange(0.0, 1.0, 0.25))
        same(torch.arange(5, 0, -2, device=D), torch.arange(5, 0, -2))
        same(
            torch.cat([values.to(D), values.t().to(D).t()], dim=1),
            torch.cat([values, values], dim=1),
        )
        same(torch.stack([values.to(D), values.to(D)]), torch.stack([values, values]))
        """
    )


def test_reductions_match_cpu() -> None:
    _run(
        """
        g = torch.Generator().manual_seed(4)
        cpu = torch.randn(2, 3, 4, generator=g)
        for source, device in ((cpu, cpu.to(D)), (cpu.transpose(0, 2), cpu.to(D).transpose(0, 2))):
            for dims in (None, 0, 1, 2, (0, 2), (1, 2), (0, 1, 2), -1):
                for keepdim in (False, True):
                    kwargs = {} if dims is None else {"dim": dims, "keepdim": keepdim}
                    same(device.sum(**kwargs), source.sum(**kwargs))
                    same(device.mean(**kwargs), source.mean(**kwargs))
                    if dims is not None:
                        same(device.amax(dims, keepdim), source.amax(dims, keepdim))
                        same(device.amin(dims, keepdim), source.amin(dims, keepdim))
                        same(device.var(dims, keepdim=keepdim), source.var(dims, keepdim=keepdim))
                        same(device.std(dims, correction=0), source.std(dims, correction=0))
            same(device.max(), source.max())
            same(device.min(), source.min())
            same(device.argmax(), source.argmax())
            for dim in range(3):
                same(device.argmax(dim), source.argmax(dim))
                same(device.argmin(dim, keepdim=True), source.argmin(dim, keepdim=True))
                values, indices = device.max(dim)
                cpu_values, cpu_indices = source.max(dim)
                same(values, cpu_values)
                same(indices, cpu_indices)

        integers = torch.tensor([[1, -2, 3], [4, 5, -6]])
        same(integers.to(D).sum(), integers.sum())
        same(integers.to(D).sum(1), integers.sum(1))
        flags = torch.tensor([True, False, True])
        same(flags.to(D).sum(), flags.sum())
        same(cpu.to(D).sum(dtype=torch.float16), cpu.sum(dtype=torch.float16), rtol=1e-3, atol=1e-2)
        empty = torch.empty(2, 0)
        same(empty.to(D).sum(1), empty.sum(1))
        with pytest.raises(IndexError):
            empty.to(D).amax(1)
        ties = torch.tensor([1.0, 3.0, 3.0, float("nan"), 3.0])
        same(ties.to(D).argmax(), ties.argmax())
        same(ties[:3].to(D).argmax(), ties[:3].argmax())
        same(torch.tensor(2.0).to(D).sum(), torch.tensor(2.0).sum())
        """
    )


def test_matmul_and_indexing_match_cpu_and_reject_bad_indices() -> None:
    _run(
        """
        g = torch.Generator().manual_seed(5)
        left = torch.randn(2, 3, 4, generator=g)
        right = torch.randn(2, 5, 4, generator=g).transpose(1, 2)
        same(torch.bmm(left.to(D), right.to(D)), torch.bmm(left, right))
        same(left.to(D) @ right.to(D), left @ right)
        empty_left, empty_right = torch.empty(2, 3, 0).to(D), torch.empty(2, 0, 4).to(D)
        same(torch.bmm(empty_left, empty_right), torch.zeros(2, 3, 4))

        source = torch.randn(4, 5, generator=g)
        index = torch.tensor([[0, 4, 1], [3, 3, 2], [1, 0, 0], [2, 2, 4]])
        same(torch.gather(source.to(D), 1, index.to(D)), torch.gather(source, 1, index))
        columns = index.t()[:, :4]
        same(torch.gather(source.t().to(D), 0, columns.to(D)), torch.gather(source.t(), 0, columns))
        rows = torch.tensor([3, 0, 3, 1])
        same(source.to(D).index_select(0, rows.to(D)), source.index_select(0, rows))
        same(source.to(D).index_select(1, rows.to(D)), source.index_select(1, rows))
        same(source.to(D)[rows.to(D)], source[rows])
        negative = torch.tensor([[-1, 0], [2, -4]])
        same(source.to(D)[negative.to(D)], source[negative])
        same(source.to(D)[:, rows.to(D)], source[:, rows])
        same(source.to(D)[rows], source[rows])

        weights = torch.randn(6, 3, generator=g)
        tokens = torch.tensor([[1, 5, 1], [0, 1, 4]])
        same(F.embedding(tokens.to(D), weights.to(D)), F.embedding(tokens, weights))
        updates = torch.randn(6, 3, generator=g)
        duplicate_rows = torch.tensor([1, 4, 1, 0, 1, 2])
        same(
            torch.zeros(6, 3)
            .to(D)
            .index_put((duplicate_rows.to(D),), updates.to(D), accumulate=True),
            torch.zeros(6, 3).index_put((duplicate_rows,), updates, accumulate=True),
        )
        unique_rows = torch.tensor([5, 0, 2])
        same(
            weights.to(D).index_put_((unique_rows.to(D),), updates[:3].to(D)),
            weights.clone().index_put_((unique_rows,), updates[:3]),
        )
        target = torch.tensor([[2], [0], [4], [1]])
        same(
            torch.zeros(4, 5).to(D).scatter(1, target.to(D), -1.0),
            torch.zeros(4, 5).scatter(1, target, -1.0),
        )

        for bad in (torch.tensor([[5]]), torch.tensor([[-1]])):
            with pytest.raises(IndexError, match="out of bounds"):
                torch.gather(source.to(D), 1, bad.expand(4, 1).to(D))
        with pytest.raises(IndexError, match="out of bounds"):
            source.to(D)[torch.tensor([4]).to(D)]
        with pytest.raises(IndexError, match="out of bounds"):
            F.embedding(torch.tensor([6]).to(D), weights.to(D))
        with pytest.raises(IndexError, match="out of bounds"):
            torch.zeros(4, 5).to(D).scatter(1, torch.tensor([[5], [0], [0], [0]]).to(D), 1.0)
        same(source.to(D)[(source > 0).to(D)], source[source > 0])
        same(source.to(D)[torch.tensor(True, device=D)], source[torch.tensor(True)])
        with pytest.raises(NotImplementedError, match="one index tensor"):
            source.to(D)[rows.to(D), rows.to(D)]
        with pytest.raises(NotImplementedError, match="int64"):
            source.to(D).index_select(0, rows.to(torch.int32))
        """
    )


def test_decomposed_ops_forward_and_backward_match_cpu() -> None:
    _run(
        """
        g = torch.Generator().manual_seed(6)

        def check(fn, *shapes, positive=False):
            cpu_inputs = []
            for shape in shapes:
                value = torch.randn(*shape, generator=g)
                cpu_inputs.append((value.abs() + 0.1 if positive else value).requires_grad_())
            device_inputs = [t.detach().to(D).requires_grad_() for t in cpu_inputs]
            expected, result = fn(*cpu_inputs), fn(*device_inputs)
            same(result.detach(), expected.detach(), rtol=1e-4, atol=1e-5)
            upstream = torch.randn(expected.shape, generator=g)
            expected.backward(upstream)
            result.backward(upstream.to(D))
            for device_input, cpu_input in zip(device_inputs, cpu_inputs):
                same(device_input.grad, cpu_input.grad, rtol=1e-4, atol=1e-5)

        check(F.silu, (3, 5))
        check(F.gelu, (3, 5))
        check(lambda t: F.gelu(t, approximate="tanh"), (3, 5))
        check(lambda t: t.softmax(-1), (2, 3, 5))
        check(lambda t: t.transpose(0, 1).softmax(0), (4, 3))
        check(lambda t: F.log_softmax(t, 1), (4, 6))
        check(lambda t, w: F.rms_norm(t, (5,), w), (3, 5), (5,))
        check(lambda t, w, b: F.layer_norm(t, (5,), w, b), (3, 5), (5,), (5,))
        check(lambda a, b: torch.tanh(a) * torch.sigmoid(b), (4,), (4,))
        check(lambda t: t.clamp(-0.3, 0.4), (3, 5))
        check(lambda t: t.std(0), (6, 3))
        check(lambda t: t.norm(), (3, 5))
        check(lambda q, k: (q @ k.transpose(-1, -2)).masked_fill(
            torch.ones(4, 4, dtype=torch.bool, device=q.device).triu(1), float("-inf")
        ).softmax(-1), (2, 4, 3), (2, 4, 3))

        logits = torch.randn(6, 5, generator=g, requires_grad=True)
        labels = torch.tensor([0, 4, 2, 2, 1, 3])
        device_logits = logits.detach().to(D).requires_grad_()
        for reduction in ("mean", "sum"):
            logits.grad = device_logits.grad = None
            expected = F.cross_entropy(logits, labels, reduction=reduction)
            result = F.cross_entropy(device_logits, labels.to(D), reduction=reduction)
            same(result.detach(), expected.detach(), rtol=1e-4, atol=1e-5)
            expected.backward()
            result.backward()
            same(device_logits.grad, logits.grad, rtol=1e-4, atol=1e-5)

        weights = torch.randn(7, 3, generator=g, requires_grad=True)
        device_weights = weights.detach().to(D).requires_grad_()
        tokens = torch.tensor([[1, 6, 1], [0, 1, 4]])
        F.embedding(tokens, weights).square().sum().backward()
        F.embedding(tokens.to(D), device_weights).square().sum().backward()
        same(device_weights.grad, weights.grad, rtol=1e-4, atol=1e-5)
        """
    )


def test_tiny_transformer_training_matches_cpu() -> None:
    _run(
        """
        from copy import deepcopy
        import torch.nn as nn

        torch.manual_seed(7)

        class Block(nn.Module):
            def __init__(self, vocab=11, width=8, heads=2, hidden=12):
                super().__init__()
                self.embed = nn.Embedding(vocab, width)
                self.norm = nn.RMSNorm(width)
                self.qkv = nn.Linear(width, 3 * width, bias=False)
                self.proj = nn.Linear(width, width, bias=False)
                self.gate = nn.Linear(width, hidden, bias=False)
                self.up = nn.Linear(width, hidden, bias=False)
                self.down = nn.Linear(hidden, width, bias=False)
                self.head = nn.Linear(width, vocab, bias=False)
                self.heads = heads

            def forward(self, tokens):
                x = self.embed(tokens)
                batch, length, width = x.shape
                q, k, v = self.qkv(self.norm(x)).split(width, -1)
                q, k, v = (
                    t.view(batch, length, self.heads, -1).transpose(1, 2) for t in (q, k, v)
                )
                scores = (q @ k.transpose(-1, -2)) * (width // self.heads) ** -0.5
                mask = torch.ones(length, length, dtype=torch.bool, device=x.device).tril()
                attention = scores.masked_fill(mask.logical_not(), float("-inf")).softmax(-1)
                mixed = (attention @ v).transpose(1, 2).reshape(batch, length, width)
                x = x + self.proj(mixed)
                h = self.norm(x)
                x = x + self.down(F.silu(self.gate(h)) * self.up(h))
                return self.head(self.norm(x))

        cpu_model = Block()
        device_model = deepcopy(cpu_model).to(D)
        cpu_optimizer = torch.optim.AdamW(cpu_model.parameters(), lr=1e-2)
        device_optimizer = torch.optim.AdamW(device_model.parameters(), lr=1e-2)
        tokens = torch.randint(0, 11, (2, 5))
        targets = torch.randint(0, 11, (2, 5))
        losses = []
        for _ in range(2):
            cpu_loss = F.cross_entropy(cpu_model(tokens).flatten(0, 1), targets.flatten())
            device_loss = F.cross_entropy(
                device_model(tokens.to(D)).flatten(0, 1), targets.to(D).flatten()
            )
            same(device_loss.detach(), cpu_loss.detach(), rtol=1e-4, atol=1e-5)
            cpu_loss.backward()
            device_loss.backward()
            for device_p, cpu_p in zip(device_model.parameters(), cpu_model.parameters()):
                same(device_p.grad, cpu_p.grad, rtol=1e-4, atol=1e-5)
            cpu_optimizer.step()
            device_optimizer.step()
            cpu_optimizer.zero_grad()
            device_optimizer.zero_grad()
            device_state = device_model.state_dict().values()
            for device_t, cpu_t in zip(device_state, cpu_model.state_dict().values()):
                same(device_t, cpu_t, rtol=1e-4, atol=1e-5)
            losses.append(cpu_loss.item())
        assert losses[1] < losses[0]
        """
    )


def test_int64_above_2_pow_53_graph_capture_and_nan_uint8_edge_cases() -> None:
    _run(
        """
        from chestnut_py import _generic

        i64_min = -(1 << 63)
        i64_max = (1 << 63) - 1
        p53 = (1 << 53) + 1
        n53 = -(1 << 53) - 7

        for val in (p53, n53, i64_max, i64_min):
            dev = torch.empty(3, dtype=torch.int64, device=D).fill_(val)
            cpu = torch.empty(3, dtype=torch.int64).fill_(val)
            assert torch.equal(dev.cpu(), cpu)

        base_cpu = torch.tensor([0, 1, p53, n53, i64_max - 2, i64_min + 2], dtype=torch.int64)
        base_dev = base_cpu.to(D)
        for s in (p53, n53, i64_max, i64_min):
            assert torch.equal((base_dev == s).cpu(), base_cpu == s)
            assert torch.equal((base_dev != s).cpu(), base_cpu != s)
        assert torch.equal((base_dev[:2] + p53).cpu(), base_cpu[:2] + p53)
        assert torch.equal((base_dev[:2] + n53).cpu(), base_cpu[:2] + n53)

        for start, end, step in (
            (p53, p53 + 5, 1),
            (n53, n53 - 6, -2),
            (i64_max - 4, i64_max, 1),
            (i64_min, i64_min + 4, 1),
            (0, p53, 1 << 53),
        ):
            assert torch.equal(
                torch.arange(start, end, step, dtype=torch.int64, device=D).cpu(),
                torch.arange(start, end, step, dtype=torch.int64),
            )

        # Graph capture path: scalars travel in kernargs with zero host transfers or precision loss.
        capturing = False
        context.is_capturing = lambda: capturing
        src_dev = torch.tensor([p53 - 1, p53, n53], dtype=torch.int64, device=D)
        out_fill = torch.empty(2, dtype=torch.int64, device=D)
        capturing = True
        try:
            out_fill.fill_(p53)
            out_add = src_dev[:1] + 1
            out_add_large = torch.zeros(1, dtype=torch.int64, device=D) + p53
            out_eq = src_dev == p53
            out_neg_eq = src_dev == n53
            out_max_fill = torch.full((2,), i64_max, dtype=torch.int64, device=D)
            out_min_fill = torch.full((2,), i64_min, dtype=torch.int64, device=D)
            out_arange = torch.arange(p53, p53 + 3, 1, dtype=torch.int64, device=D)
        finally:
            capturing = False
        assert out_fill.cpu().tolist() == [p53, p53]
        assert out_add.cpu().tolist() == [p53]
        assert out_add_large.cpu().tolist() == [p53]
        assert out_eq.cpu().tolist() == [False, True, False]
        assert out_neg_eq.cpu().tolist() == [False, False, True]
        assert out_max_fill.cpu().tolist() == [i64_max, i64_max]
        assert out_min_fill.cpu().tolist() == [i64_min, i64_min]
        assert out_arange.cpu().tolist() == [p53, p53 + 1, p53 + 2]

        # Bitwise and shift scalar-left / scalar-right promotion + Chestnut operand validation:
        assert torch.equal((p53 & base_dev).cpu(), p53 & base_cpu)
        assert torch.equal((base_dev ^ p53).cpu(), base_cpu ^ p53)
        shifts_cpu = torch.tensor([0, 1, 53], dtype=torch.int64)
        assert torch.equal((1 << shifts_cpu.to(D)).cpu(), 1 << shifts_cpu)
        with pytest.raises(TypeError, match="Chestnut tensor"):
            _generic._promoted_binary_dtype(1, 2)
        with pytest.raises(TypeError, match="Chestnut tensor"):
            _generic._promoted_binary_dtype(torch.tensor([1]), 2)

        # Float-to-uint8 overflow parity and contiguous/strided ReLU NaN propagation:
        f_cpu = torch.tensor(
            [-float("inf"), -1e20, -300.0, 0.0, 300.0, 1e20, float("inf"), float("nan")]
        )
        assert torch.equal(f_cpu.to(D).to(torch.uint8).cpu(), f_cpu.to(torch.uint8))

        relu_in = torch.tensor([-2.0, -0.0, 0.0, 3.5, float("nan")], dtype=torch.float32)
        same(torch.relu(relu_in.to(D)), torch.relu(relu_in))
        same(torch.relu(relu_in.to(D)[::2]), torch.relu(relu_in[::2]))
        relu_f16 = relu_in.to(torch.float16)
        same(torch.relu(relu_f16.to(D)), torch.relu(relu_f16))
        """
    )
