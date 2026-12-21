import subprocess
import sys
import textwrap
from pathlib import Path

TRACE_OPS = (
    "aten._log_softmax.default",
    "aten._log_softmax_backward_data.default",
    "aten._to_copy.default",
    "aten._unsafe_view.default",
    "aten.add.Tensor",
    "aten.cat.default",
    "aten.clone.default",
    "aten.detach.default",
    "aten.gelu.default",
    "aten.gelu_backward.default",
    "aten.mm.default",
    "aten.split.Tensor",
    "aten.t.default",
    "aten.transpose.int",
    "aten.view.default",
)
ALSO_COVERED = ("aten.bmm.default", "aten.expand.default")

_PRELUDE = """
import pytest
import torch

from chestnut_py import register_device
from tests.fakes.memory_context import FakeMemoryContext

context = FakeMemoryContext()
register_device(context)
D = "chestnut"
BF16 = torch.bfloat16


def same(device_value, cpu_value, rtol=1.6e-2, atol=1e-2):
    assert device_value.device.type == "chestnut"
    assert device_value.dtype == cpu_value.dtype, (device_value.dtype, cpu_value.dtype)
    assert device_value.shape == cpu_value.shape
    torch.testing.assert_close(device_value.cpu(), cpu_value, rtol=rtol, atol=atol, equal_nan=True)


def layouts(generator):
    contiguous = torch.randn(3, 4, generator=generator).to(BF16)
    yield contiguous, contiguous.to(D)
    transposed = torch.randn(4, 3, generator=generator).to(BF16)
    yield transposed.t(), transposed.to(D).t()
    padded = torch.randn(5, 6, generator=generator).to(BF16)
    yield padded[1:4, 2:6], padded.to(D)[1:4, 2:6]
    row = torch.randn(1, 4, generator=generator).to(BF16)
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


def test_bf16_ops_match_cpu_bf16() -> None:
    _run(
        f"""
        TRACE = {TRACE_OPS!r} + {ALSO_COVERED!r}
        aten = torch.ops.aten
        g = torch.Generator().manual_seed(3)

        def to_copy(t):
            return aten._to_copy(t, dtype=torch.float32)

        def to_bf16(t):
            return aten._to_copy(t.float() * 1.7, dtype=BF16)

        def add_mixed(t):
            wide = t.float() * 0.37 + 0.11
            mask = torch.zeros(3, 4, dtype=t.dtype, device=t.device)
            return [
                aten.add(wide, t),
                aten.add(t, wide),
                aten.add(t, t, alpha=2),
                aten.add(t, 3),
                aten.add(t.unsqueeze(0).expand(2, 3, 4), mask),
            ]

        def cat(t):
            return [aten.cat([t, t * 2, t + 1], 0), aten.cat([t, t], -1)]

        def gelu_backward(t):
            return aten.gelu_backward(t * 0.5, t)

        def unsafe_view(t):
            return aten._unsafe_view(t.contiguous(), [-1])

        def log_softmax(t):
            return [aten._log_softmax(t, 1, False), aten._log_softmax(t * 3, 0, False)]

        def log_softmax_backward(t):
            output = aten._log_softmax(t, 1, False)
            return aten._log_softmax_backward_data(t * 0.5, output, 1, BF16)

        def detach(t):
            detached = aten.detach(t)
            assert not detached.requires_grad
            return detached

        cases = {{
            "aten._log_softmax.default": [log_softmax],
            "aten._log_softmax_backward_data.default": [log_softmax_backward],
            "aten.detach.default": [detach],
            "aten._to_copy.default": [to_copy, to_bf16],
            "aten._unsafe_view.default": [unsafe_view],
            "aten.add.Tensor": [add_mixed],
            "aten.cat.default": [cat],
            "aten.clone.default": [aten.clone, lambda t: aten.clone(t.t())],
            "aten.expand.default": [lambda t: aten.expand(t.unsqueeze(0), [2, 3, 4]).contiguous()],
            "aten.gelu.default": [aten.gelu],
            "aten.gelu_backward.default": [gelu_backward],
            "aten.split.Tensor": [lambda t: list(aten.split(t, 2, 1))],
            "aten.t.default": [aten.t],
            "aten.transpose.int": [lambda t: aten.transpose(t, 0, 1)],
            "aten.view.default": [lambda t: aten.view(t.contiguous(), [2, 6])],
        }}
        # BF16 mm and bmm are covered by test_wmma_routing.py and test_wmma_matmul.py.
        covered_elsewhere = {{"aten.mm.default", "aten.bmm.default"}}
        assert set(cases) | covered_elsewhere == set(TRACE), set(cases) ^ set(TRACE)

        def compare(device_value, cpu_value):
            if isinstance(cpu_value, (list, tuple)):
                assert len(device_value) == len(cpu_value)
                for d, c in zip(device_value, cpu_value):
                    compare(d, c)
            else:
                same(device_value, cpu_value)

        for name, fns in cases.items():
            for fn in fns:
                for cpu, device in layouts(g):
                    try:
                        compare(fn(device), fn(cpu))
                    except Exception as error:
                        raise AssertionError(f"{{name}} {{fn}} {{tuple(cpu.stride())}}") from error

        # Round trips: BF16 -> FP32 is exact, FP32 -> BF16 rounds like CPU, incl. edge values.
        values = torch.tensor(
            [0.0, -0.0, 1.0, 1.00390625, 1.01171875, 3.4e38, -3.4e38, 1e-40, float("inf"),
             float("-inf"), float("nan"), 65504.0, 1e10]
        )
        same(values.to(D).to(BF16), values.to(BF16))
        same(values.to(D).to(BF16).float(), values.to(BF16).float())
        bf = values.to(BF16)
        same(bf.to(D).float(), bf.float())
        small = torch.tensor([0.0, 1.0, -2.5, 1.00390625, 300.0, 6e-5]).to(BF16)
        same(small.to(D).to(torch.float16), small.to(torch.float16))
        same(small.float().to(D).half().to(BF16), small.float().half().to(BF16))
        assert bf.to(D)[2].item() == 1.0
        """
    )


def test_bf16_elementwise_and_reductions_match_cpu() -> None:
    _run(
        """
        g = torch.Generator().manual_seed(5)
        unary = [torch.exp, torch.tanh, torch.neg, torch.abs, torch.relu, torch.sigmoid,
                 lambda t: t * t, lambda t: t.pow(2), lambda t: t * 0.5 + 1,
                 lambda t: torch.where(t > 0, t, t * 0.1)]
        for cpu, device in layouts(g):
            for op in unary:
                same(op(device), op(cpu))
            same(device + device, cpu + cpu)
            same(device * device, cpu * cpu)
            same(device - 1, cpu - 1)
            same(device.sum(), cpu.sum())
            same(device.sum(0), cpu.sum(0))
            same(device.sum(1, keepdim=True), cpu.sum(1, keepdim=True))
            same(device.float().mean(), cpu.float().mean())
            same(device.amax(1), cpu.amax(1))
            same(device.to(torch.int64) + 1, cpu.to(torch.int64) + 1)
        # In-place and out= writes keep the BF16 storage.
        a = torch.randn(3, 4, generator=g).to(BF16)
        da = a.to(D)
        da.add_(da)
        a.add_(a)
        same(da, a)
        da.mul_(0.5)
        a.mul_(0.5)
        same(da, a)
        # Large reductions accumulate in FP32, not BF16.
        ones = torch.ones(4096, dtype=BF16)
        same(ones.to(D).sum(), ones.sum())
        """
    )


def test_unsupported_dtypes_raise_instead_of_reading_as_fp32() -> None:
    _run(
        """
        for dtype in (torch.float64, torch.int16, torch.int8):
            host = torch.arange(6, dtype=dtype).reshape(2, 3)
            device = host.to(D)
            assert device.dtype == dtype
            assert torch.equal(device.cpu(), host)
            assert torch.equal(device.t().cpu(), host.t())
            assert torch.equal(host.t().to(D).cpu(), host.t())
            for use in (
                lambda t: t + 1,
                lambda t: t * t,
                lambda t: t.sum(),
                lambda t: t.clone(),
                lambda t: t.float(),
                lambda t: torch.zeros(2, 3, device=D).to(dtype),
                lambda t: t.fill_(2),
                repr,
            ):
                with pytest.raises(NotImplementedError, match="dtype"):
                    use(device)
            with pytest.raises(RuntimeError, match="float32"):
                device @ device.t()

        for dtype in (torch.int32, torch.uint8):
            host = torch.arange(6, dtype=dtype).reshape(2, 3)
            device = host.to(D)
            assert torch.equal((device + 1).cpu(), host + 1)
            assert torch.equal(device.sum().cpu(), host.sum())
            with pytest.raises(RuntimeError, match="float32"):
                device @ device.t()
        """
    )


def test_reduced_float_mean_and_var_round_once_like_cpu() -> None:
    _run(
        """
        g = torch.Generator().manual_seed(37)
        for dtype in (BF16, torch.float16):
            rows = torch.randn(200, 37, generator=g).to(dtype)
            device = rows.to(D)
            cases = [
                (lambda t: t.mean(1), "mean(1)"),
                (lambda t: t.mean(1, keepdim=True), "mean(1, keepdim)"),
                (lambda t: t.t().mean(0), "mean(0) of a transpose"),
                (lambda t: t[:, ::2].mean(1), "mean(1) of a strided view"),
                (lambda t: t.mean(), "mean()"),
                (lambda t: t.var(1), "var(1)"),
                (lambda t: t.var(1, correction=0, keepdim=True), "var(1, correction=0)"),
                (lambda t: torch.var_mean(t, 1)[0], "var_mean var"),
                (lambda t: torch.var_mean(t, 1)[1], "var_mean mean"),
            ]
            for op, name in cases:
                actual, expected = op(device), op(rows)
                assert actual.dtype == expected.dtype, (dtype, name, actual.dtype)
                assert actual.shape == expected.shape, (dtype, name)
                differ = int((actual.cpu() != expected).sum())
                assert differ == 0, f"{dtype} {name}: {differ} of {expected.numel()} differ"
            # Asking for FP32 reduces straight into FP32; rounding to the input dtype first
            # would be off by up to 4e-3 (BF16) or 5e-4 (FP16) relative. The tolerance
            # allows only for CPU's FP32 summation order.
            for op, name in (
                (lambda t: t.mean(1, dtype=torch.float32), "mean(1, dtype=float32)"),
                (lambda t: t.sum(1, dtype=torch.float32), "sum(1, dtype=float32)"),
                (lambda t: t.sum(dtype=torch.float32), "sum(dtype=float32)"),
            ):
                actual, expected = op(device), op(rows)
                assert actual.dtype == torch.float32, (dtype, name, actual.dtype)
                torch.testing.assert_close(actual.cpu(), expected, rtol=1e-5, atol=1e-5)
        """
    )
