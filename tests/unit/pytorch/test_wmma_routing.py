import subprocess
import sys
import textwrap
from pathlib import Path

_PRELUDE = """
import pytest
import torch

from chestnut_py import register_device
from tests.fakes.memory_context import FakeMemoryContext

context = FakeMemoryContext()
register_device(context)
D = "chestnut"


def same(device_value, cpu_value):
    assert device_value.device.type == "chestnut"
    assert device_value.dtype == cpu_value.dtype, (device_value.dtype, cpu_value.dtype)
    assert device_value.shape == cpu_value.shape
    torch.testing.assert_close(device_value.cpu(), cpu_value, rtol=1.6e-2, atol=1e-2)


def launches(function):
    before = len(context.wmma_calls)
    result = function()
    return result, len(context.wmma_calls) - before


def kernel(function):
    calls = (context.wmma_calls, context.gemv_calls, context.rows_matmul_calls)
    before = [len(c) for c in calls]
    result = function()
    taken = tuple(len(c) - b for c, b in zip(calls, before, strict=True))
    return result, {(1, 0, 0): "wmma", (0, 1, 0): "gemv", (0, 0, 1): "rows"}[taken]


def integers(generator, *shape, dtype):
    # Small integers: every sum is exact in FP32, so any order of addition gives the same bits.
    return torch.randint(-3, 4, shape, generator=generator).to(dtype)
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


def test_bf16_mm_addmm_bmm_use_wmma() -> None:
    _run(
        """
        g = torch.Generator().manual_seed(0)
        for dtype in (torch.bfloat16, torch.float16):
            a = torch.randn(37, 50, generator=g).to(dtype)
            b = torch.randn(50, 29, generator=g).to(dtype)
            bias = torch.randn(29, generator=g).to(dtype)
            a3 = torch.randn(3, 11, 20, generator=g).to(dtype)
            b3 = torch.randn(3, 20, 9, generator=g).to(dtype)

            out, count = launches(lambda: torch.mm(a.to(D), b.to(D)))
            assert count == 1
            same(out, torch.mm(a, b))

            out, count = launches(lambda: torch.addmm(bias.to(D), a.to(D), b.to(D)))
            assert count == 1
            # The bias add rounds the BF16 product again, so expect two roundings.
            same(out, torch.addmm(bias, a, b))

            out, count = launches(lambda: torch.bmm(a3.to(D), b3.to(D)))
            assert count == 1
            same(out, torch.bmm(a3, b3))
            call = context.wmma_calls[-1]
            assert (call.batch, call.m, call.n, call.k) == (3, 11, 9, 20)
        """
    )


def test_wmma_matmul_routes_expanded_and_transposed_operands() -> None:
    _run(
        """
        g = torch.Generator().manual_seed(1)
        BF16 = torch.bfloat16

        x = torch.randn(20, 13, generator=g).to(BF16)
        w = torch.randn(20, 7, generator=g).to(BF16)
        out, count = launches(lambda: x.to(D).mT @ w.to(D))
        assert count == 1
        same(out, x.mT @ w)

        a3 = torch.randn(4, 5, 6, generator=g).to(BF16)
        b2 = torch.randn(6, 3, generator=g).to(BF16)
        out, count = launches(lambda: torch.matmul(a3.to(D), b2.to(D)))
        assert count == 1
        same(out, torch.matmul(a3, b2))

        # Expanding the left operand gives the batch dimension a zero stride on A.
        a2 = torch.randn(5, 6, generator=g).to(BF16)
        b3 = torch.randn(4, 6, 3, generator=g).to(BF16)
        out, count = launches(lambda: torch.matmul(a2.to(D), b3.to(D)))
        assert count == 1
        same(out, torch.matmul(a2, b3))

        explicit = b2.to(D).expand(4, 6, 3)
        assert explicit.stride(0) == 0
        out, count = launches(lambda: torch.bmm(a3.to(D), explicit))
        assert count == 1
        same(out, torch.bmm(a3, b2.expand(4, 6, 3)))

        left = torch.randn(4, 6, 5, generator=g).to(BF16)
        out, count = launches(lambda: torch.bmm(left.to(D).transpose(1, 2), b3.to(D)))
        assert count == 1
        same(out, torch.bmm(left.transpose(1, 2), b3))
        call = context.wmma_calls[-1]
        assert call.a.strides == (30, 1, 5), call.a.strides

        padded = torch.randn(9, 12, generator=g).to(BF16)
        out, count = launches(lambda: padded.to(D)[1:8, 3:11] @ padded.to(D)[1:9, 2:9])
        assert count == 1
        same(out, padded[1:8, 3:11] @ padded[1:9, 2:9])
        """
    )


def test_one_row_times_a_transposed_row_major_weight_takes_gemv() -> None:
    _run(
        """
        import copy

        import torch.nn.functional as F
        from chestnut_runtime import AmdElementwiseDType
        from chestnut_py import _generic

        g = torch.Generator().manual_seed(3)
        for dtype, runtime_dtype in (
            (torch.bfloat16, AmdElementwiseDType.BF16),
            (torch.float16, AmdElementwiseDType.FP16),
        ):
            n, k = 7, 13
            w = torch.randn(n, k, generator=g).to(dtype)
            x = torch.randn(1, k, generator=g).to(dtype)
            bias = torch.randn(n, generator=g).to(dtype)
            wd, xd, biasd = w.to(D), x.to(D), bias.to(D)
            linear = torch.nn.Linear(k, n, bias=False, dtype=dtype)
            with torch.no_grad():
                linear.weight.copy_(w)
            linear_d = copy.deepcopy(linear).to(D)
            cases = (
                (lambda: F.linear(xd, wd), lambda: F.linear(x, w)),
                (lambda: F.linear(xd[None], wd), lambda: F.linear(x[None], w)),
                (lambda: xd @ wd.T, lambda: x @ w.T),
                (lambda: torch.mm(xd, wd.t()), lambda: torch.mm(x, w.t())),
                (lambda: torch.addmm(biasd, xd, wd.t()), lambda: torch.addmm(bias, x, w.t())),
                (lambda: F.linear(xd[None], wd, biasd), lambda: F.linear(x[None], w, bias)),
                (lambda: linear_d(xd[None]), lambda: linear(x[None]).detach()),
            )
            for index, (device_case, cpu_case) in enumerate(cases):
                out, taken = kernel(device_case)
                assert taken == "gemv", index
                same(out.detach(), cpu_case())
                call = context.gemv_calls[-1]
                assert (call.dtype, call.n, call.k, call.out_dtype) == (runtime_dtype, n, k, None)
                assert call.x_va == xd.data_ptr()
                weight = linear_d.weight if index == len(cases) - 1 else wd
                assert call.w_va == weight.data_ptr()

            # A run of whole rows from a bigger weight is still a contiguous [n][k] matrix.
            tall = torch.randn(n + 3, k, generator=g).to(dtype)
            out, taken = kernel(lambda: F.linear(xd, tall.to(D)[2 : 2 + n]))
            assert taken == "gemv"
            same(out, F.linear(x, tall[2 : 2 + n]))

            out, taken = kernel(lambda: _generic.wmma_matmul(xd, wd.T, out_dtype=torch.float32))
            assert taken == "gemv"
            assert context.gemv_calls[-1].out_dtype is AmdElementwiseDType.FP32
            torch.testing.assert_close(out.cpu(), x.float() @ w.float().T, rtol=1e-5, atol=1e-5)

            # k at the kernel's limit takes it; one more element stays on WMMA.
            for width, expected in ((8192, "gemv"), (8193, "wmma")):
                wide_w = torch.randn(3, width, generator=g).to(dtype)
                wide_x = torch.randn(1, width, generator=g).to(dtype)
                out, taken = kernel(lambda: F.linear(wide_x.to(D), wide_w.to(D)))
                assert taken == expected, width
                torch.testing.assert_close(
                    out.cpu().float(), F.linear(wide_x, wide_w).float(), rtol=1.6e-2, atol=0.25
                )
        """
    )


def test_other_layouts_keep_wmma() -> None:
    _run(
        """
        import torch.nn.functional as F

        g = torch.Generator().manual_seed(4)
        for dtype in (torch.bfloat16, torch.float16):
            n, k = 7, 13
            w = torch.randn(n, k, generator=g).to(dtype)
            x2 = torch.randn(2, k, generator=g).to(dtype)
            x = x2[:1]
            wd, xd = w.to(D), x.to(D)
            column_major = w.t().contiguous().t()
            spread = torch.randn(1, 2 * k, generator=g).to(dtype)
            padded = torch.randn(n, k + 5, generator=g).to(dtype)
            x3 = torch.randn(2, 1, k, generator=g).to(dtype)
            w3 = torch.randn(2, n, k, generator=g).to(dtype)
            x33 = torch.randn(33, k, generator=g).to(dtype)
            cases = (
                # 33 rows: more than either row kernel takes.
                (lambda: F.linear(x33.to(D), wd), lambda: F.linear(x33, w)),
                # A column-major weight: the right operand is a row-major (k, n) matrix.
                (lambda: F.linear(xd, column_major.to(D)), lambda: F.linear(x, column_major)),
                (lambda: xd @ wd.T.contiguous(), lambda: x @ w.T.contiguous()),
                # Weight rows with padding between them.
                (lambda: F.linear(xd, padded.to(D)[:, :k]), lambda: F.linear(x, padded[:, :k])),
                # A strided left operand.
                (lambda: F.linear(spread.to(D)[:, ::2], wd), lambda: F.linear(spread[:, ::2], w)),
                # One row in each of two batches.
                (lambda: torch.bmm(x3.to(D), w3.to(D).mT), lambda: torch.bmm(x3, w3.mT)),
            )
            for index, (device_case, cpu_case) in enumerate(cases):
                out, taken = kernel(device_case)
                assert taken == "wmma", index
                same(out, cpu_case())
        """
    )


def test_gemv_routing_respects_the_kernels_row_limit() -> None:
    _run(
        """
        from chestnut_runtime import GEMV_LOCAL_THREADS, GEMV_ROWS_PER_GROUP
        from chestnut_py._generic import _takes_gemv

        # The dispatch counts at most 2**32 - 1 threads, one wave of 32 per row.
        most = (0xFFFFFFFF // GEMV_LOCAL_THREADS) * GEMV_ROWS_PER_GROUP
        x = torch.empty(1, 4, dtype=torch.bfloat16, device="meta")
        for n, expected in ((most, True), (most + 1, False)):
            w = torch.empty(n, 4, dtype=torch.bfloat16, device="meta")
            assert _takes_gemv(x, w.T) is expected, n
        """
    )


def test_two_to_32_rows_times_a_transposed_row_major_weight_take_the_rows_kernel() -> None:
    _run(
        """
        import copy

        import torch.nn.functional as F
        from chestnut_runtime import AmdElementwiseDType
        from chestnut_py import _generic

        g = torch.Generator().manual_seed(5)
        for dtype, runtime_dtype in (
            (torch.bfloat16, AmdElementwiseDType.BF16),
            (torch.float16, AmdElementwiseDType.FP16),
        ):
            n, k = 19, 13
            w = integers(g, n, k, dtype=dtype)
            bias = integers(g, n, dtype=dtype)
            wd, biasd = w.to(D), bias.to(D)
            linear = torch.nn.Linear(k, n, dtype=dtype)
            with torch.no_grad():
                linear.weight.copy_(w)
                linear.bias.copy_(bias)
            linear_d = copy.deepcopy(linear).to(D)
            for m in (2, 16, 32):
                x = integers(g, m, k, dtype=dtype)
                xd = x.to(D)
                cases = (
                    (lambda: F.linear(xd, wd), lambda: F.linear(x, w)),
                    (lambda: F.linear(xd[None], wd), lambda: F.linear(x[None], w)),
                    (lambda: xd @ wd.T, lambda: x @ w.T),
                    (lambda: torch.mm(xd, wd.t()), lambda: torch.mm(x, w.t())),
                    (lambda: torch.matmul(xd, wd.mT), lambda: torch.matmul(x, w.mT)),
                    (
                        lambda: torch.bmm(xd[None], wd.mT[None]),
                        lambda: torch.bmm(x[None], w.mT[None]),
                    ),
                    # addmm: the product on the rows kernel, then one add of the bias.
                    (lambda: torch.addmm(biasd, xd, wd.t()), lambda: torch.addmm(bias, x, w.t())),
                    (lambda: F.linear(xd[None], wd, biasd), lambda: F.linear(x[None], w, bias)),
                    (lambda: linear_d(xd[None]), lambda: linear(x[None]).detach()),
                )
                for index, (device_case, cpu_case) in enumerate(cases):
                    out, taken = kernel(device_case)
                    assert taken == "rows", (m, index)
                    expected = cpu_case()
                    assert out.shape == expected.shape, (m, index)
                    assert torch.equal(out.detach().cpu(), expected), (m, index)
                    call = context.rows_matmul_calls[-1]
                    assert (call.dtype, call.m, call.n, call.k, call.out_dtype) == (
                        runtime_dtype, m, n, k, None
                    )
                    assert call.x_va == xd.data_ptr()
                    weight = linear_d.weight if index == len(cases) - 1 else wd
                    assert call.w_va == weight.data_ptr()

                # A run of whole rows from a bigger weight, and a run of whole activation rows,
                # are still contiguous row-major matrices: their offsets go to the kernel.
                tall = integers(g, n + 3, k, dtype=dtype)
                rows = integers(g, m + 4, k, dtype=dtype)
                out, taken = kernel(lambda: F.linear(rows.to(D)[3 : 3 + m], tall.to(D)[2 : 2 + n]))
                assert taken == "rows"
                assert torch.equal(out.cpu(), F.linear(rows[3 : 3 + m], tall[2 : 2 + n]))

                out, taken = kernel(lambda: _generic.wmma_matmul(xd, wd.T, out_dtype=torch.float32))
                assert taken == "rows"
                assert context.rows_matmul_calls[-1].out_dtype is AmdElementwiseDType.FP32
                assert out.dtype is torch.float32
                assert torch.equal(out.cpu(), x.float() @ w.float().T)

            # F.linear folds a [b, m, k] activation into b * m rows of one product.
            for shape, expected in (((2, 3, k), "rows"), ((4, 8, k), "rows"), ((3, 11, k), "wmma")):
                x = integers(g, *shape, dtype=dtype)
                out, taken = kernel(lambda: F.linear(x.to(D), wd))
                assert taken == expected, shape
                assert torch.equal(out.cpu(), F.linear(x, w)), shape

            # One row takes the one-row kernel; 33 rows are more than the rows kernel takes.
            for m, expected in ((1, "gemv"), (2, "rows"), (32, "rows"), (33, "wmma")):
                x = integers(g, m, k, dtype=dtype)
                out, taken = kernel(lambda: F.linear(x.to(D), wd))
                assert taken == expected, m
                assert torch.equal(out.cpu(), F.linear(x, w)), m
        """
    )


def test_few_row_batches_and_other_layouts_keep_wmma() -> None:
    _run(
        """
        import torch.nn.functional as F

        g = torch.Generator().manual_seed(6)
        for dtype in (torch.bfloat16, torch.float16):
            m, n, k = 4, 19, 13
            w = integers(g, n, k, dtype=dtype)
            x = integers(g, m, k, dtype=dtype)
            wd, xd = w.to(D), x.to(D)
            # torch.mm(x, V) with a plain [k, n] matrix V: column-major from the kernel's side.
            v = integers(g, k, n, dtype=dtype)
            padded = integers(g, n, k + 5, dtype=dtype)
            spread = integers(g, m, 2 * k, dtype=dtype)
            x_t = integers(g, k, m, dtype=dtype)
            x3 = integers(g, 2, m, k, dtype=dtype)
            w3 = integers(g, 2, n, k, dtype=dtype)
            cases = (
                (lambda: torch.mm(xd, v.to(D)), lambda: torch.mm(x, v)),
                (lambda: xd @ wd.T.contiguous(), lambda: x @ w.T.contiguous()),
                (lambda: F.linear(xd, w.t().contiguous().t().to(D)), lambda: F.linear(x, w)),
                # Weight rows with padding between them.
                (lambda: F.linear(xd, padded.to(D)[:, :k]), lambda: F.linear(x, padded[:, :k])),
                # Activation values with gaps between them, and a transposed activation.
                (lambda: F.linear(spread.to(D)[:, ::2], wd), lambda: F.linear(spread[:, ::2], w)),
                (lambda: F.linear(x_t.to(D).T, wd), lambda: F.linear(x_t.T, w)),
                # Two batches, each with its own weight: not one weight for all rows.
                (lambda: torch.bmm(x3.to(D), w3.to(D).mT), lambda: torch.bmm(x3, w3.mT)),
            )
            for index, (device_case, cpu_case) in enumerate(cases):
                out, taken = kernel(device_case)
                assert taken == "wmma", index
                assert torch.equal(out.cpu(), cpu_case()), index
        """
    )


def test_rows_matmul_routing_respects_the_kernels_limits() -> None:
    _run(
        """
        from chestnut_runtime import (
            ROWS_MATMUL_LOCAL_THREADS,
            ROWS_MATMUL_MAX_K,
            ROWS_MATMUL_TILE_N,
        )
        from chestnut_py._generic import _takes_rows_matmul

        # The dispatch counts at most 2**32 - 1 threads, one group per 16 weight rows.
        most = (0xFFFFFFFF // ROWS_MATMUL_LOCAL_THREADS) * ROWS_MATMUL_TILE_N
        x = torch.empty(2, 4, dtype=torch.bfloat16, device="meta")
        for n, expected in ((most, True), (most + 1, False)):
            w = torch.empty(n, 4, dtype=torch.bfloat16, device="meta")
            assert _takes_rows_matmul(x, w.T) is expected, n
        for k, expected in ((ROWS_MATMUL_MAX_K, True), (ROWS_MATMUL_MAX_K + 1, False)):
            x = torch.empty(2, k, dtype=torch.bfloat16, device="meta")
            w = torch.empty(3, k, dtype=torch.bfloat16, device="meta")
            assert _takes_rows_matmul(x, w.T) is expected, k
        """
    )


def test_wmma_matmul_rejects_mixed_dtypes_like_cpu() -> None:
    _run(
        """
        bf16 = torch.randn(2, 3).to(torch.bfloat16)
        fp32 = torch.randn(3, 4)
        for left, right in ((bf16, fp32), (fp32.t().contiguous(), bf16.t())):
            with pytest.raises(RuntimeError, match="same dtype") as cpu_error:
                torch.mm(left, right.t().contiguous().t())
            before = len(context.wmma_calls)
            with pytest.raises(RuntimeError, match="same dtype"):
                torch.mm(left.to(D), right.t().contiguous().t().to(D))
            assert len(context.wmma_calls) == before
        with pytest.raises(RuntimeError, match="expected scalar type"):
            torch.bmm(bf16[None], fp32[None])
        with pytest.raises(RuntimeError, match="expected scalar type"):
            torch.bmm(bf16[None].to(D), fp32[None].to(D))
        with pytest.raises(RuntimeError, match="cannot be multiplied"):
            torch.mm(bf16.to(D), bf16.to(D))
        """
    )


def test_wmma_empty_and_zero_k() -> None:
    _run(
        """
        BF16 = torch.bfloat16
        cases = (
            ((0, 3), (3, 4)),
            ((2, 0), (0, 4)),
            ((2, 3), (3, 0)),
            ((0, 2, 3), (0, 3, 4)),
            ((3, 2, 0), (3, 0, 4)),
        )
        for left_shape, right_shape in cases:
            left = torch.ones(left_shape, dtype=BF16)
            right = torch.ones(right_shape, dtype=BF16)
            expected = torch.matmul(left, right) if len(left_shape) == 2 else torch.bmm(left, right)
            before = len(context.wmma_calls)
            if len(left_shape) == 2:
                actual = torch.mm(left.to(D), right.to(D))
            else:
                actual = torch.bmm(left.to(D), right.to(D))
            same(actual, expected)
            assert len(context.wmma_calls) == before
        bias = torch.arange(4).to(BF16)
        left = torch.ones(2, 0, dtype=BF16)
        right = torch.ones(0, 4, dtype=BF16)
        actual = torch.addmm(bias.to(D), left.to(D), right.to(D))
        same(actual, torch.addmm(bias, left, right))
        """
    )


def test_fp32_matmul_does_not_use_wmma() -> None:
    _run(
        """
        g = torch.Generator().manual_seed(2)
        a = torch.randn(5, 6, generator=g)
        b = torch.randn(6, 7, generator=g)
        bias = torch.randn(7, generator=g)
        a3 = torch.randn(2, 5, 6, generator=g)
        b3 = torch.randn(2, 6, 7, generator=g)
        torch.testing.assert_close(torch.mm(a.to(D), b.to(D)).cpu(), a @ b)
        torch.testing.assert_close(
            torch.addmm(bias.to(D), a.to(D), b.to(D)).cpu(), torch.addmm(bias, a, b)
        )
        torch.testing.assert_close(torch.bmm(a3.to(D), b3.to(D)).cpu(), torch.bmm(a3, b3))
        assert len(context.fp32_matmul_calls) == 3
        assert context.fp32_matmul_calls[1].bias_va != 0

        # Zero-stride expanded views (e.g. linear().sum().backward()) run on fp32_matmul.
        lin_in_cpu = torch.randn(4, 6, generator=g, requires_grad=True)
        lin_w_cpu = torch.randn(5, 6, generator=g, requires_grad=True)
        lin_b_cpu = torch.randn(5, generator=g, requires_grad=True)
        lin_in_dev = lin_in_cpu.detach().to(D).requires_grad_()
        lin_w_dev = lin_w_cpu.detach().to(D).requires_grad_()
        lin_b_dev = lin_b_cpu.detach().to(D).requires_grad_()
        torch.nn.functional.linear(lin_in_cpu, lin_w_cpu, lin_b_cpu).sum().backward()
        torch.nn.functional.linear(lin_in_dev, lin_w_dev, lin_b_dev).sum().backward()
        torch.testing.assert_close(lin_in_dev.grad.cpu(), lin_in_cpu.grad, rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(lin_w_dev.grad.cpu(), lin_w_cpu.grad, rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(lin_b_dev.grad.cpu(), lin_b_cpu.grad, rtol=1e-4, atol=1e-5)
        bcast_b = torch.tensor([1.5], device=D).expand(7)
        torch.testing.assert_close(
            torch.addmm(bcast_b, a.to(D), b.to(D)).cpu(),
            torch.addmm(torch.full((7,), 1.5), a, b),
        )

        # 0-sync batch_norm inference + parallel training/backward + tiled im2col conv2d.
        x_cpu = torch.randn(2, 3, 5, 4, generator=g, requires_grad=True)
        w_cpu = torch.randn(4, 3, 3, 3, generator=g, requires_grad=True)
        bn_cpu = torch.nn.BatchNorm2d(4)
        x_dev = x_cpu.detach().to(D).requires_grad_()
        w_dev = w_cpu.detach().to(D).requires_grad_()
        bn_dev = torch.nn.BatchNorm2d(4).to(D)
        with torch.no_grad():
            bn_dev.weight.copy_(bn_cpu.weight)
            bn_dev.bias.copy_(bn_cpu.bias)
        y_cpu = bn_cpu(torch.nn.functional.conv2d(x_cpu, w_cpu, padding=1))
        y_dev = bn_dev(torch.nn.functional.conv2d(x_dev, w_dev, padding=1))
        torch.testing.assert_close(y_dev.detach().cpu(), y_cpu.detach(), rtol=1e-4, atol=1e-5)
        y_cpu.sum().backward()
        y_dev.sum().backward()
        torch.testing.assert_close(x_dev.grad.cpu(), x_cpu.grad, rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(w_dev.grad.cpu(), w_cpu.grad, rtol=1e-4, atol=1e-5)
        bn_cpu.eval()
        bn_dev.eval()
        torch.testing.assert_close(
            bn_dev(torch.nn.functional.conv2d(x_dev.detach(), w_dev.detach(), padding=1)).cpu(),
            bn_cpu(torch.nn.functional.conv2d(x_cpu.detach(), w_cpu.detach(), padding=1)),
            rtol=1e-4,
            atol=1e-5,
        )
        assert context.wmma_calls == []
        """
    )


def test_out_dtype_overloads_raise() -> None:
    _run(
        """
        a = torch.ones(2, 3, dtype=torch.bfloat16, device=D)
        with pytest.raises(NotImplementedError, match="out_dtype"):
            torch.ops.aten.mm.dtype(a, a.t().contiguous().t(), torch.float32)
        with pytest.raises(NotImplementedError, match="out_dtype"):
            torch.ops.aten.bmm.dtype(a[None], a.t()[None], torch.float32)
        assert context.wmma_calls == []
        """
    )
