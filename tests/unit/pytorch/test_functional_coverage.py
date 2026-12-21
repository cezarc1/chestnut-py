import subprocess
import sys
import textwrap
from pathlib import Path

_PRELUDE = """
import warnings
import pytest
import torch
import torch.nn.functional as F

from chestnut_py import _compat, register_device
from chestnut_runtime import StreamCaptureError
from tests.fakes.memory_context import FakeMemoryContext

with warnings.catch_warnings():
    warnings.simplefilter("error")
    context = FakeMemoryContext()
    register_device(context)

D = "chestnut"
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


def test_track1_alu_bitwise_shifts_and_int32_uint8_dtypes() -> None:
    _run(
        """
        x = torch.tensor([-2.5, -1.5, -0.5, -0.0, 0.0, 0.5, 1.5, 2.5], dtype=torch.float32)
        dx = x.to(D)
        for fn in (torch.ceil, torch.floor, torch.trunc, torch.round):
            torch.testing.assert_close(fn(dx).cpu(), fn(x), rtol=0, atol=0)
        torch.testing.assert_close(torch.round(dx, decimals=0).cpu(), torch.round(x, decimals=0))
        with pytest.raises(NotImplementedError):
            torch.round(dx, decimals=2)

        u = torch.linspace(-0.95, 0.95, 12)
        du = u.to(D)
        for fn in (torch.asin, torch.acos, torch.atan):
            torch.testing.assert_close(fn(du).cpu(), fn(u), rtol=1e-5, atol=1e-5)
        y = torch.tensor([-1.0, 1.0, -2.0, 2.0])
        x2 = torch.tensor([2.0, -2.0, -1.0, 1.0])
        torch.testing.assert_close(
            torch.atan2(y.to(D), x2.to(D)).cpu(), torch.atan2(y, x2), rtol=1e-5, atol=1e-5
        )

        # fmod, remainder, and div rounding modes across floats and integers
        fa = torch.tensor([-7.5, 7.5, -3.0, 3.0])
        fb = torch.tensor([2.5, -2.5, 2.0, -2.0])
        torch.testing.assert_close(torch.fmod(fa.to(D), fb.to(D)).cpu(), torch.fmod(fa, fb))
        torch.testing.assert_close(
            torch.remainder(fa.to(D), fb.to(D)).cpu(), torch.remainder(fa, fb)
        )
        for mode in ("trunc", "floor"):
            torch.testing.assert_close(
                torch.div(fa.to(D), fb.to(D), rounding_mode=mode).cpu(),
                torch.div(fa, fb, rounding_mode=mode),
            )

        for dt in (torch.int64, torch.int32, torch.uint8):
            ia = (
                torch.tensor([1, 7, 15, 31], dtype=dt)
                if dt is torch.uint8
                else torch.tensor([-17, -7, 0, 19], dtype=dt)
            )
            ib = (
                torch.tensor([2, 3, 4, 5], dtype=dt)
                if dt is torch.uint8
                else torch.tensor([3, -3, 5, -5], dtype=dt)
            )
            dia, dib = ia.to(D), ib.to(D)
            assert torch.equal(torch.fmod(dia, dib).cpu(), torch.fmod(ia, ib))
            assert torch.equal(torch.remainder(dia, dib).cpu(), torch.remainder(ia, ib))
            assert torch.equal((dia // dib).cpu(), ia // ib)
            assert torch.equal(
                torch.div(dia, dib, rounding_mode="trunc").cpu(),
                torch.div(ia, ib, rounding_mode="trunc"),
            )
            assert torch.equal((~dia).cpu(), ~ia)
            assert torch.equal((dia & dib).cpu(), ia & ib)
            assert torch.equal((dia | dib).cpu(), ia | ib)
            assert torch.equal((dia ^ dib).cpu(), ia ^ ib)
            sh = torch.tensor([0, 1, 2, 3], dtype=dt)
            assert torch.equal((dia << sh.to(D)).cpu(), ia << sh)
            assert torch.equal((dia >> sh.to(D)).cpu(), ia >> sh)

        # Mixed-dtype out= bitwise shifts and bool bitwise ops
        b1 = torch.tensor([True, True, False, False])
        b2 = torch.tensor([True, False, True, False])
        assert torch.equal((~b1.to(D)).cpu(), ~b1)
        assert torch.equal((b1.to(D) ^ b2.to(D)).cpu(), b1 ^ b2)
        u8_a = torch.tensor([0x80, 0xFF, 0x01, 0x10], dtype=torch.uint8)
        u8_s = torch.tensor([1, 2, 7, 4], dtype=torch.uint8)
        out_dev = torch.empty(4, dtype=torch.int32, device=D)
        out_cpu = torch.empty(4, dtype=torch.int32)
        torch.bitwise_left_shift(u8_a.to(D), u8_s.to(D), out=out_dev)
        torch.bitwise_left_shift(u8_a, u8_s, out=out_cpu)
        assert torch.equal(out_dev.cpu(), out_cpu)

        with pytest.raises(ZeroDivisionError):
            _ = torch.tensor([5], dtype=torch.int32, device=D) // 0
        """
    )


def test_track2_prod_scans_nonzero_masked_select_and_bool_indexing() -> None:
    _run(
        """
        g = torch.Generator().manual_seed(42)
        x = torch.randn(3, 5, generator=g)
        dx = x.to(D)
        torch.testing.assert_close(dx.prod().cpu(), x.prod(), rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(dx.prod(dim=1, keepdim=True).cpu(), x.prod(dim=1, keepdim=True))
        i32 = torch.tensor([[1, 2, 3], [4, -1, 2]], dtype=torch.int32)
        assert torch.equal(i32.to(D).prod().cpu(), i32.prod())
        assert torch.equal(i32.to(D).prod(0).cpu(), i32.prod(0))

        # Single-tile and multi-tile (> 1024) cumsum and cumprod + autograd backward
        long_vec = torch.randn(2, 2305, generator=g) * 0.01 + 1.0
        torch.testing.assert_close(
            torch.cumsum(long_vec.to(D), dim=1).cpu(),
            torch.cumsum(long_vec, dim=1),
            rtol=1e-4,
            atol=1e-4,
        )
        small_prod = torch.linspace(0.8, 1.2, 16).reshape(2, 8).requires_grad_()
        d_prod = small_prod.detach().to(D).requires_grad_()
        small_prod.cumprod(dim=1).sum().backward()
        d_prod.cumprod(dim=1).sum().backward()
        torch.testing.assert_close(d_prod.grad.cpu(), small_prod.grad, rtol=1e-5, atol=1e-5)

        # nonzero, masked_select, and boolean indexing
        grid = torch.tensor([[0, 3, 0, -2], [5, 0, 0, 1]], dtype=torch.int32)
        assert torch.equal(torch.nonzero(grid.to(D)).cpu(), torch.nonzero(grid))
        vals = torch.arange(12, dtype=torch.float32).reshape(3, 4)
        mask = (vals % 3) != 0
        got_ms = torch.masked_select(vals.to(D), mask.to(D)).cpu()
        assert torch.equal(got_ms, torch.masked_select(vals, mask))
        assert torch.equal(vals.to(D)[mask.to(D)].cpu(), vals[mask])
        row_mask = torch.tensor([True, False, True])
        assert torch.equal(vals.to(D)[row_mask.to(D)].cpu(), vals[row_mask])

        # Data-dependent ops refuse graph capture explicitly
        context.is_capturing = lambda: True
        try:
            with pytest.raises(StreamCaptureError):
                torch.nonzero(grid.to(D))
            with pytest.raises(StreamCaptureError):
                torch.masked_select(vals.to(D), mask.to(D))
        finally:
            context.is_capturing = lambda: False
        """
    )


def test_track3_stable_sort_argsort_and_topk() -> None:
    _run(
        """
        # Ties, -0.0/+0.0, Inf, NaN
        special = torch.tensor(
            [2.0, float("nan"), -0.0, 2.0, float("-inf"), 0.0, float("inf"), 2.0]
        )
        for desc in (False, True):
            dv, di = torch.sort(special.to(D), descending=desc, stable=True)
            cv, ci = torch.sort(special, descending=desc, stable=True)
            assert torch.equal(di.cpu(), ci)
            assert torch.equal(dv.cpu().isnan(), cv.isnan())
            assert torch.equal(dv.cpu()[~cv.isnan()], cv[~cv.isnan()])
            assert torch.equal(torch.argsort(special.to(D), descending=desc, stable=True).cpu(), ci)

        # Multi-block Merge-Path sort (> 512 elements) + autograd
        g = torch.Generator().manual_seed(99)
        big = torch.randint(-20, 20, (2, 1300), generator=g).to(torch.float32).requires_grad_()
        dbig = big.detach().to(D).requires_grad_()
        cv, ci = torch.sort(big, dim=1, descending=True, stable=True)
        dv, di = torch.sort(dbig, dim=1, descending=True, stable=True)
        assert torch.equal(di.cpu(), ci)
        torch.testing.assert_close(dv.detach().cpu(), cv.detach(), rtol=0, atol=0)
        (cv[:, :50] * torch.arange(1.0, 51.0)).sum().backward()
        (dv[:, :50] * torch.arange(1.0, 51.0, device=D)).sum().backward()
        torch.testing.assert_close(dbig.grad.cpu(), big.grad, rtol=1e-5, atol=1e-5)

        # topk on large axis matches stable sort prefix
        tv_d, ti_d = torch.topk(dbig.detach(), 17, dim=1, largest=False)
        tv_c, _ = torch.topk(big.detach(), 17, dim=1, largest=False)
        _, stable_idx = torch.sort(big.detach(), dim=1, descending=False, stable=True)
        assert torch.equal(tv_d.cpu(), tv_c)
        assert torch.equal(ti_d.cpu(), stable_idx[:, :17])
        """
    )


def test_track4_scatter_reduce_conv2d_and_pooling_with_autograd() -> None:
    _run(
        """
        g = torch.Generator().manual_seed(123)
        base = torch.randn(3, 6, generator=g)
        copied = torch.ops.aten.copy(torch.zeros_like(base).to(D), base.to(D)).cpu()
        assert torch.equal(copied, base)

        idx = torch.tensor([[0, 2, 0, 5], [4, 1, 4, 1], [3, 3, 3, 2]])
        src = torch.randn(3, 4, generator=g)
        torch.testing.assert_close(
            base.to(D).scatter(1, idx.to(D), src.to(D)).cpu(), base.scatter(1, idx, src)
        )
        torch.testing.assert_close(
            base.to(D).scatter_add(1, idx.to(D), src.to(D)).cpu(), base.scatter_add(1, idx, src)
        )
        for red in ("sum", "prod", "mean", "amax", "amin"):
            for inc in (True, False):
                got = torch.scatter_reduce(
                    base.to(D), 1, idx.to(D), src.to(D), reduce=red, include_self=inc
                )
                want = torch.scatter_reduce(base, 1, idx, src, reduce=red, include_self=inc)
                torch.testing.assert_close(got.cpu(), want, rtol=1e-5, atol=1e-5)

        with pytest.raises(IndexError, match="out of bounds"):
            base.to(D).scatter_add(1, torch.tensor([[6, 0, 0, 0]] * 3, device=D), src.to(D))

        # Grouped + dilated + biased Conv2d in BF16 and FP32 with backward
        for dt, rtol, atol in ((torch.float32, 1e-4, 1e-5), (torch.bfloat16, 2e-2, 2e-2)):
            x = torch.randn(2, 4, 9, 8, generator=g, dtype=dt, requires_grad=True)
            w = (0.2 * torch.randn(6, 2, 3, 3, generator=g)).to(dt).detach().requires_grad_(True)
            b = torch.randn(6, generator=g, dtype=dt, requires_grad=True)
            dx = x.detach().to(D).requires_grad_(True)
            dw = w.detach().to(D).requires_grad_(True)
            db = b.detach().to(D).requires_grad_(True)
            cy = F.conv2d(x, w, b, stride=2, padding=2, dilation=2, groups=2)
            dy = F.conv2d(dx, dw, db, stride=2, padding=2, dilation=2, groups=2)
            torch.testing.assert_close(dy.detach().cpu(), cy.detach(), rtol=rtol, atol=atol)
            up = torch.randn_like(cy)
            cy.backward(up)
            dy.backward(up.to(D))
            torch.testing.assert_close(dx.grad.cpu(), x.grad, rtol=rtol, atol=atol)
            torch.testing.assert_close(dw.grad.cpu(), w.grad, rtol=rtol, atol=atol)
            torch.testing.assert_close(db.grad.cpu(), b.grad, rtol=rtol, atol=atol)

        # avg_pool2d, adaptive_avg_pool2d, avg_pool3d, adaptive_avg_pool3d, cdist, pdist
        p_in = torch.randn(2, 3, 7, 6, generator=g, requires_grad=True)
        dp_in = p_in.detach().to(D).requires_grad_(True)
        cp = F.avg_pool2d(p_in, 3, stride=2, padding=1, ceil_mode=True, count_include_pad=False)
        dp = F.avg_pool2d(dp_in, 3, stride=2, padding=1, ceil_mode=True, count_include_pad=False)
        torch.testing.assert_close(dp.detach().cpu(), cp.detach(), rtol=1e-5, atol=1e-6)
        cp.sum().backward()
        dp.sum().backward()
        torch.testing.assert_close(dp_in.grad.cpu(), p_in.grad, rtol=1e-5, atol=1e-6)

        a_in = torch.randn(2, 3, 7, 5, generator=g, requires_grad=True)
        da_in = a_in.detach().to(D).requires_grad_(True)
        ca = F.adaptive_avg_pool2d(a_in, (3, 2))
        da = F.adaptive_avg_pool2d(da_in, (3, 2))
        torch.testing.assert_close(da.detach().cpu(), ca.detach(), rtol=1e-5, atol=1e-6)
        ca.sum().backward()
        da.sum().backward()
        torch.testing.assert_close(da_in.grad.cpu(), a_in.grad, rtol=1e-5, atol=1e-6)

        v3 = torch.randn(2, 2, 4, 5, 6, generator=g, requires_grad=True)
        dv3 = v3.detach().to(D).requires_grad_(True)
        ca3 = F.adaptive_avg_pool3d(v3, (2, 3, 2))
        da3 = F.adaptive_avg_pool3d(dv3, (2, 3, 2))
        torch.testing.assert_close(da3.detach().cpu(), ca3.detach(), rtol=1e-5, atol=1e-6)
        ca3.sum().backward()
        da3.sum().backward()
        torch.testing.assert_close(dv3.grad.cpu(), v3.grad, rtol=1e-5, atol=1e-6)

        v3p = torch.randn(2, 2, 4, 5, 6, generator=g, requires_grad=True)
        dv3p = v3p.detach().to(D).requires_grad_(True)
        cp3 = F.avg_pool3d(v3p, 2, stride=2, ceil_mode=True, count_include_pad=False)
        dp3 = F.avg_pool3d(dv3p, 2, stride=2, ceil_mode=True, count_include_pad=False)
        torch.testing.assert_close(dp3.detach().cpu(), cp3.detach(), rtol=1e-5, atol=1e-6)
        cp3.sum().backward()
        dp3.sum().backward()
        torch.testing.assert_close(dv3p.grad.cpu(), v3p.grad, rtol=1e-5, atol=1e-6)

        pts1 = torch.randn(5, 4, generator=g)
        pts2 = torch.randn(3, 4, generator=g)
        torch.testing.assert_close(
            torch.cdist(pts1.to(D), pts2.to(D)).cpu(), torch.cdist(pts1, pts2), rtol=1e-5, atol=1e-5
        )
        torch.testing.assert_close(
            F.pdist(pts1.to(D)).cpu(), F.pdist(pts1), rtol=1e-5, atol=1e-5
        )
        """
    )


def test_torch_tag_core_operator_coverage_audit() -> None:
    _run(
        """
        core_ops = []
        for ns in torch.ops:
            if ns != "aten":
                continue
            packet_ns = getattr(torch.ops, ns)
            for name in dir(packet_ns):
                pkt = getattr(packet_ns, name)
                if not isinstance(pkt, torch._ops.OpOverloadPacket):
                    continue
                for ov_name in pkt.overloads():
                    ov = getattr(pkt, ov_name)
                    if torch.Tag.core in ov.tags:
                        core_ops.append(ov)

        covered = []
        missing = []
        for ov in core_ops:
            op_name = ov.name()
            has_direct = (
                torch._C._dispatch_has_kernel_for_dispatch_key(op_name, "PrivateUse1")
                or torch._C._dispatch_has_kernel_for_dispatch_key(
                    op_name, "CompositeImplicitAutograd"
                )
                or torch._C._dispatch_has_kernel_for_dispatch_key(
                    op_name, "CompositeExplicitAutograd"
                )
                or torch._C._dispatch_has_kernel_for_dispatch_key(
                    op_name, "CompositeExplicitAutogradNonFunctional"
                )
            )
            has_decomp = _compat.decomposition_for(ov) is not None
            if has_direct or has_decomp:
                covered.append(op_name)
            else:
                missing.append(op_name)

        assert set(missing) <= {
            "aten::_embedding_bag",
            "aten::_fft_c2r",
            "aten::_fft_r2c",
        }, f"Unexpected missing Tag.core ops: {sorted(missing)}"
        assert len(covered) >= len(core_ops) - 3
        """
    )


def test_masked_scatter_matches_cpu_and_rejects_bad_inputs() -> None:
    _run(
        """
        g = torch.Generator().manual_seed(7)

        def check(self_cpu, mask, source):
            want = self_cpu.masked_scatter(mask, source)
            got = self_cpu.to(D).masked_scatter(mask.to(D), source.to(D))
            assert got.device.type == "chestnut"
            assert got.dtype == want.dtype and got.shape == want.shape
            assert torch.equal(got.cpu(), want), (got.cpu(), want)

        for dtype in (torch.float32, torch.bfloat16, torch.int64):
            base = (torch.randn(2, 5, 4, generator=g) * 100).to(dtype)
            row_mask = torch.rand(2, 5, 1, generator=g) > 0.4
            needed = int(row_mask.sum()) * 4
            longer = (torch.randn(needed + 7, generator=g) * 100).to(dtype)
            check(base, row_mask, longer)
            check(base, torch.zeros(2, 5, 4, dtype=torch.bool), longer)
            exact = (torch.randn(8, 5, generator=g) * 100).to(dtype)
            check(base, torch.ones(2, 5, 4, dtype=torch.bool), exact)

        # The model's call: a (1, seq, 1) mask over BF16 embeddings, source (n_audio, hidden)
        embeds = torch.randn(1, 9, 16, generator=g).to(torch.bfloat16)
        audio = torch.zeros(1, 9, 1, dtype=torch.bool)
        audio[0, 2:6] = True
        check(embeds, audio, torch.randn(4, 16, generator=g).to(torch.bfloat16))

        # A mask with more dimensions than self broadcasts the result
        small = torch.randn(2, 3, generator=g)
        wide = torch.rand(4, 1, 3, generator=g) > 0.5
        check(small, wide, torch.randn(30, generator=g))

        # A transposed destination keeps row-major order of its logical shape
        stored = torch.randn(4, 3, generator=g)
        mask_t = torch.rand(3, 4, generator=g) > 0.5
        src_t = torch.randn(12, generator=g)
        dev_stored = stored.to(D)
        returned = dev_stored.t().masked_scatter_(mask_t.to(D), src_t.to(D))
        assert returned.data_ptr() == dev_stored.data_ptr() and returned.stride() == (1, 3)
        assert torch.equal(dev_stored.cpu(), stored.t().masked_scatter(mask_t, src_t).t())

        # In place through a view writes to its base; a strided source is read in its own order
        base = torch.randn(4, 6, generator=g)
        dev_base = base.to(D)
        view_mask = torch.rand(2, 3, generator=g) > 0.3
        src = torch.randn(3, 4, generator=g).t()
        dev_base[1:3, ::2].masked_scatter_(view_mask.to(D), src.to(D))
        base[1:3, ::2].masked_scatter_(view_mask, src)
        assert torch.equal(dev_base.cpu(), base)

        # Too few source elements raises CPU's error before anything is written (CPU writes partway)
        target = torch.zeros(2, 3)
        dev_target = target.to(D)
        many = torch.ones(2, 3, dtype=torch.bool)
        for short in (torch.ones(5), torch.ones(0)):
            with pytest.raises(RuntimeError, match="Number of elements of source < number of ones"):
                target.masked_scatter_(many, short)
            with pytest.raises(RuntimeError, match="Number of elements of source < number of ones"):
                dev_target.masked_scatter_(many.to(D), short.to(D))
        assert torch.equal(dev_target.cpu(), torch.zeros(2, 3))
        check(torch.zeros(2, 3), torch.zeros(2, 3, dtype=torch.bool), torch.ones(0))

        ones6 = torch.ones(6, device=D)
        with pytest.raises(RuntimeError, match="boolean masks"):
            dev_target.masked_scatter(torch.ones(2, 3, dtype=torch.uint8, device=D), ones6)
        with pytest.raises(RuntimeError, match="same dtypes"):
            dev_target.masked_scatter(many.to(D), ones6.to(torch.bfloat16))
        with pytest.raises(RuntimeError, match="expand"):
            dev_target.masked_scatter_(torch.ones(4, 2, 3, dtype=torch.bool, device=D), ones6)
        doubles = torch.ones(2, dtype=torch.float64).to(D)
        with pytest.raises(NotImplementedError, match="float64"):
            doubles.masked_scatter(torch.ones(2, dtype=torch.bool, device=D), doubles)
        """
    )
