import gc
import struct
from typing import TYPE_CHECKING

import pytest
import torch
import torch.nn.functional as F  # noqa: N812 - PyTorch convention

from chestnut_py import register_device
from chestnut_runtime import MemoryContext, StreamCaptureError, StreamGraphIndexError

if TYPE_CHECKING:
    from collections.abc import Generator

D = "chestnut"


@pytest.fixture(scope="module", autouse=True)
def context() -> "Generator[MemoryContext]":
    with MemoryContext.open(timeout=60.0) as opened:
        register_device(opened)
        yield opened
        gc.collect()


def test_hardware_track1_alu_bitwise_shifts_and_int32_uint8() -> None:
    edge = torch.tensor(
        [-3.5, -2.5, -1.5, -0.5, -0.0, 0.0, 0.5, 1.5, 2.5, 3.5, float("inf"), float("-inf")],
        dtype=torch.float32,
    )
    dev_edge = edge.to(D)
    for fn in (torch.ceil, torch.floor, torch.trunc, torch.round):
        got = fn(dev_edge).cpu()
        want = fn(edge)
        assert got.view(torch.int32).tolist() == want.view(torch.int32).tolist()
    # Verify -0.5 rounds to -0.0 preserving signbit on RDNA4 v_rndne_f32
    r_neg0 = torch.round(torch.tensor([-0.5], device=D)).cpu()
    assert struct.pack("<f", float(r_neg0.item())) == struct.pack("<f", -0.0)

    unit = torch.linspace(-0.98, 0.98, 64)
    d_unit = unit.to(D)
    for fn in (torch.asin, torch.acos, torch.atan):
        torch.testing.assert_close(fn(d_unit).cpu(), fn(unit), rtol=2e-6, atol=2e-6)
    g = torch.Generator().manual_seed(20261203)
    y = torch.randn(128, generator=g)
    x = torch.randn(128, generator=g)
    torch.testing.assert_close(
        torch.atan2(y.to(D), x.to(D)).cpu(), torch.atan2(y, x), rtol=2e-6, atol=2e-6
    )

    # Float and integer fmod, remainder, and floor/trunc division
    fa = torch.tensor([-7.5, 7.5, -3.0, 3.0, -1.0, 1.0])
    fb = torch.tensor([2.5, -2.5, 2.0, -2.0, 2.0, -2.0])
    torch.testing.assert_close(torch.fmod(fa.to(D), fb.to(D)).cpu(), torch.fmod(fa, fb))
    torch.testing.assert_close(torch.remainder(fa.to(D), fb.to(D)).cpu(), torch.remainder(fa, fb))
    for mode in ("trunc", "floor"):
        torch.testing.assert_close(
            torch.div(fa.to(D), fb.to(D), rounding_mode=mode).cpu(),
            torch.div(fa, fb, rounding_mode=mode),
        )

    for dt in (torch.int64, torch.int32, torch.uint8):
        if dt is torch.uint8:
            ia = torch.tensor([0, 1, 7, 128, 200, 255], dtype=dt)
            ib = torch.tensor([1, 2, 3, 5, 13, 17], dtype=dt)
            sh = torch.tensor([0, 1, 2, 3, 4, 7], dtype=dt)
        else:
            ia = torch.tensor([-100000, -17, -1, 0, 42, 123456], dtype=dt)
            ib = torch.tensor([7, -3, 5, -5, 11, -13], dtype=dt)
            sh = torch.tensor([0, 1, 4, 8, 15, 30], dtype=dt)
        dia, dib, dsh = ia.to(D), ib.to(D), sh.to(D)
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
        assert torch.equal((dia << dsh).cpu(), ia << sh)
        assert torch.equal((dia >> dsh).cpu(), ia >> sh)

    # Mixed-dtype out= shift semantics
    u8_v = torch.tensor([0x80, 0xFF, 0x01, 0x10], dtype=torch.uint8)
    u8_s = torch.tensor([1, 2, 7, 4], dtype=torch.uint8)
    out_dev = torch.empty(4, dtype=torch.int32, device=D)
    out_cpu = torch.empty(4, dtype=torch.int32)
    torch.bitwise_left_shift(u8_v.to(D), u8_s.to(D), out=out_dev)
    torch.bitwise_left_shift(u8_v, u8_s, out=out_cpu)
    assert torch.equal(out_dev.cpu(), out_cpu)


def test_hardware_track2_prod_multitile_scans_and_compaction() -> None:
    # Neumaier precision check on 100,000 elements where naive FP32 scan loses low bits
    n = 100_000
    high_low = torch.full((n,), 1e-3, dtype=torch.float32)
    high_low[0] = 10000.0
    got_scan = torch.cumsum(high_low.to(D), dim=0).cpu()
    ref_f64 = torch.cumsum(high_low.to(torch.float64), dim=0).to(torch.float32)
    torch.testing.assert_close(got_scan, ref_f64, rtol=1e-6, atol=2e-3)

    g = torch.Generator().manual_seed(20261204)
    mat = (torch.randn(4, 2500, generator=g) * 0.002 + 1.0).requires_grad_()
    dmat = mat.detach().to(D).requires_grad_()
    c_cs = torch.cumsum(mat, dim=1)
    d_cs = torch.cumsum(dmat, dim=1)
    torch.testing.assert_close(d_cs.detach().cpu(), c_cs.detach(), rtol=1e-5, atol=1e-4)
    c_cs.sum().backward()
    d_cs.sum().backward()
    assert mat.grad is not None
    assert dmat.grad is not None
    torch.testing.assert_close(dmat.grad.cpu(), mat.grad, rtol=1e-5, atol=1e-4)

    # prod and cumprod
    p_src = torch.linspace(0.9, 1.1, 48).reshape(3, 4, 4)
    torch.testing.assert_close(p_src.to(D).prod().cpu(), p_src.prod(), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(
        torch.cumprod(p_src.to(D), dim=2).cpu(), torch.cumprod(p_src, dim=2), rtol=1e-5, atol=1e-5
    )

    # nonzero, masked_select, and boolean indexing across 3D tensor (> 1024 elements)
    vol = torch.randint(-2, 3, (8, 16, 17), generator=g, dtype=torch.int32)
    dvol = vol.to(D)
    assert torch.equal(torch.nonzero(dvol).cpu(), torch.nonzero(vol))
    mask = vol > 0
    dmask = mask.to(D)
    assert torch.equal(torch.masked_select(dvol, dmask).cpu(), torch.masked_select(vol, mask))
    assert torch.equal(dvol[dmask].cpu(), vol[mask])


def test_hardware_track3_parallel_stable_sort_and_topk() -> None:
    # Exact tie-breaking, +-0.0, +-Inf, NaN
    special = torch.tensor(
        [3.0, float("nan"), -0.0, 3.0, float("-inf"), 0.0, float("inf"), -3.0, float("nan"), 3.0],
        dtype=torch.float32,
    )
    for desc in (False, True):
        dv, di = torch.sort(special.to(D), descending=desc, stable=True)
        cv, ci = torch.sort(special, descending=desc, stable=True)
        assert torch.equal(di.cpu(), ci)
        assert torch.equal(dv.cpu().isnan(), cv.isnan())
        assert torch.equal(dv.cpu()[~cv.isnan()], cv[~cv.isnan()])

    # Multi-block Merge-Path sort (4 x 8,192 elements with heavy ties) + topk
    g = torch.Generator().manual_seed(20261205)
    heavy_ties = torch.randint(-50, 50, (4, 8192), generator=g, dtype=torch.int32)
    for desc in (False, True):
        dv, di = torch.sort(heavy_ties.to(D), dim=1, descending=desc, stable=True)
        cv, ci = torch.sort(heavy_ties, dim=1, descending=desc, stable=True)
        assert torch.equal(dv.cpu(), cv)
        assert torch.equal(di.cpu(), ci)

    bf16_scores = torch.randn(3, 4096, generator=g).to(torch.bfloat16)
    tk_v_d, tk_i_d = torch.topk(bf16_scores.to(D), 32, dim=1, largest=True)
    tk_v_c, _ = torch.topk(bf16_scores, 32, dim=1, largest=True)
    _, stable_idx = torch.sort(bf16_scores, dim=1, descending=True, stable=True)
    assert torch.equal(tk_v_d.cpu(), tk_v_c)
    assert torch.equal(tk_i_d.cpu(), stable_idx[:, :32])


def test_hardware_track4_scatter_and_wmma_conv2d() -> None:
    g = torch.Generator().manual_seed(20261206)
    self_t = torch.randn(4, 16, generator=g)
    idx = torch.randint(0, 16, (4, 64), generator=g)
    src = torch.randn(4, 64, generator=g)
    d_self, d_idx, d_src = self_t.to(D), idx.to(D), src.to(D)

    torch.testing.assert_close(d_self.scatter(1, d_idx, d_src).cpu(), self_t.scatter(1, idx, src))
    torch.testing.assert_close(
        d_self.scatter_add(1, d_idx, d_src).cpu(),
        self_t.scatter_add(1, idx, src),
        rtol=1e-5,
        atol=1e-5,
    )
    for red in ("sum", "prod", "mean", "amax", "amin"):
        for inc in (True, False):
            got = torch.scatter_reduce(d_self, 1, d_idx, d_src, reduce=red, include_self=inc)
            want = torch.scatter_reduce(self_t, 1, idx, src, reduce=red, include_self=inc)
            torch.testing.assert_close(got.cpu(), want, rtol=1e-4, atol=1e-5)

    x_bf = torch.randn(2, 8, 12, 11, generator=g, dtype=torch.bfloat16)
    w_bf = (0.15 * torch.randn(12, 4, 3, 3, generator=g)).to(torch.bfloat16)
    b_bf = torch.randn(12, generator=g, dtype=torch.bfloat16)
    x_ref = x_bf.double().requires_grad_()
    w_ref = w_bf.double().requires_grad_()
    b_ref = b_bf.double().requires_grad_()
    dx_bf = x_bf.to(D).requires_grad_()
    dw_bf = w_bf.to(D).requires_grad_()
    db_bf = b_bf.to(D).requires_grad_()

    # CPU BF16 conv2d backward accumulates in BF16; grade WMMA's FP32-accumulated BF16 against FP64.
    cy_ref = F.conv2d(x_ref, w_ref, b_ref, stride=2, padding=2, dilation=2, groups=2)
    dy_bf = F.conv2d(dx_bf, dw_bf, db_bf, stride=2, padding=2, dilation=2, groups=2)
    torch.testing.assert_close(
        dy_bf.detach().cpu(), cy_ref.detach().to(torch.bfloat16), rtol=1.6e-2, atol=1.6e-2
    )
    up_bf = torch.randn(dy_bf.shape, generator=g, dtype=torch.bfloat16)
    cy_ref.backward(up_bf.double())
    dy_bf.backward(up_bf.to(D))
    assert x_ref.grad is not None
    assert dx_bf.grad is not None
    assert w_ref.grad is not None
    assert dw_bf.grad is not None
    assert b_ref.grad is not None
    assert db_bf.grad is not None
    torch.testing.assert_close(
        dx_bf.grad.cpu(), x_ref.grad.to(torch.bfloat16), rtol=1.6e-2, atol=1.6e-2
    )
    torch.testing.assert_close(
        dw_bf.grad.cpu(), w_ref.grad.to(torch.bfloat16), rtol=1.6e-2, atol=1.6e-2
    )
    torch.testing.assert_close(
        db_bf.grad.cpu(), b_ref.grad.to(torch.bfloat16), rtol=1.6e-2, atol=1.6e-2
    )


def test_hardware_track4_avg_pooling_forward_and_backward() -> None:
    g = torch.Generator().manual_seed(20261208)
    p2 = torch.randn(2, 4, 9, 7, generator=g, requires_grad=True)
    dp2 = p2.detach().to(D).requires_grad_()
    cp2 = F.avg_pool2d(p2, 3, stride=2, padding=1, ceil_mode=True, count_include_pad=False)
    dp2_out = F.avg_pool2d(dp2, 3, stride=2, padding=1, ceil_mode=True, count_include_pad=False)
    torch.testing.assert_close(dp2_out.detach().cpu(), cp2.detach(), rtol=1e-5, atol=1e-6)
    cp2.sum().backward()
    dp2_out.sum().backward()
    assert p2.grad is not None
    assert dp2.grad is not None
    torch.testing.assert_close(dp2.grad.cpu(), p2.grad, rtol=1e-5, atol=1e-6)

    a2 = torch.randn(2, 4, 9, 7, generator=g, requires_grad=True)
    da2 = a2.detach().to(D).requires_grad_()
    ca2 = F.adaptive_avg_pool2d(a2, (3, 4))
    da2_out = F.adaptive_avg_pool2d(da2, (3, 4))
    torch.testing.assert_close(da2_out.detach().cpu(), ca2.detach(), rtol=1e-5, atol=1e-6)
    ca2.sum().backward()
    da2_out.sum().backward()
    assert a2.grad is not None
    assert da2.grad is not None
    torch.testing.assert_close(da2.grad.cpu(), a2.grad, rtol=1e-5, atol=1e-6)

    p3 = torch.randn(1, 3, 4, 6, 5, generator=g, requires_grad=True)
    dp3 = p3.detach().to(D).requires_grad_()
    cp3 = F.avg_pool3d(p3, 2, stride=2, ceil_mode=True, count_include_pad=False)
    dp3_out = F.avg_pool3d(dp3, 2, stride=2, ceil_mode=True, count_include_pad=False)
    torch.testing.assert_close(dp3_out.detach().cpu(), cp3.detach(), rtol=1e-5, atol=1e-6)
    cp3.sum().backward()
    dp3_out.sum().backward()
    assert p3.grad is not None
    assert dp3.grad is not None
    torch.testing.assert_close(dp3.grad.cpu(), p3.grad, rtol=1e-5, atol=1e-6)

    a3 = torch.randn(1, 3, 4, 6, 5, generator=g, requires_grad=True)
    da3 = a3.detach().to(D).requires_grad_()
    ca3 = F.adaptive_avg_pool3d(a3, (2, 3, 2))
    da3_out = F.adaptive_avg_pool3d(da3, (2, 3, 2))
    torch.testing.assert_close(da3_out.detach().cpu(), ca3.detach(), rtol=1e-5, atol=1e-6)
    ca3.sum().backward()
    da3_out.sum().backward()
    assert a3.grad is not None
    assert da3.grad is not None
    torch.testing.assert_close(da3.grad.cpu(), a3.grad, rtol=1e-5, atol=1e-6)


def test_hardware_graph_capture_replay_and_index_error_guard() -> None:
    g = torch.Generator().manual_seed(20261207)
    x_static = torch.randn(2, 64, generator=g).to(D)
    idx_static = torch.randint(0, 64, (2, 16), generator=g).to(D)
    src_static = torch.randn(2, 16, generator=g).to(D)
    out_static = torch.zeros(2, 64, device=D)

    graph = torch.accelerator.Graph()
    with graph:
        scanned = torch.cumsum(x_static, dim=1)
        sorted_vals, _ = torch.sort(scanned, dim=1, descending=True)
        scattered = sorted_vals.scatter_add(1, idx_static, src_static)
        out_static.copy_(torch.round(scattered * 10.0) / 10.0)

    new_x = torch.randn(2, 64, generator=g)
    new_idx = torch.randint(0, 64, (2, 16), generator=g)
    new_src = torch.randn(2, 16, generator=g)
    x_static.copy_(new_x.to(D))
    idx_static.copy_(new_idx.to(D))
    src_static.copy_(new_src.to(D))
    graph.replay()

    ref = torch.cumsum(new_x, dim=1)
    ref_sorted, _ = torch.sort(ref, dim=1, descending=True)
    ref_scat = ref_sorted.scatter_add(1, new_idx, new_src)
    ref_out = torch.round(ref_scat * 10.0) / 10.0
    torch.testing.assert_close(out_static.cpu(), ref_out, rtol=1e-5, atol=1e-5)

    # Out-of-bounds index during graph replay raises StreamGraphIndexError without corrupting GPU
    bad_idx = new_idx.clone()
    bad_idx[0, 0] = 99
    idx_static.copy_(bad_idx.to(D))
    graph.replay()
    with pytest.raises(StreamGraphIndexError):
        torch.accelerator.synchronize()
    graph.reset()

    # Data-dependent nonzero refuses capture cleanly, leaving context healthy
    bad_graph = torch.accelerator.Graph()
    with pytest.raises(StreamCaptureError), bad_graph:
        _ = torch.nonzero(x_static)
    bad_graph.reset()

    # Context remains healthy after both errors
    check = (torch.arange(8, dtype=torch.int32, device=D) << 2).cpu()
    assert check.tolist() == [i << 2 for i in range(8)]


def test_hardware_masked_scatter_matches_cpu() -> None:
    g = torch.Generator().manual_seed(20261218)

    def check(self_cpu: torch.Tensor, mask: torch.Tensor, source: torch.Tensor) -> None:
        want = self_cpu.masked_scatter(mask, source)
        got = self_cpu.to(D).masked_scatter(mask.to(D), source.to(D))
        assert got.dtype == want.dtype
        assert torch.equal(got.cpu(), want)

    for dtype in (torch.float32, torch.bfloat16, torch.int64):
        base = (torch.randn(3, 700, 4, generator=g) * 100).to(dtype)
        row_mask = torch.rand(3, 700, 1, generator=g) > 0.4
        longer = (torch.randn(int(row_mask.sum()) * 4 + 9, generator=g) * 100).to(dtype)
        check(base, row_mask, longer)
        check(base, torch.zeros(3, 700, 4, dtype=torch.bool), longer)
        exact = (torch.randn(2100, 4, generator=g) * 100).to(dtype)
        check(base, torch.ones(3, 700, 4, dtype=torch.bool), exact)

    # The model's call at its size: BF16 embeddings (1, seq, 2048), audio rows in the middle
    embeds = torch.randn(1, 200, 2048, generator=g).to(torch.bfloat16)
    audio = torch.zeros(1, 200, 1, dtype=torch.bool)
    audio[0, 20:170] = True
    check(embeds, audio, torch.randn(150, 2048, generator=g).to(torch.bfloat16))

    small = torch.randn(2, 3, generator=g)
    check(small, torch.rand(4, 1, 3, generator=g) > 0.5, torch.randn(30, generator=g))

    stored = torch.randn(40, 30, generator=g)
    mask_t = torch.rand(30, 40, generator=g) > 0.5
    src_t = torch.randn(1200, generator=g)
    dev_stored = stored.to(D)
    returned = dev_stored.t().masked_scatter_(mask_t.to(D), src_t.to(D))
    assert returned.data_ptr() == dev_stored.data_ptr()
    assert torch.equal(dev_stored.cpu(), stored.t().masked_scatter(mask_t, src_t).t())

    base = torch.randn(4, 6, generator=g)
    dev_base = base.to(D)
    view_mask = torch.rand(2, 3, generator=g) > 0.3
    src = torch.randn(3, 4, generator=g).t()
    dev_base[1:3, ::2].masked_scatter_(view_mask.to(D), src.to(D))
    base[1:3, ::2].masked_scatter_(view_mask, src)
    assert torch.equal(dev_base.cpu(), base)

    dev_target = torch.zeros(2, 3, device=D)
    with pytest.raises(RuntimeError, match="Number of elements of source < number of ones"):
        dev_target.masked_scatter_(torch.ones(2, 3, dtype=torch.bool, device=D), src.to(D)[:1])
    assert torch.equal(dev_target.cpu(), torch.zeros(2, 3))


def test_hardware_masked_scatter_in_a_graph_and_its_short_source_guard() -> None:
    g = torch.Generator().manual_seed(20261219)
    embeds_static = torch.randn(1, 64, 128, generator=g).to(torch.bfloat16).to(D)
    mask_static = torch.zeros(1, 64, 1, dtype=torch.bool, device=D)
    source_static = torch.randn(24, 128, generator=g).to(torch.bfloat16).to(D)
    out_static = torch.zeros(1, 64, 128, dtype=torch.bfloat16, device=D)
    inplace_static = torch.zeros(1, 64, 128, dtype=torch.bfloat16, device=D)

    graph = torch.accelerator.Graph()
    with graph:
        out_static.copy_(embeds_static.masked_scatter(mask_static, source_static))
        inplace_static.copy_(embeds_static)
        inplace_static.masked_scatter_(mask_static, source_static)

    for start, rows in ((5, 24), (40, 10), (0, 0)):
        embeds = torch.randn(1, 64, 128, generator=g).to(torch.bfloat16)
        mask = torch.zeros(1, 64, 1, dtype=torch.bool)
        mask[0, start : start + rows] = True
        source = torch.randn(24, 128, generator=g).to(torch.bfloat16)
        embeds_static.copy_(embeds.to(D))
        mask_static.copy_(mask.to(D))
        source_static.copy_(source.to(D))
        graph.replay()
        want = embeds.masked_scatter(mask, source)
        assert torch.equal(out_static.cpu(), want)
        assert torch.equal(inplace_static.cpu(), want)

    # More true rows than the source holds: the replay flags it and the next sync raises
    too_many = torch.zeros(1, 64, 1, dtype=torch.bool)
    too_many[0, :25] = True
    mask_static.copy_(too_many.to(D))
    graph.replay()
    with pytest.raises(StreamGraphIndexError):
        torch.accelerator.synchronize()
    graph.reset()

    check = (torch.arange(8, dtype=torch.int32, device=D) << 2).cpu()
    assert check.tolist() == [i << 2 for i in range(8)]
