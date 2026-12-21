import subprocess
import sys
import textwrap
from pathlib import Path

_PRELUDE = """
import math

import pytest
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils._python_dispatch import TorchDispatchMode

from chestnut_py import register_device
from chestnut_runtime import AmdElementwiseDType
from tests.fakes.memory_context import FakeMemoryContext

context = FakeMemoryContext()
register_device(context)
D = "chestnut"
BF16 = torch.bfloat16
FP32_OUT = AmdElementwiseDType.FP32
OVERRIDEABLE = torch.ops.aten._scaled_dot_product_fused_attention_overrideable.default
OVERRIDEABLE_BACKWARD = (
    torch.ops.aten._scaled_dot_product_fused_attention_overrideable_backward.default
)
CHOICE = torch.ops.aten._fused_sdp_choice.default


class Record(TorchDispatchMode):
    # Records the top-level ATen calls (the mode is off inside a kernel it forwards to).
    def __init__(self):
        super().__init__()
        self.calls = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.calls.append(func)
        return func(*args, **(kwargs or {}))


def close(device_value, cpu_value):
    assert device_value.device.type == "chestnut"
    assert device_value.dtype == cpu_value.dtype, (device_value.dtype, cpu_value.dtype)
    assert device_value.shape == cpu_value.shape
    torch.testing.assert_close(device_value.cpu(), cpu_value, rtol=1.6e-2, atol=1e-2)


def reference(q, k, v, grad, **kwargs):
    # CPU math SDPA in FP32 on the stored inputs, with outputs and gradients cast back.
    leaves = [t.detach().float().requires_grad_() for t in (q, k, v)]
    mask = kwargs.pop("attn_mask", None)
    if mask is not None and mask.is_floating_point():
        mask = mask.float()
    with sdpa_kernel([SDPBackend.MATH]):
        out = F.scaled_dot_product_attention(*leaves, attn_mask=mask, **kwargs)
    out.backward(grad.float())
    return out.to(q.dtype), [leaf.grad.to(q.dtype) for leaf in leaves]


def launches():
    # Matrix multiplies on any kernel: one batch of 2 to 32 rows runs on the rows kernel.
    return len(context.wmma_calls) + len(context.rows_matmul_calls) + len(context.gemv_calls)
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


def test_bf16_sdpa_uses_overrideable_path() -> None:
    _run(
        """
        g = torch.Generator().manual_seed(0)
        q, k, v = (torch.randn(2, 4, 64, 32, generator=g).to(D).requires_grad_() for _ in "qkv")
        before = len(context.wmma_calls)
        with torch.autocast("chestnut", dtype=BF16), Record() as record:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        assert out.dtype == BF16
        # The choice stub is a direct C++ call, so only the operator it selects is recorded.
        assert OVERRIDEABLE in record.calls, record.calls
        assert not any("bmm" in str(func) for func in record.calls), record.calls
        forward = context.wmma_calls[before:]
        # S = Q @ K^T into FP32, then O = P @ V in BF16.
        assert [(c.dtype, c.out_dtype) for c in forward] == [
            (AmdElementwiseDType.BF16, FP32_OUT),
            (AmdElementwiseDType.BF16, None),
        ]
        assert (forward[0].batch, forward[0].m, forward[0].n, forward[0].k) == (8, 64, 64, 32)

        grad = torch.randn(out.shape, generator=g).to(BF16)
        before = len(context.wmma_calls)
        with Record() as record:
            out.backward(grad.to(D))
        assert OVERRIDEABLE_BACKWARD in record.calls, record.calls
        assert not any("bmm" in str(func) for func in record.calls), record.calls
        # S again, dV, dP (FP32 output), dQ and dK.
        assert [c.out_dtype for c in context.wmma_calls[before:]] == [
            FP32_OUT, None, FP32_OUT, None, None
        ]
        stored = [t.detach().cpu().to(BF16) for t in (q, k, v)]
        expected, grads = reference(*stored, grad, is_causal=True)
        close(out, expected)
        for leaf, expected_grad in zip((q, k, v), grads):
            assert leaf.grad.dtype == torch.float32
            close(leaf.grad.to(BF16), expected_grad)
        """
    )


def test_bf16_sdpa_matches_cpu_reference_forward_and_backward() -> None:
    _run(
        """
        g = torch.Generator().manual_seed(1)

        def randn(*shape, dtype=BF16):
            return torch.randn(*shape, generator=g).to(dtype)

        def check(q, k, v, grad, *, layout="row", **kwargs):
            def place(t):
                # "t" stores (B, L, H, E) and views it as (B, H, L, E), as nanoGPT does.
                if layout == "t":
                    return t.transpose(1, 2).contiguous().to(D).transpose(1, 2)
                return t.to(D)

            leaves = [place(t).requires_grad_() for t in (q, k, v)]
            device_kwargs = dict(kwargs)
            if "attn_mask" in kwargs:
                device_kwargs["attn_mask"] = kwargs["attn_mask"].to(D)
            before = launches()
            out = F.scaled_dot_product_attention(*leaves, **device_kwargs)
            assert launches() - before == 2, "the overrideable forward did not run"
            out.backward(place(grad))
            assert launches() - before == 7, "the overrideable backward did not run"
            expected, grads = reference(q, k, v, grad, **kwargs)
            close(out, expected)
            for leaf, expected_grad in zip(leaves, grads):
                close(leaf.grad, expected_grad)

        B, H, L, S, E = 2, 3, 48, 80, 64
        q, k, v = randn(B, H, L, E), randn(B, H, S, E), randn(B, H, S, E)
        grad = randn(B, H, L, E)
        check(q, k, v, grad)
        check(q, k, v, grad, is_causal=True)  # L < S: top-left aligned, like math
        check(q, k, v, grad, scale=0.1)

        def emulate(q, k, v, grad, scale):
            # The kernels' own rounding points in float64: P and scale * dS rounded to BF16.
            qd, kd, vd, gd = (t.double() for t in (q, k, v, grad))
            p = torch.softmax((qd @ kd.mT).float().double() * scale, -1)
            p_low = p.to(BF16).double()
            o = (p_low @ vd).to(BF16)
            delta = (gd * o.double()).sum(-1, keepdim=True)
            ds = (p * (gd @ vd.mT - delta) * scale).to(BF16).double()
            return o, [(ds @ kd).to(BF16), (ds.mT @ qd).to(BF16), (p_low.mT @ gd).to(BF16)]

        # A sharper softmax (scale 0.3, gradients up to about 5) is where rounding P and dS to
        # BF16 departs most from FP32 math, so check it against that rounding exactly.
        leaves = [t.to(D).requires_grad_() for t in (q, k, v)]
        out = F.scaled_dot_product_attention(*leaves, scale=0.3)
        out.backward(grad.to(D))
        expected, grads = emulate(q, k, v, grad, 0.3)
        for actual, wanted in zip([out, *(leaf.grad for leaf in leaves)], [expected, *grads]):
            torch.testing.assert_close(actual.cpu(), wanted, rtol=1.6e-2, atol=1e-3)
        bool_mask = torch.rand(L, S, generator=g) > 0.3
        check(q, k, v, grad, attn_mask=bool_mask)
        check(q, k, v, grad, attn_mask=randn(B, 1, L, S))  # float mask, broadcast over heads
        # nanoGPT's layout: q, k, v and the gradient are views of (B, T, H, E) storage.
        q, k, v = (randn(B, 64, H, E).transpose(1, 2) for _ in "qkv")
        grad = randn(B, 64, H, E).transpose(1, 2)
        check(q, k, v, grad, layout="t", is_causal=True)
        # A value head size different from the query/key head size, with L < S causal.
        q, k, v = randn(1, 2, 33, 16), randn(1, 2, 40, 16), randn(1, 2, 40, 24)
        check(q, k, v, randn(1, 2, 33, 24), is_causal=True)
        # L > S causal: the last query rows see every key.
        q, k, v = randn(1, 2, 40, 16), randn(1, 2, 24, 16), randn(1, 2, 24, 16)
        check(q, k, v, randn(1, 2, 40, 16), is_causal=True)
        # FP16 takes the same path.
        f16 = torch.float16
        q, k, v = (randn(2, 2, 40, 32, dtype=f16) for _ in "qkv")
        check(q, k, v, randn(2, 2, 40, 32, dtype=f16), is_causal=True)
        # A fully masked row: math's safe softmax gives zeros, and so must the backward.
        mask = torch.ones(16, 16, dtype=torch.bool)
        mask[3] = False
        q, k, v = (randn(1, 1, 16, 32) for _ in "qkv")
        grad = randn(1, 1, 16, 32)
        check(q, k, v, grad, attn_mask=mask)
        out = F.scaled_dot_product_attention(*(t.to(D) for t in (q, k, v)), attn_mask=mask.to(D))
        assert torch.equal(out.cpu()[0, 0, 3], torch.zeros(32, dtype=BF16))
        """
    )


def test_fp32_sdpa_keeps_math_path() -> None:
    _run(
        """
        g = torch.Generator().manual_seed(2)
        q, k, v = (torch.randn(2, 2, 24, 16, generator=g) for _ in "qkv")
        assert CHOICE(q.to(D), k.to(D), v.to(D)) == int(SDPBackend.MATH)
        leaves = [t.to(D).requires_grad_() for t in (q, k, v)]
        before = launches()
        with Record() as record:
            out = F.scaled_dot_product_attention(*leaves, is_causal=True)
        assert OVERRIDEABLE not in record.calls
        assert any("bmm" in str(func) for func in record.calls)
        grad = torch.randn(out.shape, generator=g)
        out.backward(grad.to(D))
        assert launches() == before
        cpu = [t.clone().requires_grad_() for t in (q, k, v)]
        with sdpa_kernel([SDPBackend.MATH]):
            expected = F.scaled_dot_product_attention(*cpu, is_causal=True)
        expected.backward(grad)
        torch.testing.assert_close(out.cpu(), expected, rtol=1e-4, atol=1e-5)
        for leaf, ref in zip(leaves, cpu):
            torch.testing.assert_close(leaf.grad.cpu(), ref.grad, rtol=1e-4, atol=1e-5)
        """
    )


def test_sdpa_with_dropout_uses_overrideable_and_matches_mask_reference() -> None:
    _run(
        """
        g = torch.Generator().manual_seed(11)
        B, H, L, S, E = 2, 3, 32, 32, 32
        q_cpu = torch.randn(B, H, L, E, generator=g).to(BF16)
        k_cpu = torch.randn(B, H, S, E, generator=g).to(BF16)
        v_cpu = torch.randn(B, H, S, E, generator=g).to(BF16)
        grad_cpu = torch.randn(B, H, L, E, generator=g).to(BF16)

        torch.chestnut.manual_seed_all(12345)
        state = torch.chestnut.get_rng_state()
        seed, offset = [int(x) for x in state.view(torch.int64).tolist()]
        mask64 = 0xFFFFFFFFFFFFFFFF
        base = ((seed & mask64) + (offset & mask64)) & mask64
        # Recompute the exact SplitMix64 dropout mask on host.
        n = B * H * L * S
        p = 0.25
        scale = 1.0 / (1.0 - p)
        mask_vals = []
        for i in range(n):
            z = (base + i) & mask64
            z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask64
            z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask64
            z = (z ^ (z >> 31)) & mask64
            mask_vals.append(1.0 if ((z >> 40) * (2.0**-24)) > p else 0.0)
        drop_mask = torch.tensor(mask_vals, dtype=torch.float64).view(B, H, L, S)

        leaves = [t.to(D).requires_grad_() for t in (q_cpu, k_cpu, v_cpu)]
        before = launches()
        with Record() as record:
            out = F.scaled_dot_product_attention(*leaves, dropout_p=p, is_causal=True)
        assert OVERRIDEABLE in record.calls
        assert launches() - before == 2
        out.backward(grad_cpu.to(D))
        assert launches() - before == 7

        # Exact FP64 reference with the same dropout mask and BF16 rounding points.
        qd, kd, vd, gd = (t.double() for t in (q_cpu, k_cpu, v_cpu, grad_cpu))
        causal = torch.triu(torch.full((L, S), -math.inf, dtype=torch.float64), diagonal=1)
        attn_scale = 1.0 / math.sqrt(E)
        probs = torch.softmax(qd @ kd.mT * attn_scale + causal, dim=-1)
        p_drop = (probs * drop_mask * scale).to(BF16).double()
        o_ref = (p_drop @ vd).to(BF16)
        dv_ref = (p_drop.mT @ gd).to(BF16)
        dp_ref = (gd @ vd.mT) * drop_mask * scale
        delta_ref = (gd * o_ref.double()).sum(-1, keepdim=True)
        ds_ref = (probs * (dp_ref - delta_ref) * attn_scale).to(BF16).double()
        dq_ref = (ds_ref @ kd).to(BF16)
        dk_ref = (ds_ref.mT @ qd).to(BF16)

        close(out, o_ref)
        close(leaves[0].grad, dq_ref)
        close(leaves[1].grad, dk_ref)
        close(leaves[2].grad, dv_ref)

        # Determinism: same seed reproduces bit-identical output and gradients.
        torch.chestnut.manual_seed_all(12345)
        leaves2 = [t.to(D).requires_grad_() for t in (q_cpu, k_cpu, v_cpu)]
        out2 = F.scaled_dot_product_attention(*leaves2, dropout_p=p, is_causal=True)
        out2.backward(grad_cpu.to(D))
        assert torch.equal(out.cpu(), out2.cpu())
        for l1, l2 in zip(leaves, leaves2):
            assert torch.equal(l1.grad.cpu(), l2.grad.cpu())

        # dropout_p == 1.0 produces exact zeros for output and gradients.
        leaves3 = [t.to(D).requires_grad_() for t in (q_cpu, k_cpu, v_cpu)]
        out3 = F.scaled_dot_product_attention(*leaves3, dropout_p=1.0, is_causal=True)
        out3.backward(grad_cpu.to(D))
        assert torch.equal(out3.cpu(), torch.zeros_like(q_cpu))
        for leaf in leaves3:
            assert torch.equal(leaf.grad.cpu(), torch.zeros_like(leaf.cpu()))
        """
    )


def test_sdpa_with_gqa_or_unsupported_forms_falls_back_to_math() -> None:
    _run(
        """
        g = torch.Generator().manual_seed(3)
        MATH = int(SDPBackend.MATH)
        q, k, v = (torch.randn(2, 4, 16, 8, generator=g).to(BF16).to(D) for _ in "qkv")
        assert CHOICE(q, k, v) == int(SDPBackend.OVERRIDEABLE)
        assert CHOICE(q.half(), k.half(), v.half()) == int(SDPBackend.OVERRIDEABLE)
        assert CHOICE(q, k, v, dropout_p=0.2) == int(SDPBackend.OVERRIDEABLE)
        assert CHOICE(q, k, v, dropout_p=1.0) == int(SDPBackend.OVERRIDEABLE)
        assert CHOICE(q, k[:, :2], v[:, :2], enable_gqa=True) == MATH
        assert CHOICE(q, k, v, enable_gqa=True) == MATH
        assert CHOICE(q.float(), k.float(), v.float()) == MATH
        assert CHOICE(q, k.float(), v) == MATH
        assert CHOICE(q[0], k[0], v[0]) == MATH  # 3-D
        assert CHOICE(q[:, :, :0], k, v) == MATH  # empty
        assert CHOICE(q, k[:1], v[:1]) == MATH  # broadcast batch keeps math's semantics
        float_mask = torch.zeros(16, 16, dtype=BF16, device=D)
        assert CHOICE(q, k, v, attn_mask=float_mask) == int(SDPBackend.OVERRIDEABLE)
        assert CHOICE(q, k, v, attn_mask=float_mask > 0) == int(SDPBackend.OVERRIDEABLE)
        assert CHOICE(q, k, v, attn_mask=float_mask.float()) == MATH
        assert CHOICE(q, k, v, attn_mask=float_mask, is_causal=True) == MATH
        assert CHOICE(q, k, v, attn_mask=float_mask.clone().requires_grad_()) == MATH
        with sdpa_kernel([SDPBackend.MATH]):
            assert CHOICE(q, k, v) == MATH  # the backend switch is honored
        with sdpa_kernel([SDPBackend.OVERRIDEABLE]):
            assert CHOICE(q, k, v) == int(SDPBackend.OVERRIDEABLE)
            assert CHOICE(q, k, v, dropout_p=0.2) == int(SDPBackend.OVERRIDEABLE)
            # Math disabled and the case not covered: raise like CPU, never run math anyway.
            fp32 = [t.float() for t in (q, k, v)]
            for run in (
                lambda: CHOICE(*fp32),
                lambda: F.scaled_dot_product_attention(*fp32),
                lambda: F.scaled_dot_product_attention(q, k, v, enable_gqa=True),
                lambda: F.scaled_dot_product_attention(*(t.cpu() for t in fp32)),  # CPU agrees
            ):
                with pytest.raises(RuntimeError, match="No viable backend"):
                    run()

        # A mask together with is_causal raises the same error as math.
        with pytest.raises(RuntimeError, match="attn_mask"):
            F.scaled_dot_product_attention(q, k, v, attn_mask=float_mask, is_causal=True)

        # Called directly, the kernels reject a mask with is_causal as math does.
        with pytest.raises(RuntimeError, match="Explicit attn_mask should not be set"):
            OVERRIDEABLE(q, k, v, float_mask, is_causal=True)

        # A gradient for attn_bias is not implemented, so asking the kernel for it raises.
        out, lse, *rest = OVERRIDEABLE(q, k, v, float_mask)
        assert lse.dtype == torch.float32 and lse.shape == (2, 4, 16)
        grad_out = torch.ones_like(out)
        with pytest.raises(NotImplementedError, match="attn_bias"):
            OVERRIDEABLE_BACKWARD(
                grad_out, q, k, v, float_mask, [True, True, True, True], out, lse,
                rest[0], rest[1], rest[2], rest[3], 0.0, False, rest[4], rest[5],
            )
        grads = OVERRIDEABLE_BACKWARD(
            grad_out, q, k, v, float_mask, [True, True, True, False], out, lse,
            rest[0], rest[1], rest[2], rest[3], 0.0, False, rest[4], rest[5],
        )
        assert [t.shape for t in grads[:3]] == [q.shape, k.shape, v.shape]
        with pytest.raises(RuntimeError, match="dropout probability"):
            OVERRIDEABLE(q, k, v, dropout_p=1.5)
        """
    )
