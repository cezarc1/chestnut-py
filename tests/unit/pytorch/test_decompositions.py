import subprocess
import sys
import textwrap
from pathlib import Path

import torch

from chestnut_py import _compat

_PRELUDE = """
import pytest
import torch

from chestnut_py import _compat, _decompositions, register_device
from tests.fakes.memory_context import FakeMemoryContext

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


def test_operator_without_decomposition_raises_naming_it() -> None:
    _run(
        """
        x = torch.randn(4, 6).to(D)
        with pytest.raises(NotImplementedError, match=r"aten\\._fft_r2c.*no decomposition"):
            torch.fft.rfft(x)
        with pytest.raises(NotImplementedError, match=r"aten\\.polygamma.*no decomposition"):
            torch.special.polygamma(1, x)
        assert context.elementwise_calls == []
        """
    )


def test_self_reentrant_decomposition_raises_with_chain() -> None:
    _run(
        """
        x = torch.rand(3).to(D) + 0.5
        with pytest.raises(NotImplementedError, match=r"re-enters itself \\(aten\\.igamma"):
            torch.igamma(x, x)
        # The guard is per operator and resets after the failure.
        torch.testing.assert_close(torch.exp(x).cpu(), torch.exp(x.cpu()))
        """
    )


def test_decomposition_producing_cpu_tensor_raises() -> None:
    _run(
        """
        original = _compat.decomposition_for

        def leaky(op):
            if op is torch.ops.aten.igamma.out:
                return lambda self, other, *, out: torch.zeros(3)
            return original(op)

        _compat.decomposition_for = leaky
        x = torch.rand(3).to(D) + 0.5
        with pytest.raises(NotImplementedError, match="produced a CPU tensor"):
            torch.igamma(x, x)
        """
    )


def test_native_and_generic_kernels_bypass_the_fallback() -> None:
    _run(
        """
        seen = []
        original = _compat.decomposition_for

        def recording(op):
            seen.append(str(op))
            return original(op)

        _compat.decomposition_for = recording
        x = torch.randn(4).to(D)
        x + x
        torch.exp(x)
        x.sum()
        assert seen == [], seen
        torch.nn.functional.silu(x)
        assert seen == ["aten.silu.out"], seen
        """
    )


def test_compat_resolves_every_decomposition_the_backend_relies_on() -> None:
    aten = torch.ops.aten
    required = (
        aten.silu.default,
        aten.silu_backward.default,
        aten._softmax.default,
        aten._softmax_backward_data.default,
        aten._log_softmax.default,
        aten._log_softmax_backward_data.default,
        aten.nll_loss_forward.default,
        aten.nll_loss_backward.default,
        aten.embedding_dense_backward.default,
        aten.native_layer_norm.default,
        aten.native_layer_norm_backward.default,
        aten.masked_fill.Scalar,
        aten.tril.default,
        aten.addcmul_.default,
        aten.addcdiv_.default,
        aten.lerp_.Scalar,
        aten.gelu.default,
        aten.gelu_backward.default,
    )
    missing = [str(op) for op in required if _compat.decomposition_for(op) is None]
    assert missing == []
    assert _compat.decomposition_for(aten._fft_r2c.default) is None
    assert callable(torch.library.Library.fallback)
