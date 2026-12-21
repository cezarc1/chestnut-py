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
BF16 = torch.bfloat16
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


def test_autocast_casts_matmuls_and_keeps_fp32_ops() -> None:
    _run(
        """
        assert torch.chestnut.get_amp_supported_dtype() == [torch.bfloat16, torch.float16]
        g = torch.Generator().manual_seed(0)
        a = torch.randn(4, 8, generator=g).to(D)
        b = torch.randn(8, 4, generator=g).to(D)
        assert (a @ b).dtype == torch.float32

        seen = []

        class Answer(torch.utils._python_dispatch.TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                if func is torch.ops.aten.mm.default:
                    seen.append((args[0].dtype, args[1].dtype))
                    return torch.zeros(args[0].shape[0], args[1].shape[1], dtype=args[0].dtype)
                return func(*args, **(kwargs or {}))

        with torch.autocast("chestnut", dtype=torch.bfloat16):
            with Answer():
                assert (a @ b).dtype == BF16
            assert seen == [(BF16, BF16)], seen
            x = torch.randn(4, 8, generator=g).to(D).to(BF16)
            weight = torch.ones(8).to(D)
            assert F.layer_norm(x, (8,), weight, None).dtype == torch.float32
            logits = torch.randn(4, 8, generator=g).to(D).to(BF16)
            target = torch.tensor([0, 1, 2, 3]).to(D)
            assert F.cross_entropy(logits, target).dtype == torch.float32
            assert (a + b.t()).dtype == torch.float32
            assert torch.softmax(x, -1).dtype == torch.float32
        assert (a @ b).dtype == torch.float32
        with torch.autocast("chestnut", dtype=torch.float16), Answer():
            assert (a @ b).dtype == torch.float16
        # Like CUDA, autocast refuses binary_cross_entropy and points at the logits variant.
        with torch.autocast("chestnut", dtype=BF16):
            probs = torch.rand(4, generator=g).to(D)
            with pytest.raises(RuntimeError, match="unsafe to autocast"):
                F.binary_cross_entropy(probs, probs)
        """
    )


# cuDNN entry points exist only in PyTorch's CUDA build; chestnut has no cuDNN, and its
# convolutions autocast through aten::convolution and the conv ops in the shared lists.
CUDA_ONLY = ("aten::cudnn_convolution", "aten::cudnn_convolution_transpose")


def test_autocast_op_set_matches_cuda() -> None:
    _run(
        f"""
        from chestnut_py import _compat

        cuda, chestnut = set(), set()
        for name in _compat.dispatch_op_names():
            dump = _compat.dispatch_dump(name)
            if "AutocastCUDA" in dump:
                cuda.add(name)
            if "AutocastPrivateUse1" in dump:
                chestnut.add(name)
        assert chestnut, "no AutocastPrivateUse1 kernels registered"
        assert chestnut - cuda == set(), sorted(chestnut - cuda)
        assert sorted(cuda - chestnut) == sorted({CUDA_ONLY!r}), sorted(cuda - chestnut)
        """
    )
