from dataclasses import replace

import pytest
import torch

from chestnut_py import register_device
from chestnut_runtime import DEFAULT_STREAM_OPTIONS, MemoryContext

_ROUNDED_ROW_SUM = 2112.0


def test_core_eager_fp16_add_mul_relu_matches_cpu() -> None:
    source_a = torch.tensor([[1.0, -2.0], [3.5, 4.0]], dtype=torch.float16)
    source_b = torch.tensor([[5.0, 6.0], [-7.0, 0.5]], dtype=torch.float16)
    with MemoryContext.open() as context:
        register_device(context)
        device_a = source_a.to("chestnut")
        device_b = source_b.to("chestnut")
        result = torch.add(device_a, device_b)
        assert result.dtype is torch.float16
        torch.testing.assert_close(result.cpu(), source_a + source_b, rtol=0, atol=0)
        del result

        result = torch.mul(device_a, device_b)
        torch.testing.assert_close(result.cpu(), source_a * source_b, rtol=0, atol=0)
        del result

        result = torch.relu(device_a)
        torch.testing.assert_close(result.cpu(), torch.relu(source_a), rtol=0, atol=0)
        original_va = device_a.data_ptr()
        returned = device_a.add_(device_b)
        assert returned is device_a
        assert device_a.data_ptr() == original_va
        torch.testing.assert_close(device_a.cpu(), source_a + source_b, rtol=0, atol=0)
        returned = device_b.relu_()
        assert returned is device_b
        torch.testing.assert_close(device_b.cpu(), torch.relu(source_b), rtol=0, atol=0)
        torch.testing.assert_close(torch.sum(device_a).cpu(), torch.sum(source_a + source_b))
        del returned, result, device_a, device_b


def test_fp16_mm_runs_on_the_wmma_kernel_with_fp32_accumulation() -> None:
    left = torch.ones(64, 64, dtype=torch.float16)
    left[:, 0] = 2048.0
    right = torch.ones(64, 64, dtype=torch.float16)
    expected = (left.float() @ right.float()).to(torch.float16)
    assert bool((expected == _ROUNDED_ROW_SUM).all())  # FP16 accumulation would give 2048
    with MemoryContext.open(stream_options=replace(DEFAULT_STREAM_OPTIONS, trace=True)) as context:
        register_device(context)
        device_left = left.to("chestnut")
        device_right = right.to("chestnut")
        context.synchronize()
        trace = context.stream_trace()
        before = 0 if trace is None else len(trace.records())
        product = torch.mm(device_left, device_right)
        context.synchronize()
        trace = context.stream_trace()
        assert trace is not None
        launched = [record.kernel for record in trace.records()[before:]]
        assert launched.count("WMMA_MATMUL") == 1, launched
        assert product.dtype is torch.float16
        torch.testing.assert_close(product.cpu(), expected, rtol=0, atol=0)
        with pytest.raises(RuntimeError, match="same dtype"):
            torch.mm(device_left, right.float().to("chestnut"))
        context.synchronize()
        assert len(trace.records()) == before + len(launched)
        del product, device_left, device_right
