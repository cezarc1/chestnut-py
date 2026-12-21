import pytest
import torch

from chestnut_py import register_device
from chestnut_runtime import MemoryContext


def test_core_eager_conv2d_stride_padding_matches_cpu() -> None:
    generator = torch.Generator().manual_seed(20261030)
    source = torch.randn(2, 3, 8, 7, generator=generator)
    weight = 0.1 * torch.randn(4, 3, 3, 3, generator=generator)
    with MemoryContext.open() as context:
        register_device(context)
        device_source = source.to("chestnut")
        device_weight = weight.to("chestnut")
        for stride, padding in ((1, 0), (2, 1)):
            result = torch.nn.functional.conv2d(
                device_source, device_weight, stride=stride, padding=padding
            )
            expected = torch.nn.functional.conv2d(source, weight, stride=stride, padding=padding)
            torch.testing.assert_close(result.cpu(), expected, rtol=1e-5, atol=1e-6)
            del result

        bias_cpu = torch.tensor([0.25, -0.5, 1.0, 0.75], dtype=torch.float32)
        bias = bias_cpu.to("chestnut")
        biased = torch.nn.functional.conv2d(device_source, device_weight, bias=bias, padding=1)
        expected_biased = torch.nn.functional.conv2d(source, weight, bias=bias_cpu, padding=1)
        torch.testing.assert_close(biased.cpu(), expected_biased, rtol=1e-5, atol=1e-5)

        dilated = torch.nn.functional.conv2d(device_source, device_weight, padding=2, dilation=2)
        expected_dilated = torch.nn.functional.conv2d(source, weight, padding=2, dilation=2)
        torch.testing.assert_close(dilated.cpu(), expected_dilated, rtol=1e-5, atol=1e-5)

        grp_src = torch.randn(2, 4, 8, 7, generator=generator)
        grp_w = 0.1 * torch.randn(4, 2, 3, 3, generator=generator)
        grp_out = torch.nn.functional.conv2d(
            grp_src.to("chestnut"), grp_w.to("chestnut"), padding=1, groups=2
        )
        torch.testing.assert_close(
            grp_out.cpu(),
            torch.nn.functional.conv2d(grp_src, grp_w, padding=1, groups=2),
            rtol=1e-5,
            atol=1e-5,
        )

        with pytest.raises(RuntimeError, match="transposed"):
            torch.nn.functional.conv_transpose2d(device_source, device_weight.transpose(0, 1))
        del bias, biased, dilated, grp_out, device_source, device_weight
