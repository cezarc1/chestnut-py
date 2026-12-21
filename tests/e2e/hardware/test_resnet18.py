from copy import deepcopy
from pathlib import Path

import torch
from PIL import Image
from torchvision.models import ResNet18_Weights, resnet18

from chestnut_py import register_device
from chestnut_runtime import MemoryContext

_SAMOYED_CLASS = 258


def test_resnet18_repeated_inference_matches_cpu() -> None:
    generator = torch.Generator().manual_seed(20261030)
    cpu_model = resnet18(weights=None).eval()
    inputs = torch.randn(1, 3, 64, 64, generator=generator)
    with MemoryContext.open() as context:
        register_device(context)
        device_model = deepcopy(cpu_model).to("chestnut").eval()
        device_inputs = inputs.to("chestnut")
        with torch.no_grad():
            expected = cpu_model(inputs)
            for _ in range(2):
                result = device_model(device_inputs)
                torch.testing.assert_close(result.cpu(), expected, rtol=2e-4, atol=2e-5)
                del result
        del device_model, device_inputs


def test_resnet18_pretrained_samoyed_prediction_matches_cpu() -> None:
    weights = ResNet18_Weights.IMAGENET1K_V1
    cpu_model = resnet18(weights=weights).eval()
    with Image.open(Path(__file__).parents[1] / "data" / "dog.jpg") as image:
        inputs = weights.transforms()(image.convert("RGB")).unsqueeze(0).contiguous()
    with MemoryContext.open() as context:
        register_device(context)
        device_model = deepcopy(cpu_model).to("chestnut").eval()
        device_inputs = inputs.to("chestnut")
        with torch.no_grad():
            expected = cpu_model(inputs)
            assert expected.argmax(1).item() == _SAMOYED_CLASS
            for _ in range(2):
                result = device_model(device_inputs)
                actual = result.cpu()
                torch.testing.assert_close(actual, expected, rtol=2e-4, atol=2e-5)
                assert actual.argmax(1).item() == _SAMOYED_CLASS
                del result, actual
        del device_model, device_inputs
