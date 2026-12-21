r"""nanoGPT in PyTorch on the RTX 4090: four AdamW steps on the card against the same steps on CPU.

The body is ``tests/e2e/hardware/test_nanogpt.py``'s ``test_nanogpt_training_steps_match_cpu``
(same model, batch, optimizer and tolerances: rtol 1e-4, atol 1e-5 on the loss, the clipped
gradient norm, every gradient and every tensor of the state after each step), on the context
``chestnut_runtime.open_card_context`` returns, which must be ``NvMemoryContext``. It prints the
loss of each step on both and the wall time of each device step (forward, backward, clipping
and the optimizer step and zeroing; not the reads the comparisons make). ``four_steps`` is the
body alone, on whatever context is registered: ``tests/unit/pytorch/test_nv_device.py`` runs it
on ``NvMemoryContext`` over a stand-in card off the card.

Skipped with no dock, or with any card but the RTX 4090 in it (looked at with nothing written
to an AMD card, ``nv_hardware.rtx_4090_in_the_dock``). Launches queue and go to the card up to
64 a chain (since ``fc3b453``), so a device step takes 0.17 to 0.3 s after the first. After the
close, the card is checked reset. Run alone:

    CHESTNUT_RUN_HARDWARE_TESTS=1 uv run --no-sync pytest -n 0 -m hardware -s \
        tests/e2e/test_nvidia_nanogpt_hardware.py
"""

import importlib.util
import time
import traceback
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar

import pytest
import torch

from chestnut_pci.usb import discover_usb_devices
from chestnut_py import register_device
from chestnut_runtime import open_card_context
from chestnut_runtime.nv_card import NV_PFB_PRI_MMU_WPR2_ADDR_HI
from tests.e2e.nv_hardware import assert_tinygrad_came_from_the_copy, rtx_4090_in_the_dock

if TYPE_CHECKING:
    from types import ModuleType

pytestmark = pytest.mark.hardware

D = "chestnut"
_RTOL = 1e-4  # tests/e2e/hardware/test_nanogpt.py's
_ATOL = 1e-5
_STEPS = 4
_MODEL = Path(__file__).resolve().parents[2] / "examples" / "nanogpt" / "model.py"
_T = TypeVar("_T")


@dataclass(frozen=True, slots=True)
class Step:
    """One training step: its loss on CPU and on the device, and the device's wall time."""

    cpu_loss: float
    device_loss: float
    device_seconds: float


def _nanogpt() -> "ModuleType":
    spec = importlib.util.spec_from_file_location("_vendored_nanogpt_model", _MODEL)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _gpt(module: "ModuleType") -> Any:  # noqa: ANN401 - nanoGPT's GPT
    torch.manual_seed(20261104)
    config = module.GPTConfig(
        block_size=16, vocab_size=65, n_layer=2, n_head=2, n_embd=32, dropout=0.0, bias=True
    )
    return module.GPT(config)


def _close(device: torch.Tensor | None, cpu: torch.Tensor | None) -> None:
    assert device is not None
    assert cpu is not None
    torch.testing.assert_close(device.detach().cpu(), cpu.detach(), rtol=_RTOL, atol=_ATOL)


def _batch(generator: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    tokens = torch.randint(0, 65, (4, 17), generator=generator)
    return tokens[:, :-1].contiguous(), tokens[:, 1:].contiguous()


def four_steps() -> list[Step]:
    """Train nanoGPT four AdamW steps on ``chestnut`` and on CPU, comparing after each part."""
    module = _nanogpt()
    cpu_model = _gpt(module)
    model = deepcopy(cpu_model).to(D)
    assert model.lm_head.weight is model.transformer.wte.weight
    cpu_optimizer = cpu_model.configure_optimizers(0.1, 1e-3, (0.9, 0.99), "cpu")
    optimizer = model.configure_optimizers(0.1, 1e-3, (0.9, 0.99), "cpu")
    assert len(optimizer.param_groups[0]["params"]) == len(cpu_optimizer.param_groups[0]["params"])
    x, y = _batch(torch.Generator().manual_seed(20261104))  # one batch, so loss must fall
    steps: list[Step] = []
    for index in range(_STEPS):
        spent = [0.0]

        def timed(call: Callable[[], _T], spent: list[float] = spent) -> _T:
            began = time.perf_counter()
            result = call()
            spent[0] += time.perf_counter() - began
            return result

        _, cpu_loss = cpu_model(x, y)
        _, loss = timed(lambda: model(x.to(D), y.to(D)))
        _close(loss, cpu_loss)
        cpu_loss.backward()
        timed(loss.backward)
        cpu_norm = torch.nn.utils.clip_grad_norm_(cpu_model.parameters(), 1.0)
        norm = timed(lambda: torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        _close(norm, cpu_norm)
        for device_parameter, cpu_parameter in zip(
            model.parameters(), cpu_model.parameters(), strict=True
        ):
            _close(device_parameter.grad, cpu_parameter.grad)
        cpu_optimizer.step()
        timed(optimizer.step)
        cpu_optimizer.zero_grad(set_to_none=True)
        timed(lambda: optimizer.zero_grad(set_to_none=True))
        for device_tensor, cpu_tensor in zip(
            model.state_dict().values(), cpu_model.state_dict().values(), strict=True
        ):
            _close(device_tensor, cpu_tensor)
        step = Step(cpu_loss.item(), loss.item(), spent[0])
        print(  # noqa: T201 - opted-in runs report raw evidence
            f"step {index}: loss cpu {step.cpu_loss:.6f} device {step.device_loss:.6f}, "
            f"device step {step.device_seconds:.2f} s"
        )
        steps.append(step)
    assert steps[-1].cpu_loss < steps[0].cpu_loss
    return steps


def test_nanogpt_four_adamw_steps_on_the_rtx_4090_match_cpu() -> None:
    if not discover_usb_devices():
        pytest.skip("no Chestnut dock is connected")
    with rtx_4090_in_the_dock():  # skips any other card; an AMD card is not written to
        pass
    from chestnut_runtime.nv_memory_context import NvMemoryContext  # noqa: PLC0415 - TinyGrad

    began = time.perf_counter()
    context = open_card_context()
    print(f"open_card_context: {time.perf_counter() - began:.1f} s")  # noqa: T201
    assert isinstance(context, NvMemoryContext)
    with context:
        register_device(context)
        name = torch.chestnut.get_device_name()  # ty: ignore[missing-attribute]
        print(f"device name: {name}")  # noqa: T201
        assert "NVIDIA GeForce RTX 4090" in name
        # Format a failure as text so its frames do not keep device tensors past the close.
        failure, steps = None, []
        try:
            steps = four_steps()
        except Exception:  # noqa: BLE001 - re-raised below without the frames
            failure = traceback.format_exc()
        if failure is not None:
            raise AssertionError(failure)
        print(f"device steps: {[round(s.device_seconds, 2) for s in steps]} s")  # noqa: T201
        assert_tinygrad_came_from_the_copy()
    with rtx_4090_in_the_dock() as (session, endpoint):
        wpr2 = session.pcie_peek_u32(endpoint.bar(0).base + NV_PFB_PRI_MMU_WPR2_ADDR_HI)
        print(f"after the context's close: WPR2 0x{wpr2:08X}")  # noqa: T201
        assert wpr2 == 0, "the context's close did not reset the card"
