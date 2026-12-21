import importlib.util
import traceback
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

from chestnut_py import register_device
from chestnut_runtime import MemoryContext

if TYPE_CHECKING:
    from collections.abc import Callable
    from types import ModuleType

_REFERENCE_FILE = Path(__file__).resolve().parents[3] / "examples/qwen3_asr/reference.py"
_SEED = 20261218
_STEPS = 20


def _load_reference() -> "ModuleType":
    spec = importlib.util.spec_from_file_location("_qwen3_reference", _REFERENCE_FILE)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


reference = _load_reference()
SMALL = reference.DecoderConfig(
    layers=2,
    hidden=64,
    intermediate=128,
    heads=4,
    kv_heads=2,
    head_dim=16,
    vocab=97,
    slots=32,
)


def _on_device(body: "Callable[[MemoryContext], None]") -> None:
    with MemoryContext.open() as context:
        register_device(context)
        failure = None
        # Format failures as text so traceback frames do not retain device tensors across close().
        try:
            body(context)
        except Exception:  # noqa: BLE001 - re-raised below without the frames
            failure = traceback.format_exc()
        if failure is not None:
            raise AssertionError(failure)


def _decoder(device: str, dtype: torch.dtype = torch.bfloat16) -> Any:  # noqa: ANN401 - the reference module is loaded by path
    decoder = reference.ReferenceDecoder(SMALL).to(dtype).to(device)
    reference.randomize_(decoder, _SEED)
    return decoder.requires_grad_(requires_grad=False)


def test_replayed_step_matches_eager_step_and_cpu_bf16() -> None:
    def body(context: MemoryContext) -> None:
        del context
        prompt = torch.tensor([5, 17, 2, 88, 40])
        with torch.inference_mode():
            first_logits: dict[torch.dtype, torch.Tensor] = {}
            for dtype in (torch.float32, torch.bfloat16):
                cpu = _decoder("cpu", dtype)
                cpu_state = cpu.new_state()
                cpu.load_prompt(cpu_state, prompt)
                first_logits[dtype] = cpu.step(cpu_state).float()
            exact, cpu_first = first_logits[torch.float32], first_logits[torch.bfloat16]

            decoder = _decoder("chestnut")
            state = decoder.new_state()
            decoder.load_prompt(state, prompt)
            eager = [decoder.step(state).cpu() for _ in range(_STEPS)]
            eager_outputs, eager_token = state.outputs.cpu(), state.token.cpu()

            graph = torch.accelerator.Graph()
            with graph:
                static_logits = decoder.step(state)
            decoder.load_prompt(state, prompt)
            replayed = []
            for _ in range(_STEPS):
                graph.replay()
                replayed.append(static_logits.cpu())
            replay_outputs, replay_token = state.outputs.cpu(), state.token.cpu()
            graph.reset()
            del decoder, state, static_logits

        # BF16 keeps 8 significant bits and rounds every intermediate, so CPU BF16 is itself
        # some distance from the FP32 logits. If the device's BF16 is no further than that
        # from FP32, the two BF16 runs are within twice that distance of each other.
        cpu_error = (cpu_first - exact).abs().max().item()
        difference = (eager[0].float() - cpu_first).abs().max().item()
        print(  # noqa: T201 - the measurement is this test's output
            f"first-step logits: device vs CPU BF16 max |diff| {difference:.4f}, "
            f"CPU BF16 vs FP32 {cpu_error:.4f}"
        )
        torch.testing.assert_close(eager[0].float(), cpu_first, rtol=0, atol=2 * cpu_error)
        assert torch.equal(replay_outputs, eager_outputs)
        assert torch.equal(replay_token, eager_token)
        assert int(eager_outputs[_STEPS:].abs().sum()) == 0
        for index, (got, want) in enumerate(zip(replayed, eager, strict=True)):
            assert torch.equal(got, want), f"step {index}: replayed logits differ from eager"

    _on_device(body)
