import json
import os
import subprocess
import sys


def _autoload_env() -> dict[str, str]:
    env = os.environ.copy()
    env.pop("TORCH_DEVICE_BACKEND_AUTOLOAD", None)
    env.pop("CHESTNUT_AUTOLOAD", None)
    return env


def test_zero_boilerplate_torch_import_executes_and_exits_cleanly() -> None:
    code = """
import sys
import torch

assert "chestnut_py" in sys.modules
assert torch.chestnut.is_available() is True
assert not torch.chestnut.is_initialized()
assert torch.accelerator.current_accelerator(check_available=True) == torch.device("chestnut")

torch.chestnut.manual_seed_all(1234)
assert torch.chestnut.is_initialized()

gen = torch.Generator(device="cpu").manual_seed(20261203)
inp_cpu = torch.randn(8, 32, generator=gen, dtype=torch.float32, requires_grad=True)
weight_cpu = torch.randn(16, 32, generator=gen, dtype=torch.float32, requires_grad=True)
bias_cpu = torch.randn(16, generator=gen, dtype=torch.float32, requires_grad=True)

inp_dev = inp_cpu.detach().to("chestnut").requires_grad_(True)
weight_dev = weight_cpu.detach().to("chestnut").requires_grad_(True)
bias_dev = bias_cpu.detach().to("chestnut").requires_grad_(True)

out_cpu = torch.nn.functional.linear(inp_cpu, weight_cpu, bias_cpu)
out_cpu.sum().backward()
out_dev = torch.nn.functional.linear(inp_dev, weight_dev, bias_dev)
out_dev.sum().backward()

assert torch.allclose(out_dev.detach().cpu(), out_cpu.detach(), rtol=1e-4, atol=1e-5)
assert inp_dev.grad is not None and inp_cpu.grad is not None
assert weight_dev.grad is not None and weight_cpu.grad is not None
assert bias_dev.grad is not None and bias_cpu.grad is not None
assert torch.allclose(inp_dev.grad.cpu(), inp_cpu.grad, rtol=1e-4, atol=1e-5)
assert torch.allclose(weight_dev.grad.cpu(), weight_cpu.grad, rtol=1e-4, atol=1e-5)
assert torch.allclose(bias_dev.grad.cpu(), bias_cpu.grad, rtol=1e-4, atol=1e-5)

x_cpu = (0.25 * torch.randn(256, 256, generator=gen, dtype=torch.float32)).to(torch.bfloat16)
y_cpu = (0.25 * torch.randn(256, 256, generator=gen, dtype=torch.float32)).to(torch.bfloat16)
x = x_cpu.to("chestnut")
y = y_cpu.to("chestnut")
z = x @ y
assert torch.allclose(z.cpu(), x_cpu @ y_cpu, rtol=1e-2, atol=1e-2)
"""
    result = subprocess.run(  # noqa: S603 - fixed interpreter invocation
        [sys.executable, "-c", code],
        env=_autoload_env(),
        check=False,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert result.returncode == 0, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    assert result.stderr == "", f"unexpected stderr:\n{result.stderr}"


def test_chestnut_doctor_smoke_succeeds_on_hardware() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "chestnut_py", "--smoke", "--json"],
        env=_autoload_env(),
        check=False,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert result.returncode == 0, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    payload = json.loads(result.stdout)
    assert payload["ok"] is True, payload
    assert payload["smoke"]["status"] == "ok", payload
