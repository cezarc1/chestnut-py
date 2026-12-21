# chestnut-py

**Give your Mac a desktop GPU.** Plug an AMD or NVIDIA GPU into an M-series Mac over USB with [a Chestnut](https://comma.ai/shop/chestnut), and use it to directly write and launch your own CUDA or HIP megakernels, drive PyTorch or query the card's telemetry.

You can also have your agent write and compile your own CUDA or HIP megakernels, your own custom inference engine, and launch them directly on the GPU.

## Requirements

- An M-series Mac with a USB 3 / Thunderbolt port
- [A Chestnut](https://comma.ai/shop/chestnut)
- A supported GPU (AMD RDNA3+ or NVIDIA Ampere+). Tested on an AMD Radeon RX 9060 and an NVIDIA RTX 4090. The cards that boot today are AMD `gfx1200` (Radeon RX 9060 / RX 9060 XT) and the NVIDIA RTX 40 series. Other RDNA3+ cards and the RTX 30 and 50 series should be recognized but not tested; pull requests that confirm/add support are welcome.

```python
import torch
import torch.nn as nn

device = torch.accelerator.current_accelerator()  # -> device(type='chestnut')

model = nn.Sequential(nn.Linear(1024, 4096), nn.GELU(), nn.Linear(4096, 1024)).to(device)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
x = torch.randn(64, 1024, device=device)

with torch.autocast("chestnut", dtype=torch.bfloat16):
    loss = model(x).square().mean()

loss.backward()
opt.step()
```

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/stack-dark.svg">
    <img alt="chestnut-py user-space architecture" src="docs/assets/stack-light.svg" width="100%">
  </picture>
</p>

## Benchmarks

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/benchmarks-dark.svg">
    <img alt="Radeon RX 9060 over Chestnut USB 3 benchmarks" src="docs/assets/benchmarks-light.svg" width="100%">
  </picture>
</p>

## Quickstart (pass this to your agent)

Chestnut ships pre-flashed with [`asm2464pd-firmware`](https://github.com/tinygrad/asm2464pd-firmware) (`USB VID:PID 0x3801:0x0001`), which exposes the PCIe root complex directly to macOS user space over `libusb` (`IOUSBHostDevice`) in USB 3 mode. Worth noting that **`TinyGPU.app`, macOS `DriverKit` system extensions, SIP changes, and TinyGrad are not required for this to work.**

1. **Connect hardware:** 

*(DIY stock ASM2464PD boards such as an ADT-UT3G must be flashed once with [`asm2464pd-firmware`](https://github.com/tinygrad/asm2464pd-firmware) to enumerate as `0x3801:0x0001`.)*

2. **Install macOS host tools**:

```bash
xcode-select --install
```

```bash
brew install libusb uv zstd
```

3. **Install AMD's kernel compiler library** (for an AMD card; [published by tinygrad](https://github.com/tinygrad/amdcomgr_dylib/releases/tag/v7.2.0)), then check its hash (it must print `OK`):

```bash
curl -fLo /opt/homebrew/lib/libamd_comgr.dylib https://github.com/tinygrad/amdcomgr_dylib/releases/download/v7.2.0/libamd_comgr.dylib
```

```bash
echo "7712fbe4fcb9fcdea49aeac989876448df975ce0a8ce7c9b15b55c15e7a05935  /opt/homebrew/lib/libamd_comgr.dylib" | shasum -a 256 -c
```

4. **Get the code.** chestnut-py is not on PyPI; you run it from a clone of this repository:

```bash
git clone https://github.com/cezarc1/chestnut-py.git
```

```bash
cd chestnut-py
```

5. **Install the Python environment**:

```bash
uv sync --locked
```

6. **Fetch GPU cold-boot firmware and verify hardware** (AMD card). Nothing else may be using the card. It ends with a list of checks that should all read `ok`:

```bash
uv run chestnut-doctor --fetch-firmware --smoke
```

   **On an NVIDIA card**, do this instead (`--smoke` is for AMD cards and stops with an error on an NVIDIA one). Build the CUDA compiler image once; it needs [Docker](https://www.docker.com/products/docker-desktop/), is about 640 MB, and uses no GPU:

```bash
docker build -t chestnut-nvcc:12.8 docker/nvcc
```

   Then read the card. The first run downloads its firmware (about 64 MB, SHA-256 checked) and takes about 7 s to start it; a table like the one [below](#telemetry-chestnut-smi) means the card works:

```bash
uv run chestnut-smi
```

   Then multiply two matrices on the card and check the result against NumPy (about half a minute, plus one more firmware download the first time; it prints the largest error and exits 0 when every element is within tolerance):

```bash
uv run python scripts/nv_matmul_check.py
```

7. **Train nanoGPT** on Tiny Shakespeare (1.1 MB of text):

```bash
curl -sSfLo /tmp/input.txt https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
```

```bash
uv run python examples/nanogpt/chestnut_nanogpt.py prepare /tmp/input.txt
```

```bash
uv run python examples/nanogpt/chestnut_nanogpt.py train --dtype=bfloat16
```

   On an NVIDIA card, leave `--dtype=bfloat16` off: PyTorch runs in FP32 there.

`chestnut-doctor` is the tool for setup and for troubleshooting, run as `uv run chestnut-doctor <flag>`:

- `--fetch-firmware` downloads and SHA-256-verifies the 8 upstream `linux-firmware` `gfx1200` blobs into `~/.cache/chestnut/firmware/`.
- `--smoke` brings the card up from cold over PCIe and runs an on-device `FP32` + `BF16` check.
- `--telemetry` reports the USB speed, the slot's PCIe link against what it could train at, logged link errors, and the card's power, temperature and clocks, each with a verdict and a remedy. It works while another process is using the card. `torch.chestnut.temperature()`, `power_draw()` and `utilization()` give the same readings in a program ([Troubleshooting](docs/troubleshooting.md#checking-link-quality-power-and-temperature)).
- `--recover` is rarely needed: a crashed (`kill -9`) process self-heals on the next open. `--reset-bridge` and `--uart` are there when the secondary FT230X debug USB-C port is connected.



## Telemetry: `chestnut-smi`

```bash
uv run chestnut-smi
```

```text
+-----------------------------------------------------------------------------------------+
| CHESTNUT-SMI 0.1.0.dev0           Driver Version: 0.1.0.dev0     Dock: 8516b768-CLEAN   |
+-----------------------------------------+------------------------+----------------------+
| GPU  Name                 Persistence-M | Bus-Id          Disp.A | Volatile Uncorr. ECC |
| Fan  Temp   Perf          Pwr:Usage/Cap |           Memory-Usage | GPU-Util  Compute M. |
|                                         |                        |               MIG M. |
|=========================================+========================+======================|
|   0  AMD Radeon RX 9060             N/A |   00000000:04:00.0 N/A |                  N/A |
|  1%   41C    N/A             8W /  132W |       0MiB /   8144MiB |      3%   E. Process |
|                                         |                        |                  N/A |
+-----------------------------------------+------------------------+----------------------+
```

More in [Troubleshooting](docs/troubleshooting.md#watching-a-running-job-chestnut-smi).

## Talk to the GPU directly

The runtime underneath PyTorch is usable on its own. Save this as `telemetry.py` in the repository root:

```python
from chestnut_runtime import MemoryContext

with MemoryContext.open() as gpu:
    print(gpu.read_telemetry().summary())
# USB SuperSpeedPlus 10/20 Gbps | slot Gen3 x2 of Gen3 x4 | GPU 9 W of 132 W, 42 C hotspot, 2% busy, ...
```

Then

```bash
uv run python telemetry.py
```

`MemoryContext.open()` takes the card for itself, so this fails with `DeviceBusyError` while another process is using it; use `chestnut-smi` to look at a running job. See [Architecture](docs/architecture.md) for the layers.

### Write, build and run your own kernel

On an AMD card, a HIP kernel, compiled by AMD's compiler library from quickstart step 3:

```python
import struct

from chestnut_runtime import AmdCustomLaunchSpec, MemoryContext, lint_hip_kernel

SOURCE = """
extern "C" __attribute__((global, amdgpu_flat_work_group_size(256, 256)))
void double_all(__attribute__((address_space(1))) float* x, unsigned int n) {
    unsigned int i = __builtin_amdgcn_workgroup_id_x() * 256u + __builtin_amdgcn_workitem_id_x();
    if (i < n) x[i] *= 2.0f;
}
"""
kernel = lint_hip_kernel(SOURCE, kernel_name="double_all").image

with MemoryContext.open() as gpu:
    x = gpu.allocate(4096)
    gpu.write_va(x, struct.pack("1024f", *range(1024)))
    args = struct.pack("<QI", x, 1024)  # x, then n
    span = ((x, 4096),)  # the bytes it reads and writes
    spec = AmdCustomLaunchSpec(kernel, args, 1024, 256, read_spans=span, write_spans=span)
    gpu.run_amd_custom_kernel(spec)  # 1,024 threads in groups of 256
    out = struct.unpack("1024f", gpu.read_va(x, 4096))
    gpu.free(x)
print(out[:4], out[-1])
# (0.0, 2.0, 4.0, 6.0) 2046.0
```

On an NVIDIA card, a CUDA kernel, compiled by `nvcc` in a Docker image you build once (skip this if you built it in the quickstart):

```bash
docker build -t chestnut-nvcc:12.8 docker/nvcc
```

```python
import struct

from chestnut_runtime.nv_context import NvContext
from chestnut_runtime.nv_kernels import NvKernelSource, NvParam

SOURCE = """
extern "C" __global__ void double_all(float* x, unsigned int n) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] *= 2.0f;
}
"""
kernel = NvKernelSource("double_all", (NvParam.PTR, NvParam.U32), SOURCE)

with NvContext.open() as gpu:
    x = gpu.allocate(4096)
    gpu.write_va(x, struct.pack("1024f", *range(1024)))
    gpu.launch(kernel, [x, 1024], grid=(4, 1, 1), block=(256, 1, 1))
    out = struct.unpack("1024f", gpu.read_va(x, 4096))
print(out[:4], out[-1])
# (0.0, 2.0, 4.0, 6.0) 2046.0
```

## Example: build your own inference engine for a speech-to-text model

[`examples/qwen3_asr`](examples/qwen3_asr/README.md) transcribes audio with Qwen3-ASR-1.7B on seven hand-written kernels. From the repository root, after the quickstart:

1. Download the model:

```bash
uvx --from huggingface_hub hf download Qwen/Qwen3-ASR-1.7B-hf
```

2. Transcribe. Replace `clip.wav` with the path to your own audio file.

```bash
HF_HUB_OFFLINE=1 uv run --no-sync --with 'transformers>=5.13' --with accelerate --with librosa \
    python examples/qwen3_asr/transcribe.py clip.wav
```

## More

- [Installation](docs/installation.md) and [Troubleshooting](docs/troubleshooting.md)
- [Compatibility](docs/compatibility.md): which operators, dtypes and PyTorch versions work
- [Architecture](docs/architecture.md): the layers, from USB to PyTorch

MIT licensed.
