# Installation

## Requirements

The current development snapshot targets this configuration (an NVIDIA card needs less of it and one thing more: see [NVIDIA cards](#nvidia-cards)):

- Apple Silicon macOS with an AMD `gfx1200` GPU (Radeon RX 9060 / RX 9060 XT) connected via [Chestnut](https://comma.ai/shop/chestnut) (connect 12V ATX/PCIe power to both card and dock, and plug a USB-C cable rated for 10 Gbps or better into Chestnut's primary USB-C data port rather than the secondary FT230X debug UART port).
- **Bridge firmware vs. `TinyGPU.app`:** Official Chestnut boards ship pre-flashed with [`tinygrad/asm2464pd-firmware`](https://github.com/tinygrad/asm2464pd-firmware) (`USB VID:PID 0x3801:0x0001`), which macOS enumerates directly on `IOUSBHostDevice` for user-space `libusb` access. **`TinyGPU.app` (`org.tinygrad.tinygpu.driver2.dext` `PCIDriverKit` extension, which serves stock PCIe-tunneled Thunderbolt enclosures over `tinygpu.sock`), SIP changes, and a TinyGrad installation are not required.** (If using a DIY stock ASM2464PD adapter such as an ADT-UT3G instead of a pre-flashed Chestnut, flash `asm2464pd-firmware` once externally; this package never flashes bridge firmware.)
- **AMD GPU cold-boot firmware (`~/.cache/chestnut/firmware/`):** Run `chestnut-doctor --fetch-firmware` once to download and SHA-256-verify the 8 upstream `linux-firmware` `gfx1200` blobs (`PSP`, `SMU`, `RLC`, `IMU`, `SDMA0`, `GC/MEC`); `MemoryContext.open()` performs standalone GPU cold-start initialization on its own after a dock power cycle.
- Python 3.11, 3.12, or 3.13 and [uv](https://docs.astral.sh/uv/). Python 3.14 and newer are not currently supported.
- A C++20 toolchain (required by `chestnut-py`; not needed for standalone `chestnut-pci` + `chestnut-runtime`). On macOS, install Xcode Command Line Tools with `xcode-select --install`; the compiler must be available as `c++` on `PATH`, or set `CXX` to its executable. The native loader raises an explicit error if no compiler is available.
- libusb (`brew install libusb`).
- AMD COMGR: on macOS the single `libamd_comgr.dylib` that the [README quickstart](../README.md#quickstart-pass-this-to-your-agent) downloads, plus Homebrew's `zstd`; on Linux, COMGR and matching gfx1200 device libraries (optional in `chestnut-runtime` only if launching pre-compiled `.hsaco` / `AmdKernelImage` binaries without runtime HIP compilation). The loader checks standard Homebrew locations and `$ROCM_PATH/lib/libamd_comgr.dylib`; set `ROCM_PATH` to the prefix of a nonstandard installation.
- Ninja for the lazily compiled PyTorch C++ extension (`chestnut-py` only). The `chestnut-py` wheel installs the Python `ninja` package automatically. The loader prepends the active Python environment's scripts directory to the build subprocess `PATH`, so the environment does not need to be activated and its `bin` directory does not already need to be on `PATH`.
- PyTorch 2.15.x (`torch>=2.15,<2.16`, `chestnut-py` only). Torch 2.16 and newer are not currently supported. The primary development version is 2.15.0.

TinyGrad is not a package dependency and is not imported by the runtime. A TinyGrad checkout or `PYTHONPATH` is not needed.

## NVIDIA cards

Tested on one card, a GeForce RTX 4090. Cards are let in by family (Ampere, the RTX 30 series, or later), but only the RTX 40 series boots today; an RTX 30 or 50 card stops at the boot with a message that says what is missing ([Troubleshooting](troubleshooting.md)).

- **The same dock, cable, Python, uv, libusb and C++ toolchain as above.** The AMD firmware (`chestnut-doctor --fetch-firmware`) is not used, and `chestnut-doctor --smoke` is an AMD check: on an NVIDIA card it stops with an error that says how the card is opened. AMD's compiler library is not loaded for an NVIDIA card's kernels; a setup without it installed has not been tried.
- **Docker, to compile kernels.** CUDA kernels are compiled by `nvcc` 12.8 in an image built once from the repository's root (Ubuntu 22.04 and NVIDIA's `cuda-nvcc-12-8`, about 640 MB; the container uses no GPU):

  ```bash
  docker build -t chestnut-nvcc:12.8 docker/nvcc
  ```

  Each compiled kernel is cached under `~/.cache/chestnut/kernels/nv/`; a cached kernel loads without Docker.
- **Firmware, downloaded on first use.** Three files of NVIDIA's 570.190 firmware (about 64 MB) come from [tinygrad's release](https://github.com/tinygrad/open-gpu-kernel-modules/releases/tag/firmware-570.190) and are checked against SHA-256 hashes in `nv_firmware.py`. `chestnut-smi` keeps its copy in `~/.cache/chestnut/firmware/`; compute keeps a second one in `~/Library/Caches/tinygrad/downloads/fw/`.
- **A bundled copy of TinyGrad's NVIDIA driver.** NVIDIA compute runs on it; it ships inside `chestnut-runtime` ([notices](../THIRD_PARTY_NOTICES.md)), so there is nothing to install.
- **FP32 in PyTorch.** `torch.device("chestnut")` opens the card in about 23 s (the firmware boot, then compute set-up). `bfloat16` autocast is an AMD path; which operators run is in [Compatibility](compatibility.md).
- **The card is reset when a program ends.** Every open boots the card and every close resets it, so one process at a time uses the dock.

To check a new setup, run `uv run chestnut-smi` (the table means the firmware started), then `uv run python scripts/nv_matmul_check.py` (a matrix product on the card, checked against NumPy).

## Install from a source checkout

Build all three workspace wheels (`chestnut-pci`, `chestnut-runtime`, and `chestnut-py`) into `dist/` (`uv build` builds only the root `chestnut-py` distribution):

```bash
cd /path/to/chestnut-py
~/.local/bin/uv sync --locked
~/.local/bin/uv build --all-packages --clear
```

Install the full 3-wheel PyTorch stack (`chestnut_pci` + `chestnut_runtime` + `chestnut_py`) into a fresh environment:

```bash
~/.local/bin/uv venv --python 3.11 .venv-install
~/.local/bin/uv pip install --python .venv-install/bin/python 'torch==2.15.0'
~/.local/bin/uv pip install --python .venv-install/bin/python \
  --find-links dist \
  dist/chestnut_pci-*.whl \
  dist/chestnut_runtime-*.whl \
  dist/chestnut_py-*.whl
```

For bespoke single-model inference engines that target `chestnut_runtime` directly without PyTorch, install only the standalone zero-PyTorch `chestnut_pci` + `chestnut_runtime` wheels (`--no-index --find-links dist`; zero `torch` or `ninja` packages required):

```bash
~/.local/bin/uv venv --python 3.11 .venv-runtime
~/.local/bin/uv pip install --python .venv-runtime/bin/python \
  --no-index --find-links dist \
  dist/chestnut_pci-*.whl \
  dist/chestnut_runtime-*.whl
```

Keep the torch version pinned while reinstalling a wheel so the dependency resolver does not upgrade it implicitly. CI checks fresh-wheel native compilation, fake-context registration, and a copy round trip on Python 3.11–3.13 with these matched host-framework pairs:

- Torch 2.15.0 with torchvision 0.29.2 (no torchvision release targets 2.15 yet).

These are host-side compatibility checks, not hardware validation on every combination. The [compatibility matrix](compatibility.md) describes operator limitations and the environments actually validated.

Check prerequisites and passive registration without opening the GPU:

```bash
/path/to/chestnut-py/.venv-install/bin/chestnut-doctor

cd /tmp
/path/to/chestnut-py/.venv-install/bin/python -c \
  'import torch; print(torch.__version__); print(torch._C._get_privateuse1_backend_name()); print(torch.chestnut.is_initialized())'
```

`import torch` autoloads `chestnut` via PyTorch's `torch.backends` entry point, printing `chestnut` and `False` without importing `chestnut_runtime` or `chestnut_pci`, compiling the C++ extension, or acquiring USB hardware (pass `CHESTNUT_AUTOLOAD=0` or `TORCH_DEVICE_BACKEND_AUTOLOAD=0` to opt out). If `~/.cache/chestnut/firmware/` has not been populated yet for standalone cold-start bring-up, download and verify the pinned gfx1200 firmware blobs with:

```bash
/path/to/chestnut-py/.venv-install/bin/chestnut-doctor --fetch-firmware
```

To verify end-to-end extension loading, exclusive GPU open, compute, and clean teardown on the connected card (add `--json` for machine-readable output; in a standalone zero-PyTorch `.venv-runtime` environment, the same `chestnut-doctor` command runs in standalone `chestnut-runtime` mode, and also supports `--recover`, `--reset-bridge`, and `--uart`):

```bash
/path/to/chestnut-py/.venv-install/bin/chestnut-doctor --smoke
```

## Run on the Chestnut

Close other GPU runtimes first so the process has exclusive device ownership. Standard PyTorch scripts need only `import torch`; the first `"chestnut"` operation lazily opens the GPU context (`CHESTNUT_TIMEOUT=60.0`s, `CHESTNUT_HIGH_PERFORMANCE=1`) and process exit automatically reclaims live module-global tensors and closes the session:

```python
import torch

device = torch.accelerator.current_accelerator()
torch.chestnut.manual_seed_all(42)
x = torch.randn(4, 4, device=device)
y = torch.randn(4, 4, device=device)
result = (x @ y).cpu()
```

For deterministic mid-process teardown, benchmarks, or custom `StreamOptions`, manage `MemoryContext` explicitly:

```python
import torch
from chestnut_py import register_device
from chestnut_runtime import MemoryContext

with MemoryContext.open() as context:
    register_device(context)
    torch.chestnut.manual_seed_all(42)
    x = torch.randn(4, 4, device="chestnut", dtype=torch.float32)
    y = torch.randn(4, 4, device="chestnut", dtype=torch.float32)
    result = (x @ y).cpu()
```

Release all device tensors before closing an explicit context. The [compatibility matrix](compatibility.md) lists supported operators, dtypes, transfers, events, and explicit failure behavior.

The native extension is compiled from the packaged C++ source on first use, using the active Python and PyTorch versions. PyTorch keys its cache by Python version, and Chestnut names the extension after the torch version, so upgrading torch builds a fresh extension instead of loading one built for another ABI. After the initial Ninja build writes a SHA-256 source and ABI stamp next to the compiled `.so`, warm startups verify the stamp and load the `.so` directly via `importlib` without spawning Ninja or the C++ compiler. Set `TORCH_EXTENSIONS_DIR` only to move the C++ extension cache. Compiled AMD GPU HIP kernels (`.hsaco` and `.isa`) are likewise cached atomically on disk under `~/.cache/chestnut/kernels/v1/` (override with `CHESTNUT_KERNEL_CACHE_DIR` or disable with `CHESTNUT_KERNEL_CACHE=0`).

## Validation

Host checks do not require a GPU:

```bash
~/.local/bin/uv run --no-sync pytest -n auto -m 'not hardware' -q
```

Hardware tests require exclusive access and must be serial:

```bash
CHESTNUT_RUN_HARDWARE_TESTS=1 ~/.local/bin/uv run --no-sync pytest -n 0 -m hardware -q
```

Some hardware initialization tests validate or download `linux-firmware` `gfx1200` images with pinned SHA-256 hashes (`chestnut-doctor --fetch-firmware` populates `~/.cache/chestnut/firmware/` ahead of time for standalone cold-boot). See [troubleshooting](troubleshooting.md) if initialization fails.
