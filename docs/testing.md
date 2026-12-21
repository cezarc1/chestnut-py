# Testing

## Host tests

Install the pinned development environment, then run all host unit, backend-contract, and fake-end-to-end tests with:

```bash
uv sync --locked
uv run pytest -n auto -m 'not hardware'
```

For a deliberately modified PyTorch environment, such as a compatibility check, preserve that environment with:

```bash
uv run --no-sync pytest -n auto -m 'not hardware'
```

Host tests (`tests/unit/pci`, `tests/unit/runtime`, `tests/unit/pytorch`, `tests/unit/properties`, and `tests/test_packaging.py`) must not require a Chestnut device. `tests/unit/pci` covers zero-dependency `chestnut_pci` lazy export boundaries, dynamic Type 1 PCI bridge enumeration, multi-entry ReBAR sizing, and hardware-ordered cold-boot rollback. Fakes can validate dispatch, lifecycle, and failure handling, but their success is not evidence of hardware correctness. Keep host CI separate from device correctness and performance validation.

`tests/fakes/generic_reference.py` is a host model of the generic kernel family. It validates each dispatch with the runtime's own validator, then evaluates the kernel's per-element semantics in double precision. `tests/fakes/memory_context.py` combines it with Python versions of the FP32 fast paths, so `tests/unit/pytorch/test_generic_ops.py` can exercise native and Python dispatch, broadcasting, promotion, and decompositions against CPU, up to a tiny transformer's AdamW steps. When a kernel's semantics change, update the reference model in the same change and confirm the matching hardware tests on the device.

## Property and state-machine tests

`tests/unit/properties` uses Hypothesis for encoding, allocation, surgical byte-granular `BarMemory` read-modify-write (`tests/unit/properties/test_pci_bar_memory.py`), page-table, and persistent-queue invariants. The `dev` profile runs 100 examples, `ci` runs 500 with derandomization, and `hardware` runs a bounded 20-example replay with no deadline or database. Select a profile with `HYPOTHESIS_PROFILE`:

```bash
uv sync --locked
uv run --no-sync pytest tests/unit/properties -q
HYPOTHESIS_PROFILE=ci uv run --no-sync pytest tests/unit/properties -q
```

These are host-only tests. The `hardware` profile name describes a bounded replay budget, not a device test or proof of GPU correctness. Hardware-only discoveries are replayed explicitly under `tests/e2e/hardware` with the serial opt-in command below.

As backends are added, put reusable behavior checks in backend-neutral contract suites and parameterize them over backend fixtures. AMD and NVIDIA implementations should satisfy the same public contract without copying vendor-specific test suites.

The NVIDIA boot's computation (`tests/unit/runtime/test_nv_*.py`) is tested on synthetic firmware files and ROMs. `test_nv_boot_trace.py` also compares it with a recorded boot of the real card when `CHESTNUT_NV_BOOT_TRACE` names the recording and the firmware is cached, and skips otherwise; the recording stays off the repository (see the NVIDIA notes, kept locally). `test_nv_boot_replay.py` runs the native boot against that recording and requires every recorded write in order; `test_nv_boot.py` runs the boot's stages, refusals, deadline and retry (a dock layout that reads back changed included), and the reset's deadline for a card that never answers again and its refusal of a card with no bridge above it, against a model card (`tests/fakes/nv_card.py`), which checks orchestration only. `tests/e2e/test_nvidia_boot_hardware.py` is the on-device check (`CHESTNUT_RUN_HARDWARE_TESTS=1 uv run --no-sync pytest -n 0 -m hardware -s tests/e2e/test_nvidia_boot_hardware.py`; skipped unless the dock holds the NVIDIA card). The telemetry on top of the boot is tested against a fake firmware handle (`test_nv_telemetry.py`), the card holder against the model card (`test_nv_telemetry_card.py`), and `chestnut-smi`'s NVIDIA path against a fake holder (`test_smi_nvidia.py`, plus three reviewed tables in `golden/chestnut_smi_nvidia_*.txt`); `tests/e2e/test_nvidia_telemetry_hardware.py` is its on-device check (three samples a second apart, sane ranges, stamps advancing, the card after its reset; run alone like the boot's, skipped unless the dock holds an RTX 4090).

NVIDIA compute (`nv_tinygrad`, `nv_tg_*`, `nv_compute`, `nv_launch`, `nv_queue`, `nv_kernels`, `nv_transfer`, `nv_context`, `nv_memory_context`, `nv_kernel_calls`, `nv_elementwise_calls`, `nv_coverage_calls`, `nv_memory_pool`, `nv_unsupported`) is tested at three levels; the NVIDIA notes, kept locally lists each test.

- **Default suite, nothing needed.** `test_nv_tinygrad.py` (the copy against its manifest, the keep-list against the closure, and, with a TinyGrad checkout at the pinned commit, the vendoring script reproducing it byte for byte; none of TinyGrad's compiler loaded by the NVIDIA modules; a foreign `tinygrad` refused; no NVIDIA compute module or `tinygrad` loaded by importing `chestnut_runtime`, `chestnut_py` or by `chestnut-smi --help`), `test_nv_tg_card.py`, `test_nv_kernels.py`, most of `test_nv_memory_context.py` (against a recorder of `NvContext`'s calls), and the first part of `test_nv_context.py`, a small stand-in (recorders over a byte array, the real lock and `release_dock`) that checks which path each span takes, every refusal before anything is sent, and every way out of `close`; `test_nv_context_exit.py` (the close at interpreter exit), `test_nv_queue.py`, most of `test_nv_family_calls.py` and `test_nv_coverage_calls.py` (each kernel family's bytes, grid, block and refusals, against the recorder), `test_nv_amd_kernels.py` (AMD kernel text behind the compatibility header) and `tests/unit/pytorch/test_nv_device.py` (PyTorch on `NvMemoryContext` over stand-in cards, in child processes).
- **The trace variable.** `CHESTNUT_NV_BOOT_TRACE` names a recorded boot of the real card (a `.jsonl.gz` kept off the repository: it holds firmware bytes and card replies). With it, and TinyGrad's 570.190 firmware in its download cache, `test_nv_tg_boot_replay.py` checks TinyGrad's boot write for write, and `test_nv_compute.py`, `test_nv_transfer.py` and the ends of `test_nv_context.py`, `test_nv_memory_context.py`, `test_nv_family_calls.py` and `test_nv_coverage_calls.py` run the real modules on the stand-in card (`tests/fakes/nv_card_model.py`, which plays the dock's rules and the firmware, not the card). Without it they skip:

  ```bash
  CHESTNUT_NV_BOOT_TRACE=/path/to/boot.jsonl.gz uv run pytest -n 0 tests/unit/runtime/test_nv_context.py
  ```

- **Docker-gated.** `test_nv_kernels.py::test_fill_affine_compiles_for_real_to_a_cuda_elf` compiles a kernel with `nvcc` and skips unless Docker and the compiler image (`docker build -t chestnut-nvcc:12.8 docker/nvcc`) are present; the launch tests on the stand-in skip unless `fill_affine` is compiled or cached. The six gates never need Docker.

On the card, each alone and serially: the kernels a test uses must be compiled or cached first (without Docker and the compiler image the test fails, it does not skip), and each test is skipped when no dock is connected or the dock holds a card other than the RTX 4090: `tests/e2e/test_nvidia_tg_boot_hardware.py` (TinyGrad's boot, a temperature, the reset), `test_nvidia_compute_hardware.py` (L1 `fill_affine` on three boots, L2 `gemm_f32_plain`, L3 `gemm_f16_wmma`, every element against NumPy), `test_nvidia_transfer_hardware.py` (64 MiB each way; 1 GiB is marked `slow`: select it with `-m 'hardware and slow'`) and `test_nvidia_context_hardware.py` (`NvContext` end to end, then the dock opened again and the card's protected region checked clear); for PyTorch's context `test_nvidia_amd_kernels_hardware.py`, `test_nvidia_memory_context_hardware.py`, `test_nvidia_queue_hardware.py`, `test_nvidia_nanogpt_hardware.py`, `test_nvidia_sample_hardware.py`, `test_nvidia_exit_hardware.py`, `test_nvidia_elementwise_spec_hardware.py` and `test_nvidia_coverage_hardware.py` (the last two compare through `tests/e2e/nv_comparisons.py`); and `test_nvidia_boot_hardware.py` and `test_nvidia_telemetry_hardware.py` for the native boot and telemetry. They share `tests/e2e/nv_hardware.py`'s `rtx_4090_in_the_dock`, which takes the lock and resets the card on the way out; it stays separate from `NvContext` because the boot and compute tests drive the modules beneath it and check the card after the reset. `scripts/nv_matmul_check.py` is the end-to-end check of a real multiply (`uv run --no-sync python scripts/nv_matmul_check.py`; it fails rather than skips without the card). The context test, for example:

```bash
CHESTNUT_RUN_HARDWARE_TESTS=1 uv run --no-sync pytest -n 0 -m hardware -s tests/e2e/test_nvidia_context_hardware.py
```

PyTorch training on the RTX 4090 is checked on the card by `test_nvidia_nanogpt_hardware.py` (four steps against CPU) and, by hand, by `examples/nanogpt`'s `train` at the laptop size for 2,000 steps, its log compared with the same command's under `train-cpu`: on 2026-12-20, commit `94df18a`, validation loss 1.8857 on both, every evaluation identical to the four decimals printed and every logged training loss within 0.0001 (the NVIDIA notes, kept locally, `artifacts/v0.2/nanogpt-laptop-fp32-{rtx4090,cpu}-2000.log`). Not run on the card: BF16 or FP16 and graph capture (refused by name), dropout other than 0.0, the full-size model, any model other than nanoGPT, and the NVIDIA hardware test files on `94df18a` itself. Nothing on this branch was run on the AMD card, which was not in the dock: the shared files it changed are unverified there.

## Numerical correctness

On-device numerical tests use deterministic seeded local inputs and compare each operation with a CPU reference. Specify generators, dtypes, and devices explicitly; do not change global RNG, default dtype, or default device state.

Choose absolute and relative tolerances for the operation, dtype, accumulation behavior, and input range. Do not use one suite-wide tolerance. Cover relevant shapes, strides, views, mutation, edge cases, and gradients, and explain any comparison that needs special handling for non-finite values.

## Hardware tests

Tests under `tests/e2e/hardware` receive the `hardware` marker automatically during collection. Mark any other test that needs a Chestnut eGPU with `@pytest.mark.hardware`. Hardware tests are skipped unless explicitly enabled, and no placeholder hardware tests are used to simulate coverage.

After confirming exclusive device access and the required firmware and DriverKit setup, run the hardware suite serially:

```bash
CHESTNUT_RUN_HARDWARE_TESTS=1 uv run --no-sync pytest -n 0 -m hardware
```

Opting in with any nonzero xdist worker count, including `-n auto`, fails with an instruction to rerun using `-n 0`. Once opted in, missing or unusable hardware must fail the affected test rather than skip it or fall back to a fake. Record the backend, device, firmware, PyTorch version, and test command with hardware results.

Not run on a card: the README's AMD kernel script ("Write, build and run your own kernel") has been compiled by AMD's compiler library and its launch spec validated without a card (`tests/unit/test_readme_examples.py`), and has not been run on the AMD card, which was not in the dock on 2026-12-20.

`PrivateUse1` registration is process-global and cannot be treated as an isolated fixture. Future tests that exercise conflicting registration or teardown states must run in subprocesses with explicit serial coordination rather than monkeypatching shared interpreter state.

Sensor readings differ between rigs and between minutes, so `tests/e2e/hardware/test_telemetry.py` asserts invariants rather than values: a link stays within its own capability, load reads above idle by a margin a quarter of the measured gap or less, consecutive readings differ, and units are checked by type and range. A test that pinned this desk's wattage would fail on a healthy rig and prove nothing on this one. The same file prints the measured cost of a read; it does not assert it.

`tests/e2e/hardware/test_smi.py` checks reading a device another process owns, with real child processes: a free device is read directly and the installed `chestnut-smi` prints 91-column lines; a child job is read through itself while idle, answers "capturing a graph" without spoiling the capture, and prints the same SHA-256 of its result after 3,000 replays whether or not it was being read in the middle of them; a child killed with `SIGKILL` leaves an answer file that the next read does not believe; and five jobs start cleanly while the device is read in a tight loop. The `nvidia-smi` layout itself is checked on the host: `tests/unit/runtime/golden/nvidia_smi_580_default.txt` is a real capture, and `tests/unit/runtime/test_smi.py` compares our frame against it line by line and our full output against the `chestnut_smi_*.txt` files beside it.

The speech-to-text path (the one-row and few-row weight kernels, the replayed prefill and the batched decode) has its own tests. On the host: `tests/unit/runtime/test_amd_gemv.py` (the GEMV kernel's contract, arguments and lint), `tests/unit/runtime/test_amd_rows_matmul.py` (the few-row kernel's contract and each refusal with its limit, kernargs, one group per 16 weight rows, strict lint of the kernel and of a kernel built on its block, and the fake context's rows matmul against a pure-Python reference), `tests/unit/pytorch/test_wmma_routing.py` (which multiplies take GEMV, and which the 2-to-32-row kernel), `tests/unit/pytorch/test_qwen3_reference.py` (the reference decoder's steps against its own full-sequence logits), `test_qwen3_reference_audio.py` (the capturable audio encoder: the real model's token and window counts, windowed attention equal to full attention with a block-diagonal mask, and the key mask hiding only the keys past a shorter clip's), `test_qwen3_prefill.py` (the prompt layout of a clip shorter than its bucket, the eager fixed-shape prefill writing the reference cache, a shorter clip caching its true prompt, a failed capture reset, and a graph running the forward once under capture), `test_qwen3_kernels.py` and `test_qwen3_engine.py` (launch specs, refusals and the captured step on a fake context; with a host model of a step: streams begun, idled and placed one at a time, per-stream budgets refused before any replay, streams ending at their own steps, one state read per read interval and one of the tokens, a stream replayed past its budget refused until begun again, a smaller second batch), `test_qwen3_transcribe.py` (`transcribe.py`'s arguments and timing line, batches of `--streams` clips in length order with the unused streams idled and a batch straddling two buckets, a prompt that leaves no cache slot, the word-error-rate normalisation and per-batch totals, and the word-error-rate benchmark loading the example once and not the decode-step benchmark), `test_decoder_step_benchmark.py` (`benchmarks/decoder_step.py`'s arguments: `--check` is refused with `--engine fused`, `--streams` above 1 needs it, and the `--steps` help says what each engine times) and `test_qwen3_asr_mac_benchmark.py` (`benchmarks/qwen3_asr_mac.py`'s arguments, batches in length order, each row's tokens cut at its first end token, the record's totals, no host name or home path in it, and no outside package imported on load). On the device: `test_gemv.py` (bitwise against CPU on edge shapes, rounding, replay, GPU time at decoder shapes), `test_gemv_routing.py`, `test_rows_matmul.py` (the few-row kernel bitwise against CPU on edge shapes and on rows that start off a 16-byte boundary, rounding to nearest even, FP32 accumulation on random values, the exported block reading nothing past k, an overlapping output refused, capture and replay, and GPU time at the decoder's shapes at 16 and 32 rows), `test_rows_matmul_routing.py` (2 to 32 rows on the rows kernel, other layouts on WMMA, a captured routed `F.linear` replayed, one-head attention's score products), `test_qwen3_kernels.py` (each fused kernel against the reference per stream for 1 to 32 streams, bitwise on integer inputs, streams at different positions and a swap of two streams, done streams among live ones writing nothing, a step replayed once every stream is done writing only the done word and the steps after it nothing, a step of 17 streams equal bit for bit to each stream stepped alone, `finish` setting a stream's flag on an end token, GPU time at 1, 16 and 32 streams), `test_qwen3_engine.py` (20 steps against the reference decoder on a small configuration, its multiplies' operands rounded to BF16 where the kernels round them, read batching, the device stopping at an end token placed at several points of a read batch, 4 streams with prompts of different lengths giving exactly the tokens and cache slots of 4 one-stream decodes, streams ending at four different steps, a smaller second batch leaving the idle streams untouched, and refusals), `test_qwen3_prefill.py` (the replayed audio encoder against eager and CPU BF16, the captured prefill then decode against the eager prefill then decode, the first replay of a fresh graph equal to the eager prefill, one graph following its features, a second bucket resetting the first, shorter clips replayed as eager, and a capture leaving the streams already placed intact while two streams decode as each alone) and `test_decoder_step.py` (the replayed reference step against eager and CPU BF16). The real model is not a dependency, so no test loads it: `examples/qwen3_asr/check_reference.py` checks the prefill against it on the CPU, and the benchmarks measure it:

```bash
# The decode step with random weights (device-exclusive); --trace adds GPU time
uv run --no-sync python benchmarks/decoder_step.py --engine fused --streams 16 --prompt 200 \
    --steps 32 --trace --output step.json
# The 73 clips on the card (device-exclusive), then on the Mac's own GPU (never opens the dock)
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 uv run --no-sync --with 'transformers>=5.13' \
    --with accelerate --with 'datasets<4' --with soundfile --with librosa --with jiwer \
    python benchmarks/qwen3_asr_wer.py --streams 16 --output wer.json
CHESTNUT_AUTOLOAD=0 TORCH_DEVICE_BACKEND_AUTOLOAD=0 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
    uv run --no-sync --with 'transformers>=5.13' --with accelerate --with 'datasets<4' \
    --with soundfile --with librosa --with jiwer \
    python benchmarks/qwen3_asr_mac.py --batch 16 --output mac.json
```

## Submission-stream gates

`StreamOptions` has one switch per submission mechanism, and `DEFAULT_STREAM_OPTIONS` enables only mechanisms that passed their on-device gate:
- `tests/e2e/hardware/test_stream_visibility.py`: host-to-GPU visibility without a host flush, dependent GPU chains without host waits, and a host flush while the GPU is busy.
- `tests/e2e/hardware/test_stream_batching.py`: batched results match single launches, dependent chains inside command buffers, image recycling mid-batch, GPU timestamps, and verify mode over a training step.
- `tests/e2e/hardware/test_sdma_bulk_transfer.py`: `16 KiB` threshold boundary and unaligned-offset sweep, PyTorch `storage_offset` slices across all dtypes, `0x51000000 | k` sentinel-collision payloads, `96 MiB` `uint8` XDATA fence and `1 MiB` `SDMA0` ring wraparound, 4-way `PIO <-> SDMA0 <-> Compute` coherency, and warm two-context reopen with clean `PDB2[163]` teardown (`artifacts/v0.2/sdma-stream-gate-full.log`).

Each switch is overridable for a run, for example:

```bash
CHESTNUT_STREAM_SYNCHRONOUS=1 CHESTNUT_RUN_HARDWARE_TESTS=1 uv run --no-sync pytest -n 0 -m hardware
```

Other variables include `CHESTNUT_STREAM_BATCH_DISPATCHES=1`, `CHESTNUT_STREAM_SDMA_TRANSFERS=0`, and `CHESTNUT_STREAM_VERIFY=1`. A new fast path stays off in `DEFAULT_STREAM_OPTIONS` until the full serial suite passes with it enabled; record the artifact next to the default. `benchmarks/transformer_step.py` checks every step against CPU and prints launches, USB transfers, flushes, and sync waits by reason (`--trace` writes a Chrome/Perfetto timeline), and `benchmarks/checkpoint_transfer.py` measures multi-tensor LLM checkpoint load/extract throughput and cold/warm COMGR compilation.

## CI and integration

Host CI runs lint, formatting, type checks, host tests, package checks, and builds (`uv build --all-packages --clear`) without hardware access, then validates fresh-install wheel/sdist isolation in clean `env -i` virtual environments via `tests/packaging/fresh_wheel_smoke.py` (full 3-package PyTorch stack + native C++20 extension compile and fake-context copy round trip) and `tests/packaging/zero_pytorch_wheel_smoke.py` (`--no-index` standalone `chestnut_pci` + `chestnut_runtime` install asserting zero `torch`, `torchvision`, `ninja`, `tinygrad`, or `chestnut_py` distributions). On-device numerical and end-to-end runs remain separate, explicit validation steps; passing host CI does not establish device correctness or performance.

After integrating parallel work, run the complete project checks:

```bash
uv run ruff check .
uv run ruff format --check .
uv run ty check --error all --error-on-warning
uv run pytest -n auto -m 'not hardware'
uv build
uv build --all-packages --clear
```
