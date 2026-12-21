# nanoGPT on Chestnut

Run records named `artifacts/...` below were kept on the development machine; the `artifacts/` folder is not part of this repository.

Karpathy's [nanoGPT](https://github.com/karpathy/nanoGPT) character-level Shakespeare model,
trained on the Chestnut eGPU with his training script, changed on one line.

`model.py`, `configurator.py` and `config/train_shakespeare_char.py` are vendored
byte-for-byte from nanoGPT commit `3adf61e` (MIT, see `LICENSE`), apart from a two-line
attribution header. `train.py` is the same file with that header and one changed line:
line 111 now reads `device_type = 'cuda' if 'cuda' in device else 'chestnut' if 'chestnut' in
device else 'cpu'`, so `--dtype=bfloat16` runs under `torch.amp.autocast("chestnut")` (upstream
only autocasts CUDA). `tests/unit/test_vendored_nanogpt.py` checks the file against nanoGPT's
sha256 with those two lines restored. `chestnut_nanogpt.py` is ours: it prepares the dataset,
opens the device, and runs `train.py` with `--device=chestnut --compile=False --dtype=float32`
(a later `--dtype=bfloat16` overrides it). With `--dtype=float32`, train.py still enters
`autocast("chestnut", dtype=float32)`, which PyTorch warns about and disables.

## Run it

Download Tiny Shakespeare (1.1 MB) and write the character dataset:

```bash
curl -sSfLo /tmp/input.txt https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
```

```bash
uv run python examples/nanogpt/chestnut_nanogpt.py prepare /tmp/input.txt
```

Train with the small config from nanoGPT's README for laptops (4 layers, 128 wide, context 64,
batch 12, 2,000 steps, no dropout):

```bash
uv run python examples/nanogpt/chestnut_nanogpt.py train --eval_iters=20 --log_interval=1 --block_size=64 --batch_size=12 --n_layer=4 --n_head=4 --n_embd=128 --max_iters=2000 --lr_decay_iters=2000 --dropout=0.0
```

Train the same config under BF16 autocast (BF16 matmuls and attention on the device, FP32
weights, optimizer and loss), and run the CPU reference it should track, which wraps `train.py`
in `torch.autocast("cpu", dtype=torch.bfloat16)` because upstream only autocasts CUDA:

```bash
uv run python examples/nanogpt/chestnut_nanogpt.py train --dtype=bfloat16 --eval_iters=20 --log_interval=1 --block_size=64 --batch_size=12 --n_layer=4 --n_head=4 --n_embd=128 --max_iters=2000 --lr_decay_iters=2000 --dropout=0.0
```

```bash
uv run python examples/nanogpt/chestnut_nanogpt.py train-cpu --dtype=bfloat16 --out_dir=out-cpu-bf16 --eval_iters=20 --log_interval=1 --block_size=64 --batch_size=12 --n_layer=4 --n_head=4 --n_embd=128 --max_iters=2000 --lr_decay_iters=2000 --dropout=0.0
```

`benchmarks/nanogpt_step.py --dtype bfloat16` times one such step and checks each loss
against CPU BF16 autocast at rtol 2e-2 (achieved: at most 8.6e-4 absolute, laptop; 5.9e-4, full size, whose 6 recorded steps are all the CPU BF16 reference, at about 130 s per step, allows).

Then sample from the checkpoint in `out-shakespeare-char/`:

```bash
uv run python examples/nanogpt/chestnut_nanogpt.py sample --max_new_tokens=500
```

On an NVIDIA GeForce RTX 4090 `sample` runs too: from the 2,000-step laptop checkpoint trained on
that card, `--max_new_tokens=300` printed 300 characters in 53 s, about 24 s of it opening the
card (2026-12-20).

Any `train.py` option can be appended as `--key=value`. The full `train_shakespeare_char.py`
config (6 layers, 384 wide, context 256) also runs; an FP32 step takes about 23 s, against about
1 s on CPU, and a BF16 step takes 1.3 s eager or 0.77 s replayed; see below.

## What runs on the device

Everything in a training step: embeddings, LayerNorm, causal attention through
`scaled_dot_product_attention`, GELU, dropout, cross-entropy, backward, gradient clipping,
and AdamW in nanoGPT's two parameter groups, with the embedding and LM head tied. Generation
uses `topk` and `multinomial` on the device. Checkpoints are written with `torch.save`.

Three backend changes made this work without editing nanoGPT:

- `model.to("chestnut")` now keeps tied weights tied (swap-on-conversion, see
  `docs/compatibility.md`); before, the LM head and embedding trained as two tensors.
- `torch.save` of chestnut tensors (`aten::set_.source_Storage`).
- `topk` (through the device sort: one bitonic launch up to 512 wide, merge passes above) and
  `multinomial` (Gumbel-max on the device RNG; one draw is an argmax).

## Results (gfx1200 over USB, PyTorch 2.15.0)

| Run | Result |
| --- | --- |
| 2,000 steps, laptop config above, on chestnut | validation loss 1.8857 |
| Same run on CPU (same seed, batches and initialization) | validation loss 1.8857 |
| Largest gap between any step's logged loss (4 decimals), chestnut vs CPU | 0.0001, one unit in the last digit |
| Eager step on chestnut / on CPU | 0.84 s / 22 ms |
| Same step replayed with `torch.accelerator.Graph` (`benchmarks/nanogpt_step.py --graph`) | 33.1 ms median |
| 2,000 steps, laptop config, BF16 autocast, on chestnut | validation loss 1.8860 |
| Same run on CPU under BF16 autocast | validation loss 1.8866 |
| BF16 laptop step, eager / replayed | 781.3 ms / 28.60 ms median |
| 5,000 steps, full config (dropout 0.2), BF16 autocast, on chestnut | validation loss 1.7003 (best 1.4626 at step 1750) |
| Same run on the Mac's GPU under MPS BF16 autocast | validation loss 1.6994 (best 1.4654 at step 1750) |
| Full-config `train.py` step, chestnut / MPS | 2,336 ms / 824 ms median; 4.3 h / 1.6 h wall time |
| Same `train.py` run on chestnut, repeated later (`artifacts/v0.2/nanogpt-shakespeare-full-bf16-chestnut.log`) | 787 ms median; validation loss 1.6915 |
| Full-config benchmark step replayed, dropout 0, latest record (`artifacts/v0.2/nanogpt-full-bf16-completion-backoff-on.json`) | 385 ms median |

The FP32 step was re-measured after the BF16 work at 841.5 ms eager and 32.55 ms replayed
(`nanogpt-laptop-fp32-final-{eager,graph}.json`), unchanged within noise. The FP32 rows are the FP32 run; the BF16 rows are `--dtype=bfloat16`. BF16 runs are compared
against CPU BF16 autocast (the FP32 run is not their reference), and they differ from it by
0.0006 in final validation loss, inside the 0.05 gate. Every BF16 benchmark step's loss is
within rtol 2e-2 of CPU BF16 autocast; the largest absolute difference is 0.00080 (eager) and
0.00086 (graph) over the laptop run's 22 steps, and 0.00059 (eager) and 0.00058 (graph) at the
full size. Full-size agreement covers only the benchmark's 6 recorded steps, because the CPU
BF16 reference takes about 130 s per step.

The full-config run uses `train-mps` as its reference instead, because the CPU BF16 run would
take more than a week on the test Mac; MPS BF16 rounds differently from CPU, so this is a
second-backend check, not a CPU match. Both runs start from the same initialization (step-0
validation loss 4.2823 on both), every one of the 21 evaluations is within 0.012 (largest gap 0.0118, at step 3750), and the final
validation losses differ by 0.0009, inside the 0.05 gate. Validation loss bottoms out at step
1750 and then rises as the model overfits, in both runs; that is the config, not the device.
The chestnut step is about 3x the 774 ms replayed step because `train.py` runs eager (dropout
and the per-step learning rate refuse capture) and attention with dropout takes the FP32 math
path. The MPS run overlapped the chestnut run, so the chestnut eager median was split by when
each iteration line was logged relative to the MPS run's first and last iteration lines (before
the first, during, after the last; iteration 0 and the evaluation iterations, 21 lines over 10 s
in all, are excluded): 2,293 ms (n=10) before, 2,294 ms (n=174) during and 2,351 ms (n=296) after. The overlap
did not slow the run. The post-overlap phase was about 2.5% slower than the other two, for a
reason that has not been established.

Logs: `artifacts/v0.1/nanogpt-shakespeare-{chestnut,cpu}.log` and
`nanogpt-shakespeare-bf16-{chestnut,cpu}.log`, the full-config runs in
`nanogpt-shakespeare-full-bf16-{chestnut,mps}.log` (with `.timestamps.log` copies), a sample in `nanogpt-shakespeare-sample.txt`,
benchmarks in `nanogpt-step-{eager,graph}.json` and `nanogpt-laptop-bf16-{eager,graph}.json`.

### Which operations run in BF16

Under `autocast("chestnut", dtype=torch.bfloat16)` the weights, gradients, optimizer state
and loss stay FP32. Autocast follows CUDA's policy lists (`docs/compatibility.md`).

- **BF16:** every `nn.Linear` (`linear`, `mm`, `addmm`) and their backward matmuls, on the WMMA
  kernel with FP32 accumulation and one rounding to BF16. With `dropout=0` the attention call
  takes the overrideable backend: `Q @ K^T`, `P @ V` and the backward matmuls run on WMMA,
  while masking, the row maximum, log-sum-exp and softmax are FP32 and `P` and `dS` are rounded
  once to BF16. Elementwise ops fed BF16 activations (GELU, dropout, the output of the
  linears) run on BF16 tensors.
- **FP32:** the embeddings, LayerNorm, the final softmax and cross-entropy (`log_softmax`,
  `nll_loss`), the residual additions (FP32 plus BF16 promotes to FP32), gradient clipping and
  AdamW.
- **Attention with dropout above 0** (`train.py`'s default 0.2 at the full config) does not use
  the overrideable backend. It takes PyTorch's math path, which upcasts BF16 to FP32 and runs
  the generic FP32 dot product. The benchmarks above use dropout 0.

## Results on an NVIDIA GeForce RTX 4090 (FP32, 2026-12-20)

On the RTX 4090 kernels are compiled by `nvcc` in Docker; build its image once first:
`docker build -t chestnut-nvcc:12.8 docker/nvcc`.

The laptop `train` command above on the card, and the same command with `train-cpu` on the
Mac's CPU (same seed; FP32, eager):

| Run | Result |
| --- | --- |
| 2,000 steps, laptop config above, on the RTX 4090 | validation loss 1.8857 |
| Same run on CPU | validation loss 1.8857 |
| The nine evaluations' train and validation losses, RTX 4090 vs CPU | identical to the 4 decimals printed |
| Largest gap between any step's logged loss, RTX 4090 vs CPU | 0.0001, one unit in the last digit |
| Step on the RTX 4090 / on CPU (median) | 236.4 ms / 18.0 ms |
| Wall time on the RTX 4090, opening the card (about 24 s) and nine evaluations included | 9 min 1 s |

The card is about 13 times slower than the CPU here. A step is about 1,474 kernel
launches sent over USB, and this model is far too small to pay for those round trips. Only FP32
eager with `--dropout=0.0` was run: `--dtype=bfloat16` and graph capture raise on the card, and
the full config was not run there. Logs: `artifacts/v0.2/nanogpt-laptop-fp32-{rtx4090,cpu}-2000.log`.

### Timing against the AMD card and the Mac itself

The same laptop command, FP32 eager, same seed, run on 2026-12-20 on commit `6b849d0` three
times one after another on one M1 Pro MacBook: `train` on the RTX 4090, `train-cpu`, and
`train-mps` (the Mac's GPU, FP32, no autocast). The v0.1 rows are the tracked logs of the same
command, computed the same way. Median step over the 1,992 iterations that are neither iteration 0
nor an evaluation; run total the sum of every iteration's logged time (wall time, for today's runs,
also counts interpreter start, opening the card and checkpoints):

| Run | Median step | Run total | Validation loss at 2,000 |
| --- | --- | --- | --- |
| RTX 4090 over USB | 236.67 ms | 511.2 s (wall 539 s) | 1.8857 |
| M1 Pro CPU | 18.08 ms | 62.7 s (wall 67 s) | 1.8857 |
| M1 Pro GPU (MPS) | 13.72 ms | 31.2 s (wall 37 s) | 1.8857 |
| AMD RX 9060 over USB, v0.1 record | 858.22 ms | 1,867.1 s | 1.8857 |
| M1 Pro CPU, v0.1 record | 21.42 ms | 45.7 s | 1.8857 |

The RTX 4090's step is 3.6 times faster than the AMD card's v0.1 record; the Mac's CPU is 13.1
times and MPS 17.2 times faster than the RTX 4090 (the launch cost above). The AMD row predates that
path's later speed-ups, and the AMD card was not in the dock to re-run it: its later benchmark step
(`benchmarks/nanogpt_step.py`, laptop FP32 eager) is 431.18 ms in `docs/compatibility.md` and
350.9 ms in the record that sentence cites (`artifacts/v0.2/nanogpt-laptop-fp32-eager.json`), two
figures that disagree, against the RTX 4090's 225.01 ms. One run each, on a Mac that was not idle;
the RTX 4090 and CPU medians match the `94df18a` runs (236.42 and 18.03 ms). All three runs log the
same nine evaluations; 8 of the 2,001 per-iteration losses differ from the CPU's on each device, by
0.0001. `sample --max_new_tokens=300` from the fresh RTX 4090 checkpoint ran on the card, exit 0.
Logs: `artifacts/v0.2/nanogpt-laptop-fp32-timed-{rtx4090,cpu,mps}-2000.log` and
`nanogpt-laptop-fp32-timed-rtx4090-sample.log`.

## Against TinyGrad on the same GPU

`benchmarks/nanogpt_step.py --size {laptop,full}` times one training step (forward,
backward, clipping, AdamW, no dropout) and checks each loss against CPU. A separate TinyGrad
port of the same GPT, from the same initial weights and batches, ran as an external oracle at
TinyGrad `f5b17be` (`artifacts/v0.1/tinygrad-nanogpt-oracle.log`, script in
`tinygrad-nanogpt-oracle-script.txt`). Every number below is a warm median whose losses match CPU.

FP32 steps:

| Step | CPU | Chestnut eager | Chestnut graph | TinyGrad eager | TinyGrad `TinyJit` |
| --- | --- | --- | --- | --- | --- |
| Laptop: 4 layers, width 128, context 64, batch 12 | 18–22 ms | 0.84 s | **33.1 ms** | 0.98 s | 56.2 ms |
| Full: 6 layers, width 384, context 256, batch 64 | 1.0–1.1 s | 23.8 s | 23.1 s | 2.36 s | **983 ms** |

BF16 autocast steps (FP32 weights; TinyGrad's port casts the linear and attention matmul inputs
to BF16 and keeps LayerNorm, softmax and the loss in FP32, the same split as autocast):

| Step | CPU BF16 autocast | Chestnut eager | Chestnut graph | TinyGrad `TinyJit` BF16 | TinyGrad `TinyJit` FP32 |
| --- | --- | --- | --- | --- | --- |
| Laptop | 0.30 s | 781.3 ms | **28.60 ms** | 62.3 ms | 56.2 ms |
| Full | 129–130 s | 1281.4 ms | **773.9 ms** | 1874.7 ms | 983 ms |

TinyGrad's first full-size BF16 run reported "Device hang detected", which was not a GPU hang but TinyGrad's 1,000 ms USB bulk-IN timeout on a loss readback queued behind a step longer than 1 s (the reported mode `jit-bf16-sync` synchronizes before the readback).

At the full size, Chestnut's BF16 graph replay is 1.27x faster than `TinyJit` FP32 and 2.4x
faster than `TinyJit` BF16. Chestnut's eager BF16 step is faster than `TinyJit` BF16 but not
faster than `TinyJit` FP32 (1281 ms against 983 ms). At the laptop size, replay is 2.2x faster
than `TinyJit` BF16 and 2.0x faster than `TinyJit` FP32. BF16 is slower than FP32 under
`TinyJit` on this card, so the FP32 `TinyJit` row is the stronger baseline. Chestnut's BF16 and
FP32 numbers are not the same computation, so neither replaces the other.

In FP32, at the laptop size the step is dominated by launch overhead, and Chestnut's graph
replay is 1.7x faster than `TinyJit`. At the full size it is GPU-bound: replay saves only 0.7 s,
and `TinyJit` is 23.5x faster. Most of that FP32 time is in `mm`/`bmm`, which run on the
correctness-first generic dot product (one thread per output, no tiling or WMMA). The attention
`bmm` of shape (384, 256, 256) x (384, 256, 64) alone takes 70-105 ms against 7.7 ms on CPU
(`nanogpt-full-bmm-probe.log`). Full-size runs need `--timeout 60`: with the default 1 s
completion wait, the queued backward work timed out (`nanogpt-full-eager-timeout1s.log`).

TinyGrad's experimental PyTorch backend (`extra/torch_backend`, the unmodified `model.py` on
device `tiny`) completed neither size: the laptop run was killed (exit 137) after about 30
minutes, and the full run ran out of GPU memory at 7.81 GB.

An eager step issues about 1,500 small launches. For the tiny transformer, traces put the eager
cost in host-side dispatch; nanoGPT was not traced. `train.py` cannot use graphs as written (it
changes the learning rate each step as a Python float and uses dropout, whose RNG capture
refuses).

With `bias=True` an FP32 step uses 35 kernel images. The queue then had 32 code slots, so it
recycled the queue every step and took 8.3 s per eager step (`nanogpt-step-eager-bias.json`).
The queue now has 64 slots, so 35 images fit, but the `bias=True` eager step has not been
re-measured since. Graph replay with bias is unaffected and stays at 35.8 ms.
