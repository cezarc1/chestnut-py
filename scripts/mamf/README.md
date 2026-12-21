# MAMF finder, patched for Chestnut

`mamf-finder.py` is Stas Bekman's Maximum Achievable and Sustainable Matmul FLOPS finder from the
[ml-engineering](https://github.com/stas00/ml-engineering) book, with the smallest change that lets
it run on `device="chestnut"`. It measures matrix multiply through `torch.mm`, the same way as every
card in the book's
[comparison table](https://github.com/stas00/ml-engineering/tree/master/compute/accelerator#maximum-achievable-and-sustainable-matmul-flops-comparison-table).

| | |
| --- | --- |
| Upstream file | `compute/accelerator/benchmarks/mamf-finder.py` |
| Upstream commit | `7956c868eb78242747740e2dcd6f94378dbddc6f` |
| Upstream SHA-256 | `f2584a9a360d45591c7a13e1f82eda9e8863f1779c04e6f70d1ed5655ee24e6e` |
| Licence | CC BY-SA 4.0, as upstream. This folder is not under the repository's MIT licence. |
| Our changes | [`chestnut.patch`](chestnut.patch): 41 lines in three places |

## What the patch changes

1. Adds `ChestnutArch` and `ChestnutEvent`, modelled on the script's MPS classes, and picks them
   before MPS. Each multiply is timed on the host clock after a synchronize, so the figures include
   the USB round trip.
2. Generates the two operands in float32 and casts them, as the script already does for `C_rand`.
   Chestnut's `randn` is float32-only.
3. On Chestnut only, calls `torch.mm(A, B)` without `out=C`. The backend has no `mm` that writes
   into a given tensor.

Changes 2 and 3 work around gaps in the backend. When those are closed, the patch is change 1 alone.

## Run it

```bash
# The card. The clock-settle step is off because it needs the two calls the backend lacks.
uv run --no-sync python scripts/mamf/mamf-finder.py --dtype float16 \
    --m 2048 4096 8192 16384 --n 2048 4096 8192 16384 --k 2048 4096 8192 16384 \
    --tune msmf_settle_clock_s=0 --output-file chestnut-fp16.txt

# The Mac's own GPU, for comparison. With Chestnut's autoload off the script picks MPS.
CHESTNUT_AUTOLOAD=0 TORCH_DEVICE_BACKEND_AUTOLOAD=0 uv run --no-sync python scripts/mamf/mamf-finder.py \
    --dtype float16 --m 2048 4096 8192 16384 --n 2048 4096 8192 16384 --k 2048 4096 8192 16384 \
    --output-file mps-fp16.txt
```

The log's header prints the machine's hostname. Remove it before sharing a log.

Clock and power telemetry are not wired up for Chestnut, so the script reports the achievable figure
as not validated against the boost clock.
