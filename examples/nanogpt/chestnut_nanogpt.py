"""Run Karpathy's nanoGPT on the Chestnut device (or on CPU for a reference).

``model.py``, ``configurator.py`` and the Shakespeare config are vendored unmodified;
``train.py`` differs from nanoGPT only in line 109, which also picks
``chestnut`` as the autocast device type. This script prepares the character dataset
(nanoGPT's ``prepare.py`` needs ``requests``), opens the device, and runs ``train.py`` with
``--device=chestnut``. Pass ``--dtype=bfloat16`` to train under BF16 autocast. ``train-cpu``
runs ``train.py`` with ``--device=cpu --compile=False``; with ``--dtype=bfloat16`` it runs
inside ``torch.autocast("cpu", dtype=torch.bfloat16)``, because train.py only autocasts
CUDA and chestnut. ``train-mps`` is the same on the Mac's GPU under
``torch.autocast("mps", dtype=torch.bfloat16)``; it is the quality reference for the full-size
BF16 run, because the CPU BF16 run takes more than a week here. MPS BF16 numerics differ from
CPU's, so it is a reference run, not a CPU run.

    uv run python examples/nanogpt/chestnut_nanogpt.py prepare path/to/input.txt
    uv run python examples/nanogpt/chestnut_nanogpt.py train --max_iters=200
    uv run python examples/nanogpt/chestnut_nanogpt.py train --dtype=bfloat16 --max_iters=200
    uv run python examples/nanogpt/chestnut_nanogpt.py train-cpu --dtype=bfloat16
    uv run python examples/nanogpt/chestnut_nanogpt.py train-mps --dtype=bfloat16
    uv run python examples/nanogpt/chestnut_nanogpt.py sample --max_new_tokens=300
"""

import argparse
import gc
import os
import pickle
import runpy
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
DATA = HERE / "data" / "shakespeare_char"
OUT = os.environ.get("NANOGPT_OUT", "out-shakespeare-char")
# train.py's defaults pick CUDA, torch.compile and half precision; chestnut runs eager FP32
# unless a later --dtype override asks for BF16 autocast.
_TRAIN_DEFAULTS = ("--device=chestnut", "--compile=False", "--dtype=float32")
_CPU_DEFAULTS = ("--device=cpu", "--compile=False")
_MPS_DEFAULTS = ("--device=mps", "--compile=False")
_CONFIG = "config/train_shakespeare_char.py"
_TINY_SHAKESPEARE_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
)


def prepare(input_path: Path) -> None:
    """Write train.bin, val.bin and meta.pkl exactly as nanoGPT's prepare.py does."""
    text = input_path.read_text()
    chars = sorted(set(text))
    stoi = {ch: i for i, ch in enumerate(chars)}
    split = int(len(text) * 0.9)
    DATA.mkdir(parents=True, exist_ok=True)
    for name, part in (("train", text[:split]), ("val", text[split:])):
        np.array([stoi[c] for c in part], dtype=np.uint16).tofile(DATA / f"{name}.bin")
    meta = {"vocab_size": len(chars), "itos": dict(enumerate(chars)), "stoi": stoi}
    with (DATA / "meta.pkl").open("wb") as f:
        pickle.dump(meta, f)
    print(f"{len(text):,} characters, vocab {len(chars)}, written to {DATA}")


def _require_dataset() -> None:
    """Stop with the commands that make the dataset, before any device is opened."""
    missing = [name for name in ("train.bin", "val.bin", "meta.pkl") if not (DATA / name).exists()]
    if missing:
        sys.exit(
            f"{', '.join(missing)} not found in {DATA}. Make the dataset first:\n"
            f"  curl -sSfLo /tmp/input.txt {_TINY_SHAKESPEARE_URL}\n"
            "  uv run python examples/nanogpt/chestnut_nanogpt.py prepare /tmp/input.txt"
        )


def train(overrides: list[str]) -> None:
    """Run nanoGPT's train.py on chestnut with the Shakespeare character config."""
    argv = ["train.py", _CONFIG, *_TRAIN_DEFAULTS, *overrides]
    _run_on_device(argv, "train.py")


def train_cpu(overrides: list[str]) -> None:
    """Run train.py on CPU; under ``--dtype=bfloat16`` wrap it in CPU BF16 autocast."""
    os.chdir(HERE)
    sys.argv = ["train.py", _CONFIG, *_CPU_DEFAULTS, *overrides]
    if "--dtype=bfloat16" in overrides:
        # The weight-cast cache is not invalidated by in-place updates, so with it on the
        # whole run would reuse the first iteration's BF16 weights.
        with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
            runpy.run_path("train.py", run_name="__main__")
    else:
        runpy.run_path("train.py", run_name="__main__")


def sample(overrides: list[str]) -> None:
    """Load the checkpoint and generate text with nanoGPT's GPT.generate on chestnut."""
    _run_on_device(["sample", *overrides], None)


def train_mps(overrides: list[str]) -> None:
    """Run train.py on the Mac GPU; under ``--dtype=bfloat16`` wrap it in MPS BF16 autocast."""
    if not torch.backends.mps.is_available():
        msg = "train-mps needs the MPS backend, which is not available on this machine"
        raise RuntimeError(msg)
    os.chdir(HERE)
    sys.argv = ["train.py", _CONFIG, *_MPS_DEFAULTS, *overrides]
    if "--dtype=bfloat16" in overrides:
        # train.py maps device 'mps' to autocast type 'cpu' and enters a nullcontext, so this
        # wrapper is the only autocast. The cache is off for the reason given in train_cpu.
        with torch.autocast("mps", dtype=torch.bfloat16, cache_enabled=False):
            runpy.run_path("train.py", run_name="__main__")
    else:
        runpy.run_path("train.py", run_name="__main__")


def _generate(overrides: list[str]) -> None:
    sys.path.insert(0, str(HERE))
    from model import GPT, GPTConfig  # noqa: PLC0415 - vendored module on sys.path

    options = {"max_new_tokens": 300, "temperature": 0.8, "top_k": 200, "seed": 1337}
    for item in overrides:
        key, value = item.removeprefix("--").split("=")
        options[key] = type(options[key])(value)
    torch.manual_seed(int(options["seed"]))
    checkpoint = torch.load(Path(OUT) / "ckpt.pt", map_location="cpu")
    model = GPT(GPTConfig(**checkpoint["model_args"]))
    model.load_state_dict(checkpoint["model"])
    model.eval().to("chestnut")
    with (DATA / "meta.pkl").open("rb") as f:
        itos = pickle.load(f)["itos"]  # noqa: S301 - file written by prepare()
    start = torch.zeros((1, 1), dtype=torch.long, device="chestnut")
    tokens = model.generate(
        start,
        int(options["max_new_tokens"]),
        temperature=float(options["temperature"]),
        top_k=int(options["top_k"]),
    )
    print("".join(itos[int(i)] for i in tokens[0].tolist()))


def _reexec_without_autoload_if_needed() -> None:
    if "chestnut_py" in sys.modules and os.environ.get("TORCH_DEVICE_BACKEND_AUTOLOAD") != "0":
        env = os.environ.copy()
        env["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
        # Re-exec the active Python interpreter directly (no shell) so `import torch` starts
        # without autoloading PrivateUse1, avoiding PyTorch's single-accelerator MPS assert.
        os.execve(sys.executable, [sys.executable, *sys.argv], env)  # noqa: S606


def _run_on_device(argv: list[str], script: str | None) -> None:
    # Imported here, not at module level: while "chestnut" now autoloads on `import torch` by
    # default, `main()` re-execs `train-mps` with `TORCH_DEVICE_BACKEND_AUTOLOAD=0` to avoid
    # PyTorch's single-accelerator MPS autograd assertion, so keeping `chestnut_*` out of
    # module-level imports lets the re-exec'd process stay free of PrivateUse1. Explicit
    # `with open_card_context(...)` provides deterministic teardown after `runpy.run_path`.
    from chestnut_py import register_device  # noqa: PLC0415
    from chestnut_runtime import open_card_context  # noqa: PLC0415

    os.chdir(HERE)
    timeout = float(os.environ.get("CHESTNUT_TIMEOUT", "60.0"))
    with open_card_context(timeout=timeout) as context:
        register_device(context)
        sys.argv = argv
        if script is None:
            _generate(argv[1:])
        else:
            globals_ = runpy.run_path(script, run_name="__main__")
            globals_.clear()
        gc.collect()


def main() -> None:
    """Dispatch the prepare, train, train-cpu, train-mps and sample commands."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("command", choices=["prepare", "train", "train-cpu", "train-mps", "sample"])
    parser.add_argument("rest", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(Path(args.rest[0]).resolve())
        return
    if args.command != "sample":
        _require_dataset()
    if args.command == "train":
        train(args.rest)
    elif args.command == "train-cpu":
        train_cpu(args.rest)
    elif args.command == "train-mps":
        _reexec_without_autoload_if_needed()
        train_mps(args.rest)
    else:
        sample(args.rest)


if __name__ == "__main__":
    main()
