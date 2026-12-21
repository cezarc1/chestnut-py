import hashlib
from pathlib import Path

_TRAIN = Path(__file__).resolve().parents[2] / "examples" / "nanogpt" / "train.py"
# sha256 of train.py at karpathy/nanoGPT 3adf61e (raw.githubusercontent.com).
_UPSTREAM_SHA256 = "413bd97b40bb400a2a0d01230e2946f056c263ebac1b7281c2367d964a123085"
_CHANGED_LINE = 109
_CHANGED = (
    "device_type = 'cuda' if 'cuda' in device else 'chestnut' if 'chestnut' in device "
    "else 'cpu' # for later use in torch.autocast"
)
_UPSTREAM = "device_type = 'cuda' if 'cuda' in device else 'cpu' # for later use in torch.autocast"


def test_train_py_differs_from_nanogpt_3adf61e_only_in_one_line() -> None:
    lines = _TRAIN.read_bytes().decode().split("\n")
    assert lines[_CHANGED_LINE - 1] == _CHANGED
    lines[_CHANGED_LINE - 1] = _UPSTREAM
    digest = hashlib.sha256("\n".join(lines).encode()).hexdigest()
    assert digest == _UPSTREAM_SHA256
