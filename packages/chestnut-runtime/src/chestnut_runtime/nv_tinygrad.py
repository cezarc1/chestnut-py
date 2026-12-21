"""The one way into the TinyGrad copy in `_vendor/`, which NVIDIA compute runs on.

The copied files import each other as `tinygrad`, so in this process that name must mean the copy:
`load` puts `_vendor` first on `sys.path` and refuses a process where another `tinygrad` was
imported first. `scripts/vendor_tinygrad.py` remakes the copy from a checkout at `TINYGRAD_COMMIT`
plus `_vendor/tinygrad.patch`, our only changes to it.
"""

import importlib
import os
import sys
from pathlib import Path
from typing import Any

TINYGRAD_COMMIT = "737eab85027d0bdf6156d9a59ab80dbd75bcb3f7"
VENDOR_DIR = Path(__file__).resolve().parent / "_vendor"


class NvTinygradConflictError(RuntimeError):
    pass


def load(module: str) -> Any:  # noqa: ANN401 - untyped TinyGrad boundary; callers narrow at once
    """Import ``module`` from the copy; refuse, changing nothing, once another tinygrad is in."""
    tinygrad = sys.modules.get("tinygrad")
    if tinygrad is None:
        if sys.path[:1] != [str(VENDOR_DIR)]:  # ahead of any other tinygrad on the path
            sys.path.insert(0, str(VENDOR_DIR))
        # The copy's environment is ours, not the shell's, and is set before the first import:
        # `tinygrad.helpers` reads DEV then. NV_OVERRIDE's speed unlock needs host memory and a
        # second boot, which the dock lacks (design, "My calls" 6). DEV picks the renderer, arch
        # and launch-block layout (the RTX 4090 is sm_89; NAK, MOCK or another arch would put a
        # kernel at the wrong entry). GMMU=0 would hand the firmware buffers outside our page
        # tables (`MemoryManager.valloc`).
        os.environ.update(NV_OVERRIDE="0", DEV="NV:CC:sm_89", GMMU="1")
        tinygrad = importlib.import_module("tinygrad")
    # A namespace package has no __file__: name the first directory it was found in.
    places = [file] if (file := tinygrad.__file__) is not None else [*tinygrad.__path__]
    where = Path(places[0]).resolve() if places else "a module with no file"
    if not isinstance(where, Path) or not where.is_relative_to(VENDOR_DIR):
        msg = (
            f"NVIDIA compute needs the TinyGrad copy in {VENDOR_DIR}, but this process already "
            f"imported tinygrad from {where}; run NVIDIA compute in a process without it"
        )
        raise NvTinygradConflictError(msg)
    return importlib.import_module(module)
