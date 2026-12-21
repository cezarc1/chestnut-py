r"""``NvContext`` on the RTX 4090 in the dock: spans both ways, a launch, telemetry, then the reset.

One boot. Spans of 1, 4,095 (at an odd offset), 4,096 and 300,001 bytes (at an odd offset, over
the ring) are written and read back; ``fill_affine`` fills 1,024 values that are read back
whole; a span past the end of its allocation is refused; the telemetry has a temperature and no
serial number. After ``close`` the dock is opened again (``tests/e2e/nv_hardware.py``) and the
card's protected region must be clear: the context reset it. That fixture then resets it once
more. Skipped with no dock, or with another card in it (refused untouched). Needs what the
compute test needs (``fill_affine`` compiled or cached). Run alone:

    CHESTNUT_RUN_HARDWARE_TESTS=1 uv run --no-sync pytest -n 0 -m hardware -s \\
        tests/e2e/test_nvidia_context_hardware.py
"""

import json

import numpy as np
import pytest

from chestnut_pci.usb import discover_usb_devices
from chestnut_runtime.nv_card import NV_PFB_PRI_MMU_WPR2_ADDR_HI
from chestnut_runtime.nv_kernels import KERNELS, compile_kernel
from chestnut_runtime.supported_card import unsupported_card_in
from tests.e2e.nv_hardware import assert_tinygrad_came_from_the_copy, rtx_4090_in_the_dock

pytestmark = pytest.mark.hardware

N = 1024


def test_a_context_moves_spans_launches_and_leaves_the_card_reset() -> None:
    compile_kernel(KERNELS["fill_affine"])  # before the dock is opened: a missing image fails here
    devices = discover_usb_devices()
    if not devices:
        pytest.skip("no Chestnut dock is connected")
    from chestnut_runtime.nv_context import NvContext  # noqa: PLC0415 - loads TinyGrad

    try:
        context = NvContext.open()
    except Exception as error:
        if (refused := unsupported_card_in(error)) is None:
            raise
        pytest.skip(f"the card in the dock is not an RTX 4090: {refused}")  # left untouched
    with context:
        before = context.read_telemetry()
        assert before.gpu is not None
        print(f"before: {before.gpu.temperature_c} C, {before.gpu.power_w} W")  # noqa: T201
        assert before.dock.usb is not None  # the dock as opened, described
        assert before.dock.usb.serial_number == ""  # hidden, whether the dock reports one or not
        serial = devices[0].serial_number
        assert not serial or serial not in json.dumps(before.to_dict())
        for size, offset in ((1, 0), (4095, 3), (4096, 0), (300_001, 5)):
            va = context.allocate(offset + size)
            data = np.random.default_rng(size).integers(0, 256, size, dtype=np.uint8).tobytes()
            context.write_va(va + offset, data)
            back = context.read_va(va + offset, size)
            print(f"{size} bytes at +{offset}: {'identical' if back == data else 'DIFFERENT'}")  # noqa: T201
            assert back == data
            with pytest.raises(ValueError, match="inside one allocation"):
                context.write_va(va + offset, data + b"x")
            context.free(va)
        out = context.allocate(N * 4)
        context.write_va(out, np.full(N, 0xA5A5A5A5, dtype=np.uint32).tobytes())
        context.launch("fill_affine", [out, N], grid=(N // 256, 1, 1), block=(256, 1, 1))
        got = np.frombuffer(context.read_va(out, N * 4), dtype=np.uint32)
        want = (np.arange(N, dtype=np.uint64) * 3 + 7).astype(np.uint32)
        print(f"fill_affine: {int((got != want).sum())} of {N} wrong")  # noqa: T201
        assert (got == want).all()
        after = context.read_telemetry()
        assert after.gpu is not None
        print(f"after: {after.gpu.temperature_c} C, {after.gpu.power_w} W")  # noqa: T201
        assert_tinygrad_came_from_the_copy()
    with rtx_4090_in_the_dock() as (session, endpoint):
        wpr2 = session.pcie_peek_u32(endpoint.bar(0).base + NV_PFB_PRI_MMU_WPR2_ADDR_HI)
        print(f"after the context's close: WPR2 0x{wpr2:08X}")  # noqa: T201
        assert wpr2 == 0, "the context's close did not reset the card"
