"""The acceptance test of the native boot: replay the recorded boot of the real card.

Every write the reference made must be made again, in order, and the harness's verdict must
pass. The recording holds firmware bytes and card replies, so it is never committed; set
``CHESTNUT_NV_BOOT_TRACE`` to its path. Nothing here opens the dock.
"""

import os
from typing import TYPE_CHECKING

import pytest

from chestnut_runtime.nv_boot import boot_nv_gsp
from chestnut_runtime.nv_card import NvBootError, NvBootStage
from chestnut_runtime.nv_dock_layout import TELEMETRY_PAGE, dock_bus
from chestnut_runtime.nv_firmware import load_nv_firmware, nv_firmware_cached
from chestnut_runtime.nv_gsp_rpc import (
    INIT_USER_SHARED_DATA,
    NV01_DEVICE_0,
    NV01_ROOT,
    NV20_SUBDEVICE_0,
    PRIV_ROOT_CLIENT,
    USER_SHARED_DATA_SET_DATA_POLL,
    device_alloc_params,
    init_user_shared_data_params,
    root_alloc_params,
    set_data_poll_params,
    subdevice_alloc_params,
)
from tests.fakes.nv_replay import (
    NvBootReplay,
    RecordedEndpoint,
    ReplayError,
    recorded_endpoint,
)

if TYPE_CHECKING:
    from chestnut_runtime.nv_boot_report import NvBootProgress

TRACE_ENV = "CHESTNUT_NV_BOOT_TRACE"
_TRACE = os.environ.get(TRACE_ENV, "")

pytestmark = [
    pytest.mark.skipif(not _TRACE, reason=f"set {TRACE_ENV} to a recorded NVIDIA boot"),
    pytest.mark.skipif(
        not nv_firmware_cached(), reason="the NVIDIA 570.190 firmware is not cached"
    ),
]


def _never_reopened() -> RecordedEndpoint:
    pytest.fail("the recorded boot never needed a second attempt")


def test_the_native_boot_makes_every_write_of_the_recorded_boot_in_order() -> None:
    replay = NvBootReplay(_TRACE)
    seen: list[NvBootProgress] = []
    gsp = boot_nv_gsp(
        replay,
        recorded_endpoint(replay),
        reopen=_never_reopened,
        firmware=load_nv_firmware(),
        progress=seen.append,
    )
    gsp.rm_alloc(parent=0, class_id=NV01_ROOT, params=root_alloc_params())
    device = gsp.rm_alloc(
        parent=PRIV_ROOT_CLIENT,
        class_id=NV01_DEVICE_0,
        params=device_alloc_params(client_share=PRIV_ROOT_CLIENT),
    )
    subdevice = gsp.rm_alloc(
        parent=device, class_id=NV20_SUBDEVICE_0, params=subdevice_alloc_params()
    )
    gsp.rm_control(
        handle=subdevice,
        command=INIT_USER_SHARED_DATA,
        params=init_user_shared_data_params(dock_bus(TELEMETRY_PAGE)),
    )
    gsp.rm_control(
        handle=subdevice,
        command=USER_SHARED_DATA_SET_DATA_POLL,
        params=set_data_poll_params(period_ms=1000),
    )
    # The reference reset the card in a separate run that was not recorded, so the harness
    # holds nothing after the settings were put back: the reset is the first thing it refuses.
    with pytest.raises(NvBootError) as closing:
        gsp.close()
    assert closing.value.stage == NvBootStage.RESET
    assert isinstance(closing.value.__cause__, ReplayError)
    assert "0x3E of 01:00.0" in str(closing.value.__cause__)
    verdict = replay.verdict()
    assert verdict.writes_matched == verdict.writes_expected, verdict
    assert verdict.image_intact, verdict
    assert verdict.layout_compared, verdict
    assert not verdict.reply_still_owed, verdict
    assert replay.passed()
    report = gsp.stream_report
    assert (report.slots, report.sent, report.gates) == (3911, 3911, 434)
    assert report.gates_silent == 434
    assert NvBootStage.FIRMWARE_READY in {p.stage for p in seen}
