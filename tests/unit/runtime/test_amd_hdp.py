from chestnut_runtime.amd_discovery import NBIF_HW_ID, IpInstance, IpVersion
from chestnut_runtime.amd_hdp import (
    GPU_HDP_FLUSH_DONE_OFFSET,
    GPU_HDP_FLUSH_REQ_OFFSET,
    HDP_FLUSH_CP2_MASK,
    encode_hdp_flush_barrier,
    hdp_flush_registers,
)
from chestnut_runtime.amd_pm4 import encode_full_acquire_mem, encode_wait_reg_mem_register

_NBIF = IpInstance(
    die=0, hw_id=NBIF_HW_ID, instance=0, version=IpVersion(6, 3, 1), bases=(0, 0x10, 0x0D20)
)


def test_hdp_flush_registers_are_nbif_6_3_1_pf0_offsets() -> None:
    assert (GPU_HDP_FLUSH_REQ_OFFSET, GPU_HDP_FLUSH_DONE_OFFSET) == (262, 263)
    assert HDP_FLUSH_CP2_MASK == 1 << 2
    assert hdp_flush_registers(_NBIF) == (0x0D20 + 262, 0x0D20 + 263)


def test_hdp_flush_barrier_targets_nbif_6_3_1_registers() -> None:
    assert encode_hdp_flush_barrier(_NBIF) == (
        *encode_wait_reg_mem_register(0x0D20 + 262, 0x0D20 + 263, 1 << 2, 1 << 2),
        *encode_full_acquire_mem(),
    )
