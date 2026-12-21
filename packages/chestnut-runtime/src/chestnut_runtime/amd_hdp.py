from typing import TYPE_CHECKING

from chestnut_runtime.amd_pm4 import encode_full_acquire_mem, encode_wait_reg_mem_register
from chestnut_runtime.amd_tlb import _register_offset

if TYPE_CHECKING:
    from chestnut_runtime.amd_discovery import IpInstance
    from chestnut_runtime.amd_pm4 import U32Tuple

GPU_HDP_FLUSH_REQ_OFFSET = 262
GPU_HDP_FLUSH_DONE_OFFSET = 263
HDP_FLUSH_CP2_MASK = 1 << 2
_HDP_FLUSH_SEGMENT = 2
_DWORD_SIZE = 4


def hdp_flush_registers(nbif: "IpInstance") -> tuple[int, int]:
    request = _register_offset(
        nbif, GPU_HDP_FLUSH_REQ_OFFSET, "BIF_BX_PF0_GPU_HDP_FLUSH_REQ", segment=_HDP_FLUSH_SEGMENT
    )
    done = _register_offset(
        nbif,
        GPU_HDP_FLUSH_DONE_OFFSET,
        "BIF_BX_PF0_GPU_HDP_FLUSH_DONE",
        segment=_HDP_FLUSH_SEGMENT,
    )
    return request // _DWORD_SIZE, done // _DWORD_SIZE


def encode_hdp_flush_barrier(nbif: "IpInstance") -> "U32Tuple":
    request, done = hdp_flush_registers(nbif)
    return (
        *encode_wait_reg_mem_register(request, done, HDP_FLUSH_CP2_MASK, HDP_FLUSH_CP2_MASK),
        *encode_full_acquire_mem(),
    )
