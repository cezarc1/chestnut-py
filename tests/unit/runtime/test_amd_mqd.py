import struct
from dataclasses import FrozenInstanceError, replace

import pytest

from chestnut_runtime.amd_mqd import (
    DOORBELL_BAR2_BYTE_OFFSET,
    DOORBELL_DWORD_OFFSET,
    MQD_SIZE,
    HdpFlush,
    MqdPlan,
    QueueAddresses,
    RegisterWrite,
    plan_mqd,
)

_ADDRESSES = QueueAddresses(
    mqd_mc_address=0x1234_5678_9000,
    ring_virtual_address=0x2345_6789_AB00,
    rptr_virtual_address=0x3456_789A_BC08,
    wptr_virtual_address=0x4567_89AB_CD10,
    eop_virtual_address=0x5678_9ABC_DE00,
)
_RING_SIZE = 0x1000
_EOP_SIZE = 0x1000


def _plan() -> MqdPlan:
    return plan_mqd(_ADDRESSES, ring_size=_RING_SIZE, eop_size=_EOP_SIZE)


def _u32(mqd: bytes, offset: int) -> int:
    return int(struct.unpack_from("<I", mqd, offset)[0])


def test_distinctive_addresses_and_exact_non_aql_fields() -> None:
    plan = _plan()
    expected = {
        0: 0xC0310800,
        92: 0xFFFFFFFF,
        96: 0xFFFFFFFF,
        104: 0xFFFFFFFF,
        108: 0xFFFFFFFF,
        176: 0xFFFFFFFF,
        180: 0xFFFFFFFF,
        184: 0xFFFFFFFF,
        188: 0xFFFFFFFF,
        512: 0x56789000,
        516: 0x00001234,
        528: 0x00005501,
        532: 0x00000002,
        536: 0x0000000F,
        540: 0x00000111,
        544: 0x456789AB,
        548: 0x00000023,
        556: 0x789ABC08,
        560: 0x00003456,
        564: 0x89ABCD10,
        568: 0x00004567,
        572: 0xC0000018,
        580: 0x10008511,
        596: 0x00300000,
        640: 0x60004040,
        648: 0x00000100,
        660: 0x789ABCDE,
        664: 0x00000056,
        668: 0x00000009,
    }

    assert len(plan.mqd) == MQD_SIZE == 4096
    assert isinstance(plan.mqd, bytes)
    assert {offset: _u32(plan.mqd, offset) for offset in expected} == expected
    nonzero_offsets = {offset for offset in range(0, MQD_SIZE, 4) if _u32(plan.mqd, offset) != 0}
    assert nonzero_offsets == set(expected)


def test_register_window_and_activation_flush_deselect_order() -> None:
    plan = _plan()

    assert plan.operations[0] == RegisterWrite("GRBM_GFX_CNTL", 0x900, 0x4, base_index=1)
    window = plan.operations[1:-3]
    assert len(window) == 56
    for index, operation in enumerate(window):
        assert isinstance(operation, RegisterWrite)
        assert operation.offset == 0x1FA9 + index
        assert operation.value == _u32(plan.mqd, 0x200 + index * 4)
        assert operation.base_index == 0
    assert window[0] == RegisterWrite("CP_MQD_BASE_ADDR", 0x1FA9, _u32(plan.mqd, 0x200))
    assert window[-1] == RegisterWrite("CP_HQD_PQ_WPTR_HI", 0x1FE0, _u32(plan.mqd, 0x2DC))
    assert plan.operations[-3:] == (
        RegisterWrite("CP_HQD_ACTIVE", 0x1FAB, 1),
        HdpFlush(),
        RegisterWrite("GRBM_GFX_CNTL", 0x900, 0, base_index=1),
    )
    assert len(plan.operations) == 60
    assert len(plan.register_writes) == 59
    assert all(not isinstance(operation, HdpFlush) for operation in plan.register_writes)


def test_doorbell_domains_and_immutable_snapshots() -> None:
    plan = _plan()

    assert DOORBELL_DWORD_OFFSET == plan.doorbell_dword_offset == 6
    assert DOORBELL_BAR2_BYTE_OFFSET == plan.doorbell_bar2_byte_offset == 24
    assert isinstance(plan.operations, tuple)
    assert not hasattr(_ADDRESSES, "__dict__")
    assert not hasattr(plan, "__dict__")
    with pytest.raises(FrozenInstanceError):
        setattr(_ADDRESSES, "ring_virtual_address", 0)  # noqa: B010
    with pytest.raises(FrozenInstanceError):
        setattr(plan, "mqd", bytes(MQD_SIZE))  # noqa: B010


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("mqd_mc_address", _ADDRESSES.mqd_mc_address + 0x100, "aligned to 0x1000"),
        ("ring_virtual_address", _ADDRESSES.ring_virtual_address + 1, "aligned to 0x100"),
        ("rptr_virtual_address", _ADDRESSES.rptr_virtual_address + 1, "aligned to 0x8"),
        ("wptr_virtual_address", _ADDRESSES.wptr_virtual_address + 4, "aligned to 0x8"),
        ("eop_virtual_address", _ADDRESSES.eop_virtual_address + 1, "aligned to 0x100"),
        ("mqd_mc_address", -0x1000, "48-bit"),
        ("ring_virtual_address", 1 << 48, "48-bit"),
    ],
)
def test_invalid_address_alignment_and_range(field: str, value: int, message: str) -> None:
    addresses = replace(_ADDRESSES, **{field: value})

    with pytest.raises(ValueError, match=message):
        plan_mqd(addresses, ring_size=_RING_SIZE, eop_size=_EOP_SIZE)


@pytest.mark.parametrize("size", [-0x1000, 0, 1, 2, 3, 4, 0x3000, 0x18000])
def test_ring_and_eop_sizes_must_be_representable_powers_of_two(size: int) -> None:
    with pytest.raises(ValueError, match="Ring size"):
        plan_mqd(_ADDRESSES, ring_size=size, eop_size=_EOP_SIZE)
    with pytest.raises(ValueError, match="EOP size"):
        plan_mqd(_ADDRESSES, ring_size=_RING_SIZE, eop_size=size)


def test_smallest_encoded_ring_and_eop_sizes() -> None:
    plan = plan_mqd(_ADDRESSES, ring_size=8, eop_size=8)

    assert _u32(plan.mqd, 580) == 0x10008508
    assert _u32(plan.mqd, 668) == 0
