import struct

import pytest

from chestnut_runtime.nv_gsp_sequencer import (
    CoreReset,
    CoreResume,
    CoreStart,
    CoreWaitForHalt,
    Delay,
    RegModify,
    RegPoll,
    RegSave,
    RegWrite,
    SequencerError,
    decode_cpu_sequencer,
)


def sequencer(
    words: list[int], *, claimed: int | None = None, save: tuple[int, ...] = (0,) * 8
) -> bytes:
    count = len(words) if claimed is None else claimed
    return struct.pack(f"<II8I{len(words)}I", 1024, count, *save, *words)


def test_every_opcode_decodes_into_its_step() -> None:
    words = [
        0,
        0x110040,
        5,
        1,
        0x110044,
        0x10,
        0xF0,
        2,
        0x110040,
        0x80000000,
        0x80000000,
        0,
        3,
        3,
        50,
        4,
        0x118000,
        7,
        5,
        6,
        7,
        8,
    ]
    sequence = decode_cpu_sequencer(sequencer(words, save=tuple(range(8))))
    assert sequence.buffer_dwords == 1024
    assert sequence.save_area == tuple(range(8))
    assert sequence.steps == (
        RegWrite(0x110040, 5),
        RegModify(0x110044, 0x10, 0xF0),
        RegPoll(0x110040, 0x80000000, 0x80000000, 0, 3),
        Delay(50),
        RegSave(0x118000, 7),
        CoreReset(),
        CoreStart(),
        CoreWaitForHalt(),
        CoreResume(),
    )


def test_only_the_claimed_commands_are_read() -> None:
    assert decode_cpu_sequencer(sequencer([5, 99, 99], claimed=1)).steps == (CoreReset(),)


def test_refusals() -> None:
    with pytest.raises(SequencerError, match="unknown sequencer opcode 9"):
        decode_cpu_sequencer(sequencer([9]))
    with pytest.raises(SequencerError, match="cut off"):
        decode_cpu_sequencer(sequencer([0, 0x10]))
    with pytest.raises(SequencerError, match="claims 5"):
        decode_cpu_sequencer(sequencer([5], claimed=5))
    with pytest.raises(SequencerError, match="header"):
        decode_cpu_sequencer(b"\x00" * 8)
    with pytest.raises(SequencerError, match="slot 8"):
        decode_cpu_sequencer(sequencer([4, 0x10, 8]))
