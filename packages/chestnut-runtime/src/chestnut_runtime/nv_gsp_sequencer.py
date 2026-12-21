"""The firmware's "run CPU sequencer" message, decoded into the steps the host must perform.

The payload is ``rpc_run_cpu_sequencer_v17_00``: the buffer's size in dwords, how many dwords
of commands follow, eight saved-register slots, then the commands. Each command is an opcode
dword followed by a fixed number of argument dwords. Performing the steps (register access,
resetting and starting the GSP falcon) is the boot sequencer's job; this module only reads them.
"""

import struct
from dataclasses import dataclass
from typing import Final

from chestnut_pci.errors import ChestnutError

SAVE_AREA_SLOTS: Final = 8
_HEADER = struct.Struct(f"<II{SAVE_AREA_SLOTS}I")
_DWORD = 4


class SequencerError(ChestnutError):
    """The sequencer message is truncated or holds an opcode this boot does not know."""


@dataclass(frozen=True, slots=True)
class RegWrite:
    address: int
    value: int


@dataclass(frozen=True, slots=True)
class RegModify:
    """Read ``address``, replace the bits in ``mask`` with ``value``'s, write it back."""

    address: int
    value: int
    mask: int


@dataclass(frozen=True, slots=True)
class RegPoll:
    """Wait until ``read(address) & mask == value``; ``timeout_us`` and ``error`` as sent."""

    address: int
    mask: int
    value: int
    timeout_us: int
    error: int


@dataclass(frozen=True, slots=True)
class Delay:
    microseconds: int


@dataclass(frozen=True, slots=True)
class RegSave:
    """Read ``address`` into save-area slot ``index``."""

    address: int
    index: int


@dataclass(frozen=True, slots=True)
class CoreReset:
    """Reset the GSP falcon and turn off its context requirement."""


@dataclass(frozen=True, slots=True)
class CoreStart:
    """Start the GSP falcon's CPU."""


@dataclass(frozen=True, slots=True)
class CoreWaitForHalt:
    """Wait for the GSP falcon's CPU to halt."""


@dataclass(frozen=True, slots=True)
class CoreResume:
    """Reset the GSP falcon into RISC-V, hand it the region list, restart SEC2 and wait."""


SequencerStep = (
    RegWrite
    | RegModify
    | RegPoll
    | Delay
    | RegSave
    | CoreReset
    | CoreStart
    | CoreWaitForHalt
    | CoreResume
)

_ARGUMENTS: Final = {0: 2, 1: 3, 2: 5, 3: 1, 4: 2, 5: 0, 6: 0, 7: 0, 8: 0}


@dataclass(frozen=True, slots=True)
class CpuSequence:
    buffer_dwords: int
    save_area: tuple[int, ...]
    steps: tuple[SequencerStep, ...]


def _step(opcode: int, args: tuple[int, ...]) -> SequencerStep:
    match opcode:
        case 0:
            return RegWrite(*args)
        case 1:
            return RegModify(*args)
        case 2:
            return RegPoll(*args)
        case 3:
            return Delay(*args)
        case 4:
            if args[1] >= SAVE_AREA_SLOTS:
                msg = f"register save into slot {args[1]}; there are {SAVE_AREA_SLOTS}"
                raise SequencerError(msg)
            return RegSave(*args)
        case 5:
            return CoreReset()
        case 6:
            return CoreStart()
        case 7:
            return CoreWaitForHalt()
        case _:
            return CoreResume()


def decode_cpu_sequencer(payload: bytes) -> CpuSequence:
    if len(payload) < _HEADER.size:
        msg = f"a sequencer message has a {_HEADER.size}-byte header, got {len(payload)} bytes"
        raise SequencerError(msg)
    buffer_dwords, command_dwords, *save_area = _HEADER.unpack_from(payload)
    body = payload[_HEADER.size :]
    if command_dwords * _DWORD > len(body):
        msg = f"the sequencer claims {command_dwords} command dwords; {len(body) // 4} were sent"
        raise SequencerError(msg)
    words = struct.unpack_from(f"<{command_dwords}I", body)
    steps: list[SequencerStep] = []
    at = 0
    while at < len(words):
        opcode = words[at]
        count = _ARGUMENTS.get(opcode)
        if count is None:
            msg = f"unknown sequencer opcode {opcode} at dword {at}"
            raise SequencerError(msg)
        if at + 1 + count > len(words):
            msg = f"sequencer opcode {opcode} at dword {at} is cut off"
            raise SequencerError(msg)
        steps.append(_step(opcode, words[at + 1 : at + 1 + count]))
        at += 1 + count
    return CpuSequence(buffer_dwords=buffer_dwords, save_area=tuple(save_area), steps=tuple(steps))
