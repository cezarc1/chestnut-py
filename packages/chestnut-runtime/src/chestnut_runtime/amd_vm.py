from enum import Enum, IntEnum, auto

VIRTUAL_ADDRESS_BASE = 0x2000_0000_0000
VIRTUAL_ADDRESS_LIMIT = 1 << 48

_PAGE_SIZE = 1 << 12
_PHYSICAL_ADDRESS_LIMIT = 1 << 44
_TABLE_INDEX_BITS = 9
_TABLE_ENTRY_COUNT = 1 << _TABLE_INDEX_BITS
_FRAGMENT_LIMIT = 1 << 5

_VALID = 1 << 0
_SYSTEM = 1 << 1
_SNOOPED = 1 << 2
_EXECUTABLE = 1 << 4
_READABLE = 1 << 5
_WRITEABLE = 1 << 6
_FRAGMENT_SHIFT = 7
_GFX12_MTYPE_UC = 3 << 54
_LEAF_ENTRY = 1 << 63
_LEAF_FLAGS = _VALID | _EXECUTABLE | _READABLE | _WRITEABLE


def align_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) & -alignment


class VmLevel(IntEnum):
    ROOT = 0
    PDB2 = 0
    PDB1 = 1
    PDB0 = 2
    PTB = 3


class AddressSpace(Enum):
    PHYS = auto()
    SYS = auto()


def entry_coverage(level: VmLevel) -> int:
    match level:
        case VmLevel.PDB2:
            return 1 << 39
        case VmLevel.PDB1:
            return 1 << 30
        case VmLevel.PDB0:
            return 1 << 21
        case VmLevel.PTB:
            return _PAGE_SIZE
        case _:
            msg = f"Unsupported VM level: {level!r}"
            raise ValueError(msg)


def index_bits(level: VmLevel) -> int:
    entry_coverage(level)
    return _TABLE_INDEX_BITS


def _validate_physical_address(physical_address: int, alignment: int) -> None:
    if not 0 <= physical_address < _PHYSICAL_ADDRESS_LIMIT:
        msg = f"physical_address must be in [0x0, 0x100000000000), got 0x{physical_address:X}"
        raise ValueError(msg)
    if physical_address & (alignment - 1):
        msg = f"physical_address 0x{physical_address:X} must be aligned to 0x{alignment:X} bytes"
        raise ValueError(msg)


def encode_table_entry(physical_address: int) -> int:
    _validate_physical_address(physical_address, _PAGE_SIZE)
    return physical_address | _VALID


def encode_leaf_entry(  # noqa: PLR0913
    physical_address: int,
    level: VmLevel,
    *,
    address_space: AddressSpace = AddressSpace.PHYS,
    uncached: bool = False,
    snooped: bool = False,
    fragment: int = 0,
) -> int:
    coverage = entry_coverage(level)
    _validate_physical_address(physical_address, coverage)
    if not 0 <= fragment < _FRAGMENT_LIMIT:
        msg = f"fragment must be in [0, 32), got {fragment}"
        raise ValueError(msg)
    if address_space not in (AddressSpace.PHYS, AddressSpace.SYS):
        msg = f"Unsupported address space: {address_space!r}"
        raise ValueError(msg)

    flags = _LEAF_FLAGS | _LEAF_ENTRY | fragment << _FRAGMENT_SHIFT
    if address_space is AddressSpace.SYS:
        flags |= _SYSTEM
    if uncached:
        flags |= _GFX12_MTYPE_UC
    if snooped:
        flags |= _SNOOPED
    return physical_address | flags


def page_index(virtual_address: int, level: VmLevel) -> int:
    if not VIRTUAL_ADDRESS_BASE <= virtual_address < VIRTUAL_ADDRESS_LIMIT:
        msg = (
            f"virtual_address must be in [{VIRTUAL_ADDRESS_BASE:#x}, "
            f"{VIRTUAL_ADDRESS_LIMIT:#x}), got {virtual_address:#x}"
        )
        raise ValueError(msg)
    aperture_address = virtual_address - VIRTUAL_ADDRESS_BASE
    return (aperture_address // entry_coverage(level)) % _TABLE_ENTRY_COUNT
