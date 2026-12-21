import pytest

from chestnut_runtime.amd_vm import (
    AddressSpace,
    VmLevel,
    align_up,
    encode_leaf_entry,
    encode_table_entry,
    entry_coverage,
    index_bits,
    page_index,
)


def test_vm_levels_expose_root_alias_and_hardware_numbers() -> None:
    assert VmLevel.ROOT is VmLevel.PDB2
    assert [(level.name, level.value) for level in VmLevel] == [
        ("ROOT", 0),
        ("PDB1", 1),
        ("PDB0", 2),
        ("PTB", 3),
    ]


@pytest.mark.parametrize(
    ("level", "coverage"),
    [
        (VmLevel.ROOT, 1 << 39),
        (VmLevel.PDB1, 1 << 30),
        (VmLevel.PDB0, 1 << 21),
        (VmLevel.PTB, 1 << 12),
    ],
)
def test_entry_coverage_and_index_width(level: VmLevel, coverage: int) -> None:
    assert entry_coverage(level) == coverage
    assert index_bits(level) == 9


@pytest.mark.parametrize(
    ("level", "physical_address"),
    [
        (VmLevel.ROOT, 0x0080_0000_0000),
        (VmLevel.PDB1, 0x0000_4000_0000),
        (VmLevel.PDB0, 0x0000_0020_0000),
        (VmLevel.PTB, 0x0000_0000_1000),
    ],
)
def test_cached_physical_leaf_entries(level: VmLevel, physical_address: int) -> None:
    assert encode_leaf_entry(physical_address, level) == (physical_address | 0x8000_0000_0000_0071)


def test_uncached_leaf_uses_gfx12_mtype_three() -> None:
    assert encode_leaf_entry(0x2000, VmLevel.PTB, uncached=True) == (0x80C0_0000_0000_0071 | 0x2000)


def test_system_leaf_sets_system_bit() -> None:
    assert (
        encode_leaf_entry(
            0x3000,
            VmLevel.PTB,
            address_space=AddressSpace.SYS,
        )
        == 0x8000_0000_0000_0073 | 0x3000
    )


def test_snooped_system_leaf_sets_snoop_bit() -> None:
    assert (
        encode_leaf_entry(
            0x4000,
            VmLevel.PTB,
            address_space=AddressSpace.SYS,
            snooped=True,
        )
        == 0x8000_0000_0000_0077 | 0x4000
    )


def test_snooping_is_independent_of_address_space() -> None:
    assert encode_leaf_entry(0x5000, VmLevel.PTB, snooped=True) == (0x8000_0000_0000_0075 | 0x5000)


def test_all_leaf_flags_compose_without_overlapping_address_bits() -> None:
    assert (
        encode_leaf_entry(
            0x6000,
            VmLevel.PTB,
            address_space=AddressSpace.SYS,
            uncached=True,
            snooped=True,
            fragment=31,
        )
        == 0x80C0_0000_0000_0FF7 | 0x6000
    )


def test_table_entry_is_only_physical_address_and_valid_bit() -> None:
    entry = encode_table_entry(0x1234_5000)

    assert entry == 0x1234_5001
    assert entry & (1 << 63) == 0


def test_table_entry_accepts_highest_aligned_physical_address() -> None:
    assert encode_table_entry((1 << 44) - 0x1000) == 0x0FFF_FFFF_F001


@pytest.mark.parametrize("fragment", [-1, 32])
def test_fragment_outside_five_bit_range_is_rejected(fragment: int) -> None:
    with pytest.raises(ValueError, match="fragment must be in"):
        encode_leaf_entry(0x1000, VmLevel.PTB, fragment=fragment)


@pytest.mark.parametrize("physical_address", [-1, 1 << 44, (1 << 44) + 0x1000])
def test_table_entry_rejects_physical_address_outside_44_bits(
    physical_address: int,
) -> None:
    with pytest.raises(ValueError, match="physical_address must be in"):
        encode_table_entry(physical_address)


def test_leaf_entry_rejects_physical_address_at_limit() -> None:
    with pytest.raises(ValueError, match="physical_address must be in"):
        encode_leaf_entry(1 << 44, VmLevel.PTB)


def test_table_entry_rejects_misaligned_physical_address() -> None:
    with pytest.raises(ValueError, match="aligned to 0x1000"):
        encode_table_entry(0x1001)


@pytest.mark.parametrize(
    ("level", "physical_address"),
    [
        (VmLevel.ROOT, (1 << 39) + 0x1000),
        (VmLevel.PDB1, (1 << 30) + 0x1000),
        (VmLevel.PDB0, (1 << 21) + 0x1000),
        (VmLevel.PTB, 0x1001),
    ],
)
def test_leaf_entry_requires_alignment_to_its_coverage(
    level: VmLevel,
    physical_address: int,
) -> None:
    with pytest.raises(ValueError, match="must be aligned"):
        encode_leaf_entry(physical_address, level)


def test_page_indexes_select_independent_nine_bit_fields() -> None:
    virtual_address = 0x2000_0000_0000 | (1 << 39) | (2 << 30) | (3 << 21) | (4 << 12) | 0xABC

    assert page_index(virtual_address, VmLevel.ROOT) == 1
    assert page_index(virtual_address, VmLevel.PDB1) == 2
    assert page_index(virtual_address, VmLevel.PDB0) == 3
    assert page_index(virtual_address, VmLevel.PTB) == 4


def test_page_index_selects_pdb1_after_the_root_field() -> None:
    virtual_address = 0x7154_0000_0000

    assert page_index(virtual_address, VmLevel.ROOT) == 162
    assert page_index(virtual_address, VmLevel.PDB1) == 336
    assert page_index(virtual_address, VmLevel.PDB0) == 0
    assert page_index(virtual_address, VmLevel.PTB) == 0


def test_page_indexes_handle_vm_aperture_boundaries() -> None:
    highest_address = (1 << 48) - 1
    for level in VmLevel:
        assert page_index(0x2000_0000_0000, level) == 0
    assert [page_index(highest_address, level) for level in VmLevel] == [447, 511, 511, 511]


@pytest.mark.parametrize("virtual_address", [0x1FFF_FFFF_FFFF, 1 << 48])
def test_page_index_rejects_address_outside_gfx1200_vm_aperture(
    virtual_address: int,
) -> None:
    with pytest.raises(ValueError, match="virtual_address must be in"):
        page_index(virtual_address, VmLevel.PTB)


@pytest.mark.parametrize(
    ("value", "alignment", "expected"),
    [
        (0, 1 << 12, 0),
        (1, 1 << 12, 1 << 12),
        (1 << 12, 1 << 12, 1 << 12),
        ((1 << 12) + 1, 1 << 12, 2 << 12),
        (0x7100_0000_4000, 1 << 21, 0x7100_0020_0000),
        (7, 1, 7),
    ],
)
def test_align_up_rounds_to_power_of_two_multiples(
    value: int, alignment: int, expected: int
) -> None:
    assert align_up(value, alignment) == expected
