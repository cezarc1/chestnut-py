"""Retail names of NVIDIA cards, by PCI device ID: what ``chestnut-smi`` and PyTorch call a card.

The desktop GeForce RTX cards of the three families ``supported_card`` lets in, as the public
PCI ID database (pci.ids, 2026.12.20) names them; engineering samples are left out. Only the
RTX 4090's name was checked against a card in the dock. A name here says what the card is, not
that it boots (``nv_boot_shared.refuse_unbootable`` decides that). Data only: nothing is
imported, so ``chestnut-smi`` can name a card without loading the NVIDIA compute path.
"""

from typing import Final

NV_CARD_NAMES: Final = {
    # Ampere, the RTX 30 series
    0x2203: "3090 Ti",
    0x2204: "3090",
    0x2205: "3080 Ti 20GB",
    0x2206: "3080",
    0x2207: "3070 Ti",
    0x2208: "3080 Ti",
    0x220A: "3080 12GB",
    0x2216: "3080 Lite Hash Rate",
    0x2414: "3060 Ti",
    0x2482: "3070 Ti",
    0x2484: "3070",
    0x2486: "3060 Ti",
    0x2487: "3060",
    0x2488: "3070 Lite Hash Rate",
    0x2489: "3060 Ti Lite Hash Rate",
    0x248C: "3070 Ti",
    0x248D: "3070",
    0x248E: "3060 Ti",
    0x24C7: "3060 8GB",
    0x24C8: "3070 GDDR6X",
    0x24C9: "3060 Ti GDDR6X",
    0x2501: "3060",
    0x2503: "3060",
    0x2504: "3060 Lite Hash Rate",
    0x2507: "3050",
    0x2508: "3050 OEM",
    0x2509: "3060 12GB Rev. 2",
    0x2544: "3060",
    0x2582: "3050 8GB",
    0x2583: "3050 4GB",
    0x2584: "3050 6GB",
    # Ada, the RTX 40 series
    0x2682: "4090 Ti",
    0x2684: "4090",
    0x2685: "4090 D",
    0x2687: "4080",
    0x2689: "4070 Ti SUPER",
    0x2702: "4080 SUPER",
    0x2703: "4080 SUPER",
    0x2704: "4080",
    0x2705: "4070 Ti SUPER",
    0x2709: "4070",
    0x2782: "4070 Ti",
    0x2783: "4070 SUPER",
    0x2786: "4070",
    0x2788: "4060 Ti",
    0x2803: "4060 Ti",
    0x2805: "4060 Ti 16GB",
    0x2808: "4060",
    0x2882: "4060",
    # Blackwell, the RTX 50 series
    0x2B85: "5090",
    0x2B87: "5090 D",
    0x2B8C: "5090 D V2",
    0x2C02: "5080",
    0x2C05: "5070 Ti",
    0x2C09: "5070",
    0x2D04: "5060 Ti",
    0x2D05: "5060",
    0x2D83: "5050",
    0x2F02: "5070 SUPER",
    0x2F04: "5070",
    0x2F06: "5060",
}


def nv_card_name(device_id: int) -> str:
    """Name an NVIDIA card: its retail name when the table has it, else its device ID."""
    name = NV_CARD_NAMES.get(device_id)
    if name is None:
        return f"NVIDIA card (device 0x{device_id:04X})"
    return f"NVIDIA GeForce RTX {name}"
