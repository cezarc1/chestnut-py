"""Which cards Chestnut lets in, and the words every tool uses to refuse any other.

``chestnut_pci`` finds whatever display card is in the dock; knowing which cards are let in
belongs here. The rule is by family, not by tested card: an AMD card (RDNA3 or later) or an
NVIDIA card (Ampere, the RTX 30 series, or later). Two cards have been tested and are
supported: the AMD Radeon RX 9060 (gfx1200) and the NVIDIA GeForce RTX 4090.

Both checks here read only the PCI IDs, before anything is written to the card. They are the
first of two: each vendor's boot then reads the chip itself and says what it cannot start yet.

- **AMD**: ``MemoryContext.open`` passes ``refuse_unsupported_card`` to ``open_pci_endpoint``,
  which lets any AMD card in. ``amd_boot`` then reads the card's IP discovery table; it carries
  firmware and register tables for gfx1200 only, and names any other chip it finds.
- **NVIDIA**: ``chestnut-smi`` and ``nv_context.NvContext`` use
  ``refuse_unsupported_telemetry_card``; PyTorch reaches the card through
  ``card_context.open_card_context`` after ``MemoryContext.open`` refuses it. Device IDs from
  ``NVIDIA_FIRST_AMPERE_DEVICE_ID`` up are let in. ``nv_boot_shared.refuse_unbootable`` then
  reads the chip's architecture: Ada cards (the RTX 40 series) boot, since they share the
  RTX 4090's loaders, firmware signature and kernel target; Ampere and Blackwell cards stop
  there with what their boot still needs.

Why NVIDIA support is per family (the memory trick). Over USB 3 the only memory the card and
the Mac share is the dock's 512 KB. NVIDIA's firmware boot expects host memory for two message
queues (about 580 KB at their default size) and a 64 MB firmware image, so it does not fit as
is. ``nv_dock_layout`` makes it fit: it asks the firmware for two 72 KB queues that sit in the
dock's memory, and streams the image through a ring of 16 KB slots that the host refills while
the card's loader reads (``chestnut_pci.sram_ring``). That was proven against the Ada loaders.
A family with different loaders (Ampere), or one that boots through FSP instead of loaders
(Blackwell), needs the same proof on a card before it is switched on.

Older NVIDIA cards are refused. A GeForce RTX 2080 Ti (Turing) was tried in the dock:
its PCIe link never came up, so nothing here ever reached it, and TinyGrad's driver, which the
NVIDIA compute path is built on, names no family before Ampere.
"""

from typing import TYPE_CHECKING

from chestnut_pci.errors import ChestnutError
from chestnut_pci.pci import PciRollbackError

if TYPE_CHECKING:
    from chestnut_pci.pci import PciBdf
    from chestnut_pci.usb_session import PciIdentity

AMD_VENDOR_ID = 0x1002
NVIDIA_VENDOR_ID = 0x10DE
SUPPORTED_CARD = "AMD Radeon RX 9060 (gfx1200)"
TELEMETRY_CARD = "NVIDIA GeForce RTX 4090"
# The RTX 30 series starts here (GA102). Turing's last consumer cards sit below, at 0x21xx.
NVIDIA_FIRST_AMPERE_DEVICE_ID = 0x2200
UNSUPPORTED_CARD_ADVICE = (
    "Put an AMD card (RDNA3 or later) or an NVIDIA card (Ampere, the RTX 30 series, or later) "
    f"in the dock. Tested: the {SUPPORTED_CARD} and the {TELEMETRY_CARD}. An NVIDIA card also "
    "gives telemetry in `chestnut-smi` and runs CUDA kernels through "
    "`chestnut_runtime.nv_context.NvContext`. "
    "Other cards are refused before anything is written to them."
)

# With the article each name takes when read aloud.
_VENDOR_NAMES = {0x10DE: "an NVIDIA", 0x8086: "an Intel"}


def _describe_card(identity: "PciIdentity") -> str:
    ids = f"(vendor 0x{identity.vendor_id:04X}, device 0x{identity.device_id:04X})"
    name = _VENDOR_NAMES.get(identity.vendor_id)
    if name is None:
        return f"a card from vendor 0x{identity.vendor_id:04X} {ids}"
    return f"{name} card {ids}"


def unsupported_card_text(bdf: "PciBdf", identity: "PciIdentity") -> str:
    """Say which card is in the dock, where, and which cards Chestnut needs instead."""
    ids = f"(vendor 0x{identity.vendor_id:04X}, device 0x{identity.device_id:04X})"
    if is_telemetry_card(identity):
        return (
            f"The card in the dock is an NVIDIA card {ids} at {bdf}. This context is the AMD "
            "card's; PyTorch opens this card through "
            "`chestnut_runtime.open_card_context`, CUDA kernels run on it through "
            "`chestnut_runtime.nv_context.NvContext`, and `chestnut-smi` reads its telemetry."
        )
    return (
        f"The card in the dock is {_describe_card(identity)} at {bdf}, which Chestnut does "
        "not support: it needs an AMD card (RDNA3 or later) or an NVIDIA card (Ampere, the "
        "RTX 30 series, or later)."
    )


def is_supported_vendor(identity: "PciIdentity") -> bool:
    return identity.vendor_id == AMD_VENDOR_ID


def is_telemetry_card(identity: "PciIdentity") -> bool:
    """Whether this is an NVIDIA card of the Ampere family or later, by its PCI device ID."""
    return (
        identity.vendor_id == NVIDIA_VENDOR_ID
        and identity.device_id >= NVIDIA_FIRST_AMPERE_DEVICE_ID
    )


class UnsupportedCardError(ChestnutError):
    """The card in the dock is not one Chestnut drives; it was left as it was found."""

    def __init__(self, bdf: "PciBdf", identity: "PciIdentity") -> None:
        self.bdf = bdf
        self.identity = identity
        super().__init__(
            f"{unsupported_card_text(bdf, identity)} The card was left as it was found."
        )


def refuse_unsupported_card(bdf: "PciBdf", identity: "PciIdentity") -> None:
    """Raise ``UnsupportedCardError`` for a card from any vendor but AMD."""
    if not is_supported_vendor(identity):
        raise UnsupportedCardError(bdf, identity)


def refuse_unsupported_telemetry_card(bdf: "PciBdf", identity: "PciIdentity") -> None:
    """Raise ``UnsupportedCardError`` for any card but an NVIDIA Ampere or later one."""
    if not is_telemetry_card(identity):
        raise UnsupportedCardError(bdf, identity)


def unsupported_card_in(error: BaseException) -> UnsupportedCardError | None:
    """Return the refusal behind ``error``, looking through a rollback that also failed."""
    if isinstance(error, PciRollbackError):
        error = error.setup_error
    return error if isinstance(error, UnsupportedCardError) else None
