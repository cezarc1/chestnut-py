"""The card's two falcon processors, the GSP's and SEC2's: reset, loading a ucode and starting it.

Their registers, with the names NVIDIA's open-gpu-kernel-modules (570.190) gives them, are
offsets from each falcon's base. Every access is a register of ``NvCard`` (one dword on the
control pipe), and every wait is bounded by the card's ``NvDeadline``.
"""

from collections.abc import Callable
from typing import Final

from chestnut_runtime.nv_card import U32_MASK, NvCard
from chestnut_runtime.nv_firmware import HsLoadParameters

# Falcons -----------------------------------------------------------------------------------
GSP_FALCON: Final = 0x110000
SEC2_FALCON: Final = 0x840000
NV_PGSP_FALCON_ENGINE: Final = 0x1103C0
NV_PSEC_FALCON_ENGINE: Final = 0x8403C0
FALCON_MAILBOX0: Final = 0x040
FALCON_MAILBOX1: Final = 0x044
FALCON_OS: Final = 0x080
FALCON_RM: Final = 0x084
FALCON_HWCFG2: Final = 0x0F4
HWCFG2_RISCV: Final = 1 << 10
HWCFG2_MEM_SCRUBBING: Final = 1 << 12
FALCON_CPUCTL: Final = 0x100
CPUCTL_STARTCPU: Final = 1 << 1
CPUCTL_HALTED: Final = 1 << 4
CPUCTL_ALIAS_EN: Final = 1 << 6
FALCON_BOOTVEC: Final = 0x104
FALCON_DMACTL: Final = 0x10C
FALCON_DMATRFBASE: Final = 0x110
FALCON_DMATRFMOFFS: Final = 0x114
FALCON_DMATRFCMD: Final = 0x118
DMATRFCMD_FULL: Final = 1 << 0
DMATRFCMD_IDLE: Final = 1 << 1
DMATRFCMD_SEC_SHIFT: Final = 2
DMATRFCMD_IMEM: Final = 1 << 4
DMATRFCMD_SIZE_256B: Final = 6 << 8
FALCON_DMATRFFBOFFS: Final = 0x11C
FALCON_DMATRFBASE1: Final = 0x128
FALCON_CPUCTL_ALIAS: Final = 0x130
FBIF_TRANSCFG_0: Final = 0x600
TRANSCFG_TARGET_MASK: Final = 0x3
TRANSCFG_MEM_TYPE_PHYSICAL: Final = 1 << 2
FBIF_CTL: Final = 0x624
FBIF_CTL_ALLOW_PHYS_NO_CTX: Final = 1 << 7
FALCON2_MOD_SEL: Final = 0x1180
MOD_SEL_ALGO_RSA3K: Final = 1
FALCON2_BROM_CURR_UCODE_ID: Final = 0x1198
FALCON2_BROM_ENGIDMASK: Final = 0x119C
FALCON2_BROM_PARAADDR_0: Final = 0x1210
RISCV_CPUCTL: Final = 0x1388
RISCV_CPUCTL_ACTIVE_STAT: Final = 1 << 7
RISCV_BCR_CTRL: Final = 0x1668
BCR_CTRL_VALID: Final = 1 << 0
BCR_CTRL_CORE_SELECT_RISCV: Final = 1 << 4
BCR_CTRL_BRFETCH: Final = 1 << 8
DMA_BLOCK: Final = 0x100
_BASE1_MASK = 0x1FF


class NvFalcon:
    """One of the card's falcon processors: the GSP's or SEC2's."""

    def __init__(self, card: NvCard, base: int, engine_reset: int, name: str) -> None:
        self.card, self.base, self.engine_reset, self.name = card, base, engine_reset, name

    def read(self, offset: int) -> int:
        return self.card.read(self.base + offset)

    def write(self, offset: int, value: int) -> None:
        self.card.write(self.base + offset, value)

    def poll(self, offset: int, done: Callable[[int], bool], what: str) -> int:
        return self.card.poll(self.base + offset, done, f"{self.name}: {what}")

    def reset(self, *, riscv: bool = False) -> None:
        """Reset the engine, wait for its memory to be scrubbed, and pick its core."""
        self.card.write(self.engine_reset, 1)
        self.card.sleep(0.1)
        self.card.write(self.engine_reset, 0)
        self.poll(FALCON_HWCFG2, lambda v: not v & HWCFG2_MEM_SCRUBBING, "memory scrubbing")
        if riscv:
            self.write(RISCV_BCR_CTRL, BCR_CTRL_CORE_SELECT_RISCV | BCR_CTRL_BRFETCH)
        elif self.read(FALCON_HWCFG2) & HWCFG2_RISCV:
            self.write(RISCV_BCR_CTRL, 0)
            self.poll(RISCV_BCR_CTRL, lambda v: bool(v & BCR_CTRL_VALID), "falcon core select")
            self.write(FALCON_RM, self.card.chip_id)

    def disable_context_requirement(self) -> None:
        self.card.modify(self.base + FBIF_CTL, 0, FBIF_CTL_ALLOW_PHYS_NO_CTX)
        self.write(FALCON_DMACTL, 0)

    def _dma(self, command: int, *, dest: int, card_offset: int, source: int, size: int) -> None:
        not_full = "DMA queue full"
        self.poll(FALCON_DMATRFCMD, lambda v: not v & DMATRFCMD_FULL, not_full)
        self.write(FALCON_DMATRFBASE, (source >> 8) & U32_MASK)
        self.write(FALCON_DMATRFBASE1, (source >> 40) & _BASE1_MASK)
        for done in range(0, size, DMA_BLOCK):
            self.poll(FALCON_DMATRFCMD, lambda v: not v & DMATRFCMD_FULL, not_full)
            self.write(FALCON_DMATRFMOFFS, dest + done)
            self.write(FALCON_DMATRFFBOFFS, card_offset + done)
            self.write(FALCON_DMATRFCMD, command)
        self.poll(FALCON_DMATRFCMD, lambda v: bool(v & DMATRFCMD_IDLE), "DMA did not complete")

    def load_hs(self, image: int, load: HsLoadParameters, *, mailbox: int | None) -> None:
        """Copy a heavy-secure ucode at card offset ``image`` in and set up its boot ROM.

        Leaves the falcon ready to start; ``start`` runs it.
        """
        self.disable_context_requirement()
        self.card.modify(
            self.base + FBIF_TRANSCFG_0, TRANSCFG_TARGET_MASK, TRANSCFG_MEM_TYPE_PHYSICAL
        )
        code = DMATRFCMD_SIZE_256B | DMATRFCMD_IMEM | (1 << DMATRFCMD_SEC_SHIFT)
        self._dma(
            code,
            dest=load.imem_phys,
            card_offset=load.imem_virt,
            source=image + load.code_offset - load.imem_virt,
            size=load.imem_size,
        )
        self._dma(
            DMATRFCMD_SIZE_256B,
            dest=load.dmem_phys,
            card_offset=load.dmem_virt,
            source=image + load.data_offset - load.dmem_virt,
            size=load.dmem_size,
        )
        self.write(FALCON2_BROM_PARAADDR_0, load.pkc_offset)
        self.write(FALCON2_BROM_ENGIDMASK, load.engine_mask)
        self.write(FALCON2_BROM_CURR_UCODE_ID, load.ucode_id & 0xFF)
        self.write(FALCON2_MOD_SEL, MOD_SEL_ALGO_RSA3K)
        self.write(FALCON_BOOTVEC, load.imem_virt)
        if mailbox is not None:
            self.set_mailbox(mailbox)

    def set_mailbox(self, value: int) -> None:
        self.write(FALCON_MAILBOX0, value & U32_MASK)
        self.write(FALCON_MAILBOX1, value >> 32)

    def mailbox(self) -> tuple[int, int]:
        return self.read(FALCON_MAILBOX0), self.read(FALCON_MAILBOX1)

    def start(self) -> None:
        if self.read(FALCON_CPUCTL) & CPUCTL_ALIAS_EN:
            self.write(FALCON_CPUCTL_ALIAS, CPUCTL_STARTCPU)
        else:
            self.write(FALCON_CPUCTL, CPUCTL_STARTCPU)

    def wait_halted(self, what: str) -> int:
        return self.poll(FALCON_CPUCTL, lambda v: bool(v & CPUCTL_HALTED), what)
