"""Kernels on the booted card: their upload, and launches built on the host, chained.

``NvLauncher`` is ``NvCompute`` that also loads kernels and builds their launches, as TinyGrad's
``nv_build_program`` and ``nv_qmd`` do: the cubin ``nv_kernels.compile_kernel`` gives is read by
TinyGrad's loader (``NVProgramData``), its relocations patched and its image uploaded; ``pack``
builds constants buffer 0 (the sizes nvcc's kernels read, then the arguments where their kinds
put them) and TinyGrad's launch block, and ``program`` is the pushbuffer that starts a chain of
them; ``nv_queue`` lays them out as one chain and sends it.

A kernel with no declared kinds (``nv_kernels.amd_kernel``: AMD kernel text) takes its
parameters as one block of bytes, the AMD packer's, copied as they are to where nvcc's own
parameter records start; ``amd_geometry`` turns AMD's thread counts into a grid and a block.

A launch is finished only when its launch block's own completion value is in card memory; the
host engine's release can come first (design, "What the card taught us"). In a chain only the
last block releases: when its value is there, every launch before it has run (the queue probe,
2026-12-20, 64 of 64).
"""

import math
import struct
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Final

from chestnut_runtime.nv_compute import NvAlloc, NvCompute, NvLaunchError, hi_lo, nvm
from chestnut_runtime.nv_kernels import KERNELS, NvKernelSource, NvParam, compile_kernel
from chestnut_runtime.nv_tg_card import NvTgCard
from chestnut_runtime.nv_tg_requests import round_up
from chestnut_runtime.nv_tinygrad import load

_g = load("tinygrad.runtime.autogen.nv_570")
_program = load("tinygrad.runtime.support.nv.program")
_elf = load("tinygrad.runtime.support.elf")
_dtype = load("tinygrad.dtype")
_TARGET = load("tinygrad.helpers").Target("NV", "CC", "sm_89")  # the RTX 4090

# Invalidate the instruction, data and constant caches (NVC6C0_INVALIDATE_SHADER_CACHES_NO_WFI).
INVALIDATE: Final = 0x1011
_MAX_THREADS: Final = 1024  # in a block, on sm_89
# A block's z runs up to 64 (its x and y up to 1,024, which the thread limit already holds); a
# grid's x up to 2**31 - 1 and its y and z up to 65,535 (CUDA's limits for compute capability
# 8.9; the launch block's grid height and depth are 16 bits wide).
_BLOCK_Z_MOST: Final = 64
_GRID_MOST: Final = (2**31 - 1, 0xFFFF, 0xFFFF)
# nvcc's kernels read blockDim at c[0x0][0x0..0x8] and gridDim at c[0x0][0xc..0x14]; TinyGrad's own
# kernels never do, so its launch leaves them 0. Found on the card: only 256 of 1,024 were written.
_SIZES = struct.Struct("<6I")
_PARAM = {  # TinyGrad's signature entry for each kind of parameter, and its struct format
    NvParam.PTR: (_dtype.AddrSpace.GLOBAL, _dtype.dtypes.uint8, "<Q"),
    NvParam.U32: (_dtype.AddrSpace.ALU, _dtype.dtypes.uint32, "<I"),
    NvParam.I32: (_dtype.AddrSpace.ALU, _dtype.dtypes.int32, "<i"),
}
LAUNCH_VALUE: Final = 0x0F110000  # | the ring position, so each flush's value differs
# A launch block's pointers (SEND_PCAS_A, a dependent's) are its address >> 8; its constants
# buffers are 256-aligned as TinyGrad places them (hcq2.assemble).
_ALIGN: Final = 0x100
_KPARAM_INFO: Final = 0x17  # EIATTR_KPARAM_INFO: one record per parameter, in .nv.info.<entry>
_MAX_THREADS_INFO: Final = 0x05  # EIATTR_MAX_THREADS: the launch bound, <x, y, z u32>
_BOUND = struct.Struct("<3I")
_VALUE: Final = 4  # EIATTR_FORMAT_SVAL: an .nv.info entry that carries a value
_ENTRY = struct.Struct("<BBH")  # an .nv.info entry: format, attribute, size of its value
_RECORD = struct.Struct("<IHHI")  # a parameter's value: index, ordinal, offset, flags
LAUNCH_TIMEOUT_S = 30.0
Grid = tuple[int, int, int]
Block = tuple[int, int, int]


@dataclass(frozen=True, slots=True)
class NvCubin:
    """A compiled kernel, checked: its bytes and what nvcc recorded in ``.nv.info.<entry>``."""

    cubin: bytes
    params: tuple[tuple[int, int], ...]  # (offset, size) of each parameter, in order
    bound: Block | None  # the block's most threads in x, y, z (EIATTR_MAX_THREADS), if set

    @property
    def launch_bound(self) -> int:
        """The most threads in a block, 0 when the source sets none."""
        return 0 if self.bound is None else self.bound[0] * self.bound[1] * self.bound[2]

    @property
    def param_bytes(self) -> int:
        """Where the last parameter ends: the length a block of bytes for them must have."""
        return max((offset + size for offset, size in self.params), default=0)


def amd_geometry(global_threads: int, local_threads: int) -> tuple[Grid, Block]:
    """AMD counts a launch's threads, CUDA its blocks: ``global / local`` blocks of ``local``.

    The AMD kernels hard-code their block size in their index arithmetic, so it is kept as is;
    no threads, or a count that is not whole blocks, is refused (``NvLaunchError``).
    """
    if local_threads < 1 or global_threads < 1 or global_threads % local_threads:
        msg = (
            f"{global_threads} threads is not a whole number of blocks of {local_threads} "
            "(AMD's global and local sizes): nothing to launch"
        )
        raise NvLaunchError(msg)
    return (global_threads // local_threads, 1, 1), (local_threads, 1, 1)


def _known(kernel: str | NvKernelSource) -> NvKernelSource:
    """Return a packaged kernel by its name, or a caller's own; one with no source is packaged."""
    known = KERNELS.get(kernel) if isinstance(kernel, str) else kernel
    if known is None or (not known.source and KERNELS.get(known.name) != known):
        name = kernel if isinstance(kernel, str) else kernel.name
        msg = f"{name} is not a known kernel (a kernel of your own needs its source)"
        raise NvLaunchError(msg)
    return known


def _refuse_arguments(kernel: NvKernelSource, args: Sequence[int] | bytes) -> None:
    """Refuse bytes for a kernel that declares kinds, ints for one that does not, wrong ints."""
    name, params = kernel.name, kernel.params
    if isinstance(args, bytes) == bool(params):
        msg = (
            f"{name} declares its parameters' kinds: pass them as ints"
            if params
            else f"{name} takes its parameters as one block of bytes"
        )
        raise NvLaunchError(msg)
    if isinstance(args, bytes):
        return  # its length is judged against nvcc's records, once compiled
    if len(args) != len(params):
        msg = f"{name} takes {len(params)} arguments, got {len(args)}"
        raise NvLaunchError(msg)
    try:
        for param, value in zip(params, args, strict=True):
            struct.pack(_PARAM[param][2], value)
    except struct.error as error:
        msg = f"{name}: arguments {list(args)}: {error}"
        raise NvLaunchError(msg) from error


def _signature(params: Sequence[NvParam]) -> tuple[tuple[str, Any, Any, tuple[()]], ...]:
    """Return TinyGrad's signature for parameters of these kinds."""
    return tuple((f"arg{i}", *_PARAM[p][:2], ()) for i, p in enumerate(params))


def _compiled(name: str, info: bytes) -> tuple[list[tuple[int, int]], Block | None]:
    """Return the (offset, size) of each parameter nvcc compiled, and the launch bound if any.

    Read from ``.nv.info.<entry>``. Each entry is <format u8, attribute u8, size u16>, followed by
    ``size`` bytes when the format is 4 (a value). A parameter's value is <index u32, ordinal u16,
    offset u16, flags u32>, its size in bytes in the flags' top 14 bits. Read off fill_affine's and
    gemm_f32_plain's cubins (flags 0x0011F000 for 4 bytes, 0x0021F000 for 8), last parameter
    first. The launch bound's value is the block's most threads in x, y and z (64, 1, 1 for
    ``__launch_bounds__(64)``); the threads in a block may not pass their product.
    """
    where, found, at, bound = f"nvcc's parameter records (.nv.info.{name})", {}, 0, None
    while at < len(info):  # each step must stay inside: the walk ends exactly at the end
        whole = at + _ENTRY.size <= len(info)
        form, attribute, size = _ENTRY.unpack_from(info, at) if whole else (0, 0, 0)
        step = _ENTRY.size + (size if form == _VALUE else 0)
        if not whole or at + step > len(info):
            msg = f"{name}: {where} are cut short at byte {at}"
            raise NvLaunchError(msg)
        if form == _VALUE and attribute == _KPARAM_INFO:
            if size != _RECORD.size:
                msg = f"{name}: {where}: the record at byte {at} holds {size} bytes, not 12"
                raise NvLaunchError(msg)
            _index, ordinal, offset, flags = _RECORD.unpack_from(info, at + _ENTRY.size)
            if ordinal in found:
                msg = f"{name}: {where} hold two records for parameter {ordinal}"
                raise NvLaunchError(msg)
            found[ordinal] = (offset, flags >> 18)
        if form == _VALUE and attribute == _MAX_THREADS_INFO:
            bound = (at, info[at + _ENTRY.size : at + step])
        at += step
    if bound is not None and len(bound[1]) != _BOUND.size:  # judged once the walk is whole
        msg = f"{name}: {where}: the launch bound at byte {bound[0]} holds {len(bound[1])} bytes"
        raise NvLaunchError(msg + ", not 12")
    params: list[tuple[int, int]] = [found[ordinal] for ordinal in sorted(found)]
    if bound is None:
        return params, None
    x, y, z = _BOUND.unpack(bound[1])
    return params, (int(x), int(y), int(z))


def checked_cubin(kernel: NvKernelSource) -> NvCubin:
    """Compile ``kernel`` (or take it from the cache); refuse it unless it matches its declaration.

    TinyGrad's loader takes a missing entry's code to start at 0, and places the arguments from
    the declared kinds alone: the entry must exist and nvcc's parameter records must agree in
    count, offset and size (a ``U32`` and an ``I32``, or a pointer and any 8-byte value, look
    the same to this). A kernel that declares no kinds takes a block of bytes, whose length the
    launch checks against the records. Nothing goes to the card.
    """
    name, cubin = kernel.name, compile_kernel(kernel)
    sections = {section.name: bytes(section.content) for section in _elf.elf_loader(cubin)[1]}
    if f".text.{name}" not in sections:
        msg = f'{name}: the compiled source defines no entry "{name}" (extern "C")'
        raise NvLaunchError(msg)
    signature = _signature(kernel.params)
    declared = [(int(at), dt.itemsize) for at, dt in _program.TinyELF.iter_sig(signature)]
    compiled, bound = _compiled(name, sections.get(f".nv.info.{name}", b""))
    if kernel.params and compiled != declared:
        kinds = [str(param) for param in kernel.params]
        msg = (
            f"{name}: the declared parameters {kinds} take (offset, size) {declared}; "
            f"the compiled kernel's are {compiled}"
        )
        raise NvLaunchError(msg)
    return NvCubin(cubin, tuple(compiled), bound)


def write_address(qmd: Any, field: str, address: int, suffix: str = "") -> None:  # noqa: ANN401
    """Split ``address`` over a launch block's ``<field>_lower`` and ``<field>_upper``."""
    high, low = hi_lo(address)
    qmd.write(**{f"{field}_lower{suffix}": low, f"{field}_upper{suffix}": high})


@dataclass(frozen=True, slots=True)
class NvPacked:
    """One launch built on the host: its launch block, and its constants buffer 0 to follow it.

    The launch block has its grid, block, program and every constants buffer but 0 written;
    ``nv_queue.chained`` gives it the place of its own constants, its link to the next or its
    release.
    """

    name: str
    launch_block: bytes
    constants: bytes
    local_bytes: int

    @property
    def constants_at(self) -> int:
        """Where its constants start after its launch block's start: 256-aligned."""
        return round_up(len(self.launch_block), _ALIGN)

    @property
    def slot_bytes(self) -> int:
        """Its share of a flush: the launch block, then its constants, each 256-aligned."""
        return self.constants_at + round_up(len(self.constants), _ALIGN)


@dataclass(frozen=True, slots=True)
class _Kernel:
    """A loaded kernel, as TinyGrad's loader (``NVProgramData``) described it."""

    program: int  # virtual address of the code's entry
    launch_block: bytes  # TinyGrad's template, completed at each launch
    banks: tuple[tuple[int, int], ...]  # (index, address) of every constants buffer but 0
    constants: bytes  # constants buffer 0 with only TinyGrad's driver words written
    arguments: tuple[tuple[int, str], ...]  # (offset in constants buffer 0, struct format)
    parameters: int  # where nvcc's parameters start in constants buffer 0: a byte block goes here
    local_bytes: int


class NvLauncher(NvCompute):
    """``NvCompute`` that also uploads kernels and builds their launches, for ``nv_queue``."""

    def __init__(self, card: NvTgCard, *, timeout_s: float = LAUNCH_TIMEOUT_S) -> None:
        super().__init__(card)
        self._timeout_s = timeout_s  # how long a flush waits for its last completion value
        # By the whole value: two kernels with one name and different text are two kernels.
        self._kernels: dict[NvKernelSource, _Kernel] = {}
        # TinyGrad's NVProgramData and the checked cubin: no card
        self._programs: dict[NvKernelSource, tuple[Any, NvCubin]] = {}
        self._local: NvAlloc | None = None  # for the most any loaded kernel needs, every flush

    # -- kernels -----------------------------------------------------------------------------------
    def _program(self, kernel: NvKernelSource) -> tuple[Any, NvCubin]:
        """Compile (or take from the cache) and read ``kernel``; nothing goes to the card."""
        if kernel not in self._programs:
            checked, signature = checked_cubin(kernel), _signature(kernel.params)
            elf = _program.TinyELF(checked.cubin, kernel.name, _TARGET, signature)
            self._programs[kernel] = _program.NVProgramData("NV", elf), checked
        return self._programs[kernel]

    def load(self, kernel: str | NvKernelSource) -> None:
        """Grow local memory to ``kernel``'s need, then upload it (as nv_build_program does)."""
        self.usable()
        kernel = _known(kernel)
        if kernel in self._kernels:
            return
        (data, _checked), params = self._program(kernel), kernel.params
        need, _per_tpc = self._local_memory(int(data.slm))
        if (old := self._local) is None or old.size < need:
            # Beside the old one: a refusal here changes nothing. An image refused below keeps
            # this buffer, the old one already freed, and leaves the kernel unloaded.
            self._local = self.alloc(need)
            if old is not None:
                self.free(old)
        signature = _signature(params)
        image = bytearray(data.image)
        uploaded = self.alloc(len(image))
        for at, symbol, width, shift in data.relocs:  # the program's own address, patched in
            value = (uploaded.va + symbol) >> shift & ((1 << 8 * width.itemsize) - 1)
            struct.pack_into({4: "<I", 8: "<Q"}[width.itemsize], image, at, value)
        self.poke(uploaded.paddr, bytes(image))
        driver = struct.pack(f"<{len(data.cbuf_0)}I", *data.cbuf_0)
        offsets = (len(driver) + int(at) for at, _ in _program.TinyELF.iter_sig(signature))
        self._kernels[kernel] = _Kernel(
            program=uploaded.va + int(data.prog_off),
            launch_block=bytes(data.qmd.mv),
            banks=tuple(
                (int(j), uploaded.va + int(at)) for j, (at, _) in data.constbufs.items() if j
            ),
            constants=driver.ljust(int(data.kernargs_size), b"\x00"),
            arguments=tuple(zip(offsets, (_PARAM[p][2] for p in params), strict=True)),
            parameters=len(driver),
            local_bytes=int(data.slm),
        )

    def launch_bound(self, kernel: str | NvKernelSource) -> Block | None:
        """Compile (or take from the cache) and read ``kernel``; return its launch bound."""
        return self._program(_known(kernel))[1].bound

    def refuse_launch(
        self,
        kernel: str | NvKernelSource,
        args: Sequence[int] | bytes,
        *,
        grid: tuple[int, int, int],
        block: tuple[int, int, int],
    ) -> None:
        """Raise ``NvLaunchError`` for a launch that cannot run; nothing goes to the card.

        An unknown name, bytes for a kernel that declares kinds and ints for one that declares
        none, a wrong argument count or value, an empty size, more than 1,024 threads in a block,
        a block's z past 64 and a grid past (2**31 - 1, 65,535, 65,535) are refused before the
        kernel is compiled; a source without the entry or whose parameters disagree with the
        declared kinds (``checked_cubin``), a block past the kernel's own limit (what its
        registers allow, as TinyGrad counts them, and its launch bound), and for bytes, a
        length that does not end where nvcc's last parameter does and a block that is not
        exactly the launch bound (or no bound at all), once it is compiled, before it is uploaded.
        """
        kernel = _known(kernel)
        name = kernel.name
        _refuse_arguments(kernel, args)
        threads = math.prod(block)

        def refuse_past(most: int) -> None:
            if min(*grid, *block) < 1 or threads > most:
                msg = f"{name}: block {block} ({threads} threads), grid {grid}; a block runs "
                raise NvLaunchError(msg + f"1 to {most}")

        refuse_past(_MAX_THREADS)  # the card's limit, before anything is compiled
        sizes = [("block", block, "z", block[2], _BLOCK_Z_MOST)]
        sizes += [("grid", grid, *axis) for axis in zip("xyz", grid, _GRID_MOST, strict=True)]
        for what, given, axis, size, most in sizes:
            if size > most:
                msg = f"{name}: {what} {given}: a {what}'s {axis} runs up to {most}"
                raise NvLaunchError(msg)
        data, checked = self._program(kernel)
        # Its own: its registers' limit, and its launch bound (the AMD kernels' block size).
        refuse_past(min(int(data.max_threads), checked.launch_bound or _MAX_THREADS, _MAX_THREADS))
        if isinstance(args, bytes) and len(args) != checked.param_bytes:
            msg = f"{name}: {len(args)} bytes of parameters; nvcc's end at {checked.param_bytes}"
            raise NvLaunchError(msg)
        # AMD kernel text hard-codes its block in its index arithmetic: a smaller block, or the
        # same threads in another shape, would compute part of the answer without an error.
        if isinstance(args, bytes) and checked.bound is None:
            msg = f"{name}: no launch bound in the cubin, so no block it is written for"
            raise NvLaunchError(msg + " (AMD kernel text without chestnut_cuda_compat.cuh?)")
        if isinstance(args, bytes) and block != checked.bound:
            msg = f"{name}: block {block} must be its launch bound {checked.bound}"
            raise NvLaunchError(msg)

    def pack(
        self,
        kernel: str | NvKernelSource,
        args: Sequence[int] | bytes,
        *,
        grid: tuple[int, int, int],
        block: tuple[int, int, int],
    ) -> NvPacked:
        """Return one launch of ``kernel``, built on the host (``nv_queue`` sends it).

        An unknown or unloaded kernel, and anything ``refuse_launch`` refuses, is refused.
        """
        self.usable()
        source = _known(kernel)
        name, loaded = source.name, self._kernels.get(source)
        if loaded is None:
            msg = f"{name} is not loaded"
            raise NvLaunchError(msg)
        self.refuse_launch(source, args, grid=grid, block=block)
        constants = bytearray(loaded.constants)  # every value fits: refuse_launch checked
        _SIZES.pack_into(constants, 0, *block, *grid)
        if isinstance(args, bytes):  # the whole block, as it is; refuse_launch checked its length
            struct.pack_into(f"{len(args)}s", constants, loaded.parameters, args)
        else:
            for (offset, fmt), value in zip(loaded.arguments, args, strict=True):
                struct.pack_into(fmt, constants, offset, value)
        qmd = _program.QMD("NV", bytearray(loaded.launch_block))
        sizes = ("cta_raster_width", "cta_raster_height", "cta_raster_depth")
        qmd.write(**dict(zip(sizes, grid, strict=True)))
        qmd.write(**{f"cta_thread_dimension{i}": size for i, size in enumerate(block)})
        write_address(qmd, "program_address", loaded.program)
        write_address(qmd, "program_prefetch_addr", loaded.program >> 8, "_shifted")
        for index, address in loaded.banks:  # bank 0, its own constants, once it has a place
            write_address(qmd, "constant_buffer_addr", address, f"_{index}")
        return NvPacked(name, bytes(qmd.mv), bytes(constants), loaded.local_bytes)

    def program(self, first: int, local_bytes: int) -> list[int]:
        """Return the pushbuffer that starts the chain whose first launch block is at ``first``.

        Local memory for the most any launch of it needs, the caches invalidated (launch blocks
        and constants are new in card memory), then one ``SEND_PCAS`` for the first block: the
        card starts each dependent itself (TinyGrad's ``NVComputeRenderer.select``).
        """
        per_tpc = self._local_memory(local_bytes)[1]  # load made the buffer large enough
        if (local := self._local) is None:
            msg = "no local memory: no kernel has been loaded"
            raise NvLaunchError(msg)
        prefetch = _g.NVC6C0_SEND_SIGNALING_PCAS2_B_PCAS_ACTION_PREFETCH_SCHEDULE
        words = nvm(1, _g.NVC6C0_SET_SHADER_LOCAL_MEMORY_A, *hi_lo(local.va))
        words += nvm(1, _g.NVC6C0_SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_A, *hi_lo(per_tpc), 0xFF)
        words += nvm(1, _g.NVC6C0_INVALIDATE_SHADER_CACHES_NO_WFI, INVALIDATE)
        words += nvm(1, _g.NVC6C0_SEND_PCAS_A, first >> 8)
        return words + nvm(1, _g.NVC6C0_SEND_SIGNALING_PCAS2_B, prefetch)

    @property
    def timeout_s(self) -> float:
        """How long a flush waits for its last launch's completion value, in seconds."""
        return self._timeout_s

    def _local_memory(self, local_bytes: int) -> tuple[int, int]:
        """TinyGrad's NVComputeRenderer: local memory for every thread the card can hold, by TPC."""
        warps = self._warps_per_sm * self._sms_per_tpc
        per_tpc = round_up(round_up(local_bytes * 32, 0x200) * warps, 0x8000)
        return per_tpc * self._tpcs_per_gpc * self._gpcs, per_tpc
