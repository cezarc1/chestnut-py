# TinyELF from renderer/__init__.py, and nv_flags, QMD and NVProgramData from runtime/ops_nv.py, here without
# the tensor, scheduler and code-generation code those modules import (_vendor/tinygrad.patch in chestnut).
# Lines that differ from the originals say "chestnut:".
from __future__ import annotations
import ctypes, functools, re, struct
from typing import Any, Generator
from dataclasses import dataclass
from tinygrad.dtype import dtypes, DType, AddrSpace
from tinygrad.helpers import round_up, data64_le, Target, DEV
from tinygrad.runtime.autogen import nv_570, mesa
from tinygrad.runtime.support.elf import elf_loader

nv_gpu = nv_570 # default to 570

SHARED_MEM_WINDOW, LOCAL_MEM_WINDOW = 0x729400000000, 0x729300000000 # set windows addresses to not collide with other allocated buffers

# chestnut: Device.target_for without its fallback, which opens the device and needs the rest of TinyGrad
def target_for(device:str) -> Target:
  if (t:=DEV.target(device.split(':')[0])).arch: return t
  raise RuntimeError(f"no target for {device}: set its arch in DEV")

def sm_version_for(dev:str) -> int: return (t:=target_for(dev)).get("sm_version", dict(sm_89=0x809, sm_100=0xa00, sm_120=0xa04).get(t.arch, 0))

@dataclass
class TinyELF:
  lib: bytes
  name: str
  target: Target
  # tuple of (name, addrspace, dtype, shape), one per arg in the kernel's order. an ALU arg is a value, the rest are buffers
  signature: tuple[tuple[str|None, AddrSpace, DType, tuple], ...]
  profile_key: bytes|None = None

  @staticmethod
  def iter_sig(signature:tuple[tuple[str|None, AddrSpace, DType, tuple], ...], offset:int=0) -> Generator[tuple[int, DType], None, None]:
    for _,a,dt,_ in signature:
      if a is not AddrSpace.ALU: dt = dtypes.uint64 # a buffer is passed by its address
      yield (offset:=round_up(offset, dt.itemsize)), dt
      offset += dt.itemsize

def nv_flags(reg, **kwargs): return functools.reduce(int.__or__, ((getattr(nv_gpu, f"{reg}_{k}_{v}".upper()) if isinstance(v, str) else v) <<
  getattr(nv_gpu, f"{reg}_{k}".upper())[1] for k, v in kwargs.items()), 0)

class QMD:
  fields: dict[str, dict[str, tuple[int, int]]] = {}

  def __init__(self, dev:str, blob:bytearray|None=None):
    self.ver, self.sz = (5, 0x60) if sm_version_for(dev) >= 0xa00 else (3, 0x40)

    # Init fields from module
    if (pref:="NVCEC0_QMDV05_00" if self.ver == 5 else "NVC6C0_QMDV03_00") not in QMD.fields:
      QMD.fields[pref] = {**{name[len(pref)+1:]: dt for name,dt in nv_gpu.__dict__.items() if name.startswith(pref) and isinstance(dt, tuple)},
        **{name[len(pref)+1:]+f"_{i}": dt(i) for name,dt in nv_gpu.__dict__.items() for i in range(8) if name.startswith(pref) and callable(dt)}}

    self.mv, self.pref = (bytearray(self.sz * 4) if blob is None else blob), pref
    self.patches:dict[int, UOp] = {}

  def read(self, k:str) -> int:
    hi, lo = QMD.fields[self.pref][k.upper()]
    return (int.from_bytes(self.mv[lo//8:hi//8+1], "little") >> (lo % 8)) & ((1 << (hi - lo + 1)) - 1)

  def write(self, **kwargs:int|UOp):
    for k, v in kwargs.items():
      hi, lo = QMD.fields[self.pref][k.upper()]
      # chestnut: a value is an int; a UOp (patched in at launch) needs the scheduler, which is not copied
      if v >> (hi - lo + 1): raise ValueError(f"{k}={v:#x} does not fit")
      mask, num = ((1 << (hi - lo + 1)) - 1) << (lo % 8), int.from_bytes(self.mv[lo//8:hi//8+1], "little")
      self.mv[lo//8:hi//8+1] = ((num & ~mask) | (v << (lo % 8))).to_bytes(hi//8 - lo//8 + 1, "little")

class NVProgramData:
  def __init__(self, dev:str, obj:TinyELF):
    name, signature, mock, sm = obj.name, obj.signature, target_for(dev).interface == "MOCK", sm_version_for(dev)
    self.constbufs: dict[int, tuple[int, int]] = {0: (0, 0x160)} # dict[constbuf index, tuple[offset in the image, size]]
    self.relocs: list[tuple[int, int, DType, int]] = [] # (byte offset in the image, symbol offset, width, shift) of the program's address
    self.prog_off, self.cbuf_0, sections, relocs = 0, [], list[Any](), list[Any]()
    image:bytes = obj.lib

    # chestnut: NAK when DEV names it; Device.renderer_for opens the renderers, which are not copied
    if (NAK:=target_for(dev).renderer == "NAK"):
      image = obj.lib[ctypes.sizeof(info:=mesa.struct_nak_shader_info.from_buffer_copy(obj.lib)):]
      regs, shmem, lcmem = info.num_gprs, round_up(info.cs.smem_size, 128), round_up(info.slm_size, 16)
    elif mock: image = obj.lib.ljust(round_up(len(obj.lib), 4), b'\x00') # for MOCKGPU the lib is PTX code, not an elf
    else:
      img, sections, relocs = elf_loader(obj.lib, force_section_align=128)
      image = bytes(img)
    prog_sz = len(image)

    if not NAK:
      # For MOCKGPU, the lib is PTX code, so some values are emulated.
      regs, shmem, lcmem, cbuf0_size = 0, 0x400, 0x240, 0x160 if mock else 0
      for sh in sections:
        if sh.name == f".nv.shared.{name}": shmem = round_up(0x400 + sh.header.sh_size, 128)
        if sh.name == f".text.{name}": self.prog_off, prog_sz = sh.header.sh_addr, sh.header.sh_size
        elif m:=re.match(r'\.nv\.constant(\d+)', sh.name): self.constbufs[int(m.group(1))] = (sh.header.sh_addr, sh.header.sh_size)
        elif sh.name.startswith(".nv.info"):
          for typ, param, data in self._parse_elf_info(sh):
            if sh.name == f".nv.info.{obj.name}" and param == 0xa: cbuf0_size = struct.unpack_from("IH", data)[1] # EIATTR_PARAM_CBANK
            elif sh.name == ".nv.info" and param == 0x12: lcmem = struct.unpack_from("II", data)[1] + 0x240 # EIATTR_MIN_STACK_SIZE
            elif sh.name == ".nv.info" and param == 0x2f: regs = struct.unpack_from("II", data)[1] # EIATTR_REGCOUNT

      # These reloc types are CUDA-specific: they all want the program's own address, which is only known once the linear links.
      for apply_image_offset, rel_sym_offset, typ, _ in relocs:
        if typ == 2: self.relocs.append((apply_image_offset, rel_sym_offset, dtypes.uint64, 0)) # R_CUDA_64
        elif typ == 0x38: self.relocs.append((apply_image_offset + 4, rel_sym_offset, dtypes.uint32, 0))
        elif typ == 0x39: self.relocs.append((apply_image_offset + 4, rel_sym_offset, dtypes.uint32, 32))
        else: raise RuntimeError(f"unknown NV reloc {typ}")

      # Minimum cbuf_0 size for driver params: Blackwell needs index 223 (224 entries), older GPUs need index 11 (12 entries)
      min_cbuf0_entries = 224 if sm >= 0xa00 else 12
      self.cbuf_0 = [0] * max(cbuf0_size // 4, min_cbuf0_entries)

    # the arguments follow the driver params in constant buffer 0 in the kernel's order: buffers as 64 bit addresses, vars packed by their width
    self.mock, nvars = mock, sum(a is AddrSpace.ALU for _,a,_,_ in signature)
    if mock: self.cbuf_0[80:82] = [len(signature) - nvars, nvars] # mockgpu reads the arg counts out of cbuf0

    # NOTE: Ensure at least 4KB of space after the program to mitigate prefetch memory faults.
    self.image = image.ljust(round_up(len(image), 0x1000) + 0x1000, b'\x00')
    # constant buffer 0 holds the driver params and every argument after them, and starts 256 aligned like all constant buffers
    self.kernargs_size:int = round_up(max(self.constbufs[0][1], len(self.cbuf_0) * 4 + len(signature) * 8), 256)

    self.slm = round_up(lcmem, 32)

    if sm >= 0xa00:
      if not NAK: self.cbuf_0[188:192], self.cbuf_0[223] = [*data64_le(SHARED_MEM_WINDOW), *data64_le(LOCAL_MEM_WINDOW)], 0xfffdc0
      qmd = {'qmd_major_version':5, 'qmd_type':nv_gpu.NVCEC0_QMDV05_00_QMD_TYPE_GRID_CTA, 'register_count':regs,
        'shared_memory_size_shifted7':shmem>>7, f'shader_local_memory_{"low" if NAK else "high"}_size_shifted4':self.slm>>4}
    else:
      if not NAK: self.cbuf_0[6:12] = [*data64_le(SHARED_MEM_WINDOW), *data64_le(LOCAL_MEM_WINDOW), *data64_le(0xfffdc0)]
      qmd = {'qmd_major_version':3, 'sm_global_caching_enable':1, 'shared_memory_size':shmem, 'register_count_v':regs,
        f'shader_local_memory_{"low" if NAK else "high"}_size':self.slm}

    smem_cfg = min(shmem_conf * 1024 for shmem_conf in [32, 64, 100] if shmem_conf * 1024 >= shmem) // 4096 + 1

    # the program and constant buffer addresses are patched into a copy of this at exec, everything else is the same for every launch
    self.qmd = QMD(dev)
    self.qmd.write(**qmd, qmd_group_id=0x3f, invalidate_texture_header_cache=1, invalidate_texture_sampler_cache=1,
      invalidate_texture_data_cache=1, invalidate_shader_data_cache=1, api_visible_call_limit=1, sampler_index=1, barrier_count=1,
      cwd_membar_type=nv_gpu.NVC6C0_QMDV03_00_CWD_MEMBAR_TYPE_L1_SYSMEMBAR, constant_buffer_invalidate_0=1, min_sm_config_shared_mem_size=smem_cfg,
      target_sm_config_shared_mem_size=smem_cfg, max_sm_config_shared_mem_size=0x1a, program_prefetch_size=min(prog_sz>>8, 0x1ff),
      sass_version=((sm & 0xf00) >> 4) | (sm & 0xf))
    for i,(_,sz) in self.constbufs.items(): self.qmd.write(**{f'constant_buffer_size_shifted4_{i}': sz, f'constant_buffer_valid_{i}': 1})

    # Registers allocation granularity per warp is 256, warp allocation granularity is 4. Register file size is 65536.
    self.max_threads = ((65536 // round_up(max(1, regs) * 32, 256)) // 4) * 4 * 32

  def _parse_elf_info(self, sh, start_off=0):
    while start_off < sh.header.sh_size:
      typ, param, sz = struct.unpack_from("BBH", sh.content, start_off)
      yield typ, param, sh.content[start_off+4:start_off+sz+4] if typ == 0x4 else sz
      start_off += (sz if typ == 0x4 else 0) + 4
