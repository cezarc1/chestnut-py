# mypy: disable-error-code="empty-body"
from __future__ import annotations
import ctypes
from typing import Literal, TypeAlias
from tinygrad.runtime.support.c import _IO, _IOW, _IOR, _IOWR
from tinygrad.runtime.support import c
dll = c.DLL('libc', 'c', use_errno=True)
size_t: TypeAlias = ctypes.c_uint64
@dll.bind(ctypes.c_void_p, ctypes.c_void_p, size_t, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int64)
def mmap(__addr:ctypes.c_void_p, __len:size_t, __prot:int, __flags:int, __fd:int, __offset:ctypes.c_int64) -> ctypes.c_void_p: ...
@dll.bind(ctypes.c_int32, ctypes.c_void_p, size_t)
def munmap(__addr:ctypes.c_void_p, __len:size_t) -> int: ...
@dll.bind(ctypes.c_int32, ctypes.c_void_p, size_t, ctypes.c_int32)
def madvise(__addr:ctypes.c_void_p, __len:size_t, __advice:int) -> int: ...
@dll.bind(ctypes.c_int32, ctypes.c_void_p, size_t)
def mlock(__addr:ctypes.c_void_p, __len:size_t) -> int: ...
Elf32_Half: TypeAlias = ctypes.c_uint16
Elf64_Half: TypeAlias = ctypes.c_uint16
Elf32_Word: TypeAlias = ctypes.c_uint32
Elf32_Sword: TypeAlias = ctypes.c_int32
Elf64_Word: TypeAlias = ctypes.c_uint32
Elf64_Xword: TypeAlias = ctypes.c_uint64
Elf64_Sxword: TypeAlias = ctypes.c_int64
Elf32_Addr: TypeAlias = ctypes.c_uint32
Elf64_Addr: TypeAlias = ctypes.c_uint64
Elf32_Off: TypeAlias = ctypes.c_uint32
Elf64_Off: TypeAlias = ctypes.c_uint64
Elf32_Section: TypeAlias = ctypes.c_uint16
Elf64_Section: TypeAlias = ctypes.c_uint16
@c.record
class Elf32_Ehdr(c.Struct):
  SIZE = 52
  e_ident: c.Array[ctypes.c_ubyte, Literal[16]]
  e_type: int
  e_machine: int
  e_version: int
  e_entry: int
  e_phoff: int
  e_shoff: int
  e_flags: int
  e_ehsize: int
  e_phentsize: int
  e_phnum: int
  e_shentsize: int
  e_shnum: int
  e_shstrndx: int
Elf32_Ehdr.register_fields([('e_ident', c.Array[ctypes.c_ubyte, Literal[16]], 0), ('e_type', Elf32_Half, 16), ('e_machine', Elf32_Half, 18), ('e_version', Elf32_Word, 20), ('e_entry', Elf32_Addr, 24), ('e_phoff', Elf32_Off, 28), ('e_shoff', Elf32_Off, 32), ('e_flags', Elf32_Word, 36), ('e_ehsize', Elf32_Half, 40), ('e_phentsize', Elf32_Half, 42), ('e_phnum', Elf32_Half, 44), ('e_shentsize', Elf32_Half, 46), ('e_shnum', Elf32_Half, 48), ('e_shstrndx', Elf32_Half, 50)])
@c.record
class Elf64_Ehdr(c.Struct):
  SIZE = 64
  e_ident: c.Array[ctypes.c_ubyte, Literal[16]]
  e_type: int
  e_machine: int
  e_version: int
  e_entry: int
  e_phoff: int
  e_shoff: int
  e_flags: int
  e_ehsize: int
  e_phentsize: int
  e_phnum: int
  e_shentsize: int
  e_shnum: int
  e_shstrndx: int
Elf64_Ehdr.register_fields([('e_ident', c.Array[ctypes.c_ubyte, Literal[16]], 0), ('e_type', Elf64_Half, 16), ('e_machine', Elf64_Half, 18), ('e_version', Elf64_Word, 20), ('e_entry', Elf64_Addr, 24), ('e_phoff', Elf64_Off, 32), ('e_shoff', Elf64_Off, 40), ('e_flags', Elf64_Word, 48), ('e_ehsize', Elf64_Half, 52), ('e_phentsize', Elf64_Half, 54), ('e_phnum', Elf64_Half, 56), ('e_shentsize', Elf64_Half, 58), ('e_shnum', Elf64_Half, 60), ('e_shstrndx', Elf64_Half, 62)])
@c.record
class Elf32_Shdr(c.Struct):
  SIZE = 40
  sh_name: int
  sh_type: int
  sh_flags: int
  sh_addr: int
  sh_offset: int
  sh_size: int
  sh_link: int
  sh_info: int
  sh_addralign: int
  sh_entsize: int
Elf32_Shdr.register_fields([('sh_name', Elf32_Word, 0), ('sh_type', Elf32_Word, 4), ('sh_flags', Elf32_Word, 8), ('sh_addr', Elf32_Addr, 12), ('sh_offset', Elf32_Off, 16), ('sh_size', Elf32_Word, 20), ('sh_link', Elf32_Word, 24), ('sh_info', Elf32_Word, 28), ('sh_addralign', Elf32_Word, 32), ('sh_entsize', Elf32_Word, 36)])
@c.record
class Elf64_Shdr(c.Struct):
  SIZE = 64
  sh_name: int
  sh_type: int
  sh_flags: int
  sh_addr: int
  sh_offset: int
  sh_size: int
  sh_link: int
  sh_info: int
  sh_addralign: int
  sh_entsize: int
Elf64_Shdr.register_fields([('sh_name', Elf64_Word, 0), ('sh_type', Elf64_Word, 4), ('sh_flags', Elf64_Xword, 8), ('sh_addr', Elf64_Addr, 16), ('sh_offset', Elf64_Off, 24), ('sh_size', Elf64_Xword, 32), ('sh_link', Elf64_Word, 40), ('sh_info', Elf64_Word, 44), ('sh_addralign', Elf64_Xword, 48), ('sh_entsize', Elf64_Xword, 56)])
@c.record
class Elf32_Sym(c.Struct):
  SIZE = 16
  st_name: int
  st_value: int
  st_size: int
  st_info: int
  st_other: int
  st_shndx: int
Elf32_Sym.register_fields([('st_name', Elf32_Word, 0), ('st_value', Elf32_Addr, 4), ('st_size', Elf32_Word, 8), ('st_info', ctypes.c_ubyte, 12), ('st_other', ctypes.c_ubyte, 13), ('st_shndx', Elf32_Section, 14)])
@c.record
class Elf64_Sym(c.Struct):
  SIZE = 24
  st_name: int
  st_info: int
  st_other: int
  st_shndx: int
  st_value: int
  st_size: int
Elf64_Sym.register_fields([('st_name', Elf64_Word, 0), ('st_info', ctypes.c_ubyte, 4), ('st_other', ctypes.c_ubyte, 5), ('st_shndx', Elf64_Section, 6), ('st_value', Elf64_Addr, 8), ('st_size', Elf64_Xword, 16)])
@c.record
class Elf32_Rel(c.Struct):
  SIZE = 8
  r_offset: int
  r_info: int
Elf32_Rel.register_fields([('r_offset', Elf32_Addr, 0), ('r_info', Elf32_Word, 4)])
@c.record
class Elf64_Rel(c.Struct):
  SIZE = 16
  r_offset: int
  r_info: int
Elf64_Rel.register_fields([('r_offset', Elf64_Addr, 0), ('r_info', Elf64_Xword, 8)])
@c.record
class Elf32_Rela(c.Struct):
  SIZE = 12
  r_offset: int
  r_info: int
  r_addend: int
Elf32_Rela.register_fields([('r_offset', Elf32_Addr, 0), ('r_info', Elf32_Word, 4), ('r_addend', Elf32_Sword, 8)])
@c.record
class Elf64_Rela(c.Struct):
  SIZE = 24
  r_offset: int
  r_info: int
  r_addend: int
Elf64_Rela.register_fields([('r_offset', Elf64_Addr, 0), ('r_info', Elf64_Xword, 8), ('r_addend', Elf64_Sxword, 16)])
ELFMAG = "\177ELF"
EI_CLASS = 4
ELFCLASS32 = 1
ELFCLASS64 = 2
SHT_PROGBITS = 1
SHT_SYMTAB = 2
SHT_RELA = 4
SHT_REL = 9
ELF32_R_SYM = lambda val: ((val) >> 8) # type: ignore
ELF32_R_TYPE = lambda val: ((val) & 0xff) # type: ignore
ELF64_R_SYM = lambda i: ((i) >> 32) # type: ignore
ELF64_R_TYPE = lambda i: ((i) & 0xffffffff) # type: ignore
R_AARCH64_ADR_PREL_PG_HI21 = 275
R_AARCH64_ADD_ABS_LO12_NC = 277
R_AARCH64_JUMP26 = 282
R_AARCH64_CALL26 = 283
R_AARCH64_LDST16_ABS_LO12_NC = 284
R_AARCH64_LDST32_ABS_LO12_NC = 285
R_AARCH64_LDST64_ABS_LO12_NC = 286
R_AARCH64_LDST128_ABS_LO12_NC = 299
R_X86_64_PC32 = 2
R_X86_64_PLT32 = 4
MAP_HUGETLB = 0x040000
MADV_DONTFORK = 10
