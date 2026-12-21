# mypy: disable-error-code="empty-body"
from __future__ import annotations
import ctypes
from typing import Literal, TypeAlias
from tinygrad.runtime.support.c import _IO, _IOW, _IOR, _IOWR
from tinygrad.runtime.support import c
from tinygrad.helpers import DEV
import gzip, base64, sysconfig, os
uint32_t: TypeAlias = ctypes.c_uint32
uint8_t: TypeAlias = ctypes.c_ubyte
uint16_t: TypeAlias = ctypes.c_uint16
gl_shader_stage: TypeAlias = ctypes.c_int32
@c.record
class struct_nak_xfb_info(c.Struct):
  SIZE = 536
  stride: c.Array[ctypes.c_uint32, Literal[4]]
  stream: c.Array[ctypes.c_ubyte, Literal[4]]
  attr_count: c.Array[ctypes.c_ubyte, Literal[4]]
  attr_index: c.Array[c.Array[ctypes.c_ubyte, Literal[128]], Literal[4]]
struct_nak_xfb_info.register_fields([('stride', c.Array[uint32_t, Literal[4]], 0), ('stream', c.Array[uint8_t, Literal[4]], 16), ('attr_count', c.Array[uint8_t, Literal[4]], 20), ('attr_index', c.Array[c.Array[uint8_t, Literal[128]], Literal[4]], 24)])
@c.record
class struct_nak_shader_info(c.Struct):
  SIZE = 728
  stage: int
  sm: int
  num_gprs: int
  num_control_barriers: int
  _pad0: int
  max_warps_per_sm: int
  num_instrs: int
  num_static_cycles: int
  num_spills_to_mem: int
  num_fills_from_mem: int
  num_spills_to_reg: int
  num_fills_from_reg: int
  slm_size: int
  crs_size: int
  cs: struct_nak_shader_info_cs
  fs: struct_nak_shader_info_fs
  ts: struct_nak_shader_info_ts
  _pad: c.Array[ctypes.c_ubyte, Literal[12]]
  vtg: struct_nak_shader_info_vtg
  hdr: c.Array[ctypes.c_uint32, Literal[32]]
@c.record
class struct_nak_shader_info_cs(c.Struct):
  SIZE = 12
  local_size: c.Array[ctypes.c_uint16, Literal[3]]
  smem_size: int
  _pad: c.Array[ctypes.c_ubyte, Literal[4]]
struct_nak_shader_info_cs.register_fields([('local_size', c.Array[uint16_t, Literal[3]], 0), ('smem_size', uint16_t, 6), ('_pad', c.Array[uint8_t, Literal[4]], 8)])
@c.record
class struct_nak_shader_info_fs(c.Struct):
  SIZE = 12
  writes_depth: bool
  reads_sample_mask: bool
  post_depth_coverage: bool
  uses_sample_shading: bool
  early_fragment_tests: bool
  _pad: c.Array[ctypes.c_ubyte, Literal[7]]
struct_nak_shader_info_fs.register_fields([('writes_depth', ctypes.c_bool, 0), ('reads_sample_mask', ctypes.c_bool, 1), ('post_depth_coverage', ctypes.c_bool, 2), ('uses_sample_shading', ctypes.c_bool, 3), ('early_fragment_tests', ctypes.c_bool, 4), ('_pad', c.Array[uint8_t, Literal[7]], 5)])
@c.record
class struct_nak_shader_info_ts(c.Struct):
  SIZE = 12
  domain: int
  spacing: int
  prims: int
  _pad: c.Array[ctypes.c_ubyte, Literal[9]]
struct_nak_shader_info_ts.register_fields([('domain', ctypes.c_ubyte, 0), ('spacing', ctypes.c_ubyte, 1), ('prims', ctypes.c_ubyte, 2), ('_pad', c.Array[uint8_t, Literal[9]], 3)])
@c.record
class struct_nak_shader_info_vtg(c.Struct):
  SIZE = 544
  writes_layer: bool
  writes_point_size: bool
  writes_vprs_table_index: bool
  clip_enable: int
  cull_enable: int
  _pad: c.Array[ctypes.c_ubyte, Literal[3]]
  xfb: struct_nak_xfb_info
struct_nak_shader_info_vtg.register_fields([('writes_layer', ctypes.c_bool, 0), ('writes_point_size', ctypes.c_bool, 1), ('writes_vprs_table_index', ctypes.c_bool, 2), ('clip_enable', uint8_t, 3), ('cull_enable', uint8_t, 4), ('_pad', c.Array[uint8_t, Literal[3]], 5), ('xfb', struct_nak_xfb_info, 8)])
struct_nak_shader_info.register_fields([('stage', gl_shader_stage, 0), ('sm', uint8_t, 4), ('num_gprs', uint8_t, 5), ('num_control_barriers', uint8_t, 6), ('_pad0', uint8_t, 7), ('max_warps_per_sm', uint32_t, 8), ('num_instrs', uint32_t, 12), ('num_static_cycles', uint32_t, 16), ('num_spills_to_mem', uint32_t, 20), ('num_fills_from_mem', uint32_t, 24), ('num_spills_to_reg', uint32_t, 28), ('num_fills_from_reg', uint32_t, 32), ('slm_size', uint32_t, 36), ('crs_size', uint32_t, 40), ('cs', struct_nak_shader_info_cs, 44), ('fs', struct_nak_shader_info_fs, 44), ('ts', struct_nak_shader_info_ts, 44), ('_pad', c.Array[uint8_t, Literal[12]], 44), ('vtg', struct_nak_shader_info_vtg, 56), ('hdr', c.Array[uint32_t, Literal[32]], 600)])
