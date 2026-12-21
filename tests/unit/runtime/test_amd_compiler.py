import ctypes
import os
import struct
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, cast

import pytest

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

import chestnut_runtime.amd_compiler as compiler_module
from chestnut_runtime import (
    CompileError,
    HsacoError,
    KernelLintError,
    compile_hip,
    compile_hip_strict,
    lint_hip_kernel,
    load_hsaco,
)
from chestnut_runtime.amd_compiler import (
    RSRC2_SCRATCH_EN,
    RSRC2_TRAP_PRESENT,
    AmdKernelImage,
    KernelCodeProperties,
    _ComgrApi,
    unsupported_pm4_abi_reason,
)

_FUNCTION_NAMES = (
    "amd_comgr_get_version",
    "amd_comgr_status_string",
    "amd_comgr_create_action_info",
    "amd_comgr_create_data_set",
    "amd_comgr_create_data",
    "amd_comgr_destroy_action_info",
    "amd_comgr_destroy_data_set",
    "amd_comgr_release_data",
    "amd_comgr_action_info_set_language",
    "amd_comgr_action_info_set_isa_name",
    "amd_comgr_action_info_set_logging",
    "amd_comgr_action_info_set_option_list",
    "amd_comgr_set_data",
    "amd_comgr_set_data_name",
    "amd_comgr_data_set_add",
    "amd_comgr_do_action",
    "amd_comgr_action_data_get_data",
    "amd_comgr_get_data",
)
_DATA_KIND_LOG = 5
_DATA_KIND_EXECUTABLE = 8
_SUCCESS = 0
_ERROR = 1
_SHT_PROGBITS = 1
_SHT_SYMTAB = 2
_SHT_RELA = 4
_SHT_STRTAB = 3
_SECTION_SIZE = 64
_TEXT_INDEX = 1
_RODATA_INDEX = 2
_RELA_INDEX = 3
_SYMTAB_INDEX = 4
_LINK_ACTION_INDEX = 2
_DESCRIPTOR_OFFSET = 64
_GROUP_SIZE = 513
_PRIVATE_SIZE = 32
_KERNARG_SIZE = 24
_RSRC1 = 0x111
_RSRC2 = 0x20
_EXPECTED_RSRC2 = 0x10020
_RSRC3 = 0x333
_DISPATCH_PTR = 2
_PROPERTIES = 0x403
_RELOCATED_VALUE = 56
_MULTI_KD_A_OFFSET = 0x200
_MULTI_KD_B_OFFSET = 0x240
_MULTI_ENTRY_B = 0x100
_MULTI_RSRC1_B = 0xC00F0003


class _FakeFunction:
    def __init__(self, callback: "Callable[..., object]") -> None:
        self._callback = callback
        self.argtypes: object = None
        self.restype: object = None

    def __call__(self, *args: object) -> object:
        return self._callback(*args)


class _FakeComgr:
    def __init__(self, major: int = 3) -> None:
        self.major = major
        self.calls: list[str] = []
        self.actions: list[int] = []
        self.languages: list[int] = []
        self.data_kinds: list[int] = []
        self.data_names: list[bytes] = []
        self.option_lists: list[tuple[bytes, ...]] = []
        self.fail_action_at: int | None = None
        self.fail_create_set_at: int | None = None
        self.fail_cleanup = False
        self.live_actions: set[int] = set()
        self.live_sets: set[int] = set()
        self.live_data: set[int] = set()
        self.output_data: dict[tuple[int, int], bytes] = {}
        self._next_handle = 1
        for name in _FUNCTION_NAMES:
            setattr(self, name, _FakeFunction(lambda *args, _name=name: self._invoke(_name, *args)))

    def _new_handle(self, live: set[int]) -> int:
        handle = self._next_handle
        self._next_handle += 1
        live.add(handle)
        return handle

    @staticmethod
    def _set_u64(pointer: object, value: int) -> None:
        target = ctypes.cast(cast("int", pointer), ctypes.POINTER(ctypes.c_uint64))
        target.contents.value = value

    @staticmethod
    def _set_size(pointer: object, value: int) -> None:
        target = ctypes.cast(cast("int", pointer), ctypes.POINTER(ctypes.c_size_t))
        target.contents.value = value

    def _invoke(self, name: str, *args: object) -> object:
        self.calls.append(name)
        if name == "amd_comgr_get_version":
            self._set_size(args[0], self.major)
            self._set_size(args[1], 0)
            return None
        if name == "amd_comgr_status_string":
            pointer = ctypes.cast(cast("int", args[1]), ctypes.POINTER(ctypes.c_char_p))
            pointer.contents.value = b"fake COMGR failure"
            return _SUCCESS
        if name == "amd_comgr_create_action_info":
            self._set_u64(args[0], self._new_handle(self.live_actions))
            return _SUCCESS
        if name == "amd_comgr_create_data_set":
            if self.fail_create_set_at == len(self.live_sets):
                return _ERROR
            self._set_u64(args[0], self._new_handle(self.live_sets))
            return _SUCCESS
        if name == "amd_comgr_create_data":
            self.data_kinds.append(int(cast("int", args[0])))
            self._set_u64(args[1], self._new_handle(self.live_data))
            return _SUCCESS
        if name == "amd_comgr_set_data_name":
            self.data_names.append(cast("bytes", args[1]))
            return _SUCCESS
        return self._invoke_handle(name, *args)

    def _invoke_handle(self, name: str, *args: object) -> int:
        handle = int(cast("int", args[0])) if args else 0
        if name == "amd_comgr_destroy_action_info":
            self.live_actions.remove(handle)
        elif name == "amd_comgr_destroy_data_set":
            self.live_sets.remove(handle)
        elif name == "amd_comgr_release_data":
            self.live_data.remove(handle)
        elif name == "amd_comgr_action_info_set_language":
            self.languages.append(int(cast("int", args[1])))
        elif name == "amd_comgr_action_info_set_option_list":
            count = int(cast("int", args[2]))
            pointer = ctypes.cast(cast("int", args[1]), ctypes.POINTER(ctypes.c_char_p))
            self.option_lists.append(tuple(pointer[index] for index in range(count)))
        elif name == "amd_comgr_do_action":
            return self._do_action(int(cast("int", args[0])), int(cast("int", args[3])))
        elif name == "amd_comgr_action_data_get_data":
            return self._get_action_data(handle, int(cast("int", args[1])), args[3])
        elif name == "amd_comgr_get_data":
            return self._get_data(handle, args[1], args[2])
        if name.startswith(("amd_comgr_destroy", "amd_comgr_release")) and self.fail_cleanup:
            return _ERROR
        return _SUCCESS

    def _do_action(self, action: int, output_set: int) -> int:
        action_index = len(self.actions)
        self.actions.append(action)
        if self.fail_action_at == action_index:
            self.output_data[(output_set, _DATA_KIND_LOG)] = b"fake kernel syntax error"
            return _ERROR
        if action_index == _LINK_ACTION_INDEX:
            self.output_data[(output_set, _DATA_KIND_EXECUTABLE)] = b"fake HSACO"
        return _SUCCESS

    def _get_action_data(self, data_set: int, kind: int, output: object) -> int:
        content = self.output_data.get((data_set, kind))
        if content is None:
            return _ERROR
        handle = self._new_handle(self.live_data)
        self.output_data[(handle, -1)] = content
        self._set_u64(output, handle)
        return _SUCCESS

    def _get_data(self, handle: int, size_pointer: object, buffer: object) -> int:
        content = self.output_data[(handle, -1)]
        self._set_size(size_pointer, len(content))
        if buffer is not None:
            ctypes.memmove(cast("int", buffer), content, len(content))
        return _SUCCESS


def _fake_api(monkeypatch: pytest.MonkeyPatch, major: int = 3) -> _FakeComgr:
    fake = _FakeComgr(major)
    api = _ComgrApi(cast("ctypes.CDLL", fake))
    monkeypatch.setattr(compiler_module, "_load_comgr", lambda: api)
    return fake


def _section_header(blob: bytes | bytearray, index: int) -> tuple[int, ...]:
    section_offset = struct.unpack_from("<Q", blob, 40)[0]
    header = struct.unpack_from("<IIQQQQIIQQ", blob, section_offset + index * _SECTION_SIZE)
    return cast("tuple[int, ...]", header)


def _patch_section(blob: bytearray, index: int, offset: int, fmt: str, value: int) -> None:
    section_offset = struct.unpack_from("<Q", blob, 40)[0]
    struct.pack_into(fmt, blob, section_offset + index * _SECTION_SIZE + offset, value)


def _hsaco(relocation_type: int = 5) -> bytes:
    names = b"\0.text\0.rodata\0.rela.text\0.symtab\0.shstrtab\0"
    descriptor = struct.pack(
        "<III4xq20xIIIH4x",
        _GROUP_SIZE,
        _PRIVATE_SIZE,
        _KERNARG_SIZE,
        -_DESCRIPTOR_OFFSET,
        _RSRC3,
        _RSRC1,
        _RSRC2,
        0x403,
    )
    relocation = struct.pack("<QQq", 0, (1 << 32) | relocation_type, -8)
    symbols = bytes(24) + struct.pack("<IBBHQQ", 0, 0, 0, _RODATA_INDEX, 0, 0)
    section_specs = (
        (0, 0, 0, b"", 0, 0, 0, 0),
        (1, _SHT_PROGBITS, 0, bytes(16), 0, 0, 16, 0),
        (7, _SHT_PROGBITS, 0, descriptor, 0, 0, 64, 0),
        (15, _SHT_RELA, 0, relocation, _SYMTAB_INDEX, _TEXT_INDEX, 8, 24),
        (26, _SHT_SYMTAB, 0, symbols, 0, 0, 8, 24),
        (34, _SHT_STRTAB, 0, names, 0, 0, 1, 0),
    )
    blob = bytearray(64)
    section_headers: list[tuple[int, ...]] = []
    for name, kind, address, content, link, info, alignment, entry_size in section_specs:
        offset = len(blob)
        blob.extend(content)
        section_headers.append(
            (name, kind, 0, address, offset, len(content), link, info, alignment, entry_size)
        )
    section_offset = len(blob)
    for header in section_headers:
        blob.extend(struct.pack("<IIQQQQIIQQ", *header))
    ident = b"\x7fELF" + bytes((2, 1, 1, 0)) + bytes(8)
    elf_header = struct.pack(
        "<16sHHIQQQIHHHHHH",
        ident,
        3,
        224,
        1,
        0,
        0,
        section_offset,
        0,
        64,
        0,
        0,
        64,
        len(section_headers),
        5,
    )
    blob[:64] = elf_header
    return bytes(blob)


@pytest.mark.parametrize(
    ("major", "language", "actions"),
    [(2, 4, (15, 6, 9)), (3, 3, (12, 4, 7))],
)
def test_compile_hip_selects_versioned_enums_and_cleans_up(
    monkeypatch: pytest.MonkeyPatch,
    major: int,
    language: int,
    actions: tuple[int, int, int],
) -> None:
    fake = _fake_api(monkeypatch, major)

    assert compile_hip('extern "C" __global__ void k() {}') == b"fake HSACO"
    assert fake.languages == [language]
    assert fake.actions == list(actions)
    assert fake.data_kinds == [2, 1]
    assert fake.data_names == [b"chestnut_common.hip.h", b"<null>"]
    assert fake.option_lists[0][:2] == (b"-O3", b"-mcumode")
    assert fake.option_lists[-1] == ()
    assert not fake.live_actions
    assert not fake.live_sets
    assert not fake.live_data


def test_compile_action_failure_includes_log_and_releases_everything(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _fake_api(monkeypatch)
    fake.fail_action_at = 1

    with pytest.raises(CompileError, match="code generation") as raised:
        compile_hip("bad source")

    assert raised.value.status == _ERROR
    assert raised.value.log == "fake kernel syntax error"
    assert "fake kernel syntax error" in str(raised.value)
    assert not fake.live_actions
    assert not fake.live_sets
    assert not fake.live_data


def test_partial_creation_failure_destroys_existing_resources(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _fake_api(monkeypatch)
    fake.fail_create_set_at = 2

    with pytest.raises(CompileError, match="data-set creation"):
        compile_hip("source")

    assert not fake.live_actions
    assert not fake.live_sets
    assert not fake.live_data


def test_cleanup_failure_is_not_silently_ignored(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _fake_api(monkeypatch)
    fake.fail_cleanup = True

    with pytest.raises(CompileError, match="data release"):
        compile_hip("source")


def test_missing_library_has_actionable_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ROCM_PATH", "/fake/rocm")
    monkeypatch.setattr(
        compiler_module.ctypes,
        "CDLL",
        lambda _name: (_ for _ in ()).throw(OSError("missing")),
    )
    compiler_module._load_comgr.cache_clear()

    with pytest.raises(CompileError, match="ROCM_PATH") as raised:
        compiler_module._load_comgr()

    assert "/fake/rocm" in str(raised.value)
    compiler_module._load_comgr.cache_clear()


def test_load_hsaco_applies_rel64_and_reads_dispatch_metadata() -> None:
    loaded = load_hsaco(_hsaco())

    assert loaded.image[:8] == struct.pack("<q", _RELOCATED_VALUE)
    assert loaded.descriptor_offset == _DESCRIPTOR_OFFSET
    assert loaded.entry_point == 0
    assert loaded.rsrc1 == _RSRC1
    assert loaded.rsrc2 == _EXPECTED_RSRC2
    assert loaded.rsrc3 == _RSRC3
    assert loaded.wave32
    assert loaded.private_segment_size == _PRIVATE_SIZE
    assert loaded.group_segment_size == _GROUP_SIZE
    assert loaded.kernarg_segment_size == _KERNARG_SIZE
    assert loaded.enable_dispatch_ptr == _DISPATCH_PTR
    assert loaded.enable_private_segment_sgpr == 1
    assert loaded.kernel_code_properties == _PROPERTIES
    assert loaded.max_flat_workgroup_size is None
    assert not loaded.has_hidden_kernargs


def test_load_hsaco_rejects_unsupported_relocation() -> None:
    with pytest.raises(HsacoError, match="relocation type 4"):
        load_hsaco(_hsaco(relocation_type=4))


@pytest.mark.parametrize(
    ("description", "mutation", "match"),
    [
        ("short", lambda _blob: b"not an ELF", "too short"),
        ("magic", lambda blob: _mutate(blob, 0, "<I", 0), "not an ELF"),
        ("class", lambda blob: _mutate(blob, 4, "<B", 1), "ELF64 little-endian"),
        (
            "section bounds",
            lambda blob: _mutate_section(blob, _TEXT_INDEX, 24, "<Q", 1 << 40),
            "outside",
        ),
        (
            "relocation bounds",
            lambda blob: _mutate_relocation(blob, 0, "<Q", 16),
            "Relocation in .text",
        ),
        (
            "relocation entry size",
            lambda blob: _mutate_section(blob, _RELA_INDEX, 56, "<Q", 0),
            "invalid entry size",
        ),
        (
            "missing rodata",
            lambda blob: _mutate_section(blob, _RODATA_INDEX, 0, "<I", 0),
            "exactly one .rodata",
        ),
        (
            "small descriptor",
            lambda blob: _mutate_section(blob, _RODATA_INDEX, 32, "<Q", 32),
            "too small",
        ),
        (
            "undefined symbol",
            lambda blob: _mutate_symbol(blob, 30, "<H", 0),
            "defined symbols",
        ),
    ],
)
def test_load_hsaco_rejects_malformed_elf(
    description: str,
    mutation: "Callable[[bytes], bytes]",
    match: str,
) -> None:
    assert description
    with pytest.raises(HsacoError, match=match):
        load_hsaco(mutation(_hsaco()))


def _mutate(blob: bytes, offset: int, fmt: str, value: int) -> bytes:
    mutable = bytearray(blob)
    struct.pack_into(fmt, mutable, offset, value)
    return bytes(mutable)


def _mutate_section(blob: bytes, index: int, offset: int, fmt: str, value: int) -> bytes:
    mutable = bytearray(blob)
    _patch_section(mutable, index, offset, fmt, value)
    return bytes(mutable)


def _mutate_relocation(blob: bytes, offset: int, fmt: str, value: int) -> bytes:
    relocation_offset = _section_header(blob, _RELA_INDEX)[4]
    return _mutate(blob, relocation_offset + offset, fmt, value)


def _mutate_symbol(blob: bytes, offset: int, fmt: str, value: int) -> bytes:
    symbol_offset = _section_header(blob, _SYMTAB_INDEX)[4]
    return _mutate(blob, symbol_offset + offset, fmt, value)


def test_load_hsaco_rejects_out_of_image_entry() -> None:
    rodata_offset = _section_header(_hsaco(), _RODATA_INDEX)[4]

    with pytest.raises(HsacoError, match="entry point"):
        load_hsaco(_mutate(_hsaco(), rodata_offset + 16, "<q", 1 << 20))


def test_compile_hip_honors_rocm_path_include_directory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _fake_api(monkeypatch)
    monkeypatch.setenv("ROCM_PATH", "/custom/rocm/sdk")

    assert compile_hip('extern "C" __global__ void k() {}') == b"fake HSACO"
    assert b"-I/custom/rocm/sdk/include" in fake.option_lists[0]
    assert b"-I/opt/rocm/include" not in fake.option_lists[0]


def _multi_kernel_hsaco(*, single_with_rodata_prefix: bool = False) -> bytes:
    shstrtab = b"\0.text\0.rodata\0.symtab\0.strtab\0.shstrtab\0"
    # .text sits at 0x0 (512 bytes) and .rodata follows at 0x200 (128 bytes).
    text = bytes(512)
    kd_a = struct.pack(
        "<III4xq20xIIIH4x",
        1024,
        0,
        16,
        -0x200,
        0x10,
        0xC00F0001,
        0x84,
        0x0408,
    ).ljust(64, b"\0")
    kd_b = struct.pack(
        "<III4xq20xIIIH4x",
        4096,
        0,
        32,
        0x100 - 0x240,
        0x20,
        0xC00F0003,
        0x184,
        0x0408,
    ).ljust(64, b"\0")
    if single_with_rodata_prefix:
        rodata = b"\xaa" * 64 + kd_b
        strtab = b"\0const_lut\0kern_b.kd\0"
        symbols = (
            bytes(24)
            + struct.pack("<IBBHQQ", 1, 0x11, 0, 2, 0, 64)
            + struct.pack("<IBBHQQ", 11, 0x11, 0, 2, 64, 64)
        )
    else:
        rodata = kd_a + kd_b
        strtab = b"\0kern_a.kd\0kern_b.kd\0"
        symbols = (
            bytes(24)
            + struct.pack("<IBBHQQ", 1, 0x11, 0, 2, 0, 64)
            + struct.pack("<IBBHQQ", 11, 0x11, 0, 2, 64, 64)
        )
    section_specs = (
        (0, 0, 0, b"", 0, 0, 0, 0),
        (1, _SHT_PROGBITS, 0, text, 0, 0, 256, 0),
        (7, _SHT_PROGBITS, 0, rodata, 0, 0, 64, 0),
        (15, _SHT_SYMTAB, 0, symbols, 4, 0, 8, 24),
        (23, _SHT_STRTAB, 0, strtab, 0, 0, 1, 0),
        (31, _SHT_STRTAB, 0, shstrtab, 0, 0, 1, 0),
    )
    blob = bytearray(64)
    section_headers: list[tuple[int, ...]] = []
    for name, kind, address, content, link, info, alignment, entry_size in section_specs:
        offset = len(blob)
        blob.extend(content)
        section_headers.append(
            (name, kind, 0, address, offset, len(content), link, info, alignment, entry_size)
        )
    section_offset = len(blob)
    for header in section_headers:
        blob.extend(struct.pack("<IIQQQQIIQQ", *header))
    ident = b"\x7fELF" + bytes((2, 1, 1, 0)) + bytes(8)
    blob[:64] = struct.pack(
        "<16sHHIQQQIHHHHHH",
        ident,
        3,
        224,
        1,
        0,
        0,
        section_offset,
        0,
        64,
        0,
        0,
        64,
        len(section_headers),
        5,
    )
    return bytes(blob)


def test_load_hsaco_multi_kernel_symbol_lookup_and_ambiguity_rejection() -> None:
    multi = _multi_kernel_hsaco()

    with pytest.raises(HsacoError, match=r"multiple kernels \(kern_a, kern_b\).*kernel_name"):
        load_hsaco(multi)
    with pytest.raises(HsacoError, match=r"'missing\.kd' not found"):
        load_hsaco(multi, kernel_name="missing")
    with pytest.raises(HsacoError, match="non-empty string"):
        load_hsaco(multi, kernel_name="   ")
    with pytest.raises(TypeError, match="kernel_name"):
        load_hsaco(multi, kernel_name=123)  # ty: ignore[invalid-argument-type]

    img_a = load_hsaco(multi, kernel_name="kern_a")
    assert img_a.descriptor_offset == _MULTI_KD_A_OFFSET
    assert img_a.entry_point == 0x0
    assert img_a.group_segment_size == 1024
    assert img_a.kernarg_segment_size == 16
    assert img_a.kernel_code_properties == 0x0408
    assert img_a.user_sgpr_count == 2
    assert not img_a.scratch_en
    assert not img_a.trap_present

    img_b = load_hsaco(multi, kernel_name="kern_b")
    assert img_b.descriptor_offset == _MULTI_KD_B_OFFSET
    assert img_b.entry_point == _MULTI_ENTRY_B
    assert img_b.group_segment_size == 4096
    assert img_b.kernarg_segment_size == 32
    assert img_b.rsrc1 == _MULTI_RSRC1_B

    # A single .kd symbol after non-descriptor .rodata data resolves automatically.
    prefixed = _multi_kernel_hsaco(single_with_rodata_prefix=True)
    auto_b = load_hsaco(prefixed)
    assert auto_b.descriptor_offset == _MULTI_KD_B_OFFSET
    assert auto_b.entry_point == _MULTI_ENTRY_B
    assert auto_b.kernarg_segment_size == 32


def test_real_comgr_multi_kernel_hsaco_symbol_resolution() -> None:
    source = r"""
    extern "C" __attribute__((global, amdgpu_flat_work_group_size(64, 64)))
    void first_kernel(float* out, float scale) {
      unsigned int tid = __builtin_amdgcn_workitem_id_x();
      out[tid] = scale;
    }

    extern "C" __attribute__((global, amdgpu_flat_work_group_size(256, 256)))
    void second_kernel(double* out, double a, double b, unsigned int n) {
      __attribute__((shared, aligned(16))) double lds[128];
      unsigned int tid = __builtin_amdgcn_workitem_id_x();
      if (tid < 128U) lds[tid] = a + b;
      __builtin_amdgcn_s_barrier();
      if (tid < n) out[tid] = lds[tid & 127U];
    }
    """
    try:
        hsaco = compile_hip(source, arch="gfx1200")
    except CompileError as error:
        pytest.skip(f"COMGR cannot compile gfx1200 kernels here: {error}")

    with pytest.raises(HsacoError, match=r"multiple kernels \(first_kernel, second_kernel\)"):
        load_hsaco(hsaco)

    first = load_hsaco(hsaco, kernel_name="first_kernel")
    second = load_hsaco(hsaco, kernel_name="second_kernel")
    assert first.descriptor_offset != second.descriptor_offset
    assert first.entry_point != second.entry_point
    assert first.entry_point % 256 == 0
    assert second.entry_point % 256 == 0
    assert first.group_segment_size == 0
    assert second.group_segment_size == 1024
    assert first.kernarg_segment_size == 12
    assert second.kernarg_segment_size == 28
    assert first.user_sgpr_count == 2
    assert second.user_sgpr_count == 2
    assert first.kernel_code_properties == 0x0408
    assert second.kernel_code_properties == 0x0408
    assert first.max_flat_workgroup_size == 64
    assert second.max_flat_workgroup_size == 256
    assert not first.has_hidden_kernargs
    assert not second.has_hidden_kernargs


_SHT_NOTE = 7
_NT_AMDGPU_METADATA = 32


def _mp_bytes(tag: int, fmt: str, payload: bytes) -> bytes:
    return struct.pack(f">B{fmt}", tag, len(payload)) + payload


def _mp_encode(value: object) -> bytes:  # noqa: C901, PLR0912
    if value is None:
        return b"\xc0"
    if value is False:
        return b"\xc2"
    if value is True:
        return b"\xc3"
    if isinstance(value, int):
        if 0 <= value <= 0x7F:
            return bytes((value,))
        if -32 <= value < 0:
            return bytes((value & 0xFF,))
        if value >= 0:
            if value <= 0xFF:
                return struct.pack(">BB", 0xCC, value)
            if value <= 0xFFFF:
                return struct.pack(">BH", 0xCD, value)
            if value <= 0xFFFFFFFF:
                return struct.pack(">BI", 0xCE, value)
            return struct.pack(">BQ", 0xCF, value)
        if value >= -0x80:
            return struct.pack(">Bb", 0xD0, value)
        if value >= -0x8000:
            return struct.pack(">Bh", 0xD1, value)
        if value >= -0x80000000:
            return struct.pack(">Bi", 0xD2, value)
        return struct.pack(">Bq", 0xD3, value)
    if isinstance(value, float):
        return struct.pack(">Bd", 0xCB, value)
    if isinstance(value, str):
        raw = value.encode("utf-8")
        if len(raw) <= 31:
            return bytes((0xA0 | len(raw),)) + raw
        if len(raw) <= 0xFF:
            return _mp_bytes(0xD9, "B", raw)
        if len(raw) <= 0xFFFF:
            return _mp_bytes(0xDA, "H", raw)
        return _mp_bytes(0xDB, "I", raw)
    if isinstance(value, bytes):
        if len(value) <= 0xFF:
            return _mp_bytes(0xC4, "B", value)
        if len(value) <= 0xFFFF:
            return _mp_bytes(0xC5, "H", value)
        return _mp_bytes(0xC6, "I", value)
    if isinstance(value, list):
        items = b"".join(_mp_encode(item) for item in value)
        if len(value) <= 15:
            return bytes((0x90 | len(value),)) + items
        if len(value) <= 0xFFFF:
            return struct.pack(">BH", 0xDC, len(value)) + items
        return struct.pack(">BI", 0xDD, len(value)) + items
    if isinstance(value, dict):
        pairs = b"".join(_mp_encode(k) + _mp_encode(v) for k, v in value.items())
        if len(value) <= 15:
            return bytes((0x80 | len(value),)) + pairs
        if len(value) <= 0xFFFF:
            return struct.pack(">BH", 0xDE, len(value)) + pairs
        return struct.pack(">BI", 0xDF, len(value)) + pairs
    msg = f"unsupported test msgpack value: {value!r}"
    raise TypeError(msg)


def _elf_note_record(name: bytes, note_type: int, desc: bytes) -> bytes:
    header = struct.pack("<III", len(name), len(desc), note_type)
    padded_name = name.ljust((len(name) + 3) & ~3, b"\0")
    padded_desc = desc.ljust((len(desc) + 3) & ~3, b"\0")
    return header + padded_name + padded_desc


def _hsaco_with_note_section(note_content: bytes) -> bytes:
    names = b"\0.text\0.rodata\0.note\0.shstrtab\0"
    descriptor = struct.pack(
        "<III4xq20xIIIH4x",
        0,
        0,
        16,
        -_DESCRIPTOR_OFFSET,
        _RSRC3,
        _RSRC1,
        0x84,
        KernelCodeProperties.ENABLE_WAVEFRONT_SIZE32
        | KernelCodeProperties.ENABLE_SGPR_KERNARG_SEGMENT_PTR,
    )
    section_specs = (
        (0, 0, 0, b"", 0, 0, 0, 0),
        (1, _SHT_PROGBITS, 0, bytes(16), 0, 0, 16, 0),
        (7, _SHT_PROGBITS, 0, descriptor, 0, 0, 64, 0),
        (15, _SHT_NOTE, 0, note_content, 0, 0, 4, 0),
        (21, _SHT_STRTAB, 0, names, 0, 0, 1, 0),
    )
    blob = bytearray(64)
    section_headers: list[tuple[int, ...]] = []
    for name, kind, address, content, link, info, alignment, entry_size in section_specs:
        offset = len(blob)
        blob.extend(content)
        section_headers.append(
            (name, kind, 0, address, offset, len(content), link, info, alignment, entry_size)
        )
    section_offset = len(blob)
    for header in section_headers:
        blob.extend(struct.pack("<IIQQQQIIQQ", *header))
    ident = b"\x7fELF" + bytes((2, 1, 1, 0)) + bytes(8)
    blob[:64] = struct.pack(
        "<16sHHIQQQIHHHHHH",
        ident,
        3,
        224,
        1,
        0,
        0,
        section_offset,
        0,
        64,
        0,
        0,
        64,
        len(section_headers),
        4,
    )
    return bytes(blob)


def test_load_hsaco_parses_synthetic_amdgpu_msgpack_note_types() -> None:
    unrelated_note = _elf_note_record(b"GNU\0", 3, b"\xaa\xbb\xcc\xdd")
    other_amdgpu_note = _elf_note_record(b"AMDGPU\0", 10, b"legacy note")
    extra_f32 = struct.pack(">Bf", 0xCA, 1.5)
    metadata = {
        "amdhsa.version": [1, 2],
        "amdhsa.target": "amdgcn-amd-amdhsa--gfx1200",
        "extra_types": [
            None,
            False,
            True,
            -1,
            -100,
            -1000,
            -100000,
            -(1 << 40),
            200,
            70000,
            1 << 40,
            3.25,
            "s" * 40,
            "m" * 300,
            b"\x01\x02\x03",
            b"\x04" * 300,
            list(range(18)),
            {f"k{i}": i for i in range(18)},
        ],
        "amdhsa.kernels": [
            {
                ".name": "synthetic_kern",
                ".symbol": "synthetic_kern.kd",
                ".max_flat_workgroup_size": 768,
                ".args": [
                    {".offset": 0, ".size": 8, ".value_kind": "global_buffer"},
                    {".offset": 8, ".size": 4, ".value_kind": "hidden_group_size_x"},
                ],
            }
        ],
    }
    raw_mp = bytearray(_mp_encode(metadata))
    # Also splice a float32 (0xCA) entry into extra_types by replacing 3.25 (9-byte float64).
    f64_bytes = struct.pack(">Bd", 0xCB, 3.25)
    f64_idx = raw_mp.index(f64_bytes)
    raw_mp[f64_idx : f64_idx + len(f64_bytes)] = extra_f32
    amdgpu_note = _elf_note_record(b"AMDGPU\0", _NT_AMDGPU_METADATA, bytes(raw_mp))

    loaded = load_hsaco(_hsaco_with_note_section(unrelated_note + other_amdgpu_note + amdgpu_note))
    assert loaded.max_flat_workgroup_size == 768
    assert loaded.has_hidden_kernargs is True


@pytest.mark.parametrize(
    ("bad_note", "match"),
    [
        (b"\x01\x02\x03\x04", "note"),
        (struct.pack("<III", 64, 0, _NT_AMDGPU_METADATA), "note"),
        (struct.pack("<III", 7, 64, _NT_AMDGPU_METADATA) + b"AMDGPU\0\0", "note"),
        (_elf_note_record(b"AMDGPU\0", _NT_AMDGPU_METADATA, b""), "MsgPack"),
        (_elf_note_record(b"AMDGPU\0", _NT_AMDGPU_METADATA, b"\xc1"), "MsgPack"),
        (_elf_note_record(b"AMDGPU\0", _NT_AMDGPU_METADATA, b"\xd4\x01\x02"), "MsgPack"),
        (
            _elf_note_record(b"AMDGPU\0", _NT_AMDGPU_METADATA, b"\xdd\xff\xff\xff\xff"),
            "MsgPack",
        ),
        (
            _elf_note_record(b"AMDGPU\0", _NT_AMDGPU_METADATA, b"\x81\x91\x01\x01"),
            "MsgPack",
        ),
        (
            _elf_note_record(b"AMDGPU\0", _NT_AMDGPU_METADATA, b"\x91" * 40 + b"\xc0"),
            "depth",
        ),
        (
            _elf_note_record(
                b"AMDGPU\0",
                _NT_AMDGPU_METADATA,
                _mp_encode({"amdhsa.kernels": [{".name": "k"}]}) + b"\x00",
            ),
            "trailing",
        ),
        (
            _elf_note_record(b"AMDGPU\0", _NT_AMDGPU_METADATA, _mp_encode([1, 2, 3])),
            "map",
        ),
        (
            _elf_note_record(
                b"AMDGPU\0", _NT_AMDGPU_METADATA, _mp_encode({"amdhsa.kernels": "bad"})
            ),
            "amdhsa.kernels",
        ),
        (
            _elf_note_record(
                b"AMDGPU\0",
                _NT_AMDGPU_METADATA,
                _mp_encode(
                    {
                        "amdhsa.kernels": [
                            {".name": "k", ".max_flat_workgroup_size": 0},
                        ]
                    }
                ),
            ),
            "max_flat_workgroup_size",
        ),
        (
            _elf_note_record(
                b"AMDGPU\0",
                _NT_AMDGPU_METADATA,
                _mp_encode(
                    {
                        "amdhsa.kernels": [
                            {".name": "k", ".args": ["not_a_dict"]},
                        ]
                    }
                ),
            ),
            "args",
        ),
        (
            _elf_note_record(
                b"AMDGPU\0",
                _NT_AMDGPU_METADATA,
                _mp_encode({"amdhsa.kernels": [{".name": "k1"}]}),
            )
            + _elf_note_record(
                b"AMDGPU\0",
                _NT_AMDGPU_METADATA,
                _mp_encode({"amdhsa.kernels": [{".name": "k1"}]}),
            ),
            "multiple",
        ),
    ],
)
def test_load_hsaco_rejects_corrupt_or_truncated_amdgpu_notes(
    bad_note: bytes,
    match: str,
) -> None:
    with pytest.raises(HsacoError, match=match):
        load_hsaco(_hsaco_with_note_section(bad_note))


def test_real_comgr_note_metadata_extracts_workgroup_limits_and_hidden_kernargs() -> None:
    source = r"""
    extern "C" __attribute__((global, amdgpu_flat_work_group_size(256, 256)))
    void wg_256(float* out) {
      out[__builtin_amdgcn_workitem_id_x()] = 1.0f;
    }

    extern "C" __attribute__((global, amdgpu_flat_work_group_size(64, 512)))
    void wg_512(float* out) {
      out[__builtin_amdgcn_workitem_id_x()] = 2.0f;
    }

    extern "C" __attribute__((global, amdgpu_flat_work_group_size(1024, 1024)))
    void wg_1024(float* out) {
      out[__builtin_amdgcn_workitem_id_x()] = 3.0f;
    }

    extern "C" __attribute__((global, amdgpu_flat_work_group_size(64, 64)))
    void hidden_wg_size(float* out) {
      unsigned int i = __builtin_amdgcn_workitem_id_x() +
                       __builtin_amdgcn_workgroup_id_x() * __builtin_amdgcn_workgroup_size_x();
      out[i] = 4.0f;
    }
    """
    try:
        hsaco = compile_hip(source, arch="gfx1200")
    except CompileError as error:
        pytest.skip(f"COMGR cannot compile gfx1200 kernels here: {error}")

    k256 = load_hsaco(hsaco, kernel_name="wg_256")
    k512 = load_hsaco(hsaco, kernel_name="wg_512")
    k1024 = load_hsaco(hsaco, kernel_name="wg_1024")
    khidden = load_hsaco(hsaco, kernel_name="hidden_wg_size")

    assert k256.max_flat_workgroup_size == 256
    assert not k256.has_hidden_kernargs
    assert k512.max_flat_workgroup_size == 512
    assert not k512.has_hidden_kernargs
    assert k1024.max_flat_workgroup_size == 1024
    assert not k1024.has_hidden_kernargs
    assert khidden.max_flat_workgroup_size == 64
    assert khidden.has_hidden_kernargs is True
    assert unsupported_pm4_abi_reason(khidden) is None


def test_unsupported_pm4_abi_reason_rejects_undefined_tidig_comp_cnt_3() -> None:
    def make_image(rsrc2: int) -> AmdKernelImage:
        return AmdKernelImage(
            image=b"\x00" * 256,
            descriptor_offset=0,
            entry_point=0,
            rsrc1=0xC00F0000,
            rsrc2=rsrc2,
            rsrc3=0,
            wave32=True,
            private_segment_size=0,
            group_segment_size=0,
            kernarg_segment_size=16,
            enable_dispatch_ptr=0,
            enable_private_segment_sgpr=0,
            kernel_code_properties=(
                KernelCodeProperties.ENABLE_WAVEFRONT_SIZE32
                | KernelCodeProperties.ENABLE_SGPR_KERNARG_SEGMENT_PTR
            ),
        )

    for tidig_mode in (0, 1, 2):
        assert unsupported_pm4_abi_reason(make_image(0x84 | (tidig_mode << 11))) is None

    reason = unsupported_pm4_abi_reason(make_image(0x84 | (3 << 11)))
    assert reason == "COMPUTE_PGM_RSRC2.TIDIG_COMP_CNT=3 is undefined"

    scratch_first = unsupported_pm4_abi_reason(make_image(0xFFFFFFFF))
    assert scratch_first is not None
    assert "SCRATCH_EN" in scratch_first

    trap_first = unsupported_pm4_abi_reason(make_image(0x84 | RSRC2_TRAP_PRESENT | (3 << 11)))
    assert trap_first is not None
    assert "TRAP_PRESENT" in trap_first
    assert not (make_image(0x84).rsrc2 & RSRC2_SCRATCH_EN)


_CACHE_TEST_KERNEL = r"""
extern "C" __attribute__((global, amdgpu_flat_work_group_size(64, 64)))
void cache_probe_kernel(float* out, float scale, unsigned int n) {
  const unsigned int tid = __builtin_amdgcn_workitem_id_x();
  if (tid < n) {
    out[tid] = scale * (float)tid;
  }
}
"""


def _real_comgr_or_skip() -> _ComgrApi:
    compiler_module._load_comgr.cache_clear()
    try:
        api = compiler_module._load_comgr()
    except CompileError as error:
        pytest.skip(f"COMGR is unavailable here: {error}")
    return api


def _install_comgr_action_spies(
    monkeypatch: pytest.MonkeyPatch,
    api: _ComgrApi,
) -> dict[str, int]:
    counts = {"do_action": 0, "create_action": 0}
    orig_do_action = api.dll.amd_comgr_do_action
    orig_create_action = api.dll.amd_comgr_create_action_info

    def spy_do_action(*args: object) -> int:
        counts["do_action"] += 1
        return int(orig_do_action(*args))

    def spy_create_action(*args: object) -> int:
        counts["create_action"] += 1
        return int(orig_create_action(*args))

    monkeypatch.setattr(api.dll, "amd_comgr_do_action", spy_do_action)
    monkeypatch.setattr(api.dll, "amd_comgr_create_action_info", spy_create_action)
    return counts


@pytest.mark.parametrize("bad_value", ["invalid", "maybe", "2", "true", ""])
def test_kernel_cache_rejects_invalid_env_toggle(
    monkeypatch: pytest.MonkeyPatch,
    bad_value: str,
) -> None:
    _fake_api(monkeypatch)
    monkeypatch.setenv("CHESTNUT_KERNEL_CACHE", bad_value)

    with pytest.raises(ValueError, match="CHESTNUT_KERNEL_CACHE must be 0 or 1"):
        compile_hip('extern "C" __global__ void k() {}')


def test_kernel_cache_default_directory_resolution(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: "Path",
) -> None:
    monkeypatch.setenv("CHESTNUT_KERNEL_CACHE_DIR", "~/chestnut_custom_cache")
    assert (
        compiler_module.kernel_cache_dir()
        == compiler_module.Path("~/chestnut_custom_cache").expanduser()
    )

    monkeypatch.delenv("CHESTNUT_KERNEL_CACHE_DIR", raising=False)
    monkeypatch.setattr(compiler_module.sys, "platform", "darwin")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    assert compiler_module.kernel_cache_dir() == tmp_path / "xdg" / "chestnut" / "kernels"

    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
    assert (
        compiler_module.kernel_cache_dir()
        == compiler_module.Path.home() / ".cache" / "chestnut" / "kernels"
    )

    monkeypatch.setattr(compiler_module.sys, "platform", "win32")
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "localappdata"))
    assert compiler_module.kernel_cache_dir() == tmp_path / "localappdata" / "chestnut" / "kernels"

    monkeypatch.delenv("LOCALAPPDATA", raising=False)
    assert (
        compiler_module.kernel_cache_dir()
        == compiler_module.Path.home() / "AppData" / "Local" / "chestnut" / "kernels"
    )


def test_fake_comgr_bypasses_disk_cache_completely(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: "Path",
) -> None:
    monkeypatch.setenv("CHESTNUT_KERNEL_CACHE", "1")
    monkeypatch.setenv("CHESTNUT_KERNEL_CACHE_DIR", str(tmp_path))

    fake_first = _fake_api(monkeypatch)
    assert compile_hip('extern "C" __global__ void k() {}') == b"fake HSACO"
    assert len(fake_first.actions) == 3

    fake_second = _fake_api(monkeypatch)
    assert compile_hip('extern "C" __global__ void k() {}') == b"fake HSACO"
    assert len(fake_second.actions) == 3
    assert list(tmp_path.iterdir()) == []


def test_kernel_cache_cold_miss_then_warm_hit_skips_comgr_actions(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: "Path",
) -> None:
    monkeypatch.setenv("CHESTNUT_KERNEL_CACHE", "1")
    monkeypatch.setenv("CHESTNUT_KERNEL_CACHE_DIR", str(tmp_path))
    api = _real_comgr_or_skip()

    try:
        cold_hsaco = compile_hip(_CACHE_TEST_KERNEL, arch="gfx1200")
    except CompileError as error:
        pytest.skip(f"COMGR cannot compile gfx1200 kernels here: {error}")

    hsaco_files = list(tmp_path.rglob("*.hsaco"))
    assert len(hsaco_files) == 1
    assert hsaco_files[0].parent.parent == tmp_path / "v1"
    assert hsaco_files[0].parent.name == hsaco_files[0].stem[:2]
    assert list(tmp_path.rglob("*.isa")) == []
    assert list(tmp_path.rglob("*.tmp")) == []

    counts = _install_comgr_action_spies(monkeypatch, api)

    warm_hsaco = compile_hip(_CACHE_TEST_KERNEL, arch="gfx1200")
    assert counts == {"do_action": 0, "create_action": 0}
    assert warm_hsaco == cold_hsaco
    assert load_hsaco(warm_hsaco) == load_hsaco(cold_hsaco)

    cold_strict_hsaco, cold_isa = compile_hip_strict(_CACHE_TEST_KERNEL, include_isa=True)
    assert counts == {"do_action": 4, "create_action": 1}
    assert ".amdhsa_kernel" in cold_isa
    assert len(list(tmp_path.rglob("*.hsaco"))) == 2
    assert len(list(tmp_path.rglob("*.isa"))) == 1

    counts["do_action"] = 0
    counts["create_action"] = 0
    warm_strict_hsaco, warm_isa = compile_hip_strict(_CACHE_TEST_KERNEL, include_isa=True)
    assert counts == {"do_action": 0, "create_action": 0}
    assert warm_strict_hsaco == cold_strict_hsaco
    assert warm_isa == cold_isa
    assert load_hsaco(warm_strict_hsaco) == load_hsaco(cold_strict_hsaco)

    multi_source = r"""
    extern "C" __attribute__((global)) void k_one(float* out) {
      out[__builtin_amdgcn_workitem_id_x()] = 1.0f;
    }
    extern "C" __attribute__((global)) void k_two(float* out) {
      out[__builtin_amdgcn_workitem_id_x()] = 2.0f;
    }
    """
    cold_multi = compile_hip(multi_source, arch="gfx1200")
    assert counts["do_action"] == 3
    counts["do_action"] = 0
    warm_multi = compile_hip(multi_source, arch="gfx1200")
    assert counts["do_action"] == 0
    assert warm_multi == cold_multi
    assert load_hsaco(warm_multi, kernel_name="k_one") == load_hsaco(
        cold_multi, kernel_name="k_one"
    )
    assert load_hsaco(warm_multi, kernel_name="k_two") == load_hsaco(
        cold_multi, kernel_name="k_two"
    )


def test_kernel_cache_key_isolation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: "Path",
) -> None:
    monkeypatch.setenv("CHESTNUT_KERNEL_CACHE", "1")
    monkeypatch.setenv("CHESTNUT_KERNEL_CACHE_DIR", str(tmp_path))
    api = _real_comgr_or_skip()

    def key_for(
        *,
        source: str = _CACHE_TEST_KERNEL,
        arch: str = "gfx1200",
        extra_flags: tuple[str, ...] = (),
        source_name: bytes = b"kernel.hip",
        include_isa: bool = False,
    ) -> str:
        return compiler_module._kernel_cache_key(
            api,
            source=source,
            arch=arch,
            compile_options=compiler_module._build_compile_options(arch, extra_flags),
            codegen_options=compiler_module._CODEGEN_OPTIONS,
            source_name=source_name,
            include_isa=include_isa,
        )

    base_key = key_for()
    assert key_for() == base_key
    assert key_for(extra_flags=("-DEXTRA_FLAG=1",)) != base_key
    assert key_for(extra_flags=("-DA", "-DB")) != key_for(extra_flags=("-DA-DB",))
    assert key_for(include_isa=True) != base_key
    assert key_for(source_name=b"<null>") != base_key
    assert key_for(source_name=b"ab", source="c") != key_for(source_name=b"a", source="bc")
    assert key_for(source=_CACHE_TEST_KERNEL + "\n// tweak\n") != base_key
    assert key_for(arch="gfx1100") != base_key

    with monkeypatch.context() as mp:
        mp.setenv("ROCM_PATH", str(tmp_path / "alt_rocm"))
        rocm_key = key_for()
        assert rocm_key != base_key

        mp.setattr(compiler_module, "_common_hip_header_bytes", lambda: b"// custom header\n")
        assert key_for() != rocm_key

    fake_lib = tmp_path / "libamd_comgr_dummy.dylib"
    fake_lib.write_bytes(b"v1")
    os.utime(fake_lib, ns=(1_700_000_000_000_000_000, 1_700_000_000_000_000_000))

    class _DummyDll:
        def __init__(self, name: str) -> None:
            self._name = name

    id_initial = compiler_module._comgr_library_identity(_DummyDll(str(fake_lib)))
    fake_lib.write_bytes(b"v1-longer")
    os.utime(fake_lib, ns=(1_700_000_000_000_000_000, 1_700_000_000_000_000_000))
    id_resized = compiler_module._comgr_library_identity(_DummyDll(str(fake_lib)))
    os.utime(fake_lib, ns=(1_700_000_000_000_000_000, 1_700_000_000_500_000_000))
    id_retimed = compiler_module._comgr_library_identity(_DummyDll(str(fake_lib)))
    id_fallback = compiler_module._comgr_library_identity(_DummyDll("libamd_comgr_nonexistent.so"))
    assert len({id_initial, id_resized, id_retimed, id_fallback}) == 4

    try:
        compiler_module._compile_hip_comgr(_CACHE_TEST_KERNEL, arch="gfx1200")
    except CompileError as error:
        pytest.skip(f"COMGR cannot compile gfx1200 kernels here: {error}")

    compiler_module._compile_hip_comgr(
        _CACHE_TEST_KERNEL,
        arch="gfx1200",
        extra_compile_flags=("-DEXTRA_CACHE_KEY_TEST=1",),
    )
    compiler_module._compile_hip_comgr(
        _CACHE_TEST_KERNEL,
        arch="gfx1200",
        include_isa=True,
    )
    compiler_module._compile_hip_comgr(
        _CACHE_TEST_KERNEL,
        arch="gfx1200",
        source_name=b"alt_name.hip",
    )
    compiler_module._compile_hip_comgr(
        _CACHE_TEST_KERNEL + "\n// distinct source\n",
        arch="gfx1200",
    )
    assert len(list((tmp_path / "v1").rglob("*.hsaco"))) == 5
    assert len(list((tmp_path / "v1").rglob("*.isa"))) == 1


def test_kernel_cache_disabled_neither_writes_nor_reads_cache(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: "Path",
) -> None:
    api = _real_comgr_or_skip()
    monkeypatch.setenv("CHESTNUT_KERNEL_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("CHESTNUT_KERNEL_CACHE", "0")

    try:
        uncached_hsaco = compile_hip(_CACHE_TEST_KERNEL, arch="gfx1200")
    except CompileError as error:
        pytest.skip(f"COMGR cannot compile gfx1200 kernels here: {error}")

    assert list(tmp_path.iterdir()) == []

    monkeypatch.setenv("CHESTNUT_KERNEL_CACHE", "1")
    assert compile_hip(_CACHE_TEST_KERNEL, arch="gfx1200") == uncached_hsaco
    cached_files = list(tmp_path.rglob("*.hsaco"))
    assert len(cached_files) == 1
    cached_files[0].write_bytes(b"poisoned cache entry")

    counts = _install_comgr_action_spies(monkeypatch, api)
    monkeypatch.setenv("CHESTNUT_KERNEL_CACHE", "0")

    bypassed_hsaco = compile_hip(_CACHE_TEST_KERNEL, arch="gfx1200")
    assert counts["do_action"] == 3
    assert bypassed_hsaco == uncached_hsaco
    assert cached_files[0].read_bytes() == b"poisoned cache entry"


def test_kernel_cache_self_heals_corrupt_hsaco_and_missing_or_corrupt_isa(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: "Path",
) -> None:
    api = _real_comgr_or_skip()
    monkeypatch.setenv("CHESTNUT_KERNEL_CACHE", "1")
    monkeypatch.setenv("CHESTNUT_KERNEL_CACHE_DIR", str(tmp_path))

    try:
        expected_hsaco = compile_hip(_CACHE_TEST_KERNEL, arch="gfx1200")
    except CompileError as error:
        pytest.skip(f"COMGR cannot compile gfx1200 kernels here: {error}")

    hsaco_files = list(tmp_path.rglob("*.hsaco"))
    assert len(hsaco_files) == 1
    hsaco_path = hsaco_files[0]

    counts = _install_comgr_action_spies(monkeypatch, api)

    corrupt_payloads = (
        b"not an ELF file at all",
        expected_hsaco[:80],
        expected_hsaco.replace(b".rodata", b".corrup"),
        expected_hsaco.replace(b"amdhsa.kernels", b"amdhsa.corrupt"),
    )
    for bad_bytes in corrupt_payloads:
        assert bad_bytes != expected_hsaco
        hsaco_path.write_bytes(bad_bytes)
        counts["do_action"] = 0
        healed = compile_hip(_CACHE_TEST_KERNEL, arch="gfx1200")
        assert counts["do_action"] == 3
        assert healed == expected_hsaco
        assert hsaco_path.read_bytes() == expected_hsaco

        counts["do_action"] = 0
        assert compile_hip(_CACHE_TEST_KERNEL, arch="gfx1200") == expected_hsaco
        assert counts["do_action"] == 0

    strict_dir = tmp_path / "strict"
    monkeypatch.setenv("CHESTNUT_KERNEL_CACHE_DIR", str(strict_dir))
    counts["do_action"] = 0
    expected_strict_hsaco, expected_isa = compile_hip_strict(_CACHE_TEST_KERNEL, include_isa=True)
    assert counts["do_action"] == 4
    strict_isa_files = list(strict_dir.rglob("*.isa"))
    assert len(strict_isa_files) == 1
    strict_isa_path = strict_isa_files[0]

    strict_isa_path.unlink()
    counts["do_action"] = 0
    healed_hsaco, healed_isa = compile_hip_strict(_CACHE_TEST_KERNEL, include_isa=True)
    assert counts["do_action"] == 4
    assert healed_hsaco == expected_strict_hsaco
    assert healed_isa == expected_isa
    assert strict_isa_path.read_text(encoding="utf-8") == expected_isa

    for bad_isa in (b"", b"   \n", b"\xff\xfe\xfd"):
        strict_isa_path.write_bytes(bad_isa)
        counts["do_action"] = 0
        healed_hsaco, healed_isa = compile_hip_strict(_CACHE_TEST_KERNEL, include_isa=True)
        assert counts["do_action"] == 4
        assert healed_hsaco == expected_strict_hsaco
        assert healed_isa == expected_isa
        assert strict_isa_path.read_text(encoding="utf-8") == expected_isa


def test_kernel_cache_readonly_directory_degrades_gracefully(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: "Path",
) -> None:
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        pytest.skip("root bypasses 0o555 directory write restrictions")
    _real_comgr_or_skip()

    ro_dir = tmp_path / "readonly_cache"
    ro_dir.mkdir()
    ro_dir.chmod(0o555)
    try:
        monkeypatch.setenv("CHESTNUT_KERNEL_CACHE", "1")
        monkeypatch.setenv("CHESTNUT_KERNEL_CACHE_DIR", str(ro_dir))
        try:
            hsaco = compile_hip(_CACHE_TEST_KERNEL, arch="gfx1200")
        except CompileError as error:
            pytest.skip(f"COMGR cannot compile gfx1200 kernels here: {error}")

        assert load_hsaco(hsaco).wave32
        strict_hsaco, isa_text = compile_hip_strict(_CACHE_TEST_KERNEL, include_isa=True)
        assert load_hsaco(strict_hsaco).wave32
        assert ".amdhsa_kernel" in isa_text
        assert list(ro_dir.iterdir()) == []
    finally:
        ro_dir.chmod(0o755)

    replace_fail_dir = tmp_path / "replace_fail"
    monkeypatch.setenv("CHESTNUT_KERNEL_CACHE_DIR", str(replace_fail_dir))

    def failing_replace(_self: "Path", _dst: object) -> "Path":
        msg = "simulated atomic rename failure"
        raise OSError(msg)

    monkeypatch.setattr(compiler_module.Path, "replace", failing_replace)
    strict_hsaco, isa_text = compile_hip_strict(_CACHE_TEST_KERNEL, include_isa=True)
    assert load_hsaco(strict_hsaco).wave32
    assert ".amdhsa_kernel" in isa_text
    assert list(replace_fail_dir.rglob("*.tmp")) == []
    assert list(replace_fail_dir.rglob("*.hsaco")) == []


def test_kernel_cache_multithreaded_concurrent_compile_race(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: "Path",
) -> None:
    _real_comgr_or_skip()
    monkeypatch.setenv("CHESTNUT_KERNEL_CACHE", "1")
    monkeypatch.setenv("CHESTNUT_KERNEL_CACHE_DIR", str(tmp_path))

    probe_dir = tmp_path / "probe"
    monkeypatch.setenv("CHESTNUT_KERNEL_CACHE_DIR", str(probe_dir))
    try:
        compile_hip(_CACHE_TEST_KERNEL, arch="gfx1200")
    except CompileError as error:
        pytest.skip(f"COMGR cannot compile gfx1200 kernels here: {error}")

    race_dir = tmp_path / "race"
    monkeypatch.setenv("CHESTNUT_KERNEL_CACHE_DIR", str(race_dir))
    worker_count = 8
    barrier = threading.Barrier(worker_count)

    def worker() -> tuple[bytes, str]:
        barrier.wait(timeout=10.0)
        return compile_hip_strict(_CACHE_TEST_KERNEL, include_isa=True)

    with ThreadPoolExecutor(max_workers=worker_count) as pool:
        futures = [pool.submit(worker) for _ in range(worker_count)]
        results = [future.result() for future in futures]

    ref_hsaco, ref_isa = results[0]
    assert load_hsaco(ref_hsaco).wave32
    assert ".amdhsa_kernel" in ref_isa
    for hsaco, isa_text in results[1:]:
        assert hsaco == ref_hsaco
        assert isa_text == ref_isa

    assert list(race_dir.rglob("*.tmp")) == []
    assert len(list(race_dir.rglob("*.hsaco"))) == 1
    assert len(list(race_dir.rglob("*.isa"))) == 1


def test_kernel_cache_preserves_lint_hip_kernel_failures_across_calls(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: "Path",
) -> None:
    api = _real_comgr_or_skip()
    monkeypatch.setenv("CHESTNUT_KERNEL_CACHE", "1")
    monkeypatch.setenv("CHESTNUT_KERNEL_CACHE_DIR", str(tmp_path))

    bad_warning_source = r"""
    extern "C" __attribute__((global)) void bad_sign_cached(int* out) {
      int tid = __builtin_amdgcn_workitem_id_x();
      out[tid] = 0;
    }
    """
    try:
        compile_hip(_CACHE_TEST_KERNEL, arch="gfx1200")
    except CompileError as error:
        pytest.skip(f"COMGR cannot compile gfx1200 kernels here: {error}")

    warn_dir = tmp_path / "warn"
    monkeypatch.setenv("CHESTNUT_KERNEL_CACHE_DIR", str(warn_dir))
    for _ in range(2):
        with pytest.raises(CompileError, match="-Wsign-conversion"):
            lint_hip_kernel(bad_warning_source, include_isa=False)
    assert list(warn_dir.rglob("*.hsaco")) == []

    oversized_lds_source = r"""
    extern "C" __attribute__((global, amdgpu_flat_work_group_size(256, 256)))
    void cached_oversized_lds(float* out) {
      __attribute__((shared, aligned(16))) float lds[5120];
      unsigned int tid = __builtin_amdgcn_workitem_id_x();
      lds[tid] = (float)tid;
      __builtin_amdgcn_s_barrier();
      out[tid] = lds[tid ^ 1U];
    }
    """
    lint_dir = tmp_path / "lint"
    monkeypatch.setenv("CHESTNUT_KERNEL_CACHE_DIR", str(lint_dir))
    with pytest.raises(KernelLintError, match="group_segment_size"):
        lint_hip_kernel(oversized_lds_source, include_isa=True)
    assert len(list(lint_dir.rglob("*.hsaco"))) == 1
    assert len(list(lint_dir.rglob("*.isa"))) == 1

    counts = _install_comgr_action_spies(monkeypatch, api)
    with pytest.raises(KernelLintError, match="group_segment_size"):
        lint_hip_kernel(oversized_lds_source, include_isa=True)
    assert counts["do_action"] == 0


def test_kernel_code_properties_flag_composition_and_unknown_bits() -> None:
    combined = (
        KernelCodeProperties.ENABLE_SGPR_KERNARG_SEGMENT_PTR
        | KernelCodeProperties.ENABLE_WAVEFRONT_SIZE32
    )
    assert isinstance(combined, KernelCodeProperties)
    assert combined == ((1 << 3) | (1 << 10))
    unknown_bit = 1 << 15
    kept = KernelCodeProperties(int(combined) | unknown_bit)
    assert kept & unknown_bit == unknown_bit
