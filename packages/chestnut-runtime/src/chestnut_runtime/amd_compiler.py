import contextlib
import ctypes
import functools
import hashlib
import os
import struct
import sys
import threading
from dataclasses import dataclass
from enum import KEEP, IntEnum, IntFlag
from pathlib import Path

_STATUS_SUCCESS = 0


class _ComgrDataKind(IntEnum):
    SOURCE = 1
    INCLUDE = 2
    LOG = 5
    EXECUTABLE = 8


_COMMON_HIP_HEADER_NAME = b"chestnut_common.hip.h"
_HIP_LANGUAGE_V2 = 4
_HIP_LANGUAGE_V3 = 3
_COMGR_V3_MAJOR = 3


class _ComgrActionV2(IntEnum):
    CODEGEN_TO_RELOCATABLE = 6
    LINK_TO_EXECUTABLE = 9
    COMPILE_WITH_DEVICE_LIBS = 15


class _ComgrActionV3(IntEnum):
    CODEGEN_TO_RELOCATABLE = 4
    LINK_TO_EXECUTABLE = 7
    COMPILE_WITH_DEVICE_LIBS = 12


_ELF_HEADER = struct.Struct("<16sHHIQQQIHHHHHH")
_SECTION_HEADER = struct.Struct("<IIQQQQIIQQ")
_SYMBOL = struct.Struct("<IBBHQQ")
_RELA = struct.Struct("<QQq")
_REL = struct.Struct("<QQ")
_NOTE_HEADER = struct.Struct("<III")
_KERNEL_DESCRIPTOR = struct.Struct("<III4xq20xIIIH4x")
_ELF_MAGIC = b"\x7fELF"
_U64_LE = struct.Struct("<Q")
_COMGR_META_STRUCT = struct.Struct("<QQIIII")
_LIBRARY_STAT_STRUCT = struct.Struct("<qQ")
_CACHE_SCHEMA_TAG = b"chestnut-hsaco-cache-v1"
_CACHE_SCHEMA_DIR = "v1"
_CACHE_SHARD_HEX_CHARS = 2
_CACHE_RAND_BYTES = 4
_CODEGEN_OPTIONS: tuple[str, ...] = ("-O3", "-mllvm", "-amdgpu-internalize-symbols")
_ELFCLASS64 = 2
_ELFDATA2LSB = 1
_EV_CURRENT = 1
_ET_EXEC = 2
_ET_DYN = 3
_EM_AMDGPU = 224


class _ElfSectionType(IntEnum):
    PROGBITS = 1
    SYMTAB = 2
    STRTAB = 3
    RELA = 4
    NOTE = 7
    NOBITS = 8
    REL = 9
    DYNSYM = 11


_NT_AMDGPU_METADATA = 32
_SHN_UNDEF = 0
_SHN_XINDEX = 0xFFFF
_SHN_ABS = 0xFFF1
_STT_NOTYPE = 0
_STT_OBJECT = 1
_R_AMDGPU_REL64 = 5
_U16_MAX = 0xFFFF
_MAX_MSGPACK_DEPTH = 32
_MP_POS_FIXINT_MAX = 0x7F
_MP_FIXMAP_MIN = 0x80
_MP_FIXMAP_MAX = 0x8F
_MP_FIXARRAY_MIN = 0x90
_MP_FIXARRAY_MAX = 0x9F
_MP_FIX_COUNT_MASK = 0x0F
_MP_FIXSTR_MIN = 0xA0
_MP_FIXSTR_MAX = 0xBF
_MP_FIXSTR_MASK = 0x1F
_MP_NEG_FIXINT_MIN = 0xE0
_MP_BYTE_MOD = 0x100
_MSGPACK_CONSTANTS: dict[int, bool | None] = {
    0xC0: None,
    0xC2: False,
    0xC3: True,
}
_MSGPACK_SCALARS: dict[int, struct.Struct] = {
    0xCA: struct.Struct(">f"),
    0xCB: struct.Struct(">d"),
    0xCC: struct.Struct(">B"),
    0xCD: struct.Struct(">H"),
    0xCE: struct.Struct(">I"),
    0xCF: struct.Struct(">Q"),
    0xD0: struct.Struct(">b"),
    0xD1: struct.Struct(">h"),
    0xD2: struct.Struct(">i"),
    0xD3: struct.Struct(">q"),
}
_MSGPACK_STR_LENGTHS: dict[int, struct.Struct] = {
    0xD9: struct.Struct(">B"),
    0xDA: struct.Struct(">H"),
    0xDB: struct.Struct(">I"),
}
_MSGPACK_BIN_LENGTHS: dict[int, struct.Struct] = {
    0xC4: struct.Struct(">B"),
    0xC5: struct.Struct(">H"),
    0xC6: struct.Struct(">I"),
}
_MSGPACK_ARRAY_LENGTHS: dict[int, struct.Struct] = {
    0xDC: struct.Struct(">H"),
    0xDD: struct.Struct(">I"),
}
_MSGPACK_MAP_LENGTHS: dict[int, struct.Struct] = {
    0xDE: struct.Struct(">H"),
    0xDF: struct.Struct(">I"),
}


class KernelCodeProperties(IntFlag, boundary=KEEP):
    """AMDHSA kernel descriptor ``kernel_code_properties`` bitmask."""

    ENABLE_SGPR_PRIVATE_SEGMENT_BUFFER = 1 << 0
    ENABLE_SGPR_DISPATCH_PTR = 1 << 1
    ENABLE_SGPR_QUEUE_PTR = 1 << 2
    ENABLE_SGPR_KERNARG_SEGMENT_PTR = 1 << 3
    ENABLE_SGPR_DISPATCH_ID = 1 << 4
    ENABLE_SGPR_FLAT_SCRATCH_INIT = 1 << 5
    ENABLE_SGPR_PRIVATE_SEGMENT_SIZE = 1 << 6
    ENABLE_WAVEFRONT_SIZE32 = 1 << 10
    USES_DYNAMIC_STACK = 1 << 11


ALLOWED_KERNEL_CODE_PROPERTIES_MASK = (
    KernelCodeProperties.ENABLE_SGPR_KERNARG_SEGMENT_PTR
    | KernelCodeProperties.ENABLE_WAVEFRONT_SIZE32
)

RSRC2_SCRATCH_EN = 1 << 0
RSRC2_USER_SGPR_SHIFT = 1
RSRC2_USER_SGPR_MASK = 0x1F
RSRC2_TRAP_PRESENT = 1 << 6
RSRC2_TIDIG_COMP_CNT_SHIFT = 11
RSRC2_TIDIG_COMP_CNT_MASK = 0x3
RSRC2_TIDIG_COMP_CNT_UNDEFINED = 3
MAX_PM4_USER_SGPRS = 2
PROGRAM_ENTRY_ALIGNMENT = 1 << 8


class CompileError(RuntimeError):
    def __init__(
        self,
        operation: str,
        *,
        status: int | None = None,
        status_text: str = "",
        log: str = "",
        detail: str = "",
    ) -> None:
        self.operation = operation
        self.status = status
        self.status_text = status_text
        self.log = log
        message = f"AMD COMGR {operation} failed"
        if status is not None:
            message += f" with status {status}"
            if status_text:
                message += f" ({status_text})"
        if detail:
            message += f": {detail}"
        if log:
            message += f"\nCompiler log:\n{log}"
        super().__init__(message)


class HsacoError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class AmdKernelImage:
    image: bytes
    descriptor_offset: int
    entry_point: int
    rsrc1: int
    rsrc2: int
    rsrc3: int
    wave32: bool
    private_segment_size: int
    group_segment_size: int
    kernarg_segment_size: int
    enable_dispatch_ptr: int
    enable_private_segment_sgpr: int
    kernel_code_properties: int = 0
    max_flat_workgroup_size: int | None = None
    has_hidden_kernargs: bool = False

    @property
    def scratch_en(self) -> bool:
        return bool(self.rsrc2 & RSRC2_SCRATCH_EN)

    @property
    def user_sgpr_count(self) -> int:
        return (self.rsrc2 >> RSRC2_USER_SGPR_SHIFT) & RSRC2_USER_SGPR_MASK

    @property
    def trap_present(self) -> bool:
        return bool(self.rsrc2 & RSRC2_TRAP_PRESENT)


_FORBIDDEN_CODE_PROPERTY_REASONS: tuple[tuple[KernelCodeProperties, str], ...] = (
    (
        KernelCodeProperties.ENABLE_SGPR_PRIVATE_SEGMENT_BUFFER,
        (
            "scratch private segment SGPR (ENABLE_SGPR_PRIVATE_SEGMENT_BUFFER) is unsupported "
            "(scratch/register spill forbidden)"
        ),
    ),
    (
        KernelCodeProperties.ENABLE_SGPR_DISPATCH_PTR,
        "dispatch pointer SGPR (ENABLE_SGPR_DISPATCH_PTR) is unsupported",
    ),
    (
        KernelCodeProperties.ENABLE_SGPR_QUEUE_PTR,
        "AQL queue pointer SGPR (ENABLE_SGPR_QUEUE_PTR) is unsupported",
    ),
    (
        KernelCodeProperties.ENABLE_SGPR_DISPATCH_ID,
        "AQL dispatch ID SGPR (ENABLE_SGPR_DISPATCH_ID) is unsupported",
    ),
    (
        KernelCodeProperties.ENABLE_SGPR_FLAT_SCRATCH_INIT,
        "flat scratch init SGPR (ENABLE_SGPR_FLAT_SCRATCH_INIT) is unsupported",
    ),
    (
        KernelCodeProperties.ENABLE_SGPR_PRIVATE_SEGMENT_SIZE,
        "private segment size SGPR (ENABLE_SGPR_PRIVATE_SEGMENT_SIZE) is unsupported",
    ),
    (
        KernelCodeProperties.USES_DYNAMIC_STACK,
        "dynamic stack (USES_DYNAMIC_STACK) is unsupported",
    ),
)


def _unsupported_code_properties_reason(props: int) -> str | None:
    if not 0 <= props <= _U16_MAX:
        return f"kernel_code_properties must be an unsigned 16-bit value, got {props}"
    for mask, reason in _FORBIDDEN_CODE_PROPERTY_REASONS:
        if props & mask:
            return reason
    extra_props = props & ~ALLOWED_KERNEL_CODE_PROPERTIES_MASK
    if extra_props != 0:
        return f"unsupported kernel_code_properties bits 0x{extra_props:04X}"
    if props != 0 and not (props & KernelCodeProperties.ENABLE_WAVEFRONT_SIZE32):
        return "execution requires a wave32 kernel (Wave32 ENABLE_WAVEFRONT_SIZE32=0)"
    return None


def _unsupported_rsrc2_reason(
    rsrc2: int,
    props: int,
    *,
    check_trap_present: bool,
) -> str | None:
    if check_trap_present and (rsrc2 & RSRC2_TRAP_PRESENT):
        return "trap handler (COMPUTE_PGM_RSRC2.TRAP_PRESENT=1) is unsupported"
    if (
        (rsrc2 >> RSRC2_TIDIG_COMP_CNT_SHIFT) & RSRC2_TIDIG_COMP_CNT_MASK
    ) == RSRC2_TIDIG_COMP_CNT_UNDEFINED:
        return "COMPUTE_PGM_RSRC2.TIDIG_COMP_CNT=3 is undefined"
    user_sgprs = (rsrc2 >> RSRC2_USER_SGPR_SHIFT) & RSRC2_USER_SGPR_MASK
    if user_sgprs > MAX_PM4_USER_SGPRS:
        return (
            f"COMPUTE_PGM_RSRC2 USER_SGPR count {user_sgprs} exceeds maximum {MAX_PM4_USER_SGPRS}"
        )
    if user_sgprs not in (0, MAX_PM4_USER_SGPRS):
        return (
            f"COMPUTE_PGM_RSRC2 USER_SGPR count must be 0 or {MAX_PM4_USER_SGPRS}, got {user_sgprs}"
        )
    if props != 0:
        expected_user_sgprs = (
            MAX_PM4_USER_SGPRS
            if (props & KernelCodeProperties.ENABLE_SGPR_KERNARG_SEGMENT_PTR)
            else 0
        )
        if user_sgprs != expected_user_sgprs:
            return (
                f"COMPUTE_PGM_RSRC2 USER_SGPR count {user_sgprs} does not match "
                f"ENABLE_SGPR_KERNARG_SEGMENT_PTR (expected {expected_user_sgprs})"
            )
    return None


def unsupported_pm4_abi_reason(
    kernel: AmdKernelImage,
    *,
    check_trap_present: bool = True,
) -> str | None:
    # Non-AQL PM4 populates only COMPUTE_USER_DATA_0..1 (64-bit kernarg_address) without
    # scratch ring, AQL queue/dispatch pointers, dispatch ID, flat scratch init, or traps.
    props = kernel.kernel_code_properties
    if not 0 <= props <= _U16_MAX:
        return f"kernel_code_properties must be an unsigned 16-bit value, got {props}"
    if kernel.rsrc2 & RSRC2_SCRATCH_EN:
        return (
            "scratch private segment is unsupported "
            "(COMPUTE_PGM_RSRC2.SCRATCH_EN=1; scratch/register spill forbidden)"
        )
    props_reason = _unsupported_code_properties_reason(props)
    if props_reason is not None:
        return props_reason
    return _unsupported_rsrc2_reason(
        kernel.rsrc2,
        props,
        check_trap_present=check_trap_present,
    )


class _ComgrApi:
    def __init__(self, dll: ctypes.CDLL) -> None:
        self.dll = dll
        self._bind(
            "amd_comgr_get_version",
            [ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)],
            None,
        )
        self._bind(
            "amd_comgr_status_string",
            [ctypes.c_uint32, ctypes.POINTER(ctypes.c_char_p)],
            ctypes.c_uint32,
        )
        for name in (
            "amd_comgr_create_action_info",
            "amd_comgr_create_data_set",
        ):
            self._bind(name, [ctypes.POINTER(ctypes.c_uint64)], ctypes.c_uint32)
        self._bind(
            "amd_comgr_create_data",
            [ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint64)],
            ctypes.c_uint32,
        )
        for name in (
            "amd_comgr_destroy_action_info",
            "amd_comgr_destroy_data_set",
            "amd_comgr_release_data",
        ):
            self._bind(name, [ctypes.c_uint64], ctypes.c_uint32)
        self._bind(
            "amd_comgr_action_info_set_language",
            [ctypes.c_uint64, ctypes.c_uint32],
            ctypes.c_uint32,
        )
        self._bind(
            "amd_comgr_action_info_set_isa_name",
            [ctypes.c_uint64, ctypes.c_char_p],
            ctypes.c_uint32,
        )
        self._bind(
            "amd_comgr_action_info_set_logging",
            [ctypes.c_uint64, ctypes.c_bool],
            ctypes.c_uint32,
        )
        self._bind(
            "amd_comgr_action_info_set_option_list",
            [ctypes.c_uint64, ctypes.POINTER(ctypes.c_char_p), ctypes.c_size_t],
            ctypes.c_uint32,
        )
        self._bind(
            "amd_comgr_set_data",
            [ctypes.c_uint64, ctypes.c_size_t, ctypes.c_void_p],
            ctypes.c_uint32,
        )
        self._bind(
            "amd_comgr_set_data_name",
            [ctypes.c_uint64, ctypes.c_char_p],
            ctypes.c_uint32,
        )
        self._bind(
            "amd_comgr_data_set_add",
            [ctypes.c_uint64, ctypes.c_uint64],
            ctypes.c_uint32,
        )
        self._bind(
            "amd_comgr_do_action",
            [ctypes.c_uint32, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64],
            ctypes.c_uint32,
        )
        self._bind(
            "amd_comgr_action_data_get_data",
            [ctypes.c_uint64, ctypes.c_uint32, ctypes.c_size_t, ctypes.POINTER(ctypes.c_uint64)],
            ctypes.c_uint32,
        )
        self._bind(
            "amd_comgr_get_data",
            [ctypes.c_uint64, ctypes.POINTER(ctypes.c_size_t), ctypes.c_void_p],
            ctypes.c_uint32,
        )

        major = ctypes.c_size_t()
        minor = ctypes.c_size_t()
        dll.amd_comgr_get_version(ctypes.byref(major), ctypes.byref(minor))
        self.version = (major.value, minor.value)
        is_v3 = major.value >= _COMGR_V3_MAJOR
        actions = _ComgrActionV3 if is_v3 else _ComgrActionV2
        self.hip_language = _HIP_LANGUAGE_V3 if is_v3 else _HIP_LANGUAGE_V2
        self.compile_action = actions.COMPILE_WITH_DEVICE_LIBS
        self.codegen_action = actions.CODEGEN_TO_RELOCATABLE
        self.link_action = actions.LINK_TO_EXECUTABLE

    def _bind(self, name: str, argtypes: list[object], restype: object) -> None:
        function = getattr(self.dll, name)
        function.argtypes = argtypes
        function.restype = restype


def _rocm_path() -> Path:
    return Path(os.environ.get("ROCM_PATH") or "/opt/rocm")


@functools.lru_cache(maxsize=1)
def _load_comgr() -> _ComgrApi:
    rocm_path = _rocm_path()
    if sys.platform == "darwin":
        candidates = [
            "/opt/homebrew/lib/libamd_comgr.dylib",
            "/usr/local/lib/libamd_comgr.dylib",
            "libamd_comgr.dylib",
            "amd_comgr",
            str(rocm_path / "lib/libamd_comgr.dylib"),
        ]
    else:
        candidates = ["libamd_comgr.so", "amd_comgr", str(rocm_path / "lib/libamd_comgr.so")]
    errors: list[str] = []
    for candidate in dict.fromkeys(candidates):
        try:
            return _ComgrApi(ctypes.CDLL(candidate))
        except (OSError, AttributeError) as exc:
            errors.append(f"{candidate}: {exc}")
    detail = "libamd_comgr could not be loaded; install ROCm COMGR or set ROCM_PATH. " + " | ".join(
        errors
    )
    operation = "library loading"
    raise CompileError(operation, detail=detail)


def comgr_version() -> tuple[int, int]:
    return _load_comgr().version


def _status_text(api: _ComgrApi, status: int) -> str:
    text = ctypes.c_char_p()
    if api.dll.amd_comgr_status_string(status, ctypes.byref(text)) != _STATUS_SUCCESS:
        return "unknown status"
    return (
        text.value.decode("utf-8", errors="replace") if text.value is not None else "unknown status"
    )


def _check(api: _ComgrApi, status: int, operation: str) -> None:
    if status != _STATUS_SUCCESS:
        raise CompileError(operation, status=status, status_text=_status_text(api, status))


def _set_options(api: _ComgrApi, action_info: int, options: tuple[str, ...]) -> None:
    encoded = tuple(option.encode("utf-8") for option in options)
    array = (ctypes.c_char_p * len(encoded))(*encoded)
    pointer = array if encoded else None
    _check(
        api,
        api.dll.amd_comgr_action_info_set_option_list(action_info, pointer, len(encoded)),
        "option configuration",
    )


def _read_data(api: _ComgrApi, data_set: int, kind: _ComgrDataKind, operation: str) -> bytes:
    data = ctypes.c_uint64()
    _check(
        api,
        api.dll.amd_comgr_action_data_get_data(data_set, kind, 0, ctypes.byref(data)),
        operation,
    )
    try:
        size = ctypes.c_size_t()
        _check(api, api.dll.amd_comgr_get_data(data.value, ctypes.byref(size), None), operation)
        buffer = ctypes.create_string_buffer(size.value)
        _check(
            api,
            api.dll.amd_comgr_get_data(data.value, ctypes.byref(size), buffer),
            operation,
        )
        return buffer.raw[: size.value]
    finally:
        status = api.dll.amd_comgr_release_data(data.value)
        if status != _STATUS_SUCCESS:
            error = CompileError(
                f"{operation} data release",
                status=status,
                status_text=_status_text(api, status),
            )
            active = sys.exc_info()[1]
            if active is None:
                raise error
            active.add_note(str(error))


def _action_log(api: _ComgrApi, data_set: int) -> str:
    try:
        return _read_data(api, data_set, _ComgrDataKind.LOG, "compiler log retrieval").decode(
            "utf-8", errors="replace"
        )
    except CompileError as exc:
        return f"Compiler log retrieval also failed: {exc}"


def _do_action(
    api: _ComgrApi, action: int, action_info: int, data_sets: tuple[int, int], name: str
) -> None:
    source, output = data_sets
    status = api.dll.amd_comgr_do_action(action, action_info, source, output)
    if status != _STATUS_SUCCESS:
        raise CompileError(
            name,
            status=status,
            status_text=_status_text(api, status),
            log=_action_log(api, output),
        )


def _cleanup_comgr(
    api: _ComgrApi,
    data: list[int],
    data_sets: list[int],
    action_info: int | None,
) -> CompileError | None:
    errors: list[CompileError] = []
    for handle in reversed(data):
        try:
            _check(api, api.dll.amd_comgr_release_data(handle), "data release")
        except CompileError as exc:
            errors.append(exc)
    for handle in reversed(data_sets):
        try:
            _check(api, api.dll.amd_comgr_destroy_data_set(handle), "data-set cleanup")
        except CompileError as exc:
            errors.append(exc)
    if action_info is not None:
        try:
            _check(api, api.dll.amd_comgr_destroy_action_info(action_info), "action-info cleanup")
        except CompileError as exc:
            errors.append(exc)
    if not errors:
        return None
    for error in errors[1:]:
        errors[0].add_note(str(error))
    return errors[0]


def _create_comgr_action_info(api: _ComgrApi, arch: str) -> int:
    action = ctypes.c_uint64()
    _check(api, api.dll.amd_comgr_create_action_info(ctypes.byref(action)), "action-info creation")
    action_info = action.value
    _check(
        api,
        api.dll.amd_comgr_action_info_set_language(action_info, api.hip_language),
        "HIP language selection",
    )
    isa_name = f"amdgcn-amd-amdhsa--{arch}".encode()
    _check(
        api,
        api.dll.amd_comgr_action_info_set_isa_name(action_info, isa_name),
        "ISA selection",
    )
    enable_logging = True
    _check(
        api,
        api.dll.amd_comgr_action_info_set_logging(action_info, ctypes.c_bool(enable_logging)),
        "logging configuration",
    )
    return action_info


@functools.lru_cache(maxsize=1)
def _common_hip_header_bytes() -> bytes:
    return (Path(__file__).parent / "kernels" / "chestnut_common.hip.h").read_bytes()


def _upload_comgr_data(  # noqa: PLR0913
    api: _ComgrApi,
    *,
    kind: _ComgrDataKind,
    content: bytes,
    name: bytes,
    data_set: int,
    data: list[int],
    label: str,
) -> None:
    handle = ctypes.c_uint64()
    _check(
        api,
        api.dll.amd_comgr_create_data(kind, ctypes.byref(handle)),
        f"{label} data creation",
    )
    data.append(handle.value)
    buffer = ctypes.create_string_buffer(content)
    _check(
        api,
        api.dll.amd_comgr_set_data(handle.value, len(content), buffer),
        f"{label} data upload",
    )
    _check(api, api.dll.amd_comgr_set_data_name(handle.value, name), f"{label} naming")
    _check(
        api,
        api.dll.amd_comgr_data_set_add(data_set, handle.value),
        f"{label} data-set insertion",
    )


def _upload_comgr_source(
    api: _ComgrApi,
    source: str,
    source_name: bytes,
    source_set: int,
    data: list[int],
) -> None:
    _upload_comgr_data(
        api,
        kind=_ComgrDataKind.INCLUDE,
        content=_common_hip_header_bytes(),
        name=_COMMON_HIP_HEADER_NAME,
        data_set=source_set,
        data=data,
        label="include",
    )
    _upload_comgr_data(
        api,
        kind=_ComgrDataKind.SOURCE,
        content=source.encode("utf-8"),
        name=source_name,
        data_set=source_set,
        data=data,
        label="source",
    )


def _kernel_cache_enabled() -> bool:
    raw = os.environ.get("CHESTNUT_KERNEL_CACHE")
    if raw is None or raw == "1":
        return True
    if raw == "0":
        return False
    msg = f"CHESTNUT_KERNEL_CACHE must be 0 or 1, got {raw!r}"
    raise ValueError(msg)


def kernel_cache_dir() -> Path:
    raw = os.environ.get("CHESTNUT_KERNEL_CACHE_DIR", "")
    if raw:
        return Path(raw).expanduser()
    if sys.platform == "win32":
        local_app_data = os.environ.get("LOCALAPPDATA", "")
        base = (
            Path(local_app_data).expanduser()
            if local_app_data
            else Path.home() / "AppData" / "Local"
        )
    else:
        xdg_cache = os.environ.get("XDG_CACHE_HOME", "")
        base = Path(xdg_cache).expanduser() if xdg_cache else Path.home() / ".cache"
    return base / "chestnut" / "kernels"


def _is_native_comgr_dll(dll: object) -> bool:
    return isinstance(dll, ctypes.CDLL)


def _build_compile_options(
    arch: str,
    extra_compile_flags: tuple[str, ...],
) -> tuple[str, ...]:
    rocm_include = f"-I{_rocm_path() / 'include'}"
    return (
        "-O3",
        "-mcumode",
        "--hip-version=6.0.32830",
        "-DHIP_VERSION_MAJOR=6",
        "-DHIP_VERSION_MINOR=0",
        "-DHIP_VERSION_PATCH=32830",
        "-D__HIPCC_RTC__",
        "-std=c++14",
        "-nogpuinc",
        *extra_compile_flags,
        "-Wno-gnu-line-marker",
        "-Wno-missing-prototypes",
        f"--offload-arch={arch}",
        rocm_include,
        "-Xclang",
        "-disable-llvm-passes",
        "-Xclang",
        "-aux-triple",
        "-Xclang",
        "x86_64-unknown-linux-gnu",
    )


def _frame_bytes(payload: bytes) -> bytes:
    return _U64_LE.pack(len(payload)) + payload


def _comgr_library_identity(dll: object) -> bytes:
    dll_name = getattr(dll, "_name", None)
    if isinstance(dll_name, str) and dll_name:
        path = Path(dll_name)
        with contextlib.suppress(OSError):
            if path.exists():
                real = path.resolve()
                stat_result = real.stat()
                return (
                    b"\x01"
                    + _frame_bytes(str(real).encode("utf-8"))
                    + _LIBRARY_STAT_STRUCT.pack(stat_result.st_mtime_ns, stat_result.st_size)
                )
    return b"\x00" + _frame_bytes(str(dll_name).encode("utf-8"))


def _kernel_cache_key(  # noqa: PLR0913
    api: _ComgrApi,
    *,
    source: str,
    arch: str,
    compile_options: tuple[str, ...],
    codegen_options: tuple[str, ...],
    source_name: bytes,
    include_isa: bool,
) -> str:
    hasher = hashlib.sha256()
    hasher.update(_frame_bytes(_CACHE_SCHEMA_TAG))
    hasher.update(_frame_bytes(arch.encode("utf-8")))
    hasher.update(
        _COMGR_META_STRUCT.pack(
            api.version[0],
            api.version[1],
            api.hip_language,
            api.compile_action,
            api.codegen_action,
            api.link_action,
        )
    )
    hasher.update(_comgr_library_identity(api.dll))
    hasher.update(_U64_LE.pack(len(compile_options)))
    for option in compile_options:
        hasher.update(_frame_bytes(option.encode("utf-8")))
    hasher.update(_U64_LE.pack(len(codegen_options)))
    for option in codegen_options:
        hasher.update(_frame_bytes(option.encode("utf-8")))
    hasher.update(_frame_bytes(source_name))
    hasher.update(b"\x01" if include_isa else b"\x00")
    header_bytes = _common_hip_header_bytes()
    hasher.update(_frame_bytes(_COMMON_HIP_HEADER_NAME))
    hasher.update(_U64_LE.pack(len(header_bytes)))
    hasher.update(header_bytes)
    source_bytes = source.encode("utf-8")
    hasher.update(_U64_LE.pack(len(source_bytes)))
    hasher.update(source_bytes)
    return hasher.hexdigest()


def _evict_cached_kernel(hsaco_path: Path, isa_path: Path) -> None:
    # Unlink .hsaco before .isa so concurrent readers never observe .hsaco without .isa.
    for path in (hsaco_path, isa_path):
        with contextlib.suppress(OSError):
            path.unlink(missing_ok=True)


def _read_cached_kernel(
    cache_dir: Path,
    digest: str,
    *,
    include_isa: bool,
) -> tuple[bytes, str] | None:
    shard_dir = cache_dir / _CACHE_SCHEMA_DIR / digest[:_CACHE_SHARD_HEX_CHARS]
    hsaco_path = shard_dir / f"{digest}.hsaco"
    isa_path = shard_dir / f"{digest}.isa"
    try:
        hsaco = hsaco_path.read_bytes()
    except OSError:
        return None
    if len(hsaco) < _ELF_HEADER.size or not hsaco.startswith(_ELF_MAGIC):
        _evict_cached_kernel(hsaco_path, isa_path)
        return None
    try:
        _validate_cached_hsaco(hsaco)
        isa_text = ""
        if include_isa:
            isa_text = isa_path.read_bytes().decode("utf-8")
            if not isa_text.strip():
                _evict_cached_kernel(hsaco_path, isa_path)
                return None
    except (OSError, UnicodeDecodeError, HsacoError):
        _evict_cached_kernel(hsaco_path, isa_path)
        return None
    return hsaco, isa_text


def _write_atomic_bytes(target: Path, payload: bytes, tmp_prefix: str, suffix: str) -> None:
    tmp_path = target.parent / f"{tmp_prefix}{suffix}"
    try:
        tmp_path.write_bytes(payload)
        tmp_path.replace(target)
    except OSError:
        with contextlib.suppress(OSError):
            tmp_path.unlink(missing_ok=True)
        raise


def _write_cached_kernel(
    cache_dir: Path,
    digest: str,
    hsaco: bytes,
    isa_text: str,
    *,
    include_isa: bool,
) -> None:
    if include_isa and not isa_text.strip():
        return
    shard_dir = cache_dir / _CACHE_SCHEMA_DIR / digest[:_CACHE_SHARD_HEX_CHARS]
    hsaco_path = shard_dir / f"{digest}.hsaco"
    isa_path = shard_dir / f"{digest}.isa"
    token = f".{digest}.{os.getpid()}.{threading.get_ident()}.{os.urandom(_CACHE_RAND_BYTES).hex()}"
    try:
        shard_dir.mkdir(parents=True, exist_ok=True)
        # Publish .isa before .hsaco so lock-free readers observing .hsaco never miss .isa.
        if include_isa:
            _write_atomic_bytes(isa_path, isa_text.encode("utf-8"), token, ".isa.tmp")
        _write_atomic_bytes(hsaco_path, hsaco, token, ".hsaco.tmp")
    except OSError:
        return


def _run_comgr_actions(  # noqa: PLR0913
    api: _ComgrApi,
    *,
    source: str,
    arch: str,
    compile_options: tuple[str, ...],
    codegen_options: tuple[str, ...],
    include_isa: bool,
    source_name: bytes,
    compile_operation: str,
) -> tuple[bytes, str]:
    action_info: int | None = None
    data_sets: list[int] = []
    data: list[int] = []
    try:
        action_info = _create_comgr_action_info(api, arch)
        set_count = 5 if include_isa else 4
        for _ in range(set_count):
            handle = ctypes.c_uint64()
            _check(
                api, api.dll.amd_comgr_create_data_set(ctypes.byref(handle)), "data-set creation"
            )
            data_sets.append(handle.value)
        source_set, bitcode_set, relocatable_set, executable_set = data_sets[:4]
        _upload_comgr_source(api, source, source_name, source_set, data)

        _set_options(api, action_info, compile_options)
        _do_action(
            api, api.compile_action, action_info, (source_set, bitcode_set), compile_operation
        )

        _set_options(api, action_info, codegen_options)
        _do_action(
            api, api.codegen_action, action_info, (bitcode_set, relocatable_set), "code generation"
        )

        isa_text = ""
        if include_isa:
            assembly_action = api.codegen_action + 1
            assembly_set = data_sets[4]
            _set_options(api, action_info, codegen_options)
            _do_action(
                api,
                assembly_action,
                action_info,
                (bitcode_set, assembly_set),
                "assembly generation",
            )
            isa_text = _read_data(
                api, assembly_set, _ComgrDataKind.SOURCE, "assembly retrieval"
            ).decode("utf-8", errors="replace")

        _set_options(api, action_info, ())
        _do_action(
            api,
            api.link_action,
            action_info,
            (relocatable_set, executable_set),
            "executable linking",
        )
        hsaco = _read_data(api, executable_set, _ComgrDataKind.EXECUTABLE, "executable retrieval")
        return hsaco, isa_text
    finally:
        cleanup_error = _cleanup_comgr(api, data, data_sets, action_info)
        if cleanup_error is not None:
            active = sys.exc_info()[1]
            if active is None:
                raise cleanup_error
            active.add_note(str(cleanup_error))


def _compile_hip_comgr(  # noqa: PLR0913
    source: str,
    *,
    arch: str = "gfx1200",
    extra_compile_flags: tuple[str, ...] = (),
    include_isa: bool = False,
    source_name: bytes = b"kernel.hip",
    compile_operation: str = "HIP compilation",
) -> tuple[bytes, str]:
    if not arch or "\0" in arch:
        msg = "arch must be a non-empty string without NUL characters"
        raise ValueError(msg)
    cache_configured = _kernel_cache_enabled()
    api = _load_comgr()
    compile_options = _build_compile_options(arch, extra_compile_flags)
    codegen_options = _CODEGEN_OPTIONS
    cache_dir: Path | None = None
    digest = ""
    if cache_configured and _is_native_comgr_dll(api.dll):
        with contextlib.suppress(OSError, RuntimeError):
            cache_dir = kernel_cache_dir()
        if cache_dir is not None:
            digest = _kernel_cache_key(
                api,
                source=source,
                arch=arch,
                compile_options=compile_options,
                codegen_options=codegen_options,
                source_name=source_name,
                include_isa=include_isa,
            )
            cached = _read_cached_kernel(cache_dir, digest, include_isa=include_isa)
            if cached is not None:
                return cached
    hsaco, isa_text = _run_comgr_actions(
        api,
        source=source,
        arch=arch,
        compile_options=compile_options,
        codegen_options=codegen_options,
        include_isa=include_isa,
        source_name=source_name,
        compile_operation=compile_operation,
    )
    if cache_dir is not None:
        _write_cached_kernel(
            cache_dir,
            digest,
            hsaco,
            isa_text,
            include_isa=include_isa,
        )
    return hsaco, isa_text


def compile_hip(source: str, arch: str = "gfx1200") -> bytes:
    """Compile HIP source with device libraries into an AMD HSACO executable."""
    hsaco, _isa = _compile_hip_comgr(
        source,
        arch=arch,
        include_isa=False,
        source_name=b"<null>",
        compile_operation="HIP compilation",
    )
    return hsaco


@dataclass(slots=True)
class _Section:
    name: str
    section_type: int
    address: int
    offset: int
    size: int
    link: int
    info: int
    alignment: int
    entry_size: int
    content: bytes


def _checked_range(offset: int, size: int, total: int, description: str) -> None:
    if offset < 0 or size < 0 or offset > total or size > total - offset:
        msg = f"{description} range [{offset}, {offset + size}) is outside the {total}-byte HSACO"
        raise HsacoError(msg)


def _section_name(string_table: bytes, offset: int) -> str:
    if offset >= len(string_table):
        msg = f"Section name offset {offset} is outside the section string table"
        raise HsacoError(msg)
    end = string_table.find(b"\0", offset)
    if end < 0:
        msg = f"Section name at offset {offset} is not NUL-terminated"
        raise HsacoError(msg)
    try:
        return string_table[offset:end].decode("utf-8")
    except UnicodeDecodeError as exc:
        msg = f"Section name at offset {offset} is not valid UTF-8"
        raise HsacoError(msg) from exc


def _validate_elf_identity(ident: bytes, elf_type: int, machine: int, version: int) -> None:
    if ident[:4] != b"\x7fELF":
        msg = "HSACO is not an ELF object"
        raise HsacoError(msg)
    if ident[4] != _ELFCLASS64 or ident[5] != _ELFDATA2LSB or ident[6] != _EV_CURRENT:
        msg = "HSACO must be a current-version ELF64 little-endian object"
        raise HsacoError(msg)
    if elf_type not in (_ET_EXEC, _ET_DYN) or machine != _EM_AMDGPU or version != _EV_CURRENT:
        msg = "HSACO must be an AMD GPU executable or shared ELF object"
        raise HsacoError(msg)


def _parse_sections(blob: bytes) -> list[_Section]:
    if len(blob) < _ELF_HEADER.size:
        msg = "HSACO is too short to contain an ELF64 header"
        raise HsacoError(msg)
    (
        ident,
        elf_type,
        machine,
        version,
        _entry,
        _program_offset,
        section_offset,
        _flags,
        header_size,
        _program_entry_size,
        _program_count,
        section_entry_size,
        section_count,
        string_index,
    ) = _ELF_HEADER.unpack_from(blob)
    _validate_elf_identity(ident, elf_type, machine, version)
    if header_size != _ELF_HEADER.size or section_entry_size != _SECTION_HEADER.size:
        msg = "HSACO has unsupported ELF or section-header sizes"
        raise HsacoError(msg)
    if (
        section_count == 0
        or string_index in (_SHN_UNDEF, _SHN_XINDEX)
        or string_index >= section_count
    ):
        msg = "HSACO uses missing or extended section indexes, which are unsupported"
        raise HsacoError(msg)
    _checked_range(
        section_offset,
        section_count * section_entry_size,
        len(blob),
        "Section-header table",
    )

    raw_sections = [
        _SECTION_HEADER.unpack_from(blob, section_offset + i * section_entry_size)
        for i in range(section_count)
    ]
    string_header = raw_sections[string_index]
    _checked_range(string_header[4], string_header[5], len(blob), "Section string table")
    string_table = blob[string_header[4] : string_header[4] + string_header[5]]
    sections: list[_Section] = []
    for raw in raw_sections:
        (
            name_offset,
            section_type,
            _section_flags,
            address,
            offset,
            size,
            link,
            info,
            alignment,
            entry_size,
        ) = raw
        if section_type != _ElfSectionType.NOBITS:
            _checked_range(offset, size, len(blob), f"Section {name_offset}")
        if alignment == 0:
            alignment = 1
        if alignment & (alignment - 1):
            msg = f"Section {name_offset} has non-power-of-two alignment {alignment}"
            raise HsacoError(msg)
        content = b"" if section_type == _ElfSectionType.NOBITS else blob[offset : offset + size]
        sections.append(
            _Section(
                _section_name(string_table, name_offset),
                section_type,
                address,
                offset,
                size,
                link,
                info,
                alignment,
                entry_size,
                content,
            )
        )
    return sections


def _build_image(sections: list[_Section]) -> bytearray:
    fixed = [
        section
        for section in sections
        if section.section_type == _ElfSectionType.PROGBITS and section.address != 0
    ]
    fixed.sort(key=lambda section: section.address)
    previous_end = 0
    for section in fixed:
        end = section.address + section.size
        if end < section.address:
            msg = f"Section {section.name} has an overflowing memory range"
            raise HsacoError(msg)
        if section.address < previous_end:
            msg = f"Loaded section {section.name} overlaps another loaded section"
            raise HsacoError(msg)
        previous_end = end
    image = bytearray(previous_end)
    for section in fixed:
        image[section.address : section.address + section.size] = section.content
    for section in sections:
        if section.section_type != _ElfSectionType.PROGBITS or section.address != 0:
            continue
        padding = (-len(image)) % section.alignment
        image.extend(b"\0" * padding)
        section.address = len(image)
        image.extend(section.content)
    return image


def _symbols(section: _Section) -> list[tuple[int, int, int, int, int, int]]:
    if section.section_type != _ElfSectionType.SYMTAB:
        msg = f"Relocation symbol table {section.name} is not a symbol table"
        raise HsacoError(msg)
    if section.entry_size != _SYMBOL.size or section.size % _SYMBOL.size:
        msg = f"Symbol table {section.name} has an invalid entry size or length"
        raise HsacoError(msg)
    return [
        _SYMBOL.unpack_from(section.content, offset)
        for offset in range(0, section.size, _SYMBOL.size)
    ]


def _symbol_value(
    symbol: tuple[int, int, int, int, int, int],
    sections: list[_Section],
) -> int:
    section_index = symbol[3]
    if section_index == _SHN_ABS:
        return symbol[4]
    if section_index == _SHN_UNDEF or section_index >= len(sections):
        msg = "AMD GPU relocations must reference defined symbols in loaded sections"
        raise HsacoError(msg)
    section = sections[section_index]
    if section.section_type != _ElfSectionType.PROGBITS or symbol[4] > section.size:
        msg = f"Relocation symbol points outside loaded section {section.name}"
        raise HsacoError(msg)
    return section.address + symbol[4]


def _apply_relocation(
    image: bytearray,
    sections: list[_Section],
    target: _Section,
    symbols: list[tuple[int, int, int, int, int, int]],
    relocation: tuple[int, int, int],
) -> None:
    relative_offset, info, addend = relocation
    _checked_range(relative_offset, 8, target.size, f"Relocation in {target.name}")
    symbol_index = info >> 32
    relocation_type = info & 0xFFFFFFFF
    if symbol_index >= len(symbols):
        msg = f"Relocation in {target.name} references missing symbol {symbol_index}"
        raise HsacoError(msg)
    if target.name == ".eh_frame":
        return
    if relocation_type != _R_AMDGPU_REL64:
        msg = f"Unsupported AMD GPU relocation type {relocation_type} in {target.name}"
        raise HsacoError(msg)
    location = target.address + relative_offset
    value = _symbol_value(symbols[symbol_index], sections) - location + addend
    if not -(1 << 63) <= value < (1 << 63):
        msg = f"R_AMDGPU_REL64 value in {target.name} does not fit signed 64 bits"
        raise HsacoError(msg)
    image[location : location + 8] = struct.pack("<q", value)


def _apply_relocations(image: bytearray, sections: list[_Section]) -> None:
    symbol_tables: dict[int, list[tuple[int, int, int, int, int, int]]] = {}
    for relocation_section in sections:
        if relocation_section.section_type not in (_ElfSectionType.REL, _ElfSectionType.RELA):
            continue
        is_rela = relocation_section.section_type == _ElfSectionType.RELA
        entry_size = _RELA.size if is_rela else _REL.size
        if relocation_section.entry_size != entry_size or relocation_section.size % entry_size:
            msg = (
                f"Relocation section {relocation_section.name} has an invalid entry size or length"
            )
            raise HsacoError(msg)
        if relocation_section.info >= len(sections) or relocation_section.link >= len(sections):
            msg = f"Relocation section {relocation_section.name} has invalid section links"
            raise HsacoError(msg)
        target = sections[relocation_section.info]
        if target.section_type != _ElfSectionType.PROGBITS:
            msg = f"Relocation target {target.name} is not loaded into the HSACO image"
            raise HsacoError(msg)
        if relocation_section.link not in symbol_tables:
            symbol_tables[relocation_section.link] = _symbols(sections[relocation_section.link])
        symbols = symbol_tables[relocation_section.link]
        for offset in range(0, relocation_section.size, entry_size):
            if is_rela:
                relocation = _RELA.unpack_from(relocation_section.content, offset)
            else:
                relative_offset, info = _REL.unpack_from(relocation_section.content, offset)
                relocation = (relative_offset, info, 0)
            _apply_relocation(image, sections, target, symbols, relocation)


def _collect_section_kd_symbols(  # noqa: PLR0913
    section: _Section,
    strtab: bytes,
    rodata_index: int,
    rodata: _Section,
    *,
    rodata_had_fixed_address: bool,
    descriptors: dict[str, int],
) -> None:
    for offset in range(0, section.size, _SYMBOL.size):
        name_offset, info, _other, shndx, st_value, _st_size = _SYMBOL.unpack_from(
            section.content, offset
        )
        if name_offset == 0:
            continue
        symbol_name = _section_name(strtab, name_offset)
        if not symbol_name.endswith(".kd") or symbol_name == ".kd":
            continue
        if (info & 0xF) not in (_STT_NOTYPE, _STT_OBJECT):
            continue
        if shndx != rodata_index:
            msg = f"Kernel descriptor symbol {symbol_name!r} is not in .rodata"
            raise HsacoError(msg)
        # In ET_EXEC/ET_DYN sections with pre-assigned virtual addresses, st_value is a VA;
        # in synthetic sections laid out from sh_addr == 0, st_value is section-relative.
        descriptor_address = st_value if rodata_had_fixed_address else rodata.address + st_value
        if not (
            rodata.address <= descriptor_address
            and descriptor_address + _KERNEL_DESCRIPTOR.size <= rodata.address + rodata.size
        ):
            msg = (
                f"Kernel descriptor symbol {symbol_name!r} at 0x{descriptor_address:X} "
                "lies outside .rodata"
            )
            raise HsacoError(msg)
        kernel = symbol_name[:-3]
        existing = descriptors.get(kernel)
        if existing is not None and existing != descriptor_address:
            msg = f"Conflicting kernel descriptor addresses for {symbol_name!r} in HSACO"
            raise HsacoError(msg)
        descriptors[kernel] = descriptor_address


def _kernel_descriptor_symbols(
    sections: list[_Section],
    fixed_addresses: list[bool],
    rodata_index: int,
) -> dict[str, int]:
    rodata = sections[rodata_index]
    rodata_had_fixed_address = fixed_addresses[rodata_index]
    descriptors: dict[str, int] = {}
    for section in sections:
        if section.section_type not in (_ElfSectionType.SYMTAB, _ElfSectionType.DYNSYM):
            continue
        if section.entry_size != _SYMBOL.size or section.size % _SYMBOL.size:
            msg = f"Symbol table {section.name} has an invalid entry size or length"
            raise HsacoError(msg)
        if section.link == _SHN_UNDEF:
            continue
        if (
            section.link >= len(sections)
            or sections[section.link].section_type != _ElfSectionType.STRTAB
        ):
            msg = f"Symbol table {section.name} has an invalid string-table link"
            raise HsacoError(msg)
        _collect_section_kd_symbols(
            section,
            sections[section.link].content,
            rodata_index,
            rodata,
            rodata_had_fixed_address=rodata_had_fixed_address,
            descriptors=descriptors,
        )
    return descriptors


def _select_descriptor_address(
    descriptors: dict[str, int],
    rodata_address: int,
    kernel_name: str | None,
) -> int:
    if kernel_name is not None:
        if kernel_name not in descriptors:
            available = ", ".join(sorted(descriptors)) or "none"
            msg = (
                f"Kernel descriptor '{kernel_name}.kd' not found in HSACO "
                f"(available kernels: {available})"
            )
            raise HsacoError(msg)
        return descriptors[kernel_name]
    if len(descriptors) > 1:
        available = ", ".join(sorted(descriptors))
        msg = f"HSACO contains multiple kernels ({available}); pass kernel_name=... to load_hsaco"
        raise HsacoError(msg)
    if len(descriptors) == 1:
        return next(iter(descriptors.values()))
    return rodata_address


def _mp_unpack_uint(fmt: struct.Struct, buf: bytes, pos: int) -> tuple[int, int]:
    if pos + fmt.size > len(buf):
        msg = "Truncated AMDGPU metadata MsgPack integer"
        raise HsacoError(msg)
    return int(fmt.unpack_from(buf, pos)[0]), pos + fmt.size


def _mp_read_slice(buf: bytes, pos: int, length: int) -> tuple[bytes, int]:
    if length < 0 or pos + length > len(buf):
        msg = "Truncated AMDGPU metadata MsgPack payload"
        raise HsacoError(msg)
    return buf[pos : pos + length], pos + length


def _mp_decode_str(buf: bytes, pos: int, length: int) -> tuple[str, int]:
    raw, next_pos = _mp_read_slice(buf, pos, length)
    try:
        return raw.decode("utf-8"), next_pos
    except UnicodeDecodeError as exc:
        msg = "Invalid UTF-8 string in AMDGPU metadata MsgPack"
        raise HsacoError(msg) from exc


def _mp_decode_array(buf: bytes, pos: int, count: int, depth: int) -> tuple[list[object], int]:
    if depth > _MAX_MSGPACK_DEPTH:
        msg = "AMDGPU metadata MsgPack exceeds maximum nesting depth"
        raise HsacoError(msg)
    if count > len(buf) - pos:
        msg = "Truncated AMDGPU metadata MsgPack array"
        raise HsacoError(msg)
    items: list[object] = []
    for _ in range(count):
        item, pos = _mp_decode_value(buf, pos, depth)
        items.append(item)
    return items, pos


def _mp_decode_map(
    buf: bytes, pos: int, count: int, depth: int
) -> tuple[dict[object, object], int]:
    if depth > _MAX_MSGPACK_DEPTH:
        msg = "AMDGPU metadata MsgPack exceeds maximum nesting depth"
        raise HsacoError(msg)
    if count * 2 > len(buf) - pos:
        msg = "Truncated AMDGPU metadata MsgPack map"
        raise HsacoError(msg)
    mapping: dict[object, object] = {}
    for _ in range(count):
        key, pos = _mp_decode_value(buf, pos, depth)
        value, pos = _mp_decode_value(buf, pos, depth)
        if not isinstance(key, (str, int, bytes, bool)):
            msg = "Invalid unhashable map key in AMDGPU metadata MsgPack"
            raise HsacoError(msg)
        mapping[key] = value
    return mapping, pos


def _mp_decode_variable(opcode: int, buf: bytes, pos: int, depth: int) -> tuple[object, int]:
    str_fmt = _MSGPACK_STR_LENGTHS.get(opcode)
    if str_fmt is not None:
        length, pos = _mp_unpack_uint(str_fmt, buf, pos)
        return _mp_decode_str(buf, pos, length)
    bin_fmt = _MSGPACK_BIN_LENGTHS.get(opcode)
    if bin_fmt is not None:
        length, pos = _mp_unpack_uint(bin_fmt, buf, pos)
        return _mp_read_slice(buf, pos, length)
    arr_fmt = _MSGPACK_ARRAY_LENGTHS.get(opcode)
    if arr_fmt is not None:
        count, pos = _mp_unpack_uint(arr_fmt, buf, pos)
        return _mp_decode_array(buf, pos, count, depth + 1)
    map_fmt = _MSGPACK_MAP_LENGTHS.get(opcode)
    if map_fmt is not None:
        count, pos = _mp_unpack_uint(map_fmt, buf, pos)
        return _mp_decode_map(buf, pos, count, depth + 1)
    msg = f"Unsupported AMDGPU metadata MsgPack opcode 0x{opcode:02X}"
    raise HsacoError(msg)


def _mp_decode_value(buf: bytes, pos: int, depth: int) -> tuple[object, int]:
    if pos >= len(buf):
        msg = "Truncated AMDGPU metadata MsgPack stream"
        raise HsacoError(msg)
    opcode = buf[pos]
    pos += 1
    if opcode <= _MP_POS_FIXINT_MAX:
        return opcode, pos
    if opcode >= _MP_NEG_FIXINT_MIN:
        return opcode - _MP_BYTE_MOD, pos
    if _MP_FIXSTR_MIN <= opcode <= _MP_FIXSTR_MAX:
        return _mp_decode_str(buf, pos, opcode & _MP_FIXSTR_MASK)
    if _MP_FIXARRAY_MIN <= opcode <= _MP_FIXARRAY_MAX:
        return _mp_decode_array(buf, pos, opcode & _MP_FIX_COUNT_MASK, depth + 1)
    if _MP_FIXMAP_MIN <= opcode <= _MP_FIXMAP_MAX:
        return _mp_decode_map(buf, pos, opcode & _MP_FIX_COUNT_MASK, depth + 1)
    if opcode in _MSGPACK_CONSTANTS:
        return _MSGPACK_CONSTANTS[opcode], pos
    scalar_fmt = _MSGPACK_SCALARS.get(opcode)
    if scalar_fmt is not None:
        if pos + scalar_fmt.size > len(buf):
            msg = "Truncated AMDGPU metadata MsgPack scalar"
            raise HsacoError(msg)
        return scalar_fmt.unpack_from(buf, pos)[0], pos + scalar_fmt.size
    return _mp_decode_variable(opcode, buf, pos, depth)


def _decode_amdgpu_metadata_msgpack(desc: bytes) -> dict[object, object]:
    if not desc:
        msg = "Empty AMDGPU metadata MsgPack payload"
        raise HsacoError(msg)
    root, consumed = _mp_decode_value(desc, 0, 0)
    if consumed != len(desc):
        msg = "AMDGPU metadata MsgPack has trailing unconsumed bytes"
        raise HsacoError(msg)
    if not isinstance(root, dict):
        msg = "AMDGPU metadata MsgPack root must be a map"
        raise HsacoError(msg)
    return dict(root.items())


def _read_amdgpu_metadata_note(sections: list[_Section]) -> dict[object, object] | None:
    metadata: dict[object, object] | None = None
    for section in sections:
        if section.section_type != _ElfSectionType.NOTE:
            continue
        content = section.content
        offset = 0
        while offset < len(content):
            if len(content) - offset < _NOTE_HEADER.size:
                msg = "Truncated ELF note header in HSACO"
                raise HsacoError(msg)
            namesz, descsz, note_type = _NOTE_HEADER.unpack_from(content, offset)
            name_start = offset + _NOTE_HEADER.size
            name_end = name_start + namesz
            desc_start = name_start + ((namesz + 3) & ~3)
            desc_end = desc_start + descsz
            if name_end > len(content) or desc_end > len(content):
                msg = "Truncated ELF note payload in HSACO"
                raise HsacoError(msg)
            offset = desc_start + ((descsz + 3) & ~3)
            if (
                note_type == _NT_AMDGPU_METADATA
                and content[name_start:name_end].rstrip(b"\0") == b"AMDGPU"
            ):
                if metadata is not None:
                    msg = "HSACO contains multiple NT_AMDGPU_METADATA notes"
                    raise HsacoError(msg)
                metadata = _decode_amdgpu_metadata_msgpack(content[desc_start:desc_end])
    return metadata


def _select_note_kernel_entry(
    kernels: list[dict[object, object]],
    selected_name: str | None,
) -> dict[object, object]:
    if selected_name is not None:
        kd_symbol = f"{selected_name}.kd"
        matched = next(
            (
                entry
                for entry in kernels
                if entry.get(".symbol") == kd_symbol or entry.get(".name") == selected_name
            ),
            None,
        )
        if matched is not None:
            return matched
        if len(kernels) == 1:
            return kernels[0]
        msg = f"Kernel {selected_name!r} not found in AMDGPU .note metadata"
        raise HsacoError(msg)
    if len(kernels) == 1:
        return kernels[0]
    msg = "AMDGPU .note metadata contains multiple kernels without a selected kernel"
    raise HsacoError(msg)


def _parse_note_kernel_entry(entry: dict[object, object]) -> tuple[int | None, bool]:
    raw_max_wg = entry.get(".max_flat_workgroup_size")
    if raw_max_wg is None:
        max_flat_wg: int | None = None
    elif isinstance(raw_max_wg, int) and not isinstance(raw_max_wg, bool) and raw_max_wg > 0:
        max_flat_wg = raw_max_wg
    else:
        msg = f"Invalid .max_flat_workgroup_size {raw_max_wg!r} in AMDGPU .note metadata"
        raise HsacoError(msg)

    raw_args = entry.get(".args", ())
    if not isinstance(raw_args, (list, tuple)):
        msg = "Invalid .args in AMDGPU .note metadata"
        raise HsacoError(msg)
    has_hidden = False
    for arg in raw_args:
        if not isinstance(arg, dict):
            msg = "Invalid .args entry in AMDGPU .note metadata"
            raise HsacoError(msg)
        value_kind = arg.get(".value_kind", "")
        if not isinstance(value_kind, str):
            msg = "Invalid .value_kind in AMDGPU .note metadata"
            raise HsacoError(msg)
        if value_kind.startswith("hidden_"):
            has_hidden = True
    return max_flat_wg, has_hidden


def _extract_note_kernel_metadata(
    sections: list[_Section],
    selected_name: str | None,
) -> tuple[int | None, bool]:
    metadata = _read_amdgpu_metadata_note(sections)
    if metadata is None:
        return None, False
    raw_kernels = metadata.get("amdhsa.kernels")
    if not isinstance(raw_kernels, list) or not raw_kernels:
        msg = "amdhsa.kernels must be a non-empty MsgPack array in AMDGPU .note metadata"
        raise HsacoError(msg)
    kernels: list[dict[object, object]] = []
    for item in raw_kernels:
        if not isinstance(item, dict):
            msg = "amdhsa.kernels entries must be MsgPack maps"
            raise HsacoError(msg)
        kernels.append(dict(item.items()))
    entry = _select_note_kernel_entry(kernels, selected_name)
    return _parse_note_kernel_entry(entry)


def _relocate_hsaco(
    blob: bytes,
) -> tuple[list[_Section], bytearray, _Section, dict[str, int]]:
    sections = _parse_sections(blob)
    fixed_addresses = [section.address != 0 for section in sections]
    image = _build_image(sections)
    _apply_relocations(image, sections)
    rodata_indices = [idx for idx, section in enumerate(sections) if section.name == ".rodata"]
    if len(rodata_indices) != 1:
        msg = f"HSACO must contain exactly one .rodata section, found {len(rodata_indices)}"
        raise HsacoError(msg)
    rodata_index = rodata_indices[0]
    rodata = sections[rodata_index]
    if rodata.section_type != _ElfSectionType.PROGBITS or rodata.size < _KERNEL_DESCRIPTOR.size:
        msg = "HSACO .rodata section is too small for a kernel descriptor"
        raise HsacoError(msg)
    descriptors = _kernel_descriptor_symbols(sections, fixed_addresses, rodata_index)
    return sections, image, rodata, descriptors


def _validate_descriptor_entry(image: bytearray, descriptor_address: int) -> None:
    _checked_range(descriptor_address, _KERNEL_DESCRIPTOR.size, len(image), "Kernel descriptor")
    entry_offset = int(_KERNEL_DESCRIPTOR.unpack_from(image, descriptor_address)[3])
    entry_point = descriptor_address + entry_offset
    if not 0 <= entry_point < len(image):
        msg = f"Kernel entry point {entry_point} is outside the loaded HSACO image"
        raise HsacoError(msg)


def _validate_cached_hsaco(blob: bytes) -> None:
    sections, image, rodata, descriptors = _relocate_hsaco(blob)
    if not descriptors:
        _extract_note_kernel_metadata(sections, None)
        _validate_descriptor_entry(image, rodata.address)
        return
    for name, descriptor_address in descriptors.items():
        _extract_note_kernel_metadata(sections, name)
        _validate_descriptor_entry(image, descriptor_address)


def load_hsaco(blob: bytes, kernel_name: str | None = None) -> AmdKernelImage:
    """Relocate an ELF64 HSACO and extract the selected (or sole) kernel descriptor."""
    if kernel_name is not None:
        if not isinstance(kernel_name, str):
            msg = f"kernel_name must be a str or None, got {type(kernel_name).__name__}"
            raise TypeError(msg)
        if not kernel_name.strip() or "\0" in kernel_name:
            msg = "kernel_name must be a non-empty string without NUL characters"
            raise HsacoError(msg)
    sections, image, rodata, descriptors = _relocate_hsaco(blob)
    descriptor_address = _select_descriptor_address(descriptors, rodata.address, kernel_name)
    selected_name = (
        kernel_name
        if kernel_name is not None
        else (next(iter(descriptors)) if len(descriptors) == 1 else None)
    )
    max_flat_wg, has_hidden_kernargs = _extract_note_kernel_metadata(sections, selected_name)
    _checked_range(descriptor_address, _KERNEL_DESCRIPTOR.size, len(image), "Kernel descriptor")
    (
        group_size,
        private_size,
        kernarg_size,
        entry_offset,
        rsrc3,
        rsrc1,
        rsrc2,
        properties,
    ) = _KERNEL_DESCRIPTOR.unpack_from(image, descriptor_address)
    entry_point = descriptor_address + entry_offset
    if not 0 <= entry_point < len(image):
        msg = f"Kernel entry point {entry_point} is outside the loaded HSACO image"
        raise HsacoError(msg)
    granulated_lds = ((group_size + 511) // 512) & 0x1FF
    return AmdKernelImage(
        image=bytes(image).ljust((len(image) + 3) & ~3, b"\0"),
        descriptor_offset=descriptor_address,
        entry_point=entry_point,
        rsrc1=rsrc1,
        rsrc2=rsrc2 | (granulated_lds << 15),
        rsrc3=rsrc3,
        wave32=bool(properties & KernelCodeProperties.ENABLE_WAVEFRONT_SIZE32),
        private_segment_size=private_size,
        group_segment_size=group_size,
        kernarg_segment_size=kernarg_size,
        enable_dispatch_ptr=properties & KernelCodeProperties.ENABLE_SGPR_DISPATCH_PTR,
        enable_private_segment_sgpr=(
            properties & KernelCodeProperties.ENABLE_SGPR_PRIVATE_SEGMENT_BUFFER
        ),
        kernel_code_properties=properties,
        max_flat_workgroup_size=max_flat_wg,
        has_hidden_kernargs=has_hidden_kernargs,
    )
