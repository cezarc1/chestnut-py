from dataclasses import dataclass

from chestnut_runtime.amd_compiler import (
    PROGRAM_ENTRY_ALIGNMENT,
    AmdKernelImage,
    unsupported_pm4_abi_reason,
)
from chestnut_runtime.memory import MemorySpan

AMD_CUSTOM_MAX_IMAGE_BYTES = 131072
AMD_CUSTOM_MAX_KERNARG_BYTES = 256
AMD_CUSTOM_MAX_LDS_BYTES = 65536
AMD_CUSTOM_WAVE32_THREADS = 32
AMD_CUSTOM_MAX_LOCAL_THREADS = 1024
AMD_CUSTOM_DEFAULT_LOCAL_THREADS = 256
AMD_CUSTOM_MAX_GRID_X = 0xFFFFFFFF
AMD_CUSTOM_MAX_GRID_YZ = 0xFFFF
AMD_CUSTOM_LOCAL_THREAD_CHOICES: frozenset[int] = frozenset(
    range(AMD_CUSTOM_WAVE32_THREADS, AMD_CUSTOM_MAX_LOCAL_THREADS + 1, AMD_CUSTOM_WAVE32_THREADS)
)

_DWORD_SIZE = 4
_PROGRAM_ALIGNMENT = PROGRAM_ENTRY_ALIGNMENT
_SPAN_TUPLE_LENGTH = 2
_DISPATCH_DIMS = 3
_U32_MAX = 0xFFFFFFFF
_U64_LIMIT = 1 << 64


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


@dataclass(frozen=True, slots=True)
class AmdCustomLaunchSpec:
    kernel: AmdKernelImage
    kernargs: bytes
    global_threads: int | None = None
    local_threads: int | None = None
    read_spans: tuple[tuple[int, int], ...] = ()
    write_spans: tuple[tuple[int, int], ...] = ()
    kernel_name: str = "custom_kernel"
    sizes: tuple[int, ...] = ()
    allow_empty_spans: bool = False
    global_size: tuple[int, int, int] | None = None
    local_size: tuple[int, int, int] | None = None


def _validate_kernel_binary(
    kernel: AmdKernelImage,
    label: str,
    *,
    max_image_bytes: int | None,
) -> None:
    if not isinstance(kernel.image, bytes):
        msg = f"{label}: kernel.image must be bytes, got {type(kernel.image).__name__}"
        raise TypeError(msg)
    if not kernel.image or len(kernel.image) % _DWORD_SIZE != 0:
        msg = f"{label}: kernel image must be nonempty and 4-byte aligned"
        raise ValueError(msg)
    if max_image_bytes is not None and len(kernel.image) > max_image_bytes:
        msg = f"{label}: kernel image size {len(kernel.image)} exceeds {max_image_bytes} bytes"
        raise ValueError(msg)
    if not _is_int(kernel.entry_point) or not 0 <= kernel.entry_point < len(kernel.image):
        msg = f"{label}: entry_point {kernel.entry_point!r} is outside the kernel image"
        raise ValueError(msg)
    if kernel.entry_point % _PROGRAM_ALIGNMENT != 0:
        msg = (
            f"{label}: entry_point 0x{kernel.entry_point:X} must be aligned to "
            f"{_PROGRAM_ALIGNMENT} bytes"
        )
        raise ValueError(msg)


def _validate_kernel_rsrc_words(kernel: AmdKernelImage, label: str) -> None:
    for field_name, value in (
        ("rsrc1", kernel.rsrc1),
        ("rsrc2", kernel.rsrc2),
        ("rsrc3", kernel.rsrc3),
    ):
        if not _is_int(value):
            msg = f"{label}: {field_name} must be an integer, got {value!r}"
            raise TypeError(msg)
        if not 0 <= value <= _U32_MAX:
            msg = f"{label}: {field_name} must be an unsigned 32-bit value, got {value}"
            raise ValueError(msg)


def _validate_kernel_note_metadata(kernel: AmdKernelImage, label: str) -> None:
    if not isinstance(kernel.has_hidden_kernargs, bool):
        msg = (
            f"{label}: has_hidden_kernargs must be a bool, "
            f"got {type(kernel.has_hidden_kernargs).__name__}"
        )
        raise TypeError(msg)
    if kernel.has_hidden_kernargs:
        msg = (
            f"{label}: AMDHSA implicit hidden kernargs (such as "
            "__builtin_amdgcn_workgroup_size_*) are unsupported on custom PM4 launches"
        )
        raise ValueError(msg)
    max_flat_wg = kernel.max_flat_workgroup_size
    if max_flat_wg is not None:
        if not _is_int(max_flat_wg):
            msg = (
                f"{label}: max_flat_workgroup_size must be an integer or None, got {max_flat_wg!r}"
            )
            raise TypeError(msg)
        if not 1 <= max_flat_wg <= AMD_CUSTOM_MAX_LOCAL_THREADS:
            msg = (
                f"{label}: max_flat_workgroup_size must be in "
                f"[1, {AMD_CUSTOM_MAX_LOCAL_THREADS}], got {max_flat_wg}"
            )
            raise ValueError(msg)


def _validate_kernel_abi(kernel: AmdKernelImage, label: str) -> None:
    _validate_kernel_rsrc_words(kernel, label)
    if not _is_int(kernel.kernel_code_properties):
        msg = (
            f"{label}: kernel_code_properties must be an integer, "
            f"got {kernel.kernel_code_properties!r}"
        )
        raise TypeError(msg)
    if not _is_int(kernel.private_segment_size) or not _is_int(kernel.enable_private_segment_sgpr):
        msg = f"{label}: kernel private segment fields must be integers"
        raise TypeError(msg)
    if kernel.private_segment_size != 0 or kernel.enable_private_segment_sgpr != 0:
        msg = (
            f"{label}: scratch private segment is unsupported "
            f"(private_segment_size={kernel.private_segment_size}, "
            f"enable_private_segment_sgpr={kernel.enable_private_segment_sgpr})"
        )
        raise ValueError(msg)
    if not _is_int(kernel.enable_dispatch_ptr) or kernel.enable_dispatch_ptr != 0:
        msg = f"{label}: dispatch pointer SGPR is unsupported"
        raise ValueError(msg)
    if not isinstance(kernel.wave32, bool) or not kernel.wave32:
        msg = f"{label}: custom kernel execution requires a wave32 kernel"
        raise ValueError(msg)
    abi_reason = unsupported_pm4_abi_reason(kernel, check_trap_present=True)
    if abi_reason is not None:
        msg = f"{label}: {abi_reason}"
        raise ValueError(msg)
    _validate_kernel_note_metadata(kernel, label)


def _validate_kernel_resources(kernel: AmdKernelImage, kernargs: bytes, label: str) -> None:
    _validate_kernel_abi(kernel, label)
    if not _is_int(kernel.group_segment_size):
        msg = f"{label}: group_segment_size must be an integer, got {kernel.group_segment_size!r}"
        raise TypeError(msg)
    if not 0 <= kernel.group_segment_size <= AMD_CUSTOM_MAX_LDS_BYTES:
        msg = (
            f"{label}: kernel LDS (group_segment_size={kernel.group_segment_size}) must be in "
            f"[0, {AMD_CUSTOM_MAX_LDS_BYTES}]"
        )
        raise ValueError(msg)
    if not _is_int(kernel.kernarg_segment_size):
        msg = (
            f"{label}: kernarg_segment_size must be an integer, got {kernel.kernarg_segment_size!r}"
        )
        raise TypeError(msg)
    if kernel.kernarg_segment_size < 0 or kernel.kernarg_segment_size % _DWORD_SIZE != 0:
        msg = (
            f"{label}: kernarg_segment_size {kernel.kernarg_segment_size} must be nonnegative "
            f"and 4-byte aligned"
        )
        raise ValueError(msg)
    if kernel.kernarg_segment_size > AMD_CUSTOM_MAX_KERNARG_BYTES:
        msg = (
            f"{label}: kernarg_segment_size {kernel.kernarg_segment_size} exceeds "
            f"{AMD_CUSTOM_MAX_KERNARG_BYTES} bytes"
        )
        raise ValueError(msg)
    if len(kernargs) > AMD_CUSTOM_MAX_KERNARG_BYTES:
        msg = f"{label}: kernarg size {len(kernargs)} exceeds {AMD_CUSTOM_MAX_KERNARG_BYTES} bytes"
        raise ValueError(msg)
    if len(kernargs) != kernel.kernarg_segment_size:
        msg = (
            f"{label}: kernargs length ({len(kernargs)} bytes) must equal "
            f"kernel.kernarg_segment_size ({kernel.kernarg_segment_size} bytes)"
        )
        raise ValueError(msg)


def _validate_dim3(field_name: str, dims: object) -> tuple[int, int, int]:
    if not isinstance(dims, tuple):
        msg = f"{field_name} must be a 3-tuple of integers, got {type(dims).__name__}"
        raise TypeError(msg)
    if len(dims) != _DISPATCH_DIMS:
        msg = f"{field_name} must contain 3 dimensions, got {len(dims)}"
        raise ValueError(msg)
    x, y, z = dims
    for entry in (x, y, z):
        if not _is_int(entry):
            msg = f"{field_name} entries must be integers, got {entry!r}"
            raise TypeError(msg)
    return int(x), int(y), int(z)


def _resolve_1d_launch_dimensions(
    spec: AmdCustomLaunchSpec,
) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    if spec.global_threads is None:
        msg = (
            "global_threads must be specified for 1D launches "
            "(or pass global_size and local_size for 3D launches)"
        )
        raise ValueError(msg)
    local = AMD_CUSTOM_DEFAULT_LOCAL_THREADS if spec.local_threads is None else spec.local_threads
    if not _is_int(local):
        msg = f"local_threads must be an integer, got {local!r}"
        raise TypeError(msg)
    if local not in AMD_CUSTOM_LOCAL_THREAD_CHOICES:
        choices = sorted(AMD_CUSTOM_LOCAL_THREAD_CHOICES)
        msg = f"local_threads must be one of {choices}, got {local}"
        raise ValueError(msg)
    global_threads = spec.global_threads
    if not _is_int(global_threads):
        msg = f"global_threads must be an integer, got {global_threads!r}"
        raise TypeError(msg)
    if not 0 < global_threads <= AMD_CUSTOM_MAX_GRID_X:
        msg = f"global_threads must be in (0, {AMD_CUSTOM_MAX_GRID_X}], got {global_threads}"
        raise ValueError(msg)
    if global_threads % local != 0:
        msg = f"global_threads ({global_threads}) must be a multiple of local_threads ({local})"
        raise ValueError(msg)
    return (global_threads, 1, 1), (local, 1, 1)


def _resolve_3d_launch_dimensions(
    spec: AmdCustomLaunchSpec,
) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    if spec.global_threads is not None or spec.local_threads is not None:
        msg = (
            "cannot mix 1D (global_threads/local_threads) and "
            "3D (global_size/local_size) launch dimensions"
        )
        raise ValueError(msg)
    if spec.global_size is None or spec.local_size is None:
        msg = "3D custom launch requires both global_size and local_size"
        raise ValueError(msg)
    lx, ly, lz = _validate_dim3("local_size", spec.local_size)
    gx, gy, gz = _validate_dim3("global_size", spec.global_size)
    if any(not 1 <= dim <= AMD_CUSTOM_MAX_LOCAL_THREADS for dim in (lx, ly, lz)):
        msg = (
            f"local_size dimensions must each be in [1, {AMD_CUSTOM_MAX_LOCAL_THREADS}], "
            f"got {(lx, ly, lz)}"
        )
        raise ValueError(msg)
    flat_local = lx * ly * lz
    if (
        not AMD_CUSTOM_WAVE32_THREADS <= flat_local <= AMD_CUSTOM_MAX_LOCAL_THREADS
        or flat_local % AMD_CUSTOM_WAVE32_THREADS != 0
    ):
        msg = (
            f"local_size product ({flat_local} threads) must be a multiple of "
            f"{AMD_CUSTOM_WAVE32_THREADS} in "
            f"[{AMD_CUSTOM_WAVE32_THREADS}, {AMD_CUSTOM_MAX_LOCAL_THREADS}]"
        )
        raise ValueError(msg)
    for axis_name, g_dim, l_dim, max_grid in (
        ("X", gx, lx, AMD_CUSTOM_MAX_GRID_X),
        ("Y", gy, ly, AMD_CUSTOM_MAX_GRID_YZ),
        ("Z", gz, lz, AMD_CUSTOM_MAX_GRID_YZ),
    ):
        if not 0 < g_dim <= _U32_MAX:
            msg = f"global_size {axis_name} ({g_dim}) must be in (0, {_U32_MAX}]"
            raise ValueError(msg)
        if g_dim % l_dim != 0:
            msg = (
                f"global_size {axis_name} ({g_dim}) must be divisible by "
                f"local_size {axis_name} ({l_dim})"
            )
            raise ValueError(msg)
        if g_dim // l_dim > max_grid:
            # RDNA4 gfx1200 SPI packs 16-bit (wz << 16) | wy into 32-bit ttmp7.
            msg = (
                f"workgroup count {g_dim // l_dim} along {axis_name} exceeds RDNA4 16-bit "
                f"Y/Z grid limit {max_grid}"
            )
            raise ValueError(msg)
    return (gx, gy, gz), (lx, ly, lz)


def resolve_custom_launch_dimensions(
    spec: AmdCustomLaunchSpec,
) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    if not isinstance(spec, AmdCustomLaunchSpec):
        msg = f"spec must be an AmdCustomLaunchSpec, got {type(spec).__name__}"
        raise TypeError(msg)
    if spec.global_size is None and spec.local_size is None:
        return _resolve_1d_launch_dimensions(spec)
    return _resolve_3d_launch_dimensions(spec)


def _validate_threads_and_sizes(spec: AmdCustomLaunchSpec) -> tuple[int, int, int]:
    _global_size, local_size = resolve_custom_launch_dimensions(spec)
    if not isinstance(spec.sizes, tuple):
        msg = f"sizes must be a tuple of nonnegative integers, got {type(spec.sizes).__name__}"
        raise TypeError(msg)
    for dim in spec.sizes:
        if not _is_int(dim):
            msg = f"sizes entries must be integers, got {dim!r}"
            raise TypeError(msg)
        if dim < 0:
            msg = f"sizes entries must be nonnegative, got {dim}"
            raise ValueError(msg)
    return local_size


def _validate_span_tuple(field_name: str, spans: object) -> tuple[MemorySpan, ...]:
    if not isinstance(spans, tuple):
        msg = f"{field_name} must be a tuple of (va, nbytes) pairs, got {type(spans).__name__}"
        raise TypeError(msg)
    validated: list[MemorySpan] = []
    for index, entry in enumerate(spans):
        if not isinstance(entry, tuple) or len(entry) != _SPAN_TUPLE_LENGTH:
            msg = f"{field_name}[{index}] must be a (va, nbytes) 2-tuple, got {entry!r}"
            raise TypeError(msg)
        va, nbytes = entry
        if not _is_int(va) or not _is_int(nbytes):
            msg = f"{field_name}[{index}] va and nbytes must be integers, got {entry!r}"
            raise TypeError(msg)
        if va <= 0:
            msg = f"{field_name}[{index}] va must be positive, got {va}"
            raise ValueError(msg)
        if nbytes <= 0:
            msg = f"{field_name}[{index}] nbytes must be positive, got {nbytes}"
            raise ValueError(msg)
        if va + nbytes > _U64_LIMIT:
            msg = f"{field_name}[{index}] span (0x{va:X}, {nbytes}) overflows 64-bit address space"
            raise ValueError(msg)
        validated.append(MemorySpan(va, nbytes))
    return tuple(validated)


def _validate_span_aliasing(
    label: str,
    read_spans: tuple[MemorySpan, ...],
    write_spans: tuple[MemorySpan, ...],
) -> None:
    for i, write_a in enumerate(write_spans):
        for j in range(i + 1, len(write_spans)):
            write_b = write_spans[j]
            if write_a.overlaps(write_b):
                msg = (
                    f"{label}: write_spans[{i}] (0x{write_a.va:X}, {write_a.size}) "
                    f"overlaps write_spans[{j}] (0x{write_b.va:X}, {write_b.size})"
                )
                raise ValueError(msg)

    for r_idx, read_span in enumerate(read_spans):
        for w_idx, write_span in enumerate(write_spans):
            if read_span.overlaps(write_span) and read_span != write_span:
                msg = (
                    f"{label}: read_spans[{r_idx}] "
                    f"(0x{read_span.va:X}, {read_span.size}) partially overlaps "
                    f"write_spans[{w_idx}] (0x{write_span.va:X}, {write_span.size}); "
                    "in-place read/write requires identical (va, nbytes)"
                )
                raise ValueError(msg)


def _validate_max_image_bytes(max_image_bytes: int | None) -> None:
    if max_image_bytes is None:
        return
    if not _is_int(max_image_bytes):
        msg = f"max_image_bytes must be an integer or None, got {max_image_bytes!r}"
        raise TypeError(msg)
    if max_image_bytes <= 0:
        msg = f"max_image_bytes must be positive, got {max_image_bytes}"
        raise ValueError(msg)


def validate_custom_launch_spec(
    spec: AmdCustomLaunchSpec,
    *,
    allow_empty_spans: bool = False,
    max_image_bytes: int | None = AMD_CUSTOM_MAX_IMAGE_BYTES,
) -> tuple[MemorySpan, ...]:
    """Validate spec on the host and return deduplicated (*write_spans, *read_spans)."""
    if not isinstance(spec, AmdCustomLaunchSpec):
        msg = f"spec must be an AmdCustomLaunchSpec, got {type(spec).__name__}"
        raise TypeError(msg)
    if not isinstance(spec.kernel, AmdKernelImage):
        msg = f"spec.kernel must be an AmdKernelImage, got {type(spec.kernel).__name__}"
        raise TypeError(msg)
    if not isinstance(spec.kernargs, bytes):
        msg = f"spec.kernargs must be bytes, got {type(spec.kernargs).__name__}"
        raise TypeError(msg)
    if not isinstance(spec.kernel_name, str):
        msg = f"spec.kernel_name must be a str, got {type(spec.kernel_name).__name__}"
        raise TypeError(msg)
    if not spec.kernel_name or not spec.kernel_name.strip():
        msg = "spec.kernel_name must be a nonempty string"
        raise ValueError(msg)
    if not isinstance(spec.allow_empty_spans, bool) or not isinstance(allow_empty_spans, bool):
        msg = "allow_empty_spans must be a bool"
        raise TypeError(msg)
    _validate_max_image_bytes(max_image_bytes)

    _validate_kernel_binary(spec.kernel, spec.kernel_name, max_image_bytes=max_image_bytes)
    _validate_kernel_resources(spec.kernel, spec.kernargs, spec.kernel_name)
    local_size = _validate_threads_and_sizes(spec)
    flat_local_threads = local_size[0] * local_size[1] * local_size[2]
    max_flat_wg = spec.kernel.max_flat_workgroup_size
    if max_flat_wg is not None and flat_local_threads > max_flat_wg:
        msg = (
            f"{spec.kernel_name}: workgroup size ({flat_local_threads} threads) exceeds "
            f"kernel max_flat_workgroup_size ({max_flat_wg})"
        )
        raise ValueError(msg)
    read_spans = _validate_span_tuple("read_spans", spec.read_spans)
    write_spans = _validate_span_tuple("write_spans", spec.write_spans)
    if not read_spans and not write_spans and not (spec.allow_empty_spans or allow_empty_spans):
        msg = (
            f"{spec.kernel_name}: at least one of read_spans or write_spans must be non-empty "
            "so buffer allocations are validated and pinned during StreamGraph capture "
            "(set allow_empty_spans=True only for bufferless kernels)"
        )
        raise ValueError(msg)
    _validate_span_aliasing(spec.kernel_name, read_spans, write_spans)
    return tuple(dict.fromkeys((*write_spans, *read_spans)))


__all__ = [
    "AMD_CUSTOM_DEFAULT_LOCAL_THREADS",
    "AMD_CUSTOM_LOCAL_THREAD_CHOICES",
    "AMD_CUSTOM_MAX_GRID_X",
    "AMD_CUSTOM_MAX_GRID_YZ",
    "AMD_CUSTOM_MAX_IMAGE_BYTES",
    "AMD_CUSTOM_MAX_KERNARG_BYTES",
    "AMD_CUSTOM_MAX_LDS_BYTES",
    "AMD_CUSTOM_MAX_LOCAL_THREADS",
    "AMD_CUSTOM_WAVE32_THREADS",
    "AmdCustomLaunchSpec",
    "resolve_custom_launch_dimensions",
    "validate_custom_launch_spec",
]
