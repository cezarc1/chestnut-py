import re
from dataclasses import dataclass

from chestnut_pci.errors import ChestnutError
from chestnut_runtime.amd_compiler import (
    PROGRAM_ENTRY_ALIGNMENT,
    AmdKernelImage,
    HsacoError,
    _compile_hip_comgr,
    load_hsaco,
    unsupported_pm4_abi_reason,
)

DEFAULT_MAX_KERNARG_BYTES = 256
HARD_MAX_KERNARG_BYTES = 4096
DEFAULT_MAX_IMAGE_BYTES = 131072
DEFAULT_MAX_LDS_BYTES = 16384
GFX1200_CU_LDS_BYTES = 65536
HARD_MAX_LDS_BYTES = GFX1200_CU_LDS_BYTES
GFX1200_SIMD_VGPRS = 1536
GFX1200_MAX_WAVES_PER_SIMD = 16
GFX1200_FIXED_WAVE_SGPRS = 106

_DWORD_BYTES = 4
_U32_MAX = 0xFFFFFFFF
_RSRC1_VGPR_MASK = 0x3F
_RSRC1_SGPR_SHIFT = 6
_RSRC1_SGPR_MASK = 0xF
_WAVE32_VGPR_GRANULARITY = 8
_WAVE64_VGPR_GRANULARITY = 4
_LEGACY_SGPR_GRANULARITY = 16

STRICT_HIP_WARNING_FLAGS: tuple[str, ...] = (
    "-Wall",
    "-Wextra",
    "-Werror",
    "-Wconversion",
    "-Wsign-conversion",
    "-Wcast-qual",
    "-Wdouble-promotion",
    "-Wshadow",
    "-Wundef",
    "-Wuninitialized",
    "-Wreturn-type",
    "-Wshift-count-overflow",
    "-Wshift-count-negative",
)

_KERNEL_NAME_RE = re.compile(r"^\s*\.amdhsa_kernel\s+([^\s]+)", re.MULTILINE)
_YAML_KERNELS_BLOCK_RE = re.compile(r"^amdhsa\.kernels:\s*\n((?:[ \t]+.*\n?)+)", re.MULTILINE)
_YAML_FIRST_ITEM_INDENT_RE = re.compile(r"^([ \t]+)-\s")
_META_NAME_RE = re.compile(r"^\s*\.name:\s*['\"]?([^\s'\"]+)['\"]?", re.MULTILINE)
_META_VGPR_RE = re.compile(r"^\s*\.vgpr_count:\s*(\d+)", re.MULTILINE)
_META_SGPR_RE = re.compile(r"^\s*\.sgpr_count:\s*(\d+)", re.MULTILINE)
_META_VGPR_SPILL_RE = re.compile(r"^\s*\.vgpr_spill_count:\s*(\d+)", re.MULTILINE)
_META_SGPR_SPILL_RE = re.compile(r"^\s*\.sgpr_spill_count:\s*(\d+)", re.MULTILINE)
_CSDATA_OCCUPANCY_RE = re.compile(r"^;\s*Occupancy:\s*(\d+)", re.MULTILINE)


class KernelLintError(ChestnutError, ValueError):
    pass


@dataclass(frozen=True, slots=True)
class KernelAuditReport:
    kernel_name: str
    arch: str
    image: AmdKernelImage
    image_bytes: int
    kernarg_bytes: int
    lds_bytes: int
    private_segment_bytes: int
    wave32: bool
    enable_private_segment_sgpr: int
    enable_dispatch_ptr: int
    rsrc1: int
    rsrc2: int
    rsrc3: int
    granulated_vgpr_blocks: int
    granulated_sgpr_blocks: int
    allocated_vgprs: int
    vgpr_count: int
    sgpr_count: int
    vgpr_spill_count: int
    sgpr_spill_count: int
    waves_per_simd: int
    lds_workgroups_per_cu: int | None
    isa_text: str = ""

    def summary_line(self) -> str:
        lds_occ = (
            "unlimited"
            if self.lds_workgroups_per_cu is None
            else f"{self.lds_workgroups_per_cu} wg/CU"
        )
        return (
            f"{self.kernel_name} ({self.arch}): "
            f"vgprs={self.vgpr_count}/{self.allocated_vgprs}, "
            f"sgprs={self.sgpr_count}, "
            f"lds={self.lds_bytes}B ({lds_occ}), "
            f"kernarg={self.kernarg_bytes}B, "
            f"image={self.image_bytes}B, "
            f"spills={self.vgpr_spill_count + self.sgpr_spill_count}, "
            f"occ={self.waves_per_simd} waves/SIMD"
        )


def decode_rsrc1_registers(rsrc1: int, *, wave32: bool = True) -> tuple[int, int, int]:
    # RDNA4 Wave32 COMPUTE_PGM_RSRC1[5:0] allocates VGPRs in 8-register blocks ((blocks + 1) * 8);
    # [9:6] is 0 because waves receive a fixed 106-SGPR architectural allocation.
    if isinstance(rsrc1, bool) or not isinstance(rsrc1, int) or not 0 <= rsrc1 <= _U32_MAX:
        msg = f"rsrc1 must be an unsigned 32-bit integer, got {rsrc1!r}"
        raise ValueError(msg)
    vgpr_blocks = rsrc1 & _RSRC1_VGPR_MASK
    sgpr_blocks = (rsrc1 >> _RSRC1_SGPR_SHIFT) & _RSRC1_SGPR_MASK
    granularity = _WAVE32_VGPR_GRANULARITY if wave32 else _WAVE64_VGPR_GRANULARITY
    allocated_vgprs = (vgpr_blocks + 1) * granularity
    return vgpr_blocks, sgpr_blocks, allocated_vgprs


def _parse_int(pattern: re.Pattern[str], text: str) -> int | None:
    match = pattern.search(text)
    return int(match.group(1)) if match is not None else None


def _validate_limits(
    max_lds_bytes: int,
    max_kernarg_bytes: int,
    max_image_bytes: int | None,
) -> None:
    if (
        isinstance(max_lds_bytes, bool)
        or not isinstance(max_lds_bytes, int)
        or not 0 <= max_lds_bytes <= HARD_MAX_LDS_BYTES
    ):
        msg = f"max_lds_bytes must be an int in [0, {HARD_MAX_LDS_BYTES}], got {max_lds_bytes!r}"
        raise ValueError(msg)
    if (
        isinstance(max_kernarg_bytes, bool)
        or not isinstance(max_kernarg_bytes, int)
        or not 0 < max_kernarg_bytes <= HARD_MAX_KERNARG_BYTES
    ):
        msg = (
            f"max_kernarg_bytes must be an int in [1, {HARD_MAX_KERNARG_BYTES}], "
            f"got {max_kernarg_bytes!r}"
        )
        raise ValueError(msg)
    if max_image_bytes is not None and (
        isinstance(max_image_bytes, bool)
        or not isinstance(max_image_bytes, int)
        or max_image_bytes <= 0
    ):
        msg = f"max_image_bytes must be a positive int or None, got {max_image_bytes!r}"
        raise ValueError(msg)


def _match_str(match: re.Match[str]) -> str:
    return str(match.group(1))


def _extract_yaml_kernel_entries(isa_text: str) -> list[tuple[str, str]]:
    kernels_block_match = _YAML_KERNELS_BLOCK_RE.search(isa_text)
    if kernels_block_match is None:
        return []
    kernels_block = _match_str(kernels_block_match)
    indent_match = _YAML_FIRST_ITEM_INDENT_RE.match(kernels_block)
    if indent_match is None:
        return []
    indent = _match_str(indent_match)
    item_split_re = re.compile(rf"^{re.escape(indent)}-\s", re.MULTILINE)
    entries: list[tuple[str, str]] = []
    for item in item_split_re.split(kernels_block):
        if not item.strip():
            continue
        name_match = _META_NAME_RE.search(item)
        if name_match is not None:
            entries.append((_match_str(name_match), item))
    return entries


def _select_csdata_slice(isa_text: str, resolved_name: str) -> str:
    kernel_slice_re = re.compile(
        rf"^\s*\.amdhsa_kernel\s+{re.escape(resolved_name)}\b(.*?)"
        r"(?=^\s*\.amdhsa_kernel\b|^\s*\.amdgpu_metadata\b|\Z)",
        re.MULTILINE | re.DOTALL,
    )
    slice_match = kernel_slice_re.search(isa_text)
    if slice_match is not None:
        return _match_str(slice_match)
    if len(_KERNEL_NAME_RE.findall(isa_text)) <= 1:
        return isa_text
    return ""


def _select_kernel_isa_sections(
    isa_text: str,
    kernel_name: str | None,
) -> tuple[str, str, str]:
    if not isa_text:
        return kernel_name if kernel_name is not None else "<kernel>", "", ""

    resolved_name: str | None = kernel_name
    metadata_text = isa_text
    entries = _extract_yaml_kernel_entries(isa_text)
    if entries:
        names = [name for name, _ in entries]
        if kernel_name is not None:
            matched = next((item for name, item in entries if name == kernel_name), None)
            if matched is None:
                if len(entries) == 1:
                    _, metadata_text = entries[0]
                else:
                    available = ", ".join(names)
                    msg = (
                        f"{kernel_name}: kernel metadata entry not found in AMDHSA metadata "
                        f"(available: {available})"
                    )
                    raise KernelLintError(msg)
            else:
                metadata_text = matched
        elif len(entries) > 1:
            available = ", ".join(names)
            msg = (
                f"AMDHSA metadata contains multiple kernels ({available}); "
                "pass kernel_name=... to audit_kernel_image"
            )
            raise KernelLintError(msg)
        else:
            resolved_name, metadata_text = entries[0]

    if resolved_name is None:
        parsed_name_match = _KERNEL_NAME_RE.search(isa_text)
        final_name = _match_str(parsed_name_match) if parsed_name_match is not None else "<kernel>"
    else:
        final_name = resolved_name
    return final_name, metadata_text, _select_csdata_slice(isa_text, final_name)


def _check_image_abi_invariants(image: AmdKernelImage, *, label: str) -> None:
    if not image.image or len(image.image) % _DWORD_BYTES != 0:
        msg = f"{label}: kernel image must be non-empty and 4-byte aligned"
        raise KernelLintError(msg)
    if not 0 <= image.entry_point < len(image.image):
        msg = f"{label}: entry_point {image.entry_point} outside {len(image.image)}-byte image"
        raise KernelLintError(msg)
    if image.entry_point % PROGRAM_ENTRY_ALIGNMENT != 0:
        msg = (
            f"{label}: entry_point 0x{image.entry_point:X} must be aligned to "
            f"{PROGRAM_ENTRY_ALIGNMENT} bytes"
        )
        raise KernelLintError(msg)
    if image.private_segment_size != 0 or image.enable_private_segment_sgpr != 0:
        msg = (
            f"{label}: scratch/register spill forbidden on persistent queue "
            f"(private_segment_size={image.private_segment_size}, "
            f"enable_private_segment_sgpr={image.enable_private_segment_sgpr})"
        )
        raise KernelLintError(msg)
    if image.enable_dispatch_ptr != 0:
        msg = f"{label}: dispatch pointer SGPR is unsupported by persistent queue"
        raise KernelLintError(msg)
    if not image.wave32:
        msg = f"{label}: kernel must compile in Wave32 mode (wave32={image.wave32})"
        raise KernelLintError(msg)
    abi_reason = unsupported_pm4_abi_reason(image, check_trap_present=True)
    if abi_reason is not None:
        msg = f"{label}: {abi_reason}"
        raise KernelLintError(msg)


def _check_image_invariants(
    image: AmdKernelImage,
    *,
    label: str,
    max_lds_bytes: int,
    max_kernarg_bytes: int,
    max_image_bytes: int | None,
) -> None:
    _check_image_abi_invariants(image, label=label)
    if image.kernarg_segment_size < 0 or image.kernarg_segment_size > max_kernarg_bytes:
        msg = (
            f"{label}: kernarg_segment_size {image.kernarg_segment_size} exceeds "
            f"limit {max_kernarg_bytes} bytes"
        )
        raise KernelLintError(msg)
    if image.kernarg_segment_size % _DWORD_BYTES != 0:
        msg = (
            f"{label}: kernarg_segment_size {image.kernarg_segment_size} must be "
            f"{_DWORD_BYTES}-byte aligned"
        )
        raise KernelLintError(msg)
    if max_image_bytes is not None and len(image.image) > max_image_bytes:
        msg = f"{label}: image size {len(image.image)} exceeds slot limit {max_image_bytes} bytes"
        raise KernelLintError(msg)
    if image.group_segment_size < 0 or image.group_segment_size > max_lds_bytes:
        msg = (
            f"{label}: group_segment_size (LDS) {image.group_segment_size} exceeds "
            f"limit {max_lds_bytes} bytes"
        )
        raise KernelLintError(msg)


def audit_kernel_image(  # noqa: PLR0913
    image: AmdKernelImage,
    *,
    kernel_name: str | None = None,
    arch: str = "gfx1200",
    max_lds_bytes: int = DEFAULT_MAX_LDS_BYTES,
    max_kernarg_bytes: int = DEFAULT_MAX_KERNARG_BYTES,
    max_image_bytes: int | None = DEFAULT_MAX_IMAGE_BYTES,
    isa_text: str = "",
) -> KernelAuditReport:
    if not isinstance(image, AmdKernelImage):
        msg = f"image must be an AmdKernelImage, got {image!r}"
        raise TypeError(msg)
    _validate_limits(max_lds_bytes, max_kernarg_bytes, max_image_bytes)

    resolved_name, metadata_text, csdata_text = _select_kernel_isa_sections(isa_text, kernel_name)
    _check_image_invariants(
        image,
        label=resolved_name,
        max_lds_bytes=max_lds_bytes,
        max_kernarg_bytes=max_kernarg_bytes,
        max_image_bytes=max_image_bytes,
    )

    vgpr_blocks, sgpr_blocks, allocated_vgprs = decode_rsrc1_registers(
        image.rsrc1, wave32=image.wave32
    )
    meta_vgprs = _parse_int(_META_VGPR_RE, metadata_text) if metadata_text else None
    meta_sgprs = _parse_int(_META_SGPR_RE, metadata_text) if metadata_text else None
    vgpr_spills = (_parse_int(_META_VGPR_SPILL_RE, metadata_text) or 0) if metadata_text else 0
    sgpr_spills = (_parse_int(_META_SGPR_SPILL_RE, metadata_text) or 0) if metadata_text else 0
    if vgpr_spills != 0 or sgpr_spills != 0:
        msg = (
            f"{resolved_name}: non-zero register spills in AMDHSA metadata "
            f"(vgpr_spills={vgpr_spills}, sgpr_spills={sgpr_spills})"
        )
        raise KernelLintError(msg)

    vgpr_count = allocated_vgprs if meta_vgprs is None else meta_vgprs
    default_sgprs = (
        (sgpr_blocks + 1) * _LEGACY_SGPR_GRANULARITY
        if sgpr_blocks > 0
        else GFX1200_FIXED_WAVE_SGPRS
    )
    sgpr_count = default_sgprs if meta_sgprs is None else meta_sgprs

    cs_occ = _parse_int(_CSDATA_OCCUPANCY_RE, csdata_text) if csdata_text else None
    waves_per_simd = (
        cs_occ
        if cs_occ is not None
        else min(GFX1200_MAX_WAVES_PER_SIMD, max(1, GFX1200_SIMD_VGPRS // allocated_vgprs))
    )
    lds_wgs = (
        None if image.group_segment_size == 0 else GFX1200_CU_LDS_BYTES // image.group_segment_size
    )

    return KernelAuditReport(
        kernel_name=resolved_name,
        arch=arch,
        image=image,
        image_bytes=len(image.image),
        kernarg_bytes=image.kernarg_segment_size,
        lds_bytes=image.group_segment_size,
        private_segment_bytes=image.private_segment_size,
        wave32=image.wave32,
        enable_private_segment_sgpr=image.enable_private_segment_sgpr,
        enable_dispatch_ptr=image.enable_dispatch_ptr,
        rsrc1=image.rsrc1,
        rsrc2=image.rsrc2,
        rsrc3=image.rsrc3,
        granulated_vgpr_blocks=vgpr_blocks,
        granulated_sgpr_blocks=sgpr_blocks,
        allocated_vgprs=allocated_vgprs,
        vgpr_count=vgpr_count,
        sgpr_count=sgpr_count,
        vgpr_spill_count=vgpr_spills,
        sgpr_spill_count=sgpr_spills,
        waves_per_simd=waves_per_simd,
        lds_workgroups_per_cu=lds_wgs,
        isa_text=isa_text,
    )


def compile_hip_strict(
    source: str,
    *,
    arch: str = "gfx1200",
    extra_flags: tuple[str, ...] = (),
    include_isa: bool = True,
) -> tuple[bytes, str]:
    return _compile_hip_comgr(
        source,
        arch=arch,
        extra_compile_flags=(*STRICT_HIP_WARNING_FLAGS, *extra_flags),
        include_isa=include_isa,
        source_name=b"kernel.hip",
        compile_operation="strict HIP compile",
    )


def lint_hip_kernel(  # noqa: PLR0913
    source: str,
    *,
    kernel_name: str | None = None,
    arch: str = "gfx1200",
    max_lds_bytes: int = DEFAULT_MAX_LDS_BYTES,
    max_kernarg_bytes: int = DEFAULT_MAX_KERNARG_BYTES,
    max_image_bytes: int | None = DEFAULT_MAX_IMAGE_BYTES,
    extra_flags: tuple[str, ...] = (),
    include_isa: bool = True,
) -> KernelAuditReport:
    """Compile HIP ``source`` strictly via COMGR and audit all gfx1200 queue invariants."""
    _validate_limits(max_lds_bytes, max_kernarg_bytes, max_image_bytes)
    hsaco, isa_text = compile_hip_strict(
        source,
        arch=arch,
        extra_flags=extra_flags,
        include_isa=include_isa,
    )
    if kernel_name is not None:
        if not isinstance(kernel_name, str):
            msg = f"kernel_name must be a str or None, got {type(kernel_name).__name__}"
            raise TypeError(msg)
        if not kernel_name.strip() or "\0" in kernel_name:
            msg = "kernel_name must be a non-empty string without NUL characters"
            raise HsacoError(msg)
    try:
        image = load_hsaco(hsaco, kernel_name=kernel_name)
    except HsacoError as first_error:
        if kernel_name is None:
            raise
        try:
            image = load_hsaco(hsaco)
        except HsacoError:
            raise first_error from None
    return audit_kernel_image(
        image,
        kernel_name=kernel_name,
        arch=arch,
        max_lds_bytes=max_lds_bytes,
        max_kernarg_bytes=max_kernarg_bytes,
        max_image_bytes=max_image_bytes,
        isa_text=isa_text,
    )


__all__ = [
    "DEFAULT_MAX_IMAGE_BYTES",
    "DEFAULT_MAX_KERNARG_BYTES",
    "DEFAULT_MAX_LDS_BYTES",
    "GFX1200_CU_LDS_BYTES",
    "GFX1200_FIXED_WAVE_SGPRS",
    "GFX1200_MAX_WAVES_PER_SIMD",
    "GFX1200_SIMD_VGPRS",
    "HARD_MAX_KERNARG_BYTES",
    "HARD_MAX_LDS_BYTES",
    "STRICT_HIP_WARNING_FLAGS",
    "KernelAuditReport",
    "KernelLintError",
    "audit_kernel_image",
    "compile_hip_strict",
    "decode_rsrc1_registers",
    "lint_hip_kernel",
]
