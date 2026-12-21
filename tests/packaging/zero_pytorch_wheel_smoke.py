import struct
import subprocess
import sys
from importlib.metadata import requires
from importlib.util import find_spec
from pathlib import Path

_FORBIDDEN_DISTRIBUTIONS = (
    "torch",
    "torchvision",
    "ninja",
    "tinygrad",
    "chestnut_py",
)

for _forbidden in _FORBIDDEN_DISTRIBUTIONS:
    assert find_spec(_forbidden) is None, f"unexpected {_forbidden!r} installed in isolated venv"

import chestnut_pci  # noqa: E402 - verify find_spec isolation before importing chestnut
import chestnut_runtime  # noqa: E402
from chestnut_pci import get_mmio_region, setup_pci_bars  # noqa: E402
from chestnut_runtime import (  # noqa: E402
    AddressSpace,
    AmdCustomLaunchSpec,
    AmdKernelImage,
    DispatchSpec,
    FakePageTableMemory,
    PageTableManager,
    TLSFAllocator,
    VmLevel,
    assess_telemetry,
    encode_dispatch,
    validate_custom_launch_spec,
)
from chestnut_runtime.amd_smu import (  # noqa: E402
    AMD_SMU_METRICS_TABLE_SIZE,
    AmdSmuUnsupportedInterfaceError,
    decode_amd_smu_metrics,
)

_GPU_BUS = 4
_BAR0_OFFSET = 0x10
_BAR5_OFFSET = 0x24
_SIZING_WRITE = 0xFFFFFFFF


class _SmokePciTransport:
    def __init__(self) -> None:
        self.config: dict[tuple[int, int, int, int], int] = {
            (0, 0, 0, 0x00): 0x2463_174C,
            (0, 0, 0, 0x0C): 0x0001_0000,
            (1, 0, 0, 0x00): 0x1478_1002,
            (1, 0, 0, 0x0C): 0x0001_0000,
            (2, 0, 0, 0x00): 0x1479_1002,
            (2, 0, 0, 0x0C): 0x0001_0000,
            (3, 0, 0, 0x00): 0x1479_1002,
            (3, 0, 0, 0x0C): 0x0001_0000,
            (_GPU_BUS, 0, 0, 0x00): 0x7590_1002,
            (_GPU_BUS, 0, 0, 0x08): 0x0300_0000,
            (_GPU_BUS, 0, 0, 0x0C): 0x0000_0000,
            (_GPU_BUS, 0, 0, _BAR0_OFFSET): 0x0000_000C,
            (_GPU_BUS, 0, 0, _BAR0_OFFSET + 4): 0x0000_0000,
            (_GPU_BUS, 0, 0, _BAR5_OFFSET): 0x0000_0000,
        }
        self.size_masks: dict[int, int] = {
            _BAR0_OFFSET: 0xF000_000C,
            _BAR0_OFFSET + 4: 0xFFFF_FFFF,
            _BAR5_OFFSET: 0xFFF0_0000,
        }
        self.memory: dict[int, int] = {}

    def verify_link(self) -> None:
        pass

    def close(self) -> None:
        pass

    def sram_write(self, data: bytes, *, slot_start: int = 0) -> None:
        del data, slot_start

    def pci_config_read(
        self,
        bus: int,
        device: int,
        function: int,
        offset: int,
        size: int = 4,
    ) -> int:
        aligned = offset & ~0x3
        shift = (offset & 0x3) * 8
        mask = (1 << (size * 8)) - 1
        word = self.config.get((bus, device, function, aligned), 0xFFFF_FFFF if device > 0 else 0)
        return (word >> shift) & mask

    def pci_config_write(  # noqa: PLR0913, PLR0917
        self,
        bus: int,
        device: int,
        function: int,
        offset: int,
        value: int,
        size: int = 4,
    ) -> None:
        if (
            (bus, device, function) == (_GPU_BUS, 0, 0)
            and size == 4
            and value == _SIZING_WRITE
            and _BAR0_OFFSET <= offset <= _BAR5_OFFSET
        ):
            self.config[(bus, device, function, offset)] = self.size_masks.get(offset, 0)
            return
        aligned = offset & ~0x3
        shift = (offset & 0x3) * 8
        mask = ((1 << (size * 8)) - 1) << shift
        prev = self.config.get((bus, device, function, aligned), 0)
        self.config[(bus, device, function, aligned)] = (prev & ~mask) | ((value << shift) & mask)

    def pcie_mem_read(self, address: int, size: int) -> bytes:
        words = [self.memory.get(address + off, 0) for off in range(0, size, 4)]
        return struct.pack(f"<{len(words)}I", *words)

    def pcie_mem_read_into(self, address: int, buffer: bytearray | memoryview) -> int:
        mv = memoryview(buffer).cast("B")
        payload = self.pcie_mem_read(address, mv.nbytes)
        mv[:] = payload
        return len(payload)

    def pcie_mem_write(self, address: int, data: bytes | bytearray | memoryview) -> None:
        raw = bytes(memoryview(data).cast("B"))
        for off in range(0, len(raw), 4):
            self.memory[address + off] = struct.unpack_from("<I", raw, off)[0]


def _check_telemetry_ships() -> None:
    """Telemetry works without PyTorch, and refuses a table layout nobody verified."""
    assert callable(assess_telemetry)
    try:
        decode_amd_smu_metrics(bytes(AMD_SMU_METRICS_TABLE_SIZE), driver_interface_version=0x34)
    except AmdSmuUnsupportedInterfaceError:
        return
    message = "an unverified SMU metrics layout was decoded"
    raise AssertionError(message)


def _check_doctor_cli() -> None:
    doctor_bin = Path(sys.executable).with_name("chestnut-doctor")
    assert doctor_bin.is_file(), f"missing console script {doctor_bin}"
    for cmd in (
        [str(doctor_bin), "--help"],
        [sys.executable, "-m", "chestnut_runtime", "--help"],
    ):
        completed = subprocess.run(  # noqa: S603 - fixed isolated-venv CLI smoke invocation
            cmd,
            check=False,
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert completed.returncode == 0, (
            f"cmd={cmd!r}\nstdout:\n{completed.stdout}\nstderr:\n{completed.stderr}"
        )
        assert "--recover" in completed.stdout, completed.stdout
        assert "--telemetry" in completed.stdout, completed.stdout


def _check_smi_cli() -> None:
    # Only the modes that touch no device: this smoke must pass on a machine with no dock.
    smi_bin = Path(sys.executable).with_name("chestnut-smi")
    assert smi_bin.is_file(), f"missing console script {smi_bin}"
    for flag, expected in (
        ("--help", "--query-gpu"),
        ("--version", f"CHESTNUT-SMI version  : {chestnut_runtime.__version__}"),
        ("--help-query-gpu", '"temperature.gpu"'),
    ):
        completed = subprocess.run(  # noqa: S603 - fixed isolated-venv CLI smoke invocation
            [str(smi_bin), flag],
            check=False,
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert completed.returncode == 0, (
            f"flag={flag!r}\nstdout:\n{completed.stdout}\nstderr:\n{completed.stderr}"
        )
        assert expected in completed.stdout, completed.stdout


def main() -> None:
    pci_file = Path(chestnut_pci.__file__ or "").resolve()
    runtime_file = Path(chestnut_runtime.__file__ or "").resolve()
    assert "site-packages" in pci_file.parts, pci_file
    assert "site-packages" in runtime_file.parts, runtime_file
    assert (pci_file.parent / "py.typed").is_file()
    assert (runtime_file.parent / "py.typed").is_file()
    assert (runtime_file.parent / "kernels" / "chestnut_common.hip.h").is_file()
    assert chestnut_pci.__version__ == "0.1.0.dev0"
    assert chestnut_runtime.__version__ == "0.1.0.dev0"

    assert requires("chestnut-pci") in (None, [])
    runtime_reqs = [req.replace(" ", "") for req in (requires("chestnut-runtime") or [])]
    assert runtime_reqs == ["chestnut-pci==0.1.0.dev0"], runtime_reqs

    for symbol in set(chestnut_pci.__all__) - {"__version__"}:
        assert getattr(chestnut_runtime, symbol) is getattr(chestnut_pci, symbol), symbol

    transport = _SmokePciTransport()
    bars = setup_pci_bars(transport, gpu_bus=_GPU_BUS)
    bar5 = get_mmio_region(transport, bars, 5)
    bar5.write_u32(4, 0xCAFE_BABE)
    assert bar5.read_u32(4) == 0xCAFE_BABE

    allocator = TLSFAllocator(size=1 << 20, base=0x10_0000, block_size=4096)
    first_pa = allocator.alloc(4096, align=4096)
    second_pa = allocator.alloc(8192, align=4096)
    assert second_pa > first_pa
    allocator.free(first_pa)

    pt_memory = FakePageTableMemory()
    flushes = 0

    def _on_flush() -> None:
        nonlocal flushes
        flushes += 1

    pt_manager = PageTableManager(pt_memory, allocator, flush=_on_flush)
    target_va = 0x0000_7000_0000_0000
    mapped = pt_manager.map_page(
        target_va,
        second_pa,
        VmLevel.PTB,
        address_space=AddressSpace.PHYS,
    )
    assert mapped.physical_address == second_pa
    walk = pt_manager.walk(target_va)
    assert walk.mapping.physical_address == second_pa

    dispatch = DispatchSpec(
        program_base=0x0000_7000_0010_0000,
        entry_point=0,
        kernarg_address=0x0000_7000_0020_0000,
        completion_address=0x0000_7000_0030_0000,
        rsrc1=0,
        rsrc2=0x0000_0004,
        rsrc3=0,
        global_size=(256, 1, 1),
        local_size=(256, 1, 1),
        wave32=True,
    )
    pm4_words = encode_dispatch(dispatch)
    assert len(pm4_words) > 0
    assert all(0 <= word <= 0xFFFF_FFFF for word in pm4_words)

    kernel = AmdKernelImage(
        image=b"\x00\x00\x80\xbe" * 16,
        descriptor_offset=0,
        entry_point=0,
        rsrc1=0,
        rsrc2=0x0000_0004,
        rsrc3=0,
        wave32=True,
        private_segment_size=0,
        group_segment_size=0,
        kernarg_segment_size=8,
        enable_dispatch_ptr=0,
        enable_private_segment_sgpr=0,
        kernel_code_properties=(1 << 10) | (1 << 3),
    )
    custom_spec = AmdCustomLaunchSpec(
        kernel=kernel,
        kernargs=struct.pack("<Q", target_va),
        global_threads=256,
        local_threads=256,
        write_spans=((target_va, 256),),
        kernel_name="zero_torch_smoke_kernel",
    )
    spans = validate_custom_launch_spec(custom_spec)
    assert spans == ((target_va, 256),)

    _check_telemetry_ships()

    _check_doctor_cli()
    _check_smi_cli()

    for forbidden in _FORBIDDEN_DISTRIBUTIONS:
        assert forbidden not in sys.modules, f"{forbidden!r} loaded unexpectedly"

    sys.stdout.write(
        f"zero-PyTorch wheel smoke passed: Python {sys.version.split()[0]}, "
        f"pci {pci_file}, runtime {runtime_file}\n"
    )


if __name__ == "__main__":
    main()
