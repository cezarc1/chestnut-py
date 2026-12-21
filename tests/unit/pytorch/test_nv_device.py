"""PyTorch on ``NvMemoryContext``, without the card: what reaches the RTX 4090's context.

Two stand-ins for the ``NvContext`` under ``NvMemoryContext``. ``RecordingCard`` records each
call and computes nothing. ``RunningCard`` keeps memory in a ``FakeMemoryContext`` and runs each
launch with the fake card's reference for the call whose bytes the AMD packer made just before
it (the launched bytes must be exactly those; random numbers by ``tests/fakes/random_reference``),
and the other elementwise operations by ``tests/fakes/elementwise_reference``'s CPU PyTorch,
so PyTorch's results come out right through ``NvMemoryContext``'s own validation, span checks,
pool, kernel building and packing. Neither is the card: a pass says what is called and in what
order, nothing about the card's numbers.

Each test runs in a child process: ``register_device`` is process-wide.
"""

import struct
import subprocess
import sys
import textwrap
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from typing_extensions import override

import chestnut_pci.debug_uart
import chestnut_pci.usb
import chestnut_pci.usb_session
from chestnut_runtime import nv_coverage_calls, nv_elementwise_calls, nv_memory_context
from chestnut_runtime.amd_generic import AmdGenericSpec
from chestnut_runtime.amd_matmul import AmdFp32MatmulSpec
from chestnut_runtime.amd_reduce import AmdReduceSpec
from chestnut_runtime.amd_vector import AmdConvSpec, AmdElementwiseOperation, AmdMatmulSpec
from chestnut_runtime.nv_kernels import NvKernelSource
from tests.fakes import elementwise_reference, random_reference
from tests.fakes.memory_context import FakeMemoryContext

if TYPE_CHECKING:
    from types import ModuleType

_ROOT = Path(__file__).resolve().parents[3]
# The launch bounds nvcc records for the families (tests/unit/runtime/test_nv_amd_kernels and
# test_nv_family_calls).
BOUNDS = {
    "generic": 64,
    "elementwise": 64,
    "reduce_kernel": 256,
    "fp32_matmul": 256,
    "sort_kernel": 256,
    "scan_kernel": 256,
    "compact_kernel": 64,
    "scatter_src_kernel": 32,
    "scatter_reduce_kernel": 32,
    "im2col_kernel": 256,
    "col2im_kernel": 256,
    "gcnl_to_nchw_kernel": 256,
    "nchw_to_gcnl_kernel": 256,
    "avg_pool2d_forward_kernel": 256,
    "avg_pool2d_backward_kernel": 256,
    "adaptive_avg_pool2d_forward_kernel": 256,
    "adaptive_avg_pool2d_backward_kernel": 256,
}


class RecordingCard:
    """What ``NvMemoryContext`` asks of an ``NvContext``, recorded; memory kept, nothing run."""

    device_name = "NVIDIA GeForce RTX 4080"  # what NvContext reads from the card's PCI ID

    def __init__(self) -> None:
        self.fake = FakeMemoryContext()
        self.launched: list[tuple[str, bytes, tuple[int, ...], tuple[int, ...]]] = []
        self.closed = False

    def usable(self) -> None:
        pass

    def synchronize(self) -> None:
        pass

    def allocate(self, nbytes: int) -> int:
        return self.fake.allocate(nbytes)

    def free(self, va: int) -> None:
        self.fake.free(va)

    def write_va(self, va: int, data: bytes) -> None:
        self.fake.write_va(va, data)

    def read_va_into(self, va: int, buffer: bytearray) -> int:
        return self.fake.read_va_into(va, buffer)

    def launch_bound(self, kernel: NvKernelSource) -> tuple[int, int, int]:
        return (BOUNDS[kernel.name], 1, 1)

    def enqueue(
        self,
        kernel: NvKernelSource,
        args: bytes,
        *,
        grid: tuple[int, int, int],
        block: tuple[int, int, int],
    ) -> None:
        self.launched.append((kernel.name, args, grid, block))

    def close(self) -> None:
        self.closed = True


def _tuple(operand: Any) -> tuple[int, Any, tuple[int, ...]]:  # noqa: ANN401 - an operand
    return (operand.va, operand.dtype, tuple(operand.strides))


class RunningCard(RecordingCard):
    """``RecordingCard`` that runs each launch with the fake card's reference (see the top)."""

    def __init__(self) -> None:
        super().__init__()
        self.pending: tuple[bytes, Callable[[], None]] | None = None
        self.operation: AmdElementwiseOperation | None = None
        self.spec: AmdMatmulSpec | AmdConvSpec | None = None
        packers = {
            "generic_kernargs": self._generic,
            "reduce_kernargs": self._reduce,
            "fp32_matmul_kernargs": self._matmul,
            "_elementwise_kernargs": self._elementwise,
            "_elementwise_operands": self._operands,
            "sort_kernargs": self._coverage("sort_kernargs", self.fake.run_amd_sort),
            "scan_kernargs": self._coverage("scan_kernargs", self.fake.run_amd_scan),
            "compact_kernargs": self._coverage("compact_kernargs", self.fake.run_amd_compact),
            "im2col_kernargs": self._coverage("im2col_kernargs", self.fake.run_amd_im2col),
            "scatter_kernargs": self._coverage("scatter_kernargs", self.fake.run_amd_scatter),
        }
        # Each packer where NvMemoryContext's families look it up.
        modules: dict[str, ModuleType] = dict.fromkeys(packers, nv_memory_context)
        modules["_elementwise_kernargs"] = modules["_elementwise_operands"] = nv_elementwise_calls
        coverage = ("sort", "scan", "compact", "im2col", "scatter")
        for name in (f"{family}_kernargs" for family in coverage):
            modules[name] = nv_coverage_calls
        self.originals = {name: getattr(modules[name], name) for name in packers}
        for name, wrapper in packers.items():
            setattr(modules[name], name, wrapper)

    def _pack(self, args: bytes, run: Callable[[], None]) -> bytes:
        assert self.pending is None, "two packings without a launch between them"
        self.pending = (args, run)
        return args

    def _generic(self, segment: Any, spec: AmdGenericSpec) -> bytes:  # noqa: ANN401
        def run() -> None:
            inputs = tuple(None if i is None else _tuple(i) for i in spec.inputs)
            self.fake.generic.run(
                int(spec.operation),
                spec.sizes,
                _tuple(spec.output),
                inputs,
                spec.scalars,
                spec.extras,
            )

        return self._pack(self.originals["generic_kernargs"](segment, spec), run)

    def _reduce(self, segment: Any, spec: AmdReduceSpec) -> bytes:  # noqa: ANN401
        def run() -> None:
            self.fake.generic.run_reduce(
                int(spec.operation),
                spec.sizes,
                _tuple(spec.output),
                _tuple(spec.source),
                spec.extent,
                spec.stride,
                splits=spec.splits,
                out_aux_va=spec.out_aux_va,
                in1_va=spec.in1_va,
            )

        return self._pack(self.originals["reduce_kernargs"](segment, spec), run)

    def _matmul(self, segment: Any, spec: AmdFp32MatmulSpec) -> bytes:  # noqa: ANN401
        def run() -> None:
            self.fake.run_amd_fp32_matmul(
                (spec.batch, spec.m, spec.n, spec.k),
                (spec.a.va, spec.a.strides),
                (spec.b.va, spec.b.strides),
                (spec.c.va, spec.c.strides),
                bias_va=spec.bias_va,
                bias_stride=spec.bias_stride,
            )

        return self._pack(self.originals["fp32_matmul_kernargs"](segment, spec), run)

    def _operands(self, operation: AmdElementwiseOperation, *args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
        # The packer below is told neither the operation nor its matmul or convolution spec.
        self.operation = operation
        given = dict(zip(("matmul_spec", "conv_spec"), args[4:6], strict=False)) | kwargs
        self.spec = given.get("matmul_spec") or given.get("conv_spec")
        return self.originals["_elementwise_operands"](operation, *args, **kwargs)

    def _elementwise(self, segment: Any, **kwargs: Any) -> bytes:  # noqa: ANN401
        operation, spec = self.operation, self.spec
        assert operation is not None

        def run() -> None:
            random_spec, count = kwargs["random_spec"], kwargs["element_count"]
            if random_spec is None:
                elementwise_reference.run(
                    self.fake.read_va,
                    self.fake.write_va,
                    operation,
                    spec,
                    kwargs["input_a_va"],
                    kwargs["input_b_va"],
                    kwargs["output_va"],
                    count,
                    kwargs["alpha"],
                )
                return
            model = (
                random_reference.uniform
                if operation is AmdElementwiseOperation.RANDOM_UNIFORM
                else random_reference.normal
            )
            values = model(random_spec.seed, random_spec.offset, count)
            self.fake.write_va(kwargs["output_va"], struct.pack(f"<{count}f", *values))

        return self._pack(self.originals["_elementwise_kernargs"](segment, **kwargs), run)

    def _coverage(self, name: str, run: Callable[[Any], None]) -> Callable[[Any, Any], bytes]:
        """Wrap a coverage family's packer: the fake card's reference runs on the packed spec."""

        def pack(segment: Any, spec: Any) -> bytes:  # noqa: ANN401
            return self._pack(self.originals[name](segment, spec), lambda: run(spec))

        return pack

    @override
    def enqueue(
        self,
        kernel: NvKernelSource,
        args: bytes,
        *,
        grid: tuple[int, int, int],
        block: tuple[int, int, int],
    ) -> None:
        assert self.pending is not None, f"{kernel.name} queued with no packing before it"
        packed, run = self.pending
        self.pending = None
        assert args == packed, f"{kernel.name} queued other bytes than were packed"
        super().enqueue(kernel, args, grid=grid, block=block)
        run()  # at once: the fake's memory is read in call order, as a flush would run them


def no_usb() -> None:
    """Make any use of libusb fail the test: a unit test never reaches the dock."""

    def refuse() -> object:
        msg = "a unit test reached libusb (the dock)"
        raise AssertionError(msg)

    for module in (chestnut_pci.usb, chestnut_pci.usb_session, chestnut_pci.debug_uart):
        module._load_libusb = refuse  # ty: ignore[invalid-assignment]


def _run(source: str) -> str:
    prelude = textwrap.dedent(
        """
        import torch
        import chestnut_py
        from chestnut_runtime.nv_memory_context import NvMemoryContext
        from tests.unit.pytorch.test_nv_device import RecordingCard, RunningCard, no_usb
        no_usb()
        D = "chestnut"
        """
    )
    result = subprocess.run(  # noqa: S603 - fixed interpreter and test-owned source
        [sys.executable, "-c", prelude + textwrap.dedent(source)],
        check=False,
        capture_output=True,
        text=True,
        # Bounds a child that hangs, not its speed: the slowest child took 104 s with the suite
        # on an idle machine, 233 s under coverage, and a loaded machine doubles that.
        timeout=3600,
        cwd=_ROOT,
    )
    assert result.returncode == 0, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    return result.stdout


def test_register_device_takes_an_nvmemorycontext_and_an_add_reaches_its_kernel() -> None:
    # The bridge's set_context finds every callable it requires on NvMemoryContext; a float add
    # becomes one launch of AMD's elementwise ADD (a generic call would be another launch), with
    # the AMD path's own bytes.
    out = _run(
        """
        import struct
        from chestnut_runtime.amd_vector import AmdConvSpec, AmdElementwiseOperation, AmdMatmulSpec

        calls = []

        class Watched(NvMemoryContext):
            def run_amd_elementwise(self, *args, **kwargs):
                calls.append(("elementwise", args, kwargs))
                return super().run_amd_elementwise(*args, **kwargs)

            def run_amd_generic(self, *args, **kwargs):
                calls.append(("generic", args, kwargs))
                return super().run_amd_generic(*args, **kwargs)

        card = RecordingCard()
        context = Watched.on(card)
        chestnut_py.register_device(context)
        assert chestnut_py.current_context() is context
        import chestnut_pci.usb
        chestnut_pci.usb.discover_usb_devices = lambda: ()  # no dock: the name has no product
        assert torch.chestnut.get_device_name() == "Chestnut NVIDIA GeForce RTX 4080"
        a = torch.arange(6, dtype=torch.float32).to(D)
        b = torch.full((6,), 0.5).to(D)
        card.launched.clear()
        calls.clear()
        c = a + b
        assert len(calls) == 1, calls
        family, args, kwargs = calls[0]
        assert len(card.launched) == 1, card.launched
        name, packed, grid, block = card.launched[0]
        a_va, b_va, c_va = (t.untyped_storage().data_ptr() for t in (a, b, c))
        # A contiguous FP32 add is _generic.py's elementwise fast path.
        assert family == "elementwise", calls
        assert args[:5] == (AmdElementwiseOperation.ADD, a_va, b_va, c_va, 6), args
        assert name == "elementwise"
        assert packed == struct.pack("<QQQIfQQ", a_va, b_va, c_va, 6, 1.0, 0, 0)
        assert (grid, block) == ((1, 1, 1), (64, 1, 1))
        assert c.cpu().tolist() == [0.0] * 6  # RecordingCard runs nothing
        print(family)
        """
    )
    assert out.strip().splitlines()[-1] == "elementwise"


def test_lazy_init_opens_the_rtx_4090_through_open_card_context() -> None:
    # The first device use, as nanoGPT makes it: MemoryContext.open refuses the RTX 4090 (here
    # a recorder raising the refusal), open_card_context opens NvMemoryContext with the launch
    # wait alone, and chestnut_py registers it and names the card.
    out = _run(
        """
        import os
        from chestnut_pci.pci import PciBdf
        from chestnut_pci.usb_session import PciIdentity
        from chestnut_runtime import MemoryContext, UnsupportedCardError

        os.environ["CHESTNUT_TIMEOUT"] = "45"
        os.environ["CHESTNUT_HIGH_PERFORMANCE"] = "1"
        amd, nv = [], []

        def refuse(**kwargs):
            amd.append(kwargs)
            raise UnsupportedCardError(PciBdf(2, 0, 0), PciIdentity(0x10DE, 0x2684))

        def open_nv(**kwargs):
            nv.append(kwargs)
            return NvMemoryContext.on(RecordingCard())

        MemoryContext.open = refuse
        NvMemoryContext.open = open_nv
        moved = torch.tensor([1.0, 2.0]).to(D)
        assert amd == [{"timeout": 45.0, "high_performance": True}], amd
        assert nv == [{"timeout": 45.0}], nv
        assert isinstance(chestnut_py.current_context(), NvMemoryContext)
        assert moved.cpu().tolist() == [1.0, 2.0]
        import chestnut_pci.usb
        chestnut_pci.usb.discover_usb_devices = lambda: ()  # no dock: the name has no product
        print(torch.chestnut.get_device_name())
        """
    )
    assert out.strip().splitlines()[-1] == "Chestnut NVIDIA GeForce RTX 4080"


def test_init_with_stream_options_refuses_the_rtx_4090_before_opening_it() -> None:
    _run(
        """
        import pytest
        from chestnut_pci.pci import PciBdf
        from chestnut_pci.usb_session import PciIdentity
        from chestnut_runtime import MemoryContext, UnsupportedCardError
        from chestnut_runtime.stream_options import StreamOptions

        def refuse(**kwargs):
            raise UnsupportedCardError(PciBdf(2, 0, 0), PciIdentity(0x10DE, 0x2684))

        def open_nv(**kwargs):
            raise AssertionError("opened")

        MemoryContext.open = refuse
        NvMemoryContext.open = open_nv
        with pytest.raises(ValueError, match="stream_options"):
            chestnut_py.init(stream_options=StreamOptions(synchronous=True))
        assert chestnut_py.current_context() is None
        """
    )


def test_the_hardware_tests_four_steps_run_through_nvmemorycontext_off_the_card() -> None:
    # tests/e2e/test_nvidia_nanogpt_hardware.py's body, unchanged, on NvMemoryContext over
    # RunningCard: every call nanoGPT's FP32 step makes is one NvMemoryContext runs (nothing
    # raises NvUnsupportedError), and each launch carries the bytes packed for it.
    out = _run(
        """
        from collections import Counter
        from tests.e2e.test_nvidia_nanogpt_hardware import four_steps

        card = RunningCard()
        context = NvMemoryContext.on(card)
        chestnut_py.register_device(context)
        steps = four_steps()
        assert len(steps) == 4
        families = Counter(name for name, *_ in card.launched)
        print(f"launches {len(card.launched)} {dict(sorted(families.items()))}")
        """
    )
    *_, launches = out.strip().splitlines()
    assert launches.startswith("launches ")
    print(out)  # noqa: T201 - the step lines and the launch count, for the report


def test_graph_capture_is_refused_by_name_and_the_device_still_works_after() -> None:
    # torch.accelerator.Graph reaches the context through native/graph.hpp. On NvMemoryContext
    # its first call, graph_capture_begin, raises NvUnsupportedError naming itself and the card,
    # before anything is launched. The bridge then holds no capture (it resets its own flag and
    # never stored a graph), so eager work goes on, and a second capture is refused the same way.
    _run(
        """
        import pytest
        from chestnut_runtime.nv_unsupported import NvUnsupportedError

        card = RunningCard()
        chestnut_py.register_device(NvMemoryContext.on(card))
        a = torch.arange(6, dtype=torch.float32).to(D)
        launched = len(card.launched)
        refused = "^graph_capture_begin is not available on NVIDIA cards yet$"
        graph = torch.accelerator.Graph()
        with pytest.raises(NvUnsupportedError, match=refused):
            graph.capture_begin()
        with pytest.raises(NvUnsupportedError, match=refused), graph:
            pass
        assert len(card.launched) == launched
        assert not torch.chestnut.current_context().is_capturing()
        assert (a + a).cpu().tolist() == [0.0, 2.0, 4.0, 6.0, 8.0, 10.0]
        assert len(card.launched) == launched + 1
        with pytest.raises(RuntimeError, match="replay"):
            graph.replay()  # the bridge's own check: nothing was captured
        graph.reset()
        del graph
        assert (a * a).cpu().tolist() == [0.0, 1.0, 4.0, 9.0, 16.0, 25.0]
        """
    )


def test_rand_sort_topk_and_multinomial_give_the_references_results_through_the_bridge() -> None:
    # tests/e2e/test_nvidia_sample_hardware.py's checks, unchanged, on NvMemoryContext over
    # RunningCard: torch.rand and randn reach run_amd_random with the generator's seed and
    # offset; sort and topk at widths 1, 65, 512 (SORT_LDS) and 513 and 1,100 (the merge path)
    # reach run_amd_sort and give CPU PyTorch's stable sort, NaN and ties included; multinomial
    # with one sample gives the CPU's Gumbel-max token for the same uniform draw.
    out = _run(
        """
        from collections import Counter
        from tests.e2e.test_nvidia_sample_hardware import (
            multinomial_check, rand_check, randn_check, sort_checks,
        )

        card = RunningCard()
        chestnut_py.register_device(NvMemoryContext.on(card))
        checks = [rand_check(1000), randn_check(1000)]
        checks += sort_checks((1, 65, 512, 513, 1100), rows=3)
        checks.append(multinomial_check(rows=4, categories=65))
        assert [c.line() for c in checks if c.outside] == []
        families = Counter(name for name, *_ in card.launched)
        assert families["sort_kernel"] > 0 and families["elementwise"] > 0, families
        print(f"checks {len(checks)}")
        """
    )
    assert out.strip().splitlines()[-1] == "checks 33"  # 2 dtypes x 5 widths x 3, and 3


def test_sort_and_random_numbers_of_other_dtypes_through_the_bridge() -> None:
    # INT32, UINT8 and BOOL keys sort as CPU PyTorch's stable sort does; float16 random numbers
    # are refused by the bridge before the context is called (it has no dtype to refuse).
    _run(
        """
        import pytest

        card = RunningCard()
        chestnut_py.register_device(NvMemoryContext.on(card))
        generator = torch.Generator().manual_seed(3)
        for dtype in (torch.int32, torch.uint8, torch.bool):
            for width in (65, 513):
                keys = torch.randint(0, 3, (2, width), generator=generator).to(dtype)
                for descending in (False, True):
                    values, indices = torch.sort(keys.to(D), descending=descending)
                    expected = torch.sort(keys, descending=descending, stable=True)
                    assert torch.equal(values.cpu(), expected.values), (dtype, width)
                    assert torch.equal(indices.cpu(), expected.indices), (dtype, width)
        launched = len(card.launched)
        with pytest.raises(RuntimeError, match="supports only float32"):
            torch.rand(4, dtype=torch.float16, device=D)
        assert len(card.launched) == launched
        """
    )


def test_nanogpt_generation_runs_through_nvmemorycontext_off_the_card() -> None:
    # The hardware test's generation checks, with 8 new tokens: greedy gives the CPU's ids and
    # sampled generation is reproducible and inside the CPU's top k, at the example's vocabulary
    # (65, one SORT_LDS a token) and at 2,048 (the merge path).
    out = _run(
        """
        from tests.e2e.test_nvidia_sample_hardware import greedy_check, sampled_check, trained_gpt

        card = RunningCard()
        chestnut_py.register_device(NvMemoryContext.on(card))
        checks = []
        for vocab in (65, 2048):
            trained = trained_gpt(vocab)
            checks += [greedy_check(trained, 8), sampled_check(trained, 8)]
        checks.append(sampled_check(trained_gpt(65), 8, top_k=10))
        assert [c.line() for c in checks if c.outside] == []
        print(f"checks {len(checks)}")
        """
    )
    assert out.strip().splitlines()[-1] == "checks 5"


def test_the_lazily_opened_rtx_4090_is_closed_at_exit_and_late_frees_are_silent(
    tmp_path: Path,
) -> None:
    # PyTorch's lazy first use opens NvMemoryContext (here on test_nv_context's small stand-in
    # with a real NvContext over it); the context is in nv_context's live set, and its exit
    # function resets the card and frees the lock. A tensor freed after that (a later exit
    # function, before the interpreter finalizes) is forgotten silently, once; any other call
    # is a clean refusal, not a crash.
    out = _run(
        f"""
        from pathlib import Path
        import pytest
        from chestnut_pci.pci import PciBdf
        from chestnut_pci.usb_session import PciIdentity
        from chestnut_runtime import MemoryContext, UnsupportedCardError, nv_context
        from chestnut_runtime.device_lock import LockState
        from chestnut_runtime.nv_context import NvContextError
        from tests.unit.runtime.test_nv_context import Rig

        rig = Rig(pytest.MonkeyPatch(), Path({str(tmp_path)!r}))

        def refuse(**kwargs):
            raise UnsupportedCardError(PciBdf(2, 0, 0), PciIdentity(0x10DE, 0x2684))

        MemoryContext.open = refuse
        NvMemoryContext.open = lambda **kwargs: NvMemoryContext.on(rig.open())
        moved = torch.tensor([1.0, 2.0]).to(D)
        assert moved.cpu().tolist() == [1.0, 2.0]
        context = chestnut_py.current_context()
        assert isinstance(context, NvMemoryContext)
        assert context._card in nv_context._live
        rig.sent.clear()
        nv_context._close_live_contexts()
        assert rig.sent == ["reset", "session closed"], rig.sent
        assert rig.lock_state() is LockState.FREE
        del moved  # the bridge frees it: forgotten, nothing sent, nothing raised
        assert rig.sent == ["reset", "session closed"], rig.sent
        with pytest.raises(NvContextError, match="closed"):
            torch.ones(2, device=D)
        print("closed at exit")
        """
    )
    assert out.strip().splitlines()[-1] == "closed at exit"


def test_which_context_methods_pytorchs_cnn_operations_reach_on_the_rtx_4090() -> None:
    # Traced, not inferred: each operation runs on NvMemoryContext over RunningCard with every
    # run_amd_* call recorded (the elementwise operation named). ReLU and its gradient, max
    # pooling (with or without indices) and its gradient reach the elementwise-spec families;
    # FP32 `@` is run_amd_fp32_matmul, never run_amd_matmul; conv2d, avg_pool2d and adaptive
    # average pooling, forward and backward, go through run_amd_im2col (conv2d also through the
    # FP32 matmul). F.unfold does not reach run_amd_im2col: PyTorch decomposes it into an index
    # with two index tensors, which chestnut_py refuses on any card.
    out = _run(
        """
        import torch.nn.functional as F
        from chestnut_runtime.nv_unsupported import NvUnsupportedError

        calls = []

        class Watched(NvMemoryContext):
            def __getattribute__(self, name):
                found = super().__getattribute__(name)
                if not name.startswith("run_amd_"):
                    return found

                def watched(*args, **kwargs):
                    named = [a.name for a in args if hasattr(a, "name") and hasattr(a, "value")]
                    calls.append(f"{name[8:]} {' '.join(named)}".strip())
                    return found(*args, **kwargs)

                return watched

        chestnut_py.register_device(Watched.on(RunningCard()))
        g = torch.Generator().manual_seed(1)
        x = torch.randn(2, 3, 8, 7, generator=g)
        w = torch.randn(4, 3, 3, 3, generator=g)

        def trace(label, step):
            calls.clear()
            try:
                step()
                result = "runs"
            except (NvUnsupportedError, NotImplementedError) as refused:
                result = f"refused: {refused}"
            print(f"{label}: {sorted(set(calls))} {result}")

        def leaf(t):
            return t.to(D).requires_grad_()

        def relu_backward():
            y = torch.relu(leaf(x))
            y.backward(torch.ones_like(y))

        def pool_backward(indices):
            y = F.max_pool2d(leaf(x), 3, 2, 1, return_indices=indices)
            y = y[0] if indices else y
            y.backward(torch.ones_like(y))

        def norm(training):
            weight, bias = leaf(torch.ones(3)), leaf(torch.zeros(3))
            mean, var = torch.zeros(3).to(D), torch.ones(3).to(D)
            y = F.batch_norm(leaf(x), mean, var, weight, bias, training=training)
            y.backward(torch.ones_like(y))

        def matmul():
            y = leaf(x.view(12, 28)) @ leaf(torch.randn(28, 5, generator=g))
            y.backward(torch.ones_like(y))

        def mse():
            y = leaf(x)
            F.mse_loss(y, torch.zeros_like(y)).backward()

        trace("relu", lambda: torch.relu(x.to(D)))
        trace("relu_", lambda: x.to(D).relu_())
        trace("relu backward", relu_backward)
        trace("max_pool2d", lambda: pool_backward(False))
        trace("max_pool2d return_indices", lambda: pool_backward(True))
        trace("batch_norm training", lambda: norm(True))
        trace("batch_norm eval", lambda: norm(False))
        trace("matmul", matmul)
        trace("mse_loss backward", mse)
        def conv_backward():
            y = F.conv2d(leaf(x), leaf(w), leaf(torch.zeros(4)), padding=1, stride=2, dilation=2)
            y.backward(torch.ones_like(y))

        def avg_backward():
            y = F.avg_pool2d(leaf(x), 3, 2, 1)
            y.backward(torch.ones_like(y))

        def adaptive_backward():
            y = F.adaptive_avg_pool2d(leaf(x), (3, 2))
            y.backward(torch.ones_like(y))

        trace("conv2d", lambda: F.conv2d(x.to(D), w.to(D), padding=1))
        trace("conv2d backward", conv_backward)
        trace("avg_pool2d", lambda: F.avg_pool2d(x.to(D), 2))
        trace("avg_pool2d backward", avg_backward)
        trace("adaptive_avg_pool2d backward", adaptive_backward)
        trace("unfold", lambda: F.unfold(x.to(D), 3, padding=1))
        """
    )
    traced = dict(line.split(": ", 1) for line in out.strip().splitlines())
    print(out)  # noqa: T201 - the trace, for the report
    assert "'elementwise RELU FP32'" in traced["relu"]
    assert "'elementwise RELU FP32'" in traced["relu_"]
    assert "'elementwise THRESHOLD_BACKWARD FP32'" in traced["relu backward"]
    for label in ("max_pool2d", "max_pool2d return_indices"):
        assert "'max_pool_with_indices'" in traced[label], traced[label]
        assert "'spec_operation MAX_POOL_BACKWARD'" in traced[label], traced[label]
        assert traced[label].endswith("runs")
    assert "fp32_matmul" in traced["matmul"]
    assert "'matmul'" not in traced["matmul"]
    for label in ("batch_norm training", "batch_norm eval", "mse_loss backward"):
        assert traced[label].endswith("runs"), traced[label]
    for label in (
        "conv2d",
        "conv2d backward",
        "avg_pool2d",
        "avg_pool2d backward",
        "adaptive_avg_pool2d backward",
    ):
        assert "'im2col'" in traced[label], traced[label]
        assert traced[label].endswith("runs"), traced[label]
    assert "'fp32_matmul'" in traced["conv2d backward"]
    assert traced["unfold"].endswith(
        "refused: chestnut advanced indexing supports exactly one index tensor"
    ), traced["unfold"]
    assert "'im2col'" not in traced["unfold"]


def test_relu_max_pool_batch_norm_and_matmul_through_the_bridge_match_cpu() -> None:
    # Forward and backward on NvMemoryContext over RunningCard against CPU PyTorch, at the AMD
    # hardware tests' tolerances (test_cnn_training.py: rtol 1e-4, atol 1e-5; max pooling's
    # values and indices exactly).
    _run(
        """
        import torch.nn.functional as F

        chestnut_py.register_device(NvMemoryContext.on(RunningCard()))
        g = torch.Generator().manual_seed(20261101)
        tolerance = {"rtol": 1e-4, "atol": 1e-5}

        def both(step, *inputs):
            cpu = [t.clone().requires_grad_() for t in inputs]
            card = [t.to(D).requires_grad_() for t in inputs]
            want, got = step(*cpu), step(*card)
            upstream = torch.randn(want.shape, generator=g)
            want.backward(upstream)
            got.backward(upstream.to(D))
            torch.testing.assert_close(got.detach().cpu(), want.detach(), **tolerance)
            for mine, theirs in zip(card, cpu):
                torch.testing.assert_close(mine.grad.cpu(), theirs.grad, **tolerance)

        x = torch.randn(2, 3, 8, 7, generator=g)
        both(torch.relu, x)
        both(lambda t: F.max_pool2d(t, 3, 2, 1), x)
        both(lambda t: F.max_pool2d(t, (2, 3), (1, 2), (1, 1)), x)
        values, indices = F.max_pool2d(x.to(D), 3, 2, 1, return_indices=True)
        expected, expected_indices = F.max_pool2d(x, 3, 2, 1, return_indices=True)
        assert torch.equal(values.cpu(), expected)
        assert torch.equal(indices.cpu(), expected_indices)
        both(lambda t, w, b: F.batch_norm(t, None, None, w, b, training=True),
             3.0 + 2.0 * x, torch.randn(3, generator=g), torch.randn(3, generator=g))
        mean, var = torch.randn(3, generator=g), torch.rand(3, generator=g) + 0.5
        both(
            lambda t, w, b: F.batch_norm(t, mean.to(t.device), var.to(t.device), w, b),
            x, torch.randn(3, generator=g), torch.randn(3, generator=g),
        )
        both(lambda a, b: a @ b, torch.randn(5, 7, generator=g), torch.randn(7, 3, generator=g))
        print("ok")
        """
    )


def test_the_elementwise_spec_hardware_checks_run_through_nvmemorycontext_off_the_card() -> None:
    # tests/e2e/test_nvidia_elementwise_spec_hardware.py's bodies, unchanged, on NvMemoryContext
    # over RunningCard: every family at both shapes, _ConvOnCard against F.conv2d's autograd and
    # the small CNN's three SGD steps (its two convolutions by run_amd_conv2d and the two
    # gradient operations, the loss falling) call only what NvMemoryContext runs, with the bytes
    # packed for each launch.
    out = _run(
        """
        from collections import Counter
        from tests.e2e.test_nvidia_elementwise_spec_hardware import (
            cnn_check, conv_function_check, elementwise_checks, spec_checks,
        )

        card = RunningCard()
        chestnut_py.register_device(NvMemoryContext.on(card))
        checks = elementwise_checks(1000) + elementwise_checks(1_000_000)
        checks += spec_checks(realistic=False) + spec_checks(realistic=True)
        checks += conv_function_check() + cnn_check()
        assert [c.line() for c in checks if c.outside] == []
        families = Counter(name for name, *_ in card.launched)
        print(f"checks {len(checks)} {dict(sorted(families.items()))}")
        """
    )
    assert out.strip().splitlines()[-1].startswith("checks 52 ")


def test_a_nan_or_an_infinity_from_the_card_is_outside_in_every_comparison() -> None:
    # The hardware test's comparisons, off the card: an output with one NaN, or one infinity,
    # where the reference is finite counts as outside in each kind, and the printed worst error
    # does not read as a fine number; a reference or bound that is not finite is a broken test
    # and raises. The loss check counts a NaN loss as not falling.
    import pytest  # noqa: PLC0415
    import torch  # noqa: PLC0415

    from tests.e2e.nv_comparisons import bounded, exact, not_falling, relative  # noqa: PLC0415

    want = torch.tensor([1.0, -2.0, 0.5, 4.0])
    bound = torch.full((4,), 1e-3)
    for bad in (float("nan"), float("inf"), -float("inf")):
        got = want.clone()
        got[2] = bad
        for compare in (exact, relative(1e-5, 1e-6), bounded(bound)):
            outside, how = compare(got, want)
            assert outside == 1, (compare, bad, how)
        _, how = bounded(bound)(got, want)
        assert "not finite" in how, how
    for compare in (exact, relative(1e-5, 1e-6), bounded(bound)):
        with pytest.raises(AssertionError, match="reference"):
            compare(want, torch.tensor([1.0, float("nan"), 0.5, 4.0]))
    with pytest.raises(AssertionError, match="bound"):
        bounded(torch.tensor([1e-3, float("nan"), 1e-3, 1e-3]))(want, want)
    nan = float("nan")
    assert not_falling([(1.0, 1.0), (0.5, 0.5), (0.25, 0.25)]) == 0
    assert not_falling([(1.0, 1.0), (nan, 0.5), (0.25, 0.25)]) == 2  # nan, then nan -> 0.25
    assert not_falling([(1.0, 1.0), (1.0, 0.5)]) == 1


def test_scan_compaction_scatter_and_index_add_through_the_bridge_give_cpus_answer() -> None:
    # On NvMemoryContext over RunningCard, which runs each launch with the fake card's reference
    # (tests/fakes/coverage_reference.py) on the bytes NvMemoryContext packed: what PyTorch calls
    # and with what bytes, compared with CPU PyTorch; not the card's arithmetic. cumsum and
    # cumprod at extents on both sides of _coverage's tile of 1,024 (one launch, or a partial
    # scan, the spine and a propagation), along a middle dimension too; nonzero, a boolean mask
    # and a boolean row index with all-false, all-true and random masks (the count is read back
    # before the compaction); scatter_, scatter_add_ and every scatter_reduce mode with and
    # without self, on distinct and on duplicate indices; index_add_. Values are on a grid, so
    # every sum and product is exact and the comparisons are equality.
    _run(
        """
        chestnut_py.register_device(NvMemoryContext.on(RunningCard()))
        g = torch.Generator().manual_seed(20261220)

        def grid(*shape):
            return torch.randint(-8, 8, shape, generator=g).float() / 4

        def same(got, want, label):
            assert got.dtype == want.dtype, (label, got.dtype, want.dtype)
            assert torch.equal(got.cpu(), want), label

        for shape, dim in (((3, 1000), 1), ((1025,), 0), ((2, 1500, 3), 1), ((5, 4), 0)):
            x = grid(*shape)
            same(torch.cumsum(x.to(D), dim), torch.cumsum(x, dim), f"cumsum {shape}")
            signs = torch.where(x > 0, 1.0, -1.0)
            same(torch.cumprod(signs.to(D), dim), torch.cumprod(signs, dim), f"cumprod {shape}")
            ints = torch.randint(-50, 50, shape, generator=g)
            same(torch.cumsum(ints.to(D), dim), torch.cumsum(ints, dim), f"int cumsum {shape}")
            flags = x > 0
            same(torch.cumsum(flags.to(D), dim), torch.cumsum(flags, dim), f"bool {shape}")
        x = grid(3, 700)
        rows = torch.tensor([True, False, True])
        for name, mask in (
            ("all false", torch.zeros(3, 700, dtype=torch.bool)),
            ("all true", torch.ones(3, 700, dtype=torch.bool)),
            ("random", x > 0),
        ):
            same(torch.nonzero(mask.to(D)), torch.nonzero(mask), f"nonzero {name}")
            same(x.to(D)[mask.to(D)], x[mask], f"mask {name}")
        same(x.to(D)[rows.to(D)], x[rows], "row mask")
        modes = ("sum", "prod", "amax", "amin", "mean")
        for duplicates in (False, True):
            if duplicates:
                index = torch.randint(0, 6, (3, 40), generator=g)
            else:
                index = torch.stack([torch.randperm(64, generator=g)[:40] for _ in range(3)])
            for dtype in (torch.float32, torch.int64):
                pool = torch.tensor([1.0, -1.0, 2.0, -2.0]).to(dtype)
                out = pool[torch.randint(0, 4, (3, 64), generator=g)]
                src = pool[torch.randint(0, 4, (3, 40), generator=g)]
                on = (out.to(D), index.to(D), src.to(D))
                label = f"{dtype} duplicates={duplicates}"
                same(on[0].clone().scatter_(1, on[1], on[2]),
                     out.clone().scatter_(1, index, src), f"scatter_ {label}")
                same(on[0].clone().scatter_add_(1, on[1], on[2]),
                     out.clone().scatter_add_(1, index, src), f"scatter_add_ {label}")
                for mode in modes:
                    if mode == "prod":  # +-1 only: a product of +-2 overflows nothing, but
                        ones = torch.where(src > 0, 1, -1).to(dtype)  # keeps it a sign
                        on_src, cpu_src = ones.to(D), ones
                    else:
                        on_src, cpu_src = on[2], src
                    for include_self in (True, False):
                        got = on[0].clone().scatter_reduce_(
                            1, on[1], on_src, mode, include_self=include_self
                        )
                        want = out.clone().scatter_reduce_(
                            1, index, cpu_src, mode, include_self=include_self
                        )
                        same(got, want, f"scatter_reduce {mode} self={include_self} {label}")
        target, rows_at = grid(5, 7), torch.tensor([0, 2, 2, 4])
        added = grid(4, 7)
        same(target.to(D).index_add_(0, rows_at.to(D), added.to(D)),
             target.clone().index_add_(0, rows_at, added), "index_add_")
        print("ok")
        """
    )


def test_conv2d_and_average_pooling_forward_and_backward_through_the_bridge_match_cpu() -> None:
    # F.conv2d (stride, padding, dilation, groups, a bias), F.avg_pool2d (with and without the
    # padding counted, a divisor override) and F.adaptive_avg_pool2d, forward and autograd
    # backward on NvMemoryContext over RunningCard (run_amd_im2col's operations and the FP32
    # matmul by the fake card's references), against CPU PyTorch at the AMD CNN test's tolerance
    # (test_cnn_training.py: rtol 1e-4, atol 1e-5). What reaches the card and with what bytes,
    # not the card's arithmetic.
    _run(
        """
        import torch.nn.functional as F

        chestnut_py.register_device(NvMemoryContext.on(RunningCard()))
        g = torch.Generator().manual_seed(20261221)
        tolerance = {"rtol": 1e-4, "atol": 1e-5}

        def both(step, *inputs):
            cpu = [t.clone().requires_grad_() for t in inputs]
            card = [t.to(D).requires_grad_() for t in inputs]
            want, got = step(*cpu), step(*card)
            upstream = torch.randn(want.shape, generator=g)
            want.backward(upstream)
            got.backward(upstream.to(D))
            torch.testing.assert_close(got.detach().cpu(), want.detach(), **tolerance)
            for mine, theirs in zip(card, cpu):
                torch.testing.assert_close(mine.grad.cpu(), theirs.grad, **tolerance)

        x = torch.randn(2, 4, 9, 8, generator=g)
        w, b = torch.randn(6, 4, 3, 3, generator=g), torch.randn(6, generator=g)
        both(lambda t, w, b: F.conv2d(t, w, b, stride=2, padding=1, dilation=2), x, w, b)
        both(lambda t, w: F.conv2d(t, w, padding=(1, 0)), x, w)
        grouped = torch.randn(6, 2, 3, 2, generator=g)
        both(lambda t, w: F.conv2d(t, w, stride=(1, 2), groups=2), x, grouped)
        both(lambda t: F.avg_pool2d(t, 3, 2, 1), x)
        both(lambda t: F.avg_pool2d(t, 3, 2, 1, count_include_pad=False), x)
        both(lambda t: F.avg_pool2d(t, (2, 3), divisor_override=5), x)
        both(lambda t: F.adaptive_avg_pool2d(t, (4, 3)), x)
        print("ok")
        """
    )


def test_the_coverage_hardware_checks_run_through_nvmemorycontext_off_the_card() -> None:
    # tests/e2e/test_nvidia_coverage_hardware.py's bodies, unchanged, at their small sizes on
    # NvMemoryContext over RunningCard: every family, the direct run_amd_im2col calls, conv2d and
    # the pools through autograd, scatter, and the CNN's three SGD steps (the loss falling) call
    # only what NvMemoryContext runs, with the bytes packed for each launch. The references are
    # the fake card's, so this proves the calls and bytes, not the card's numbers.
    out = _run(
        """
        from collections import Counter
        from tests.e2e.test_nvidia_coverage_hardware import cnn_check, small_checks

        card = RunningCard()
        chestnut_py.register_device(NvMemoryContext.on(card))
        checks = small_checks() + cnn_check()
        assert [c.line() for c in checks if c.outside] == []
        families = Counter(name for name, *_ in card.launched)
        print(f"checks {len(checks)} {dict(sorted(families.items()))}")
        """
    )
    print(out)  # noqa: T201 - the families launched, for the report
    assert out.strip().splitlines()[-1].startswith("checks ")
