"""What ``NvMemoryContext`` does not run on the RTX 4090 yet: one explicit error each.

Every method ``chestnut_py``'s protocol or its C++ bridge names that has no kernel on this
card is here, with ``MemoryContext``'s signature, and raises ``NvUnsupportedError`` naming
itself before it reads an argument or sends anything. Nothing falls back to the CPU.
"""

from typing import TYPE_CHECKING

from chestnut_pci.errors import ChestnutError
from chestnut_runtime.amd_vector import AmdElementwiseDType

if TYPE_CHECKING:
    from chestnut_runtime.amd_custom import AmdCustomLaunchSpec
    from chestnut_runtime.stream_graph import StreamGraph

Matrix = tuple[int, tuple[int, int, int]]  # a matmul operand: its address, its strides


class NvUnsupportedError(ChestnutError):
    """An operation, or an operation in a dtype, that has no kernel on NVIDIA cards yet."""

    def __init__(self, operation: str) -> None:
        self.operation = operation
        super().__init__(f"{operation} is not available on NVIDIA cards yet")


class NvUnsupportedOperations:
    """``MemoryContext``'s methods that the RTX 4090 does not run yet, each refused by name."""

    def capture_error_word(self) -> object | None:
        raise NvUnsupportedError(operation="capture_error_word")

    def set_capture_error_word(self, va: int, owner: object) -> None:
        del va, owner
        raise NvUnsupportedError(operation="set_capture_error_word")

    # Graph capture (the bridge's ``native/graph.hpp``): nothing is queued here to capture.
    def graph_capture_begin(
        self, pool_first: int = 0, pool_second: int = 0, mode: int = 0
    ) -> "StreamGraph":
        del pool_first, pool_second, mode
        raise NvUnsupportedError(operation="graph_capture_begin")

    def graph_capture_end(self, graph: "StreamGraph") -> None:
        del graph
        raise NvUnsupportedError(operation="graph_capture_end")

    def graph_replay(self, graph: "StreamGraph") -> None:
        del graph
        raise NvUnsupportedError(operation="graph_replay")

    def graph_reset(self, graph: "StreamGraph") -> None:
        del graph
        raise NvUnsupportedError(operation="graph_reset")

    def graph_enable_debug_mode(self, graph: "StreamGraph") -> None:
        del graph
        raise NvUnsupportedError(operation="graph_enable_debug_mode")

    def graph_debug_dump(self, graph: "StreamGraph", path: str) -> None:
        del graph, path
        raise NvUnsupportedError(operation="graph_debug_dump")

    def run_amd_wmma_matmul(  # noqa: PLR0913 - MemoryContext's signature
        self,
        dtype: AmdElementwiseDType,
        sizes: tuple[int, int, int, int],
        a: Matrix,
        b: Matrix,
        c: Matrix,
        *,
        out_dtype: AmdElementwiseDType | None = None,
    ) -> None:
        del dtype, sizes, a, b, c, out_dtype
        raise NvUnsupportedError(operation="run_amd_wmma_matmul")

    def run_amd_gemv(  # noqa: PLR0913 - MemoryContext's signature
        self,
        dtype: AmdElementwiseDType,
        sizes: tuple[int, int],
        w_va: int,
        x_va: int,
        y_va: int,
        *,
        out_dtype: AmdElementwiseDType | None = None,
    ) -> None:
        del dtype, sizes, w_va, x_va, y_va, out_dtype
        raise NvUnsupportedError(operation="run_amd_gemv")

    def run_amd_rows_matmul(  # noqa: PLR0913 - MemoryContext's signature
        self,
        dtype: AmdElementwiseDType,
        sizes: tuple[int, int, int],
        x_va: int,
        w_va: int,
        y_va: int,
        *,
        out_dtype: AmdElementwiseDType | None = None,
    ) -> None:
        del dtype, sizes, x_va, w_va, y_va, out_dtype
        raise NvUnsupportedError(operation="run_amd_rows_matmul")

    def run_amd_custom_kernel(self, spec: "AmdCustomLaunchSpec") -> None:
        del spec
        raise NvUnsupportedError(operation="run_amd_custom_kernel")


__all__ = ["Matrix", "NvUnsupportedError", "NvUnsupportedOperations"]
