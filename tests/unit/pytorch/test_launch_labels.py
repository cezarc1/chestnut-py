from chestnut_py import _generic, _op_common
from chestnut_runtime.stream_trace import current_label


def test_registered_kernel_runs_under_its_aten_label() -> None:
    seen: list[str | None] = []

    def kernel(value: int) -> int:
        seen.append(current_label())
        return value + 1

    wrapped = _op_common.labelled("add.Tensor", kernel)
    assert wrapped(1) == 2
    assert seen == ["aten.add.Tensor"]
    assert current_label() is None
    assert _generic._labelled is _op_common.labelled
