from statistics import median
from time import perf_counter

import pytest
import torch

from chestnut_py import register_device
from chestnut_runtime import MemoryContext, MemoryContextLiveAllocationsError


def test_dense_device_round_trip_empty_and_untyped_storage() -> None:
    with MemoryContext.open() as context:
        register_device(context)
        source = torch.arange(12, dtype=torch.float32).reshape(3, 4)
        device_tensor = source.to("chestnut")
        storage = device_tensor.untyped_storage()
        assert device_tensor.device.type == "chestnut"
        assert storage.device.type == "chestnut"
        assert storage.nbytes() == source.nbytes
        assert storage.data_ptr() == device_tensor.data_ptr()
        assert torch.equal(device_tensor.cpu(), source)
        del storage, device_tensor

        empty = torch.empty((2, 3), dtype=torch.float32, device="chestnut")
        empty_storage = empty.untyped_storage()
        assert empty.shape == (2, 3)
        assert empty_storage.nbytes() == 2 * 3 * torch.float32.itemsize
        assert empty_storage.data_ptr() == empty.data_ptr()
        del empty_storage, empty


def test_dense_transfer_dtype_conversion_and_strided_cpu_staging() -> None:
    with MemoryContext.open() as context:
        register_device(context)
        source = torch.arange(24, dtype=torch.float32).reshape(4, 6).t()
        assert not source.is_contiguous()
        device_tensor = source.to("chestnut", dtype=torch.float16)
        expected = source.to(torch.float16)
        assert device_tensor.dtype is torch.float16
        assert not device_tensor.is_contiguous()
        torch.testing.assert_close(device_tensor.cpu(), expected, rtol=0, atol=0)
        del device_tensor


def test_dense_transfer_odd_bytes_and_unaligned_uint8_views() -> None:
    with MemoryContext.open() as context:
        register_device(context)
        source = torch.tensor([1, 2, 3], dtype=torch.uint8)
        device_tensor = source.to("chestnut")
        view = device_tensor[1:]
        torch.testing.assert_close(view.cpu(), source[1:], rtol=0, atol=0)
        view.copy_(torch.tensor([9, 10], dtype=torch.uint8))
        torch.testing.assert_close(
            device_tensor.cpu(), torch.tensor([1, 9, 10], dtype=torch.uint8), rtol=0, atol=0
        )
        del view, device_tensor


def _make_sentinel_and_source(
    dtype: torch.dtype,
    count: int,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    padded_len = count + 7
    src_len = count + 3
    idx = torch.arange(padded_len, dtype=torch.int64)
    if dtype in (torch.float16, torch.bfloat16):
        sentinel = ((idx % 61) - 100).to(dtype)
        cpu_src = torch.randn(src_len, generator=generator, dtype=torch.float32).to(dtype)
        return sentinel, cpu_src
    if dtype is torch.uint8:
        sentinel = ((idx * 37 + 0xA5) & 0xFF).to(torch.uint8)
        cpu_src = torch.randint(0, 256, (src_len,), generator=generator, dtype=torch.int64).to(
            torch.uint8
        )
        return sentinel, cpu_src
    if dtype is torch.bool:
        sentinel = (idx % 2) == 0
        cpu_src = torch.randint(0, 2, (src_len,), generator=generator, dtype=torch.int64) == 1
        return sentinel, cpu_src
    msg = f"Unexpected test dtype {dtype}"
    raise AssertionError(msg)


def test_zero_copy_odd_sized_unaligned_views_all_dtypes() -> None:
    gen = torch.Generator(device="cpu").manual_seed(20261216)
    dtypes = (torch.float16, torch.bfloat16, torch.uint8, torch.bool)
    counts = (1, 3, 257, 524_291)
    with MemoryContext.open() as context:
        register_device(context)
        for dtype in dtypes:
            for count in counts:
                sentinel, cpu_src = _make_sentinel_and_source(dtype, count, gen)
                dev_base = sentinel.to("chestnut")
                dev_slice = dev_base[3 : 3 + count]
                try:
                    cpu_slice = cpu_src[1 : 1 + count]
                    dev_slice.copy_(cpu_slice)
                    assert torch.equal(dev_slice.cpu(), cpu_slice)
                    assert torch.equal(dev_base[:3].cpu(), sentinel[:3])
                    assert torch.equal(dev_base[3 + count :].cpu(), sentinel[3 + count :])
                finally:
                    del dev_slice, dev_base


def test_dense_device_to_device_copy_converts_strides_and_dtypes_on_device() -> None:
    with MemoryContext.open() as context:
        register_device(context)
        cpu = torch.arange(6, dtype=torch.float32)
        source = cpu.to("chestnut")
        view = source.as_strided((2, 3), (1, 2))
        destination = torch.empty((2, 3), dtype=torch.float32, device="chestnut")
        destination.copy_(view)
        torch.testing.assert_close(
            destination.cpu(), cpu.as_strided((2, 3), (1, 2)), rtol=0, atol=0
        )
        half_source = cpu.reshape(2, 3).to("chestnut", dtype=torch.float16)
        destination.copy_(half_source)
        torch.testing.assert_close(destination.cpu(), cpu.reshape(2, 3), rtol=0, atol=0)
        destination.copy_(source[:3])
        torch.testing.assert_close(destination.cpu(), cpu[:3].expand(2, 3), rtol=0, atol=0)
        with pytest.raises(RuntimeError, match="cannot broadcast"):
            destination.copy_(source)
        with pytest.raises(NotImplementedError, match=r"dtype torch\.uint32"):
            destination.copy_(source.view(torch.uint32)[:3])
        del half_source, destination, view, source


def _assert_device_result(result: torch.Tensor, expected: torch.Tensor) -> None:
    assert result.device.type == "chestnut"
    assert result.device.index == 0
    assert result.dtype is torch.float32
    torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("operation", ["add", "mul"])
def test_out_of_place_binary_matches_cpu(operation: str) -> None:
    with MemoryContext.open() as context:
        register_device(context)
        source_a = torch.tensor([[1.0, -2.0], [3.5, 4.0]], dtype=torch.float32)
        source_b = torch.tensor([[5.0, 6.0], [-7.0, 0.5]], dtype=torch.float32)
        device_a = source_a.to("chestnut")
        device_b = source_b.to("chestnut")

        if operation == "add":
            result = torch.add(device_a, device_b)
            expected = torch.add(source_a, source_b)
        else:
            result = torch.mul(device_a, device_b)
            expected = torch.mul(source_a, source_b)

        _assert_device_result(result, expected)
        assert result.data_ptr() not in {device_a.data_ptr(), device_b.data_ptr()}
        del result, device_a, device_b


@pytest.mark.parametrize("operation", ["add", "mul"])
def test_in_place_binary_mutates_original_allocation(operation: str) -> None:
    with MemoryContext.open() as context:
        register_device(context)
        source_a = torch.tensor([[1.0, -2.0], [3.5, 4.0]], dtype=torch.float32)
        source_b = torch.tensor([[5.0, 6.0], [-7.0, 0.5]], dtype=torch.float32)
        device_a = source_a.to("chestnut")
        device_b = source_b.to("chestnut")
        original_va = device_a.data_ptr()

        if operation == "add":
            returned = device_a.add_(device_b)
            expected = torch.add(source_a, source_b)
        else:
            returned = device_a.mul_(device_b)
            expected = torch.mul(source_a, source_b)

        assert returned is device_a
        assert device_a.data_ptr() == original_va
        _assert_device_result(device_a, expected)
        del returned, device_a, device_b


def test_out_of_place_relu_matches_cpu() -> None:
    with MemoryContext.open() as context:
        register_device(context)
        source = torch.tensor([[-3.0, -0.0, 2.5], [0.0, 7.0, -8.0]], dtype=torch.float32)
        device_source = source.to("chestnut")

        result = torch.relu(device_source)

        _assert_device_result(result, torch.relu(source))
        assert result.is_contiguous()
        assert result.data_ptr() != device_source.data_ptr()
        del result, device_source


def test_in_place_relu_mutates_original_allocation() -> None:
    with MemoryContext.open() as context:
        register_device(context)
        source = torch.tensor([[-3.0, -0.0, 2.5], [0.0, 7.0, -8.0]], dtype=torch.float32)
        device_source = source.to("chestnut")
        original_va = device_source.data_ptr()

        returned = device_source.relu_()

        assert returned is device_source
        assert device_source.data_ptr() == original_va
        _assert_device_result(device_source, torch.relu(source))
        del returned, device_source


def test_reshaped_view_dispatches_and_mutates_dense_storage() -> None:
    with MemoryContext.open() as context:
        register_device(context)
        source = torch.tensor([-3.0, -2.0, -1.0, 1.0, 2.0, 3.0], dtype=torch.float32)
        device_source = source.to("chestnut")
        view = device_source.view(2, 3).reshape(3, 2)
        assert view.shape == (3, 2)
        assert view.is_contiguous()
        assert view.data_ptr() == device_source.data_ptr()
        assert view.untyped_storage().data_ptr() == device_source.untyped_storage().data_ptr()

        result = torch.relu(view)
        _assert_device_result(result, torch.relu(source).reshape(3, 2))
        returned = view.relu_()
        assert returned is view
        _assert_device_result(device_source, torch.relu(source))
        del returned, result, view, device_source


def test_fill_scalar_initializes_contiguous_float32_storage() -> None:
    with MemoryContext.open() as context:
        register_device(context)
        device_tensor = torch.empty((2, 3), dtype=torch.float32, device="chestnut")
        returned = device_tensor.fill_(-2.5)
        assert returned is device_tensor
        _assert_device_result(device_tensor, torch.full((2, 3), -2.5))
        zeros = torch.zeros(4, dtype=torch.float32, device="chestnut")
        _assert_device_result(zeros, torch.zeros(4))
        del zeros, returned, device_tensor


def test_elementwise_rejects_unsupported_dtype_and_handles_strides() -> None:
    with MemoryContext.open() as context:
        register_device(context)
        double_tensor = torch.ones(4, dtype=torch.float64).to("chestnut")
        source = torch.linspace(-1, 1, 6, dtype=torch.float32)
        non_contiguous = source.to("chestnut").as_strided((2, 3), (1, 2))

        with pytest.raises(NotImplementedError, match=r"dtype torch\.float64"):
            torch.relu(double_tensor)
        torch.testing.assert_close(
            torch.relu(non_contiguous).cpu(),
            torch.relu(source.as_strided((2, 3), (1, 2))),
            rtol=0,
            atol=0,
        )
        del non_contiguous, double_tensor


def test_storage_offset_views_copy_fill_and_compute_in_place() -> None:
    with MemoryContext.open() as context:
        register_device(context)
        source = torch.arange(8, dtype=torch.float32)
        base = source.to("chestnut")
        view = base[2:6]

        torch.testing.assert_close(view.cpu(), source[2:6], rtol=0, atol=0)
        shifted = (source[2:6] - 4).to("chestnut")
        _assert_device_result(torch.relu(shifted), torch.relu(source[2:6] - 4))
        del shifted
        view.fill_(-3)
        expected = source.clone()
        expected[2:6] = -3
        _assert_device_result(base, expected)
        base.add_(base)
        _assert_device_result(base, expected * 2)
        del view, base


def test_elementwise_mutation_handles_tail_counts_and_large_pages() -> None:
    with MemoryContext.open() as context:
        register_device(context)
        for count in (1, 63, 65, (2 << 20) // 4 + 1):
            source = torch.linspace(-2, 2, count, dtype=torch.float32)
            device_source = source.to("chestnut")
            result = torch.relu(device_source)
            _assert_device_result(result, torch.relu(source))
            del result, device_source, source


def test_context_close_rejects_live_device_tensors() -> None:
    context = MemoryContext.open()
    register_device(context)
    device_tensor = torch.ones(4, dtype=torch.float32).to("chestnut")
    with pytest.raises(MemoryContextLiveAllocationsError, match="release all device tensors"):
        context.close()
    del device_tensor
    context.close()


def test_core_eager_add_alpha_supports_sgd_style_mutation() -> None:
    with MemoryContext.open() as context:
        register_device(context)
        parameter = torch.tensor([0.1, -0.2, 0.3, 1.0], dtype=torch.float32)
        gradient = torch.tensor([0.01, 0.02, -0.03, -0.5], dtype=torch.float32)
        device_parameter = parameter.to("chestnut")
        device_gradient = gradient.to("chestnut")

        result = torch.add(device_parameter, device_gradient, alpha=2)
        _assert_device_result(result, torch.add(parameter, gradient, alpha=2))
        returned = device_parameter.add_(device_gradient, alpha=-0.1)
        expected = torch.add(parameter, gradient, alpha=-0.1)
        assert returned is device_parameter
        torch.testing.assert_close(device_parameter.cpu(), expected, rtol=1e-6, atol=1e-6)
        del returned, result, device_parameter, device_gradient


def test_core_eager_scalar_subtraction_and_negation_overloads() -> None:
    with MemoryContext.open() as context:
        register_device(context)
        source = torch.tensor([-2.0, -0.5, 0.0, 1.5], dtype=torch.float32)
        other = torch.tensor([0.5, 1.0, -1.0, 2.0], dtype=torch.float32)
        device_source = source.to("chestnut")
        device_other = other.to("chestnut")
        warmup = torch.relu(device_source)
        _assert_device_result(warmup, torch.relu(source))
        del warmup
        initial_block_count = len(context._physical_allocator.blocks)

        _assert_device_result(
            torch.add(device_source, 0.25, alpha=-2), torch.add(source, 0.25, alpha=-2)
        )
        _assert_device_result(torch.mul(device_source, -0.5), torch.mul(source, -0.5))
        _assert_device_result(
            torch.sub(device_source, 0.25, alpha=2), torch.sub(source, 0.25, alpha=2)
        )
        _assert_device_result(torch.sub(device_source, device_other), torch.sub(source, other))
        _assert_device_result(torch.neg(device_source), torch.neg(source))

        inplace = source.to("chestnut")
        expected = source.clone()
        returned = inplace.add_(0.25, alpha=-2)
        expected = torch.add(expected, 0.25, alpha=-2)
        assert returned is inplace
        inplace.mul_(-0.5)
        expected = torch.mul(expected, -0.5)
        inplace.sub_(0.25, alpha=2)
        expected = torch.sub(expected, 0.25, alpha=2)
        inplace.neg_()
        expected = torch.neg(expected)
        inplace.sub_(device_other, alpha=0.5)
        expected = torch.sub(expected, other, alpha=0.5)
        _assert_device_result(inplace, expected)
        del returned, inplace
        assert len(context._physical_allocator.blocks) == initial_block_count
        del device_source, device_other


def test_core_eager_transpose_detach_and_ones_like() -> None:
    with MemoryContext.open() as context:
        register_device(context)
        source = torch.arange(6, dtype=torch.float32).reshape(2, 3)
        device_source = source.to("chestnut")
        transposed = device_source.t()
        assert transposed.shape == (3, 2)
        assert transposed.stride() == (1, 3)
        assert transposed.untyped_storage().data_ptr() == device_source.untyped_storage().data_ptr()
        torch.testing.assert_close(transposed.cpu(), source.t(), rtol=0, atol=0)

        detached = transposed.detach()
        assert detached.untyped_storage().data_ptr() == transposed.untyped_storage().data_ptr()
        ones = torch.ones_like(device_source)
        _assert_device_result(ones, torch.ones_like(source))
        assert ones.data_ptr() != device_source.data_ptr()
        del ones, detached, transposed, device_source


def test_core_eager_relu_backward_matches_cpu_autograd() -> None:
    with MemoryContext.open() as context:
        register_device(context)
        source = torch.tensor([-2.0, -0.0, 0.0, 1.5], dtype=torch.float32, requires_grad=True)
        gradient = torch.tensor([0.25, -0.5, 1.0, 2.0], dtype=torch.float32)
        expected = torch.relu(source)
        expected.backward(gradient)
        assert source.grad is not None

        device_source = source.detach().to("chestnut")
        device_source.requires_grad_()
        device_result = torch.relu(device_source)
        device_result.backward(gradient.to("chestnut"))
        assert device_source.grad is not None
        _assert_device_result(device_source.grad, source.grad)
        thr_bwd = torch.ops.aten.threshold_backward(gradient.to("chestnut"), device_source, 1)
        _assert_device_result(thr_bwd, torch.ops.aten.threshold_backward(gradient, source, 1))
        del thr_bwd
        device_source.grad = None
        del device_result, device_source


def test_core_eager_full_sum_matches_cpu_with_keepdim_and_empty() -> None:
    with MemoryContext.open() as context:
        register_device(context)
        source = torch.linspace(-2, 3, 65, dtype=torch.float32).reshape(5, 13)
        device_source = source.to("chestnut")
        result = torch.sum(device_source)
        assert result.device.type == "chestnut"
        assert result.shape == ()
        torch.testing.assert_close(result.cpu(), torch.sum(source), rtol=1e-6, atol=1e-6)

        keepdim = torch.sum(device_source, dim=[], keepdim=True)
        assert keepdim.shape == (1, 1)
        torch.testing.assert_close(
            keepdim.cpu(), torch.sum(source, dim=[], keepdim=True), rtol=1e-6, atol=1e-6
        )
        empty = torch.empty(0, dtype=torch.float32, device="chestnut")
        torch.testing.assert_close(torch.sum(empty).cpu(), torch.tensor(0.0), rtol=0, atol=0)
        torch.testing.assert_close(
            torch.sum(device_source, dim=1).cpu(), torch.sum(source, dim=1), rtol=1e-6, atol=1e-6
        )
        del empty, keepdim, result, device_source


def test_core_eager_mse_loss_forward_backward_matches_cpu() -> None:
    with MemoryContext.open() as context:
        register_device(context)
        for reduction in ("mean", "sum"):
            source = torch.linspace(-1, 2, 12, dtype=torch.float32).reshape(3, 4)
            source.requires_grad_()
            target = torch.linspace(0.5, -1, 12, dtype=torch.float32).reshape(3, 4)
            expected_loss = torch.nn.functional.mse_loss(source, target, reduction=reduction)
            expected_loss.backward()
            assert source.grad is not None

            device_source = source.detach().to("chestnut")
            device_source.requires_grad_()
            device_target = target.to("chestnut")
            loss = torch.nn.functional.mse_loss(device_source, device_target, reduction=reduction)
            torch.testing.assert_close(loss.cpu(), expected_loss, rtol=1e-5, atol=1e-6)
            loss.backward()
            assert device_source.grad is not None
            torch.testing.assert_close(device_source.grad.cpu(), source.grad, rtol=1e-5, atol=1e-6)
            device_source.grad = None
            del loss, device_source, device_target

        source = torch.tensor([1.0, -2.0, 3.0], dtype=torch.float32)
        target = torch.tensor([0.5, 2.0, 1.0], dtype=torch.float32)
        loss = torch.nn.functional.mse_loss(
            source.to("chestnut"), target.to("chestnut"), reduction="none"
        )
        _assert_device_result(loss, torch.nn.functional.mse_loss(source, target, reduction="none"))
        del loss


def test_core_eager_mm_matches_cpu_with_transposed_inputs() -> None:
    with MemoryContext.open() as context:
        register_device(context)
        source_a = torch.linspace(-1, 1, 12, dtype=torch.float32).reshape(3, 4)
        source_b = torch.linspace(0.5, 2, 8, dtype=torch.float32).reshape(4, 2)
        device_a = source_a.to("chestnut")
        device_b = source_b.to("chestnut")
        result = torch.mm(device_a, device_b)
        torch.testing.assert_close(result.cpu(), torch.mm(source_a, source_b), rtol=1e-5, atol=1e-6)
        del result, device_b

        source_bt = torch.linspace(-2, 1, 8, dtype=torch.float32).reshape(2, 4)
        device_bt = source_bt.to("chestnut").t()
        assert not device_bt.is_contiguous()
        result = torch.mm(device_a, device_bt)
        torch.testing.assert_close(
            result.cpu(), torch.mm(source_a, source_bt.t()), rtol=1e-5, atol=1e-6
        )
        del result, device_bt, device_a

        source_at = torch.linspace(-1, 2, 12, dtype=torch.float32).reshape(4, 3)
        source_b = torch.linspace(1, -1, 8, dtype=torch.float32).reshape(4, 2)
        device_at = source_at.to("chestnut").t()
        device_b = source_b.to("chestnut")
        result = torch.mm(device_at, device_b)
        torch.testing.assert_close(
            result.cpu(), torch.mm(source_at.t(), source_b), rtol=1e-5, atol=1e-6
        )
        del result, device_at, device_b


def test_core_eager_addmm_and_linear_forward_match_cpu() -> None:
    with MemoryContext.open() as context:
        register_device(context)
        source_a = torch.linspace(-1, 1, 12, dtype=torch.float32).reshape(3, 4)
        source_b = torch.linspace(0.5, 2, 8, dtype=torch.float32).reshape(4, 2)
        bias = torch.tensor([0.25, -0.5], dtype=torch.float32)
        device_a = source_a.to("chestnut")
        device_b = source_b.to("chestnut")
        device_bias = bias.to("chestnut")
        result = torch.addmm(device_bias, device_a, device_b)
        expected = torch.addmm(bias, source_a, source_b)
        torch.testing.assert_close(result.cpu(), expected, rtol=1e-5, atol=1e-6)
        with pytest.raises(RuntimeError, match="beta=1 and alpha=1"):
            torch.addmm(device_bias, device_a, device_b, alpha=2)
        del result, device_b

        weight = torch.linspace(-0.5, 0.5, 8, dtype=torch.float32).reshape(2, 4)
        device_weight = weight.to("chestnut")
        result = torch.nn.functional.linear(device_a, device_weight, device_bias)
        expected = torch.nn.functional.linear(source_a, weight, bias)
        torch.testing.assert_close(result.cpu(), expected, rtol=1e-5, atol=1e-6)
        del result, device_weight, device_bias, device_a


def test_core_eager_column_sum_and_linear_backward_match_cpu() -> None:
    with MemoryContext.open() as context:
        register_device(context)
        source = torch.linspace(-1, 1, 12, dtype=torch.float32).reshape(3, 4)
        weight = torch.linspace(-0.5, 0.5, 8, dtype=torch.float32).reshape(2, 4)
        bias = torch.tensor([0.25, -0.5], dtype=torch.float32)
        source.requires_grad_()
        weight.requires_grad_()
        bias.requires_grad_()
        gradient = torch.tensor([[0.1, -0.2], [0.3, 0.4], [-0.5, 0.6]], dtype=torch.float32)
        expected = torch.nn.functional.linear(source, weight, bias)
        expected.backward(gradient)
        assert source.grad is not None
        assert weight.grad is not None
        assert bias.grad is not None

        device_source = source.detach().to("chestnut")
        device_weight = weight.detach().to("chestnut")
        device_bias = bias.detach().to("chestnut")
        device_source.requires_grad_()
        device_weight.requires_grad_()
        device_bias.requires_grad_()
        result = torch.nn.functional.linear(device_source, device_weight, device_bias)
        result.backward(gradient.to("chestnut"))
        torch.testing.assert_close(result.cpu(), expected, rtol=1e-5, atol=1e-6)
        assert device_source.grad is not None
        assert device_weight.grad is not None
        assert device_bias.grad is not None
        torch.testing.assert_close(device_source.grad.cpu(), source.grad, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(device_weight.grad.cpu(), weight.grad, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(device_bias.grad.cpu(), bias.grad, rtol=1e-5, atol=1e-6)

        columns = torch.sum(device_source, dim=0, keepdim=True)
        torch.testing.assert_close(
            columns.cpu(), torch.sum(source.detach(), dim=0, keepdim=True), rtol=1e-5, atol=1e-6
        )
        device_source.grad = None
        device_weight.grad = None
        device_bias.grad = None
        del columns, result, device_source, device_weight, device_bias


def test_stress_five_hundred_mixed_dispatches_reclaim_temporary_resources() -> None:
    with MemoryContext.open() as context:
        register_device(context)
        source_a = torch.linspace(-1, 1, 65, dtype=torch.float32)
        source_b = torch.linspace(0.5, 1.5, 65, dtype=torch.float32)
        device_a = source_a.to("chestnut")
        device_b = source_b.to("chestnut")
        warmup = torch.relu(device_a)
        _assert_device_result(warmup, torch.relu(source_a))
        del warmup
        initial_block_count = len(context._physical_allocator.blocks)
        durations: list[float] = []

        for iteration in range(500):
            started = perf_counter()
            match iteration % 3:
                case 0:
                    result = torch.add(device_a, device_b)
                    expected = source_a + source_b
                case 1:
                    result = torch.mul(device_a, device_b)
                    expected = source_a * source_b
                case 2:
                    result = torch.relu(device_a)
                    expected = torch.relu(source_a)
                case _:
                    raise AssertionError
            durations.append(perf_counter() - started)
            _assert_device_result(result, expected)
            del result, expected

        assert len(context._physical_allocator.blocks) == initial_block_count
        print(  # noqa: T201 - serial hardware run records measured dispatch latency
            "500 mixed dispatches (seconds): "
            f"total={sum(durations):.3f} min={min(durations):.4f} "
            f"median={median(durations):.4f} max={max(durations):.4f}"
        )
        del device_a, device_b
