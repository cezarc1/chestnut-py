import torch

from chestnut_py import register_device
from chestnut_runtime import MemoryContext
from chestnut_runtime.amd_persistent_vector import (
    AMD_PERSISTENT_VECTOR_IMAGE_SLOT_COUNT,
    AMD_PERSISTENT_VECTOR_RING_SIZE,
    AmdPersistentVectorController,
)
from chestnut_runtime.amd_pm4 import DispatchSpec, encode_dispatch

# Each matmul shape compiles its own image; one more distinct shape than there are slots
# forces a slot recycle, and revisiting early shapes reuses recycled code addresses.
_DISTINCT_SHAPES = tuple(range(2, AMD_PERSISTENT_VECTOR_IMAGE_SLOT_COUNT + 6))
_KERNEL_SHAPES = (*_DISTINCT_SHAPES, 2, 3, 2, 3, 4, 5)


def _dispatch_dwords() -> int:
    spec = DispatchSpec(
        program_base=1 << 40,
        entry_point=0,
        kernarg_address=1 << 40,
        completion_address=1 << 40,
        rsrc1=0,
        rsrc2=0,
        rsrc3=0,
        global_size=(64, 1, 1),
        local_size=(64, 1, 1),
        wave32=True,
        completion_value=1,
    )
    return len(encode_dispatch(spec))


_DISPATCH_DWORDS = _dispatch_dwords()


def test_instruction_cache_recycles_more_kernels_than_slots() -> None:
    with MemoryContext.open() as context:
        register_device(context)
        for k in _KERNEL_SHAPES:
            a = torch.linspace(-0.5, 0.5, 3 * k, dtype=torch.float32).reshape(3, k)
            b = torch.linspace(0.25, -0.25, k * 4, dtype=torch.float32).reshape(k, 4)
            device_a = a.to("chestnut")
            device_b = b.to("chestnut")
            result = torch.mm(device_a, device_b)
            actual = result.detach().cpu()
            expected = a @ b
            del result, device_a, device_b
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)


def test_ring_recycles_before_wrapping_and_keeps_computing() -> None:
    dispatches = AMD_PERSISTENT_VECTOR_RING_SIZE // 4 // _DISPATCH_DWORDS + 16
    with MemoryContext.open() as context:
        register_device(context)
        value = torch.zeros(64).to("chestnut")
        for _ in range(dispatches):
            value.add_(1.0)
        controller = context._persistent_vector
        assert isinstance(controller, AmdPersistentVectorController)
        # The cumulative write pointer restarted, so at least one ring recycle happened.
        assert controller._wptr < dispatches * _DISPATCH_DWORDS
        actual = value.cpu()
        del value
    torch.testing.assert_close(actual, torch.full((64,), float(dispatches)), rtol=0, atol=0)
