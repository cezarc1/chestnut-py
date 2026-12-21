import pytest
from hypothesis import given
from hypothesis import strategies as st

from chestnut_runtime import (
    AmdConvSpec,
    AmdMatmulSpec,
    BlockState,
    DispatchSpec,
    OutOfMemoryError,
    TLSFAllocator,
    encode_dispatch,
    write_ring,
)

_U32_MAX = (1 << 32) - 1
_U64_LIMIT = 1 << 64


@st.composite
def _ring_cases(draw: st.DrawFn) -> tuple[tuple[int, ...], int, int]:
    ring_dwords = draw(st.integers(1, 64))
    commands = tuple(draw(st.lists(st.integers(0, _U32_MAX), max_size=ring_dwords)))
    wptr = draw(st.integers(0, _U64_LIMIT - 1 - len(commands)))
    return commands, ring_dwords, wptr


@given(case=_ring_cases())
def test_ring_stream_reconstructs_after_wrapping(case: tuple[tuple[int, ...], int, int]) -> None:
    commands, ring_dwords, wptr = case
    plan = write_ring(commands, ring_dwords=ring_dwords, wptr=wptr)
    ring: list[int | None] = [None] * ring_dwords

    for ring_write in plan.ring_writes:
        assert ring_write.words
        assert 0 <= ring_write.offset < ring_dwords
        assert ring_write.offset + len(ring_write.words) <= ring_dwords
        for index, word in enumerate(ring_write.words):
            slot = ring_write.offset + index
            assert ring[slot] is None
            ring[slot] = word

    positions = [(wptr + index) % ring_dwords for index in range(len(commands))]
    assert tuple(ring[position] for position in positions) == commands
    assert plan.wptr == wptr + len(commands)
    assert plan.doorbell_value == plan.wptr


@st.composite
def _dispatch_specs(draw: st.DrawFn) -> DispatchSpec:
    wave32 = draw(st.booleans())
    local_threads = draw(st.sampled_from((32, 64))) if wave32 else 64
    return DispatchSpec(
        program_base=draw(st.integers(1, 1 << 24)) * 256,
        entry_point=draw(st.integers(0, 16)) * 256,
        kernarg_address=draw(st.integers(1, 1 << 24)) * 8,
        completion_address=draw(st.integers(1, 1 << 24)) * 4,
        rsrc1=draw(st.integers(0, _U32_MAX)),
        rsrc2=draw(st.integers(0, _U32_MAX)),
        rsrc3=draw(st.integers(0, _U32_MAX)),
        global_size=(local_threads * draw(st.integers(1, 16)), 1, 1),
        local_size=(local_threads, 1, 1),
        wave32=wave32,
        completion_value=draw(st.integers(0, _U32_MAX)),
    )


@given(spec=_dispatch_specs())
def test_pm4_words_and_packet_headers_are_self_consistent(spec: DispatchSpec) -> None:
    words = encode_dispatch(spec)
    assert all(0 <= word <= _U32_MAX for word in words)

    offset = 0
    packet_count = 0
    while offset < len(words):
        header = words[offset]
        assert header >> 30 == 3
        payload_count = ((header >> 16) & 0x3FFF) + 1
        offset += payload_count + 1
        assert offset <= len(words)
        packet_count += 1
    assert offset == len(words)
    assert packet_count >= 5


@st.composite
def _matmul_specs(draw: st.DrawFn) -> AmdMatmulSpec:
    values = draw(st.tuples(*(st.integers(1, 4) for _ in range(7))))
    return AmdMatmulSpec(*values)


@given(spec=_matmul_specs())
def test_matmul_input_spans_match_brute_force_offsets(spec: AmdMatmulSpec) -> None:
    spec.validate()
    a_offsets = [
        row * spec.a_stride0 + column * spec.a_stride1
        for row in range(spec.m)
        for column in range(spec.k)
    ]
    b_offsets = [
        row * spec.b_stride0 + column * spec.b_stride1
        for row in range(spec.k)
        for column in range(spec.n)
    ]

    assert spec.input_a_element_count == max(a_offsets) + 1
    assert spec.input_b_element_count == max(b_offsets) + 1
    assert spec.output_element_count == len(range(spec.m)) * len(range(spec.n))


@given(multiplier=st.integers(2, 8), left_input=st.booleans())
def test_matmul_rejects_strided_span_beyond_u32(
    multiplier: int,
    left_input: bool,
) -> None:
    stride = _U32_MAX - (multiplier - 2)
    spec = (
        AmdMatmulSpec(multiplier, 1, 1, stride, 1, 1, 1)
        if left_input
        else AmdMatmulSpec(1, multiplier, 1, 1, 1, stride, 1)
    )
    assert max(spec.input_a_element_count, spec.input_b_element_count) > _U32_MAX
    with pytest.raises(ValueError, match="strided input range exceeds u32"):
        spec.validate()


@st.composite
def _conv_specs(draw: st.DrawFn) -> AmdConvSpec:
    input_height = draw(st.integers(1, 4))
    input_width = draw(st.integers(1, 4))
    pad_height = draw(st.integers(0, 2))
    pad_width = draw(st.integers(0, 2))
    return AmdConvSpec(
        batch=draw(st.integers(1, 2)),
        in_channels=draw(st.integers(1, 2)),
        out_channels=draw(st.integers(1, 2)),
        input_height=input_height,
        input_width=input_width,
        kernel_height=draw(st.integers(1, min(3, input_height + 2 * pad_height))),
        kernel_width=draw(st.integers(1, min(3, input_width + 2 * pad_width))),
        stride_height=draw(st.integers(1, 2)),
        stride_width=draw(st.integers(1, 2)),
        pad_height=pad_height,
        pad_width=pad_width,
    )


@given(spec=_conv_specs())
def test_convolution_spans_and_accesses_match_brute_force(spec: AmdConvSpec) -> None:
    spec.validate()
    input_offsets = [
        ((batch * spec.in_channels + channel) * spec.input_height + row) * spec.input_width + column
        for batch in range(spec.batch)
        for channel in range(spec.in_channels)
        for row in range(spec.input_height)
        for column in range(spec.input_width)
    ]
    weight_offsets = [
        ((output * spec.in_channels + channel) * spec.kernel_height + row) * spec.kernel_width
        + column
        for output in range(spec.out_channels)
        for channel in range(spec.in_channels)
        for row in range(spec.kernel_height)
        for column in range(spec.kernel_width)
    ]
    output_rows = tuple(
        range(
            0,
            spec.input_height + 2 * spec.pad_height - spec.kernel_height + 1,
            spec.stride_height,
        )
    )
    output_columns = tuple(
        range(
            0,
            spec.input_width + 2 * spec.pad_width - spec.kernel_width + 1,
            spec.stride_width,
        )
    )
    output_positions = [
        (row, column) for row in range(spec.output_height) for column in range(spec.output_width)
    ]

    assert spec.input_element_count == max(input_offsets) + 1
    assert spec.weight_element_count == max(weight_offsets) + 1
    assert spec.output_height == len(output_rows)
    assert spec.output_width == len(output_columns)
    assert spec.output_element_count == spec.batch * spec.out_channels * len(output_positions)

    accessed_inputs: set[int] = set()
    accessed_weights: set[int] = set()
    for output_row, output_column in output_positions:
        for output_channel in range(spec.out_channels):
            for input_channel in range(spec.in_channels):
                for kernel_row in range(spec.kernel_height):
                    for kernel_column in range(spec.kernel_width):
                        weight_offset = (
                            (output_channel * spec.in_channels + input_channel) * spec.kernel_height
                            + kernel_row
                        ) * spec.kernel_width + kernel_column
                        accessed_weights.add(weight_offset)
                        input_row = output_row * spec.stride_height + kernel_row - spec.pad_height
                        input_column = (
                            output_column * spec.stride_width + kernel_column - spec.pad_width
                        )
                        if (
                            0 <= input_row < spec.input_height
                            and 0 <= input_column < spec.input_width
                        ):
                            input_offset = (
                                input_channel * spec.input_height + input_row
                            ) * spec.input_width + input_column
                            accessed_inputs.add(input_offset)

    assert max(accessed_weights) + 1 == spec.weight_element_count
    assert all(0 <= offset < spec.input_element_count for offset in accessed_inputs)
    assert all(0 <= offset < spec.weight_element_count for offset in accessed_weights)


@given(batch=st.integers(2, 8))
def test_convolution_rejects_output_count_beyond_dispatch_limit(batch: int) -> None:
    spec = AmdConvSpec(batch, 1, _U32_MAX, 1, 1, 1, 1, 1, 1, 0, 0)
    assert spec.output_element_count > _U32_MAX
    with pytest.raises(ValueError, match="output is too large"):
        spec.validate()


@st.composite
def _allocator_cases(
    draw: st.DrawFn,
) -> tuple[int, int, int, tuple[tuple[int, int], ...], tuple[int, ...]]:
    requests = tuple(
        draw(
            st.lists(
                st.tuples(st.integers(1, 128), st.sampled_from((1, 2, 4, 8, 16, 32, 64))),
                max_size=12,
            )
        )
    )
    return (
        draw(st.integers(64, 512)),
        draw(st.integers(0, 63)),
        draw(st.sampled_from((1, 4, 16))),
        requests,
        tuple(draw(st.permutations(range(len(requests))))),
    )


@given(case=_allocator_cases())
def test_allocator_preserves_intervals_and_restores_capacity(
    case: tuple[int, int, int, tuple[tuple[int, int], ...], tuple[int, ...]],
) -> None:
    size, base, block_size, requests, free_order = case
    allocator = TLSFAllocator(size, base=base, block_size=block_size)
    allocations: dict[int, tuple[int, int]] = {}

    for request_index, (requested_size, alignment) in enumerate(requests):
        before = allocator.blocks
        try:
            address = allocator.alloc(requested_size, align=alignment)
        except OutOfMemoryError:
            assert allocator.blocks == before
            continue
        allocation_size = max(requested_size, block_size)
        assert address % alignment == 0
        assert base <= address
        assert address + allocation_size <= base + size
        for other_address, other_size in allocations.values():
            assert (
                address + allocation_size <= other_address or other_address + other_size <= address
            )
        allocations[request_index] = (address, allocation_size)

        allocated_blocks = [
            block for block in allocator.blocks if block.state is BlockState.ALLOCATED
        ]
        assert sum(block.size for block in allocated_blocks) == sum(
            allocation[1] for allocation in allocations.values()
        )
        assert sum(block.size for block in allocator.blocks) == size

    for request_index in free_order:
        if request_index not in allocations:
            continue
        address, _ = allocations.pop(request_index)
        allocator.free(address)

    assert not allocations
    restored = allocator.blocks
    assert len(restored) == 1
    assert restored[0].address == base
    assert restored[0].size == size
    assert restored[0].state is BlockState.FREE
