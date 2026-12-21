import pytest

from chestnut_runtime import AmdConvSpec, AmdElementwiseOperation
from chestnut_runtime.amd_vector import _elementwise_kernel_source


def test_conv_spec_computes_nchw_ranges_and_kernel_defines() -> None:
    spec = AmdConvSpec(2, 3, 4, 8, 7, 3, 3, 2, 2, 1, 1)
    spec.validate()
    expected_height = (spec.input_height + 2 * spec.pad_height - spec.kernel_height) // 2 + 1
    expected_width = (spec.input_width + 2 * spec.pad_width - spec.kernel_width) // 2 + 1
    assert spec.output_height == expected_height
    assert spec.output_width == expected_width
    assert spec.input_element_count == 2 * 3 * 8 * 7
    assert spec.weight_element_count == 4 * 3 * 3 * 3
    assert spec.output_element_count == 2 * 4 * expected_height * expected_width

    source = _elementwise_kernel_source(AmdElementwiseOperation.CONV2D, conv_spec=spec)
    assert "#define AMD_ELEMENTWISE_OPERATION 9\n" in source
    assert "#define AMD_CONV_IN_CHANNELS 3U" in source
    assert "#define AMD_CONV_OUT_CHANNELS 4U" in source
    assert "#define AMD_CONV_STRIDE_HEIGHT 2U" in source
    assert "#define AMD_CONV_PAD_WIDTH 1U" in source
    assert "#define AMD_CONV_OUTPUT_HEIGHT 4U" in source
    max_source = _elementwise_kernel_source(AmdElementwiseOperation.MAX_POOL, conv_spec=spec)
    assert "#define AMD_ELEMENTWISE_OPERATION 10\n" in max_source
    avg_source = _elementwise_kernel_source(AmdElementwiseOperation.AVG_POOL, conv_spec=spec)
    assert "#define AMD_ELEMENTWISE_OPERATION 11\n" in avg_source
    norm_source = _elementwise_kernel_source(AmdElementwiseOperation.BATCH_NORM, conv_spec=spec)
    assert "#define AMD_ELEMENTWISE_OPERATION 12\n" in norm_source
    assert "const float* weight = b;" in norm_source
    assert "const float* running_var = b + 3 * AMD_CONV_IN_CHANNELS;" in norm_source
    rsqrt_source = _elementwise_kernel_source(AmdElementwiseOperation.RSQRT)
    assert "#define AMD_ELEMENTWISE_OPERATION 13\n" in rsqrt_source
    indices_source = _elementwise_kernel_source(
        AmdElementwiseOperation.MAX_POOL_WITH_INDICES, conv_spec=spec
    )
    assert "#define AMD_ELEMENTWISE_OPERATION 14\n" in indices_source
    assert "((long long*)b)[i] = best_index;" in indices_source


def test_conv_spec_rejects_kernel_larger_than_padded_input() -> None:
    spec = AmdConvSpec(1, 1, 1, 3, 3, 5, 5, 1, 1, 0, 0)
    with pytest.raises(ValueError, match="exceeds the padded input"):
        spec.validate()
