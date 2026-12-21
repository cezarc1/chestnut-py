from chestnut_runtime import compile_hip, load_hsaco

_VECTOR_ADD_SOURCE = r"""
extern "C" __attribute__((global)) void vector_add(
    const float* a, const float* b, float* c, unsigned int n) {
  unsigned int i = __builtin_amdgcn_workitem_id_x() +
                   __builtin_amdgcn_workgroup_id_x() * __builtin_amdgcn_workgroup_size_x();
  if (i < n) c[i] = a[i] + b[i];
}
"""


def test_compile_and_parse_gfx1200_vector_add() -> None:
    hsaco = compile_hip(_VECTOR_ADD_SOURCE, arch="gfx1200")

    assert hsaco
    kernel = load_hsaco(hsaco)
    assert kernel.image
    assert 0 <= kernel.entry_point < len(kernel.image)
    assert 0 < kernel.kernarg_segment_size <= 1 << 20
    assert kernel.private_segment_size <= 1 << 20
    assert kernel.group_segment_size <= 1 << 20
    assert len(kernel.image) % 4 == 0
