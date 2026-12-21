// Copyright (c) 2026 chestnut-py contributors
// SPDX-License-Identifier: MIT

#pragma once

#include <ATen/Context.h>
#include <ATen/SDPBackend.h>
#include <ATen/autocast_mode.h>
#include <ATen/core/Tensor.h>

#include <cstdint>
#include <optional>

namespace chestnut::native {

// scaled_dot_product_attention consults the _fused_sdp_choice DispatchStub rather than the Python
// operator table. BF16/FP16 4-D non-GQA attention takes the overrideable WMMA backend
// (chestnut_py._attention); everything else keeps PyTorch's FP32-upcast math path.
inline bool chestnut_sdpa_overrideable_fits(const at::Tensor& query, const at::Tensor& key,
                                            const at::Tensor& value,
                                            const std::optional<at::Tensor>& attn_mask,
                                            double dropout_p, bool is_causal, bool enable_gqa) {
  constexpr int64_t rank = 4;
  const auto dtype = query.scalar_type();
  const bool reduced = dtype == at::kBFloat16 || dtype == at::kHalf;
  if (!reduced || key.scalar_type() != dtype || value.scalar_type() != dtype ||
      !query.is_privateuseone() || !key.is_privateuseone() || !value.is_privateuseone() ||
      !(dropout_p >= 0.0 && dropout_p <= 1.0) || enable_gqa) {
    return false;
  }
  if (query.dim() != rank || key.dim() != rank || value.dim() != rank || query.numel() == 0 ||
      key.numel() == 0 || value.numel() == 0) {
    return false;
  }
  if (key.size(0) != query.size(0) || value.size(0) != query.size(0) ||
      key.size(1) != query.size(1) || value.size(1) != query.size(1) ||
      value.size(2) != key.size(2) || key.size(3) != query.size(3)) {
    return false;
  }
  if (attn_mask.has_value() && attn_mask->defined()) {
    const auto mask_dtype = attn_mask->scalar_type();
    if (is_causal || attn_mask->dim() > rank || attn_mask->requires_grad() ||
        (mask_dtype != at::kBool && mask_dtype != dtype)) {
      return false;
    }
  }
  return true;
}

inline int64_t chestnut_fused_sdp_choice(const at::Tensor& query, const at::Tensor& key,
                                         const at::Tensor& value,
                                         const std::optional<at::Tensor>& attn_mask,
                                         double dropout_p, bool is_causal,
                                         std::optional<double> /*scale*/, bool enable_gqa) {
  const auto& context = at::globalContext();
  if (context.userEnabledOverrideableSDP() &&
      chestnut_sdpa_overrideable_fits(query, key, value, attn_mask, dropout_p, is_causal,
                                      enable_gqa)) {
    return static_cast<int64_t>(at::SDPBackend::overrideable);
  }
  TORCH_CHECK(context.userEnabledMathSDP(),
              "No viable backend for scaled_dot_product_attention was found. This is likely due "
              "to turning off both the math kernel and the fused kernels.");
  return static_cast<int64_t>(at::SDPBackend::math);
}

}  // namespace chestnut::native

namespace at::autocast {

inline Tensor chestnut_binary_cross_entropy_banned(const Tensor&, const Tensor&,
                                                   const std::optional<Tensor>&, int64_t) {
  TORCH_CHECK(
      false,
      "torch.nn.functional.binary_cross_entropy and torch.nn.BCELoss are unsafe to autocast.\n"
      "Many models use a sigmoid layer right before the binary cross entropy layer.\n"
      "In this case, combine the two layers using "
      "torch.nn.functional.binary_cross_entropy_with_logits\n"
      "or torch.nn.BCEWithLogitsLoss.  binary_cross_entropy_with_logits and BCEWithLogits are\n"
      "safe to autocast.");
}

}  // namespace at::autocast
