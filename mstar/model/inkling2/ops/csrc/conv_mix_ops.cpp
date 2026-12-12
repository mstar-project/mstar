// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Adapted from vLLM 01aeb8a csrc/torch_bindings.cpp and csrc/ops.h (inkling2_conv_mix)
//
// Registers vLLM's Inkling2 conv + mix kernel (inkling2/conv_mix.cu) as
// torch.ops.<MSTAR_INKLING2_LIBRARY>.conv_mix, with vLLM's schema. The build
// names the library after its GPU target (ops/conv_mix.py), so the builds of
// two targets can load in one process.

#include <torch/csrc/stable/library.h>
#include <torch/csrc/stable/tensor.h>

#include <optional>

#ifndef MSTAR_INKLING2_LIBRARY
  #error "build with -DMSTAR_INKLING2_LIBRARY=<library name> (ops/conv_mix.py)"
#endif
// STABLE_TORCH_LIBRARY pastes its name unexpanded; one more level expands it.
#define MSTAR_STABLE_TORCH_LIBRARY(ns, m) STABLE_TORCH_LIBRARY(ns, m)

void inkling2_conv_mix(
    torch::stable::Tensor const& x, torch::stable::Tensor& cache,
    torch::stable::Tensor const& conv_weight,
    torch::stable::Tensor const& positions,
    torch::stable::Tensor const& seq_idx, torch::stable::Tensor const& slots,
    torch::stable::Tensor const& block_table,
    torch::stable::Tensor const& query_start, int64_t stream_offset,
    int64_t stream_width, double conv_scale,
    std::optional<torch::stable::Tensor> residual,
    std::optional<torch::stable::Tensor> addend,
    torch::stable::Tensor& conv_out, torch::stable::Tensor const& stack,
    std::optional<torch::stable::Tensor> last,
    torch::stable::Tensor const& queries,
    std::optional<torch::stable::Tensor> norm_weight, double eps,
    double norm_eps, torch::stable::Tensor& out);

MSTAR_STABLE_TORCH_LIBRARY(MSTAR_INKLING2_LIBRARY, ops) {
  // Its short conv and AttnRes mix on an already reduced input.
  ops.def(
      "conv_mix(Tensor x, Tensor! cache, Tensor conv_weight, "
      "Tensor positions, Tensor seq_idx, Tensor slots, Tensor block_table, "
      "Tensor query_start, int stream_offset, int stream_width, "
      "float conv_scale, Tensor? residual, Tensor? addend, Tensor! conv_out, "
      "Tensor stack, Tensor? last, Tensor queries, Tensor? norm_weight, "
      "float eps, float norm_eps, Tensor! out) -> ()");
}

STABLE_TORCH_LIBRARY_IMPL(MSTAR_INKLING2_LIBRARY, CUDA, ops) {
  ops.impl("conv_mix", TORCH_BOX(&inkling2_conv_mix));
}
