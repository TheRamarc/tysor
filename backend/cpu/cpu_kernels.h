#pragma once

#include "closures.h"
#include "frontend_ir.h"
#include "tensor.h"

#include <cstdint>
#include <variant>

std::variant<Tensor, Diagnostic> elementwise_binary(
    FeBinaryOp op,
    const Tensor& lhs,
    const Tensor& rhs,
    RuntimeTensorWorkspace* workspace = nullptr
);
std::variant<Tensor, Diagnostic> tensor_scalar_binary(
    FeBinaryOp op,
    const Tensor& lhs,
    double rhs,
    RuntimeTensorWorkspace* workspace = nullptr
);
std::variant<Tensor, Diagnostic> scalar_tensor_binary(
    FeBinaryOp op,
    double lhs,
    const Tensor& rhs,
    RuntimeTensorWorkspace* workspace = nullptr
);
std::variant<Tensor, Diagnostic> matmul(
    const Tensor& lhs,
    const Tensor& rhs,
    RuntimeTensorWorkspace* workspace = nullptr
);
std::variant<Tensor, Diagnostic> matmul_relu(
    const Tensor& lhs,
    const Tensor& rhs,
    RuntimeTensorWorkspace* workspace = nullptr
);
std::variant<Tensor, Diagnostic> transpose_2d(
    const Tensor& tensor,
    RuntimeTensorWorkspace* workspace = nullptr
);

Tensor apply_relu(const Tensor& tensor, RuntimeTensorWorkspace* workspace = nullptr);
Tensor apply_silu(const Tensor& tensor, RuntimeTensorWorkspace* workspace = nullptr);
Tensor apply_gelu(const Tensor& tensor, RuntimeTensorWorkspace* workspace = nullptr);
Tensor apply_tanh(const Tensor& tensor, RuntimeTensorWorkspace* workspace = nullptr);
Tensor apply_sigmoid(const Tensor& tensor, RuntimeTensorWorkspace* workspace = nullptr);
std::variant<Tensor, Diagnostic> apply_softmax(
    const Tensor& tensor,
    RuntimeTensorWorkspace* workspace = nullptr
);

std::variant<Tensor, Diagnostic> apply_linear(
    const LinearClosure& closure,
    const Tensor& input,
    RuntimeTensorWorkspace* workspace = nullptr
);
std::variant<Tensor, Diagnostic> apply_embedding_with_parameters(
    const Tensor& indices,
    const Tensor& weight,
    std::int64_t num_embeddings,
    std::int64_t embedding_dim,
    RuntimeTensorWorkspace* workspace = nullptr
);
std::variant<Tensor, Diagnostic> apply_dropout(
    const Tensor& input,
    double probability,
    RuntimeTensorWorkspace* workspace = nullptr
);
std::variant<Tensor, Diagnostic> apply_reshape(
    const Tensor& input,
    std::vector<std::int64_t> shape,
    RuntimeTensorWorkspace* workspace = nullptr
);
std::variant<Tensor, Diagnostic> apply_transpose(
    const Tensor& input,
    RuntimeTensorWorkspace* workspace = nullptr
);
Tensor apply_sum(const Tensor& input, RuntimeTensorWorkspace* workspace = nullptr);
std::variant<Tensor, Diagnostic> apply_sum_axis(
    const Tensor& input,
    std::int64_t axis,
    RuntimeTensorWorkspace* workspace = nullptr
);
Tensor apply_mean(const Tensor& input, RuntimeTensorWorkspace* workspace = nullptr);
std::variant<Tensor, Diagnostic> apply_mean_axis(
    const Tensor& input,
    std::int64_t axis,
    RuntimeTensorWorkspace* workspace = nullptr
);
Tensor apply_sqrt(const Tensor& input, RuntimeTensorWorkspace* workspace = nullptr);
Tensor apply_rsqrt(const Tensor& input, RuntimeTensorWorkspace* workspace = nullptr);
std::variant<Tensor, Diagnostic> apply_repeat_kv(
    const Tensor& input,
    std::int64_t repeats,
    RuntimeTensorWorkspace* workspace = nullptr
);
std::variant<Tensor, Diagnostic> apply_flatten_heads(
    const Tensor& input,
    RuntimeTensorWorkspace* workspace = nullptr
);
std::variant<Tensor, Diagnostic> apply_causal_mask(
    const Tensor& input,
    RuntimeTensorWorkspace* workspace = nullptr
);
std::variant<Tensor, Diagnostic> apply_rope(
    const Tensor& input,
    std::int64_t head_dim,
    double theta,
    RuntimeTensorWorkspace* workspace = nullptr
);
std::variant<Tensor, Diagnostic> apply_rms_norm(
    const Tensor& input,
    std::int64_t hidden_size,
    RuntimeTensorWorkspace* workspace = nullptr
);
std::variant<Tensor, Diagnostic> apply_cross_entropy(
    const Tensor& logits,
    const Tensor& target,
    RuntimeTensorWorkspace* workspace = nullptr
);
