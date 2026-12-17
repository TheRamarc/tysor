#pragma once

#include "cpu_executor.h"
#include "cpu_kernels.h"

#include "runtime_utils.h"

#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <variant>

namespace cpu_backward_detail {

Diagnostic backward_error(std::string message);

Tensor negate(const Tensor &tensor);

std::optional<Diagnostic>
accumulate(std::map<std::size_t, Tensor> &gradients, std::size_t valueId,
           const Tensor &gradient);

std::variant<Tensor, Diagnostic> multiply(const Tensor &lhs,
                                                const Tensor &rhs);

std::variant<Tensor, Diagnostic> divide(const Tensor &lhs,
                                              const Tensor &rhs);

std::variant<Tensor, Diagnostic>
reduce_trailing_vector_gradient(const Tensor &grad);

std::variant<Tensor, Diagnostic>
backward_reshape_input(const Tensor &grad, const Tensor &input);

std::variant<Tensor, Diagnostic>
backward_repeat_kv_input(const Tensor &grad, const Tensor &input,
                         std::int64_t repeats);

std::variant<Tensor, Diagnostic>
backward_causal_mask_input(const Tensor &grad);

std::variant<Tensor, Diagnostic>
backward_rope_input(const Tensor &grad, std::int64_t head_dim,
                    double theta);

std::variant<Tensor, Diagnostic>
backward_embedding_weight(const Tensor &grad, const Tensor &indices,
                          std::int64_t num_embeddings,
                          std::int64_t embedding_dim);

std::variant<Tensor, Diagnostic> backward_silu(const Tensor &input,
                                                     const Tensor &grad);

std::variant<Tensor, Diagnostic> backward_gelu(const Tensor &input,
                                                     const Tensor &grad);

std::variant<Tensor, Diagnostic> backward_tanh(const Tensor &input,
                                                     const Tensor &grad);

std::variant<Tensor, Diagnostic>
backward_sigmoid(const Tensor &input, const Tensor &grad);

std::variant<Tensor, Diagnostic>
backward_softmax(const Tensor &output, const Tensor &grad);

std::variant<Tensor, Diagnostic>
backward_sum_input(const Tensor &grad, const Tensor &input);

std::variant<Tensor, Diagnostic>
backward_sum_axis_input(const Tensor &grad, const Tensor &input,
                        std::int64_t axis);

std::variant<Tensor, Diagnostic>
backward_mean_input(const Tensor &grad, const Tensor &input);

std::variant<Tensor, Diagnostic>
backward_mean_axis_input(const Tensor &grad, const Tensor &input,
                         std::int64_t axis);

std::variant<Tensor, Diagnostic>
backward_cross_entropy_logits(const Tensor &grad,
                              const Tensor &logits,
                              const Tensor &target);

std::variant<Tensor, Diagnostic>
backward_cross_entropy_target(const Tensor &target);

std::variant<Tensor, Diagnostic>
backward_rms_norm_input(const Tensor &grad, const Tensor &input,
                        std::int64_t hidden_size);

std::variant<Tensor, Diagnostic> backward_sqrt_input(const Tensor &grad,
                                                           const Tensor &input);

std::variant<Tensor, Diagnostic>
backward_rsqrt_input(const Tensor &grad, const Tensor &input);

std::optional<Diagnostic>
backward_binary(const GraphNode &op, const GraphExecutionResult &execution,
                const Tensor &grad,
                std::map<std::size_t, Tensor> &gradients);

} // namespace cpu_backward_detail
