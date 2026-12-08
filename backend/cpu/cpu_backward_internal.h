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

SimpleTensor negate(const SimpleTensor &tensor);

std::optional<Diagnostic>
accumulate(std::map<std::size_t, SimpleTensor> &gradients, std::size_t valueId,
           const SimpleTensor &gradient);

std::variant<SimpleTensor, Diagnostic> multiply(const SimpleTensor &lhs,
                                                const SimpleTensor &rhs);

std::variant<SimpleTensor, Diagnostic> divide(const SimpleTensor &lhs,
                                              const SimpleTensor &rhs);

std::variant<SimpleTensor, Diagnostic>
reduce_trailing_vector_gradient(const SimpleTensor &grad);

std::variant<SimpleTensor, Diagnostic>
backward_reshape_input(const SimpleTensor &grad, const SimpleTensor &input);

std::variant<SimpleTensor, Diagnostic>
backward_repeat_kv_input(const SimpleTensor &grad, const SimpleTensor &input,
                         std::int64_t repeats);

std::variant<SimpleTensor, Diagnostic>
backward_causal_mask_input(const SimpleTensor &grad);

std::variant<SimpleTensor, Diagnostic>
backward_rope_input(const SimpleTensor &grad, std::int64_t head_dim,
                    double theta);

std::variant<SimpleTensor, Diagnostic>
backward_embedding_weight(const SimpleTensor &grad, const SimpleTensor &indices,
                          std::int64_t num_embeddings,
                          std::int64_t embedding_dim);

std::variant<SimpleTensor, Diagnostic> backward_silu(const SimpleTensor &input,
                                                     const SimpleTensor &grad);

std::variant<SimpleTensor, Diagnostic> backward_gelu(const SimpleTensor &input,
                                                     const SimpleTensor &grad);

std::variant<SimpleTensor, Diagnostic> backward_tanh(const SimpleTensor &input,
                                                     const SimpleTensor &grad);

std::variant<SimpleTensor, Diagnostic>
backward_sigmoid(const SimpleTensor &input, const SimpleTensor &grad);

std::variant<SimpleTensor, Diagnostic>
backward_softmax(const SimpleTensor &output, const SimpleTensor &grad);

std::variant<SimpleTensor, Diagnostic>
backward_sum_input(const SimpleTensor &grad, const SimpleTensor &input);

std::variant<SimpleTensor, Diagnostic>
backward_sum_axis_input(const SimpleTensor &grad, const SimpleTensor &input,
                        std::int64_t axis);

std::variant<SimpleTensor, Diagnostic>
backward_mean_input(const SimpleTensor &grad, const SimpleTensor &input);

std::variant<SimpleTensor, Diagnostic>
backward_mean_axis_input(const SimpleTensor &grad, const SimpleTensor &input,
                         std::int64_t axis);

std::variant<SimpleTensor, Diagnostic>
backward_cross_entropy_logits(const SimpleTensor &grad,
                              const SimpleTensor &logits,
                              const SimpleTensor &target);

std::variant<SimpleTensor, Diagnostic>
backward_cross_entropy_target(const SimpleTensor &target);

std::variant<SimpleTensor, Diagnostic>
backward_rms_norm_input(const SimpleTensor &grad, const SimpleTensor &input,
                        std::int64_t hidden_size);

std::variant<SimpleTensor, Diagnostic> backward_sqrt_input(const SimpleTensor &grad,
                                                           const SimpleTensor &input);

std::variant<SimpleTensor, Diagnostic>
backward_rsqrt_input(const SimpleTensor &grad, const SimpleTensor &input);

std::optional<Diagnostic>
backward_binary(const GraphNode &op, const GraphExecutionResult &execution,
                const SimpleTensor &grad,
                std::map<std::size_t, SimpleTensor> &gradients);

} // namespace cpu_backward_detail
