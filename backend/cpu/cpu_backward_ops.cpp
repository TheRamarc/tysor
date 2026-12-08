#include "cpu_backward_internal.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <utility>
#include <vector>

namespace cpu_backward_detail {

namespace {

bool is_trailing_vector_broadcast(const SimpleTensor &lhs,
                                  const SimpleTensor &rhs) {
  return lhs.shape.size() == 2 && rhs.shape.size() == 1 &&
         lhs.shape[1] == rhs.shape[0];
}

} // namespace

std::variant<SimpleTensor, Diagnostic>
backward_reshape_input(const SimpleTensor &grad, const SimpleTensor &input) {
  if (grad.data.size() != input.data.size()) {
    return backward_error("reshape backward requires matching element counts");
  }
  return SimpleTensor{input.shape, grad.data, grad.dtype};
}

std::variant<SimpleTensor, Diagnostic>
backward_repeat_kv_input(const SimpleTensor &grad, const SimpleTensor &input,
                         std::int64_t repeats) {
  if (repeats <= 0) {
    return backward_error("repeat_kv backward requires repeats > 0");
  }
  if (input.shape.size() < 2 || grad.shape.size() != input.shape.size()) {
    return backward_error("repeat_kv backward expects matching ranks >= 2");
  }
  const std::optional<std::size_t> in_elements = checked_num_elements(input.shape);
  const std::optional<std::size_t> grad_elements = checked_num_elements(grad.shape);
  if (!in_elements || !grad_elements ||
      input.data.size() != *in_elements || grad.data.size() != *grad_elements) {
    return backward_error("repeat_kv backward tensor shape/data mismatch");
  }
  if (input.shape[1] > std::numeric_limits<std::int64_t>::max() / repeats ||
      grad.shape[1] != input.shape[1] * repeats) {
    return backward_error("repeat_kv backward shape mismatch");
  }
  const auto inner = static_cast<std::size_t>(
      std::accumulate(input.shape.begin() + 2, input.shape.end(),
                      std::int64_t{1}, std::multiplies<>()));
  const auto outer = static_cast<std::size_t>(input.shape[0]);
  const auto heads = static_cast<std::size_t>(input.shape[1]);
  SimpleTensor result = zeros_like(input);
  for (std::size_t outer_index = 0; outer_index < outer; ++outer_index) {
    for (std::size_t head = 0; head < heads; ++head) {
      const std::size_t out_base = (outer_index * heads + head) * inner;
      for (std::size_t rep = 0; rep < static_cast<std::size_t>(repeats);
           ++rep) {
        const std::size_t grad_head =
            head * static_cast<std::size_t>(repeats) + rep;
        const std::size_t grad_base =
            (outer_index * static_cast<std::size_t>(grad.shape[1]) +
             grad_head) *
            inner;
        for (std::size_t index = 0; index < inner; ++index) {
          result.data[out_base + index] += grad.data[grad_base + index];
        }
      }
    }
  }
  return result;
}

std::variant<SimpleTensor, Diagnostic>
backward_causal_mask_input(const SimpleTensor &grad) {
  if (grad.shape.size() < 2) {
    return backward_error("causal_mask backward expects rank >= 2");
  }
  const std::optional<std::size_t> grad_elements = checked_num_elements(grad.shape);
  if (!grad_elements || grad.data.size() != *grad_elements) {
    return backward_error("causal_mask backward tensor shape/data mismatch");
  }
  SimpleTensor result = grad;
  const auto q = static_cast<std::size_t>(grad.shape[grad.shape.size() - 2]);
  const auto k = static_cast<std::size_t>(grad.shape.back());
  const std::size_t inner_stride = q * k;
  const std::size_t outer =
      grad.data.size() / std::max<std::size_t>(inner_stride, 1);
  for (std::size_t outer_index = 0; outer_index < outer; ++outer_index) {
    const std::size_t base = outer_index * inner_stride;
    for (std::size_t row = 0; row < q; ++row) {
      for (std::size_t col = row + 1; col < k; ++col) {
        result.data[base + row * k + col] = 0.0F;
      }
    }
  }
  return result;
}

std::variant<SimpleTensor, Diagnostic>
backward_rope_input(const SimpleTensor &grad, std::int64_t head_dim,
                    double theta) {
  if (head_dim <= 0) {
    return backward_error("rope backward requires positive head_dim");
  }
  if (grad.shape.empty() || grad.shape.back() != head_dim) {
    return backward_error("rope backward head_dim mismatch");
  }
  if (head_dim % 2 != 0) {
    return backward_error("rope backward requires even head_dim");
  }
  const std::optional<std::size_t> grad_elements = checked_num_elements(grad.shape);
  if (!grad_elements || grad.data.size() != *grad_elements) {
    return backward_error("rope backward tensor shape/data mismatch");
  }
  const auto half = static_cast<std::size_t>(head_dim / 2);
  const auto seq_len = static_cast<std::size_t>(
      grad.shape.size() >= 2 ? grad.shape[grad.shape.size() - 2] : 1);
  const std::size_t outer =
      grad.data.size() / (seq_len * static_cast<std::size_t>(head_dim));
  SimpleTensor result = zeros_like(grad);
  std::vector<float> inv_freq(half, 0.0F);
  for (std::size_t index = 0; index < half; ++index) {
    inv_freq[index] =
        std::pow(static_cast<float>(theta),
                 -static_cast<float>(index) / static_cast<float>(half));
  }
  for (std::size_t outer_index = 0; outer_index < outer; ++outer_index) {
    const std::size_t outer_base =
        outer_index * seq_len * static_cast<std::size_t>(head_dim);
    for (std::size_t pos = 0; pos < seq_len; ++pos) {
      const std::size_t pos_base =
          outer_base + pos * static_cast<std::size_t>(head_dim);
      for (std::size_t index = 0; index < half; ++index) {
        const float angle = static_cast<float>(pos) * inv_freq[index];
        const float c = std::cos(angle);
        const float s = std::sin(angle);
        const float gy1 = grad.data[pos_base + index];
        const float gy2 = grad.data[pos_base + half + index];
        result.data[pos_base + index] = gy1 * c + gy2 * s;
        result.data[pos_base + half + index] = -gy1 * s + gy2 * c;
      }
    }
  }
  return result;
}

std::variant<SimpleTensor, Diagnostic>
backward_embedding_weight(const SimpleTensor &grad, const SimpleTensor &indices,
                          std::int64_t num_embeddings,
                          std::int64_t embedding_dim) {
  if (num_embeddings <= 0 || embedding_dim <= 0) {
    return backward_error("embedding backward requires positive dimensions");
  }
  const std::vector<std::int64_t> weight_shape{num_embeddings, embedding_dim};
  const std::optional<std::size_t> weight_elements = checked_num_elements(weight_shape);
  if (!weight_elements) {
    return backward_error("embedding backward weight shape overflows element limit");
  }
  const auto u_emb_dim = static_cast<std::size_t>(embedding_dim);
  if (indices.data.size() > std::numeric_limits<std::size_t>::max() / u_emb_dim ||
      grad.data.size() < indices.data.size() * u_emb_dim) {
    return backward_error("embedding backward gradient length mismatch");
  }
  TensorData weight_grad_data;
  weight_grad_data.assign(*weight_elements, 0.0F);
  SimpleTensor weight_grad{
      {num_embeddings, embedding_dim},
      std::move(weight_grad_data),
      grad.dtype};
  for (std::size_t index = 0; index < indices.data.size(); ++index) {
    const float raw_index = indices.data[index];
    if (!std::isfinite(raw_index) || raw_index < 0.0F ||
        raw_index >= static_cast<float>(std::numeric_limits<std::int64_t>::max() / 2)) {
      continue;
    }
    const auto embedding_index = static_cast<std::int64_t>(raw_index);
    if (embedding_index < 0 || embedding_index >= num_embeddings) {
      continue;
    }
    for (std::size_t dim = 0; dim < u_emb_dim; ++dim) {
      weight_grad.data[static_cast<std::size_t>(embedding_index) * u_emb_dim + dim] +=
          grad.data[index * u_emb_dim + dim];
    }
  }
  return weight_grad;
}

std::variant<SimpleTensor, Diagnostic> backward_silu(const SimpleTensor &input,
                                                     const SimpleTensor &grad) {
  if (input.shape != grad.shape) {
    return backward_error("backward_silu shape mismatch");
  }
  SimpleTensor output = input;
  for (std::size_t index = 0; index < output.data.size(); ++index) {
    const float x = input.data[index];
    const float sigmoid = 1.0F / (1.0F + std::exp(-x));
    output.data[index] =
        grad.data[index] * (sigmoid + x * sigmoid * (1.0F - sigmoid));
  }
  return output;
}

std::variant<SimpleTensor, Diagnostic> backward_gelu(const SimpleTensor &input,
                                                     const SimpleTensor &grad) {
  if (input.shape != grad.shape) {
    return backward_error("backward_gelu shape mismatch");
  }
  SimpleTensor output = input;
  for (std::size_t index = 0; index < output.data.size(); ++index) {
    const float x = input.data[index];
    const float inner = 0.7978846F * (x + 0.044715F * x * x * x);
    const float tanh_inner = std::tanh(inner);
    const float sech_sq = 1.0F - tanh_inner * tanh_inner;
    const float inner_grad = 0.7978846F * (1.0F + 3.0F * 0.044715F * x * x);
    output.data[index] = grad.data[index] * (0.5F * (1.0F + tanh_inner) +
                                             0.5F * x * sech_sq * inner_grad);
  }
  return output;
}

std::variant<SimpleTensor, Diagnostic> backward_tanh(const SimpleTensor &input,
                                                     const SimpleTensor &grad) {
  if (input.shape != grad.shape) {
    return backward_error("backward_tanh shape mismatch");
  }
  SimpleTensor output = input;
  for (std::size_t index = 0; index < output.data.size(); ++index) {
    const float y = std::tanh(input.data[index]);
    output.data[index] = grad.data[index] * (1.0F - y * y);
  }
  return output;
}

std::variant<SimpleTensor, Diagnostic>
backward_sigmoid(const SimpleTensor &input, const SimpleTensor &grad) {
  if (input.shape != grad.shape) {
    return backward_error("backward_sigmoid shape mismatch");
  }
  SimpleTensor output = input;
  for (std::size_t index = 0; index < output.data.size(); ++index) {
    const float y = 1.0F / (1.0F + std::exp(-input.data[index]));
    output.data[index] = grad.data[index] * y * (1.0F - y);
  }
  return output;
}

std::variant<SimpleTensor, Diagnostic>
backward_softmax(const SimpleTensor &output, const SimpleTensor &grad) {
  if (output.shape != grad.shape) {
    return backward_error("backward_softmax shape mismatch");
  }
  SimpleTensor result = output;
  for (std::size_t index = 0; index < result.data.size(); ++index) {
    result.data[index] =
        output.data[index] * (1.0F - output.data[index]) * grad.data[index];
  }
  return result;
}

std::variant<SimpleTensor, Diagnostic>
backward_sum_input(const SimpleTensor &grad, const SimpleTensor &input) {
  if (grad.data.size() != 1) {
    return backward_error("backward_sum_input expects a single gradient value");
  }
  return SimpleTensor{input.shape,
                      std::vector<float>(input.data.size(), grad.data[0]),
                      input.dtype};
}

std::variant<SimpleTensor, Diagnostic>
backward_sum_axis_input(const SimpleTensor &grad, const SimpleTensor &input,
                        std::int64_t axis) {
  if (input.shape.size() != 2) {
    return backward_error("backward_sum_axis_input expects rank-2 input");
  }
  const std::optional<std::size_t> in_elements = checked_num_elements(input.shape);
  if (!in_elements || input.data.size() != *in_elements) {
    return backward_error("backward_sum_axis_input tensor shape/data mismatch");
  }
  const auto rows = static_cast<std::size_t>(input.shape[0]);
  const auto cols = static_cast<std::size_t>(input.shape[1]);
  SimpleTensor output = zeros_like(input);
  if (axis == 0) {
    if (grad.data.size() != cols) {
      return backward_error(
          "backward_sum_axis_input axis 0 gradient shape mismatch");
    }
    for (std::size_t row = 0; row < rows; ++row) {
      for (std::size_t col = 0; col < cols; ++col) {
        output.data[row * cols + col] = grad.data[col];
      }
    }
    return output;
  }
  if (axis == 1) {
    if (grad.data.size() != rows) {
      return backward_error(
          "backward_sum_axis_input axis 1 gradient shape mismatch");
    }
    for (std::size_t row = 0; row < rows; ++row) {
      for (std::size_t col = 0; col < cols; ++col) {
        output.data[row * cols + col] = grad.data[row];
      }
    }
    return output;
  }
  return backward_error("backward_sum_axis_input supports axis 0 or 1");
}

std::variant<SimpleTensor, Diagnostic>
backward_mean_input(const SimpleTensor &grad, const SimpleTensor &input) {
  if (grad.data.size() != 1) {
    return backward_error(
        "backward_mean_input expects a single gradient value");
  }
  const float value = grad.data[0] / static_cast<float>(input.data.size());
  return SimpleTensor{input.shape, std::vector<float>(input.data.size(), value),
                      input.dtype};
}

std::variant<SimpleTensor, Diagnostic>
backward_mean_axis_input(const SimpleTensor &grad, const SimpleTensor &input,
                         std::int64_t axis) {
  auto summed = backward_sum_axis_input(grad, input, axis);
  if (const auto *diagnostic = std::get_if<Diagnostic>(&summed)) {
    return *diagnostic;
  }
  SimpleTensor output = std::get<SimpleTensor>(std::move(summed));
  const float divisor =
      static_cast<float>(axis == 0 ? input.shape[0] : input.shape[1]);
  for (auto &value : output.data) {
    value /= divisor;
  }
  return output;
}

std::variant<SimpleTensor, Diagnostic>
backward_cross_entropy_logits(const SimpleTensor &grad,
                              const SimpleTensor &logits,
                              const SimpleTensor &target) {
  if (logits.shape != target.shape) {
    return backward_error("backward_cross_entropy_logits shape mismatch");
  }
  const std::optional<std::size_t> logits_elements = checked_num_elements(logits.shape);
  if (!logits_elements || logits.data.size() != *logits_elements ||
      target.data.size() != logits.data.size()) {
    return backward_error("backward_cross_entropy_logits data length mismatch");
  }
  const std::size_t width =
      logits.shape.empty() ? 1 : static_cast<std::size_t>(logits.shape.back());
  const std::size_t rows = logits.data.size() / width;
  if (grad.data.size() != rows) {
    return backward_error(
        "backward_cross_entropy_logits upstream gradient shape mismatch");
  }
  auto softmax = apply_softmax(logits);
  if (const auto *diagnostic = std::get_if<Diagnostic>(&softmax)) {
    return *diagnostic;
  }
  SimpleTensor result = std::get<SimpleTensor>(std::move(softmax));
  for (std::size_t row = 0; row < rows; ++row) {
    const float upstream = grad.data[row];
    const std::size_t start = row * width;
    for (std::size_t col = 0; col < width; ++col) {
      const std::size_t idx = start + col;
      result.data[idx] = (result.data[idx] - target.data[idx]) * upstream;
    }
  }
  return result;
}

std::variant<SimpleTensor, Diagnostic>
backward_cross_entropy_target(const SimpleTensor &target) {
  return zeros_like(target);
}

std::variant<SimpleTensor, Diagnostic>
backward_rms_norm_input(const SimpleTensor &grad, const SimpleTensor &input,
                        std::int64_t hidden_size) {
  if (input.shape != grad.shape) {
    return backward_error("backward_rms_norm_input shape mismatch");
  }
  if (hidden_size <= 0 || input.shape.empty() ||
      input.shape.back() != hidden_size) {
    return backward_error("backward_rms_norm_input hidden size mismatch");
  }
  const auto width = static_cast<std::size_t>(hidden_size);
  const std::size_t rows = input.data.size() / width;
  SimpleTensor output = zeros_like(input);
  for (std::size_t row = 0; row < rows; ++row) {
    const std::size_t start = row * width;
    float mean_square = 0.0F;
    float dot = 0.0F;
    for (std::size_t index = 0; index < width; ++index) {
      const float x = input.data[start + index];
      mean_square += x * x;
      dot += grad.data[start + index] * x;
    }
    mean_square /= static_cast<float>(width);
    const float inv_rms = 1.0F / std::sqrt(mean_square + 1e-5F);
    const float coeff = (dot * inv_rms * inv_rms) / static_cast<float>(width);
    for (std::size_t index = 0; index < width; ++index) {
      output.data[start + index] =
          inv_rms * (grad.data[start + index] - coeff * input.data[start + index]);
    }
  }
  return output;
}

std::variant<SimpleTensor, Diagnostic>
backward_sqrt_input(const SimpleTensor &grad, const SimpleTensor &input) {
  if (input.shape != grad.shape) {
    return backward_error("backward_sqrt_input shape mismatch");
  }
  SimpleTensor output = zeros_like(input);
  for (std::size_t index = 0; index < output.data.size(); ++index) {
    const float denom = 2.0F * std::sqrt(input.data[index]);
    output.data[index] = denom == 0.0F ? 0.0F : (grad.data[index] / denom);
  }
  return output;
}

std::variant<SimpleTensor, Diagnostic>
backward_rsqrt_input(const SimpleTensor &grad, const SimpleTensor &input) {
  if (input.shape != grad.shape) {
    return backward_error("backward_rsqrt_input shape mismatch");
  }
  SimpleTensor output = zeros_like(input);
  for (std::size_t index = 0; index < output.data.size(); ++index) {
    const float x = input.data[index];
    const float denom = x * std::sqrt(x);
    output.data[index] = denom == 0.0F ? 0.0F : (-0.5F * grad.data[index] / denom);
  }
  return output;
}

namespace {

std::optional<Diagnostic>
accumulate_rhs_maybe_broadcast(std::map<std::size_t, SimpleTensor> &gradients,
                               std::size_t input_id, SimpleTensor rhs_grad,
                               bool rhs_broadcast) {
  if (rhs_broadcast) {
    TYSOR_ASSIGN_OR_RETURN(rhs_grad, reduce_trailing_vector_gradient(rhs_grad));
  }
  return accumulate(gradients, input_id, rhs_grad);
}

} // namespace

std::optional<Diagnostic>
backward_binary(const GraphNode &op, const GraphExecutionResult &execution,
                const SimpleTensor &grad,
                std::map<std::size_t, SimpleTensor> &gradients) {
  auto lhs_found = execution.values.find(op.inputs[0]);
  auto rhs_found = execution.values.find(op.inputs[1]);
  if (lhs_found == execution.values.end() ||
      rhs_found == execution.values.end()) {
    return backward_error("Missing binary runtime value");
  }
  const auto *lhs_tensor = std::get_if<SimpleTensor>(&lhs_found->second);
  const auto *rhs_tensor = std::get_if<SimpleTensor>(&rhs_found->second);
  if (lhs_tensor != nullptr && rhs_tensor != nullptr) {
    const bool rhs_broadcast =
        is_trailing_vector_broadcast(*lhs_tensor, *rhs_tensor);
    switch (op.binaryOp) {
    case FeBinaryOp::Add:
      TYSOR_RETURN_IF_ERROR(accumulate(gradients, op.inputs[0], grad));
      return accumulate_rhs_maybe_broadcast(gradients, op.inputs[1], grad,
                                            rhs_broadcast);
    case FeBinaryOp::Sub:
      TYSOR_RETURN_IF_ERROR(accumulate(gradients, op.inputs[0], grad));
      return accumulate_rhs_maybe_broadcast(gradients, op.inputs[1],
                                            negate(grad), rhs_broadcast);
    case FeBinaryOp::Mul: {
      TYSOR_ASSIGN_OR_RETURN(SimpleTensor lhs_grad,
                             multiply(grad, *rhs_tensor));
      TYSOR_ASSIGN_OR_RETURN(SimpleTensor rhs_grad,
                             multiply(grad, *lhs_tensor));
      TYSOR_RETURN_IF_ERROR(accumulate(gradients, op.inputs[0], lhs_grad));
      return accumulate_rhs_maybe_broadcast(
          gradients, op.inputs[1], std::move(rhs_grad), rhs_broadcast);
    }
    case FeBinaryOp::Div: {
      TYSOR_ASSIGN_OR_RETURN(SimpleTensor lhs_grad, divide(grad, *rhs_tensor));
      TYSOR_ASSIGN_OR_RETURN(SimpleTensor rhs_sq,
                             multiply(*rhs_tensor, *rhs_tensor));
      TYSOR_ASSIGN_OR_RETURN(SimpleTensor numerator,
                             multiply(grad, *lhs_tensor));
      TYSOR_ASSIGN_OR_RETURN(SimpleTensor rhs_grad, divide(numerator, rhs_sq));
      TYSOR_RETURN_IF_ERROR(accumulate(gradients, op.inputs[0], lhs_grad));
      return accumulate(gradients, op.inputs[1], negate(rhs_grad));
    }
    default:
      return backward_error("Unsupported tensor binary op in backward");
    }
  }
  if (lhs_tensor != nullptr) {
    TYSOR_ASSIGN_OR_RETURN(double scalar,
                           require_scalar(execution, op.inputs[1], "binary rhs"));
    if (op.binaryOp == FeBinaryOp::Add || op.binaryOp == FeBinaryOp::Sub) {
      return accumulate(gradients, op.inputs[0], grad);
    }
    if (op.binaryOp == FeBinaryOp::Mul || op.binaryOp == FeBinaryOp::Div) {
      TYSOR_ASSIGN_OR_RETURN(
          SimpleTensor lhs_grad,
          tensor_scalar_binary(op.binaryOp, grad, scalar));
      return accumulate(gradients, op.inputs[0], lhs_grad);
    }
    return backward_error("Unsupported tensor-scalar op in backward");
  }
  if (rhs_tensor != nullptr) {
    TYSOR_ASSIGN_OR_RETURN(double scalar,
                           require_scalar(execution, op.inputs[0], "binary lhs"));
    if (op.binaryOp == FeBinaryOp::Add) {
      return accumulate(gradients, op.inputs[1], grad);
    }
    if (op.binaryOp == FeBinaryOp::Sub) {
      return accumulate(gradients, op.inputs[1], negate(grad));
    }
    if (op.binaryOp == FeBinaryOp::Mul) {
      TYSOR_ASSIGN_OR_RETURN(
          SimpleTensor rhs_grad,
          tensor_scalar_binary(FeBinaryOp::Mul, grad, scalar));
      return accumulate(gradients, op.inputs[1], rhs_grad);
    }
    if (op.binaryOp == FeBinaryOp::Div) {
      TYSOR_ASSIGN_OR_RETURN(SimpleTensor rhs_sq,
                             multiply(*rhs_tensor, *rhs_tensor));
      TYSOR_ASSIGN_OR_RETURN(
          SimpleTensor scaled_grad,
          tensor_scalar_binary(FeBinaryOp::Mul, grad, scalar));
      TYSOR_ASSIGN_OR_RETURN(SimpleTensor rhs_grad, divide(scaled_grad, rhs_sq));
      return accumulate(gradients, op.inputs[1], negate(rhs_grad));
    }
    return backward_error("Unsupported scalar/tensor binary op in backward");
  }
  return std::nullopt;
}

} // namespace cpu_backward_detail
