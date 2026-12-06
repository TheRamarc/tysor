#include "metal_internal.h"

#include <cmath>
#include <functional>
#include <limits>
#include <numeric>
#include <utility>

namespace metal_detail {

#if defined(__APPLE__)

bool is_activation_op(OpId op) {
  return op == OpId::Silu || op == OpId::Gelu || op == OpId::Tanh ||
         op == OpId::Sigmoid || op == OpId::Softmax || op == OpId::Dropout;
}

std::variant<ActivationClosure, Diagnostic>
build_activation_closure(const GraphNode &op,
                         std::map<std::size_t, MetalValue> &values) {
  const std::optional<OpId> op_id = resolved_op_id(op);
  if (!op_id || !is_activation_op(*op_id)) {
    return metal_error(
        "Metal activation constructor expected an activation op");
  }
  ActivationClosure closure{*op_id, 0.0};
  if (*op_id == OpId::Dropout) {
    if (op.inputs.empty()) {
      return metal_error("Metal Dropout constructor expected probability");
    }
    TYSOR_ASSIGN_OR_RETURN(
        double probability,
        require_host_number(values, op.inputs[0], "dropout probability"));
    if (probability < 0.0 || probability >= 1.0) {
      return metal_error("dropout probability must be in [0, 1)");
    }
    closure.probability = probability;
  }
  return closure;
}

namespace {

std::variant<std::string, Diagnostic> binary_kernel_name(FeBinaryOp op,
                                                         const char *suffix) {
  switch (op) {
  case FeBinaryOp::Add:
    return std::string("add_") + suffix;
  case FeBinaryOp::Sub:
    return std::string("sub_") + suffix;
  case FeBinaryOp::Mul:
    return std::string("mul_") + suffix;
  case FeBinaryOp::Div:
    return std::string("div_") + suffix;
  case FeBinaryOp::FloorDiv:
    return std::string("floordiv_") + suffix;
  case FeBinaryOp::Eq:
  case FeBinaryOp::NotEq:
  case FeBinaryOp::Lt:
  case FeBinaryOp::Gt:
  case FeBinaryOp::LtEq:
  case FeBinaryOp::GtEq:
  case FeBinaryOp::And:
  case FeBinaryOp::Or:
  case FeBinaryOp::Not:
    return metal_error("Metal binary executor supports arithmetic ops only");
  }
  return metal_error("Metal binary executor supports arithmetic ops only");
}

std::variant<std::uint32_t, Diagnostic> to_metal_u32(std::int64_t value,
                                                     const char *label) {
  if (value <= 0 || value > std::numeric_limits<std::uint32_t>::max()) {
    return metal_error(std::string("Metal dimension '") + label +
                       "' must be in [1, UINT32_MAX]");
  }
  return static_cast<std::uint32_t>(value);
}

std::variant<std::uint32_t, Diagnostic> checked_metal_count(ShapeView shape,
                                                            const char *label) {
  const std::optional<std::size_t> count = checked_num_elements(shape);
  if (!count || *count > std::numeric_limits<std::uint32_t>::max()) {
    return metal_error(std::string("Metal element count for '") + label +
                       "' is invalid or exceeds uint32 range");
  }
  return static_cast<std::uint32_t>(*count);
}

} // namespace

// Computes matrix multiplication using the Metal bridged dispatch
std::variant<DeviceTensor, Diagnostic>
dispatch_matmul(void *context, const DeviceTensor &lhs,
                const DeviceTensor &rhs) {
  if (lhs.tensor.shape.size() != 2 || rhs.tensor.shape.size() != 2) {
    return metal_error("Metal matmul currently requires rank-2 tensors");
  }
  TYSOR_ASSIGN_OR_RETURN(std::uint32_t m, to_metal_u32(lhs.tensor.shape[0], "matmul m"));
  TYSOR_ASSIGN_OR_RETURN(std::uint32_t k, to_metal_u32(lhs.tensor.shape[1], "matmul lhs k"));
  TYSOR_ASSIGN_OR_RETURN(std::uint32_t rhs_k, to_metal_u32(rhs.tensor.shape[0], "matmul rhs k"));
  TYSOR_ASSIGN_OR_RETURN(std::uint32_t n, to_metal_u32(rhs.tensor.shape[1], "matmul n"));

  if (k != rhs_k) {
    return metal_error("Metal matmul inner dimension mismatch");
  }

  TYSOR_ASSIGN_OR_RETURN(
      DeviceTensor out,
      allocate_device_tensor(context, {lhs.tensor.shape[0], rhs.tensor.shape[1]},
                             lhs.tensor.dtype));
  if (!tysor_metal_dispatch_matmul(context, "matmul", lhs.buffer.get(),
                                   rhs.buffer.get(), out.buffer.get(), m, n,
                                   k)) {
    return metal_error("Metal matmul dispatch failed: " + last_metal_error());
  }
  return out;
}

std::variant<DeviceTensor, Diagnostic>
dispatch_unary(void *context, const DeviceTensor &input,
               const char *kernel_name) {
  TYSOR_ASSIGN_OR_RETURN(std::uint32_t count,
                         checked_metal_count(input.tensor.shape, kernel_name));
  TYSOR_ASSIGN_OR_RETURN(
      DeviceTensor out,
      allocate_device_tensor(context, input.tensor.shape, input.tensor.dtype));
  if (!tysor_metal_dispatch_unary(context, kernel_name, input.buffer.get(),
                                  out.buffer.get(), count)) {
    return metal_error(std::string("Metal unary dispatch failed: ") +
                       last_metal_error());
  }
  return out;
}

std::variant<DeviceTensor, Diagnostic>
dispatch_tensor_tensor_binary(void *context, const DeviceTensor &lhs,
                              const DeviceTensor &rhs, FeBinaryOp binaryOp) {
  if (lhs.tensor.shape != rhs.tensor.shape) {
    return metal_error("Metal binary tensor shape mismatch");
  }
  TYSOR_ASSIGN_OR_RETURN(std::uint32_t count,
                         checked_metal_count(lhs.tensor.shape, "binary"));
  TYSOR_ASSIGN_OR_RETURN(
      DeviceTensor out,
      allocate_device_tensor(context, lhs.tensor.shape, lhs.tensor.dtype));
  TYSOR_ASSIGN_OR_RETURN(std::string kernel, binary_kernel_name(binaryOp, "tt"));
  if (!tysor_metal_dispatch_binary_tt(context, kernel.c_str(), lhs.buffer.get(),
                                      rhs.buffer.get(), out.buffer.get(),
                                      count)) {
    return metal_error("Metal tensor/tensor binary dispatch failed: " +
                       last_metal_error());
  }
  return out;
}

std::variant<DeviceTensor, Diagnostic>
dispatch_tensor_scalar_binary(void *context, const DeviceTensor &tensor,
                              double scalar, FeBinaryOp binaryOp,
                              bool scalar_first) {
  TYSOR_ASSIGN_OR_RETURN(std::uint32_t count,
                         checked_metal_count(tensor.tensor.shape, "scalar binary"));
  TYSOR_ASSIGN_OR_RETURN(
      DeviceTensor out,
      allocate_device_tensor(context, tensor.tensor.shape, tensor.tensor.dtype));
  TYSOR_ASSIGN_OR_RETURN(
      std::string kernel,
      binary_kernel_name(binaryOp, scalar_first ? "st" : "ts"));
  const bool ok =
      scalar_first
          ? tysor_metal_dispatch_binary_st_scalar(
                context, kernel.c_str(), tensor.buffer.get(), out.buffer.get(),
                count, static_cast<float>(scalar))
          : tysor_metal_dispatch_binary_ts_scalar(
                context, kernel.c_str(), tensor.buffer.get(), out.buffer.get(),
                count, static_cast<float>(scalar));
  if (!ok) {
    return metal_error("Metal tensor/scalar binary dispatch failed: " +
                       last_metal_error());
  }
  return out;
}

std::variant<DeviceTensor, Diagnostic>
dispatch_copy(void *context, const DeviceTensor &input,
              std::vector<std::int64_t> output_shape) {
  const std::optional<std::size_t> in_count = checked_num_elements(input.tensor.shape);
  const std::optional<std::size_t> out_count = checked_num_elements(output_shape);
  if (!in_count || !out_count || *in_count != *out_count) {
    return metal_error("Metal copy requires valid shapes with matching element counts");
  }
  TYSOR_ASSIGN_OR_RETURN(std::uint32_t count,
                         checked_metal_count(output_shape, "copy"));
  TYSOR_ASSIGN_OR_RETURN(
      DeviceTensor out,
      allocate_device_tensor(context, std::move(output_shape),
                             input.tensor.dtype));
  if (!tysor_metal_dispatch_unary(context, "copy_op", input.buffer.get(),
                                  out.buffer.get(), count)) {
    return metal_error("Metal copy dispatch failed: " + last_metal_error());
  }
  return out;
}

std::variant<DeviceTensor, Diagnostic>
dispatch_transpose(void *context, const DeviceTensor &input) {
  if (input.tensor.shape.size() != 2) {
    return metal_error("Metal transpose currently requires rank-2 tensors");
  }
  TYSOR_ASSIGN_OR_RETURN(std::uint32_t rows,
                         to_metal_u32(input.tensor.shape[0], "transpose rows"));
  TYSOR_ASSIGN_OR_RETURN(std::uint32_t cols,
                         to_metal_u32(input.tensor.shape[1], "transpose cols"));
  TYSOR_ASSIGN_OR_RETURN(
      DeviceTensor out,
      allocate_device_tensor(
          context, {input.tensor.shape[1], input.tensor.shape[0]},
          input.tensor.dtype));
  if (!tysor_metal_dispatch_transpose(context, "transpose_2d",
                                      input.buffer.get(), out.buffer.get(),
                                      rows, cols)) {
    return metal_error("Metal transpose dispatch failed: " +
                       last_metal_error());
  }
  return out;
}

std::variant<DeviceTensor, Diagnostic>
dispatch_reduction(void *context, const DeviceTensor &input,
                   const std::string &op_name,
                   std::optional<std::int64_t> axis) {
  std::uint32_t rows = 0;
  std::uint32_t cols = 0;
  std::int32_t axis_value = -1;
  std::uint32_t output_count = 1;
  std::vector<std::int64_t> output_shape{1};
  if (axis) {
    if (input.tensor.shape.size() != 2) {
      return metal_error("Metal " + op_name +
                         " axis currently requires rank-2 tensors");
    }
    TYSOR_ASSIGN_OR_RETURN(rows, to_metal_u32(input.tensor.shape[0], "reduction rows"));
    TYSOR_ASSIGN_OR_RETURN(cols, to_metal_u32(input.tensor.shape[1], "reduction cols"));
    if (*axis == 0) {
      axis_value = 0;
      output_count = cols;
      output_shape = {input.tensor.shape[1]};
    } else if (*axis == 1) {
      axis_value = 1;
      output_count = rows;
      output_shape = {input.tensor.shape[0]};
    } else {
      return metal_error("Metal " + op_name +
                         " axis currently supports axis 0 or 1");
    }
  } else {
    TYSOR_ASSIGN_OR_RETURN(rows, checked_metal_count(input.tensor.shape, "reduction"));
    cols = 1;
  }
  TYSOR_ASSIGN_OR_RETURN(
      DeviceTensor out,
      allocate_device_tensor(context, output_shape, input.tensor.dtype));
  if (!tysor_metal_dispatch_reduction(
          context, op_name == "sum" ? "sum_reduce" : "mean_reduce",
          input.buffer.get(), out.buffer.get(), rows, cols, axis_value,
          output_count)) {
    return metal_error("Metal reduction dispatch failed: " +
                       last_metal_error());
  }
  return out;
}

std::variant<DeviceTensor, Diagnostic>
dispatch_linear(void *context, const LinearClosure &closure,
                const DeviceTensor &input) {
  if (input.tensor.shape.size() != 2) {
    return metal_error(
        "Metal linear currently requires rank-2 input tensors");
  }
  const std::int64_t inferred_in = input.tensor.shape[1];
  const std::int64_t in_features = closure.in_features.value_or(inferred_in);
  if (inferred_in != in_features) {
    return metal_error("Metal linear input feature size mismatch");
  }
  TYSOR_ASSIGN_OR_RETURN(std::uint32_t m, to_metal_u32(input.tensor.shape[0], "linear m"));
  TYSOR_ASSIGN_OR_RETURN(std::uint32_t n, to_metal_u32(closure.out_features, "linear out_features"));
  TYSOR_ASSIGN_OR_RETURN(std::uint32_t k, to_metal_u32(in_features, "linear in_features"));
  const std::vector<std::int64_t> weight_shape{in_features, closure.out_features};
  if (!checked_num_elements(weight_shape)) {
    return metal_error("Metal linear weight shape overflows element limit");
  }
  const std::vector<std::int64_t> output_shape{input.tensor.shape[0],
                                               closure.out_features};
  TYSOR_ASSIGN_OR_RETURN(
      DeviceTensor out,
      allocate_device_tensor(context, output_shape, input.tensor.dtype));
  TYSOR_ASSIGN_OR_RETURN(
      DeviceTensor weight_buffer,
      upload_tensor(context, make_linear_weight(in_features,
                                                closure.out_features,
                                                closure.dtype)));

  std::optional<DeviceTensor> bias_buffer;
  if (closure.with_bias) {
    TYSOR_ASSIGN_OR_RETURN(
        DeviceTensor uploaded_bias,
        upload_tensor(context,
                      make_linear_bias(closure.out_features, closure.dtype)));
    bias_buffer = std::move(uploaded_bias);
  }

  if (!tysor_metal_dispatch_linear(
          context, closure.with_bias ? "linear" : "linear_no_bias",
          input.buffer.get(), weight_buffer.buffer.get(),
          bias_buffer ? bias_buffer->buffer.get() : nullptr, out.buffer.get(),
          m, n, k, closure.with_bias)) {
    return metal_error("Metal linear dispatch failed: " + last_metal_error());
  }
  return out;
}

std::variant<DeviceTensor, Diagnostic>
dispatch_embedding(void *context, const EmbeddingClosure &closure,
                   const DeviceTensor &indices) {
  TYSOR_ASSIGN_OR_RETURN(std::uint32_t u_num_embeddings,
                         to_metal_u32(closure.num_embeddings, "num_embeddings"));
  (void)u_num_embeddings;
  TYSOR_ASSIGN_OR_RETURN(std::uint32_t u_embedding_dim,
                         to_metal_u32(closure.embedding_dim, "embedding_dim"));
  const std::vector<std::int64_t> weight_shape{closure.num_embeddings,
                                               closure.embedding_dim};
  if (!checked_num_elements(weight_shape)) {
    return metal_error("Metal embedding weight shape overflows element limit");
  }
  TYSOR_ASSIGN_OR_RETURN(std::uint32_t index_count,
                         checked_metal_count(indices.tensor.shape, "embedding indices"));

  std::vector<float> host_indices(index_count, 0.0F);
  if (!tysor_metal_buffer_read(indices.buffer.get(), host_indices.data(),
                               host_indices.size())) {
    return metal_error("Metal embedding index validation failed: " +
                       last_metal_error());
  }
  for (const float raw_index : host_indices) {
    if (!std::isfinite(raw_index) || raw_index < 0.0F ||
        raw_index >= static_cast<float>(std::numeric_limits<std::int64_t>::max() / 2)) {
      return metal_error("Embedding index out of range");
    }
    const auto embedding_index = static_cast<std::int64_t>(raw_index);
    if (embedding_index < 0 || embedding_index >= closure.num_embeddings) {
      return metal_error("Embedding index out of range");
    }
  }

  std::vector<std::int64_t> output_shape = indices.tensor.shape;
  output_shape.push_back(closure.embedding_dim);
  TYSOR_ASSIGN_OR_RETURN(
      DeviceTensor out,
      allocate_device_tensor(context, output_shape, closure.dtype));
  TYSOR_ASSIGN_OR_RETURN(
      DeviceTensor weight,
      upload_tensor(context, make_embedding_weight(closure.num_embeddings,
                                                   closure.embedding_dim,
                                                   closure.dtype)));

  if (!tysor_metal_dispatch_embedding(
          context, "embedding", indices.buffer.get(), weight.buffer.get(),
          out.buffer.get(), index_count, u_embedding_dim)) {
    return metal_error("Metal embedding dispatch failed: " +
                       last_metal_error());
  }
  return out;
}

std::variant<DeviceTensor, Diagnostic>
dispatch_softmax(void *context, const DeviceTensor &input) {
  if (input.tensor.shape.empty()) {
    return metal_error(
        "Metal softmax requires a tensor with at least one dimension");
  }
  TYSOR_ASSIGN_OR_RETURN(std::uint32_t u_width,
                         to_metal_u32(input.tensor.shape.back(), "softmax width"));
  TYSOR_ASSIGN_OR_RETURN(std::uint32_t total,
                         checked_metal_count(input.tensor.shape, "softmax"));
  if (total % u_width != 0) {
    return metal_error(
        "Metal softmax requires the last dimension to divide the data length");
  }
  TYSOR_ASSIGN_OR_RETURN(
      DeviceTensor out,
      allocate_device_tensor(context, input.tensor.shape, input.tensor.dtype));
  const std::uint32_t rows = total / u_width;
  if (!tysor_metal_dispatch_softmax(context, "softmax", input.buffer.get(),
                                    out.buffer.get(), rows, u_width)) {
    return metal_error("Metal softmax dispatch failed: " + last_metal_error());
  }
  return out;
}

std::variant<DeviceTensor, Diagnostic>
dispatch_repeat_kv(void *context, const DeviceTensor &input,
                   std::int64_t repeats) {
  if (repeats <= 0) {
    return metal_error("Metal repeat_kv repeats must be positive");
  }
  if (input.tensor.shape.size() < 2) {
    return metal_error("Metal repeat_kv expects rank >= 2");
  }
  if (input.tensor.shape[1] <= 0 ||
      repeats > std::numeric_limits<std::int64_t>::max() / input.tensor.shape[1]) {
    return metal_error("Metal repeat_kv output shape overflows element limit");
  }
  std::vector<std::int64_t> output_shape = input.tensor.shape;
  output_shape[1] *= repeats;
  TYSOR_ASSIGN_OR_RETURN(std::uint32_t u_outer,
                         to_metal_u32(input.tensor.shape[0], "repeat_kv outer"));
  TYSOR_ASSIGN_OR_RETURN(std::uint32_t u_out_heads,
                         to_metal_u32(output_shape[1], "repeat_kv heads"));
  TYSOR_ASSIGN_OR_RETURN(std::uint32_t u_repeats,
                         to_metal_u32(repeats, "repeat_kv repeats"));
  std::int64_t inner_val = 1;
  for (std::size_t idx = 2; idx < input.tensor.shape.size(); ++idx) {
    const std::int64_t dim = input.tensor.shape[idx];
    if (dim <= 0 || dim > std::numeric_limits<std::int64_t>::max() / inner_val) {
      return metal_error("Metal repeat_kv inner shape overflows");
    }
    inner_val *= dim;
  }
  TYSOR_ASSIGN_OR_RETURN(std::uint32_t inner, to_metal_u32(inner_val, "repeat_kv inner"));
  TYSOR_ASSIGN_OR_RETURN(
      DeviceTensor out,
      allocate_device_tensor(context, output_shape, input.tensor.dtype));
  if (!tysor_metal_dispatch_repeat_kv(
          context, "repeat_kv", input.buffer.get(), out.buffer.get(),
          u_outer, u_out_heads, inner, u_repeats)) {
    return metal_error("Metal repeat_kv dispatch failed: " +
                       last_metal_error());
  }
  return out;
}

std::variant<DeviceTensor, Diagnostic>
dispatch_causal_mask(void *context, const DeviceTensor &input) {
  if (input.tensor.shape.size() < 2) {
    return metal_error("Metal causal_mask expects rank >= 2");
  }
  TYSOR_ASSIGN_OR_RETURN(
      std::uint32_t q,
      to_metal_u32(input.tensor.shape[input.tensor.shape.size() - 2], "causal_mask q"));
  TYSOR_ASSIGN_OR_RETURN(
      std::uint32_t k,
      to_metal_u32(input.tensor.shape.back(), "causal_mask k"));
  std::int64_t outer_val = 1;
  for (std::size_t idx = 0; idx + 2 < input.tensor.shape.size(); ++idx) {
    const std::int64_t dim = input.tensor.shape[idx];
    if (dim <= 0 || dim > std::numeric_limits<std::int64_t>::max() / outer_val) {
      return metal_error("Metal causal_mask outer shape overflows");
    }
    outer_val *= dim;
  }
  TYSOR_ASSIGN_OR_RETURN(std::uint32_t outer, to_metal_u32(outer_val, "causal_mask outer"));
  TYSOR_ASSIGN_OR_RETURN(
      DeviceTensor out,
      allocate_device_tensor(context, input.tensor.shape, input.tensor.dtype));
  if (!tysor_metal_dispatch_causal_mask(context, "causal_mask",
                                        input.buffer.get(), out.buffer.get(),
                                        outer, q, k)) {
    return metal_error("Metal causal_mask dispatch failed: " +
                       last_metal_error());
  }
  return out;
}

std::variant<DeviceTensor, Diagnostic>
dispatch_rope(void *context, const DeviceTensor &input, std::int64_t head_dim,
              double theta) {
  if (input.tensor.shape.size() < 2) {
    return metal_error("Metal rope expects rank >= 2");
  }
  if (head_dim <= 0) {
    return metal_error("Metal rope requires a positive head_dim");
  }
  if (head_dim % 2 != 0) {
    return metal_error("Metal rope requires an even head_dim");
  }
  if (input.tensor.shape.back() != head_dim) {
    return metal_error("Metal rope head_dim mismatch");
  }
  TYSOR_ASSIGN_OR_RETURN(
      std::uint32_t half_dim,
      to_metal_u32(head_dim / 2, "rope half_dim"));
  TYSOR_ASSIGN_OR_RETURN(
      std::uint32_t seq_len,
      to_metal_u32(input.tensor.shape[input.tensor.shape.size() - 2], "rope seq_len"));
  std::int64_t outer_val = 1;
  for (std::size_t idx = 0; idx + 2 < input.tensor.shape.size(); ++idx) {
    const std::int64_t dim = input.tensor.shape[idx];
    if (dim <= 0 || dim > std::numeric_limits<std::int64_t>::max() / outer_val) {
      return metal_error("Metal rope outer shape overflows");
    }
    outer_val *= dim;
  }
  TYSOR_ASSIGN_OR_RETURN(std::uint32_t outer, to_metal_u32(outer_val, "rope outer"));
  TYSOR_ASSIGN_OR_RETURN(
      DeviceTensor out,
      allocate_device_tensor(context, input.tensor.shape, input.tensor.dtype));
  if (!tysor_metal_dispatch_rope_runtime(
          context, "rope", input.buffer.get(), out.buffer.get(), outer,
          seq_len, half_dim, static_cast<float>(theta))) {
    return metal_error("Metal rope dispatch failed: " + last_metal_error());
  }
  return out;
}

std::variant<DeviceTensor, Diagnostic>
dispatch_rms_norm(void *context, const DeviceTensor &input,
                  std::int64_t hidden_size) {
  if (input.tensor.shape.empty() || input.tensor.shape.back() != hidden_size) {
    return metal_error("Metal rms_norm hidden size mismatch");
  }
  TYSOR_ASSIGN_OR_RETURN(std::uint32_t width,
                         to_metal_u32(hidden_size, "rms_norm hidden_size"));
  TYSOR_ASSIGN_OR_RETURN(std::uint32_t total,
                         checked_metal_count(input.tensor.shape, "rms_norm"));
  const std::uint32_t rows = total / width;
  TYSOR_ASSIGN_OR_RETURN(
      DeviceTensor out,
      allocate_device_tensor(context, input.tensor.shape, input.tensor.dtype));
  if (!tysor_metal_dispatch_rms_norm(context, "rms_norm", input.buffer.get(),
                                     out.buffer.get(), rows, width)) {
    return metal_error("Metal rms_norm dispatch failed: " + last_metal_error());
  }
  return out;
}

std::variant<DeviceTensor, Diagnostic>
dispatch_cross_entropy(void *context, const DeviceTensor &logits,
                       const DeviceTensor &target) {
  if (logits.tensor.shape.size() != 2 || target.tensor.shape.size() != 2) {
    return metal_error("Metal cross_entropy requires rank-2 tensors");
  }
  if (logits.tensor.shape != target.tensor.shape) {
    return metal_error(
        "Metal cross_entropy requires logits and target to have identical shapes");
  }
  TYSOR_ASSIGN_OR_RETURN(std::uint32_t rows,
                         to_metal_u32(logits.tensor.shape[0], "cross_entropy rows"));
  TYSOR_ASSIGN_OR_RETURN(std::uint32_t width,
                         to_metal_u32(logits.tensor.shape[1], "cross_entropy width"));
  TYSOR_ASSIGN_OR_RETURN(
      DeviceTensor out,
      allocate_device_tensor(context, {logits.tensor.shape[0], 1},
                             logits.tensor.dtype));
  if (!tysor_metal_dispatch_cross_entropy(
          context, "cross_entropy", logits.buffer.get(), target.buffer.get(),
          out.buffer.get(), rows, width)) {
    return metal_error("Metal cross_entropy dispatch failed: " +
                       last_metal_error());
  }
  return out;
}

std::variant<DeviceTensor, Diagnostic>
dispatch_activation(void *context, const ActivationClosure &closure,
                    const DeviceTensor &input) {
  switch (closure.op) {
  case OpId::Silu:
    return dispatch_unary(context, input, "silu");
  case OpId::Gelu:
    return dispatch_unary(context, input, "gelu");
  case OpId::Tanh:
    return dispatch_unary(context, input, "tanh_op");
  case OpId::Sigmoid:
    return dispatch_unary(context, input, "sigmoid");
  case OpId::Softmax:
    return dispatch_softmax(context, input);
  case OpId::Dropout:
    if (closure.probability < 0.0 || closure.probability >= 1.0) {
      return metal_error("dropout probability must be in [0, 1)");
    }
    return dispatch_tensor_scalar_binary(context, input,
                                         1.0 - closure.probability,
                                         FeBinaryOp::Mul, false);
  default:
    return metal_error("Unsupported Metal activation '" +
                       std::string(opIdName(closure.op)) + "'");
  }
}

#endif

} // namespace metal_detail
