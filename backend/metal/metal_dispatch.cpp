#include "metal_internal.h"

#include <functional>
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

} // namespace

// Computes matrix multiplication using the Metal bridged dispatch
std::variant<DeviceTensor, Diagnostic>
dispatch_matmul(void *context, const DeviceTensor &lhs,
                const DeviceTensor &rhs) {
  if (lhs.tensor.shape.size() != 2 || rhs.tensor.shape.size() != 2) {
    return metal_error("Metal matmul currently requires rank-2 tensors");
  }
  const auto m = static_cast<std::uint32_t>(lhs.tensor.shape[0]);
  const auto k = static_cast<std::uint32_t>(lhs.tensor.shape[1]);
  const auto rhs_k = static_cast<std::uint32_t>(rhs.tensor.shape[0]);
  const auto n = static_cast<std::uint32_t>(rhs.tensor.shape[1]);

  if (k != rhs_k) {
    return metal_error("Metal matmul inner dimension mismatch");
  }

  TYSOR_ASSIGN_OR_RETURN(
      DeviceTensor out,
      allocate_device_tensor(context, {m, n}, lhs.tensor.dtype));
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
  TYSOR_ASSIGN_OR_RETURN(
      DeviceTensor out,
      allocate_device_tensor(context, input.tensor.shape, input.tensor.dtype));
  if (!tysor_metal_dispatch_unary(
          context, kernel_name, input.buffer.get(), out.buffer.get(),
          static_cast<std::uint32_t>(numElements(input.tensor.shape)))) {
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
  TYSOR_ASSIGN_OR_RETURN(
      DeviceTensor out,
      allocate_device_tensor(context, lhs.tensor.shape, lhs.tensor.dtype));
  TYSOR_ASSIGN_OR_RETURN(std::string kernel, binary_kernel_name(binaryOp, "tt"));
  if (!tysor_metal_dispatch_binary_tt(
          context, kernel.c_str(), lhs.buffer.get(), rhs.buffer.get(),
          out.buffer.get(),
          static_cast<std::uint32_t>(numElements(lhs.tensor.shape)))) {
    return metal_error("Metal tensor/tensor binary dispatch failed: " +
                       last_metal_error());
  }
  return out;
}

std::variant<DeviceTensor, Diagnostic>
dispatch_tensor_scalar_binary(void *context, const DeviceTensor &tensor,
                              double scalar, FeBinaryOp binaryOp,
                              bool scalar_first) {
  TYSOR_ASSIGN_OR_RETURN(
      DeviceTensor out,
      allocate_device_tensor(context, tensor.tensor.shape, tensor.tensor.dtype));
  TYSOR_ASSIGN_OR_RETURN(
      std::string kernel,
      binary_kernel_name(binaryOp, scalar_first ? "st" : "ts"));
  const auto count =
      static_cast<std::uint32_t>(numElements(tensor.tensor.shape));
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
  if (numElements(input.tensor.shape) != numElements(output_shape)) {
    return metal_error("Metal copy requires matching element counts");
  }
  TYSOR_ASSIGN_OR_RETURN(
      DeviceTensor out,
      allocate_device_tensor(context, std::move(output_shape),
                             input.tensor.dtype));
  if (!tysor_metal_dispatch_unary(
          context, "copy_op", input.buffer.get(), out.buffer.get(),
          static_cast<std::uint32_t>(numElements(out.tensor.shape)))) {
    return metal_error("Metal copy dispatch failed: " + last_metal_error());
  }
  return out;
}

std::variant<DeviceTensor, Diagnostic>
dispatch_transpose(void *context, const DeviceTensor &input) {
  if (input.tensor.shape.size() != 2) {
    return metal_error("Metal transpose currently requires rank-2 tensors");
  }
  TYSOR_ASSIGN_OR_RETURN(
      DeviceTensor out,
      allocate_device_tensor(
          context, {input.tensor.shape[1], input.tensor.shape[0]},
          input.tensor.dtype));
  if (!tysor_metal_dispatch_transpose(
          context, "transpose_2d", input.buffer.get(), out.buffer.get(),
          static_cast<std::uint32_t>(input.tensor.shape[0]),
          static_cast<std::uint32_t>(input.tensor.shape[1]))) {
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
    rows = static_cast<std::uint32_t>(input.tensor.shape[0]);
    cols = static_cast<std::uint32_t>(input.tensor.shape[1]);
    axis_value = static_cast<std::int32_t>(*axis);
    if (*axis == 0) {
      output_count = cols;
      output_shape = {input.tensor.shape[1]};
    } else if (*axis == 1) {
      output_count = rows;
      output_shape = {input.tensor.shape[0]};
    } else {
      return metal_error("Metal " + op_name +
                         " axis currently supports axis 0 or 1");
    }
  } else {
    rows = static_cast<std::uint32_t>(numElements(input.tensor.shape));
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
          static_cast<std::uint32_t>(input.tensor.shape[0]),
          static_cast<std::uint32_t>(closure.out_features),
          static_cast<std::uint32_t>(in_features), closure.with_bias)) {
    return metal_error("Metal linear dispatch failed: " + last_metal_error());
  }
  return out;
}

std::variant<DeviceTensor, Diagnostic>
dispatch_embedding(void *context, const EmbeddingClosure &closure,
                   const DeviceTensor &indices) {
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
          out.buffer.get(),
          static_cast<std::uint32_t>(numElements(indices.tensor.shape)),
          static_cast<std::uint32_t>(closure.embedding_dim))) {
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
  const std::int64_t width = input.tensor.shape.back();
  if (width <= 0 ||
      numElements(input.tensor.shape) % static_cast<std::size_t>(width) != 0) {
    return metal_error(
        "Metal softmax requires the last dimension to divide the data length");
  }
  TYSOR_ASSIGN_OR_RETURN(
      DeviceTensor out,
      allocate_device_tensor(context, input.tensor.shape, input.tensor.dtype));
  const auto rows = static_cast<std::uint32_t>(
      numElements(input.tensor.shape) / static_cast<std::size_t>(width));
  if (!tysor_metal_dispatch_softmax(context, "softmax", input.buffer.get(),
                                    out.buffer.get(), rows,
                                    static_cast<std::uint32_t>(width))) {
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
  std::vector<std::int64_t> output_shape = input.tensor.shape;
  output_shape[1] *= repeats;
  TYSOR_ASSIGN_OR_RETURN(
      DeviceTensor out,
      allocate_device_tensor(context, output_shape, input.tensor.dtype));
  const auto inner = static_cast<std::uint32_t>(
      std::accumulate(input.tensor.shape.begin() + 2, input.tensor.shape.end(),
                      std::int64_t{1}, std::multiplies<>()));
  if (!tysor_metal_dispatch_repeat_kv(
          context, "repeat_kv", input.buffer.get(), out.buffer.get(),
          static_cast<std::uint32_t>(input.tensor.shape[0]),
          static_cast<std::uint32_t>(output_shape[1]), inner,
          static_cast<std::uint32_t>(repeats))) {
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
      DeviceTensor out,
      allocate_device_tensor(context, input.tensor.shape, input.tensor.dtype));
  const auto q = static_cast<std::uint32_t>(
      input.tensor.shape[input.tensor.shape.size() - 2]);
  const auto k = static_cast<std::uint32_t>(input.tensor.shape.back());
  const auto outer = static_cast<std::uint32_t>(
      std::accumulate(input.tensor.shape.begin(), input.tensor.shape.end() - 2,
                      std::int64_t{1}, std::multiplies<>()));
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
  if (head_dim % 2 != 0) {
    return metal_error("Metal rope requires an even head_dim");
  }
  if (input.tensor.shape.back() != head_dim) {
    return metal_error("Metal rope head_dim mismatch");
  }
  TYSOR_ASSIGN_OR_RETURN(
      DeviceTensor out,
      allocate_device_tensor(context, input.tensor.shape, input.tensor.dtype));
  const auto seq_len = static_cast<std::uint32_t>(
      input.tensor.shape[input.tensor.shape.size() - 2]);
  const auto outer = static_cast<std::uint32_t>(
      std::accumulate(input.tensor.shape.begin(), input.tensor.shape.end() - 2,
                      std::int64_t{1}, std::multiplies<>()));
  if (!tysor_metal_dispatch_rope_runtime(
          context, "rope", input.buffer.get(), out.buffer.get(), outer,
          seq_len, static_cast<std::uint32_t>(head_dim / 2),
          static_cast<float>(theta))) {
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
  if (hidden_size <= 0) {
    return metal_error("Metal rms_norm hidden size must be positive");
  }
  const auto width = static_cast<std::uint32_t>(hidden_size);
  const auto rows = static_cast<std::uint32_t>(
      numElements(input.tensor.shape) / static_cast<std::size_t>(hidden_size));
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
  const auto rows = static_cast<std::uint32_t>(logits.tensor.shape[0]);
  const auto width = static_cast<std::uint32_t>(logits.tensor.shape[1]);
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
