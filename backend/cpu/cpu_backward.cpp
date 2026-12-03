#include "cpu_backward_internal.h"

#include <algorithm>
#include <iostream>
#include <utility>

namespace cpu_backward_detail {

Diagnostic backward_error(std::string message) {
  return Diagnostic::error(DiagnosticCode::RuntimeBackwardError,
                           std::move(message));
}

SimpleTensor negate(const SimpleTensor &tensor) {
  SimpleTensor output = tensor;
  for (auto &value : output.data) {
    value = -value;
  }
  return output;
}

std::variant<SimpleTensor, Diagnostic> multiply(const SimpleTensor &lhs,
                                                const SimpleTensor &rhs) {
  return elementwise_binary(FeBinaryOp::Mul, lhs, rhs);
}

std::variant<SimpleTensor, Diagnostic> divide(const SimpleTensor &lhs,
                                              const SimpleTensor &rhs) {
  return elementwise_binary(FeBinaryOp::Div, lhs, rhs);
}

std::variant<SimpleTensor, Diagnostic>
reduce_trailing_vector_gradient(const SimpleTensor &grad) {
  if (grad.shape.size() != 2) {
    return backward_error(
        "trailing-vector broadcast backward requires rank-2 gradients");
  }
  const auto rows = static_cast<std::size_t>(grad.shape[0]);
  const auto cols = static_cast<std::size_t>(grad.shape[1]);
  SimpleTensor reduced{{static_cast<std::int64_t>(cols)},
                       std::vector<float>(cols, 0.0F),
                       grad.dtype};
  for (std::size_t row = 0; row < rows; ++row) {
    for (std::size_t col = 0; col < cols; ++col) {
      reduced.data[col] += grad.data[row * cols + col];
    }
  }
  return reduced;
}

namespace {

std::optional<Diagnostic> add_in_place(SimpleTensor &dst,
                                       const SimpleTensor &src) {
  if (dst.shape != src.shape || dst.data.size() != src.data.size()) {
    return backward_error("gradient tensor shape mismatch");
  }
  for (std::size_t index = 0; index < dst.data.size(); ++index) {
    dst.data[index] += src.data[index];
  }
  return std::nullopt;
}

} // namespace

std::optional<Diagnostic>
accumulate(std::map<std::size_t, SimpleTensor> &gradients, std::size_t valueId,
           const SimpleTensor &gradient) {
  auto found = gradients.find(valueId);
  if (found == gradients.end()) {
    gradients.emplace(valueId, gradient);
    return std::nullopt;
  }
  return add_in_place(found->second, gradient);
}

} // namespace cpu_backward_detail

namespace {

using namespace cpu_backward_detail;

std::optional<Diagnostic>
accumulate_parameter(std::map<std::string, SimpleTensor> &param_grads,
                     const std::string &name, const SimpleTensor &grad) {
  auto existing = param_grads.find(name);
  if (existing == param_grads.end()) {
    param_grads.emplace(name, grad);
    return std::nullopt;
  }
  if (existing->second.shape != grad.shape ||
      existing->second.data.size() != grad.data.size()) {
    return backward_error("Parameter gradient shape mismatch for '" + name +
                          "'");
  }
  for (std::size_t index = 0; index < grad.data.size(); ++index) {
    existing->second.data[index] += grad.data[index];
  }
  return std::nullopt;
}

SimpleTensor make_backward_linear_weight(std::int64_t in_features,
                                         std::int64_t out_features,
                                         const std::string &dtype) {
  const std::size_t element_count =
      static_cast<std::size_t>(in_features * out_features);
  std::vector<float> data;
  data.reserve(element_count);
  for (std::size_t index = 0; index < element_count; ++index) {
    data.push_back((static_cast<float>(index % 11) - 5.0F) / 16.0F);
  }
  return SimpleTensor{{in_features, out_features}, std::move(data), dtype};
}

const GraphNode *find_producer(const Graph &plan, std::size_t output_id) {
  auto found =
      std::find_if(plan.nodes.begin(), plan.nodes.end(),
                   [&](const GraphNode &op) { return op.output == output_id; });
  return found == plan.nodes.end() ? nullptr : &*found;
}

std::variant<std::size_t, Diagnostic>
resolve_objective_id(const LoweredModule &lowered, const Graph &plan,
                     const std::string &entry) {
  if (lowered.executionPlan) {
    auto run = std::find_if(
        lowered.executionPlan->runs.begin(), lowered.executionPlan->runs.end(),
        [&](const FeExecutionRun &item) { return item.modelName == entry; });
    if (run != lowered.executionPlan->runs.end() && run->objectiveSymbol) {
      auto named = plan.namedValues.find(*run->objectiveSymbol);
      if (named == plan.namedValues.end()) {
        return backward_error("Could not resolve objective '" +
                              *run->objectiveSymbol + "' in execution plan");
      }
      return named->second;
    }
  }
  if (plan.outputs.empty()) {
    return backward_error("Entry function did not return a value");
  }
  return plan.outputs.front();
}

std::variant<BackwardResult, Diagnostic>
compute_gradients_internal(
    const Graph &plan, const GraphExecutionResult &execution,
    std::size_t objective_id,
    const std::map<std::string, SimpleTensor> *parameters) {
  BackwardResult result;
  std::map<std::size_t, SimpleTensor> &gradients = result.value_grads;
  TYSOR_ASSIGN_OR_RETURN(
      const SimpleTensor *objective,
      require_tensor(execution, objective_id, "objective runtime value"));
  gradients[objective_id] = ones_like(*objective);

  auto exec_int = [&](std::size_t id, const std::string &label) {
    return require_int(execution, id, label);
  };
  auto exec_bool = [&](std::size_t id, const std::string &label) {
    return require_bool(execution, id, label);
  };

  for (auto op_iter = plan.nodes.rbegin(); op_iter != plan.nodes.rend();
       ++op_iter) {
    const GraphNode &op = *op_iter;
    auto gradient = gradients.find(op.output);
    if (gradient == gradients.end()) {
      continue;
    }
    const SimpleTensor grad = gradient->second;

    if (op.kind == GraphNodeKind::Constant ||
        op.kind == GraphNodeKind::LibraryCtor) {
      continue;
    }
    if (op.kind == GraphNodeKind::Binary) {
      TYSOR_RETURN_IF_ERROR(backward_binary(op, execution, grad, gradients));
      continue;
    }
    if (op.kind == GraphNodeKind::Apply) {
      const GraphNode *callee = find_producer(plan, op.inputs[0]);
      if (callee == nullptr) {
        return backward_error(
            "Backward could not resolve apply callee producer");
      }
      const std::optional<OpId> callee_id = resolved_op_id(*callee);
      if (!callee_id) {
        return backward_error("Backward does not support apply constructor '" +
                              callee->op + "' yet");
      }
      TYSOR_ASSIGN_OR_RETURN(const SimpleTensor *input,
                             require_tensor(execution, op.inputs[1], "apply input"));
      std::optional<SimpleTensor> input_grad;
      switch (*callee_id) {
      case OpId::Linear: {
        TYSOR_ASSIGN_OR_RETURN(
            LinearClosure linear,
            build_linear_closure(*callee, plan.values[callee->output], exec_int,
                                 exec_bool, DiagnosticCode::RuntimeBackwardError));
        const std::int64_t in_features =
            linear.in_features.value_or(input->shape[1]);
        const std::string weight_name =
            parameter_name_or_fallback(plan, op.inputs[0], "linear", "weight");
        const SimpleTensor weight =
            (parameters != nullptr && parameters->count(weight_name) > 0)
                ? parameters->at(weight_name)
                : make_backward_linear_weight(in_features, linear.out_features,
                                              linear.dtype);
        TYSOR_ASSIGN_OR_RETURN(SimpleTensor weight_t, transpose_2d(weight));
        TYSOR_ASSIGN_OR_RETURN(SimpleTensor dx, matmul(grad, weight_t));
        input_grad = std::move(dx);
        if (parameters != nullptr) {
          TYSOR_ASSIGN_OR_RETURN(SimpleTensor input_t, transpose_2d(*input));
          TYSOR_ASSIGN_OR_RETURN(SimpleTensor weight_grad,
                                 matmul(input_t, grad));
          TYSOR_RETURN_IF_ERROR(accumulate_parameter(
              result.param_grads, weight_name, weight_grad));
          if (linear.with_bias) {
            const std::string bias_name = parameter_name_or_fallback(
                plan, op.inputs[0], "linear", "bias");
            TYSOR_ASSIGN_OR_RETURN(SimpleTensor bias_grad,
                                   reduce_trailing_vector_gradient(grad));
            TYSOR_RETURN_IF_ERROR(accumulate_parameter(
                result.param_grads, bias_name, bias_grad));
          }
        }
        break;
      }
      case OpId::Embedding: {
        TYSOR_ASSIGN_OR_RETURN(
            std::int64_t num_embeddings,
            require_int(execution, callee->inputs[0], "num_embeddings"));
        TYSOR_ASSIGN_OR_RETURN(
            std::int64_t embedding_dim,
            require_int(execution, callee->inputs[1], "embedding_dim"));
        const std::string weight_name = parameter_name_or_fallback(
            plan, op.inputs[0], "embedding", "weight");
        TYSOR_ASSIGN_OR_RETURN(
            SimpleTensor weight_grad,
            backward_embedding_weight(grad, *input, num_embeddings,
                                      embedding_dim));
        TYSOR_RETURN_IF_ERROR(accumulate_parameter(
            result.param_grads, weight_name, weight_grad));
        break;
      }
      case OpId::Silu: {
        TYSOR_ASSIGN_OR_RETURN(SimpleTensor dx, backward_silu(*input, grad));
        input_grad = std::move(dx);
        break;
      }
      case OpId::Gelu: {
        TYSOR_ASSIGN_OR_RETURN(SimpleTensor dx, backward_gelu(*input, grad));
        input_grad = std::move(dx);
        break;
      }
      case OpId::Tanh: {
        TYSOR_ASSIGN_OR_RETURN(SimpleTensor dx, backward_tanh(*input, grad));
        input_grad = std::move(dx);
        break;
      }
      case OpId::Sigmoid: {
        TYSOR_ASSIGN_OR_RETURN(SimpleTensor dx, backward_sigmoid(*input, grad));
        input_grad = std::move(dx);
        break;
      }
      case OpId::Softmax: {
        TYSOR_ASSIGN_OR_RETURN(
            const SimpleTensor *output,
            require_tensor(execution, op.output, "softmax output"));
        TYSOR_ASSIGN_OR_RETURN(SimpleTensor dx, backward_softmax(*output, grad));
        input_grad = std::move(dx);
        break;
      }
      case OpId::Dropout: {
        TYSOR_ASSIGN_OR_RETURN(
            double probability,
            require_scalar(execution, callee->inputs[0], "dropout probability"));
        TYSOR_ASSIGN_OR_RETURN(
            SimpleTensor dx,
            tensor_scalar_binary(FeBinaryOp::Mul, grad, 1.0 - probability));
        input_grad = std::move(dx);
        break;
      }
      default:
        return backward_error("Backward does not support apply constructor '" +
                              callee->op + "' yet");
      }
      if (input_grad) {
        TYSOR_RETURN_IF_ERROR(
            accumulate(gradients, op.inputs[1], *input_grad));
      }
      continue;
    }

    const std::optional<OpId> op_id = resolved_op_id(op);
    if (!op_id) {
      return backward_error("Unsupported op '" + op.op +
                            "' in C++ backward executor");
    }

    if (op.kind == GraphNodeKind::PrimitiveCall) {
      switch (*op_id) {
      case OpId::Matmul:
      case OpId::MatmulRelu: {
        TYSOR_ASSIGN_OR_RETURN(
            const SimpleTensor *lhs,
            require_tensor(execution, op.inputs[0], "matmul lhs"));
        TYSOR_ASSIGN_OR_RETURN(
            const SimpleTensor *rhs,
            require_tensor(execution, op.inputs[1], "matmul rhs"));
        SimpleTensor upstream = grad;
        if (*op_id == OpId::MatmulRelu) {
          TYSOR_ASSIGN_OR_RETURN(
              const SimpleTensor *output,
              require_tensor(execution, op.output, "matmul_relu output"));
          SimpleTensor mask = zeros_like(*output);
          for (std::size_t index = 0; index < mask.data.size(); ++index) {
            mask.data[index] = output->data[index] > 0.0F ? 1.0F : 0.0F;
          }
          TYSOR_ASSIGN_OR_RETURN(upstream, multiply(grad, mask));
        }
        TYSOR_ASSIGN_OR_RETURN(SimpleTensor rhs_t, transpose_2d(*rhs));
        TYSOR_ASSIGN_OR_RETURN(SimpleTensor lhs_t, transpose_2d(*lhs));
        TYSOR_ASSIGN_OR_RETURN(SimpleTensor lhs_grad, matmul(upstream, rhs_t));
        TYSOR_ASSIGN_OR_RETURN(SimpleTensor rhs_grad, matmul(lhs_t, upstream));
        TYSOR_RETURN_IF_ERROR(accumulate(gradients, op.inputs[0], lhs_grad));
        TYSOR_RETURN_IF_ERROR(accumulate(gradients, op.inputs[1], rhs_grad));
        continue;
      }
      case OpId::Relu: {
        TYSOR_ASSIGN_OR_RETURN(
            const SimpleTensor *output,
            require_tensor(execution, op.output, "relu output"));
        SimpleTensor mask = zeros_like(*output);
        for (std::size_t index = 0; index < mask.data.size(); ++index) {
          mask.data[index] = output->data[index] > 0.0F ? 1.0F : 0.0F;
        }
        TYSOR_ASSIGN_OR_RETURN(SimpleTensor input_grad, multiply(grad, mask));
        TYSOR_RETURN_IF_ERROR(accumulate(gradients, op.inputs[0], input_grad));
        continue;
      }
      case OpId::Scale: {
        TYSOR_ASSIGN_OR_RETURN(double scalar,
                               require_scalar(execution, op.inputs[1], "scale"));
        TYSOR_ASSIGN_OR_RETURN(
            SimpleTensor input_grad,
            tensor_scalar_binary(FeBinaryOp::Mul, grad, scalar));
        TYSOR_RETURN_IF_ERROR(accumulate(gradients, op.inputs[0], input_grad));
        continue;
      }
      default:
        break;
      }
    }

    if (op.kind == GraphNodeKind::LibraryCall) {
      switch (*op_id) {
      case OpId::Tensor:
      case OpId::Zeros:
      case OpId::Ones:
      case OpId::Randn:
        continue;
      case OpId::RmsNorm:
      case OpId::RmsNormCall: {
        TYSOR_ASSIGN_OR_RETURN(
            const SimpleTensor *input,
            require_tensor(execution, op.inputs[0], "rms_norm input"));
        TYSOR_ASSIGN_OR_RETURN(
            std::int64_t hidden_size,
            require_int(execution, op.inputs[1], "rms_norm hidden size"));
        TYSOR_ASSIGN_OR_RETURN(
            SimpleTensor input_grad,
            backward_rms_norm_input(grad, *input, hidden_size));
        TYSOR_RETURN_IF_ERROR(accumulate(gradients, op.inputs[0], input_grad));
        continue;
      }
      case OpId::Sqrt:
      case OpId::Rsqrt: {
        TYSOR_ASSIGN_OR_RETURN(
            const SimpleTensor *input,
            require_tensor(execution, op.inputs[0], op.op + " input"));
        TYSOR_ASSIGN_OR_RETURN(SimpleTensor input_grad,
                               *op_id == OpId::Sqrt
                                   ? backward_sqrt_input(grad, *input)
                                   : backward_rsqrt_input(grad, *input));
        TYSOR_RETURN_IF_ERROR(accumulate(gradients, op.inputs[0], input_grad));
        continue;
      }
      case OpId::CrossEntropy: {
        TYSOR_ASSIGN_OR_RETURN(
            const SimpleTensor *logits,
            require_tensor(execution, op.inputs[0], "cross_entropy logits"));
        TYSOR_ASSIGN_OR_RETURN(
            const SimpleTensor *target,
            require_tensor(execution, op.inputs[1], "cross_entropy target"));
        TYSOR_ASSIGN_OR_RETURN(SimpleTensor logits_grad,
                               backward_cross_entropy_logits(*logits, *target));
        TYSOR_ASSIGN_OR_RETURN(SimpleTensor target_grad,
                               backward_cross_entropy_target(*target));
        TYSOR_RETURN_IF_ERROR(accumulate(gradients, op.inputs[0], logits_grad));
        TYSOR_RETURN_IF_ERROR(accumulate(gradients, op.inputs[1], target_grad));
        continue;
      }
      case OpId::Sum:
      case OpId::Mean: {
        TYSOR_ASSIGN_OR_RETURN(
            const SimpleTensor *input,
            require_tensor(execution, op.inputs[0], op.op + " input"));
        std::variant<SimpleTensor, Diagnostic> input_grad;
        if (op.inputs.size() > 1) {
          TYSOR_ASSIGN_OR_RETURN(
              std::int64_t axis,
              require_int(execution, op.inputs[1], op.op + " axis"));
          input_grad = *op_id == OpId::Sum
                           ? backward_sum_axis_input(grad, *input, axis)
                           : backward_mean_axis_input(grad, *input, axis);
        } else {
          input_grad = *op_id == OpId::Sum ? backward_sum_input(grad, *input)
                                           : backward_mean_input(grad, *input);
        }
        TYSOR_ASSIGN_OR_RETURN(SimpleTensor resolved_grad,
                               std::move(input_grad));
        TYSOR_RETURN_IF_ERROR(
            accumulate(gradients, op.inputs[0], resolved_grad));
        continue;
      }
      case OpId::Transpose: {
        TYSOR_ASSIGN_OR_RETURN(SimpleTensor input_grad, transpose_2d(grad));
        TYSOR_RETURN_IF_ERROR(accumulate(gradients, op.inputs[0], input_grad));
        continue;
      }
      case OpId::Reshape:
      case OpId::FlattenHeads: {
        TYSOR_ASSIGN_OR_RETURN(
            const SimpleTensor *input,
            require_tensor(execution, op.inputs[0], op.op + " input"));
        TYSOR_ASSIGN_OR_RETURN(SimpleTensor input_grad,
                               backward_reshape_input(grad, *input));
        TYSOR_RETURN_IF_ERROR(accumulate(gradients, op.inputs[0], input_grad));
        continue;
      }
      case OpId::RepeatKv: {
        TYSOR_ASSIGN_OR_RETURN(
            const SimpleTensor *input,
            require_tensor(execution, op.inputs[0], "repeat_kv input"));
        TYSOR_ASSIGN_OR_RETURN(std::int64_t repeats,
                               require_int(execution, op.inputs[1], "repeats"));
        TYSOR_ASSIGN_OR_RETURN(
            SimpleTensor input_grad,
            backward_repeat_kv_input(grad, *input, repeats));
        TYSOR_RETURN_IF_ERROR(accumulate(gradients, op.inputs[0], input_grad));
        continue;
      }
      case OpId::CausalMask: {
        TYSOR_ASSIGN_OR_RETURN(SimpleTensor input_grad,
                               backward_causal_mask_input(grad));
        TYSOR_RETURN_IF_ERROR(accumulate(gradients, op.inputs[0], input_grad));
        continue;
      }
      case OpId::Rope: {
        TYSOR_ASSIGN_OR_RETURN(
            std::int64_t head_dim,
            require_int(execution, op.inputs[1], "rope head_dim"));
        TYSOR_ASSIGN_OR_RETURN(
            double theta,
            require_scalar(execution, op.inputs[2], "rope theta"));
        TYSOR_ASSIGN_OR_RETURN(SimpleTensor input_grad,
                               backward_rope_input(grad, head_dim, theta));
        TYSOR_RETURN_IF_ERROR(accumulate(gradients, op.inputs[0], input_grad));
        continue;
      }
      default:
        break;
      }
    }

    return backward_error("Unsupported op '" + op.op +
                          "' in C++ backward executor");
  }
  for (const auto &parameter : plan.parameters) {
    if (!parameter.trainable) {
      continue;
    }
    auto found = gradients.find(parameter.valueId);
    if (found == gradients.end()) {
      continue;
    }
    TYSOR_RETURN_IF_ERROR(
        accumulate_parameter(result.param_grads, parameter.name, found->second));
  }
  return result;
}

void print_named_tensor(const std::string &name, const SimpleTensor &tensor) {
  std::cout << name << ":\n" << format_tensor(tensor) << '\n';
}

} // namespace

std::variant<BackwardResult, Diagnostic>
compute_parameter_gradients(const Graph &plan,
                            const GraphExecutionResult &execution,
                            std::size_t objective_id,
                            const std::map<std::string, SimpleTensor> *parameters) {
  return compute_gradients_internal(plan, execution, objective_id, parameters);
}

std::optional<Diagnostic>
run_backward_graph_module(const LoweredModule &lowered, const GraphModule &module,
                          const std::string &entry,
                          const GraphExecutorOptions &options) {
  if (module.backend != BackendKind::Host) {
    return backward_error(
        "C++ backward currently supports the local backend only");
  }
  const Graph *plan = find_graph(module, entry);
  if (plan == nullptr) {
    return backward_error("Entry function '" + entry +
                          "' not found in graph module");
  }
  auto objective_id = resolve_objective_id(lowered, *plan, plan->name);
  if (const auto *diagnostic = std::get_if<Diagnostic>(&objective_id)) {
    return *diagnostic;
  }
  auto execution = execute_graph_module(module, entry, options);
  if (const auto *diagnostic = std::get_if<Diagnostic>(&execution)) {
    return *diagnostic;
  }
  const GraphExecutionResult &result =
      std::get<GraphExecutionResult>(execution);
  auto backward_result = compute_parameter_gradients(
      *plan, result, std::get<std::size_t>(objective_id), nullptr);
  if (const auto *diagnostic = std::get_if<Diagnostic>(&backward_result)) {
    return *diagnostic;
  }
  const auto &gradients = std::get<BackwardResult>(backward_result).value_grads;

  std::cout << "\n--- Gradient Output ---\n";
  for (const auto &value : plan->values) {
    if ((!value.isParameter && !value.isModelParameter) ||
        value.type.kind != FeTypeKind::Tensor) {
      continue;
    }
    auto gradient = gradients.find(value.id);
    if (gradient != gradients.end()) {
      print_named_tensor(value.name + "_grad", gradient->second);
      continue;
    }
    auto tensor = require_tensor(result, value.id, value.name);
    if (const auto *diagnostic = std::get_if<Diagnostic>(&tensor)) {
      return *diagnostic;
    }
    print_named_tensor(
        value.name + "_grad",
        zeros_like(**std::get_if<const SimpleTensor *>(&tensor)));
  }
  std::cout << "-----------------------\n";
  return std::nullopt;
}
