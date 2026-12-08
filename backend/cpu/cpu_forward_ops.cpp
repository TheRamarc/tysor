#include "cpu_forward_internal.h"

#include <cmath>
#include <iostream>
#include <type_traits>
#include <utility>

namespace cpu_forward_detail {

namespace {

template <typename Function>
std::variant<RuntimeValue, Diagnostic>
unary_tensor_result(const GraphNode &op, const RuntimeValueStore &values,
                    const std::string &label, RuntimeTensorWorkspace &workspace,
                    Function function) {
  TYSOR_ASSIGN_OR_RETURN(const SimpleTensor *input,
                         require_tensor_input(values, op.inputs[0], label));
  auto result = function(*input, &workspace);
  if constexpr (std::is_same_v<decltype(result), SimpleTensor>) {
    return RuntimeValue{std::move(result)};
  } else {
    TYSOR_ASSIGN_OR_RETURN(SimpleTensor tensor, std::move(result));
    return RuntimeValue{std::move(tensor)};
  }
}

void print_runtime_value_inline(const RuntimeValue &val) {
  if (const auto *item = std::get_if<std::int64_t>(&val)) {
    std::cout << *item;
  } else if (const auto *item = std::get_if<double>(&val)) {
    std::cout << *item;
  } else if (const auto *item = std::get_if<bool>(&val)) {
    std::cout << (*item ? "true" : "false");
  } else if (const auto *item = std::get_if<std::string>(&val)) {
    std::cout << *item;
  } else if (const auto *e = std::get_if<RuntimeEnum>(&val)) {
    std::cout << e->type_name << '.' << e->variant_name;
  } else if (std::holds_alternative<std::monostate>(val)) {
    std::cout << "None";
  } else if (const auto *tensor = std::get_if<SimpleTensor>(&val)) {
    std::cout << "tensor<shape=[";
    for (std::size_t i = 0; i < tensor->shape.size(); ++i) {
      if (i > 0) {
        std::cout << ", ";
      }
      std::cout << tensor->shape[i];
    }
    std::cout << "]>";
  } else if (const auto *s = std::get_if<RuntimeStruct>(&val)) {
    std::cout << s->type_name << '(';
    if (s->storage) {
      for (std::size_t i = 0; i < s->storage->field_order.size(); ++i) {
        if (i > 0) {
          std::cout << ", ";
        }
        const std::string &fname = s->storage->field_order[i];
        std::cout << fname << ": ";
        auto it = s->storage->fields.find(fname);
        if (it != s->storage->fields.end()) {
          print_runtime_value_inline(it->second);
        } else {
          std::cout << "None";
        }
      }
    }
    std::cout << ')';
  } else if (const auto *lst = std::get_if<RuntimeList>(&val)) {
    std::cout << '[';
    if (lst->storage) {
      for (std::size_t i = 0; i < lst->storage->elements.size(); ++i) {
        if (i > 0) {
          std::cout << ", ";
        }
        print_runtime_value_inline(lst->storage->elements[i]);
      }
    }
    std::cout << ']';
  } else {
    std::cout << "<value>";
  }
}

} // namespace

std::variant<RuntimeValue, Diagnostic>
execute_primitive(const GraphNode &op, const RuntimeValueStore &values,
                  RuntimeTensorWorkspace &workspace) {
  const std::optional<OpId> opId = resolved_op_id(op);
  if (!opId) {
    return runtime_error("Unsupported primitive graph op '" + op.op + "'");
  }
  switch (*opId) {
  case OpId::Matmul:
  case OpId::MatmulRelu: {
    TYSOR_ASSIGN_OR_RETURN(const SimpleTensor *lhs,
                           require_tensor_input(values, op.inputs[0], "lhs"));
    TYSOR_ASSIGN_OR_RETURN(const SimpleTensor *rhs,
                           require_tensor_input(values, op.inputs[1], "rhs"));
    TYSOR_ASSIGN_OR_RETURN(
        SimpleTensor out,
        *opId == OpId::Matmul ? matmul(*lhs, *rhs, &workspace)
                              : matmul_relu(*lhs, *rhs, &workspace));
    return RuntimeValue{std::move(out)};
  }
  case OpId::Relu: {
    TYSOR_ASSIGN_OR_RETURN(const SimpleTensor *input,
                           require_tensor_input(values, op.inputs[0], "input"));
    return RuntimeValue{apply_relu(*input, &workspace)};
  }
  case OpId::Scale: {
    TYSOR_ASSIGN_OR_RETURN(
        const SimpleTensor *tensor,
        require_tensor_input(values, op.inputs[0], "tensor"));
    TYSOR_ASSIGN_OR_RETURN(double scalar,
                           require_number_input(values, op.inputs[1], "scale"));
    TYSOR_ASSIGN_OR_RETURN(
        SimpleTensor out,
        tensor_scalar_binary(FeBinaryOp::Mul, *tensor, scalar, &workspace));
    return RuntimeValue{std::move(out)};
  }
  case OpId::Print: {
    for (std::size_t index = 0; index < op.inputs.size(); ++index) {
      TYSOR_ASSIGN_OR_RETURN(
          const RuntimeValue *val,
          require_value_ref(values, op.inputs[index], "print target"));
      if (index > 0) {
        std::cout << ' ';
      }
      if (const auto *tensor = std::get_if<SimpleTensor>(val)) {
        print_tensor(*tensor);
      } else {
        print_runtime_value_inline(*val);
      }
    }
    std::cout << '\n';
    return RuntimeValue{std::monostate{}};
  }
  default:
    return runtime_error("Unsupported primitive graph op '" + op.op + "'");
  }
}

std::variant<RuntimeValue, Diagnostic>
execute_binary(const GraphNode &op, const RuntimeValueStore &values,
               RuntimeTensorWorkspace &workspace) {
  TYSOR_ASSIGN_OR_RETURN(const RuntimeValue *lhs_ptr,
                         require_value_ref(values, op.inputs[0], "lhs"));
  TYSOR_ASSIGN_OR_RETURN(const RuntimeValue *rhs_ptr,
                         require_value_ref(values, op.inputs[1], "rhs"));
  const RuntimeValue &lhs = *lhs_ptr;
  const RuntimeValue &rhs = *rhs_ptr;

  if (const auto *lhs_tensor = std::get_if<SimpleTensor>(&lhs)) {
    if (const auto *rhs_tensor = std::get_if<SimpleTensor>(&rhs)) {
      TYSOR_ASSIGN_OR_RETURN(
          SimpleTensor out,
          elementwise_binary(op.binaryOp, *lhs_tensor, *rhs_tensor, &workspace));
      return RuntimeValue{std::move(out)};
    }
    TYSOR_ASSIGN_OR_RETURN(double scalar, require_number(rhs));
    TYSOR_ASSIGN_OR_RETURN(
        SimpleTensor out,
        tensor_scalar_binary(op.binaryOp, *lhs_tensor, scalar, &workspace));
    return RuntimeValue{std::move(out)};
  }

  if (const auto *rhs_tensor = std::get_if<SimpleTensor>(&rhs)) {
    TYSOR_ASSIGN_OR_RETURN(double scalar, require_number(lhs));
    TYSOR_ASSIGN_OR_RETURN(
        SimpleTensor out,
        scalar_tensor_binary(op.binaryOp, scalar, *rhs_tensor, &workspace));
    return RuntimeValue{std::move(out)};
  }

  if (std::holds_alternative<RuntimeEnum>(lhs) &&
      std::holds_alternative<RuntimeEnum>(rhs) &&
      (op.binaryOp == FeBinaryOp::Eq || op.binaryOp == FeBinaryOp::NotEq)) {
    const auto &le = std::get<RuntimeEnum>(lhs);
    const auto &re = std::get<RuntimeEnum>(rhs);
    const bool eq = le.type_name == re.type_name && le.ordinal == re.ordinal;
    return RuntimeValue{op.binaryOp == FeBinaryOp::Eq ? eq : !eq};
  }

  if (std::holds_alternative<std::string>(lhs) &&
      std::holds_alternative<std::string>(rhs)) {
    const auto &l = std::get<std::string>(lhs);
    const auto &r = std::get<std::string>(rhs);
    switch (op.binaryOp) {
    case FeBinaryOp::Add:
      return RuntimeValue{l + r};
    case FeBinaryOp::Eq:
      return RuntimeValue{l == r};
    case FeBinaryOp::NotEq:
      return RuntimeValue{l != r};
    case FeBinaryOp::Lt:
      return RuntimeValue{l < r};
    case FeBinaryOp::Gt:
      return RuntimeValue{l > r};
    case FeBinaryOp::LtEq:
      return RuntimeValue{l <= r};
    case FeBinaryOp::GtEq:
      return RuntimeValue{l >= r};
    default:
      break;
    }
  }

  TYSOR_ASSIGN_OR_RETURN(double lhs_number, require_number(lhs));
  TYSOR_ASSIGN_OR_RETURN(double rhs_number, require_number(rhs));
  switch (op.binaryOp) {
  case FeBinaryOp::Add:
    return RuntimeValue{lhs_number + rhs_number};
  case FeBinaryOp::Sub:
    return RuntimeValue{lhs_number - rhs_number};
  case FeBinaryOp::Mul:
    return RuntimeValue{lhs_number * rhs_number};
  case FeBinaryOp::Div:
    if (rhs_number == 0.0) {
      return runtime_error("Division by zero");
    }
    return RuntimeValue{lhs_number / rhs_number};
  case FeBinaryOp::FloorDiv:
    if (rhs_number == 0.0) {
      return runtime_error("Division by zero");
    }
    return RuntimeValue{std::floor(lhs_number / rhs_number)};
  case FeBinaryOp::Eq:
  case FeBinaryOp::NotEq:
  case FeBinaryOp::Lt:
  case FeBinaryOp::Gt:
  case FeBinaryOp::LtEq:
  case FeBinaryOp::GtEq:
  case FeBinaryOp::And:
  case FeBinaryOp::Or:
  case FeBinaryOp::Not:
    return runtime_error("Unsupported scalar graph binary op");
  }
  return runtime_error("Unsupported scalar graph binary op");
}

std::variant<RuntimeValue, Diagnostic>
execute_library_call(const GraphNode &op, const GraphValue &output,
                     const RuntimeValueStore &values,
                     RuntimeTensorWorkspace &workspace) {
  const std::optional<OpId> opId = resolved_op_id(op);
  if (!opId) {
    return runtime_error("Unsupported library graph call '" + op.op + "'");
  }
  switch (*opId) {
  case OpId::Tensor: {
    TYSOR_ASSIGN_OR_RETURN(
        SimpleTensor out,
        build_tensor_from_plan_constant(op, output, &workspace,
                                        DiagnosticCode::RuntimeError));
    return RuntimeValue{std::move(out)};
  }
  case OpId::Zeros:
  case OpId::Ones:
  case OpId::Randn: {
    std::vector<std::int64_t> shape;
    shape.reserve(op.inputs.size());
    for (const std::size_t input_id : op.inputs) {
      TYSOR_ASSIGN_OR_RETURN(std::int64_t dim,
                             require_int_input(values, input_id, op.op + " dim"));
      if (dim <= 0) {
        return runtime_error(op.op + " dimensions must be positive");
      }
      shape.push_back(dim);
    }
    if (!checked_num_elements(shape)) {
      return runtime_error(op.op + " shape overflows element limit");
    }
    const std::string dtype = output.type.tensorDtype.value_or("float32");
    if (*opId == OpId::Zeros) {
      return RuntimeValue{make_filled_tensor(shape, 0.0F, dtype, &workspace)};
    }
    if (*opId == OpId::Ones) {
      return RuntimeValue{make_filled_tensor(shape, 1.0F, dtype, &workspace)};
    }
    return RuntimeValue{make_randn_tensor(shape, dtype, &workspace)};
  }
  case OpId::RmsNormCall:
  case OpId::RmsNorm: {
    TYSOR_ASSIGN_OR_RETURN(
        const SimpleTensor *input,
        require_tensor_input(values, op.inputs[0], "tensor"));
    TYSOR_ASSIGN_OR_RETURN(
        std::int64_t hidden,
        require_int_input(values, op.inputs[1], "hidden size"));
    TYSOR_ASSIGN_OR_RETURN(SimpleTensor out,
                           apply_rms_norm(*input, hidden, &workspace));
    return RuntimeValue{std::move(out)};
  }
  case OpId::CrossEntropy: {
    TYSOR_ASSIGN_OR_RETURN(
        const SimpleTensor *logits,
        require_tensor_input(values, op.inputs[0], "logits"));
    TYSOR_ASSIGN_OR_RETURN(
        const SimpleTensor *target,
        require_tensor_input(values, op.inputs[1], "target"));
    TYSOR_ASSIGN_OR_RETURN(SimpleTensor out,
                           apply_cross_entropy(*logits, *target, &workspace));
    return RuntimeValue{std::move(out)};
  }
  case OpId::Reshape: {
    std::vector<std::int64_t> shape;
    shape.reserve(op.inputs.size() > 1 ? op.inputs.size() - 1 : 0);
    for (std::size_t index = 1; index < op.inputs.size(); ++index) {
      TYSOR_ASSIGN_OR_RETURN(
          std::int64_t dim,
          require_int_input(values, op.inputs[index], "reshape dim"));
      shape.push_back(dim);
    }
    TYSOR_ASSIGN_OR_RETURN(
        const SimpleTensor *input,
        require_tensor_input(values, op.inputs[0], "reshape input"));
    TYSOR_ASSIGN_OR_RETURN(SimpleTensor out,
                           apply_reshape(*input, shape, &workspace));
    return RuntimeValue{std::move(out)};
  }
  case OpId::Transpose:
    return unary_tensor_result(op, values, "transpose input", workspace,
                               apply_transpose);
  case OpId::Sum:
  case OpId::Mean: {
    TYSOR_ASSIGN_OR_RETURN(
        const SimpleTensor *input,
        require_tensor_input(values, op.inputs[0], op.op + " input"));
    if (op.inputs.size() > 1) {
      TYSOR_ASSIGN_OR_RETURN(
          std::int64_t axis,
          require_int_input(values, op.inputs[1], op.op + " axis"));
      TYSOR_ASSIGN_OR_RETURN(
          SimpleTensor out,
          *opId == OpId::Sum ? apply_sum_axis(*input, axis, &workspace)
                             : apply_mean_axis(*input, axis, &workspace));
      return RuntimeValue{std::move(out)};
    }
    return RuntimeValue{*opId == OpId::Sum ? apply_sum(*input, &workspace)
                                           : apply_mean(*input, &workspace)};
  }
  case OpId::Sqrt:
    return unary_tensor_result(op, values, "sqrt input", workspace, apply_sqrt);
  case OpId::Rsqrt:
    return unary_tensor_result(op, values, "rsqrt input", workspace,
                               apply_rsqrt);
  case OpId::RepeatKv: {
    TYSOR_ASSIGN_OR_RETURN(
        const SimpleTensor *input,
        require_tensor_input(values, op.inputs[0], "repeat_kv input"));
    TYSOR_ASSIGN_OR_RETURN(std::int64_t repeats,
                           require_int_input(values, op.inputs[1], "repeats"));
    TYSOR_ASSIGN_OR_RETURN(SimpleTensor out,
                           apply_repeat_kv(*input, repeats, &workspace));
    return RuntimeValue{std::move(out)};
  }
  case OpId::FlattenHeads:
    return unary_tensor_result(op, values, "flatten_heads input", workspace,
                               apply_flatten_heads);
  case OpId::CausalMask:
    return unary_tensor_result(op, values, "causal_mask input", workspace,
                               apply_causal_mask);
  case OpId::Rope: {
    TYSOR_ASSIGN_OR_RETURN(
        const SimpleTensor *input,
        require_tensor_input(values, op.inputs[0], "rope input"));
    TYSOR_ASSIGN_OR_RETURN(
        std::int64_t head_dim,
        require_int_input(values, op.inputs[1], "rope head_dim"));
    TYSOR_ASSIGN_OR_RETURN(
        double theta,
        require_number_input(values, op.inputs[2], "rope theta"));
    TYSOR_ASSIGN_OR_RETURN(SimpleTensor out,
                           apply_rope(*input, head_dim, theta, &workspace));
    return RuntimeValue{std::move(out)};
  }
  default:
    return runtime_error("Unsupported library graph call '" + op.op + "'");
  }
}

std::variant<RuntimeValue, Diagnostic>
execute_library_ctor(const GraphNode &op, const GraphValue &output,
                     const RuntimeValueStore &values) {
  const std::optional<OpId> opId = resolved_op_id(op);
  if (!opId) {
    return runtime_error("Unsupported library constructor '" + op.op + "'");
  }
  auto read_int = [&](std::size_t id, const std::string &label) {
    return require_int_input(values, id, label);
  };
  auto read_bool = [&](std::size_t id, const std::string &label) {
    return require_bool_input(values, id, label);
  };
  switch (*opId) {
  case OpId::Linear: {
    TYSOR_ASSIGN_OR_RETURN(
        LinearClosure closure,
        ::build_linear_closure(op, output, read_int, read_bool));
    return RuntimeValue{std::move(closure)};
  }
  case OpId::Silu:
  case OpId::Gelu:
  case OpId::Tanh:
  case OpId::Sigmoid:
  case OpId::Softmax:
    return RuntimeValue{ActivationClosure{*opId, 0.0}};
  case OpId::Dropout: {
    TYSOR_ASSIGN_OR_RETURN(
        double probability,
        require_number_input(values, op.inputs[0], "probability"));
    return RuntimeValue{ActivationClosure{OpId::Dropout, probability}};
  }
  case OpId::Embedding: {
    TYSOR_ASSIGN_OR_RETURN(EmbeddingClosure closure,
                           ::build_embedding_closure(op, output, read_int));
    return RuntimeValue{std::move(closure)};
  }
  default:
    return runtime_error("Unsupported library constructor '" + op.op + "'");
  }
}

std::variant<RuntimeValue, Diagnostic>
execute_apply(const GraphNode &op, const Graph &plan, const GraphValue &output,
              const RuntimeValueStore &values,
              const GraphExecutorOptions &options,
              RuntimeTensorWorkspace &workspace) {
  TYSOR_ASSIGN_OR_RETURN(
      const RuntimeValue *callee_ptr,
      require_value_ref(values, op.inputs[0], "apply callee"));
  TYSOR_ASSIGN_OR_RETURN(
      const SimpleTensor *tensor,
      require_tensor_input(values, op.inputs[1], "apply input"));
  const RuntimeValue &callee = *callee_ptr;

  if (const auto *closure = std::get_if<LinearClosure>(&callee)) {
    TYSOR_ASSIGN_OR_RETURN(SimpleTensor out,
                           apply_linear(*closure, *tensor, &workspace));
    return RuntimeValue{std::move(out)};
  }
  if (const auto *closure = std::get_if<EmbeddingClosure>(&callee)) {
    if (closure->num_embeddings <= 0 || closure->embedding_dim <= 0) {
      return runtime_error("Embedding dimensions must be positive");
    }
    const std::vector<std::int64_t> weight_shape{closure->num_embeddings,
                                                 closure->embedding_dim};
    if (!checked_num_elements(weight_shape)) {
      return runtime_error("Embedding weight shape overflows element limit");
    }
    const std::string output_dtype =
        output.type.tensorDtype.value_or(closure->dtype);
    if (options.persistent_parameters != nullptr) {
      const std::string weight_name =
          parameter_name_or_fallback(plan, op.inputs[0], "embedding", "weight");
      auto existing = options.persistent_parameters->find(weight_name);
      if (existing == options.persistent_parameters->end()) {
        SimpleTensor weight = make_embedding_weight(
            closure->num_embeddings, closure->embedding_dim, output_dtype);
        existing = options.persistent_parameters
                       ->emplace(weight_name, std::move(weight))
                       .first;
      }
      TYSOR_ASSIGN_OR_RETURN(
          SimpleTensor out,
          apply_embedding_with_parameters(*tensor, existing->second,
                                          closure->num_embeddings,
                                          closure->embedding_dim, &workspace));
      return RuntimeValue{std::move(out)};
    }
    SimpleTensor weight =
        make_embedding_weight(closure->num_embeddings, closure->embedding_dim,
                              output_dtype, &workspace);
    auto result = apply_embedding_with_parameters(
        *tensor, weight, closure->num_embeddings, closure->embedding_dim,
        &workspace);
    workspace.release(std::move(weight));
    TYSOR_ASSIGN_OR_RETURN(SimpleTensor out, std::move(result));
    return RuntimeValue{std::move(out)};
  }
  if (const auto *closure = std::get_if<ActivationClosure>(&callee)) {
    switch (closure->op) {
    case OpId::Silu:
      return RuntimeValue{apply_silu(*tensor, &workspace)};
    case OpId::Gelu:
      return RuntimeValue{apply_gelu(*tensor, &workspace)};
    case OpId::Tanh:
      return RuntimeValue{apply_tanh(*tensor, &workspace)};
    case OpId::Sigmoid:
      return RuntimeValue{apply_sigmoid(*tensor, &workspace)};
    case OpId::Softmax: {
      TYSOR_ASSIGN_OR_RETURN(SimpleTensor out,
                             apply_softmax(*tensor, &workspace));
      return RuntimeValue{std::move(out)};
    }
    case OpId::Dropout: {
      TYSOR_ASSIGN_OR_RETURN(
          SimpleTensor out,
          apply_dropout(*tensor, closure->probability, &workspace));
      return RuntimeValue{std::move(out)};
    }
    default:
      break;
    }
  }
  return runtime_error("Unsupported graph apply operation");
}

} // namespace cpu_forward_detail
