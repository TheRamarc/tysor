#include "cpu_forward_internal.h"

#include <iostream>
#include <set>
#include <type_traits>
#include <utility>

namespace cpu_forward_detail {

Diagnostic runtime_error(std::string message) {
  return Diagnostic::error(DiagnosticCode::RuntimeError, std::move(message));
}

std::variant<double, Diagnostic> require_number(const RuntimeValue &value) {
  if (const auto *item = std::get_if<std::int64_t>(&value)) {
    return static_cast<double>(*item);
  }
  if (const auto *item = std::get_if<double>(&value)) {
    return *item;
  }
  if (const auto *item = std::get_if<bool>(&value)) {
    return *item ? 1.0 : 0.0;
  }
  return runtime_error("Graph executor expected scalar value");
}

std::variant<std::int64_t, Diagnostic> require_int(const RuntimeValue &value) {
  if (const auto *item = std::get_if<std::int64_t>(&value)) {
    return *item;
  }
  return runtime_error("Graph executor expected integer value");
}

std::variant<bool, Diagnostic> require_bool(const RuntimeValue &value) {
  if (const auto *item = std::get_if<bool>(&value)) {
    return *item;
  }
  return runtime_error("Graph executor expected bool value");
}

std::variant<const SimpleTensor *, Diagnostic>
require_tensor_ref(const RuntimeValue &value) {
  if (const auto *item = std::get_if<SimpleTensor>(&value)) {
    return item;
  }
  return runtime_error("Graph executor expected tensor value");
}

std::variant<RuntimeValue, Diagnostic>
require_value(const RuntimeValueStore &values, std::size_t id,
              std::string label) {
  const RuntimeValue *found = values.get(id);
  if (found == nullptr) {
    return runtime_error("Missing " + std::move(label));
  }
  return *found;
}

std::variant<const RuntimeValue *, Diagnostic>
require_value_ref(const RuntimeValueStore &values, std::size_t id,
                  std::string label) {
  const RuntimeValue *found = values.get(id);
  if (found == nullptr) {
    return runtime_error("Missing " + std::move(label));
  }
  return found;
}

std::variant<const SimpleTensor *, Diagnostic>
require_tensor_input(const RuntimeValueStore &values, std::size_t id,
                     std::string label) {
  TYSOR_ASSIGN_OR_RETURN(const RuntimeValue *val,
                         require_value_ref(values, id, std::move(label)));
  return require_tensor_ref(*val);
}

std::variant<std::int64_t, Diagnostic>
require_int_input(const RuntimeValueStore &values, std::size_t id,
                  std::string label) {
  TYSOR_ASSIGN_OR_RETURN(const RuntimeValue *val,
                         require_value_ref(values, id, std::move(label)));
  return require_int(*val);
}

std::variant<bool, Diagnostic>
require_bool_input(const RuntimeValueStore &values, std::size_t id,
                   std::string label) {
  TYSOR_ASSIGN_OR_RETURN(const RuntimeValue *val,
                         require_value_ref(values, id, std::move(label)));
  return require_bool(*val);
}

std::variant<double, Diagnostic>
require_number_input(const RuntimeValueStore &values, std::size_t id,
                     std::string label) {
  TYSOR_ASSIGN_OR_RETURN(const RuntimeValue *val,
                         require_value_ref(values, id, std::move(label)));
  return require_number(*val);
}

} // namespace cpu_forward_detail

namespace cpu_forward_detail {

std::variant<GraphRuntimeValue, Diagnostic>
to_graph_value(const RuntimeValue &value) {
  if (std::holds_alternative<std::monostate>(value)) {
    return std::monostate{};
  }
  if (const auto *item = std::get_if<std::int64_t>(&value)) {
    return *item;
  }
  if (const auto *item = std::get_if<double>(&value)) {
    return *item;
  }
  if (const auto *item = std::get_if<bool>(&value)) {
    return *item;
  }
  if (const auto *item = std::get_if<std::string>(&value)) {
    return *item;
  }
  if (const auto *item = std::get_if<SimpleTensor>(&value)) {
    return *item;
  }
  if (const auto *item = std::get_if<RuntimeEnum>(&value)) {
    return GraphRuntimeValue{
        GraphRuntimeEnum{item->type_name, item->variant_name, item->ordinal}};
  }
  if (const auto *item = std::get_if<RuntimeStruct>(&value)) {
    GraphRuntimeStruct out;
    out.type_name = item->type_name;
    out.storage = std::make_shared<GraphRuntimeStructStorage>();
    if (item->storage && item->storage->field_order) {
      const auto &order = *item->storage->field_order;
      out.storage->field_order = order;
      for (std::size_t i = 0; i < order.size() && i < item->storage->field_values.size(); ++i) {
        TYSOR_ASSIGN_OR_RETURN(GraphRuntimeValue converted,
                               to_graph_value(item->storage->field_values[i]));
        out.storage->fields[order[i]] = std::move(converted);
      }
    }
    return GraphRuntimeValue{std::move(out)};
  }
  if (const auto *item = std::get_if<RuntimeList>(&value)) {
    GraphRuntimeList out;
    out.storage = std::make_shared<GraphRuntimeListStorage>();
    if (item->storage) {
      out.storage->elements.reserve(item->storage->elements.size());
      for (const auto &elem : item->storage->elements) {
        TYSOR_ASSIGN_OR_RETURN(GraphRuntimeValue converted,
                               to_graph_value(elem));
        out.storage->elements.push_back(std::move(converted));
      }
    }
    return GraphRuntimeValue{std::move(out)};
  }
  return runtime_error(
      "Runtime interpreter cannot materialize callable values");
}

std::variant<RuntimeValue, Diagnostic>
constant_to_runtime_value(const FeValue &value) {
  return std::visit(
      [](const auto &inner) -> std::variant<RuntimeValue, Diagnostic> {
        using T = std::decay_t<decltype(inner)>;
        if constexpr (std::is_same_v<T, std::monostate>) {
          return RuntimeValue{std::monostate{}};
        } else if constexpr (std::is_same_v<T, std::int64_t>) {
          return RuntimeValue{inner};
        } else if constexpr (std::is_same_v<T, double>) {
          return RuntimeValue{inner};
        } else if constexpr (std::is_same_v<T, bool>) {
          return RuntimeValue{inner};
        } else if constexpr (std::is_same_v<T, std::string>) {
          return RuntimeValue{inner};
        } else if constexpr (std::is_same_v<T, FeEnumValue>) {
          return RuntimeValue{
              RuntimeEnum{inner.enumName, inner.variantName, inner.ordinal}};
        } else {
          return runtime_error("Unsupported graph constant");
        }
      },
      value.value);
}

} // namespace cpu_forward_detail

namespace {

using namespace cpu_forward_detail;

struct RuntimeExecutionState {
  explicit RuntimeExecutionState(std::size_t value_count)
      : values(value_count) {}

  RuntimeValueStore values;
  std::map<std::size_t, RuntimeValue> outputs;
};

std::variant<SimpleTensor, Diagnostic>
make_tensor_argument(const GraphValue &value,
                     const GraphExecutorOptions &options,
                     RuntimeTensorWorkspace *workspace) {
  if (value.placement != Placement::Host) {
    return runtime_error(
        "Local executor requires host-resident tensor parameters");
  }
  auto shape = resolve_tensor_argument_shape(value, options,
                                             DiagnosticCode::RuntimeError);
  if (const auto *diagnostic = std::get_if<Diagnostic>(&shape)) {
    return *diagnostic;
  }
  return make_synthetic_tensor(std::get<std::vector<std::int64_t>>(shape),
                               value.type.tensorDtype.value_or("float32"),
                               workspace);
}

bool starts_with(const std::string &value, const std::string &prefix) {
  return value.size() >= prefix.size() &&
         value.compare(0, prefix.size(), prefix) == 0;
}

std::variant<SimpleTensor, Diagnostic>
make_model_parameter_tensor(const GraphValue &value,
                            const GraphParameter &parameter,
                            RuntimeTensorWorkspace *workspace) {
  const std::string dtype = parameter.tensorType.dtype.value_or(
      value.type.tensorDtype.value_or("float32"));
  if (starts_with(parameter.name, "linear_") && parameter.role == "weight") {
    auto in_features = known_graph_dim(parameter.tensorType, 0);
    auto out_features = known_graph_dim(parameter.tensorType, 1);
    if (!in_features || !out_features) {
      return runtime_error("Linear weight parameter '" + parameter.name +
                           "' requires known rank-2 shape");
    }
    return make_linear_weight(*in_features, *out_features, dtype, workspace);
  }
  if (starts_with(parameter.name, "linear_") && parameter.role == "bias") {
    auto out_features = known_graph_dim(parameter.tensorType, 0);
    if (!out_features) {
      return runtime_error("Linear bias parameter '" + parameter.name +
                           "' requires known rank-1 shape");
    }
    return make_linear_bias(*out_features, dtype, workspace);
  }
  if (starts_with(parameter.name, "embedding_") && parameter.role == "weight") {
    auto num_embeddings = known_graph_dim(parameter.tensorType, 0);
    auto embedding_dim = known_graph_dim(parameter.tensorType, 1);
    if (!num_embeddings || !embedding_dim) {
      return runtime_error("Embedding weight parameter '" + parameter.name +
                           "' requires known rank-2 shape");
    }
    return make_embedding_weight(*num_embeddings, *embedding_dim, dtype,
                                 workspace);
  }
  return runtime_error("Unsupported model parameter '" + parameter.name + "'");
}

std::vector<std::size_t> compute_runtime_use_counts(const Graph &plan) {
  std::vector<std::size_t> counts(plan.values.size(), 0);
  for (const auto &step : plan.steps) {
    if (step.kind == GraphStepKind::ExecuteOp && step.opIndex) {
      for (const auto input_id : plan.nodes[*step.opIndex].inputs) {
        if (input_id < counts.size()) {
          ++counts[input_id];
        }
      }
      continue;
    }
    if (step.kind == GraphStepKind::MaterializeOutput &&
        step.valueId < counts.size()) {
      ++counts[step.valueId];
    }
  }
  return counts;
}

void release_value_slot(RuntimeValueStore &values, std::size_t id,
                        RuntimeTensorWorkspace &workspace) {
  RuntimeValue *value = values.get_mut(id);
  if (value == nullptr) {
    return;
  }
  if (auto *tensor = std::get_if<SimpleTensor>(value)) {
    workspace.release(std::move(*tensor));
  }
  values.reset(id);
}

void release_consumed_inputs(RuntimeValueStore &values,
                             const std::vector<std::size_t> &inputs,
                             std::vector<std::size_t> &use_counts,
                             RuntimeTensorWorkspace &workspace,
                             bool collect_intermediate_values) {
  if (collect_intermediate_values) {
    return;
  }
  for (const auto input_id : inputs) {
    if (input_id >= use_counts.size() || use_counts[input_id] == 0) {
      continue;
    }
    --use_counts[input_id];
    if (use_counts[input_id] == 0) {
      release_value_slot(values, input_id, workspace);
    }
  }
}

std::variant<RuntimeExecutionState, Diagnostic> execute_graph_internal(
    const Graph &plan, const GraphExecutorOptions &options,
    const GraphModule *module, const std::vector<RuntimeValue> &arguments,
    std::set<std::string> &active_calls, RuntimeTensorWorkspace &workspace) {
  if (plan.backend != BackendKind::Host) {
    return runtime_error("Execution plan backend is not implemented yet");
  }
  if (active_calls.find(plan.name) != active_calls.end()) {
    return runtime_error(
        "Recursive graph execution is not supported for function '" +
        plan.name + "'");
  }
  active_calls.insert(plan.name);

  RuntimeExecutionState state(plan.values.size());
  std::vector<std::size_t> use_counts = compute_runtime_use_counts(plan);
  std::size_t argument_index = 0;

  for (const auto &step : plan.steps) {
    switch (step.kind) {
    case GraphStepKind::AllocateHostValue: {
      const GraphValue &value = plan.values[step.valueId];
      if (value.placement != Placement::Host) {
        return runtime_error(
            "AllocateHostValue step requires a host-resident value");
      }
      if (value.isParameter) {
        if (argument_index < arguments.size()) {
          state.values.set(value.id, arguments[argument_index++]);
        } else {
          if (value.type.kind != FeTypeKind::Tensor) {
            return runtime_error(
                "Graph executor currently supports tensor parameters only");
          }
          auto tensor = make_tensor_argument(value, options, &workspace);
          if (const auto *diagnostic = std::get_if<Diagnostic>(&tensor)) {
            return *diagnostic;
          }
          state.values.set(value.id, std::get<SimpleTensor>(std::move(tensor)));
        }
      }
      if (value.isModelParameter) {
        if (value.id >= use_counts.size() || use_counts[value.id] == 0) {
          break;
        }
        const GraphParameter *parameter =
            find_graph_parameter_by_value(plan, value.id);
        if (parameter == nullptr) {
          return runtime_error("Model parameter value '" + value.name +
                               "' is missing plan parameter metadata");
        }
        if (options.persistent_parameters != nullptr) {
          auto existing = options.persistent_parameters->find(parameter->name);
          if (existing != options.persistent_parameters->end()) {
            state.values.set(value.id, existing->second);
            break;
          }
          auto tensor =
              make_model_parameter_tensor(value, *parameter, &workspace);
          if (const auto *diagnostic = std::get_if<Diagnostic>(&tensor)) {
            return *diagnostic;
          }
          SimpleTensor materialized = std::get<SimpleTensor>(std::move(tensor));
          options.persistent_parameters->emplace(parameter->name, materialized);
          state.values.set(value.id, std::move(materialized));
        } else {
          auto tensor =
              make_model_parameter_tensor(value, *parameter, &workspace);
          if (const auto *diagnostic = std::get_if<Diagnostic>(&tensor)) {
            return *diagnostic;
          }
          state.values.set(value.id, std::get<SimpleTensor>(std::move(tensor)));
        }
      }
      break;
    }
    case GraphStepKind::AllocateDeviceValue:
      return runtime_error(
          "Local executor does not support device value allocation");
    case GraphStepKind::ExecuteOp: {
      if (!step.opIndex) {
        return runtime_error("ExecuteOp step is missing an op index");
      }
      const GraphNode &op = plan.nodes[*step.opIndex];
      if (op.backend != BackendKind::Host) {
        return runtime_error(
            "Local executor cannot run non-local plan operations");
      }

      std::optional<std::variant<RuntimeValue, Diagnostic>> result;
      if (op.kind == GraphNodeKind::LibraryCall && module != nullptr &&
          !op.opId && !op.resolvedOp) {
        const Graph *callee = find_graph(*module, op.op);
        if (callee != nullptr) {
          std::vector<RuntimeValue> call_args;
          call_args.reserve(op.inputs.size());
          for (const auto input_id : op.inputs) {
            auto input =
                require_value(state.values, input_id, "function call argument");
            if (const auto *diagnostic = std::get_if<Diagnostic>(&input)) {
              return *diagnostic;
            }
            call_args.push_back(std::get<RuntimeValue>(std::move(input)));
          }
          auto call_result = execute_graph_internal(
              *callee, options, module, call_args, active_calls, workspace);
          if (const auto *diagnostic = std::get_if<Diagnostic>(&call_result)) {
            return *diagnostic;
          }
          RuntimeExecutionState child_state =
              std::get<RuntimeExecutionState>(std::move(call_result));
          if (callee->returnType.kind == FeTypeKind::None &&
              callee->outputs.empty()) {
            result = RuntimeValue{std::monostate{}};
          } else if (callee->outputs.size() != 1 ||
                     child_state.outputs.empty()) {
            return runtime_error("Runtime interpreter currently supports a "
                                 "single function-call return value");
          } else {
            result = std::move(child_state.outputs.begin()->second);
          }
        }
      }

      if (!result) {
        switch (op.kind) {
        case GraphNodeKind::Constant:
          result = constant_to_runtime_value(op.constant);
          break;
        case GraphNodeKind::Binary:
          result = execute_binary(op, state.values, workspace);
          break;
        case GraphNodeKind::PrimitiveCall:
          result = execute_primitive(op, state.values, workspace);
          break;
        case GraphNodeKind::LibraryCall:
          result = execute_library_call(op, plan.values[op.output],
                                        state.values, workspace);
          break;
        case GraphNodeKind::LibraryCtor:
          result =
              execute_library_ctor(op, plan.values[op.output], state.values);
          break;
        case GraphNodeKind::Apply:
          result = execute_apply(op, plan, plan.values[op.output], state.values,
                                 options, workspace);
          break;
        }
      }
      if (const auto *diagnostic = std::get_if<Diagnostic>(&*result)) {
        return *diagnostic;
      }
      state.values.set(op.output, std::get<RuntimeValue>(std::move(*result)));
      release_consumed_inputs(state.values, op.inputs, use_counts, workspace,
                              options.collect_intermediate_values);
      break;
    }
    case GraphStepKind::MaterializeOutput: {
      if (options.collect_intermediate_values) {
        auto found =
            require_value(state.values, step.valueId, "graph output value");
        if (std::get_if<Diagnostic>(&found) != nullptr) {
          return runtime_error(
              "Runtime interpreter could not resolve the graph output value");
        }
        state.outputs[step.valueId] = std::get<RuntimeValue>(std::move(found));
      } else {
        RuntimeValue *found = state.values.get_mut(step.valueId);
        if (found == nullptr) {
          return runtime_error(
              "Runtime interpreter could not resolve the graph output value");
        }
        state.outputs[step.valueId] = std::move(*found);
        state.values.reset(step.valueId);
      }
      break;
    }
    case GraphStepKind::UploadToDevice:
    case GraphStepKind::DispatchDeviceOp:
    case GraphStepKind::DownloadToHost:
      return runtime_error(
          "Device execution plan steps are not implemented yet");
    }
  }

  active_calls.erase(plan.name);
  return state;
}

GraphExecutionResultVariant
public_result_from_state(RuntimeExecutionState state,
                         bool collect_intermediate_values) {
  GraphExecutionResult result;
  if (collect_intermediate_values) {
    for (std::size_t id = 0; id < state.values.slots.size(); ++id) {
      if (!state.values.slots[id]) {
        continue;
      }
      auto converted = to_graph_value(*state.values.slots[id]);
      if (std::holds_alternative<Diagnostic>(converted)) {
        continue;
      }
      result.values[id] = std::get<GraphRuntimeValue>(std::move(converted));
    }
  }
  for (auto &item : state.outputs) {
    auto converted = to_graph_value(item.second);
    if (const auto *diagnostic = std::get_if<Diagnostic>(&converted)) {
      return *diagnostic;
    }
    result.outputs[item.first] =
        std::get<GraphRuntimeValue>(std::move(converted));
  }
  return result;
}

} // namespace

GraphExecutionResultVariant execute_graph(const Graph &plan,
                                          const GraphExecutorOptions &options) {
  std::set<std::string> active_calls;
  RuntimeTensorWorkspace local_workspace;
  RuntimeTensorWorkspace &workspace = options.tensor_workspace != nullptr
                                          ? *options.tensor_workspace
                                          : local_workspace;

  Graph optimized_plan;
  const Graph *executionPlan = &plan;
  if (!options.collect_intermediate_values) {
    GraphOptimizationOptions optimization_options;
    optimization_options.preserveIntermediateValues = false;
    optimized_plan = optimizeGraph(plan, optimization_options);
    executionPlan = &optimized_plan;
  }

  auto state = execute_graph_internal(*executionPlan, options, nullptr, {},
                                      active_calls, workspace);
  if (const auto *diagnostic = std::get_if<Diagnostic>(&state)) {
    return *diagnostic;
  }
  return public_result_from_state(
      std::get<RuntimeExecutionState>(std::move(state)),
      options.collect_intermediate_values);
}

GraphExecutionResultVariant
execute_graph_module(const GraphModule &module, const std::string &entry,
                     const GraphExecutorOptions &options) {
  TYSOR_ASSIGN_OR_RETURN(
      const Graph *plan,
      require_entry_graph(module, entry, DiagnosticCode::RuntimeError));
  std::set<std::string> active_calls;
  RuntimeTensorWorkspace local_workspace;
  RuntimeTensorWorkspace &workspace = options.tensor_workspace != nullptr
                                          ? *options.tensor_workspace
                                          : local_workspace;

  GraphModule optimized_module;
  const GraphModule *execution_module = &module;
  const Graph *executionPlan = plan;
  if (!options.collect_intermediate_values) {
    GraphOptimizationOptions optimization_options;
    optimization_options.preserveIntermediateValues = false;
    optimized_module = optimizeGraphModule(module, optimization_options);
    execution_module = &optimized_module;
    executionPlan = find_graph(*execution_module, entry);
    if (executionPlan == nullptr) {
      return runtime_error("Entry function '" + entry +
                           "' not found in optimized graph module");
    }
  }

  auto state = execute_graph_internal(*executionPlan, options, execution_module,
                                      {}, active_calls, workspace);
  if (const auto *diagnostic = std::get_if<Diagnostic>(&state)) {
    return *diagnostic;
  }
  return public_result_from_state(
      std::get<RuntimeExecutionState>(std::move(state)),
      options.collect_intermediate_values);
}

static void print_graph_value_inline(const GraphRuntimeValue &value,
                                     std::ostream &os) {
  if (std::holds_alternative<std::monostate>(value)) {
    os << "None";
  } else if (const auto *item = std::get_if<std::int64_t>(&value)) {
    os << *item;
  } else if (const auto *item = std::get_if<double>(&value)) {
    os << *item;
  } else if (const auto *item = std::get_if<bool>(&value)) {
    os << (*item ? "true" : "false");
  } else if (const auto *item = std::get_if<std::string>(&value)) {
    os << *item;
  } else if (const auto *e = std::get_if<GraphRuntimeEnum>(&value)) {
    os << e->type_name << '.' << e->variant_name;
  } else if (const auto *tensor = std::get_if<SimpleTensor>(&value)) {
    os << "tensor<shape=[";
    for (std::size_t i = 0; i < tensor->shape.size(); ++i) {
      if (i > 0) {
        os << ", ";
      }
      os << tensor->shape[i];
    }
    os << "]>";
  } else if (const auto *s = std::get_if<GraphRuntimeStruct>(&value)) {
    os << s->type_name << '(';
    if (s->storage) {
      for (std::size_t i = 0; i < s->storage->field_order.size(); ++i) {
        if (i > 0) {
          os << ", ";
        }
        const std::string &fname = s->storage->field_order[i];
        os << fname << ": ";
        auto it = s->storage->fields.find(fname);
        if (it != s->storage->fields.end()) {
          print_graph_value_inline(it->second, os);
        } else {
          os << "None";
        }
      }
    }
    os << ')';
  } else if (const auto *lst = std::get_if<GraphRuntimeList>(&value)) {
    os << '[';
    if (lst->storage) {
      for (std::size_t i = 0; i < lst->storage->elements.size(); ++i) {
        if (i > 0) {
          os << ", ";
        }
        print_graph_value_inline(lst->storage->elements[i], os);
      }
    }
    os << ']';
  }
}

void print_graph_runtime_value(const GraphRuntimeValue &value) {
  if (const auto *tensor = std::get_if<SimpleTensor>(&value)) {
    print_tensor(*tensor);
    return;
  }
  std::cout << "\n--- Execution Output ---\n";
  if (std::holds_alternative<std::monostate>(value)) {
    std::cout << "value=None\n";
  } else if (const auto *item = std::get_if<std::int64_t>(&value)) {
    std::cout << "value=" << *item << '\n';
  } else if (const auto *item = std::get_if<double>(&value)) {
    std::cout << "value=" << *item << '\n';
  } else if (const auto *item = std::get_if<bool>(&value)) {
    std::cout << "value=" << (*item ? "true" : "false") << '\n';
  } else if (const auto *item = std::get_if<std::string>(&value)) {
    std::cout << "value=" << *item << '\n';
  } else if (const auto *item = std::get_if<GraphRuntimeEnum>(&value)) {
    std::cout << "value=" << item->type_name << '.' << item->variant_name
              << '\n';
  } else if (const auto *item = std::get_if<GraphRuntimeStruct>(&value)) {
    std::cout << "value=";
    print_graph_value_inline(*item, std::cout);
    std::cout << '\n';
  } else if (const auto *item = std::get_if<GraphRuntimeList>(&value)) {
    std::cout << "value=";
    print_graph_value_inline(*item, std::cout);
    std::cout << '\n';
  }
  std::cout << "------------------------\n";
}
