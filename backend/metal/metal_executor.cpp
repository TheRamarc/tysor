#include "metal_internal.h"

#include "metal_shaders.h"

#include <algorithm>
#include <type_traits>
#include <utility>

namespace metal_detail {

// Helper to construct a unified diagnostic error for Metal backend failures
Diagnostic metal_error(std::string message) {
  return Diagnostic::error(DiagnosticCode::RuntimeExecutionError,
                           std::move(message));
}

#if defined(__APPLE__)

// Retrieves the last error string reported by the Objective-C Metal bridge
std::string last_metal_error() {
  const char *error = tysor_metal_last_error();
  return error == nullptr || std::string(error).empty()
             ? "unknown Metal bridge error"
             : std::string(error);
}

// Allocates a Metal buffer and copies the host tensor data to the device
std::variant<DeviceTensor, Diagnostic> upload_tensor(void *context,
                                                     SimpleTensor tensor) {
  const std::optional<std::size_t> expected = checked_num_elements(tensor.shape);
  if (!expected) {
    return metal_error("Metal upload rejected invalid or overflowing tensor shape");
  }
  if (*expected != tensor.data.size()) {
    return metal_error("Metal upload rejected tensor with mismatched data length");
  }
  void *buffer = tysor_metal_buffer_new_with_data(context, tensor.data.data(),
                                                  tensor.data.size());
  if (buffer == nullptr) {
    return metal_error("Metal upload failed: " + last_metal_error());
  }
  return DeviceTensor{std::move(tensor), MetalBufferPtr(buffer)};
}

// Allocates an empty/zero-initialized Metal buffer for device results
std::variant<DeviceTensor, Diagnostic>
allocate_device_tensor(void *context, std::vector<std::int64_t> shape,
                       std::string dtype) {
  const std::optional<std::size_t> element_count = checked_num_elements(shape);
  if (!element_count) {
    return metal_error("Metal tensor shape is invalid or overflows element limit");
  }
  void *buffer = tysor_metal_buffer_new_zeroed(context, *element_count);
  if (buffer == nullptr) {
    return metal_error("Metal allocation failed: " + last_metal_error());
  }
  return DeviceTensor{
      SimpleTensor{std::move(shape), std::vector<float>{}, std::move(dtype)},
      MetalBufferPtr(buffer)};
}

DeviceTensor *require_device_tensor(std::map<std::size_t, MetalValue> &values,
                                    std::size_t id, const std::string &label) {
  (void)label;
  auto found = values.find(id);
  if (found == values.end()) {
    return nullptr;
  }
  return std::get_if<DeviceTensor>(&found->second);
}

std::variant<const DeviceTensor *, Diagnostic>
require_device_tensor_checked(std::map<std::size_t, MetalValue> &values,
                              std::size_t id, const std::string &label) {
  DeviceTensor *tensor = require_device_tensor(values, id, label);
  if (tensor == nullptr) {
    return metal_error("Metal executor requires device tensor for " + label);
  }
  return tensor;
}

HostValue *require_host_value(std::map<std::size_t, MetalValue> &values,
                              std::size_t id) {
  auto found = values.find(id);
  if (found == values.end()) {
    return nullptr;
  }
  return std::get_if<HostValue>(&found->second);
}

std::variant<double, Diagnostic>
require_host_number(std::map<std::size_t, MetalValue> &values, std::size_t id,
                    const std::string &label) {
  HostValue *host = require_host_value(values, id);
  if (host == nullptr) {
    return metal_error("Missing " + label);
  }
  if (const auto *value = std::get_if<std::int64_t>(&host->value)) {
    return static_cast<double>(*value);
  }
  if (const auto *value = std::get_if<double>(&host->value)) {
    return *value;
  }
  if (const auto *value = std::get_if<bool>(&host->value)) {
    return *value ? 1.0 : 0.0;
  }
  return metal_error("Metal executor expected numeric host value for " +
                     label);
}

std::variant<std::int64_t, Diagnostic>
require_host_int(std::map<std::size_t, MetalValue> &values, std::size_t id,
                 const std::string &label) {
  HostValue *host = require_host_value(values, id);
  if (host == nullptr) {
    return metal_error("Missing " + label);
  }
  if (const auto *value = std::get_if<std::int64_t>(&host->value)) {
    return *value;
  }
  return metal_error("Metal executor expected integer host value for " +
                     label);
}

std::variant<bool, Diagnostic>
require_host_bool(std::map<std::size_t, MetalValue> &values, std::size_t id,
                  const std::string &label) {
  HostValue *host = require_host_value(values, id);
  if (host == nullptr) {
    return metal_error("Missing " + label);
  }
  if (const auto *value = std::get_if<bool>(&host->value)) {
    return *value;
  }
  return metal_error("Metal executor expected bool host value for " + label);
}

#endif

} // namespace metal_detail

namespace {

using namespace metal_detail;

#if defined(__APPLE__)

// Synthesizes a tensor with specific shape and type using CLI shapes or static annotations
std::variant<SimpleTensor, Diagnostic> make_tensor_argument(
    const GraphValue& value,
    const GraphExecutorOptions& options
) {
    auto shape = resolve_tensor_argument_shape(
        value,
        options,
        DiagnosticCode::RuntimeExecutionError
    );
    if (const auto* diagnostic = std::get_if<Diagnostic>(&shape)) {
        return *diagnostic;
    }
    return make_synthetic_tensor(
        std::get<std::vector<std::int64_t>>(shape),
        value.type.tensorDtype.value_or("float32")
    );
}

std::variant<HostValue, Diagnostic> constant_to_host_value(const FeValue& value) {
    return std::visit(
        [](const auto& inner) -> std::variant<HostValue, Diagnostic> {
            using T = std::decay_t<decltype(inner)>;
            if constexpr (std::is_same_v<T, std::int64_t>) {
                return HostValue{MetalHostValue{inner}};
            } else if constexpr (std::is_same_v<T, double>) {
                return HostValue{MetalHostValue{inner}};
            } else if constexpr (std::is_same_v<T, bool>) {
                return HostValue{MetalHostValue{inner}};
            } else {
                return metal_error("Unsupported Metal constant");
            }
        },
        value.value
    );
}

std::variant<GraphRuntimeValue, Diagnostic> host_to_graph_value(const HostValue& host) {
    if (const auto* value = std::get_if<std::int64_t>(&host.value)) {
        return GraphRuntimeValue{*value};
    }
    if (const auto* value = std::get_if<double>(&host.value)) {
        return GraphRuntimeValue{*value};
    }
    if (const auto* value = std::get_if<bool>(&host.value)) {
        return GraphRuntimeValue{*value};
    }
    if (const auto* value = std::get_if<SimpleTensor>(&host.value)) {
        return GraphRuntimeValue{*value};
    }
    return metal_error("Metal runtime cannot materialize callable host values");
}

std::variant<std::vector<std::int64_t>, Diagnostic> infer_reshape_shape(
    const GraphNode& op,
    const DeviceTensor& input,
    std::map<std::size_t, MetalValue>& values
) {
    std::vector<std::int64_t> shape;
    shape.reserve(op.inputs.size() > 1 ? op.inputs.size() - 1 : 0);
    for (std::size_t index = 1; index < op.inputs.size(); ++index) {
        TYSOR_ASSIGN_OR_RETURN(std::int64_t dim, require_host_int(values, op.inputs[index], "reshape dim"));
        shape.push_back(dim);
    }
    const std::optional<std::size_t> expected_new = checked_num_elements(shape);
    const std::optional<std::size_t> expected_old = checked_num_elements(input.tensor.shape);
    if (!expected_new || !expected_old || *expected_new != *expected_old) {
        return metal_error("Metal reshape requires valid shape with matching element counts");
    }
    return shape;
}

std::vector<std::int64_t> infer_flatten_heads_shape(const DeviceTensor& input) {
    if (input.tensor.shape.size() < 3) {
        return input.tensor.shape;
    }
    std::vector<std::int64_t> output_shape(input.tensor.shape.begin(), input.tensor.shape.end() - 2);
    output_shape.push_back(input.tensor.shape[input.tensor.shape.size() - 2] * input.tensor.shape.back());
    return output_shape;
}

bool is_supported_metal_op(const GraphNode& op, const Graph& plan) {
    if (op.kind == GraphNodeKind::Constant || op.kind == GraphNodeKind::Binary) {
        return true;
    }
    const std::optional<OpId> op_id = resolved_op_id(op);
    if (op.kind == GraphNodeKind::PrimitiveCall) {
        return op_id && (*op_id == OpId::Matmul || *op_id == OpId::Relu || *op_id == OpId::Scale);
    }
    if (op.kind == GraphNodeKind::LibraryCtor) {
        return op_id && (*op_id == OpId::Linear || *op_id == OpId::Embedding || is_activation_op(*op_id));
    }
    if (op.kind == GraphNodeKind::LibraryCall) {
        if (!op_id) {
            return false;
        }
        switch (*op_id) {
            case OpId::Sqrt:
            case OpId::Rsqrt:
            case OpId::Reshape:
            case OpId::Transpose:
            case OpId::Sum:
            case OpId::Mean:
            case OpId::RmsNorm:
            case OpId::CrossEntropy:
            case OpId::RepeatKv:
            case OpId::FlattenHeads:
            case OpId::CausalMask:
            case OpId::Rope:
            case OpId::Tensor:
            case OpId::Zeros:
            case OpId::Ones:
            case OpId::Randn:
                return true;
            default:
                return false;
        }
    }
    if (op.kind == GraphNodeKind::Apply && !op.inputs.empty()) {
        auto found = std::find_if(plan.nodes.begin(), plan.nodes.end(), [&](const GraphNode& item) {
            return item.output == op.inputs[0];
        });
        if (found == plan.nodes.end() || found->kind != GraphNodeKind::LibraryCtor) {
            return false;
        }
        const std::optional<OpId> callee_id = resolved_op_id(*found);
        return callee_id && (*callee_id == OpId::Linear || *callee_id == OpId::Embedding || is_activation_op(*callee_id));
    }
    return false;
}

std::variant<DeviceTensor, Diagnostic> dispatch_node(
    void* context,
    const Graph& plan,
    const GraphNode& op,
    std::map<std::size_t, MetalValue>& values
) {
    if (op.kind == GraphNodeKind::Binary) {
        DeviceTensor* lhs = require_device_tensor(values, op.inputs[0], "binary lhs");
        DeviceTensor* rhs = require_device_tensor(values, op.inputs[1], "binary rhs");
        if (lhs != nullptr && rhs != nullptr) {
            return dispatch_tensor_tensor_binary(context, *lhs, *rhs, op.binaryOp);
        }
        if (lhs != nullptr) {
            TYSOR_ASSIGN_OR_RETURN(double scalar, require_host_number(values, op.inputs[1], "binary rhs"));
            return dispatch_tensor_scalar_binary(context, *lhs, scalar, op.binaryOp, false);
        }
        if (rhs != nullptr) {
            TYSOR_ASSIGN_OR_RETURN(double scalar, require_host_number(values, op.inputs[0], "binary lhs"));
            return dispatch_tensor_scalar_binary(context, *rhs, scalar, op.binaryOp, true);
        }
        return metal_error("Metal does not support scalar-scalar binary ops");
    }

    if (op.kind == GraphNodeKind::Apply) {
        HostValue* callee = require_host_value(values, op.inputs[0]);
        if (callee == nullptr) {
            return metal_error("Metal apply requires a host closure");
        }
        TYSOR_ASSIGN_OR_RETURN(const DeviceTensor* input, require_device_tensor_checked(values, op.inputs[1], "apply input"));
        if (const auto* closure = std::get_if<LinearClosure>(&callee->value)) {
            return dispatch_linear(context, *closure, *input);
        }
        if (const auto* embedding = std::get_if<EmbeddingClosure>(&callee->value)) {
            return dispatch_embedding(context, *embedding, *input);
        }
        if (const auto* activation = std::get_if<ActivationClosure>(&callee->value)) {
            return dispatch_activation(context, *activation, *input);
        }
        return metal_error("Metal Apply currently supports linear, embedding, and activation closures only");
    }

    const std::optional<OpId> op_id = resolved_op_id(op);
    if (!op_id) {
        return metal_error("Metal executor does not support planned op '" + op.op + "' yet");
    }

    if (op.kind == GraphNodeKind::PrimitiveCall) {
        switch (*op_id) {
            case OpId::Matmul: {
                TYSOR_ASSIGN_OR_RETURN(const DeviceTensor* lhs, require_device_tensor_checked(values, op.inputs[0], "matmul lhs"));
                TYSOR_ASSIGN_OR_RETURN(const DeviceTensor* rhs, require_device_tensor_checked(values, op.inputs[1], "matmul rhs"));
                return dispatch_matmul(context, *lhs, *rhs);
            }
            case OpId::Relu: {
                TYSOR_ASSIGN_OR_RETURN(const DeviceTensor* input, require_device_tensor_checked(values, op.inputs[0], "relu input"));
                return dispatch_unary(context, *input, "relu");
            }
            case OpId::Scale: {
                TYSOR_ASSIGN_OR_RETURN(const DeviceTensor* input, require_device_tensor_checked(values, op.inputs[0], "scale input"));
                TYSOR_ASSIGN_OR_RETURN(double scalar, require_host_number(values, op.inputs[1], "scale"));
                return dispatch_tensor_scalar_binary(context, *input, scalar, FeBinaryOp::Mul, false);
            }
            default:
                break;
        }
    }

    if (op.kind == GraphNodeKind::LibraryCall) {
        switch (*op_id) {
            case OpId::Sqrt: {
                TYSOR_ASSIGN_OR_RETURN(const DeviceTensor* input, require_device_tensor_checked(values, op.inputs[0], "sqrt input"));
                return dispatch_unary(context, *input, "sqrt_op");
            }
            case OpId::Rsqrt: {
                TYSOR_ASSIGN_OR_RETURN(const DeviceTensor* input, require_device_tensor_checked(values, op.inputs[0], "rsqrt input"));
                return dispatch_unary(context, *input, "rsqrt_op");
            }
            case OpId::Reshape: {
                TYSOR_ASSIGN_OR_RETURN(const DeviceTensor* input, require_device_tensor_checked(values, op.inputs[0], "reshape input"));
                TYSOR_ASSIGN_OR_RETURN(auto shape, infer_reshape_shape(op, *input, values));
                return dispatch_copy(context, *input, std::move(shape));
            }
            case OpId::Transpose: {
                TYSOR_ASSIGN_OR_RETURN(const DeviceTensor* input, require_device_tensor_checked(values, op.inputs[0], "transpose input"));
                return dispatch_transpose(context, *input);
            }
            case OpId::Sum:
            case OpId::Mean: {
                TYSOR_ASSIGN_OR_RETURN(const DeviceTensor* input, require_device_tensor_checked(values, op.inputs[0], op.op + " input"));
                std::optional<std::int64_t> axis;
                if (op.inputs.size() > 1) {
                    TYSOR_ASSIGN_OR_RETURN(std::int64_t axis_value, require_host_int(values, op.inputs[1], op.op + " axis"));
                    axis = axis_value;
                }
                return dispatch_reduction(context, *input, op.op, axis);
            }
            case OpId::RmsNorm: {
                TYSOR_ASSIGN_OR_RETURN(const DeviceTensor* input, require_device_tensor_checked(values, op.inputs[0], "rms_norm input"));
                TYSOR_ASSIGN_OR_RETURN(std::int64_t hidden_size, require_host_int(values, op.inputs[1], "rms_norm hidden size"));
                return dispatch_rms_norm(context, *input, hidden_size);
            }
            case OpId::CrossEntropy: {
                TYSOR_ASSIGN_OR_RETURN(const DeviceTensor* logits, require_device_tensor_checked(values, op.inputs[0], "cross_entropy logits"));
                TYSOR_ASSIGN_OR_RETURN(const DeviceTensor* target, require_device_tensor_checked(values, op.inputs[1], "cross_entropy target"));
                return dispatch_cross_entropy(context, *logits, *target);
            }
            case OpId::RepeatKv: {
                TYSOR_ASSIGN_OR_RETURN(const DeviceTensor* input, require_device_tensor_checked(values, op.inputs[0], "repeat_kv input"));
                TYSOR_ASSIGN_OR_RETURN(std::int64_t repeats, require_host_int(values, op.inputs[1], "repeat_kv repeats"));
                return dispatch_repeat_kv(context, *input, repeats);
            }
            case OpId::FlattenHeads: {
                TYSOR_ASSIGN_OR_RETURN(const DeviceTensor* input, require_device_tensor_checked(values, op.inputs[0], "flatten_heads input"));
                return dispatch_copy(context, *input, infer_flatten_heads_shape(*input));
            }
            case OpId::CausalMask: {
                TYSOR_ASSIGN_OR_RETURN(const DeviceTensor* input, require_device_tensor_checked(values, op.inputs[0], "causal_mask input"));
                return dispatch_causal_mask(context, *input);
            }
            case OpId::Tensor: {
                TYSOR_ASSIGN_OR_RETURN(
                    SimpleTensor host_tensor,
                    build_tensor_from_plan_constant(op, plan.values[op.output], nullptr, DiagnosticCode::RuntimeExecutionError));
                return upload_tensor(context, std::move(host_tensor));
            }
            case OpId::Zeros:
            case OpId::Ones:
            case OpId::Randn: {
                std::vector<std::int64_t> shape;
                shape.reserve(op.inputs.size());
                for (const std::size_t input_id : op.inputs) {
                    TYSOR_ASSIGN_OR_RETURN(std::int64_t dim, require_host_int(values, input_id, op.op + " dim"));
                    if (dim <= 0) {
                        return metal_error(op.op + " dimensions must be positive");
                    }
                    shape.push_back(dim);
                }
                if (!checked_num_elements(shape)) {
                    return metal_error(op.op + " shape overflows element limit");
                }
                const std::string dtype = plan.values[op.output].type.tensorDtype.value_or("float32");
                SimpleTensor host_tensor = *op_id == OpId::Zeros
                    ? make_filled_tensor(shape, 0.0F, dtype)
                    : (*op_id == OpId::Ones ? make_filled_tensor(shape, 1.0F, dtype)
                                            : make_randn_tensor(shape, dtype));
                return upload_tensor(context, std::move(host_tensor));
            }
            case OpId::Rope: {
                TYSOR_ASSIGN_OR_RETURN(const DeviceTensor* input, require_device_tensor_checked(values, op.inputs[0], "rope input"));
                TYSOR_ASSIGN_OR_RETURN(std::int64_t head_dim, require_host_int(values, op.inputs[1], "rope head_dim"));
                TYSOR_ASSIGN_OR_RETURN(double theta, require_host_number(values, op.inputs[2], "rope theta"));
                return dispatch_rope(context, *input, head_dim, theta);
            }
            default:
                break;
        }
    }

    return metal_error("Metal executor does not support planned op '" + op.op + "' yet");
}

// Central interpreter loop for the scheduled graph using the Metal backend
std::variant<GraphExecutionResult, Diagnostic> execute_graph_native(
    const Graph& plan,
    const GraphExecutorOptions& options
) {
    if (plan.backend != BackendKind::Metal) {
        return metal_error("Metal executor received a non-Metal graph");
    }
    for (std::size_t index = 0; index < plan.nodes.size(); ++index) {
        if (!is_supported_metal_op(plan.nodes[index], plan)) {
            return metal_error(
                "Metal executor does not support planned op #" + std::to_string(index) +
                " '" + plan.nodes[index].op + "' yet"
            );
        }
    }

    std::unique_ptr<void, decltype(&tysor_metal_context_free)> context(
        tysor_metal_context_new(metal_source()),
        tysor_metal_context_free
    );
    if (!context) {
        return metal_error("Metal context creation failed: " + last_metal_error());
    }

    std::map<std::size_t, MetalValue> values;
    std::map<std::size_t, GraphRuntimeValue> outputs;

    auto host_int = [&](std::size_t id, const std::string& label) {
        return require_host_int(values, id, label);
    };
    auto host_bool = [&](std::size_t id, const std::string& label) {
        return require_host_bool(values, id, label);
    };

    for (const auto& step : plan.steps) {
        switch (step.kind) {
            case GraphStepKind::AllocateHostValue: {
                const GraphValue& value = plan.values[step.valueId];
                if (value.isParameter) {
                    if (value.type.kind != FeTypeKind::Tensor) {
                        return metal_error("Metal executor currently supports tensor parameters only");
                    }
                    TYSOR_ASSIGN_OR_RETURN(SimpleTensor tensor, make_tensor_argument(value, options));
                    values[value.id] = HostValue{std::move(tensor)};
                }
                break;
            }
            case GraphStepKind::UploadToDevice: {
                auto found = values.find(step.valueId);
                if (found == values.end()) {
                    return metal_error("Metal upload step references an uninitialized host value");
                }
                auto* host = std::get_if<HostValue>(&found->second);
                if (host == nullptr) {
                    break;
                }
                auto* tensor = std::get_if<SimpleTensor>(&host->value);
                if (tensor == nullptr) {
                    return metal_error("Metal upload currently supports tensor values only");
                }
                TYSOR_ASSIGN_OR_RETURN(DeviceTensor uploaded, upload_tensor(context.get(), *tensor));
                values[step.valueId] = std::move(uploaded);
                break;
            }
            case GraphStepKind::AllocateDeviceValue:
                break;
            case GraphStepKind::DispatchDeviceOp: {
                if (!step.opIndex) {
                    return metal_error("Metal dispatch step is missing an op index");
                }
                const GraphNode& op = plan.nodes[*step.opIndex];
                if (op.kind == GraphNodeKind::Constant) {
                    TYSOR_ASSIGN_OR_RETURN(HostValue host, constant_to_host_value(op.constant));
                    values[op.output] = std::move(host);
                    break;
                }
                if (op.kind == GraphNodeKind::LibraryCtor) {
                    const std::optional<OpId> op_id = resolved_op_id(op);
                    if (op_id == OpId::Linear) {
                        TYSOR_ASSIGN_OR_RETURN(
                            LinearClosure closure,
                            build_linear_closure(op, plan.values[op.output], host_int, host_bool, DiagnosticCode::RuntimeExecutionError));
                        values[op.output] = HostValue{MetalHostValue{std::move(closure)}};
                        break;
                    }
                    if (op_id == OpId::Embedding) {
                        TYSOR_ASSIGN_OR_RETURN(
                            EmbeddingClosure closure,
                            build_embedding_closure(op, plan.values[op.output], host_int, DiagnosticCode::RuntimeExecutionError));
                        values[op.output] = HostValue{MetalHostValue{std::move(closure)}};
                        break;
                    }
                    if (op_id && is_activation_op(*op_id)) {
                        TYSOR_ASSIGN_OR_RETURN(ActivationClosure closure, build_activation_closure(op, values));
                        values[op.output] = HostValue{MetalHostValue{std::move(closure)}};
                        break;
                    }
                }
                TYSOR_ASSIGN_OR_RETURN(DeviceTensor result, dispatch_node(context.get(), plan, op, values));
                values[op.output] = std::move(result);
                break;
            }
            case GraphStepKind::DownloadToHost: {
                DeviceTensor* device = require_device_tensor(values, step.valueId, "download value");
                if (device == nullptr) {
                    return metal_error("Metal download requires a device tensor value");
                }
                SimpleTensor host = device->tensor;
                const std::optional<std::size_t> expected = checked_num_elements(host.shape);
                if (!expected) {
                    return metal_error("Metal download encountered invalid or overflowing tensor shape");
                }
                host.data.assign(*expected, 0.0F);
                if (!tysor_metal_buffer_read(device->buffer.get(), host.data.data(), host.data.size())) {
                    return metal_error("Metal readback failed: " + last_metal_error());
                }
                values[step.valueId] = HostValue{std::move(host)};
                break;
            }
            case GraphStepKind::MaterializeOutput: {
                auto found = values.find(step.valueId);
                if (found == values.end()) {
                    return metal_error("Metal output step references an uninitialized value");
                }
                auto* host = std::get_if<HostValue>(&found->second);
                if (host == nullptr) {
                    return metal_error("Metal output was not downloaded to host");
                }
                TYSOR_ASSIGN_OR_RETURN(GraphRuntimeValue output, host_to_graph_value(*host));
                outputs[step.valueId] = std::move(output);
                break;
            }
            case GraphStepKind::ExecuteOp:
                return metal_error("Metal executor cannot run host ExecuteOp steps");
        }
    }

    return GraphExecutionResult{{}, std::move(outputs)};
}
#endif

} // namespace

GraphExecutionResultVariant execute_metal_graph_module(
    const GraphModule& module,
    const std::string& entry,
    const GraphExecutorOptions& options
) {
    TYSOR_ASSIGN_OR_RETURN(
        const Graph* plan,
        require_entry_graph(module, entry, DiagnosticCode::BackendError)
    );
#if defined(__APPLE__)
    return execute_graph_native(*plan, options);
#else
    (void)options;
    return metal_error("Native Metal runtime is only available on macOS");
#endif
}

std::variant<std::string, Diagnostic> probe_native_metal_device() {
#if defined(__APPLE__)
    if (!tysor_metal_probe_device()) {
        return metal_error("Native Metal device probe failed: " + last_metal_error());
    }
    const char* report = tysor_metal_device_report();
    return std::string(report == nullptr || std::string(report).empty() ? "default_device=yes" : report);
#else
    return metal_error("Native Metal runtime is only available on macOS");
#endif
}
