#pragma once

#include "diagnostic.h"
#include "graph_ir.h"
#include "cpu_executor.h"
#include "runtime_tensor.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <variant>
#include <vector>

inline const Graph* find_graph(const GraphModule& module, const std::string& entry) {
    auto found_layer = std::find_if(
        module.layers.begin(),
        module.layers.end(),
        [&](const Graph& graph) { return graph.name == entry; }
    );
    if (found_layer != module.layers.end()) {
        return &*found_layer;
    }
    auto found_fn = std::find_if(
        module.functions.begin(),
        module.functions.end(),
        [&](const Graph& graph) { return graph.name == entry; }
    );
    return found_fn == module.functions.end() ? nullptr : &*found_fn;
}

inline std::variant<const Graph*, Diagnostic> require_entry_graph(
    const GraphModule& module,
    const std::string& entry,
    DiagnosticCode error_code
) {
    if (const Graph* found = find_graph(module, entry)) {
        return found;
    }

    for (const auto& skipped : module.skipped) {
        if (skipped.functionName != entry) {
            continue;
        }
        DiagnosticCode code = skipped.diagnostic ? skipped.diagnostic->code : error_code;
        Diagnostic diag = Diagnostic::error(
            code,
            "Entry '" + entry + "' was skipped during graph lowering: " + skipped.reason
        );
        if (skipped.diagnostic && skipped.diagnostic->span) {
            diag = diag.withSourceSpan(*skipped.diagnostic->span);
        }
        if (skipped.diagnostic && skipped.diagnostic->help && !skipped.diagnostic->help->empty()) {
            diag = diag.withHelp(*skipped.diagnostic->help);
        } else {
            diag = diag.withHelp("Inspect graph lowering details with --graph or check unsupported control flow/ops.");
        }
        return diag;
    }

    std::vector<std::string> available;
    available.reserve(module.layers.size() + module.functions.size());
    for (const auto& layer : module.layers) {
        available.push_back(layer.name);
    }
    for (const auto& fn : module.functions) {
        available.push_back(fn.name);
    }
    Diagnostic diag = Diagnostic::error(error_code, "Entry function '" + entry + "' not found in graph module");
    if (available.empty()) {
        return diag.withHelp("No runnable layers or functions were lowered into the graph; pass --graph to inspect.");
    }
    std::string joined;
    for (std::size_t i = 0; i < available.size(); ++i) {
        if (i != 0) {
            joined += ", ";
        }
        joined += available[i];
    }
    return diag.withHelp("Available entries: " + joined + ". Pass --entry <name> to select one.");
}

inline const GraphParameter* find_graph_parameter(
    const Graph& graph,
    std::size_t owner_value,
    const std::string& role
) {
    auto found = std::find_if(
        graph.parameters.begin(),
        graph.parameters.end(),
        [&](const GraphParameter& parameter) {
            return parameter.ownerValue == owner_value && parameter.role == role;
        }
    );
    return found == graph.parameters.end() ? nullptr : &*found;
}

inline const GraphParameter* find_graph_parameter_by_value(
    const Graph& graph,
    std::size_t value_id
) {
    auto found = std::find_if(
        graph.parameters.begin(),
        graph.parameters.end(),
        [&](const GraphParameter& parameter) {
            return parameter.valueId == value_id;
        }
    );
    return found == graph.parameters.end() ? nullptr : &*found;
}

inline std::optional<std::int64_t> known_graph_dim(
    const GraphTensorType& type,
    std::size_t index
) {
    if (!type.hasKnownRank || index >= type.shape.size()) {
        return std::nullopt;
    }
    const GraphDim& dim = type.shape[index];
    if (dim.kind != GraphDimKind::Known) {
        return std::nullopt;
    }
    return dim.value;
}

inline SimpleTensor zeros_like(const SimpleTensor& tensor) {
    TensorData data;
    data.assign(tensor.data.size(), 0.0F);
    return SimpleTensor{
        tensor.shape,
        std::move(data),
        tensor.dtype
    };
}

inline SimpleTensor ones_like(const SimpleTensor& tensor) {
    TensorData data;
    data.assign(tensor.data.size(), 1.0F);
    return SimpleTensor{
        tensor.shape,
        std::move(data),
        tensor.dtype
    };
}

inline std::variant<const SimpleTensor*, Diagnostic> require_tensor(
    const GraphExecutionResult& execution,
    std::size_t value_id,
    const std::string& label,
    DiagnosticCode code = DiagnosticCode::RuntimeError
) {
    auto found = execution.values.find(value_id);
    if (found == execution.values.end()) {
        return Diagnostic::error(code, "Missing " + label);
    }
    const auto* tensor = std::get_if<SimpleTensor>(&found->second);
    if (tensor == nullptr) {
        return Diagnostic::error(code, "Expected tensor value for " + label);
    }
    return tensor;
}

inline std::variant<double, Diagnostic> require_scalar(
    const GraphExecutionResult& execution,
    std::size_t value_id,
    const std::string& label,
    DiagnosticCode code = DiagnosticCode::RuntimeError
) {
    auto found = execution.values.find(value_id);
    if (found == execution.values.end()) {
        return Diagnostic::error(code, "Missing " + label);
    }
    if (const auto* value = std::get_if<std::int64_t>(&found->second)) {
        return static_cast<double>(*value);
    }
    if (const auto* value = std::get_if<double>(&found->second)) {
        return *value;
    }
    if (const auto* value = std::get_if<bool>(&found->second)) {
        return *value ? 1.0 : 0.0;
    }
    return Diagnostic::error(code, "Expected scalar value for " + label);
}

inline std::variant<std::int64_t, Diagnostic> require_int(
    const GraphExecutionResult& execution,
    std::size_t value_id,
    const std::string& label,
    DiagnosticCode code = DiagnosticCode::RuntimeError
) {
    auto found = execution.values.find(value_id);
    if (found == execution.values.end()) {
        return Diagnostic::error(code, "Missing " + label);
    }
    if (const auto* value = std::get_if<std::int64_t>(&found->second)) {
        return *value;
    }
    return Diagnostic::error(code, "Expected integer value for " + label);
}

inline std::variant<bool, Diagnostic> require_bool(
    const GraphExecutionResult& execution,
    std::size_t value_id,
    const std::string& label,
    DiagnosticCode code = DiagnosticCode::RuntimeError
) {
    auto found = execution.values.find(value_id);
    if (found == execution.values.end()) {
        return Diagnostic::error(code, "Missing " + label);
    }
    if (const auto* value = std::get_if<bool>(&found->second)) {
        return *value;
    }
    return Diagnostic::error(code, "Expected bool value for " + label);
}

inline std::variant<std::vector<std::int64_t>, Diagnostic> resolve_tensor_argument_shape(
    const GraphValue& value,
    const GraphExecutorOptions& options,
    DiagnosticCode code = DiagnosticCode::RuntimeError
) {
    auto cli_shape = options.tensor_shapes.find(value.name);
    if (cli_shape != options.tensor_shapes.end()) {
        const std::vector<std::int64_t>& provided = cli_shape->second;
        if (value.tensorType && value.tensorType->hasKnownRank) {
            const auto& declared = value.tensorType->shape;
            if (provided.size() != declared.size()) {
                return Diagnostic::error(
                    code,
                    "CLI --shape for '" + value.name + "' has rank " +
                    std::to_string(provided.size()) + ", expected rank " +
                    std::to_string(declared.size())
                ).withHelp("Pass --shape " + value.name + "=<dim0>x... matching rank " + std::to_string(declared.size()) + ".");
            }
            for (std::size_t i = 0; i < declared.size(); ++i) {
                if (declared[i].kind == GraphDimKind::Known &&
                    declared[i].value != provided[i]) {
                    return Diagnostic::error(
                        code,
                        "CLI --shape for '" + value.name + "' dim " + std::to_string(i) +
                        " is " + std::to_string(provided[i]) + ", expected " +
                        std::to_string(declared[i].value)
                    ).withHelp("Set dimension " + std::to_string(i) + " of --shape " + value.name + " to " + std::to_string(declared[i].value) + ".");
                }
            }
        }
        return provided;
    }

    if (value.tensorType && value.tensorType->hasKnownRank && !value.tensorType->shape.empty()) {
        std::vector<std::int64_t> resolved;
        resolved.reserve(value.tensorType->shape.size());
        for (const GraphDim& dim : value.tensorType->shape) {
            if (dim.kind == GraphDimKind::Known) {
                resolved.push_back(dim.value);
                continue;
            }
            if (dim.kind == GraphDimKind::Symbolic) {
                return Diagnostic::error(
                    code,
                    "Missing --shape for tensor parameter '" + value.name +
                    "' (symbolic dimension '" + dim.symbol + "' requires --shape)"
                ).withHelp("Pass --shape " + value.name + "=<dim0>x<dim1> (e.g. --shape " + value.name + "=2x3).");
            }
            return Diagnostic::error(
                code,
                "Missing --shape for tensor parameter '" + value.name + "'"
            ).withHelp("Pass --shape " + value.name + "=<dim0>x<dim1> on the command line.");
        }
        return resolved;
    }

    return Diagnostic::error(code, "Missing --shape for tensor parameter '" + value.name + "'")
        .withHelp("Pass --shape " + value.name + "=<dim0>x<dim1> on the command line.");
}

inline std::variant<SimpleTensor, Diagnostic> build_tensor_from_plan_constant(
    const GraphNode& op,
    const GraphValue& output,
    RuntimeTensorWorkspace* workspace = nullptr,
    DiagnosticCode code = DiagnosticCode::RuntimeError
) {
    const auto* list = std::get_if<FeListValue>(&op.constant.value);
    if (list == nullptr) {
        return Diagnostic::error(code, "tensor() op is missing constant element list");
    }
    if (!output.tensorType || !output.tensorType->hasKnownRank || output.tensorType->shape.empty()) {
        return Diagnostic::error(code, "tensor() op is missing static shape metadata");
    }
    std::vector<std::int64_t> shape;
    shape.reserve(output.tensorType->shape.size());
    for (const GraphDim& dim : output.tensorType->shape) {
        if (dim.kind != GraphDimKind::Known || dim.value <= 0) {
            return Diagnostic::error(code, "tensor() op requires positive known dimensions");
        }
        shape.push_back(dim.value);
    }
    if (list->values.size() != numElements(shape)) {
        return Diagnostic::error(code, "tensor() element count does not match shape");
    }
    TensorData data = workspace != nullptr ? workspace->acquire(list->values.size()) : TensorData{};
    data.reserve(list->values.size());
    for (const FeValue& item : list->values) {
        if (const auto* f = std::get_if<double>(&item.value)) {
            data.push_back(static_cast<float>(*f));
        } else if (const auto* i = std::get_if<std::int64_t>(&item.value)) {
            data.push_back(static_cast<float>(*i));
        } else {
            return Diagnostic::error(code, "tensor() elements must be numeric");
        }
    }
    std::string dtype = output.tensorType->dtype.value_or(output.type.tensorDtype.value_or("float32"));
    return SimpleTensor{std::move(shape), std::move(data), std::move(dtype)};
}

inline std::optional<OpId> resolved_op_id(const GraphNode& op) {
    if (op.resolvedOp) {
        return op.resolvedOp;
    }
    return lookupOpId(op.op);
}

inline std::string parameter_name_or_fallback(
    const Graph& plan,
    std::size_t owner_value,
    const std::string& prefix,
    const std::string& role
) {
    if (const GraphParameter* param = find_graph_parameter(plan, owner_value, role)) {
        return param->name;
    }
    return prefix + "_" + std::to_string(owner_value) + "_" + role;
}

template <typename RequireInt, typename RequireBool>
inline std::variant<LinearClosure, Diagnostic> build_linear_closure(
    const GraphNode& op,
    const GraphValue& output,
    RequireInt&& require_int_fn,
    RequireBool&& require_bool_fn,
    DiagnosticCode error_code = DiagnosticCode::RuntimeError
) {
    LinearClosure closure;
    if (output.type.callableReturn && output.type.callableReturn->tensorDtype) {
        closure.dtype = *output.type.callableReturn->tensorDtype;
    }
    if (op.inputs.size() == 1) {
        TYSOR_ASSIGN_OR_RETURN(std::int64_t out_features, require_int_fn(op.inputs[0], "out_features"));
        if (out_features <= 0) {
            return Diagnostic::error(error_code, "Linear out_features must be positive");
        }
        closure.out_features = out_features;
        return closure;
    }
    if (op.inputs.size() < 2 || op.inputs.size() > 3) {
        return Diagnostic::error(error_code, "linear constructor expected 1 to 3 arguments");
    }
    if (op.inputs.size() == 2) {
        auto maybe_bool = require_bool_fn(op.inputs[1], "linear with_bias");
        if (const auto* with_bias = std::get_if<bool>(&maybe_bool)) {
            TYSOR_ASSIGN_OR_RETURN(std::int64_t out_features, require_int_fn(op.inputs[0], "out_features"));
            if (out_features <= 0) {
                return Diagnostic::error(error_code, "Linear out_features must be positive");
            }
            closure.out_features = out_features;
            closure.with_bias = *with_bias;
            return closure;
        }
    }
    TYSOR_ASSIGN_OR_RETURN(std::int64_t in_features, require_int_fn(op.inputs[0], "in_features"));
    TYSOR_ASSIGN_OR_RETURN(std::int64_t out_features, require_int_fn(op.inputs[1], "out_features"));
    if (in_features <= 0 || out_features <= 0) {
        return Diagnostic::error(error_code, "Linear dimensions must be positive");
    }
    const std::vector<std::int64_t> weight_shape{in_features, out_features};
    if (!checked_num_elements(weight_shape)) {
        return Diagnostic::error(error_code, "Linear weight shape overflows element limit");
    }
    closure.in_features = in_features;
    closure.out_features = out_features;
    if (op.inputs.size() == 3) {
        TYSOR_ASSIGN_OR_RETURN(bool with_bias, require_bool_fn(op.inputs[2], "with_bias"));
        closure.with_bias = with_bias;
    }
    return closure;
}

template <typename RequireInt>
inline std::variant<EmbeddingClosure, Diagnostic> build_embedding_closure(
    const GraphNode& op,
    const GraphValue& output,
    RequireInt&& require_int_fn,
    DiagnosticCode error_code = DiagnosticCode::RuntimeError
) {
    if (op.inputs.size() != 2) {
        return Diagnostic::error(error_code, "Embedding constructor expected num_embeddings and embedding_dim");
    }
    TYSOR_ASSIGN_OR_RETURN(std::int64_t num_embeddings, require_int_fn(op.inputs[0], "num_embeddings"));
    TYSOR_ASSIGN_OR_RETURN(std::int64_t embedding_dim, require_int_fn(op.inputs[1], "embedding_dim"));
    if (num_embeddings <= 0 || embedding_dim <= 0) {
        return Diagnostic::error(error_code, "Embedding dimensions must be positive");
    }
    const std::vector<std::int64_t> weight_shape{num_embeddings, embedding_dim};
    if (!checked_num_elements(weight_shape)) {
        return Diagnostic::error(error_code, "Embedding weight shape overflows element limit");
    }
    EmbeddingClosure closure;
    closure.num_embeddings = num_embeddings;
    closure.embedding_dim = embedding_dim;
    if (output.type.callableReturn && output.type.callableReturn->tensorDtype) {
        closure.dtype = *output.type.callableReturn->tensorDtype;
    }
    return closure;
}
