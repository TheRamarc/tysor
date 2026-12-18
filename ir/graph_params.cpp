#include "graph_internal.h"

#include <algorithm>
#include <utility>

namespace graph_detail {

namespace {

std::size_t append_tensor_value(
    Graph& graph,
    std::string name,
    GraphTensorType tensorType,
    bool isModelParameter
) {
    const std::size_t id = graph.values.size();
    MirType type = mir_tensor_type_from_graph_tensor(tensorType);
    graph.values.push_back(GraphValue{id, name, std::move(type), false, isModelParameter, isModelParameter, tensorType});
    if (!name.empty()) {
        graph.namedValues[name] = id;
    }
    return id;
}

std::string graph_linear_weight_name(std::size_t ownerValue) {
    return "linear_" + std::to_string(ownerValue) + "_weight";
}

std::string graph_linear_bias_name(std::size_t ownerValue) {
    return "linear_" + std::to_string(ownerValue) + "_bias";
}

std::string graph_embedding_weight_name(std::size_t ownerValue) {
    return "embedding_" + std::to_string(ownerValue) + "_weight";
}

bool graph_has_parameter(const Graph& graph, const std::string& name) {
    return std::any_of(graph.parameters.begin(), graph.parameters.end(), [&](const GraphParameter& parameter) {
        return parameter.name == name;
    });
}

const GraphParameter* find_graph_parameter(
    const Graph& graph,
    std::size_t ownerValue,
    const std::string& role
) {
    auto found = std::find_if(graph.parameters.begin(), graph.parameters.end(), [&](const GraphParameter& parameter) {
        return parameter.ownerValue == ownerValue && parameter.role == role;
    });
    return found == graph.parameters.end() ? nullptr : &*found;
}

void append_graph_parameter(
    Graph& graph,
    std::string name,
    std::string role,
    std::size_t ownerValue,
    std::size_t valueId,
    GraphTensorType tensorType
) {
    if (!graph.isLayer || graph_has_parameter(graph, name)) {
        return;
    }
    graph.parameters.push_back(GraphParameter{
        std::move(name),
        std::move(role),
        ownerValue,
        valueId,
        std::move(tensorType),
        true
    });
}

std::optional<GraphDim> last_dim(const GraphTensorType& tensor) {
    if (!tensor.hasKnownRank || tensor.shape.empty()) {
        return std::nullopt;
    }
    return tensor.shape.back();
}

GraphTensorType parameter_tensor(
    std::optional<std::string> dtype,
    std::vector<GraphDim> shape
) {
    GraphTensorType tensor;
    tensor.dtype = std::move(dtype);
    tensor.shape = std::move(shape);
    tensor.hasKnownRank = true;
    return tensor;
}

std::optional<bool> linear_with_bias(const Graph& graph, const GraphNode& ctor) {
    if (ctor.inputs.size() == 1) {
        return true;
    }
    if (ctor.inputs.size() == 2) {
        if (auto with_bias = constant_bool_value(graph, ctor.inputs[1])) {
            return *with_bias;
        }
        return true;
    }
    if (ctor.inputs.size() >= 3) {
        return constant_bool_value(graph, ctor.inputs[2]).value_or(true);
    }
    return true;
}

std::optional<std::int64_t> linear_in_features(const Graph& graph, const GraphNode& ctor) {
    if (ctor.inputs.size() >= 2 && !constant_bool_value(graph, ctor.inputs[1]).has_value()) {
        return constant_int_value(graph, ctor.inputs[0]);
    }
    return std::nullopt;
}

std::optional<std::int64_t> linear_out_features(const Graph& graph, const GraphNode& ctor) {
    if (ctor.inputs.empty()) {
        return std::nullopt;
    }
    if (ctor.inputs.size() == 1) {
        return constant_int_value(graph, ctor.inputs[0]);
    }
    if (constant_bool_value(graph, ctor.inputs[1]).has_value()) {
        return constant_int_value(graph, ctor.inputs[0]);
    }
    return constant_int_value(graph, ctor.inputs[1]);
}

void append_linear_parameters_for_apply(
    Graph& graph,
    const GraphNode& ctor,
    const GraphTensorType& input
) {
    const auto out_features = linear_out_features(graph, ctor);
    if (!out_features) {
        return;
    }

    GraphDim in_dim = GraphDim::unknown();
    if (auto explicit_in = linear_in_features(graph, ctor)) {
        in_dim = GraphDim::known(*explicit_in);
    } else if (auto inferred_in = last_dim(input)) {
        in_dim = *inferred_in;
    }
    const GraphDim out_dim = GraphDim::known(*out_features);
    const GraphTensorType weight_type = parameter_tensor(input.dtype, {in_dim, out_dim});
    const std::string weight_name = graph_linear_weight_name(ctor.output);
    if (find_graph_parameter(graph, ctor.output, "weight") == nullptr) {
        const std::size_t weight_value = append_tensor_value(graph, weight_name, weight_type, true);
        append_graph_parameter(graph, weight_name, "weight", ctor.output, weight_value, weight_type);
    }
    if (linear_with_bias(graph, ctor).value_or(true)) {
        const GraphTensorType bias_type = parameter_tensor(input.dtype, {out_dim});
        const std::string bias_name = graph_linear_bias_name(ctor.output);
        if (find_graph_parameter(graph, ctor.output, "bias") == nullptr) {
            const std::size_t bias_value = append_tensor_value(graph, bias_name, bias_type, true);
            append_graph_parameter(graph, bias_name, "bias", ctor.output, bias_value, bias_type);
        }
    }
}

void append_embedding_parameters_for_apply(
    Graph& graph,
    const GraphNode& ctor,
    const GraphTensorType& output
) {
    if (ctor.inputs.size() < 2) {
        return;
    }
    auto num_embeddings = constant_int_value(graph, ctor.inputs[0]);
    auto embedding_dim = constant_int_value(graph, ctor.inputs[1]);
    if (!num_embeddings || !embedding_dim) {
        return;
    }
    const GraphTensorType weight_type = parameter_tensor(
        output.dtype,
        {GraphDim::known(*num_embeddings), GraphDim::known(*embedding_dim)}
    );
    const std::string weight_name = graph_embedding_weight_name(ctor.output);
    if (find_graph_parameter(graph, ctor.output, "weight") == nullptr) {
        const std::size_t weight_value = append_tensor_value(graph, weight_name, weight_type, true);
        append_graph_parameter(graph, weight_name, "weight", ctor.output, weight_value, weight_type);
    }
}

void append_trainable_parameters_for_node(
    Graph& graph,
    const GraphNode& node,
    const std::optional<GraphTensorType>& inferred
) {
    if (node.kind != GraphNodeKind::Apply || node.inputs.size() < 2 || !inferred) {
        return;
    }
    const GraphNode* ctor = producer_node(graph, node.inputs[0]);
    if (ctor == nullptr || ctor->kind != GraphNodeKind::LibraryCtor) {
        return;
    }
    const auto input = require_tensor_type(graph, node.inputs[1], "apply input");
    if (const auto* tensor = std::get_if<GraphTensorType>(&input)) {
        if (ctor->op == "linear") {
            append_linear_parameters_for_apply(graph, *ctor, *tensor);
        }
    }
    if (ctor->op == "Embedding") {
        append_embedding_parameters_for_apply(graph, *ctor, *inferred);
    }
}

} // namespace

std::size_t append_value(Graph& graph, std::string name, MirType type, bool isParameter) {
    const std::size_t id = graph.values.size();
    const bool requiresGrad = isParameter && type.kind == MirTypeKind::Tensor;
    const auto tensorType = tensor_type_from_mir_type(type);
    graph.values.push_back(GraphValue{id, name, std::move(type), isParameter, requiresGrad, false, tensorType});
    if (!name.empty()) {
        graph.namedValues[name] = id;
    }
    return id;
}

std::optional<Diagnostic> append_node(Graph& graph, GraphNode node) {
    TYSOR_ASSIGN_OR_RETURN(auto inferred, infer_and_apply_node_tensor_type(graph, node));
    append_trainable_parameters_for_node(graph, node, inferred);
    graph.nodes.push_back(std::move(node));
    return std::nullopt;
}

std::variant<std::optional<std::size_t>, Diagnostic> try_lower_linear_apply(
    Graph& graph,
    std::size_t callee_id,
    std::size_t input_id,
    const MirType& output_type
) {
    const GraphNode* ctor = producer_node(graph, callee_id);
    if (ctor == nullptr || ctor->kind != GraphNodeKind::LibraryCtor || ctor->op != "linear") {
        return std::optional<std::size_t>{};
    }

    TYSOR_ASSIGN_OR_RETURN(const GraphTensorType input_tensor, require_tensor_type(graph, input_id, "linear input"));
    TYSOR_ASSIGN_OR_RETURN(const auto inferred_tensor, infer_linear_apply_tensor_type(graph, *ctor, input_tensor));
    if (!inferred_tensor) {
        return graph_error("linear apply did not infer an output tensor type");
    }

    append_linear_parameters_for_apply(graph, *ctor, input_tensor);
    const GraphParameter* weight = find_graph_parameter(graph, ctor->output, "weight");
    if (weight == nullptr) {
        return graph_error("linear apply could not materialize a weight parameter");
    }
    if (!has_known_dim(weight->tensorType, 0) || !has_known_dim(weight->tensorType, 1)) {
        return std::optional<std::size_t>{};
    }

    const bool with_bias = linear_with_bias(graph, *ctor).value_or(true);
    const GraphParameter* bias = nullptr;
    if (with_bias) {
        bias = find_graph_parameter(graph, ctor->output, "bias");
        if (bias == nullptr) {
            return graph_error("linear apply could not materialize a bias parameter");
        }
        if (!has_known_dim(bias->tensorType, 0)) {
            return std::optional<std::size_t>{};
        }
    }

    const std::size_t matmul_output = with_bias
        ? append_tensor_value(graph, std::string{}, *inferred_tensor, false)
        : append_value(graph, std::string{}, output_type, false);
    GraphNode matmul_node{
        GraphNodeKind::PrimitiveCall,
        matmul_output,
        "matmul",
        graph_op_id_name("matmul"),
        MirBinaryOp::Add,
        MirValue::none(),
        {input_id, weight->valueId},
    };
    TYSOR_RETURN_IF_ERROR(append_node(graph, std::move(matmul_node)));
    if (!with_bias) {
        return std::optional<std::size_t>{matmul_output};
    }

    const std::size_t output = append_value(graph, std::string{}, output_type, false);
    GraphNode bias_node{
        GraphNodeKind::Binary,
        output,
        std::string{},
        std::nullopt,
        MirBinaryOp::Add,
        MirValue::none(),
        {matmul_output, bias->valueId},
    };
    TYSOR_RETURN_IF_ERROR(append_node(graph, std::move(bias_node)));
    return std::optional<std::size_t>{output};
}

} // namespace graph_detail
