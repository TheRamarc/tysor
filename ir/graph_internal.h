#pragma once

#include "graph_ir.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <sstream>
#include <string>
#include <variant>
#include <vector>

namespace graph_detail {

Diagnostic graph_error(std::string message);
const char* graph_node_kind_name(GraphNodeKind kind);
std::string fe_type_to_graph_string(const FeType& type);
std::string fe_value_to_graph_string(const FeValue& value);
std::string fe_binary_op_to_graph_string(FeBinaryOp op);
void append_inputs(std::ostringstream& out, const std::vector<std::size_t>& inputs);
std::optional<std::string> graph_op_id_name(const std::string& name);
std::optional<Diagnostic> validate_node_shape(
    const Graph& graph,
    std::size_t index,
    GraphNodeKind kind,
    std::size_t input_count
);

std::optional<GraphTensorType> tensor_type_from_fe_type(const FeType& type);
FeType fe_tensor_type_from_graph_tensor(const GraphTensorType& tensor);
std::variant<GraphTensorType, Diagnostic> require_tensor_type(
    const Graph& graph,
    std::size_t valueId,
    const std::string& label
);
std::optional<std::int64_t> constant_int_value(const Graph& graph, std::size_t valueId);
std::optional<bool> constant_bool_value(const Graph& graph, std::size_t valueId);
const GraphNode* producer_node(const Graph& graph, std::size_t valueId);
bool has_known_dim(const GraphTensorType& tensor, std::size_t index);
std::variant<std::optional<GraphTensorType>, Diagnostic> infer_linear_apply_tensor_type(
    const Graph& graph,
    const GraphNode& ctor,
    const GraphTensorType& input
);
std::variant<std::optional<GraphTensorType>, Diagnostic> infer_and_apply_node_tensor_type(
    Graph& graph,
    const GraphNode& node
);

std::size_t append_value(Graph& graph, std::string name, FeType type, bool isParameter);
std::optional<Diagnostic> append_node(Graph& graph, GraphNode node);
std::variant<std::optional<std::size_t>, Diagnostic> try_lower_linear_apply(
    Graph& graph,
    std::size_t callee_id,
    std::size_t input_id,
    const FeType& output_type
);

} // namespace graph_detail
