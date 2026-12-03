#pragma once

#include "graph_ir.h"

#include <cstddef>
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

std::size_t append_value(Graph& graph, std::string name, FeType type, bool isParameter);
std::optional<Diagnostic> append_node(Graph& graph, GraphNode node);
std::variant<std::optional<std::size_t>, Diagnostic> try_lower_linear_apply(
    Graph& graph,
    std::size_t callee_id,
    std::size_t input_id,
    const FeType& output_type
);

} // namespace graph_detail
