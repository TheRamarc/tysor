#include "graph_internal.h"

#include <set>
#include <sstream>
#include <type_traits>
#include <utility>

GraphDim GraphDim::unknown() {
    return GraphDim{GraphDimKind::Unknown, 0, std::string{}};
}

GraphDim GraphDim::known(std::int64_t dim) {
    return GraphDim{GraphDimKind::Known, dim, std::string{}};
}

GraphDim GraphDim::symbolic(std::string name) {
    return GraphDim{GraphDimKind::Symbolic, 0, std::move(name)};
}

namespace graph_detail {

Diagnostic graph_error(std::string message) {
    return Diagnostic::error(DiagnosticCode::GraphIrError, std::move(message))
        .withHelp("Graph IR validation failed before backend planning. This usually means frontend lowering produced an invalid graph boundary.");
}

const char* graph_node_kind_name(GraphNodeKind kind) {
    switch (kind) {
        case GraphNodeKind::Constant:
            return "constant";
        case GraphNodeKind::Binary:
            return "binary";
        case GraphNodeKind::PrimitiveCall:
            return "primitive_call";
        case GraphNodeKind::LibraryCall:
            return "library_call";
        case GraphNodeKind::LibraryCtor:
            return "library_ctor";
        case GraphNodeKind::Apply:
            return "apply";
    }
    return "unknown";
}

std::string fe_type_to_graph_string(const FeType& type) {
    switch (type.kind) {
        case FeTypeKind::Unknown:
            return "unknown";
        case FeTypeKind::Int:
            return type.scalarDtype.value_or("int");
        case FeTypeKind::Float:
            return type.scalarDtype.value_or("float");
        case FeTypeKind::Bool:
            return "bool";
        case FeTypeKind::Str:
            return "str";
        case FeTypeKind::Tensor:
            if (type.tensorDtype && type.tensorShapeExpr) {
                return "tensor[" + *type.tensorDtype + ", " + *type.tensorShapeExpr + "]";
            }
            if (type.tensorDtype) {
                return "tensor[" + *type.tensorDtype + "]";
            }
            if (type.tensorShapeExpr) {
                return "tensor[" + *type.tensorShapeExpr + "]";
            }
            return "tensor";
        case FeTypeKind::Tuple: {
            std::ostringstream out;
            out << '(';
            for (std::size_t index = 0; index < type.elements.size(); ++index) {
                if (index != 0) {
                    out << ", ";
                }
                out << fe_type_to_graph_string(type.elements[index]);
            }
            out << ')';
            return out.str();
        }
        case FeTypeKind::List: {
            std::ostringstream out;
            out << '[';
            for (std::size_t index = 0; index < type.elements.size(); ++index) {
                if (index != 0) {
                    out << ", ";
                }
                out << fe_type_to_graph_string(type.elements[index]);
            }
            out << ']';
            return out.str();
        }
        case FeTypeKind::Callable:
            return "callable -> " + (type.callableReturn ? fe_type_to_graph_string(*type.callableReturn) : "void");
        case FeTypeKind::None:
            return "None";
        case FeTypeKind::Struct:
            return type.structName.value_or("struct");
        case FeTypeKind::Enum:
            return type.enumName.value_or("enum");
    }
    return "unknown";
}

std::string fe_value_to_graph_string(const FeValue& value) {
    return std::visit(
        [](const auto& inner) -> std::string {
            using T = std::decay_t<decltype(inner)>;
            if constexpr (std::is_same_v<T, std::monostate>) {
                return "None";
            } else if constexpr (std::is_same_v<T, std::int64_t>) {
                return std::to_string(inner);
            } else if constexpr (std::is_same_v<T, double>) {
                std::ostringstream out;
                out << inner;
                return out.str();
            } else if constexpr (std::is_same_v<T, bool>) {
                return inner ? "true" : "false";
            } else if constexpr (std::is_same_v<T, std::string>) {
                return '"' + inner + '"';
            } else if constexpr (std::is_same_v<T, FeTupleValue>) {
                std::ostringstream out;
                out << '[';
                for (std::size_t index = 0; index < inner.values.size(); ++index) {
                    if (index != 0) {
                        out << ", ";
                    }
                    out << fe_value_to_graph_string(inner.values[index]);
                }
                out << ']';
                return out.str();
            } else if constexpr (std::is_same_v<T, FeListValue>) {
                std::ostringstream out;
                out << '[';
                for (std::size_t index = 0; index < inner.values.size(); ++index) {
                    if (index != 0) {
                        out << ", ";
                    }
                    out << fe_value_to_graph_string(inner.values[index]);
                }
                out << ']';
                return out.str();
            } else if constexpr (std::is_same_v<T, FeEnumValue>) {
                return inner.enumName + "." + inner.variantName;
            }
        },
        value.value
    );
}

std::string fe_binary_op_to_graph_string(FeBinaryOp op) {
    switch (op) {
        case FeBinaryOp::Add:
            return "+";
        case FeBinaryOp::Sub:
            return "-";
        case FeBinaryOp::Mul:
            return "*";
        case FeBinaryOp::Div:
            return "/";
        case FeBinaryOp::FloorDiv:
            return "//";
        case FeBinaryOp::Eq:
            return "==";
        case FeBinaryOp::NotEq:
            return "!=";
        case FeBinaryOp::Lt:
            return "<";
        case FeBinaryOp::Gt:
            return ">";
        case FeBinaryOp::LtEq:
            return "<=";
        case FeBinaryOp::GtEq:
            return ">=";
        case FeBinaryOp::And:
            return "&&";
        case FeBinaryOp::Or:
            return "||";
        case FeBinaryOp::Not:
            return "!";
    }
    return "?";
}

void append_inputs(std::ostringstream& out, const std::vector<std::size_t>& inputs) {
    out << '[';
    for (std::size_t index = 0; index < inputs.size(); ++index) {
        if (index != 0) {
            out << ", ";
        }
        out << '%' << inputs[index];
    }
    out << ']';
}

std::optional<Diagnostic> validate_node_shape(
    const Graph& graph,
    std::size_t index,
    GraphNodeKind kind,
    std::size_t input_count
) {
    if (kind == GraphNodeKind::Constant && input_count != 0) {
        return graph_error("Graph '" + graph.name + "' constant node #" + std::to_string(index) + " must not have inputs");
    }
    if (kind == GraphNodeKind::Binary && input_count != 2) {
        return graph_error("Graph '" + graph.name + "' binary node #" + std::to_string(index) + " must have exactly two inputs");
    }
    if (kind == GraphNodeKind::Apply && input_count < 2) {
        return graph_error("Graph '" + graph.name + "' apply node #" + std::to_string(index) + " must have a callee and an input");
    }
    return std::nullopt;
}

} // namespace graph_detail

namespace {

void format_graph_body(std::ostringstream& out, const Graph& graph, const std::string& prefix) {
    out << prefix << graph.name
        << " values=" << graph.values.size();
    if (graph.isLayer || !graph.parameters.empty()) {
        out << " parameters=" << graph.parameters.size();
    }
    out << " nodes=" << graph.nodes.size()
        << " outputs=" << graph.outputs.size()
        << " -> " << graph_detail::fe_type_to_graph_string(graph.returnType) << '\n';
    for (const auto& value : graph.values) {
        out << "  %" << value.id;
        if (!value.name.empty()) {
            out << ' ' << value.name;
        }
        out << ": " << graph_detail::fe_type_to_graph_string(value.type);
        if (value.tensorType) {
            out << " tensor=" << graphTensorTypeToString(*value.tensorType);
        }
        if (value.isParameter) {
            out << " param";
        }
        if (value.requiresGrad) {
            out << " requiresGrad";
        }
        if (value.isModelParameter) {
            out << " model_param";
        }
        out << '\n';
    }
    if (graph.isLayer || !graph.parameters.empty()) {
        for (const auto& parameter : graph.parameters) {
            out << "  param " << parameter.name
                << " role=" << parameter.role
                << " owner=%" << parameter.ownerValue
                << " value=%" << parameter.valueId
                << " tensor=" << graphTensorTypeToString(parameter.tensorType);
            if (parameter.trainable) {
                out << " trainable";
            }
            out << '\n';
        }
    }
    for (std::size_t index = 0; index < graph.nodes.size(); ++index) {
        const auto& node = graph.nodes[index];
        out << "  node #" << index << ' ' << graph_detail::graph_node_kind_name(node.kind)
            << " -> %" << node.output;
        if (!node.op.empty()) {
            out << " op=" << node.op;
        }
        if (node.opId) {
            out << " opId=" << *node.opId;
        }
        if (node.kind == GraphNodeKind::Binary) {
            out << " op=" << graph_detail::fe_binary_op_to_graph_string(node.binaryOp);
        }
        if (node.kind == GraphNodeKind::Constant) {
            out << " value=" << graph_detail::fe_value_to_graph_string(node.constant);
        }
        out << " inputs=";
        graph_detail::append_inputs(out, node.inputs);
        out << '\n';
    }
    out << "  outputs=";
    graph_detail::append_inputs(out, graph.outputs);
    out << '\n';
}

} // namespace

std::string graphDimToString(const GraphDim& dim) {
    switch (dim.kind) {
        case GraphDimKind::Unknown:
            return "?";
        case GraphDimKind::Known:
            return std::to_string(dim.value);
        case GraphDimKind::Symbolic:
            return dim.symbol;
    }
    return "?";
}

std::string graphTensorTypeToString(const GraphTensorType& type) {
    std::ostringstream out;
    out << type.dtype.value_or("tensor");
    if (!type.hasKnownRank) {
        out << "[?]";
        return out.str();
    }
    out << '[';
    for (std::size_t index = 0; index < type.shape.size(); ++index) {
        if (index != 0) {
            out << ", ";
        }
        out << graphDimToString(type.shape[index]);
    }
    out << ']';
    return out.str();
}

std::optional<Diagnostic> validateGraph(const Graph& graph) {
    std::set<std::size_t> value_ids;
    for (const auto& value : graph.values) {
        value_ids.insert(value.id);
    }
    if (value_ids.size() != graph.values.size()) {
        return graph_detail::graph_error("Graph '" + graph.name + "' has duplicate value ids");
    }
    for (std::size_t index = 0; index < graph.values.size(); ++index) {
        if (graph.values[index].id != index) {
            return graph_detail::graph_error(
                "Graph '" + graph.name + "' value id " + std::to_string(graph.values[index].id) +
                " is out of order at index " + std::to_string(index)
            );
        }
    }
    if (graph.outputs.empty() && graph.returnType.kind != FeTypeKind::None) {
        return graph_detail::graph_error("Graph '" + graph.name + "' must have at least one output");
    }
    for (const auto output : graph.outputs) {
        if (value_ids.find(output) == value_ids.end()) {
            return graph_detail::graph_error("Graph '" + graph.name + "' output " + std::to_string(output) + " does not reference a value");
        }
    }
    for (const auto& named : graph.namedValues) {
        if (named.first.empty()) {
            return graph_detail::graph_error("Graph '" + graph.name + "' has an empty named value");
        }
        if (value_ids.find(named.second) == value_ids.end()) {
            return graph_detail::graph_error(
                "Graph '" + graph.name + "' named value '" + named.first +
                "' references missing value " + std::to_string(named.second)
            );
        }
    }
    std::set<std::string> parameter_names;
    for (const auto& parameter : graph.parameters) {
        if (parameter.name.empty()) {
            return graph_detail::graph_error("Graph '" + graph.name + "' has an unnamed parameter");
        }
        if (parameter.role.empty()) {
            return graph_detail::graph_error("Graph '" + graph.name + "' parameter '" + parameter.name + "' has an empty role");
        }
        if (value_ids.find(parameter.ownerValue) == value_ids.end()) {
            return graph_detail::graph_error(
                "Graph '" + graph.name + "' parameter '" + parameter.name +
                "' references missing owner value " + std::to_string(parameter.ownerValue)
            );
        }
        if (value_ids.find(parameter.valueId) == value_ids.end()) {
            return graph_detail::graph_error(
                "Graph '" + graph.name + "' parameter '" + parameter.name +
                "' references missing value " + std::to_string(parameter.valueId)
            );
        }
        if (!parameter_names.insert(parameter.name).second) {
            return graph_detail::graph_error("Graph '" + graph.name + "' has duplicate parameter '" + parameter.name + "'");
        }
    }

    std::set<std::size_t> produced_values;
    for (const auto& value : graph.values) {
        if (value.isParameter || value.isModelParameter) {
            produced_values.insert(value.id);
        }
    }
    for (std::size_t index = 0; index < graph.nodes.size(); ++index) {
        const auto& node = graph.nodes[index];
        if (value_ids.find(node.output) == value_ids.end()) {
            return graph_detail::graph_error(
                "Graph '" + graph.name + "' node #" + std::to_string(index) +
                " outputs missing value " + std::to_string(node.output)
            );
        }
        if (produced_values.find(node.output) != produced_values.end()) {
            return graph_detail::graph_error(
                "Graph '" + graph.name + "' node #" + std::to_string(index) +
                " writes value " + std::to_string(node.output) + " more than once"
            );
        }
        if (auto diagnostic = graph_detail::validate_node_shape(graph, index, node.kind, node.inputs.size())) {
            return diagnostic;
        }
        for (const auto input : node.inputs) {
            if (value_ids.find(input) == value_ids.end()) {
                return graph_detail::graph_error(
                    "Graph '" + graph.name + "' node #" + std::to_string(index) +
                    " input " + std::to_string(input) + " does not reference a value"
                );
            }
            if (produced_values.find(input) == produced_values.end()) {
                return graph_detail::graph_error(
                    "Graph '" + graph.name + "' node #" + std::to_string(index) +
                    " reads value " + std::to_string(input) + " before it is produced"
                );
            }
        }
        produced_values.insert(node.output);
    }
    for (const auto output : graph.outputs) {
        if (produced_values.find(output) == produced_values.end()) {
            return graph_detail::graph_error("Graph '" + graph.name + "' output " + std::to_string(output) + " is never produced");
        }
    }
    for (std::size_t index = 0; index < graph.steps.size(); ++index) {
        const GraphStep& step = graph.steps[index];
        if (value_ids.find(step.valueId) == value_ids.end()) {
            return graph_detail::graph_error("Graph '" + graph.name + "' step #" + std::to_string(index) + " references missing value " + std::to_string(step.valueId));
        }
        if (step.opIndex && *step.opIndex >= graph.nodes.size()) {
            return graph_detail::graph_error("Graph '" + graph.name + "' step #" + std::to_string(index) + " references missing node " + std::to_string(*step.opIndex));
        }
        if ((step.kind == GraphStepKind::ExecuteOp || step.kind == GraphStepKind::DispatchDeviceOp) && !step.opIndex) {
            return graph_detail::graph_error("Graph '" + graph.name + "' step #" + std::to_string(index) + " must reference a node");
        }
    }
    return std::nullopt;
}

std::string graphModuleSummary(const GraphModule& module) {
    std::ostringstream out;
    out << "graph=layers:" << module.layers.size() << " functions:" << module.functions.size() << " skipped:" << module.skipped.size();
    return out.str();
}

std::string graphIrToString(const GraphModule& module) {
    std::ostringstream out;
    out << graphModuleSummary(module) << '\n';
    for (const auto& graph : module.layers) {
        format_graph_body(out, graph, "graph layer ");
    }
    for (const auto& graph : module.functions) {
        format_graph_body(out, graph, "graph fn ");
    }
    for (const auto& skipped : module.skipped) {
        out << "// graph function: " << skipped.functionName << "\n"
            << "// unavailable: " << skipped.reason << '\n';
    }
    return out.str();
}
