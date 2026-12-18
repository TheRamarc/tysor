#include "graph_internal.h"

#include "ops.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace {

bool is_mir_only_expr(const MirExprPtr& expr) {
    return expr && std::holds_alternative<MirListExpr>(expr->kind);
}

std::optional<double> extract_numeric_constant(const MirExprPtr& expr) {
    if (!expr) {
        return std::nullopt;
    }
    if (const auto* constant = std::get_if<MirConstantExpr>(&expr->kind)) {
        if (const auto* f = std::get_if<double>(&constant->value.value)) {
            return *f;
        }
        if (const auto* i = std::get_if<std::int64_t>(&constant->value.value)) {
            return static_cast<double>(*i);
        }
        return std::nullopt;
    }
    if (const auto* binary = std::get_if<MirBinaryExpr>(&expr->kind)) {
        if (binary->op == MirBinaryOp::Sub) {
            auto lhs = extract_numeric_constant(binary->lhs);
            auto rhs = extract_numeric_constant(binary->rhs);
            if (lhs && rhs) {
                return *lhs - *rhs;
            }
        }
    }
    return std::nullopt;
}

std::optional<Diagnostic> extract_tensor_literal(
    const MirExprPtr& expr,
    std::vector<std::int64_t>& shape,
    std::vector<MirValue>& flat_values
) {
    if (!expr) {
        return graph_detail::graph_error("tensor() expected a list literal argument");
    }
    if (const auto* list = std::get_if<MirListExpr>(&expr->kind)) {
        if (list->elements.empty()) {
            return graph_detail::graph_error("tensor() cannot be constructed from an empty list");
        }
        shape.push_back(static_cast<std::int64_t>(list->elements.size()));
        const bool expect_nested = std::holds_alternative<MirListExpr>(list->elements.front()->kind);
        std::vector<std::int64_t> expected_subshape;
        for (std::size_t idx = 0; idx < list->elements.size(); ++idx) {
            const MirExprPtr& element = list->elements[idx];
            if (expect_nested) {
                if (!element || !std::holds_alternative<MirListExpr>(element->kind)) {
                    return graph_detail::graph_error("tensor() nested lists must have uniform depth");
                }
                std::vector<std::int64_t> subshape;
                if (auto diagnostic = extract_tensor_literal(element, subshape, flat_values)) {
                    return diagnostic;
                }
                if (idx == 0) {
                    expected_subshape = std::move(subshape);
                } else if (subshape != expected_subshape) {
                    return graph_detail::graph_error("tensor() nested lists must have rectangular shape");
                }
            } else {
                if (element && std::holds_alternative<MirListExpr>(element->kind)) {
                    return graph_detail::graph_error("tensor() nested lists must have uniform depth");
                }
                auto number = extract_numeric_constant(element);
                if (!number) {
                    return graph_detail::graph_error("tensor() elements must be numeric constants");
                }
                flat_values.push_back(MirValue::floatValue(*number));
            }
        }
        if (expect_nested) {
            shape.insert(shape.end(), expected_subshape.begin(), expected_subshape.end());
        }
        return std::nullopt;
    }
    return graph_detail::graph_error(
        "tensor() expects a numeric list literal such as tensor([[1.0, 2.0], [3.0, 4.0]])"
    );
}

template <typename MirCallableT>
class GraphBuilder {
public:
    GraphBuilder(const MirCallableT& callable, bool is_layer)
        : callable_(callable), isLayer_(is_layer) {}

    GraphResult build() {
        Graph graph;
        graph.name = callable_.name;
        graph.returnType = callable_.returnType;
        graph.isLayer = isLayer_;

        for (const auto& param : callable_.params) {
            graph_detail::append_value(graph, param.first, param.second, true);
            graph.inputs.push_back(graph.values.back().id);
        }

        for (const auto& stmt : callable_.body) {
            if (const auto* decl = std::get_if<MirVarDeclStmt>(&stmt.kind)) {
                if (is_mir_only_expr(decl->value)) {
                    continue;
                }
                if (!decl->hasValue || !decl->value) {
                    return graph_detail::graph_error("Graph builder expected value");
                }
                TYSOR_ASSIGN_OR_RETURN(std::size_t valueId, lower_expr(decl->value, graph));
                graph.namedValues[decl->name] = valueId;
                graph.values[valueId].name = decl->name;
            } else if (const auto* assign = std::get_if<MirAssignStmt>(&stmt.kind)) {
                if (is_mir_only_expr(assign->value)) {
                    continue;
                }
                TYSOR_ASSIGN_OR_RETURN(std::size_t valueId, lower_expr(assign->value, graph));
                graph.namedValues[assign->name] = valueId;
                graph.values[valueId].name = assign->name;
            } else if (const auto* ret = std::get_if<MirReturnStmt>(&stmt.kind)) {
                if (ret->value && ret->value->type.kind == MirTypeKind::None) {
                    if (!std::holds_alternative<MirConstantExpr>(ret->value->kind)) {
                        TYSOR_ASSIGN_OR_RETURN(std::size_t valueId, lower_expr(ret->value, graph));
                        (void)valueId;
                    }
                    continue;
                }
                TYSOR_ASSIGN_OR_RETURN(std::size_t output_id, lower_expr(ret->value, graph));
                graph.outputs.push_back(output_id);
            } else if (const auto* expr_stmt = std::get_if<MirExprStmt>(&stmt.kind)) {
                if (is_mir_only_expr(expr_stmt->value)) {
                    continue;
                }
                TYSOR_ASSIGN_OR_RETURN(std::size_t valueId, lower_expr(expr_stmt->value, graph));
                (void)valueId;
            } else {
                return graph_detail::graph_error("Graph builder currently supports straight-line statements only");
            }
        }

        TYSOR_RETURN_IF_ERROR(validateGraph(graph));
        return graph;
    }

private:
    const MirCallableT& callable_;
    bool isLayer_ = false;

    std::variant<std::size_t, Diagnostic> lowerConstantExpr(const MirConstantExpr& constant, const MirType& type, Graph& graph) const {
        const std::size_t output = graph_detail::append_value(graph, std::string{}, type, false);
        GraphNode node{
            GraphNodeKind::Constant,
            output,
            std::string{},
            std::nullopt,
            MirBinaryOp::Add,
            constant.value,
            {},
        };
        TYSOR_RETURN_IF_ERROR(graph_detail::append_node(graph, std::move(node)));
        return output;
    }

    std::variant<std::size_t, Diagnostic> lowerVarExpr(const MirVarExpr& var, const Graph& graph) const {
        return lookup_named_value(var.symbol, graph);
    }

    std::variant<std::size_t, Diagnostic> lowerBinaryExpr(const MirBinaryExpr& binary, const MirType& type, Graph& graph) const {
        TYSOR_ASSIGN_OR_RETURN(std::size_t lhs, lower_expr(binary.lhs, graph));
        TYSOR_ASSIGN_OR_RETURN(std::size_t rhs, lower_expr(binary.rhs, graph));
        const std::size_t output = graph_detail::append_value(graph, std::string{}, type, false);
        GraphNode node{
            GraphNodeKind::Binary,
            output,
            std::string{},
            std::nullopt,
            binary.op,
            MirValue::none(),
            {lhs, rhs},
        };
        TYSOR_RETURN_IF_ERROR(graph_detail::append_node(graph, std::move(node)));
        return output;
    }

    std::variant<std::size_t, Diagnostic> lowerCallExpr(const MirCallExpr& call, const MirType& type, Graph& graph) const {
        if (identifiesOp(call.callee, OpId::Tensor)) {
            if (call.args.size() != 1) {
                return graph_detail::graph_error("tensor() expects exactly 1 list argument");
            }
            std::vector<std::int64_t> shape;
            std::vector<MirValue> flat_values;
            TYSOR_RETURN_IF_ERROR(extract_tensor_literal(call.args[0].value, shape, flat_values));
            std::vector<GraphDim> dims;
            dims.reserve(shape.size());
            for (const std::int64_t dim : shape) {
                dims.push_back(GraphDim::known(dim));
            }
            MirType tensor_mir_type = type;
            if (tensor_mir_type.kind != MirTypeKind::Tensor) {
                tensor_mir_type = MirType::tensor("float32", std::nullopt, static_cast<int>(shape.size()));
            } else if (!tensor_mir_type.tensorDtype) {
                tensor_mir_type.tensorDtype = std::string("float32");
            }
            const std::size_t output = graph_detail::append_value(graph, std::string{}, tensor_mir_type, false);
            graph.values[output].tensorType = GraphTensorType{
                tensor_mir_type.tensorDtype.value_or("float32"),
                std::move(dims),
                true,
            };
            GraphNode node{
                GraphNodeKind::LibraryCall,
                output,
                call.callee,
                graph_detail::graph_op_id_name(call.callee),
                MirBinaryOp::Add,
                MirValue::listValue(std::move(flat_values)),
                {},
            };
            TYSOR_RETURN_IF_ERROR(graph_detail::append_node(graph, std::move(node)));
            return output;
        }
        std::vector<std::size_t> inputs;
        for (const auto& arg : call.args) {
            TYSOR_ASSIGN_OR_RETURN(std::size_t lowered, lower_expr(arg.value, graph));
            inputs.push_back(lowered);
        }
        const std::size_t output = graph_detail::append_value(graph, std::string{}, type, false);
        const bool is_ctor = type.kind == MirTypeKind::Callable || isCallableLibraryOp(call.callee);
        GraphNodeKind kind = is_ctor
            ? GraphNodeKind::LibraryCtor
            : (isPrimitiveTensorOp(call.callee) ? GraphNodeKind::PrimitiveCall : GraphNodeKind::LibraryCall);
        GraphNode node{
            kind,
            output,
            call.callee,
            graph_detail::graph_op_id_name(call.callee),
            MirBinaryOp::Add,
            MirValue::none(),
            std::move(inputs),
        };
        TYSOR_RETURN_IF_ERROR(graph_detail::append_node(graph, std::move(node)));
        return output;
    }

    std::variant<std::size_t, Diagnostic> lowerApplyExpr(const MirApplyExpr& apply, const MirType& type, Graph& graph) const {
        std::vector<std::size_t> inputs;
        TYSOR_ASSIGN_OR_RETURN(std::size_t callee, lower_expr(apply.callee, graph));
        inputs.push_back(callee);
        for (const auto& arg : apply.args) {
            TYSOR_ASSIGN_OR_RETURN(std::size_t lowered, lower_expr(arg.value, graph));
            inputs.push_back(lowered);
        }
        if (inputs.size() == 2) {
            TYSOR_ASSIGN_OR_RETURN(const auto lowered_output,
                                   graph_detail::try_lower_linear_apply(graph, inputs[0], inputs[1], type));
            if (lowered_output) {
                return *lowered_output;
            }
        }
        const std::size_t output = graph_detail::append_value(graph, std::string{}, type, false);
        GraphNode node{
            GraphNodeKind::Apply,
            output,
            std::string{},
            std::nullopt,
            MirBinaryOp::Add,
            MirValue::none(),
            std::move(inputs),
        };
        TYSOR_RETURN_IF_ERROR(graph_detail::append_node(graph, std::move(node)));
        return output;
    }

    std::variant<std::size_t, Diagnostic> lower_expr(const MirExprPtr& expr, Graph& graph) const {
        if (!expr) {
            return graph_detail::graph_error("Graph builder expected expression");
        }
        if (const auto* constant = std::get_if<MirConstantExpr>(&expr->kind)) {
            return lowerConstantExpr(*constant, expr->type, graph);
        }
        if (const auto* var = std::get_if<MirVarExpr>(&expr->kind)) {
            return lowerVarExpr(*var, graph);
        }
        if (const auto* binary = std::get_if<MirBinaryExpr>(&expr->kind)) {
            return lowerBinaryExpr(*binary, expr->type, graph);
        }
        if (const auto* call = std::get_if<MirCallExpr>(&expr->kind)) {
            return lowerCallExpr(*call, expr->type, graph);
        }
        if (const auto* apply = std::get_if<MirApplyExpr>(&expr->kind)) {
            return lowerApplyExpr(*apply, expr->type, graph);
        }
        if (std::holds_alternative<MirListExpr>(expr->kind)) {
            return graph_detail::graph_error("Graph builder does not support list expressions yet");
        }
        return graph_detail::graph_error("Graph builder does not support this FE expression kind yet");
    }

    std::variant<std::size_t, Diagnostic> lookup_named_value(const std::string& name, const Graph& graph) const {
        auto found = graph.namedValues.find(name);
        if (found == graph.namedValues.end()) {
            return graph_detail::graph_error("Graph builder could not resolve symbol '" + name + "'");
        }
        return found->second;
    }
};

} // namespace

GraphResult buildGraphFunction(const MirFunction& function) {
    return GraphBuilder<MirFunction>(function, false).build();
}

GraphResult buildGraphLayer(const MirLayer& layer) {
    return GraphBuilder<MirLayer>(layer, true).build();
}

std::variant<GraphModule, Diagnostic> buildGraphModule(const MirModule& module) {
    GraphModule graph_module;
    for (const auto& layer : module.layers) {
        auto graph = buildGraphLayer(layer);
        if (const auto* diagnostic = std::get_if<Diagnostic>(&graph)) {
            graph_module.skipped.push_back(GraphBuildSkipped{layer.name, diagnostic->message, *diagnostic});
            continue;
        }
        graph_module.layers.push_back(std::get<Graph>(std::move(graph)));
    }
    for (const auto& function : module.functions) {
        auto graph = buildGraphFunction(function);
        if (const auto* diagnostic = std::get_if<Diagnostic>(&graph)) {
            graph_module.skipped.push_back(GraphBuildSkipped{function.name, diagnostic->message, *diagnostic});
            continue;
        }
        graph_module.functions.push_back(std::get<Graph>(std::move(graph)));
    }
    return graph_module;
}
