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

bool is_frontend_only_expr(const FeExprPtr& expr) {
    return expr && std::holds_alternative<FeListExpr>(expr->kind);
}

std::optional<double> extract_numeric_constant(const FeExprPtr& expr) {
    if (!expr) {
        return std::nullopt;
    }
    if (const auto* constant = std::get_if<FeConstantExpr>(&expr->kind)) {
        if (const auto* f = std::get_if<double>(&constant->value.value)) {
            return *f;
        }
        if (const auto* i = std::get_if<std::int64_t>(&constant->value.value)) {
            return static_cast<double>(*i);
        }
        return std::nullopt;
    }
    if (const auto* binary = std::get_if<FeBinaryExpr>(&expr->kind)) {
        if (binary->op == FeBinaryOp::Sub) {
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
    const FeExprPtr& expr,
    std::vector<std::int64_t>& shape,
    std::vector<FeValue>& flat_values
) {
    if (!expr) {
        return graph_detail::graph_error("tensor() expected a list literal argument");
    }
    if (const auto* list = std::get_if<FeListExpr>(&expr->kind)) {
        if (list->elements.empty()) {
            return graph_detail::graph_error("tensor() cannot be constructed from an empty list");
        }
        shape.push_back(static_cast<std::int64_t>(list->elements.size()));
        const bool expect_nested = std::holds_alternative<FeListExpr>(list->elements.front()->kind);
        std::vector<std::int64_t> expected_subshape;
        for (std::size_t idx = 0; idx < list->elements.size(); ++idx) {
            const FeExprPtr& element = list->elements[idx];
            if (expect_nested) {
                if (!element || !std::holds_alternative<FeListExpr>(element->kind)) {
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
                if (element && std::holds_alternative<FeListExpr>(element->kind)) {
                    return graph_detail::graph_error("tensor() nested lists must have uniform depth");
                }
                auto number = extract_numeric_constant(element);
                if (!number) {
                    return graph_detail::graph_error("tensor() elements must be numeric constants");
                }
                flat_values.push_back(FeValue::floatValue(*number));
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

template <typename FeCallableT>
class GraphBuilder {
public:
    GraphBuilder(const FeCallableT& callable, bool is_layer)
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
            if (const auto* decl = std::get_if<FeVarDeclStmt>(&stmt.kind)) {
                if (is_frontend_only_expr(decl->value)) {
                    continue;
                }
                if (!decl->hasValue || !decl->value) {
                    return graph_detail::graph_error("Graph builder expected value");
                }
                auto valueId = lower_expr(decl->value, graph);
                if (const auto* diagnostic = std::get_if<Diagnostic>(&valueId)) {
                    return *diagnostic;
                }
                graph.namedValues[decl->name] = std::get<std::size_t>(valueId);
                graph.values[std::get<std::size_t>(valueId)].name = decl->name;
            } else if (const auto* assign = std::get_if<FeAssignStmt>(&stmt.kind)) {
                if (is_frontend_only_expr(assign->value)) {
                    continue;
                }
                auto valueId = lower_expr(assign->value, graph);
                if (const auto* diagnostic = std::get_if<Diagnostic>(&valueId)) {
                    return *diagnostic;
                }
                graph.namedValues[assign->name] = std::get<std::size_t>(valueId);
                graph.values[std::get<std::size_t>(valueId)].name = assign->name;
            } else if (const auto* ret = std::get_if<FeReturnStmt>(&stmt.kind)) {
                auto output_id = lower_expr(ret->value, graph);
                if (const auto* diagnostic = std::get_if<Diagnostic>(&output_id)) {
                    return *diagnostic;
                }
                graph.outputs.push_back(std::get<std::size_t>(output_id));
            } else if (const auto* expr_stmt = std::get_if<FeExprStmt>(&stmt.kind)) {
                if (is_frontend_only_expr(expr_stmt->value)) {
                    continue;
                }
                auto valueId = lower_expr(expr_stmt->value, graph);
                if (const auto* diagnostic = std::get_if<Diagnostic>(&valueId)) {
                    return *diagnostic;
                }
            } else {
                return graph_detail::graph_error("Graph builder currently supports straight-line statements only");
            }
        }

        if (auto diagnostic = validateGraph(graph)) {
            return *diagnostic;
        }
        return graph;
    }

private:
    const FeCallableT& callable_;
    bool isLayer_ = false;

    std::variant<std::size_t, Diagnostic> lowerConstantExpr(const FeConstantExpr& constant, const FeType& type, Graph& graph) const {
        const std::size_t output = graph_detail::append_value(graph, std::string{}, type, false);
        GraphNode node{
            GraphNodeKind::Constant,
            output,
            std::string{},
            std::nullopt,
            FeBinaryOp::Add,
            constant.value,
            {},
        };
        if (auto diagnostic = graph_detail::append_node(graph, std::move(node))) {
            return *diagnostic;
        }
        return output;
    }

    std::variant<std::size_t, Diagnostic> lowerVarExpr(const FeVarExpr& var, const Graph& graph) const {
        return lookup_named_value(var.symbol, graph);
    }

    std::variant<std::size_t, Diagnostic> lowerBinaryExpr(const FeBinaryExpr& binary, const FeType& type, Graph& graph) const {
        auto lhs = lower_expr(binary.lhs, graph);
        if (const auto* diagnostic = std::get_if<Diagnostic>(&lhs)) {
            return *diagnostic;
        }
        auto rhs = lower_expr(binary.rhs, graph);
        if (const auto* diagnostic = std::get_if<Diagnostic>(&rhs)) {
            return *diagnostic;
        }
        const std::size_t output = graph_detail::append_value(graph, std::string{}, type, false);
        GraphNode node{
            GraphNodeKind::Binary,
            output,
            std::string{},
            std::nullopt,
            binary.op,
            FeValue::none(),
            {std::get<std::size_t>(lhs), std::get<std::size_t>(rhs)},
        };
        if (auto diagnostic = graph_detail::append_node(graph, std::move(node))) {
            return *diagnostic;
        }
        return output;
    }

    std::variant<std::size_t, Diagnostic> lowerCallExpr(const FeCallExpr& call, const FeType& type, Graph& graph) const {
        if (identifiesOp(call.callee, OpId::Tensor)) {
            if (call.args.size() != 1) {
                return graph_detail::graph_error("tensor() expects exactly 1 list argument");
            }
            std::vector<std::int64_t> shape;
            std::vector<FeValue> flat_values;
            if (auto diagnostic = extract_tensor_literal(call.args[0].value, shape, flat_values)) {
                return *diagnostic;
            }
            std::vector<GraphDim> dims;
            dims.reserve(shape.size());
            for (const std::int64_t dim : shape) {
                dims.push_back(GraphDim::known(dim));
            }
            FeType tensor_fe_type = type;
            if (tensor_fe_type.kind != FeTypeKind::Tensor) {
                tensor_fe_type = FeType::tensor("float32", std::nullopt, static_cast<int>(shape.size()));
            } else if (!tensor_fe_type.tensorDtype) {
                tensor_fe_type.tensorDtype = std::string("float32");
            }
            const std::size_t output = graph_detail::append_value(graph, std::string{}, tensor_fe_type, false);
            graph.values[output].tensorType = GraphTensorType{
                tensor_fe_type.tensorDtype.value_or("float32"),
                std::move(dims),
                true,
            };
            GraphNode node{
                GraphNodeKind::LibraryCall,
                output,
                call.callee,
                graph_detail::graph_op_id_name(call.callee),
                FeBinaryOp::Add,
                FeValue::listValue(std::move(flat_values)),
                {},
            };
            if (auto diagnostic = graph_detail::append_node(graph, std::move(node))) {
                return *diagnostic;
            }
            return output;
        }
        std::vector<std::size_t> inputs;
        for (const auto& arg : call.args) {
            auto lowered = lower_expr(arg.value, graph);
            if (const auto* diagnostic = std::get_if<Diagnostic>(&lowered)) {
                return *diagnostic;
            }
            inputs.push_back(std::get<std::size_t>(lowered));
        }
        const std::size_t output = graph_detail::append_value(graph, std::string{}, type, false);
        const bool is_ctor = type.kind == FeTypeKind::Callable || isCallableLibraryOp(call.callee);
        GraphNodeKind kind = is_ctor
            ? GraphNodeKind::LibraryCtor
            : (isPrimitiveTensorOp(call.callee) ? GraphNodeKind::PrimitiveCall : GraphNodeKind::LibraryCall);
        GraphNode node{
            kind,
            output,
            call.callee,
            graph_detail::graph_op_id_name(call.callee),
            FeBinaryOp::Add,
            FeValue::none(),
            std::move(inputs),
        };
        if (auto diagnostic = graph_detail::append_node(graph, std::move(node))) {
            return *diagnostic;
        }
        return output;
    }

    std::variant<std::size_t, Diagnostic> lowerApplyExpr(const FeApplyExpr& apply, const FeType& type, Graph& graph) const {
        std::vector<std::size_t> inputs;
        auto callee = lower_expr(apply.callee, graph);
        if (const auto* diagnostic = std::get_if<Diagnostic>(&callee)) {
            return *diagnostic;
        }
        inputs.push_back(std::get<std::size_t>(callee));
        for (const auto& arg : apply.args) {
            auto lowered = lower_expr(arg.value, graph);
            if (const auto* diagnostic = std::get_if<Diagnostic>(&lowered)) {
                return *diagnostic;
            }
            inputs.push_back(std::get<std::size_t>(lowered));
        }
        if (inputs.size() == 2) {
            auto lowered_linear = graph_detail::try_lower_linear_apply(graph, inputs[0], inputs[1], type);
            if (const auto* diagnostic = std::get_if<Diagnostic>(&lowered_linear)) {
                return *diagnostic;
            }
            if (const auto lowered_output = std::get<std::optional<std::size_t>>(lowered_linear)) {
                return *lowered_output;
            }
        }
        const std::size_t output = graph_detail::append_value(graph, std::string{}, type, false);
        GraphNode node{
            GraphNodeKind::Apply,
            output,
            std::string{},
            std::nullopt,
            FeBinaryOp::Add,
            FeValue::none(),
            std::move(inputs),
        };
        if (auto diagnostic = graph_detail::append_node(graph, std::move(node))) {
            return *diagnostic;
        }
        return output;
    }

    std::variant<std::size_t, Diagnostic> lower_expr(const FeExprPtr& expr, Graph& graph) const {
        if (!expr) {
            return graph_detail::graph_error("Graph builder expected expression");
        }
        if (const auto* constant = std::get_if<FeConstantExpr>(&expr->kind)) {
            return lowerConstantExpr(*constant, expr->type, graph);
        }
        if (const auto* var = std::get_if<FeVarExpr>(&expr->kind)) {
            return lowerVarExpr(*var, graph);
        }
        if (const auto* binary = std::get_if<FeBinaryExpr>(&expr->kind)) {
            return lowerBinaryExpr(*binary, expr->type, graph);
        }
        if (const auto* call = std::get_if<FeCallExpr>(&expr->kind)) {
            return lowerCallExpr(*call, expr->type, graph);
        }
        if (const auto* apply = std::get_if<FeApplyExpr>(&expr->kind)) {
            return lowerApplyExpr(*apply, expr->type, graph);
        }
        if (std::holds_alternative<FeListExpr>(expr->kind)) {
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

GraphResult buildGraphFunction(const FeFunction& function) {
    return GraphBuilder<FeFunction>(function, false).build();
}

GraphResult buildGraphLayer(const FeLayer& layer) {
    return GraphBuilder<FeLayer>(layer, true).build();
}

std::variant<GraphModule, Diagnostic> buildGraphModule(const LoweredModule& module) {
    GraphModule graph_module;
    for (const auto& layer : module.layers) {
        auto graph = buildGraphLayer(layer);
        if (const auto* diagnostic = std::get_if<Diagnostic>(&graph)) {
            graph_module.skipped.push_back(GraphBuildSkipped{layer.name, diagnostic->message});
            continue;
        }
        graph_module.layers.push_back(std::get<Graph>(std::move(graph)));
    }
    for (const auto& function : module.functions) {
        auto graph = buildGraphFunction(function);
        if (const auto* diagnostic = std::get_if<Diagnostic>(&graph)) {
            graph_module.skipped.push_back(GraphBuildSkipped{function.name, diagnostic->message});
            continue;
        }
        graph_module.functions.push_back(std::get<Graph>(std::move(graph)));
    }
    return graph_module;
}
