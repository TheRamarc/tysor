#include "graph_internal.h"

#include "ops.h"

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <sstream>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace {

using graph_detail::graph_error;

std::string trim_copy(const std::string& value) {
    const auto first = std::find_if_not(value.begin(), value.end(), [](unsigned char ch) {
        return std::isspace(ch) != 0;
    });
    const auto last = std::find_if_not(value.rbegin(), value.rend(), [](unsigned char ch) {
        return std::isspace(ch) != 0;
    }).base();
    if (first >= last) {
        return std::string{};
    }
    return std::string(first, last);
}

std::vector<std::string> split_shape_parts(const std::string& value) {
    std::vector<std::string> parts;
    int bracket_depth = 0;
    std::size_t start = 0;
    for (std::size_t index = 0; index < value.size(); ++index) {
        const char ch = value[index];
        if (ch == '[' || ch == '(') {
            ++bracket_depth;
        } else if (ch == ']' || ch == ')') {
            --bracket_depth;
        } else if (ch == ',' && bracket_depth == 0) {
            parts.push_back(trim_copy(value.substr(start, index - start)));
            start = index + 1;
        }
    }
    parts.push_back(trim_copy(value.substr(start)));
    return parts;
}

std::optional<std::int64_t> parse_int_literal(const std::string& value) {
    if (value.empty()) {
        return std::nullopt;
    }
    char* end = nullptr;
    const long long parsed = std::strtoll(value.c_str(), &end, 10);
    if (end == value.c_str() || *end != '\0') {
        return std::nullopt;
    }
    return static_cast<std::int64_t>(parsed);
}

GraphDim parse_shape_dim(const std::string& value) {
    const std::string trimmed = trim_copy(value);
    if (trimmed.empty() || trimmed == "?" || trimmed == "_") {
        return GraphDim::unknown();
    }
    if (auto parsed = parse_int_literal(trimmed)) {
        return GraphDim::known(*parsed);
    }
    return GraphDim::symbolic(trimmed);
}

std::optional<std::vector<GraphDim>> parse_shape_expr(const std::string& value) {
    std::string expr = trim_copy(value);
    if (expr.empty()) {
        return std::nullopt;
    }
    if (expr.front() == '[' && expr.back() == ']') {
        expr = expr.substr(1, expr.size() - 2);
    }
    const std::vector<std::string> parts = split_shape_parts(expr);
    if (parts.empty()) {
        return std::nullopt;
    }
    std::vector<GraphDim> dims;
    dims.reserve(parts.size());
    for (const auto& part : parts) {
        dims.push_back(parse_shape_dim(part));
    }
    return dims;
}

GraphTensorType unknown_tensor(std::optional<std::string> dtype = std::nullopt) {
    GraphTensorType tensor;
    tensor.dtype = std::move(dtype);
    return tensor;
}

bool same_dtype_or_unknown(const GraphTensorType& lhs, const GraphTensorType& rhs) {
    return !lhs.dtype || !rhs.dtype || *lhs.dtype == *rhs.dtype;
}

std::optional<Diagnostic> ensure_compatible_dim(
    const GraphDim& lhs,
    const GraphDim& rhs,
    const std::string& context
) {
    if (lhs.kind == GraphDimKind::Unknown || rhs.kind == GraphDimKind::Unknown) {
        return std::nullopt;
    }
    if (lhs.kind == GraphDimKind::Known && rhs.kind == GraphDimKind::Known && lhs.value != rhs.value) {
        return graph_error(context + " dimension mismatch: " + graphDimToString(lhs) + " vs " + graphDimToString(rhs));
    }
    if (lhs.kind == GraphDimKind::Symbolic && rhs.kind == GraphDimKind::Symbolic && lhs.symbol != rhs.symbol) {
        return graph_error(context + " symbolic dimension mismatch: " + lhs.symbol + " vs " + rhs.symbol);
    }
    return std::nullopt;
}

std::optional<Diagnostic> ensure_same_shape(
    const GraphTensorType& lhs,
    const GraphTensorType& rhs,
    const std::string& context
) {
    if (!same_dtype_or_unknown(lhs, rhs)) {
        return graph_error(context + " dtype mismatch: " + *lhs.dtype + " vs " + *rhs.dtype);
    }
    if (!lhs.hasKnownRank || !rhs.hasKnownRank) {
        return std::nullopt;
    }
    if (lhs.shape.size() != rhs.shape.size()) {
        return graph_error(
            context + " rank mismatch: " + std::to_string(lhs.shape.size()) +
            " vs " + std::to_string(rhs.shape.size())
        );
    }
    for (std::size_t index = 0; index < lhs.shape.size(); ++index) {
        if (auto diagnostic = ensure_compatible_dim(lhs.shape[index], rhs.shape[index], context)) {
            return diagnostic;
        }
    }
    return std::nullopt;
}

std::optional<Diagnostic> ensure_trailing_vector_broadcast(
    const GraphTensorType& tensor,
    const GraphTensorType& vector,
    const std::string& context
) {
    if (!same_dtype_or_unknown(tensor, vector)) {
        return graph_error(context + " dtype mismatch: " + *tensor.dtype + " vs " + *vector.dtype);
    }
    if (!tensor.hasKnownRank || !vector.hasKnownRank) {
        return std::nullopt;
    }
    if (tensor.shape.size() != 2 || vector.shape.size() != 1) {
        return graph_error(
            context + " rank mismatch: " + std::to_string(tensor.shape.size()) +
            " vs " + std::to_string(vector.shape.size())
        );
    }
    return ensure_compatible_dim(tensor.shape.back(), vector.shape.front(), context + " broadcast");
}

GraphDim multiply_dims(const std::vector<GraphDim>& dims) {
    if (dims.empty()) {
        return GraphDim::known(1);
    }
    std::int64_t product = 1;
    std::vector<std::string> symbolic_parts;
    for (const auto& dim : dims) {
        if (dim.kind == GraphDimKind::Unknown) {
            return GraphDim::unknown();
        }
        if (dim.kind == GraphDimKind::Known) {
            product *= dim.value;
            continue;
        }
        symbolic_parts.push_back(dim.symbol);
    }
    if (symbolic_parts.empty()) {
        return GraphDim::known(product);
    }
    std::ostringstream out;
    if (product != 1) {
        out << product << '*';
    }
    for (std::size_t index = 0; index < symbolic_parts.size(); ++index) {
        if (index != 0) {
            out << '*';
        }
        out << symbolic_parts[index];
    }
    return GraphDim::symbolic(out.str());
}

std::optional<std::int64_t> known_element_count(const GraphTensorType& tensor) {
    if (!tensor.hasKnownRank) {
        return std::nullopt;
    }
    std::int64_t product = 1;
    for (const auto& dim : tensor.shape) {
        if (dim.kind != GraphDimKind::Known) {
            return std::nullopt;
        }
        product *= dim.value;
    }
    return product;
}

GraphTensorType tensor_with_shape(const GraphTensorType& source, std::vector<GraphDim> shape) {
    GraphTensorType result;
    result.dtype = source.dtype;
    result.shape = std::move(shape);
    result.hasKnownRank = true;
    return result;
}

GraphTensorType merge_tensor_metadata(const GraphTensorType& existing, GraphTensorType inferred) {
    if (!inferred.dtype) {
        inferred.dtype = existing.dtype;
    }
    if (!inferred.hasKnownRank && existing.hasKnownRank) {
        inferred.shape = existing.shape;
        inferred.hasKnownRank = true;
    }
    return inferred;
}

std::string shape_expr_from_tensor_type(const GraphTensorType& tensor) {
    if (!tensor.hasKnownRank) {
        return std::string{};
    }
    std::ostringstream out;
    out << '[';
    for (std::size_t index = 0; index < tensor.shape.size(); ++index) {
        if (index != 0) {
            out << ", ";
        }
        out << graphDimToString(tensor.shape[index]);
    }
    out << ']';
    return out.str();
}

std::variant<std::optional<GraphTensorType>, Diagnostic> infer_binary_tensor_type(
    const Graph& graph,
    const GraphNode& node
) {
    const auto& lhs = graph.values[node.inputs[0]].tensorType;
    const auto& rhs = graph.values[node.inputs[1]].tensorType;
    if (lhs && rhs) {
        const bool supports_trailing_broadcast = node.binaryOp == MirBinaryOp::Add ||
                                                 node.binaryOp == MirBinaryOp::Sub ||
                                                 node.binaryOp == MirBinaryOp::Mul;
        if (supports_trailing_broadcast &&
            lhs->hasKnownRank && rhs->hasKnownRank && lhs->shape.size() == 2 && rhs->shape.size() == 1) {
            TYSOR_RETURN_IF_ERROR(ensure_trailing_vector_broadcast(*lhs, *rhs, "binary op"));
            return *lhs;
        }
        TYSOR_RETURN_IF_ERROR(ensure_same_shape(*lhs, *rhs, "binary op"));
        return *lhs;
    }
    if (lhs) {
        return *lhs;
    }
    if (rhs) {
        return *rhs;
    }
    return std::optional<GraphTensorType>{};
}

std::variant<std::optional<GraphTensorType>, Diagnostic> infer_matmul_tensor_type(
    const Graph& graph,
    const GraphNode& node
) {
    TYSOR_ASSIGN_OR_RETURN(const GraphTensorType lhs_tensor,
                           graph_detail::require_tensor_type(graph, node.inputs[0], "matmul lhs"));
    TYSOR_ASSIGN_OR_RETURN(const GraphTensorType rhs_tensor,
                           graph_detail::require_tensor_type(graph, node.inputs[1], "matmul rhs"));
    if (!same_dtype_or_unknown(lhs_tensor, rhs_tensor)) {
        return graph_error("matmul dtype mismatch: " + *lhs_tensor.dtype + " vs " + *rhs_tensor.dtype);
    }
    if (lhs_tensor.hasKnownRank && lhs_tensor.shape.size() != 2) {
        return graph_error("matmul lhs requires rank-2 tensor when rank is known");
    }
    if (rhs_tensor.hasKnownRank && rhs_tensor.shape.size() != 2) {
        return graph_error("matmul rhs requires rank-2 tensor when rank is known");
    }
    if (lhs_tensor.hasKnownRank && rhs_tensor.hasKnownRank) {
        TYSOR_RETURN_IF_ERROR(ensure_compatible_dim(lhs_tensor.shape[1], rhs_tensor.shape[0], "matmul inner"));
        return tensor_with_shape(lhs_tensor, {lhs_tensor.shape[0], rhs_tensor.shape[1]});
    }
    return unknown_tensor(lhs_tensor.dtype ? lhs_tensor.dtype : rhs_tensor.dtype);
}

std::variant<std::optional<GraphTensorType>, Diagnostic> infer_reshape_tensor_type(
    const Graph& graph,
    const GraphNode& node
) {
    TYSOR_ASSIGN_OR_RETURN(const GraphTensorType input_tensor,
                           graph_detail::require_tensor_type(graph, node.inputs[0], "reshape input"));
    std::vector<GraphDim> shape;
    shape.reserve(node.inputs.size() - 1);
    for (std::size_t index = 1; index < node.inputs.size(); ++index) {
        auto dim = graph_detail::constant_int_value(graph, node.inputs[index]);
        if (!dim) {
            return graph_error("reshape dimensions must be compile-time integer constants in Graph IR");
        }
        shape.push_back(GraphDim::known(*dim));
    }
    const auto input_count = known_element_count(input_tensor);
    const auto output_count = known_element_count(tensor_with_shape(input_tensor, shape));
    if (input_count && output_count && *input_count != *output_count) {
        return graph_error(
            "reshape element count mismatch: " + std::to_string(*input_count) +
            " vs " + std::to_string(*output_count)
        );
    }
    return tensor_with_shape(input_tensor, std::move(shape));
}

std::variant<std::optional<GraphTensorType>, Diagnostic> infer_transpose_tensor_type(
    const Graph& graph,
    const GraphNode& node
) {
    TYSOR_ASSIGN_OR_RETURN(GraphTensorType tensor,
                           graph_detail::require_tensor_type(graph, node.inputs[0], "transpose input"));
    if (!tensor.hasKnownRank) {
        return tensor;
    }
    if (tensor.shape.size() != 2) {
        return graph_error("transpose currently requires rank-2 tensor when rank is known");
    }
    std::swap(tensor.shape[0], tensor.shape[1]);
    return tensor;
}

std::variant<std::optional<GraphTensorType>, Diagnostic> infer_reduce_tensor_type(
    const Graph& graph,
    const GraphNode& node
) {
    TYSOR_ASSIGN_OR_RETURN(const GraphTensorType input_tensor,
                           graph_detail::require_tensor_type(graph, node.inputs[0], node.op + " input"));
    if (node.inputs.size() == 1) {
        return tensor_with_shape(input_tensor, {GraphDim::known(1)});
    }
    auto axis = graph_detail::constant_int_value(graph, node.inputs[1]);
    if (!axis) {
        return graph_error(node.op + " axis must be a compile-time integer constant in Graph IR");
    }
    if (!input_tensor.hasKnownRank) {
        return unknown_tensor(input_tensor.dtype);
    }
    if (*axis < 0 || static_cast<std::size_t>(*axis) >= input_tensor.shape.size()) {
        return graph_error(node.op + " axis " + std::to_string(*axis) + " is out of range for rank " + std::to_string(input_tensor.shape.size()));
    }
    std::vector<GraphDim> shape;
    shape.reserve(input_tensor.shape.size() - 1);
    for (std::size_t index = 0; index < input_tensor.shape.size(); ++index) {
        if (index != static_cast<std::size_t>(*axis)) {
            shape.push_back(input_tensor.shape[index]);
        }
    }
    if (shape.empty()) {
        shape.push_back(GraphDim::known(1));
    }
    return tensor_with_shape(input_tensor, std::move(shape));
}

std::variant<std::optional<GraphTensorType>, Diagnostic> infer_cross_entropy_tensor_type(
    const Graph& graph,
    const GraphNode& node
) {
    TYSOR_ASSIGN_OR_RETURN(const GraphTensorType logits_tensor,
                           graph_detail::require_tensor_type(graph, node.inputs[0], "cross_entropy logits"));
    TYSOR_ASSIGN_OR_RETURN(const GraphTensorType target_tensor,
                           graph_detail::require_tensor_type(graph, node.inputs[1], "cross_entropy target"));
    TYSOR_RETURN_IF_ERROR(ensure_same_shape(logits_tensor, target_tensor, "cross_entropy"));
    if (!logits_tensor.hasKnownRank) {
        return unknown_tensor(logits_tensor.dtype);
    }
    std::vector<GraphDim> prefix;
    if (logits_tensor.shape.size() > 1) {
        prefix.assign(logits_tensor.shape.begin(), logits_tensor.shape.end() - 1);
    }
    return tensor_with_shape(logits_tensor, {multiply_dims(prefix), GraphDim::known(1)});
}

std::variant<std::optional<GraphTensorType>, Diagnostic> infer_flatten_heads_tensor_type(
    const Graph& graph,
    const GraphNode& node
) {
    TYSOR_ASSIGN_OR_RETURN(const GraphTensorType input_tensor,
                           graph_detail::require_tensor_type(graph, node.inputs[0], "flatten_heads input"));
    if (!input_tensor.hasKnownRank || input_tensor.shape.size() < 3) {
        return input_tensor;
    }
    std::vector<GraphDim> shape(input_tensor.shape.begin(), input_tensor.shape.end() - 2);
    shape.push_back(multiply_dims({input_tensor.shape[input_tensor.shape.size() - 2], input_tensor.shape.back()}));
    return tensor_with_shape(input_tensor, std::move(shape));
}

std::variant<std::optional<GraphTensorType>, Diagnostic> infer_repeat_kv_tensor_type(
    const Graph& graph,
    const GraphNode& node
) {
    TYSOR_ASSIGN_OR_RETURN(GraphTensorType tensor,
                           graph_detail::require_tensor_type(graph, node.inputs[0], "repeat_kv input"));
    auto repeats = graph_detail::constant_int_value(graph, node.inputs[1]);
    if (!repeats) {
        return graph_error("repeat_kv repeats must be a compile-time integer constant in Graph IR");
    }
    if (*repeats <= 0) {
        return graph_error("repeat_kv repeats must be positive");
    }
    if (!tensor.hasKnownRank) {
        return tensor;
    }
    if (tensor.shape.size() < 2) {
        return graph_error("repeat_kv expects rank >= 2 when rank is known");
    }
    GraphDim& heads = tensor.shape[1];
    if (heads.kind == GraphDimKind::Known) {
        heads.value *= *repeats;
    } else if (heads.kind == GraphDimKind::Symbolic) {
        heads.symbol += "*" + std::to_string(*repeats);
    }
    return tensor;
}

std::optional<Diagnostic> validate_last_dim(
    const GraphTensorType& tensor,
    std::int64_t expected,
    const std::string& context
) {
    if (!tensor.hasKnownRank || tensor.shape.empty()) {
        return std::nullopt;
    }
    const GraphDim& last = tensor.shape.back();
    if (last.kind == GraphDimKind::Known && last.value != expected) {
        return graph_error(context + " expected last dimension " + std::to_string(expected) + " but got " + std::to_string(last.value));
    }
    return std::nullopt;
}

std::variant<std::optional<GraphTensorType>, Diagnostic> infer_embedding_apply_tensor_type(
    const Graph& graph,
    const GraphNode& ctor,
    const GraphTensorType& input
) {
    if (ctor.inputs.size() < 2) {
        return graph_error("Embedding constructor requires num_embeddings and embedding_dim for graph shape inference");
    }
    auto embedding_dim = graph_detail::constant_int_value(graph, ctor.inputs[1]);
    if (!embedding_dim) {
        return graph_error("Embedding embedding_dim must be a compile-time integer constant in Graph IR");
    }
    if (!input.hasKnownRank) {
        return unknown_tensor(input.dtype);
    }
    std::vector<GraphDim> shape = input.shape;
    shape.push_back(GraphDim::known(*embedding_dim));
    return tensor_with_shape(input, std::move(shape));
}

bool is_shape_preserving_callable(const std::string& op) {
    return op == "SiLU" || op == "GELU" || op == "Tanh" || op == "Sigmoid" ||
           op == "Softmax" || op == "Dropout" || op == "RMSNorm";
}

std::variant<std::optional<GraphTensorType>, Diagnostic> infer_apply_tensor_type(
    const Graph& graph,
    const GraphNode& node
) {
    TYSOR_ASSIGN_OR_RETURN(const GraphTensorType input_tensor,
                           graph_detail::require_tensor_type(graph, node.inputs[1], "apply input"));
    const GraphNode* ctor = graph_detail::producer_node(graph, node.inputs[0]);
    if (ctor == nullptr || ctor->kind != GraphNodeKind::LibraryCtor) {
        return input_tensor;
    }
    if (ctor->op == "linear") {
        return graph_detail::infer_linear_apply_tensor_type(graph, *ctor, input_tensor);
    }
    if (ctor->op == "Embedding") {
        return infer_embedding_apply_tensor_type(graph, *ctor, input_tensor);
    }
    if (is_shape_preserving_callable(ctor->op)) {
        return input_tensor;
    }
    return input_tensor;
}

std::variant<std::optional<GraphTensorType>, Diagnostic> infer_library_call_tensor_type(
    const Graph& graph,
    const GraphNode& node
) {
    if (node.op == "reshape") {
        return infer_reshape_tensor_type(graph, node);
    }
    if (node.op == "transpose") {
        return infer_transpose_tensor_type(graph, node);
    }
    if (node.op == "sum" || node.op == "mean") {
        return infer_reduce_tensor_type(graph, node);
    }
    if (node.op == "cross_entropy") {
        return infer_cross_entropy_tensor_type(graph, node);
    }
    if (node.op == "flatten_heads") {
        return infer_flatten_heads_tensor_type(graph, node);
    }
    if (node.op == "repeat_kv") {
        return infer_repeat_kv_tensor_type(graph, node);
    }
    if (node.op == "tensor") {
        return std::optional<GraphTensorType>{};
    }
    if (node.op == "zeros" || node.op == "ones" || node.op == "randn") {
        std::vector<GraphDim> dims;
        dims.reserve(node.inputs.size());
        for (const std::size_t input_id : node.inputs) {
            auto dim = graph_detail::constant_int_value(graph, input_id);
            if (!dim) {
                dims.push_back(GraphDim::unknown());
                continue;
            }
            if (*dim <= 0) {
                return graph_error(node.op + " dimensions must be positive");
            }
            dims.push_back(GraphDim::known(*dim));
        }
        return GraphTensorType{std::string("float32"), std::move(dims), true};
    }
    if (node.inputs.empty()) {
        return std::optional<GraphTensorType>{};
    }
    if (!node.opId && !node.resolvedOp &&
        graph.values[node.output].type.kind == MirTypeKind::None) {
        return std::optional<GraphTensorType>{};
    }
    TYSOR_ASSIGN_OR_RETURN(GraphTensorType input_tensor,
                           graph_detail::require_tensor_type(graph, node.inputs[0], node.op + " input"));
    if (node.op == "rms_norm" && node.inputs.size() > 1) {
        if (auto hidden = graph_detail::constant_int_value(graph, node.inputs[1])) {
            TYSOR_RETURN_IF_ERROR(validate_last_dim(input_tensor, *hidden, "rms_norm input"));
        }
    }
    if (node.op == "rope" && node.inputs.size() > 1) {
        if (auto head_dim = graph_detail::constant_int_value(graph, node.inputs[1])) {
            TYSOR_RETURN_IF_ERROR(validate_last_dim(input_tensor, *head_dim, "rope input"));
        }
    }
    return input_tensor;
}

std::variant<std::optional<GraphTensorType>, Diagnostic> infer_node_tensor_type(
    const Graph& graph,
    const GraphNode& node
) {
    if (node.kind == GraphNodeKind::Constant || node.kind == GraphNodeKind::LibraryCtor) {
        return std::optional<GraphTensorType>{};
    }
    if (node.kind == GraphNodeKind::Binary) {
        return infer_binary_tensor_type(graph, node);
    }
    if (node.kind == GraphNodeKind::PrimitiveCall) {
        if (node.op == "matmul") {
            return infer_matmul_tensor_type(graph, node);
        }
        if (node.op == "print" || (node.opId && *node.opId == "Print")) {
            return std::optional<GraphTensorType>{};
        }
        if (node.inputs.empty()) {
            return std::optional<GraphTensorType>{};
        }
        TYSOR_ASSIGN_OR_RETURN(GraphTensorType input_tensor,
                               graph_detail::require_tensor_type(graph, node.inputs[0], node.op + " input"));
        return input_tensor;
    }
    if (node.kind == GraphNodeKind::LibraryCall) {
        return infer_library_call_tensor_type(graph, node);
    }
    if (node.kind == GraphNodeKind::Apply) {
        return infer_apply_tensor_type(graph, node);
    }
    return std::optional<GraphTensorType>{};
}

std::optional<Diagnostic> apply_inferred_tensor_type(
    Graph& graph,
    const GraphNode& node,
    const std::optional<GraphTensorType>& inferred
) {
    if (!inferred) {
        return std::nullopt;
    }
    if (node.output >= graph.values.size()) {
        return graph_error("Node output " + std::to_string(node.output) + " does not reference a value");
    }
    GraphValue& output = graph.values[node.output];
    if (output.tensorType) {
        if (output.tensorType->dtype && inferred->dtype && *output.tensorType->dtype != *inferred->dtype) {
            return graph_error(
                "Inferred dtype for value %" + std::to_string(node.output) +
                " conflicts with frontend dtype"
            );
        }
        output.tensorType = merge_tensor_metadata(*output.tensorType, *inferred);
    } else {
        output.tensorType = *inferred;
    }
    return std::nullopt;
}

} // namespace

namespace graph_detail {

std::optional<GraphTensorType> tensor_type_from_mir_type(const MirType& type) {
    if (type.kind != MirTypeKind::Tensor) {
        return std::nullopt;
    }
    GraphTensorType tensor;
    tensor.dtype = type.tensorDtype;
    if (type.tensorShapeExpr) {
        const std::string shape_expr = trim_copy(*type.tensorShapeExpr);
        const bool looks_like_slice = type.tensorRank && shape_expr.find(':') != std::string::npos;
        if (!looks_like_slice) {
            if (auto parsed_shape = parse_shape_expr(shape_expr)) {
                tensor.shape = std::move(*parsed_shape);
                tensor.hasKnownRank = true;
                return tensor;
            }
        }
        if (type.tensorRank) {
            tensor.shape.assign(*type.tensorRank, GraphDim::unknown());
            tensor.hasKnownRank = true;
            return tensor;
        }
        if (auto parsed_shape = parse_shape_expr(shape_expr)) {
            tensor.shape = std::move(*parsed_shape);
            tensor.hasKnownRank = true;
            return tensor;
        }
    }
    if (type.tensorRank) {
        tensor.shape.assign(*type.tensorRank, GraphDim::unknown());
        tensor.hasKnownRank = true;
    }
    return tensor;
}

MirType mir_tensor_type_from_graph_tensor(const GraphTensorType& tensor) {
    std::optional<std::string> shape_expr;
    if (tensor.hasKnownRank) {
        shape_expr = shape_expr_from_tensor_type(tensor);
    }
    return MirType::tensor(
        tensor.dtype,
        shape_expr,
        tensor.hasKnownRank ? std::optional<std::size_t>{tensor.shape.size()} : std::nullopt
    );
}

std::variant<GraphTensorType, Diagnostic> require_tensor_type(
    const Graph& graph,
    std::size_t valueId,
    const std::string& label
) {
    if (valueId >= graph.values.size()) {
        return graph_error(label + " references missing value " + std::to_string(valueId));
    }
    const GraphValue& value = graph.values[valueId];
    if (!value.tensorType) {
        return graph_error(label + " must be a tensor value");
    }
    return *value.tensorType;
}

std::optional<std::int64_t> constant_int_value(const Graph& graph, std::size_t valueId) {
    for (const auto& node : graph.nodes) {
        if (node.output != valueId || node.kind != GraphNodeKind::Constant) {
            continue;
        }
        if (const auto* value = std::get_if<std::int64_t>(&node.constant.value)) {
            return *value;
        }
        return std::nullopt;
    }
    return std::nullopt;
}

std::optional<bool> constant_bool_value(const Graph& graph, std::size_t valueId) {
    for (const auto& node : graph.nodes) {
        if (node.output != valueId || node.kind != GraphNodeKind::Constant) {
            continue;
        }
        if (const auto* value = std::get_if<bool>(&node.constant.value)) {
            return *value;
        }
        return std::nullopt;
    }
    return std::nullopt;
}

const GraphNode* producer_node(const Graph& graph, std::size_t valueId) {
    auto found = std::find_if(graph.nodes.begin(), graph.nodes.end(), [&](const GraphNode& node) {
        return node.output == valueId;
    });
    return found == graph.nodes.end() ? nullptr : &*found;
}

bool has_known_dim(const GraphTensorType& tensor, std::size_t index) {
    return tensor.hasKnownRank &&
           index < tensor.shape.size() &&
           tensor.shape[index].kind == GraphDimKind::Known;
}

std::variant<std::optional<GraphTensorType>, Diagnostic> infer_linear_apply_tensor_type(
    const Graph& graph,
    const GraphNode& ctor,
    const GraphTensorType& input
) {
    if (ctor.inputs.empty()) {
        return graph_error("linear constructor requires out_features for graph shape inference");
    }
    std::optional<std::int64_t> in_features;
    std::optional<std::int64_t> out_features;
    if (ctor.inputs.size() == 1) {
        out_features = constant_int_value(graph, ctor.inputs[0]);
    } else {
        const bool second_is_bias = constant_bool_value(graph, ctor.inputs[1]).has_value();
        if (second_is_bias) {
            out_features = constant_int_value(graph, ctor.inputs[0]);
        } else {
            in_features = constant_int_value(graph, ctor.inputs[0]);
            out_features = constant_int_value(graph, ctor.inputs[1]);
        }
    }
    if (!out_features) {
        return graph_error("linear out_features must be a compile-time integer constant in Graph IR");
    }
    if (in_features) {
        TYSOR_RETURN_IF_ERROR(validate_last_dim(input, *in_features, "linear input"));
    }
    if (!input.hasKnownRank || input.shape.empty()) {
        return unknown_tensor(input.dtype);
    }
    std::vector<GraphDim> shape = input.shape;
    shape.back() = GraphDim::known(*out_features);
    return tensor_with_shape(input, std::move(shape));
}

std::variant<std::optional<GraphTensorType>, Diagnostic> infer_and_apply_node_tensor_type(
    Graph& graph,
    const GraphNode& node
) {
    TYSOR_ASSIGN_OR_RETURN(auto inferred, infer_node_tensor_type(graph, node));
    TYSOR_RETURN_IF_ERROR(apply_inferred_tensor_type(graph, node, inferred));
    return inferred;
}

std::optional<std::string> graph_op_id_name(const std::string& name) {
    auto id = lookupOpId(name);
    if (!id) {
        return std::nullopt;
    }
    return std::string(opIdName(*id));
}

} // namespace graph_detail
