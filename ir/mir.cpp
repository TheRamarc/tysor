#include "mir.h"

#include "ops.h"
#include "parser.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <sstream>
#include <type_traits>
#include <utility>
#include <variant>

namespace {

// --- MIR Internal Helpers ---

bool same_span(const SourceSpan& lhs, const SourceSpan& rhs) {
    return lhs.line == rhs.line && lhs.column == rhs.column;
}

bool owner_matches(const std::optional<std::string>& lhs, const std::optional<std::string>& rhs) {
    return lhs == rhs;
}

bool is_none(const MirValue& value) {
    return std::holds_alternative<std::monostate>(value.value);
}

std::variant<double, Diagnostic> as_double(const MirValue& value, const SourceSpan& span) {
    if (const auto* intValue = std::get_if<std::int64_t>(&value.value)) {
        return static_cast<double>(*intValue);
    }
    if (const auto* floatValue = std::get_if<double>(&value.value)) {
        return *floatValue;
    }
    return Diagnostic::error(DiagnosticCode::MirError, "Expected numeric constant").withSourceSpan(span);
}

std::variant<std::int64_t, Diagnostic> as_int(const MirValue& value, const SourceSpan& span) {
    if (const auto* intValue = std::get_if<std::int64_t>(&value.value)) {
        return *intValue;
    }
    return Diagnostic::error(DiagnosticCode::MirError, "Expected integer constant").withSourceSpan(span);
}

std::variant<bool, Diagnostic> as_bool(const MirValue& value, const SourceSpan& span) {
    if (const auto* boolValue = std::get_if<bool>(&value.value)) {
        return *boolValue;
    }
    return Diagnostic::error(DiagnosticCode::MirError, "Expected boolean constant").withSourceSpan(span);
}

bool is_train_config_field(const std::string& name) {
    return name == "backend" || name == "target" || name == "device" || name == "optimizer" ||
           name == "lr" || name == "learningRate" || name == "objective" || name == "iteration";
}

bool is_train_config(const Config& config) {
    return std::any_of(config.fields.begin(), config.fields.end(), [](const Field& field) {
        return field.type.base == TypeBase::Unknown &&
               (is_train_config_field(field.name) || field.name == "subtrain");
    });
}

template <typename T>
std::optional<T> pick_broadcast(const std::vector<T>& values, std::size_t index) {
    if (values.empty()) {
        return std::nullopt;
    }
    if (index < values.size()) {
        return values[index];
    }
    if (values.size() == 1) {
        return values.front();
    }
    return std::nullopt;
}

bool body_has_return(const std::vector<MirStmt>& body) {
    for (const auto& stmt : body) {
        if (std::holds_alternative<MirReturnStmt>(stmt.kind)) {
            return true;
        }
        if (const auto* if_stmt = std::get_if<MirIfStmt>(&stmt.kind)) {
            if (body_has_return(if_stmt->thenBody) || body_has_return(if_stmt->elseBody)) {
                return true;
            }
            for (const auto& branch : if_stmt->elifBodies) {
                if (body_has_return(branch.body)) {
                    return true;
                }
            }
        } else if (const auto* loop_stmt = std::get_if<MirLoopStmt>(&stmt.kind)) {
            if (body_has_return(loop_stmt->body)) {
                return true;
            }
        }
    }
    return false;
}

// --- MIR Printing Helpers ---

std::string mir_type_to_string(const MirType& type) {
    switch (type.kind) {
        case MirTypeKind::Unknown:
            return "unknown";
        case MirTypeKind::Int:
            return type.scalarDtype.value_or("int");
        case MirTypeKind::Float:
            return type.scalarDtype.value_or("float");
        case MirTypeKind::Bool:
            return "bool";
        case MirTypeKind::Str:
            return "str";
        case MirTypeKind::Tensor:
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
        case MirTypeKind::Tuple: {
            std::ostringstream out;
            out << '(';
            for (std::size_t index = 0; index < type.elements.size(); ++index) {
                if (index != 0) {
                    out << ", ";
                }
                out << mir_type_to_string(type.elements[index]);
            }
            out << ')';
            return out.str();
        }
        case MirTypeKind::List: {
            std::ostringstream out;
            out << '[';
            for (std::size_t index = 0; index < type.elements.size(); ++index) {
                if (index != 0) {
                    out << ", ";
                }
                out << mir_type_to_string(type.elements[index]);
            }
            out << ']';
            return out.str();
        }
        case MirTypeKind::Callable:
            return "callable -> " + (type.callableReturn ? mir_type_to_string(*type.callableReturn) : "void");
        case MirTypeKind::None:
            return "none";
        case MirTypeKind::Struct:
            return type.structName.value_or("struct");
        case MirTypeKind::Enum:
            return type.enumName.value_or("enum");
    }
    return "unknown";
}

std::string mir_value_to_string(const MirValue& value) {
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
            } else if constexpr (std::is_same_v<T, MirTupleValue>) {
                std::ostringstream out;
                out << '[';
                for (std::size_t index = 0; index < inner.values.size(); ++index) {
                    if (index != 0) {
                        out << ", ";
                    }
                    out << mir_value_to_string(inner.values[index]);
                }
                out << ']';
                return out.str();
            } else if constexpr (std::is_same_v<T, MirListValue>) {
                std::ostringstream out;
                out << '[';
                for (std::size_t index = 0; index < inner.values.size(); ++index) {
                    if (index != 0) {
                        out << ", ";
                    }
                    out << mir_value_to_string(inner.values[index]);
                }
                out << ']';
                return out.str();
            } else if constexpr (std::is_same_v<T, MirEnumValue>) {
                return inner.enumName + "." + inner.variantName;
            }
        },
        value.value
    );
}

std::string mir_binary_op_name(MirBinaryOp op) {
    switch (op) {
        case MirBinaryOp::Add:
            return "+";
        case MirBinaryOp::Sub:
            return "-";
        case MirBinaryOp::Mul:
            return "*";
        case MirBinaryOp::Div:
            return "/";
        case MirBinaryOp::FloorDiv:
            return "//";
        case MirBinaryOp::Eq:
            return "==";
        case MirBinaryOp::NotEq:
            return "!=";
        case MirBinaryOp::Lt:
            return "<";
        case MirBinaryOp::Gt:
            return ">";
        case MirBinaryOp::LtEq:
            return "<=";
        case MirBinaryOp::GtEq:
            return ">=";
        case MirBinaryOp::And:
            return "&&";
        case MirBinaryOp::Or:
            return "||";
        case MirBinaryOp::Not:
            return "!";
    }
    return "?";
}

void append_expr(std::ostringstream& out, const MirExprPtr& expr);

void append_args(std::ostringstream& out, const std::vector<MirCallArg>& args) {
    for (std::size_t index = 0; index < args.size(); ++index) {
        if (index != 0) {
            out << ", ";
        }
        if (args[index].name) {
            out << *args[index].name << ": ";
        }
        append_expr(out, args[index].value);
    }
}

void append_expr(std::ostringstream& out, const MirExprPtr& expr) {
    std::visit(
        [&](const auto& value) {
            using T = std::decay_t<decltype(value)>;
            if constexpr (std::is_same_v<T, MirConstantExpr>) {
                out << mir_value_to_string(value.value);
            } else if constexpr (std::is_same_v<T, MirVarExpr>) {
                out << value.symbol;
            } else if constexpr (std::is_same_v<T, MirCallExpr>) {
                out << value.callee << '(';
                append_args(out, value.args);
                out << ')';
            } else if constexpr (std::is_same_v<T, MirApplyExpr>) {
                out << "apply(";
                append_expr(out, value.callee);
                if (!value.args.empty()) {
                    out << ", ";
                    append_args(out, value.args);
                }
                out << ')';
            } else if constexpr (std::is_same_v<T, MirTupleExpr>) {
                out << '(';
                for (std::size_t index = 0; index < value.elements.size(); ++index) {
                    if (index != 0) {
                        out << ", ";
                    }
                    append_expr(out, value.elements[index]);
                }
                out << ')';
            } else if constexpr (std::is_same_v<T, MirListExpr>) {
                out << '[';
                for (std::size_t index = 0; index < value.elements.size(); ++index) {
                    if (index != 0) {
                        out << ", ";
                    }
                    append_expr(out, value.elements[index]);
                }
                out << ']';
            } else if constexpr (std::is_same_v<T, MirBinaryExpr>) {
                out << '(';
                append_expr(out, value.lhs);
                out << ' ' << mir_binary_op_name(value.op) << ' ';
                append_expr(out, value.rhs);
                out << ')';
            } else if constexpr (std::is_same_v<T, MirIfThenElseExpr>) {
                out << "if ";
                append_expr(out, value.condition);
                out << " then ";
                append_expr(out, value.thenExpr);
                out << " else ";
                append_expr(out, value.elseExpr);
            } else if constexpr (std::is_same_v<T, MirConstructExpr>) {
                out << value.structName << '(';
                for (std::size_t index = 0; index < value.fields.size(); ++index) {
                    if (index != 0) {
                        out << ", ";
                    }
                    out << value.fields[index].first << ": ";
                    append_expr(out, value.fields[index].second);
                }
                out << ')';
            } else if constexpr (std::is_same_v<T, MirFieldAccessExpr>) {
                append_expr(out, value.object);
                out << '.' << value.fieldName;
            }
        },
        expr->kind
    );
}

void append_stmt(std::ostringstream& out, const MirStmt& stmt, std::size_t indent) {
    const std::string pad(indent, ' ');
    std::visit(
        [&](const auto& value) {
            using T = std::decay_t<decltype(value)>;
            out << pad;
            if constexpr (std::is_same_v<T, MirVarDeclStmt>) {
                out  << value.name << ": "
                    << mir_type_to_string(value.type);
                if (value.hasValue && value.value) {
                    out << " = ";
                    append_expr(out, value.value);
                }
                out << '\n';
            } else if constexpr (std::is_same_v<T, MirAssignStmt>) {
                out << "assign " << value.name << " = ";
                append_expr(out, value.value);
                out << '\n';
            } else if constexpr (std::is_same_v<T, MirFieldAssignStmt>) {
                out << "assign " << value.rootVar;
                for (const auto& field : value.fieldPath) {
                    out << '.' << field;
                }
                out << " = ";
                append_expr(out, value.value);
                out << '\n';
            } else if constexpr (std::is_same_v<T, MirReturnStmt>) {
                out << "return ";
                append_expr(out, value.value);
                out << '\n';
            } else if constexpr (std::is_same_v<T, MirExprStmt>) {
                out << "expr ";
                append_expr(out, value.value);
                out << '\n';
            } else if constexpr (std::is_same_v<T, MirIfStmt>) {
                out << "if ";
                append_expr(out, value.condition);
                out << '\n';
                for (const auto& child : value.thenBody) {
                    append_stmt(out, child, indent + 2);
                }
                for (const auto& elif : value.elifBodies) {
                    out << pad << "elif ";
                    append_expr(out, elif.condition);
                    out << '\n';
                    for (const auto& child : elif.body) {
                        append_stmt(out, child, indent + 2);
                    }
                }
                if (!value.elseBody.empty()) {
                    out << pad << "else\n";
                    for (const auto& child : value.elseBody) {
                        append_stmt(out, child, indent + 2);
                    }
                }
            } else if constexpr (std::is_same_v<T, MirLoopStmt>) {
                out << "loop ";
                if (value.isRange) {
                    if (value.iterVar) {
                        out << *value.iterVar << " = ";
                    }
                    append_expr(out, value.rangeStart);
                    out << " to ";
                    append_expr(out, value.rangeEnd);
                } else {
                    append_expr(out, value.condition);
                }
                out << '\n';
                for (const auto& child : value.body) {
                    append_stmt(out, child, indent + 2);
                }
            } else if constexpr (std::is_same_v<T, MirBreakStmt>) {
                out << "break\n";
            }
        },
        stmt.kind
    );
}

} // namespace

// --- MIR Type, Value & Expr Factories ---

MirType MirType::unknown() {
    MirType type;
    type.kind = MirTypeKind::Unknown;
    return type;
}

MirType MirType::intType() {
    MirType type;
    type.kind = MirTypeKind::Int;
    return type;
}

MirType MirType::int16() {
    MirType type = intType();
    type.scalarDtype = "int16";
    return type;
}

MirType MirType::int32() {
    MirType type = intType();
    type.scalarDtype = "int32";
    return type;
}

MirType MirType::int64() {
    MirType type = intType();
    type.scalarDtype = "int64";
    return type;
}

MirType MirType::floatType() {
    MirType type;
    type.kind = MirTypeKind::Float;
    return type;
}

MirType MirType::float16() {
    MirType type = floatType();
    type.scalarDtype = "float16";
    return type;
}

MirType MirType::float32() {
    MirType type = floatType();
    type.scalarDtype = "float32";
    return type;
}

MirType MirType::float64() {
    MirType type = floatType();
    type.scalarDtype = "float64";
    return type;
}

MirType MirType::strType() {
    MirType type;
    type.kind = MirTypeKind::Str;
    return type;
}

MirType MirType::boolType() {
    MirType type;
    type.kind = MirTypeKind::Bool;
    return type;
}

MirType MirType::tensor(
    std::optional<std::string> dtype,
    std::optional<std::string> shape_expr,
    std::optional<std::size_t> rank
) {
    MirType type;
    type.kind = MirTypeKind::Tensor;
    type.tensorDtype = std::move(dtype);
    type.tensorShapeExpr = std::move(shape_expr);
    type.tensorRank = rank;
    return type;
}

MirType MirType::tuple(std::vector<MirType> elements) {
    MirType type;
    type.kind = MirTypeKind::Tuple;
    type.elements = std::move(elements);
    return type;
}

MirType MirType::list(std::vector<MirType> elements) {
    MirType type;
    type.kind = MirTypeKind::List;
    type.elements = std::move(elements);
    return type;
}

MirType MirType::callable(MirType returnType) {
    MirType type;
    type.kind = MirTypeKind::Callable;
    type.callableReturn = std::make_shared<MirType>(std::move(returnType));
    return type;
}

MirType MirType::voidType() {
    return MirType{};
}

MirType MirType::none() {
    MirType type;
    type.kind = MirTypeKind::None;
    return type;
}

MirType MirType::structType(std::string name) {
    MirType type;
    type.kind = MirTypeKind::Struct;
    type.structName = std::move(name);
    return type;
}

MirType MirType::enumType(std::string name) {
    MirType type;
    type.kind = MirTypeKind::Enum;
    type.enumName = std::move(name);
    return type;
}

MirValue MirValue::none() {
    return MirValue{};
}

MirValue MirValue::intValue(std::int64_t value) {
    MirValue result;
    result.value = value;
    return result;
}

MirValue MirValue::floatValue(double value) {
    MirValue result;
    result.value = value;
    return result;
}

MirValue MirValue::boolValue(bool value) {
    MirValue result;
    result.value = value;
    return result;
}

MirValue MirValue::stringValue(std::string value) {
    MirValue result;
    result.value = std::move(value);
    return result;
}

MirValue MirValue::tupleValue(std::vector<MirValue> values) {
    MirValue result;
    result.value = MirTupleValue{std::move(values)};
    return result;
}

MirValue MirValue::listValue(std::vector<MirValue> values) {
    MirValue result;
    result.value = MirListValue{std::move(values)};
    return result;
}

MirValue MirValue::enumValue(std::string enumName, std::string variantName, std::int64_t ordinal) {
    MirValue result;
    result.value = MirEnumValue{std::move(enumName), std::move(variantName), ordinal};
    return result;
}

MirExprPtr MirExpr::constant(Arena& arena, MirValue value, MirType type) {
    auto expr = arena.allocate<MirExpr>();
    expr->type = std::move(type);
    expr->kind = MirConstantExpr{std::move(value)};
    return expr;
}

MirExprPtr MirExpr::var(Arena& arena, std::string symbol, MirType type) {
    auto expr = arena.allocate<MirExpr>();
    expr->type = std::move(type);
    expr->kind = MirVarExpr{std::move(symbol)};
    return expr;
}

MirExprPtr MirExpr::call(Arena& arena, std::string callee, std::vector<MirCallArg> args, MirType type) {
    auto expr = arena.allocate<MirExpr>();
    expr->type = std::move(type);
    expr->kind = MirCallExpr{std::move(callee), std::move(args)};
    return expr;
}

MirExprPtr MirExpr::layerCtor(Arena& arena, std::string callee, std::vector<MirCallArg> args, MirType type) {
    return MirExpr::call(arena, std::move(callee), std::move(args), std::move(type));
}

MirExprPtr MirExpr::apply(Arena& arena, MirExprPtr callee, std::vector<MirCallArg> args, MirType type) {
    auto expr = arena.allocate<MirExpr>();
    expr->type = std::move(type);
    expr->kind = MirApplyExpr{std::move(callee), std::move(args)};
    return expr;
}

MirExprPtr MirExpr::tuple(Arena& arena, std::vector<MirExprPtr> elements, MirType type) {
    auto expr = arena.allocate<MirExpr>();
    expr->type = std::move(type);
    expr->kind = MirTupleExpr{std::move(elements)};
    return expr;
}

MirExprPtr MirExpr::list(Arena& arena, std::vector<MirExprPtr> elements, MirType type) {
    auto expr = arena.allocate<MirExpr>();
    expr->type = std::move(type);
    expr->kind = MirListExpr{std::move(elements)};
    return expr;
}

MirExprPtr MirExpr::binary(Arena& arena, MirBinaryOp op, MirExprPtr lhs, MirExprPtr rhs, MirType type) {
    auto expr = arena.allocate<MirExpr>();
    expr->type = std::move(type);
    expr->kind = MirBinaryExpr{op, std::move(lhs), std::move(rhs)};
    return expr;
}

MirExprPtr MirExpr::ifThenElse(Arena& arena, MirExprPtr condition, MirExprPtr thenExpr, MirExprPtr elseExpr, MirType type) {
    auto expr = arena.allocate<MirExpr>();
    expr->type = std::move(type);
    expr->kind = MirIfThenElseExpr{std::move(condition), std::move(thenExpr), std::move(elseExpr)};
    return expr;
}

MirExprPtr MirExpr::construct(Arena& arena, std::string structName, std::vector<std::pair<std::string, MirExprPtr>> fields, MirType type) {
    auto expr = arena.allocate<MirExpr>();
    expr->type = std::move(type);
    expr->kind = MirConstructExpr{std::move(structName), std::move(fields)};
    return expr;
}

MirExprPtr MirExpr::fieldAccess(Arena& arena, MirExprPtr object, std::string fieldName, MirType type) {
    auto expr = arena.allocate<MirExpr>();
    expr->type = std::move(type);
    expr->kind = MirFieldAccessExpr{std::move(object), std::move(fieldName)};
    return expr;
}

// --- MIR Type Lowering & Printing ---

MirType lowerType(const Type& type) {
    switch (type.base) {
        case TypeBase::Unknown:
            return MirType::unknown();
        case TypeBase::Int:
            if (type.scalarDtype == "int16") {
                return MirType::int16();
            }
            if (type.scalarDtype == "int32") {
                return MirType::int32();
            }
            if (type.scalarDtype == "int64") {
                return MirType::int64();
            }
            return MirType::intType();
        case TypeBase::Float:
            if (type.scalarDtype == "float16") {
                return MirType::float16();
            }
            if (type.scalarDtype == "float32") {
                return MirType::float32();
            }
            if (type.scalarDtype == "float64") {
                return MirType::float64();
            }
            return MirType::floatType();
        case TypeBase::Bool:
            return MirType::boolType();
        case TypeBase::Str:
            return MirType::strType();
        case TypeBase::Tensor:
            return MirType::tensor(type.tensorDtype, type.tensorShapeExpr, type.tensorRank);
        case TypeBase::Tuple: {
            std::vector<MirType> elements;
            for (const auto& element : type.elements) {
                elements.push_back(lowerType(element));
            }
            return MirType::tuple(std::move(elements));
        }
        case TypeBase::List: {
            std::vector<MirType> elements;
            for (const auto& element : type.elements) {
                elements.push_back(lowerType(element));
            }
            return MirType::list(std::move(elements));
        }
        case TypeBase::Callable:
            return MirType::callable(type.callableReturn ? lowerType(*type.callableReturn)
                                                         : MirType::voidType());
        case TypeBase::None:
            return MirType::none();
        case TypeBase::Struct:
            return MirType::structType(type.structName.value_or(""));
        case TypeBase::Enum:
            return MirType::enumType(type.structName.value_or(""));
    }
    return MirType::unknown();
}

std::variant<MirBinaryOp, Diagnostic> lowerBinaryOp(TokenType token, const SourceSpan& span) {
    switch (token) {
        case TokenType::Plus:
            return MirBinaryOp::Add;
        case TokenType::Minus:
            return MirBinaryOp::Sub;
        case TokenType::Star:
            return MirBinaryOp::Mul;
        case TokenType::Slash:
            return MirBinaryOp::Div;
        case TokenType::DoubleSlash:
            return MirBinaryOp::FloorDiv;
        case TokenType::EqEq:
            return MirBinaryOp::Eq;
        case TokenType::Neq:
            return MirBinaryOp::NotEq;
        case TokenType::Lt:
            return MirBinaryOp::Lt;
        case TokenType::Gt:
            return MirBinaryOp::Gt;
        case TokenType::LtEq:
            return MirBinaryOp::LtEq;
        case TokenType::GtEq:
            return MirBinaryOp::GtEq;
        case TokenType::AmpAmp:
            return MirBinaryOp::And;
        case TokenType::PipePipe:
            return MirBinaryOp::Or;
        case TokenType::Bang:
            return MirBinaryOp::Not;
        default:
            return Diagnostic::error(DiagnosticCode::MirError, "unsupported binary operator").withSourceSpan(span);
    }
}

std::string mirModuleSummary(const MirModule& module) {
    std::ostringstream out;
    out << "lowered=configs:" << module.configs.size()
        << " trains:" << module.trains.size()
        << " functions:" << module.functions.size()
        << " globals:" << module.globals.size()
        << " executionPlan:" << (module.executionPlan ? "yes" : "no");
    return out.str();
}

std::string mirToString(const MirModule& module) {
    std::ostringstream out;
    out << mirModuleSummary(module) << '\n';
    for (const auto& config : module.configs) {
        out << "config " << config.name << " fields=" << config.fields.size() << '\n';
    }
    for (const auto& train : module.trains) {
        out << "train " << train.name << " variants=" << train.variantCount << '\n';
    }
    for (const auto& e : module.enums) {
        out << "enum " << e.name << " variants=" << e.variants.size() << '\n';
    }
    for (const auto& s : module.structs) {
        out << "struct " << s.name << " fields=" << s.fields.size() << '\n';
    }
    for (const auto& layer : module.layers) {
        out << "layer " << layer.name << '(';
        for (std::size_t index = 0; index < layer.params.size(); ++index) {
            if (index != 0) {
                out << ", ";
            }
            out << layer.params[index].first << ": " << mir_type_to_string(layer.params[index].second);
        }
        out << ") -> " << mir_type_to_string(layer.returnType) << '\n';
        for (const auto& stmt : layer.body) {
            append_stmt(out, stmt, 2);
        }
    }
    for (const auto& function : module.functions) {
        out << "fn " << function.name << '(';
        for (std::size_t index = 0; index < function.params.size(); ++index) {
            if (index != 0) {
                out << ", ";
            }
            out << function.params[index].first << ": " << mir_type_to_string(function.params[index].second);
        }
        out << ") -> " << mir_type_to_string(function.returnType) << '\n';
        for (const auto& stmt : function.body) {
            append_stmt(out, stmt, 2);
        }
    }
    for (const auto& stmt : module.globals) {
        append_stmt(out, stmt, 0);
    }
    return out.str();
}

// --- MirLowerer: AST -> MIR Lowering ---

MirLowerer::MirLowerer(const Program& program, const SemanticInfo& semantic_info)
    : program_(program), semanticInfo_(semantic_info), arena_(std::make_unique<Arena>()) {
    for (const auto& config : program_.configs) {
        configDefs_[config.name] = &config;
        for (const auto& field : config.fields) {
            configFieldCache_[config.name][field.name] = EvaluatedConfigField{};
        }
    }
    for (const auto& e : program_.enums) {
        enumDefs_[e.name] = &e;
    }
    for (const auto& s : program_.structs) {
        structDefs_[s.name] = &s;
    }
    for (const auto& symbol : semanticInfo_.symbols) {
        if (!symbol.owner && (symbol.kind == SemanticSymbolKind::BuiltinFunction ||
                              symbol.kind == SemanticSymbolKind::Function ||
                              symbol.kind == SemanticSymbolKind::Layer)) {
            globalSymbols_[symbol.name] = lowerType(symbol.type);
        }
    }
}

std::optional<Diagnostic> MirLowerer::takeLastDiagnostic() {
    auto diagnostic = lastDiagnostic_;
    lastDiagnostic_.reset();
    return diagnostic;
}

MirResult MirLowerer::lower() {
    if (!arena_) {
        arena_ = std::make_unique<Arena>();
    }
    MirModule module;
    for (const auto& config : program_.configs) {
        TYSOR_ASSIGN_OR_RETURN(MirConfig lowered_config, lowerConfig(config));
        module.configs.push_back(std::move(lowered_config));
        if (is_train_config(config)) {
            TYSOR_ASSIGN_OR_RETURN(MirTrain lowered_train, lowerTrainConfig(config));
            module.trains.push_back(std::move(lowered_train));
        }
    }

    for (const auto& e : program_.enums) {
        module.enums.push_back(MirEnumDecl{e.name, e.variants});
    }

    for (const auto& s : program_.structs) {
        TYSOR_ASSIGN_OR_RETURN(MirStructDecl lowered_struct, lowerStructDecl(s));
        module.structs.push_back(std::move(lowered_struct));
    }

    currentSymbols_.clear();
    // Lower global statements.
    for (const auto& stmt : program_.globals) {
        TYSOR_ASSIGN_OR_RETURN(MirStmt lowered, lowerStmt(stmt));
        module.globals.push_back(std::move(lowered));
    }
    for (const auto& layer : program_.layers) {
        TYSOR_ASSIGN_OR_RETURN(MirLayer lowered, lowerLayer(layer));
        module.layers.push_back(std::move(lowered));
    }
    for (const auto& function : program_.functions) {
        TYSOR_ASSIGN_OR_RETURN(MirFunction lowered, lowerFunction(function));
        module.functions.push_back(std::move(lowered));
    }

    const bool has_model_layer = std::any_of(module.layers.begin(), module.layers.end(), [](const MirLayer& layer) {
        return layer.name == "model";
    });
    const bool has_model_train = std::any_of(module.trains.begin(), module.trains.end(), [](const MirTrain& train) {
        return train.name == "model";
    });
    if (has_model_layer && has_model_train) {
        TYSOR_ASSIGN_OR_RETURN(MirExecutionPlan plan, buildExecutionPlan(module));
        module.executionPlan = std::move(plan);
    }
    module.arena = std::move(arena_);
    return module;
}

std::variant<MirExprPtr, Diagnostic> MirLowerer::lowerIdentifierExpr(const Expr& expr, const IdentifierExpr& ident) {
    if (ident.name == "None") {
        return MirExpr::constant(*arena_, MirValue::none(), MirType::none());
    }
    auto identifier = semanticIdentifierForExpr(expr, ident.name);
    if (!identifier) {
        return errorSpan(expr.span, "MIR lowering missing semantic identifier info for '" + ident.name + "'");
    }
    if (identifier->target == SemanticSymbolKind::Config) {
        return errorSpan(expr.span, "Config object '" + ident.name + "' cannot appear directly in lowered IR");
    }
    return MirExpr::var(*arena_, ident.name, lowerType(identifier->type));
}

std::variant<MirExprPtr, Diagnostic> MirLowerer::lowerCallExpr(const Expr& expr, const CallExpr& call) {
    auto semantic_call = semanticCallForExpr(expr, call.callee);
    if (!semantic_call) {
        return errorSpan(expr.span, "MIR lowering missing semantic call info for '" + call.callee + "'");
    }
    std::vector<MirCallArg> args;
    for (const auto& arg : call.args) {
        TYSOR_ASSIGN_OR_RETURN(MirExprPtr lowered, lowerExpr(*arg.value));
        args.push_back(MirCallArg{arg.name, std::move(lowered)});
    }
    MirType resultType = lowerType(semantic_call->resultType);
    if (semantic_call->target == SemanticCallTargetKind::StructConstructor) {
        auto s_it = structDefs_.find(call.callee);
        if (s_it == structDefs_.end()) {
            return errorSpan(expr.span, "MIR lowering missing struct definition for '" + call.callee + "'");
        }
        const StructDecl* s = s_it->second;
        std::vector<MirExprPtr> slot_values(s->fields.size(), nullptr);
        for (std::size_t idx = 0; idx < call.args.size(); ++idx) {
            std::size_t field_idx = idx;
            if (call.args[idx].name) {
                auto found = std::find_if(s->fields.begin(), s->fields.end(), [&](const Field& f) {
                    return f.name == *call.args[idx].name;
                });
                if (found == s->fields.end()) {
                    return errorSpan(expr.span, "Unknown field '" + *call.args[idx].name + "' on struct '" + call.callee + "'");
                }
                field_idx = static_cast<std::size_t>(found - s->fields.begin());
            }
            if (field_idx >= s->fields.size()) {
                return errorSpan(expr.span, "Too many constructor arguments for struct '" + call.callee + "'");
            }
            slot_values[field_idx] = args[idx].value;
        }
        std::vector<std::pair<std::string, MirExprPtr>> ordered_fields;
        ordered_fields.reserve(s->fields.size());
        for (std::size_t idx = 0; idx < s->fields.size(); ++idx) {
            MirExprPtr val = slot_values[idx];
            if (val == nullptr) {
                if (s->fields[idx].init == nullptr) {
                    return errorSpan(expr.span, "Missing required field '" + s->fields[idx].name + "' for struct '" + call.callee + "'");
                }
                auto saved_owner = currentOwner_;
                currentOwner_ = std::nullopt;
                auto default_res = lowerExpr(*s->fields[idx].init);
                currentOwner_ = saved_owner;
                TYSOR_ASSIGN_OR_RETURN(val, std::move(default_res));
            }
            ordered_fields.push_back({s->fields[idx].name, std::move(val)});
        }
        return MirExpr::construct(*arena_, call.callee, std::move(ordered_fields), resultType);
    }
    if (semantic_call->target == SemanticCallTargetKind::CallableLocal) {
        auto symbol = findSymbol(call.callee);
        if (!symbol) {
            return errorSpan(expr.span, "MIR lowering could not resolve callable '" + call.callee + "'");
        }
        return MirExpr::apply(*arena_, MirExpr::var(*arena_, call.callee, *symbol), std::move(args), resultType);
    }
    if (isCallableLibraryOp(call.callee) && resultType.kind == MirTypeKind::Callable) {
        return MirExpr::layerCtor(*arena_, call.callee, std::move(args), resultType);
    }
    return MirExpr::call(*arena_, call.callee, std::move(args), resultType);
}

std::variant<MirExprPtr, Diagnostic> MirLowerer::lowerBinaryExpr(const Expr& expr, const BinaryExpr& binary) {
    if (binary.op == TokenType::Dot) {
        if (auto access = semanticConfigFieldAccessForExpr(expr)) {
            TYSOR_ASSIGN_OR_RETURN(MirValue constant, evalConfigField(access->configName, access->fieldName, expr.span));
            return MirExpr::constant(*arena_, std::move(constant), lowerType(access->fieldType));
        }
        if (auto enum_access = semanticEnumAccessForExpr(expr)) {
            return MirExpr::constant(
                *arena_,
                MirValue::enumValue(enum_access->enumName, enum_access->variantName,
                                   static_cast<std::int64_t>(enum_access->ordinal)),
                MirType::enumType(enum_access->enumName));
        }
        const auto* rhs_id = std::get_if<IdentifierExpr>(&binary.rhs->kind);
        if (rhs_id == nullptr) {
            return errorSpan(expr.span, "Expected field identifier after '.'");
        }
        TYSOR_ASSIGN_OR_RETURN(MirExprPtr object, lowerExpr(*binary.lhs));
        TYSOR_ASSIGN_OR_RETURN(MirType type, requiredSemanticTypeForExpr(expr, "field access"));
        return MirExpr::fieldAccess(*arena_, std::move(object), rhs_id->name, std::move(type));
    }
    TYSOR_ASSIGN_OR_RETURN(MirBinaryOp op, lowerBinaryOp(binary.op, expr.span));
    TYSOR_ASSIGN_OR_RETURN(MirExprPtr lhs, lowerExpr(*binary.lhs));
    TYSOR_ASSIGN_OR_RETURN(MirExprPtr rhs, lowerExpr(*binary.rhs));
    TYSOR_ASSIGN_OR_RETURN(MirType type, requiredSemanticTypeForExpr(expr, "binary expression"));
    return MirExpr::binary(*arena_, op, std::move(lhs), std::move(rhs), std::move(type));
}

std::variant<MirExprPtr, Diagnostic> MirLowerer::lowerUnaryExpr(const Expr& expr, const UnaryExpr& unary) {
    TYSOR_ASSIGN_OR_RETURN(MirExprPtr operand, lowerExpr(*unary.operand));
    TYSOR_ASSIGN_OR_RETURN(MirType type, requiredSemanticTypeForExpr(expr, "unary expression"));
    if (unary.op == TokenType::Minus) {
        return MirExpr::binary(*arena_,
            MirBinaryOp::Sub,
            MirExpr::constant(*arena_, MirValue::intValue(0), MirType::intType()),
            std::move(operand),
            std::move(type)
        );
    }
    TYSOR_ASSIGN_OR_RETURN(MirBinaryOp op, lowerBinaryOp(unary.op, expr.span));
    return MirExpr::binary(*arena_,
        op,
        std::move(operand),
        MirExpr::constant(*arena_, MirValue::boolValue(false), MirType::boolType()),
        std::move(type)
    );
}

std::variant<MirExprPtr, Diagnostic> MirLowerer::lowerExpr(const Expr& expr) {
    return std::visit(
        [&](const auto& value) -> std::variant<MirExprPtr, Diagnostic> {
            using T = std::decay_t<decltype(value)>;
            if constexpr (std::is_same_v<T, IntLiteral>) {
                return MirExpr::constant(*arena_, MirValue::intValue(value.value), MirType::intType());
            } else if constexpr (std::is_same_v<T, FloatLiteral>) {
                return MirExpr::constant(*arena_, MirValue::floatValue(value.value), MirType::floatType());
            } else if constexpr (std::is_same_v<T, BoolLiteral>) {
                return MirExpr::constant(*arena_, MirValue::boolValue(value.value), MirType::boolType());
            } else if constexpr (std::is_same_v<T, StringLiteral>) {
                return MirExpr::constant(*arena_, MirValue::stringValue(value.value), MirType::voidType());
            } else if constexpr (std::is_same_v<T, IdentifierExpr>) {
                return lowerIdentifierExpr(expr, value);
            } else if constexpr (std::is_same_v<T, CallExpr>) {
                return lowerCallExpr(expr, value);
            } else if constexpr (std::is_same_v<T, RepeatExpr>) {
                return errorSpan(expr.span, "Repeat suffix '[n]' is only valid inside arrow pipeline stages");
            } else if constexpr (std::is_same_v<T, BinaryExpr>) {
                return lowerBinaryExpr(expr, value);
            } else if constexpr (std::is_same_v<T, UnaryExpr>) {
                return lowerUnaryExpr(expr, value);
            } else if constexpr (std::is_same_v<T, TernaryExpr>) {
                TYSOR_ASSIGN_OR_RETURN(MirExprPtr condition, lowerExpr(*value.condition));
                TYSOR_ASSIGN_OR_RETURN(MirExprPtr thenExpr, lowerExpr(*value.thenExpr));
                TYSOR_ASSIGN_OR_RETURN(MirExprPtr elseExpr, lowerExpr(*value.elseExpr));
                TYSOR_ASSIGN_OR_RETURN(MirType type, requiredSemanticTypeForExpr(expr, "ternary expression"));
                return MirExpr::ifThenElse(*arena_, std::move(condition), std::move(thenExpr), std::move(elseExpr), std::move(type));
            } else if constexpr (std::is_same_v<T, TupleExpr> || std::is_same_v<T, ListExpr>) {
                std::vector<MirExprPtr> elements;
                for (const auto& element : value.elements) {
                    TYSOR_ASSIGN_OR_RETURN(MirExprPtr lowered, lowerExpr(*element));
                    elements.push_back(std::move(lowered));
                }
                TYSOR_ASSIGN_OR_RETURN(MirType type, requiredSemanticTypeForExpr(expr, std::is_same_v<T, TupleExpr> ? "tuple expression" : "list expression"));
                if constexpr (std::is_same_v<T, TupleExpr>) {
                    return MirExpr::tuple(*arena_, std::move(elements), std::move(type));
                } else {
                    return MirExpr::list(*arena_, std::move(elements), std::move(type));
                }
            } else if constexpr (std::is_same_v<T, ArrowExpr>) {
                return lowerArrowExpr(expr);
            }
        },
        expr.kind);
}

std::variant<MirExprPtr, Diagnostic> MirLowerer::lowerArrowExpr(const Expr& expr) {
    // Lowers an arrow expression (pipeline) like `x |> f()` by iteratively lowering
    // the source and applying each stage as if it were a function call or operation on the running value.
    const auto* arrow = std::get_if<ArrowExpr>(&expr.kind);
    if (arrow == nullptr) {
        return lowerExpr(expr);
    }
    TYSOR_ASSIGN_OR_RETURN(MirExprPtr value, lowerExpr(*arrow->source));
    for (const auto& stage : arrow->stages) {
        TYSOR_ASSIGN_OR_RETURN(value, lowerArrowStageExpr(*stage, value));
    }
    return value;
}

std::variant<MirExprPtr, Diagnostic> MirLowerer::lowerArrowCallStage(
    const std::string& callee,
    const std::vector<CallArgument>& args,
    const SourceSpan& span,
    MirExprPtr current
) {
    auto call = semanticCallForArrowStage(callee, span);
    if (!call) {
        return errorSpan(span, "MIR lowering missing semantic call info for arrow stage '" + callee + "'");
    }
    return lowerSemanticArrowCallStage(*call, callee, args, std::move(current));
}

std::variant<MirExprPtr, Diagnostic> MirLowerer::lowerSemanticArrowCallStage(
    const SemanticCallInfo& call,
    const std::string& callee,
    const std::vector<CallArgument>& args,
    MirExprPtr current
) {
    auto append_args = [&](std::vector<MirCallArg>& target) -> std::optional<Diagnostic> {
        for (const auto& arg : args) {
            TYSOR_ASSIGN_OR_RETURN(MirExprPtr lowered, lowerExpr(*arg.value));
            target.push_back(MirCallArg{arg.name, std::move(lowered)});
        }
        return std::nullopt;
    };

    MirType resultType = lowerType(call.resultType);
    if (call.target == SemanticCallTargetKind::CallableLocal) {
        auto symbol = findSymbol(callee);
        if (!symbol) {
            return errorSpan(call.span, "MIR lowering could not resolve callable '" + callee + "'");
        }
        std::vector<MirCallArg> apply_args{{std::nullopt, std::move(current)}};
        TYSOR_RETURN_IF_ERROR(append_args(apply_args));
        return MirExpr::apply(*arena_, MirExpr::var(*arena_, callee, *symbol), std::move(apply_args), resultType);
    }

    if (call.target == SemanticCallTargetKind::BuiltinFunction || call.target == SemanticCallTargetKind::Function) {
        auto global = globalSymbols_.find(callee);
        if (global != globalSymbols_.end() && global->second.kind == MirTypeKind::Callable) {
            std::vector<MirCallArg> ctor_args;
            TYSOR_RETURN_IF_ERROR(append_args(ctor_args));
            MirExprPtr callee_expr = MirExpr::call(*arena_, callee, std::move(ctor_args), global->second);
            return MirExpr::apply(*arena_, callee_expr, std::vector<MirCallArg>{{std::nullopt, std::move(current)}}, resultType);
        }
    }

    std::vector<MirCallArg> lowered_args{{std::nullopt, std::move(current)}};
    TYSOR_RETURN_IF_ERROR(append_args(lowered_args));
    return MirExpr::call(*arena_, callee, std::move(lowered_args), resultType);
}

std::variant<MirExprPtr, Diagnostic> MirLowerer::lowerArrowStageExpr(const Expr& expr, MirExprPtr current) {
    auto lower_sub = [&](const Expr& sub, const MirExprPtr& input) {
        return countStageSites(sub) > 0 ? lowerArrowStageExpr(sub, input) : lowerExpr(sub);
    };
    if (const auto* call = std::get_if<CallExpr>(&expr.kind)) {
        return lowerArrowCallStage(call->callee, call->args, expr.span, std::move(current));
    }
    if (const auto* repeat = std::get_if<RepeatExpr>(&expr.kind)) {
        const auto* call = std::get_if<CallExpr>(&repeat->stage->kind);
        if (call == nullptr) {
            return errorSpan(repeat->stage->span, "Repeated arrow stage must begin with a call");
        }
        TYSOR_ASSIGN_OR_RETURN(MirValue count, evalConstantExpr(*repeat->count));
        TYSOR_ASSIGN_OR_RETURN(std::int64_t repeat_value, as_int(count, repeat->count->span));
        MirExprPtr value = std::move(current);
        for (std::int64_t index = 0; index < repeat_value; ++index) {
            TYSOR_ASSIGN_OR_RETURN(value, lowerArrowCallStage(call->callee, call->args, repeat->stage->span, value));
        }
        return value;
    }
    if (const auto* binary = std::get_if<BinaryExpr>(&expr.kind)) {
        TYSOR_ASSIGN_OR_RETURN(MirExprPtr lhs, lower_sub(*binary->lhs, current));
        TYSOR_ASSIGN_OR_RETURN(MirExprPtr rhs, lower_sub(*binary->rhs, current));
        TYSOR_ASSIGN_OR_RETURN(MirBinaryOp op, lowerBinaryOp(binary->op, expr.span));
        TYSOR_ASSIGN_OR_RETURN(MirType type, requiredSemanticTypeForExpr(expr, "arrow binary expression"));
        return MirExpr::binary(*arena_, op, std::move(lhs), std::move(rhs), std::move(type));
    }
    if (const auto* unary = std::get_if<UnaryExpr>(&expr.kind)) {
        TYSOR_ASSIGN_OR_RETURN(MirExprPtr operand, lower_sub(*unary->operand, current));
        TYSOR_ASSIGN_OR_RETURN(MirType type, requiredSemanticTypeForExpr(expr, "arrow unary expression"));
        if (unary->op == TokenType::Minus) {
            return MirExpr::binary(*arena_,
                MirBinaryOp::Sub,
                MirExpr::constant(*arena_, MirValue::intValue(0), MirType::intType()),
                std::move(operand),
                std::move(type)
            );
        }
        TYSOR_ASSIGN_OR_RETURN(MirBinaryOp op, lowerBinaryOp(unary->op, expr.span));
        return MirExpr::binary(*arena_,
            op,
            std::move(operand),
            MirExpr::constant(*arena_, MirValue::boolValue(false), MirType::boolType()),
            std::move(type)
        );
    }
    if (const auto* ternary = std::get_if<TernaryExpr>(&expr.kind)) {
        TYSOR_ASSIGN_OR_RETURN(MirExprPtr condition, lower_sub(*ternary->condition, current));
        TYSOR_ASSIGN_OR_RETURN(MirExprPtr thenExpr, lower_sub(*ternary->thenExpr, current));
        TYSOR_ASSIGN_OR_RETURN(MirExprPtr elseExpr, lower_sub(*ternary->elseExpr, current));
        TYSOR_ASSIGN_OR_RETURN(MirType type, requiredSemanticTypeForExpr(expr, "arrow ternary expression"));
        return MirExpr::ifThenElse(*arena_, std::move(condition), std::move(thenExpr), std::move(elseExpr), std::move(type));
    }
    if (const auto* tuple = std::get_if<TupleExpr>(&expr.kind)) {
        std::vector<MirExprPtr> elements;
        for (const auto& element : tuple->elements) {
            TYSOR_ASSIGN_OR_RETURN(MirExprPtr lowered, lower_sub(*element, current));
            elements.push_back(std::move(lowered));
        }
        TYSOR_ASSIGN_OR_RETURN(MirType type, requiredSemanticTypeForExpr(expr, "arrow tuple expression"));
        return MirExpr::tuple(*arena_, std::move(elements), std::move(type));
    }
    if (const auto* list = std::get_if<ListExpr>(&expr.kind)) {
        std::vector<MirExprPtr> elements;
        for (const auto& element : list->elements) {
            TYSOR_ASSIGN_OR_RETURN(MirExprPtr lowered, lower_sub(*element, current));
            elements.push_back(std::move(lowered));
        }
        TYSOR_ASSIGN_OR_RETURN(MirType type, requiredSemanticTypeForExpr(expr, "arrow list expression"));
        return MirExpr::list(*arena_, std::move(elements), std::move(type));
    }
    if (countStageSites(expr) == 0) {
        return lowerExpr(expr);
    }
    return errorSpan(expr.span, "Unsupported compound arrow stage in MIR lowering");
}

std::variant<std::vector<MirStmt>, Diagnostic> MirLowerer::lowerScope(const Stmt& stmt) {
    const auto* scope = std::get_if<ScopeStmt>(&stmt.kind);
    if (scope == nullptr) {
        return errorSpan(stmt.span, "Expected scope statement while lowering");
    }
    auto saved = currentSymbols_;
    std::vector<MirStmt> lowered;
    for (const auto& child : scope->statements) {
        auto stmt_result = lowerStmt(child);
        if (const auto* diagnostic = std::get_if<Diagnostic>(&stmt_result)) {
            currentSymbols_ = saved;
            return *diagnostic;
        }
        lowered.push_back(std::get<MirStmt>(std::move(stmt_result)));
    }
    currentSymbols_ = saved;
    return lowered;
}

std::variant<MirStmt, Diagnostic> MirLowerer::lowerReturnStmt(const ReturnStmt& stmt) {
    TYSOR_ASSIGN_OR_RETURN(MirExprPtr lowered, lowerExpr(*stmt.value));
    return MirStmt{MirReturnStmt{std::move(lowered)}};
}

std::variant<MirStmt, Diagnostic> MirLowerer::lowerExprStmt(const ExprStmt& stmt) {
    TYSOR_ASSIGN_OR_RETURN(MirExprPtr lowered, lowerExpr(*stmt.value));
    return MirStmt{MirExprStmt{std::move(lowered)}};
}

std::variant<MirStmt, Diagnostic> MirLowerer::lowerVarDeclStmt(const Stmt& parent, const VarDecl& stmt) {
    auto declaration = semanticDeclarationForStmt(parent, stmt.name);
    if (!declaration) {
        return errorSpan(parent.span, "MIR lowering missing semantic declaration info for '" + stmt.name + "'");
    }
    MirExprPtr lowered_value = nullptr;
    bool hasValue = false;
    if (stmt.init) {
        TYSOR_ASSIGN_OR_RETURN(lowered_value, lowerExpr(*stmt.init));
        hasValue = true;
    }
    MirType type = lowerType(declaration->finalType);
    bindSymbol(stmt.name, type);
    return MirStmt{MirVarDeclStmt{stmt.name, type, lowered_value, hasValue}};
}

std::variant<MirStmt, Diagnostic> MirLowerer::lowerAssignStmt(const Stmt& parent, const AssignStmt& stmt) {
    auto assignment = semanticAssignmentForStmt(parent, stmt.name);
    if (!assignment) {
        return errorSpan(parent.span, "MIR lowering missing semantic assignment info for '" + stmt.name + "'");
    }
    TYSOR_ASSIGN_OR_RETURN(MirExprPtr lowered, lowerExpr(*stmt.value));
    bindSymbol(stmt.name, lowerType(assignment->targetType));
    return MirStmt{MirAssignStmt{stmt.name, std::move(lowered)}};
}

std::variant<MirStmt, Diagnostic> MirLowerer::lowerFieldAssignStmt(const Stmt& parent, const FieldAssignStmt& stmt) {
    std::vector<std::string> field_path;
    const Expr* cursor = stmt.target;
    while (cursor != nullptr) {
        if (const auto* binary = std::get_if<BinaryExpr>(&cursor->kind)) {
            if (binary->op == TokenType::Dot) {
                const auto* rhs_id = std::get_if<IdentifierExpr>(&binary->rhs->kind);
                if (rhs_id == nullptr) {
                    return errorSpan(parent.span, "Expected field identifier in field assignment");
                }
                field_path.push_back(rhs_id->name);
                cursor = binary->lhs;
                continue;
            }
        }
        break;
    }
    const auto* root_id = cursor != nullptr ? std::get_if<IdentifierExpr>(&cursor->kind) : nullptr;
    if (root_id == nullptr || field_path.empty()) {
        return errorSpan(parent.span, "Field assignment target must be a variable field path");
    }
    std::reverse(field_path.begin(), field_path.end());
    TYSOR_ASSIGN_OR_RETURN(MirExprPtr lowered_value, lowerExpr(*stmt.value));
    return MirStmt{MirFieldAssignStmt{root_id->name, std::move(field_path), std::move(lowered_value)}};
}

std::variant<MirStmt, Diagnostic> MirLowerer::lowerIfStmt(const Stmt& parent, const IfStmt& stmt) {
    (void)parent;
    TYSOR_ASSIGN_OR_RETURN(MirExprPtr condition, lowerExpr(*stmt.condition));
    TYSOR_ASSIGN_OR_RETURN(std::vector<MirStmt> thenBody, lowerScope(*stmt.thenStmt));
    std::vector<MirElifBody> elifs;
    for (const auto& branch : stmt.elifs) {
        TYSOR_ASSIGN_OR_RETURN(MirExprPtr branch_condition, lowerExpr(*branch.condition));
        TYSOR_ASSIGN_OR_RETURN(std::vector<MirStmt> body, lowerScope(*branch.body));
        elifs.push_back(MirElifBody{std::move(branch_condition), std::move(body)});
    }
    std::vector<MirStmt> elseBody;
    if (stmt.elseStmt) {
        TYSOR_ASSIGN_OR_RETURN(elseBody, lowerScope(*stmt.elseStmt));
    }
    return MirStmt{MirIfStmt{
        std::move(condition),
        std::move(thenBody),
        std::move(elifs),
        std::move(elseBody),
    }};
}

std::variant<MirStmt, Diagnostic> MirLowerer::lowerLoopStmt(const Stmt& parent, const LoopStmt& stmt) {
    if (stmt.isRange) {
        TYSOR_ASSIGN_OR_RETURN(MirExprPtr range_start, lowerExpr(*stmt.rangeStart));
        TYSOR_ASSIGN_OR_RETURN(MirExprPtr range_end, lowerExpr(*stmt.rangeEnd));
        auto saved = currentSymbols_;
        MirType iter_type = MirType::int32();
        if (stmt.iterVar) {
            if (auto declaration = semanticDeclarationForStmt(parent, *stmt.iterVar)) {
                iter_type = lowerType(declaration->finalType);
            }
            bindSymbol(*stmt.iterVar, iter_type);
        }
        std::vector<MirStmt> body;
        if (const auto* scope = std::get_if<ScopeStmt>(&stmt.body->kind)) {
            for (const auto& child : scope->statements) {
                auto stmt_result = lowerStmt(child);
                if (const auto* diagnostic = std::get_if<Diagnostic>(&stmt_result)) {
                    currentSymbols_ = saved;
                    return *diagnostic;
                }
                body.push_back(std::get<MirStmt>(std::move(stmt_result)));
            }
        } else {
            auto lowered_body = lowerScope(*stmt.body);
            if (const auto* diagnostic = std::get_if<Diagnostic>(&lowered_body)) {
                currentSymbols_ = saved;
                return *diagnostic;
            }
            body = std::get<std::vector<MirStmt>>(std::move(lowered_body));
        }
        currentSymbols_ = saved;
        return MirStmt{MirLoopStmt{
            true,
            stmt.iterVar,
            std::move(iter_type),
            nullptr,
            std::move(range_start),
            std::move(range_end),
            std::move(body),
        }};
    }
    TYSOR_ASSIGN_OR_RETURN(MirExprPtr condition, lowerExpr(*stmt.condition));
    TYSOR_ASSIGN_OR_RETURN(std::vector<MirStmt> body, lowerScope(*stmt.body));
    return MirStmt{MirLoopStmt{
        false,
        std::nullopt,
        MirType::none(),
        std::move(condition),
        nullptr,
        nullptr,
        std::move(body),
    }};
}

std::variant<MirStmt, Diagnostic> MirLowerer::lowerStmt(const Stmt& stmt) {
    return std::visit(
        [&](const auto& value) -> std::variant<MirStmt, Diagnostic> {
            using T = std::decay_t<decltype(value)>;
            if constexpr (std::is_same_v<T, ReturnStmt>) {
                return lowerReturnStmt(value);
            } else if constexpr (std::is_same_v<T, ExprStmt>) {
                return lowerExprStmt(value);
            } else if constexpr (std::is_same_v<T, VarDecl>) {
                return lowerVarDeclStmt(stmt, value);
            } else if constexpr (std::is_same_v<T, AssignStmt>) {
                return lowerAssignStmt(stmt, value);
            } else if constexpr (std::is_same_v<T, FieldAssignStmt>) {
                return lowerFieldAssignStmt(stmt, value);
            } else if constexpr (std::is_same_v<T, ScopeStmt>) {
                return errorSpan(stmt.span, "Nested standalone scope statements are not supported in MIR lowering");
            } else if constexpr (std::is_same_v<T, IfStmt>) {
                return lowerIfStmt(stmt, value);
            } else if constexpr (std::is_same_v<T, LoopStmt>) {
                return lowerLoopStmt(stmt, value);
            } else if constexpr (std::is_same_v<T, BreakStmt>) {
                return MirStmt{MirBreakStmt{}};
            }
        },
        stmt.kind
    );
}

std::variant<MirStructDecl, Diagnostic> MirLowerer::lowerStructDecl(const StructDecl& s) {
    MirStructDecl lowered;
    lowered.name = s.name;
    lowered.fields.reserve(s.fields.size());
    for (const auto& field : s.fields) {
        MirExprPtr default_val = nullptr;
        if (field.init != nullptr) {
            TYSOR_ASSIGN_OR_RETURN(default_val, lowerExpr(*field.init));
        }
        lowered.fields.push_back(MirStructField{field.name, lowerAstType(field.type), default_val});
    }
    return lowered;
}

std::variant<MirFunction, Diagnostic> MirLowerer::lowerFunction(const Function& function) {
    MirFunction lowered;
    lowered.name = function.name;
    lowered.returnType = lowerAstType(function.returnType);
    auto saved_symbols = currentSymbols_;
    auto saved_owner = currentOwner_;
    currentSymbols_.clear();
    currentOwner_ = function.name;
    for (const auto& arg : function.args) {
        MirType type = lowerAstType(arg.type);
        lowered.params.push_back({arg.name, type});
        bindSymbol(arg.name, type);
    }
    auto body = lowerScope(function.body);
    currentSymbols_ = saved_symbols;
    currentOwner_ = saved_owner;
    TYSOR_ASSIGN_OR_RETURN(lowered.body, std::move(body));
    if (lowered.returnType.kind == MirTypeKind::Unknown && !body_has_return(lowered.body)) {
        lowered.returnType = MirType::none();
    }
    return lowered;
}

std::variant<MirLayer, Diagnostic> MirLowerer::lowerLayer(const Layer& layer) {
    MirLayer lowered;
    lowered.name = layer.name;
    lowered.returnType = lowerAstType(layer.returnType);
    auto saved_symbols = currentSymbols_;
    auto saved_owner = currentOwner_;
    currentSymbols_.clear();
    currentOwner_ = layer.name;
    for (const auto& arg : layer.args) {
        MirType type = lowerAstType(arg.type);
        lowered.params.push_back({arg.name, type});
        bindSymbol(arg.name, type);
    }
    auto body = lowerScope(layer.body);
    currentSymbols_ = saved_symbols;
    currentOwner_ = saved_owner;
    TYSOR_ASSIGN_OR_RETURN(lowered.body, std::move(body));
    if (lowered.returnType.kind == MirTypeKind::Unknown && !body_has_return(lowered.body)) {
        lowered.returnType = MirType::none();
    }
    for (const auto& stmt : lowered.body) {
        if (const auto* ret = std::get_if<MirReturnStmt>(&stmt.kind)) {
            if (const auto* var = std::get_if<MirVarExpr>(&ret->value->kind)) {
                lowered.namedOutputs.push_back({var->symbol, ret->value->type});
            } else if (const auto* tuple = std::get_if<MirTupleExpr>(&ret->value->kind)) {
                for (const auto& element : tuple->elements) {
                    if (const auto* var = std::get_if<MirVarExpr>(&element->kind)) {
                        lowered.namedOutputs.push_back({var->symbol, element->type});
                    }
                }
            }
        }
    }
    return lowered;
}

std::variant<MirConfig, Diagnostic> MirLowerer::lowerConfig(const Config& config) {
    MirConfig lowered;
    lowered.name = config.name;
    for (const auto& field : config.fields) {
        TYSOR_ASSIGN_OR_RETURN(MirValue value, evalConfigField(config.name, field.name, config.span));
        lowered.fields[field.name] = std::move(value);
    }
    return lowered;
}

std::variant<MirTrain, Diagnostic> MirLowerer::lowerTrainConfig(const Config& config) {
    MirTrain lowered;
    lowered.name = config.name;
    lowered.variantCount = 1;
    for (const auto& field : config.fields) {
        std::vector<MirValue> values;
        if (field.init) {
            TYSOR_ASSIGN_OR_RETURN(values, evalConstantFieldValues(*field.init));
        } else {
            values = {MirValue::none()};
        }
        bool assigned = true;
        if (field.name == "backend" || field.name == "target" || field.name == "device") {
            lowered.backends = values;
        } else if (field.name == "optimizer") {
            lowered.optimizers = values;
        } else if (field.name == "lr" || field.name == "learningRate") {
            lowered.learningRates = values;
        } else if (field.name == "iteration") {
            lowered.iterations = values;
        } else if (field.name == "objective") {
            lowered.objectiveSymbols.clear();
            for (const auto& value : values) {
                const auto* stringValue = std::get_if<std::string>(&value.value);
                if (stringValue == nullptr) {
                    return errorSpan(config.span, "Training config field 'objective' must reference a named tensor root");
                }
                lowered.objectiveSymbols.push_back(*stringValue);
            }
        } else {
            assigned = false;
        }
        if (assigned) {
            lowered.variantCount = std::max(lowered.variantCount, values.size());
        } else {
            if (values.size() != 1) {
                return errorSpan(config.span, "Training config field '" + field.name + "' does not support tuple variants; use a scalar value");
            }
            lowered.extraProperties[field.name] = values.front();
        }
    }
    return lowered;
}

std::variant<MirExecutionPlan, Diagnostic> MirLowerer::buildExecutionPlan(const MirModule& module) {
    auto model = std::find_if(module.layers.begin(), module.layers.end(), [](const MirLayer& layer) {
        return layer.name == "model";
    });
    auto train = std::find_if(module.trains.begin(), module.trains.end(), [](const MirTrain& item) {
        return item.name == "model";
    });
    if (model == module.layers.end() || train == module.trains.end()) {
        return error("Training config lowering requires layer model and config model");
    }
    MirExecutionPlan plan;
    plan.modelEntry = model->name;
    for (std::size_t index = 0; index < train->variantCount; ++index) {
        MirExecutionRun run;
        run.runName = train->variantCount == 1 ? "model" : "model_" + std::to_string(index + 1);
        run.modelName = model->name;
        run.trainName = train->name;
        run.backend = pick_broadcast(train->backends, index);
        run.optimizer = pick_broadcast(train->optimizers, index);
        run.learningRate = pick_broadcast(train->learningRates, index);
        run.objectiveSymbol = pick_broadcast(train->objectiveSymbols, index);
        run.iteration = pick_broadcast(train->iterations, index);
        if (run.objectiveSymbol) {
            for (const auto& output : model->namedOutputs) {
                if (output.first == *run.objectiveSymbol) {
                    run.objectiveSource = ObjectiveSource::Output;
                    run.objectiveType = output.second;
                }
            }
            if (run.objectiveSource == ObjectiveSource::Unknown) {
                for (const auto& param : model->params) {
                    if (param.first == *run.objectiveSymbol) {
                        run.objectiveSource = ObjectiveSource::Param;
                        run.objectiveType = param.second;
                    }
                }
            }
            if (run.objectiveSource == ObjectiveSource::Unknown) {
                for (const auto& stmt : model->body) {
                    if (resolveObjectiveStmt(stmt, *run.objectiveSymbol, run)) {
                        break;
                    }
                }
            }
        }
        plan.runs.push_back(std::move(run));
    }
    return plan;
}

bool MirLowerer::resolveObjectiveStmt(
    const MirStmt& stmt,
    const std::string& objectiveSymbol,
    MirExecutionRun& run
) const {
    return std::visit(
        [&](const auto& value) -> bool {
            using T = std::decay_t<decltype(value)>;
            if constexpr (std::is_same_v<T, MirVarDeclStmt>) {
                if (value.name != objectiveSymbol) {
                    return false;
                }
                run.objectiveSource = ObjectiveSource::Local;
                run.objectiveType = value.type;
                return true;
            } else if constexpr (std::is_same_v<T, MirAssignStmt>) {
                if (value.name != objectiveSymbol) {
                    return false;
                }
                run.objectiveSource = ObjectiveSource::Local;
                run.objectiveType = value.value->type;
                return true;
            } else if constexpr (std::is_same_v<T, MirIfStmt>) {
                for (const auto& child : value.thenBody) {
                    if (resolveObjectiveStmt(child, objectiveSymbol, run)) {
                        return true;
                    }
                }
                for (const auto& elif : value.elifBodies) {
                    for (const auto& child : elif.body) {
                        if (resolveObjectiveStmt(child, objectiveSymbol, run)) {
                            return true;
                        }
                    }
                }
                for (const auto& child : value.elseBody) {
                    if (resolveObjectiveStmt(child, objectiveSymbol, run)) {
                        return true;
                    }
                }
                return false;
            } else if constexpr (std::is_same_v<T, MirLoopStmt>) {
                for (const auto& child : value.body) {
                    if (resolveObjectiveStmt(child, objectiveSymbol, run)) {
                        return true;
                    }
                }
                return false;
            } else {
                return false;
            }
        },
        stmt.kind
    );
}

// --- MirLowerer: Compile-Time Eval & Semantic Lookups ---

std::variant<MirValue, Diagnostic> MirLowerer::evalConstantExpr(const Expr& expr) {
    return std::visit(
        [&](const auto& value) -> std::variant<MirValue, Diagnostic> {
            using T = std::decay_t<decltype(value)>;
            if constexpr (std::is_same_v<T, IntLiteral>) {
                return MirValue::intValue(value.value);
            } else if constexpr (std::is_same_v<T, FloatLiteral>) {
                return MirValue::floatValue(value.value);
            } else if constexpr (std::is_same_v<T, BoolLiteral>) {
                return MirValue::boolValue(value.value);
            } else if constexpr (std::is_same_v<T, StringLiteral>) {
                return MirValue::stringValue(value.value);
            } else if constexpr (std::is_same_v<T, IdentifierExpr>) {
                if (value.name == "None") {
                    return MirValue::none();
                }
                return MirValue::stringValue(value.name);
            } else if constexpr (std::is_same_v<T, TupleExpr> || std::is_same_v<T, ListExpr>) {
                std::vector<MirValue> values;
                values.reserve(value.elements.size());
                for (const auto& element : value.elements) {
                    TYSOR_ASSIGN_OR_RETURN(MirValue item, evalConstantExpr(*element));
                    values.push_back(std::move(item));
                }
                if constexpr (std::is_same_v<T, TupleExpr>) {
                    return MirValue::tupleValue(std::move(values));
                } else {
                    return MirValue::listValue(std::move(values));
                }
            } else if constexpr (std::is_same_v<T, UnaryExpr>) {
                TYSOR_ASSIGN_OR_RETURN(MirValue operand, evalConstantExpr(*value.operand));
                return evalUnary(value.op, operand, expr.span);
            } else if constexpr (std::is_same_v<T, BinaryExpr>) {
                if (value.op == TokenType::Dot) {
                    if (auto access = semanticConfigFieldAccessForExpr(expr)) {
                        return evalConfigField(access->configName, access->fieldName, expr.span);
                    }
                    if (auto enum_access = semanticEnumAccessForExpr(expr)) {
                        return MirValue::enumValue(enum_access->enumName, enum_access->variantName,
                                                  static_cast<std::int64_t>(enum_access->ordinal));
                    }
                    return errorSpan(expr.span, "MIR lowering missing semantic config/enum access info");
                }
                TYSOR_ASSIGN_OR_RETURN(MirValue lhs, evalConstantExpr(*value.lhs));
                TYSOR_ASSIGN_OR_RETURN(MirValue rhs, evalConstantExpr(*value.rhs));
                return evalBinary(value.op, lhs, rhs, expr.span);
            } else if constexpr (std::is_same_v<T, TernaryExpr>) {
                TYSOR_ASSIGN_OR_RETURN(MirValue condition, evalConstantExpr(*value.condition));
                TYSOR_ASSIGN_OR_RETURN(bool bool_condition, as_bool(condition, value.condition->span));
                return bool_condition ? evalConstantExpr(*value.thenExpr)
                                      : evalConstantExpr(*value.elseExpr);
            } else {
                return errorSpan(expr.span, "Expression is not compile-time constant");
            }
        },
        expr.kind
    );
}

std::variant<std::vector<MirValue>, Diagnostic> MirLowerer::evalConstantFieldValues(const Expr& expr) {
    auto eval_elements = [&](const std::vector<ExprPtr>& elements) -> std::variant<std::vector<MirValue>, Diagnostic> {
        std::vector<MirValue> values;
        values.reserve(elements.size());
        for (const auto& element : elements) {
            TYSOR_ASSIGN_OR_RETURN(MirValue item, evalConstantExpr(*element));
            values.push_back(std::move(item));
        }
        return values;
    };
    if (const auto* tuple = std::get_if<TupleExpr>(&expr.kind)) {
        return eval_elements(tuple->elements);
    }
    if (const auto* list = std::get_if<ListExpr>(&expr.kind)) {
        return eval_elements(list->elements);
    }
    TYSOR_ASSIGN_OR_RETURN(MirValue value, evalConstantExpr(expr));
    return std::vector<MirValue>{std::move(value)};
}

std::variant<MirValue, Diagnostic> MirLowerer::evalConfigField(
    const std::string& configName,
    const std::string& fieldName,
    const SourceSpan& span
) {
    auto config = configDefs_.find(configName);
    if (config == configDefs_.end()) {
        return errorSpan(span, "Unknown config '" + configName + "'");
    }
    auto& cache = configFieldCache_[configName][fieldName];
    if (cache.computed) {
        return cache.value;
    }
    if (cache.inProgress) {
        return errorSpan(span, "Cycle detected while evaluating config field '" + configName + "." + fieldName + "'");
    }
    const Field* field = nullptr;
    for (const auto& candidate : config->second->fields) {
        if (candidate.name == fieldName) {
            field = &candidate;
            break;
        }
    }
    if (field == nullptr) {
        return errorSpan(span, "Config field '" + configName + "." + fieldName + "' does not exist");
    }
    if (!field->init) {
        return errorSpan(span, "Config field '" + configName + "." + fieldName + "' does not have a compile-time value");
    }
    cache.inProgress = true;
    auto value = evalConstantExpr(*field->init);
    if (const auto* diagnostic = std::get_if<Diagnostic>(&value)) {
        cache.inProgress = false;
        return *diagnostic;
    }
    cache.value = std::get<MirValue>(std::move(value));
    cache.computed = true;
    cache.inProgress = false;
    return cache.value;
}

std::variant<MirValue, Diagnostic> MirLowerer::evalBinary(TokenType op, const MirValue& lhs, const MirValue& rhs, const SourceSpan& span) {
    auto lhs_num = [&]() -> std::variant<double, Diagnostic> { return as_double(lhs, span); };
    auto rhs_num = [&]() -> std::variant<double, Diagnostic> { return as_double(rhs, span); };
    const bool both_int = std::holds_alternative<std::int64_t>(lhs.value) && std::holds_alternative<std::int64_t>(rhs.value);
    if (op == TokenType::Plus && std::holds_alternative<std::string>(lhs.value) &&
        std::holds_alternative<std::string>(rhs.value)) {
        return MirValue::stringValue(std::get<std::string>(lhs.value) +
                                    std::get<std::string>(rhs.value));
    }
    if (op == TokenType::Lt || op == TokenType::Gt || op == TokenType::LtEq ||
        op == TokenType::GtEq) {
        if (std::holds_alternative<std::string>(lhs.value) &&
            std::holds_alternative<std::string>(rhs.value)) {
            const auto& l = std::get<std::string>(lhs.value);
            const auto& r = std::get<std::string>(rhs.value);
            if (op == TokenType::Lt) return MirValue::boolValue(l < r);
            if (op == TokenType::Gt) return MirValue::boolValue(l > r);
            if (op == TokenType::LtEq) return MirValue::boolValue(l <= r);
            return MirValue::boolValue(l >= r);
        }
    }
    if (op == TokenType::Plus || op == TokenType::Minus || op == TokenType::Star || op == TokenType::DoubleSlash) {
        if (both_int) {
            const auto left = std::get<std::int64_t>(lhs.value);
            const auto right = std::get<std::int64_t>(rhs.value);
            if (op == TokenType::Plus) {
                return MirValue::intValue(left + right);
            }
            if (op == TokenType::Minus) {
                return MirValue::intValue(left - right);
            }
            if (op == TokenType::Star) {
                return MirValue::intValue(left * right);
            }
            if (right == 0) {
                return Diagnostic::error(DiagnosticCode::MirError, "Division by zero").withSourceSpan(span);
            }
            return MirValue::intValue(static_cast<std::int64_t>(std::floor(static_cast<double>(left) / static_cast<double>(right))));
        }
    }
    if (op == TokenType::Plus || op == TokenType::Minus || op == TokenType::Star ||
        op == TokenType::Slash || op == TokenType::DoubleSlash || op == TokenType::Lt ||
        op == TokenType::Gt || op == TokenType::LtEq || op == TokenType::GtEq) {
        TYSOR_ASSIGN_OR_RETURN(double l, lhs_num());
        TYSOR_ASSIGN_OR_RETURN(double r, rhs_num());
        switch (op) {
            case TokenType::Plus:
                return MirValue::floatValue(l + r);
            case TokenType::Minus:
                return MirValue::floatValue(l - r);
            case TokenType::Star:
                return MirValue::floatValue(l * r);
            case TokenType::Slash:
                if (r == 0.0) {
                    return Diagnostic::error(DiagnosticCode::MirError, "Division by zero").withSourceSpan(span);
                }
                return MirValue::floatValue(l / r);
            case TokenType::DoubleSlash:
                if (r == 0.0) {
                    return Diagnostic::error(DiagnosticCode::MirError, "Division by zero").withSourceSpan(span);
                }
                return MirValue::floatValue(std::floor(l / r));
            case TokenType::Lt:
                return MirValue::boolValue(l < r);
            case TokenType::Gt:
                return MirValue::boolValue(l > r);
            case TokenType::LtEq:
                return MirValue::boolValue(l <= r);
            case TokenType::GtEq:
                return MirValue::boolValue(l >= r);
            default:
                break;
        }
    }
    if (op == TokenType::EqEq) {
        if (is_none(lhs) || is_none(rhs)) {
            return MirValue::boolValue(is_none(lhs) && is_none(rhs));
        }
        if (std::holds_alternative<bool>(lhs.value) && std::holds_alternative<bool>(rhs.value)) {
            return MirValue::boolValue(std::get<bool>(lhs.value) == std::get<bool>(rhs.value));
        }
        if (std::holds_alternative<std::string>(lhs.value) && std::holds_alternative<std::string>(rhs.value)) {
            return MirValue::boolValue(std::get<std::string>(lhs.value) == std::get<std::string>(rhs.value));
        }
        if (std::holds_alternative<MirEnumValue>(lhs.value) && std::holds_alternative<MirEnumValue>(rhs.value)) {
            const auto& l = std::get<MirEnumValue>(lhs.value);
            const auto& r = std::get<MirEnumValue>(rhs.value);
            return MirValue::boolValue(l.enumName == r.enumName && l.ordinal == r.ordinal);
        }
        TYSOR_ASSIGN_OR_RETURN(double left, as_double(lhs, span));
        TYSOR_ASSIGN_OR_RETURN(double right, as_double(rhs, span));
        return MirValue::boolValue(std::abs(left - right) < 1e-12);
    }
    if (op == TokenType::Neq) {
        TYSOR_ASSIGN_OR_RETURN(MirValue equal, evalBinary(TokenType::EqEq, lhs, rhs, span));
        return MirValue::boolValue(!std::get<bool>(equal.value));
    }
    if (op == TokenType::AmpAmp || op == TokenType::PipePipe) {
        TYSOR_ASSIGN_OR_RETURN(bool left, as_bool(lhs, span));
        TYSOR_ASSIGN_OR_RETURN(bool right, as_bool(rhs, span));
        return MirValue::boolValue(op == TokenType::AmpAmp ? (left && right) : (left || right));
    }
    return errorSpan(span, "Constant evaluation failed: unsupported binary operator");
}

std::variant<MirValue, Diagnostic> MirLowerer::evalUnary(TokenType op, const MirValue& operand, const SourceSpan& span) {
    if (op == TokenType::Minus) {
        if (std::holds_alternative<std::int64_t>(operand.value)) {
            return MirValue::intValue(-std::get<std::int64_t>(operand.value));
        }
        TYSOR_ASSIGN_OR_RETURN(double value, as_double(operand, span));
        return MirValue::floatValue(-value);
    }
    if (op == TokenType::Bang) {
        TYSOR_ASSIGN_OR_RETURN(bool value, as_bool(operand, span));
        return MirValue::boolValue(!value);
    }
    return errorSpan(span, "Constant evaluation failed: unsupported unary operator");
}

std::optional<SemanticCallInfo> MirLowerer::semanticCallForExpr(const Expr& expr, const std::string& callee) const {
    for (auto call = semanticInfo_.calls.rbegin(); call != semanticInfo_.calls.rend(); ++call) {
        bool id_match = (expr.id != 0 && call->nodeId == expr.id);
        if (call->callee == callee && (id_match || same_span(call->span, expr.span)) && !call->arrowStage &&
            owner_matches(call->owner, currentOwner_)) {
            return *call;
        }
    }
    return std::nullopt;
}

std::optional<SemanticCallInfo> MirLowerer::semanticCallForArrowStage(const std::string& callee, const SourceSpan& span) const {
    for (auto call = semanticInfo_.calls.rbegin(); call != semanticInfo_.calls.rend(); ++call) {
        if (call->callee == callee && same_span(call->span, span) && call->arrowStage &&
            owner_matches(call->owner, currentOwner_)) {
            return *call;
        }
    }
    return std::nullopt;
}

std::optional<SemanticIdentifierInfo> MirLowerer::semanticIdentifierForExpr(const Expr& expr, const std::string& name) const {
    for (auto identifier = semanticInfo_.identifiers.rbegin(); identifier != semanticInfo_.identifiers.rend(); ++identifier) {
        bool id_match = (expr.id != 0 && identifier->nodeId == expr.id);
        if (identifier->name == name && (id_match || same_span(identifier->span, expr.span)) &&
            owner_matches(identifier->owner, currentOwner_)) {
            return *identifier;
        }
    }
    return std::nullopt;
}

std::optional<SemanticAssignmentInfo> MirLowerer::semanticAssignmentForStmt(const Stmt& stmt, const std::string& name) const {
    for (auto assignment = semanticInfo_.assignments.rbegin(); assignment != semanticInfo_.assignments.rend(); ++assignment) {
        bool id_match = (stmt.id != 0 && assignment->nodeId == stmt.id);
        if (assignment->targetName == name && (id_match || same_span(assignment->span, stmt.span)) &&
            owner_matches(assignment->owner, currentOwner_)) {
            return *assignment;
        }
    }
    return std::nullopt;
}

std::optional<SemanticConfigFieldAccessInfo> MirLowerer::semanticConfigFieldAccessForExpr(const Expr& expr) const {
    for (auto access = semanticInfo_.configFieldAccesses.rbegin(); access != semanticInfo_.configFieldAccesses.rend(); ++access) {
        bool id_match = (expr.id != 0 && access->nodeId == expr.id);
        if ((id_match || same_span(access->span, expr.span)) &&
            owner_matches(access->owner, currentOwner_)) {
            return *access;
        }
    }
    return std::nullopt;
}

std::optional<SemanticEnumAccessInfo> MirLowerer::semanticEnumAccessForExpr(const Expr& expr) const {
    for (auto access = semanticInfo_.enumAccesses.rbegin(); access != semanticInfo_.enumAccesses.rend(); ++access) {
        bool id_match = (expr.id != 0 && access->nodeId == expr.id);
        if ((id_match || same_span(access->span, expr.span)) &&
            owner_matches(access->owner, currentOwner_)) {
            return *access;
        }
    }
    return std::nullopt;
}

MirType MirLowerer::lowerAstType(const Type& type) const {
    MirType lowered = lowerType(type);
    if (lowered.kind == MirTypeKind::Struct && lowered.structName &&
        enumDefs_.count(*lowered.structName) != 0) {
        return MirType::enumType(*lowered.structName);
    }
    if (lowered.kind == MirTypeKind::Tuple || lowered.kind == MirTypeKind::List) {
        for (std::size_t i = 0; i < lowered.elements.size() && i < type.elements.size(); ++i) {
            lowered.elements[i] = lowerAstType(type.elements[i]);
        }
    }
    if (lowered.kind == MirTypeKind::Callable && lowered.callableReturn && type.callableReturn) {
        *lowered.callableReturn = lowerAstType(*type.callableReturn);
    }
    return lowered;
}

std::optional<SemanticDeclarationInfo> MirLowerer::semanticDeclarationForStmt(const Stmt& stmt, const std::string& name) const {
    for (auto declaration = semanticInfo_.declarations.rbegin(); declaration != semanticInfo_.declarations.rend(); ++declaration) {
        bool id_match = (stmt.id != 0 && declaration->nodeId == stmt.id);
        if (declaration->name == name && (id_match || same_span(declaration->span, stmt.span)) &&
            owner_matches(declaration->owner, currentOwner_)) {
            return *declaration;
        }
    }
    return std::nullopt;
}

std::optional<MirType> MirLowerer::semanticTypeForExpr(const Expr& expr) const {
    for (auto info = semanticInfo_.exprs.rbegin(); info != semanticInfo_.exprs.rend(); ++info) {
        bool id_match = (expr.id != 0 && info->nodeId == expr.id);
        if ((id_match || same_span(info->span, expr.span)) &&
            owner_matches(info->owner, currentOwner_)) {
            return lowerType(info->type);
        }
    }
    return std::nullopt;
}

std::variant<MirType, Diagnostic> MirLowerer::requiredSemanticTypeForExpr(const Expr& expr, const std::string& context) {
    auto type = semanticTypeForExpr(expr);
    if (!type) {
        return errorSpan(expr.span, "MIR lowering missing semantic expression type info for " + context);
    }
    return *type;
}

void MirLowerer::bindSymbol(const std::string& name, MirType type) {
    currentSymbols_[name] = std::move(type);
}

std::optional<MirType> MirLowerer::findSymbol(const std::string& name) const {
    auto local = currentSymbols_.find(name);
    if (local != currentSymbols_.end()) {
        return local->second;
    }
    auto global = globalSymbols_.find(name);
    if (global != globalSymbols_.end()) {
        return global->second;
    }
    return std::nullopt;
}

Diagnostic MirLowerer::error(const std::string& message) {
    Diagnostic diagnostic = Diagnostic::error(DiagnosticCode::MirError, message);
    lastDiagnostic_ = diagnostic;
    return diagnostic;
}

Diagnostic MirLowerer::errorSpan(const SourceSpan& span, const std::string& message) {
    Diagnostic diagnostic = Diagnostic::error(DiagnosticCode::MirError, message).withSourceSpan(span);
    lastDiagnostic_ = diagnostic;
    return diagnostic;
}
