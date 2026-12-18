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

bool same_span(const SourceSpan& lhs, const SourceSpan& rhs) {
    return lhs.line == rhs.line && lhs.column == rhs.column;
}

bool owner_matches(const std::optional<std::string>& lhs, const std::optional<std::string>& rhs) {
    return lhs == rhs;
}

bool is_none(const FeValue& value) {
    return std::holds_alternative<std::monostate>(value.value);
}

std::variant<double, Diagnostic> as_double(const FeValue& value, const SourceSpan& span) {
    if (const auto* intValue = std::get_if<std::int64_t>(&value.value)) {
        return static_cast<double>(*intValue);
    }
    if (const auto* floatValue = std::get_if<double>(&value.value)) {
        return *floatValue;
    }
    return Diagnostic::error(DiagnosticCode::FrontendIrError, "Expected numeric constant").withSourceSpan(span);
}

std::variant<std::int64_t, Diagnostic> as_int(const FeValue& value, const SourceSpan& span) {
    if (const auto* intValue = std::get_if<std::int64_t>(&value.value)) {
        return *intValue;
    }
    return Diagnostic::error(DiagnosticCode::FrontendIrError, "Expected integer constant").withSourceSpan(span);
}

std::variant<bool, Diagnostic> as_bool(const FeValue& value, const SourceSpan& span) {
    if (const auto* boolValue = std::get_if<bool>(&value.value)) {
        return *boolValue;
    }
    return Diagnostic::error(DiagnosticCode::FrontendIrError, "Expected boolean constant").withSourceSpan(span);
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

bool body_has_return(const std::vector<FeStmt>& body) {
    for (const auto& stmt : body) {
        if (std::holds_alternative<FeReturnStmt>(stmt.kind)) {
            return true;
        }
        if (const auto* if_stmt = std::get_if<FeIfStmt>(&stmt.kind)) {
            if (body_has_return(if_stmt->thenBody) || body_has_return(if_stmt->elseBody)) {
                return true;
            }
            for (const auto& branch : if_stmt->elifBodies) {
                if (body_has_return(branch.body)) {
                    return true;
                }
            }
        } else if (const auto* loop_stmt = std::get_if<FeLoopStmt>(&stmt.kind)) {
            if (body_has_return(loop_stmt->body)) {
                return true;
            }
        }
    }
    return false;
}

std::string fe_type_to_string(const FeType& type) {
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
                out << fe_type_to_string(type.elements[index]);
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
                out << fe_type_to_string(type.elements[index]);
            }
            out << ']';
            return out.str();
        }
        case FeTypeKind::Callable:
            return "callable -> " + (type.callableReturn ? fe_type_to_string(*type.callableReturn) : "void");
        case FeTypeKind::None:
            return "none";
        case FeTypeKind::Struct:
            return type.structName.value_or("struct");
        case FeTypeKind::Enum:
            return type.enumName.value_or("enum");
    }
    return "unknown";
}

std::string fe_value_to_string(const FeValue& value) {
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
                    out << fe_value_to_string(inner.values[index]);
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
                    out << fe_value_to_string(inner.values[index]);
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

std::string fe_binary_op_name(FeBinaryOp op) {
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

void append_expr(std::ostringstream& out, const FeExprPtr& expr);

void append_args(std::ostringstream& out, const std::vector<FeCallArg>& args) {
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

void append_expr(std::ostringstream& out, const FeExprPtr& expr) {
    std::visit(
        [&](const auto& value) {
            using T = std::decay_t<decltype(value)>;
            if constexpr (std::is_same_v<T, FeConstantExpr>) {
                out << fe_value_to_string(value.value);
            } else if constexpr (std::is_same_v<T, FeVarExpr>) {
                out << value.symbol;
            } else if constexpr (std::is_same_v<T, FeCallExpr>) {
                out << value.callee << '(';
                append_args(out, value.args);
                out << ')';
            } else if constexpr (std::is_same_v<T, FeApplyExpr>) {
                out << "apply(";
                append_expr(out, value.callee);
                if (!value.args.empty()) {
                    out << ", ";
                    append_args(out, value.args);
                }
                out << ')';
            } else if constexpr (std::is_same_v<T, FeTupleExpr>) {
                out << '(';
                for (std::size_t index = 0; index < value.elements.size(); ++index) {
                    if (index != 0) {
                        out << ", ";
                    }
                    append_expr(out, value.elements[index]);
                }
                out << ')';
            } else if constexpr (std::is_same_v<T, FeListExpr>) {
                out << '[';
                for (std::size_t index = 0; index < value.elements.size(); ++index) {
                    if (index != 0) {
                        out << ", ";
                    }
                    append_expr(out, value.elements[index]);
                }
                out << ']';
            } else if constexpr (std::is_same_v<T, FeBinaryExpr>) {
                out << '(';
                append_expr(out, value.lhs);
                out << ' ' << fe_binary_op_name(value.op) << ' ';
                append_expr(out, value.rhs);
                out << ')';
            } else if constexpr (std::is_same_v<T, FeIfThenElseExpr>) {
                out << "if ";
                append_expr(out, value.condition);
                out << " then ";
                append_expr(out, value.thenExpr);
                out << " else ";
                append_expr(out, value.elseExpr);
            } else if constexpr (std::is_same_v<T, FeConstructExpr>) {
                out << value.structName << '(';
                for (std::size_t index = 0; index < value.fields.size(); ++index) {
                    if (index != 0) {
                        out << ", ";
                    }
                    out << value.fields[index].first << ": ";
                    append_expr(out, value.fields[index].second);
                }
                out << ')';
            } else if constexpr (std::is_same_v<T, FeFieldAccessExpr>) {
                append_expr(out, value.object);
                out << '.' << value.fieldName;
            }
        },
        expr->kind
    );
}

void append_stmt(std::ostringstream& out, const FeStmt& stmt, std::size_t indent) {
    const std::string pad(indent, ' ');
    std::visit(
        [&](const auto& value) {
            using T = std::decay_t<decltype(value)>;
            out << pad;
            if constexpr (std::is_same_v<T, FeVarDeclStmt>) {
                out  << value.name << ": "
                    << fe_type_to_string(value.type);
                if (value.hasValue && value.value) {
                    out << " = ";
                    append_expr(out, value.value);
                }
                out << '\n';
            } else if constexpr (std::is_same_v<T, FeAssignStmt>) {
                out << "assign " << value.name << " = ";
                append_expr(out, value.value);
                out << '\n';
            } else if constexpr (std::is_same_v<T, FeFieldAssignStmt>) {
                out << "assign " << value.rootVar;
                for (const auto& field : value.fieldPath) {
                    out << '.' << field;
                }
                out << " = ";
                append_expr(out, value.value);
                out << '\n';
            } else if constexpr (std::is_same_v<T, FeReturnStmt>) {
                out << "return ";
                append_expr(out, value.value);
                out << '\n';
            } else if constexpr (std::is_same_v<T, FeExprStmt>) {
                out << "expr ";
                append_expr(out, value.value);
                out << '\n';
            } else if constexpr (std::is_same_v<T, FeIfStmt>) {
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
            } else if constexpr (std::is_same_v<T, FeLoopStmt>) {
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
            } else if constexpr (std::is_same_v<T, FeBreakStmt>) {
                out << "break\n";
            }
        },
        stmt.kind
    );
}

} // namespace

FeType FeType::unknown() {
    FeType type;
    type.kind = FeTypeKind::Unknown;
    return type;
}

FeType FeType::intType() {
    FeType type;
    type.kind = FeTypeKind::Int;
    return type;
}

FeType FeType::int16() {
    FeType type = intType();
    type.scalarDtype = "int16";
    return type;
}

FeType FeType::int32() {
    FeType type = intType();
    type.scalarDtype = "int32";
    return type;
}

FeType FeType::int64() {
    FeType type = intType();
    type.scalarDtype = "int64";
    return type;
}

FeType FeType::floatType() {
    FeType type;
    type.kind = FeTypeKind::Float;
    return type;
}

FeType FeType::float16() {
    FeType type = floatType();
    type.scalarDtype = "float16";
    return type;
}

FeType FeType::float32() {
    FeType type = floatType();
    type.scalarDtype = "float32";
    return type;
}

FeType FeType::float64() {
    FeType type = floatType();
    type.scalarDtype = "float64";
    return type;
}

FeType FeType::strType() {
    FeType type;
    type.kind = FeTypeKind::Str;
    return type;
}

FeType FeType::boolType() {
    FeType type;
    type.kind = FeTypeKind::Bool;
    return type;
}

FeType FeType::tensor(
    std::optional<std::string> dtype,
    std::optional<std::string> shape_expr,
    std::optional<std::size_t> rank
) {
    FeType type;
    type.kind = FeTypeKind::Tensor;
    type.tensorDtype = std::move(dtype);
    type.tensorShapeExpr = std::move(shape_expr);
    type.tensorRank = rank;
    return type;
}

FeType FeType::tuple(std::vector<FeType> elements) {
    FeType type;
    type.kind = FeTypeKind::Tuple;
    type.elements = std::move(elements);
    return type;
}

FeType FeType::list(std::vector<FeType> elements) {
    FeType type;
    type.kind = FeTypeKind::List;
    type.elements = std::move(elements);
    return type;
}

FeType FeType::callable(FeType returnType) {
    FeType type;
    type.kind = FeTypeKind::Callable;
    type.callableReturn = std::make_shared<FeType>(std::move(returnType));
    return type;
}

FeType FeType::voidType() {
    return FeType{};
}

FeType FeType::none() {
    FeType type;
    type.kind = FeTypeKind::None;
    return type;
}

FeType FeType::structType(std::string name) {
    FeType type;
    type.kind = FeTypeKind::Struct;
    type.structName = std::move(name);
    return type;
}

FeType FeType::enumType(std::string name) {
    FeType type;
    type.kind = FeTypeKind::Enum;
    type.enumName = std::move(name);
    return type;
}

FeValue FeValue::none() {
    return FeValue{};
}

FeValue FeValue::intValue(std::int64_t value) {
    FeValue result;
    result.value = value;
    return result;
}

FeValue FeValue::floatValue(double value) {
    FeValue result;
    result.value = value;
    return result;
}

FeValue FeValue::boolValue(bool value) {
    FeValue result;
    result.value = value;
    return result;
}

FeValue FeValue::stringValue(std::string value) {
    FeValue result;
    result.value = std::move(value);
    return result;
}

FeValue FeValue::tupleValue(std::vector<FeValue> values) {
    FeValue result;
    result.value = FeTupleValue{std::move(values)};
    return result;
}

FeValue FeValue::listValue(std::vector<FeValue> values) {
    FeValue result;
    result.value = FeListValue{std::move(values)};
    return result;
}

FeValue FeValue::enumValue(std::string enumName, std::string variantName, std::int64_t ordinal) {
    FeValue result;
    result.value = FeEnumValue{std::move(enumName), std::move(variantName), ordinal};
    return result;
}

FeExprPtr FeExpr::constant(Arena& arena, FeValue value, FeType type) {
    auto expr = arena.allocate<FeExpr>();
    expr->type = std::move(type);
    expr->kind = FeConstantExpr{std::move(value)};
    return expr;
}

FeExprPtr FeExpr::var(Arena& arena, std::string symbol, FeType type) {
    auto expr = arena.allocate<FeExpr>();
    expr->type = std::move(type);
    expr->kind = FeVarExpr{std::move(symbol)};
    return expr;
}

FeExprPtr FeExpr::call(Arena& arena, std::string callee, std::vector<FeCallArg> args, FeType type) {
    auto expr = arena.allocate<FeExpr>();
    expr->type = std::move(type);
    expr->kind = FeCallExpr{std::move(callee), std::move(args)};
    return expr;
}

FeExprPtr FeExpr::layerCtor(Arena& arena, std::string callee, std::vector<FeCallArg> args, FeType type) {
    return FeExpr::call(arena, std::move(callee), std::move(args), std::move(type));
}

FeExprPtr FeExpr::apply(Arena& arena, FeExprPtr callee, std::vector<FeCallArg> args, FeType type) {
    auto expr = arena.allocate<FeExpr>();
    expr->type = std::move(type);
    expr->kind = FeApplyExpr{std::move(callee), std::move(args)};
    return expr;
}

FeExprPtr FeExpr::tuple(Arena& arena, std::vector<FeExprPtr> elements, FeType type) {
    auto expr = arena.allocate<FeExpr>();
    expr->type = std::move(type);
    expr->kind = FeTupleExpr{std::move(elements)};
    return expr;
}

FeExprPtr FeExpr::list(Arena& arena, std::vector<FeExprPtr> elements, FeType type) {
    auto expr = arena.allocate<FeExpr>();
    expr->type = std::move(type);
    expr->kind = FeListExpr{std::move(elements)};
    return expr;
}

FeExprPtr FeExpr::binary(Arena& arena, FeBinaryOp op, FeExprPtr lhs, FeExprPtr rhs, FeType type) {
    auto expr = arena.allocate<FeExpr>();
    expr->type = std::move(type);
    expr->kind = FeBinaryExpr{op, std::move(lhs), std::move(rhs)};
    return expr;
}

FeExprPtr FeExpr::ifThenElse(Arena& arena, FeExprPtr condition, FeExprPtr thenExpr, FeExprPtr elseExpr, FeType type) {
    auto expr = arena.allocate<FeExpr>();
    expr->type = std::move(type);
    expr->kind = FeIfThenElseExpr{std::move(condition), std::move(thenExpr), std::move(elseExpr)};
    return expr;
}

FeExprPtr FeExpr::construct(Arena& arena, std::string structName, std::vector<std::pair<std::string, FeExprPtr>> fields, FeType type) {
    auto expr = arena.allocate<FeExpr>();
    expr->type = std::move(type);
    expr->kind = FeConstructExpr{std::move(structName), std::move(fields)};
    return expr;
}

FeExprPtr FeExpr::fieldAccess(Arena& arena, FeExprPtr object, std::string fieldName, FeType type) {
    auto expr = arena.allocate<FeExpr>();
    expr->type = std::move(type);
    expr->kind = FeFieldAccessExpr{std::move(object), std::move(fieldName)};
    return expr;
}

FeType lowerType(const Type& type) {
    switch (type.base) {
        case TypeBase::Unknown:
            return FeType::unknown();
        case TypeBase::Int:
            if (type.scalarDtype == "int16") {
                return FeType::int16();
            }
            if (type.scalarDtype == "int32") {
                return FeType::int32();
            }
            if (type.scalarDtype == "int64") {
                return FeType::int64();
            }
            return FeType::intType();
        case TypeBase::Float:
            if (type.scalarDtype == "float16") {
                return FeType::float16();
            }
            if (type.scalarDtype == "float32") {
                return FeType::float32();
            }
            if (type.scalarDtype == "float64") {
                return FeType::float64();
            }
            return FeType::floatType();
        case TypeBase::Bool:
            return FeType::boolType();
        case TypeBase::Str:
            return FeType::strType();
        case TypeBase::Tensor:
            return FeType::tensor(type.tensorDtype, type.tensorShapeExpr, type.tensorRank);
        case TypeBase::Tuple: {
            std::vector<FeType> elements;
            for (const auto& element : type.elements) {
                elements.push_back(lowerType(element));
            }
            return FeType::tuple(std::move(elements));
        }
        case TypeBase::List: {
            std::vector<FeType> elements;
            for (const auto& element : type.elements) {
                elements.push_back(lowerType(element));
            }
            return FeType::list(std::move(elements));
        }
        case TypeBase::Callable:
            return FeType::callable(type.callableReturn ? lowerType(*type.callableReturn)
                                                         : FeType::voidType());
        case TypeBase::None:
            return FeType::none();
        case TypeBase::Struct:
            return FeType::structType(type.structName.value_or(""));
        case TypeBase::Enum:
            return FeType::enumType(type.structName.value_or(""));
    }
    return FeType::unknown();
}

std::variant<FeBinaryOp, Diagnostic> lowerBinaryOp(TokenType token, const SourceSpan& span) {
    switch (token) {
        case TokenType::Plus:
            return FeBinaryOp::Add;
        case TokenType::Minus:
            return FeBinaryOp::Sub;
        case TokenType::Star:
            return FeBinaryOp::Mul;
        case TokenType::Slash:
            return FeBinaryOp::Div;
        case TokenType::DoubleSlash:
            return FeBinaryOp::FloorDiv;
        case TokenType::EqEq:
            return FeBinaryOp::Eq;
        case TokenType::Neq:
            return FeBinaryOp::NotEq;
        case TokenType::Lt:
            return FeBinaryOp::Lt;
        case TokenType::Gt:
            return FeBinaryOp::Gt;
        case TokenType::LtEq:
            return FeBinaryOp::LtEq;
        case TokenType::GtEq:
            return FeBinaryOp::GtEq;
        case TokenType::AmpAmp:
            return FeBinaryOp::And;
        case TokenType::PipePipe:
            return FeBinaryOp::Or;
        case TokenType::Bang:
            return FeBinaryOp::Not;
        default:
            return Diagnostic::error(DiagnosticCode::FrontendIrError, "unsupported binary operator").withSourceSpan(span);
    }
}

std::string loweredModuleSummary(const LoweredModule& module) {
    std::ostringstream out;
    out << "lowered=configs:" << module.configs.size()
        << " trains:" << module.trains.size()
        << " functions:" << module.functions.size()
        << " globals:" << module.globals.size()
        << " executionPlan:" << (module.executionPlan ? "yes" : "no");
    return out.str();
}

std::string frontendIrToString(const LoweredModule& module) {
    std::ostringstream out;
    out << loweredModuleSummary(module) << '\n';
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
            out << layer.params[index].first << ": " << fe_type_to_string(layer.params[index].second);
        }
        out << ") -> " << fe_type_to_string(layer.returnType) << '\n';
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
            out << function.params[index].first << ": " << fe_type_to_string(function.params[index].second);
        }
        out << ") -> " << fe_type_to_string(function.returnType) << '\n';
        for (const auto& stmt : function.body) {
            append_stmt(out, stmt, 2);
        }
    }
    for (const auto& stmt : module.globals) {
        append_stmt(out, stmt, 0);
    }
    return out.str();
}

FrontendLowerer::FrontendLowerer(const Program& program, const SemanticInfo& semantic_info)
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

std::optional<Diagnostic> FrontendLowerer::takeLastDiagnostic() {
    auto diagnostic = lastDiagnostic_;
    lastDiagnostic_.reset();
    return diagnostic;
}

FrontendResult FrontendLowerer::lower() {
    if (!arena_) {
        arena_ = std::make_unique<Arena>();
    }
    LoweredModule module;
    for (const auto& config : program_.configs) {
        TYSOR_ASSIGN_OR_RETURN(FeConfig lowered_config, lowerConfig(config));
        module.configs.push_back(std::move(lowered_config));
        if (is_train_config(config)) {
            TYSOR_ASSIGN_OR_RETURN(FeTrain lowered_train, lowerTrainConfig(config));
            module.trains.push_back(std::move(lowered_train));
        }
    }

    for (const auto& e : program_.enums) {
        module.enums.push_back(FeEnumDecl{e.name, e.variants});
    }

    for (const auto& s : program_.structs) {
        TYSOR_ASSIGN_OR_RETURN(FeStructDecl lowered_struct, lowerStructDecl(s));
        module.structs.push_back(std::move(lowered_struct));
    }

    currentSymbols_.clear();
    // Lower global statements.
    for (const auto& stmt : program_.globals) {
        TYSOR_ASSIGN_OR_RETURN(FeStmt lowered, lowerStmt(stmt));
        module.globals.push_back(std::move(lowered));
    }
    for (const auto& layer : program_.layers) {
        TYSOR_ASSIGN_OR_RETURN(FeLayer lowered, lowerLayer(layer));
        module.layers.push_back(std::move(lowered));
    }
    for (const auto& function : program_.functions) {
        TYSOR_ASSIGN_OR_RETURN(FeFunction lowered, lowerFunction(function));
        module.functions.push_back(std::move(lowered));
    }

    const bool has_model_layer = std::any_of(module.layers.begin(), module.layers.end(), [](const FeLayer& layer) {
        return layer.name == "model";
    });
    const bool has_model_train = std::any_of(module.trains.begin(), module.trains.end(), [](const FeTrain& train) {
        return train.name == "model";
    });
    if (has_model_layer && has_model_train) {
        TYSOR_ASSIGN_OR_RETURN(FeExecutionPlan plan, buildExecutionPlan(module));
        module.executionPlan = std::move(plan);
    }
    module.arena = std::move(arena_);
    return module;
}

std::variant<FeExprPtr, Diagnostic> FrontendLowerer::lowerIdentifierExpr(const Expr& expr, const IdentifierExpr& ident) {
    if (ident.name == "None") {
        return FeExpr::constant(*arena_, FeValue::none(), FeType::none());
    }
    auto identifier = semanticIdentifierForExpr(expr, ident.name);
    if (!identifier) {
        return errorSpan(expr.span, "Frontend lowering missing semantic identifier info for '" + ident.name + "'");
    }
    if (identifier->target == SemanticSymbolKind::Config) {
        return errorSpan(expr.span, "Config object '" + ident.name + "' cannot appear directly in lowered IR");
    }
    return FeExpr::var(*arena_, ident.name, lowerType(identifier->type));
}

std::variant<FeExprPtr, Diagnostic> FrontendLowerer::lowerCallExpr(const Expr& expr, const CallExpr& call) {
    auto semantic_call = semanticCallForExpr(expr, call.callee);
    if (!semantic_call) {
        return errorSpan(expr.span, "Frontend lowering missing semantic call info for '" + call.callee + "'");
    }
    std::vector<FeCallArg> args;
    for (const auto& arg : call.args) {
        TYSOR_ASSIGN_OR_RETURN(FeExprPtr lowered, lowerExpr(*arg.value));
        args.push_back(FeCallArg{arg.name, std::move(lowered)});
    }
    FeType resultType = lowerType(semantic_call->resultType);
    if (semantic_call->target == SemanticCallTargetKind::StructConstructor) {
        auto s_it = structDefs_.find(call.callee);
        if (s_it == structDefs_.end()) {
            return errorSpan(expr.span, "Frontend lowering missing struct definition for '" + call.callee + "'");
        }
        const StructDecl* s = s_it->second;
        std::vector<FeExprPtr> slot_values(s->fields.size(), nullptr);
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
        std::vector<std::pair<std::string, FeExprPtr>> ordered_fields;
        ordered_fields.reserve(s->fields.size());
        for (std::size_t idx = 0; idx < s->fields.size(); ++idx) {
            FeExprPtr val = slot_values[idx];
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
        return FeExpr::construct(*arena_, call.callee, std::move(ordered_fields), resultType);
    }
    if (semantic_call->target == SemanticCallTargetKind::CallableLocal) {
        auto symbol = findSymbol(call.callee);
        if (!symbol) {
            return errorSpan(expr.span, "Frontend lowering could not resolve callable '" + call.callee + "'");
        }
        return FeExpr::apply(*arena_, FeExpr::var(*arena_, call.callee, *symbol), std::move(args), resultType);
    }
    if (isCallableLibraryOp(call.callee) && resultType.kind == FeTypeKind::Callable) {
        return FeExpr::layerCtor(*arena_, call.callee, std::move(args), resultType);
    }
    return FeExpr::call(*arena_, call.callee, std::move(args), resultType);
}

std::variant<FeExprPtr, Diagnostic> FrontendLowerer::lowerBinaryExpr(const Expr& expr, const BinaryExpr& binary) {
    if (binary.op == TokenType::Dot) {
        if (auto access = semanticConfigFieldAccessForExpr(expr)) {
            TYSOR_ASSIGN_OR_RETURN(FeValue constant, evalConfigField(access->configName, access->fieldName, expr.span));
            return FeExpr::constant(*arena_, std::move(constant), lowerType(access->fieldType));
        }
        if (auto enum_access = semanticEnumAccessForExpr(expr)) {
            return FeExpr::constant(
                *arena_,
                FeValue::enumValue(enum_access->enumName, enum_access->variantName,
                                   static_cast<std::int64_t>(enum_access->ordinal)),
                FeType::enumType(enum_access->enumName));
        }
        const auto* rhs_id = std::get_if<IdentifierExpr>(&binary.rhs->kind);
        if (rhs_id == nullptr) {
            return errorSpan(expr.span, "Expected field identifier after '.'");
        }
        TYSOR_ASSIGN_OR_RETURN(FeExprPtr object, lowerExpr(*binary.lhs));
        TYSOR_ASSIGN_OR_RETURN(FeType type, requiredSemanticTypeForExpr(expr, "field access"));
        return FeExpr::fieldAccess(*arena_, std::move(object), rhs_id->name, std::move(type));
    }
    TYSOR_ASSIGN_OR_RETURN(FeBinaryOp op, lowerBinaryOp(binary.op, expr.span));
    TYSOR_ASSIGN_OR_RETURN(FeExprPtr lhs, lowerExpr(*binary.lhs));
    TYSOR_ASSIGN_OR_RETURN(FeExprPtr rhs, lowerExpr(*binary.rhs));
    TYSOR_ASSIGN_OR_RETURN(FeType type, requiredSemanticTypeForExpr(expr, "binary expression"));
    return FeExpr::binary(*arena_, op, std::move(lhs), std::move(rhs), std::move(type));
}

std::variant<FeExprPtr, Diagnostic> FrontendLowerer::lowerUnaryExpr(const Expr& expr, const UnaryExpr& unary) {
    TYSOR_ASSIGN_OR_RETURN(FeExprPtr operand, lowerExpr(*unary.operand));
    TYSOR_ASSIGN_OR_RETURN(FeType type, requiredSemanticTypeForExpr(expr, "unary expression"));
    if (unary.op == TokenType::Minus) {
        return FeExpr::binary(*arena_,
            FeBinaryOp::Sub,
            FeExpr::constant(*arena_, FeValue::intValue(0), FeType::intType()),
            std::move(operand),
            std::move(type)
        );
    }
    TYSOR_ASSIGN_OR_RETURN(FeBinaryOp op, lowerBinaryOp(unary.op, expr.span));
    return FeExpr::binary(*arena_,
        op,
        std::move(operand),
        FeExpr::constant(*arena_, FeValue::boolValue(false), FeType::boolType()),
        std::move(type)
    );
}

std::variant<FeExprPtr, Diagnostic> FrontendLowerer::lowerExpr(const Expr& expr) {
    return std::visit(
        [&](const auto& value) -> std::variant<FeExprPtr, Diagnostic> {
            using T = std::decay_t<decltype(value)>;
            if constexpr (std::is_same_v<T, IntLiteral>) {
                return FeExpr::constant(*arena_, FeValue::intValue(value.value), FeType::intType());
            } else if constexpr (std::is_same_v<T, FloatLiteral>) {
                return FeExpr::constant(*arena_, FeValue::floatValue(value.value), FeType::floatType());
            } else if constexpr (std::is_same_v<T, BoolLiteral>) {
                return FeExpr::constant(*arena_, FeValue::boolValue(value.value), FeType::boolType());
            } else if constexpr (std::is_same_v<T, StringLiteral>) {
                return FeExpr::constant(*arena_, FeValue::stringValue(value.value), FeType::voidType());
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
                TYSOR_ASSIGN_OR_RETURN(FeExprPtr condition, lowerExpr(*value.condition));
                TYSOR_ASSIGN_OR_RETURN(FeExprPtr thenExpr, lowerExpr(*value.thenExpr));
                TYSOR_ASSIGN_OR_RETURN(FeExprPtr elseExpr, lowerExpr(*value.elseExpr));
                TYSOR_ASSIGN_OR_RETURN(FeType type, requiredSemanticTypeForExpr(expr, "ternary expression"));
                return FeExpr::ifThenElse(*arena_, std::move(condition), std::move(thenExpr), std::move(elseExpr), std::move(type));
            } else if constexpr (std::is_same_v<T, TupleExpr> || std::is_same_v<T, ListExpr>) {
                std::vector<FeExprPtr> elements;
                for (const auto& element : value.elements) {
                    TYSOR_ASSIGN_OR_RETURN(FeExprPtr lowered, lowerExpr(*element));
                    elements.push_back(std::move(lowered));
                }
                TYSOR_ASSIGN_OR_RETURN(FeType type, requiredSemanticTypeForExpr(expr, std::is_same_v<T, TupleExpr> ? "tuple expression" : "list expression"));
                if constexpr (std::is_same_v<T, TupleExpr>) {
                    return FeExpr::tuple(*arena_, std::move(elements), std::move(type));
                } else {
                    return FeExpr::list(*arena_, std::move(elements), std::move(type));
                }
            } else if constexpr (std::is_same_v<T, ArrowExpr>) {
                return lowerArrowExpr(expr);
            }
        },
        expr.kind);
}

std::variant<FeExprPtr, Diagnostic> FrontendLowerer::lowerArrowExpr(const Expr& expr) {
    // Lowers an arrow expression (pipeline) like `x |> f()` by iteratively lowering
    // the source and applying each stage as if it were a function call or operation on the running value.
    const auto* arrow = std::get_if<ArrowExpr>(&expr.kind);
    if (arrow == nullptr) {
        return lowerExpr(expr);
    }
    TYSOR_ASSIGN_OR_RETURN(FeExprPtr value, lowerExpr(*arrow->source));
    for (const auto& stage : arrow->stages) {
        TYSOR_ASSIGN_OR_RETURN(value, lowerArrowStageExpr(*stage, value));
    }
    return value;
}

std::variant<FeExprPtr, Diagnostic> FrontendLowerer::lowerArrowCallStage(
    const std::string& callee,
    const std::vector<CallArgument>& args,
    const SourceSpan& span,
    FeExprPtr current
) {
    auto call = semanticCallForArrowStage(callee, span);
    if (!call) {
        return errorSpan(span, "Frontend lowering missing semantic call info for arrow stage '" + callee + "'");
    }
    return lowerSemanticArrowCallStage(*call, callee, args, std::move(current));
}

std::variant<FeExprPtr, Diagnostic> FrontendLowerer::lowerSemanticArrowCallStage(
    const SemanticCallInfo& call,
    const std::string& callee,
    const std::vector<CallArgument>& args,
    FeExprPtr current
) {
    auto append_args = [&](std::vector<FeCallArg>& target) -> std::optional<Diagnostic> {
        for (const auto& arg : args) {
            TYSOR_ASSIGN_OR_RETURN(FeExprPtr lowered, lowerExpr(*arg.value));
            target.push_back(FeCallArg{arg.name, std::move(lowered)});
        }
        return std::nullopt;
    };

    FeType resultType = lowerType(call.resultType);
    if (call.target == SemanticCallTargetKind::CallableLocal) {
        auto symbol = findSymbol(callee);
        if (!symbol) {
            return errorSpan(call.span, "Frontend lowering could not resolve callable '" + callee + "'");
        }
        std::vector<FeCallArg> apply_args{{std::nullopt, std::move(current)}};
        TYSOR_RETURN_IF_ERROR(append_args(apply_args));
        return FeExpr::apply(*arena_, FeExpr::var(*arena_, callee, *symbol), std::move(apply_args), resultType);
    }

    if (call.target == SemanticCallTargetKind::BuiltinFunction || call.target == SemanticCallTargetKind::Function) {
        auto global = globalSymbols_.find(callee);
        if (global != globalSymbols_.end() && global->second.kind == FeTypeKind::Callable) {
            std::vector<FeCallArg> ctor_args;
            TYSOR_RETURN_IF_ERROR(append_args(ctor_args));
            FeExprPtr callee_expr = FeExpr::call(*arena_, callee, std::move(ctor_args), global->second);
            return FeExpr::apply(*arena_, callee_expr, std::vector<FeCallArg>{{std::nullopt, std::move(current)}}, resultType);
        }
    }

    std::vector<FeCallArg> lowered_args{{std::nullopt, std::move(current)}};
    TYSOR_RETURN_IF_ERROR(append_args(lowered_args));
    return FeExpr::call(*arena_, callee, std::move(lowered_args), resultType);
}

std::variant<FeExprPtr, Diagnostic> FrontendLowerer::lowerArrowStageExpr(const Expr& expr, FeExprPtr current) {
    auto lower_sub = [&](const Expr& sub, const FeExprPtr& input) {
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
        TYSOR_ASSIGN_OR_RETURN(FeValue count, evalConstantExpr(*repeat->count));
        TYSOR_ASSIGN_OR_RETURN(std::int64_t repeat_value, as_int(count, repeat->count->span));
        FeExprPtr value = std::move(current);
        for (std::int64_t index = 0; index < repeat_value; ++index) {
            TYSOR_ASSIGN_OR_RETURN(value, lowerArrowCallStage(call->callee, call->args, repeat->stage->span, value));
        }
        return value;
    }
    if (const auto* binary = std::get_if<BinaryExpr>(&expr.kind)) {
        TYSOR_ASSIGN_OR_RETURN(FeExprPtr lhs, lower_sub(*binary->lhs, current));
        TYSOR_ASSIGN_OR_RETURN(FeExprPtr rhs, lower_sub(*binary->rhs, current));
        TYSOR_ASSIGN_OR_RETURN(FeBinaryOp op, lowerBinaryOp(binary->op, expr.span));
        TYSOR_ASSIGN_OR_RETURN(FeType type, requiredSemanticTypeForExpr(expr, "arrow binary expression"));
        return FeExpr::binary(*arena_, op, std::move(lhs), std::move(rhs), std::move(type));
    }
    if (const auto* unary = std::get_if<UnaryExpr>(&expr.kind)) {
        TYSOR_ASSIGN_OR_RETURN(FeExprPtr operand, lower_sub(*unary->operand, current));
        TYSOR_ASSIGN_OR_RETURN(FeType type, requiredSemanticTypeForExpr(expr, "arrow unary expression"));
        if (unary->op == TokenType::Minus) {
            return FeExpr::binary(*arena_,
                FeBinaryOp::Sub,
                FeExpr::constant(*arena_, FeValue::intValue(0), FeType::intType()),
                std::move(operand),
                std::move(type)
            );
        }
        TYSOR_ASSIGN_OR_RETURN(FeBinaryOp op, lowerBinaryOp(unary->op, expr.span));
        return FeExpr::binary(*arena_,
            op,
            std::move(operand),
            FeExpr::constant(*arena_, FeValue::boolValue(false), FeType::boolType()),
            std::move(type)
        );
    }
    if (const auto* ternary = std::get_if<TernaryExpr>(&expr.kind)) {
        TYSOR_ASSIGN_OR_RETURN(FeExprPtr condition, lower_sub(*ternary->condition, current));
        TYSOR_ASSIGN_OR_RETURN(FeExprPtr thenExpr, lower_sub(*ternary->thenExpr, current));
        TYSOR_ASSIGN_OR_RETURN(FeExprPtr elseExpr, lower_sub(*ternary->elseExpr, current));
        TYSOR_ASSIGN_OR_RETURN(FeType type, requiredSemanticTypeForExpr(expr, "arrow ternary expression"));
        return FeExpr::ifThenElse(*arena_, std::move(condition), std::move(thenExpr), std::move(elseExpr), std::move(type));
    }
    if (const auto* tuple = std::get_if<TupleExpr>(&expr.kind)) {
        std::vector<FeExprPtr> elements;
        for (const auto& element : tuple->elements) {
            TYSOR_ASSIGN_OR_RETURN(FeExprPtr lowered, lower_sub(*element, current));
            elements.push_back(std::move(lowered));
        }
        TYSOR_ASSIGN_OR_RETURN(FeType type, requiredSemanticTypeForExpr(expr, "arrow tuple expression"));
        return FeExpr::tuple(*arena_, std::move(elements), std::move(type));
    }
    if (const auto* list = std::get_if<ListExpr>(&expr.kind)) {
        std::vector<FeExprPtr> elements;
        for (const auto& element : list->elements) {
            TYSOR_ASSIGN_OR_RETURN(FeExprPtr lowered, lower_sub(*element, current));
            elements.push_back(std::move(lowered));
        }
        TYSOR_ASSIGN_OR_RETURN(FeType type, requiredSemanticTypeForExpr(expr, "arrow list expression"));
        return FeExpr::list(*arena_, std::move(elements), std::move(type));
    }
    if (countStageSites(expr) == 0) {
        return lowerExpr(expr);
    }
    return errorSpan(expr.span, "Unsupported compound arrow stage in frontend lowering");
}

std::variant<std::vector<FeStmt>, Diagnostic> FrontendLowerer::lowerScope(const Stmt& stmt) {
    const auto* scope = std::get_if<ScopeStmt>(&stmt.kind);
    if (scope == nullptr) {
        return errorSpan(stmt.span, "Expected scope statement while lowering");
    }
    auto saved = currentSymbols_;
    std::vector<FeStmt> lowered;
    for (const auto& child : scope->statements) {
        auto stmt_result = lowerStmt(child);
        if (const auto* diagnostic = std::get_if<Diagnostic>(&stmt_result)) {
            currentSymbols_ = saved;
            return *diagnostic;
        }
        lowered.push_back(std::get<FeStmt>(std::move(stmt_result)));
    }
    currentSymbols_ = saved;
    return lowered;
}

std::variant<FeStmt, Diagnostic> FrontendLowerer::lowerReturnStmt(const ReturnStmt& stmt) {
    TYSOR_ASSIGN_OR_RETURN(FeExprPtr lowered, lowerExpr(*stmt.value));
    return FeStmt{FeReturnStmt{std::move(lowered)}};
}

std::variant<FeStmt, Diagnostic> FrontendLowerer::lowerExprStmt(const ExprStmt& stmt) {
    TYSOR_ASSIGN_OR_RETURN(FeExprPtr lowered, lowerExpr(*stmt.value));
    return FeStmt{FeExprStmt{std::move(lowered)}};
}

std::variant<FeStmt, Diagnostic> FrontendLowerer::lowerVarDeclStmt(const Stmt& parent, const VarDecl& stmt) {
    auto declaration = semanticDeclarationForStmt(parent, stmt.name);
    if (!declaration) {
        return errorSpan(parent.span, "Frontend lowering missing semantic declaration info for '" + stmt.name + "'");
    }
    FeExprPtr lowered_value = nullptr;
    bool hasValue = false;
    if (stmt.init) {
        TYSOR_ASSIGN_OR_RETURN(lowered_value, lowerExpr(*stmt.init));
        hasValue = true;
    }
    FeType type = lowerType(declaration->finalType);
    bindSymbol(stmt.name, type);
    return FeStmt{FeVarDeclStmt{stmt.name, type, lowered_value, hasValue}};
}

std::variant<FeStmt, Diagnostic> FrontendLowerer::lowerAssignStmt(const Stmt& parent, const AssignStmt& stmt) {
    auto assignment = semanticAssignmentForStmt(parent, stmt.name);
    if (!assignment) {
        return errorSpan(parent.span, "Frontend lowering missing semantic assignment info for '" + stmt.name + "'");
    }
    TYSOR_ASSIGN_OR_RETURN(FeExprPtr lowered, lowerExpr(*stmt.value));
    bindSymbol(stmt.name, lowerType(assignment->targetType));
    return FeStmt{FeAssignStmt{stmt.name, std::move(lowered)}};
}

std::variant<FeStmt, Diagnostic> FrontendLowerer::lowerFieldAssignStmt(const Stmt& parent, const FieldAssignStmt& stmt) {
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
    TYSOR_ASSIGN_OR_RETURN(FeExprPtr lowered_value, lowerExpr(*stmt.value));
    return FeStmt{FeFieldAssignStmt{root_id->name, std::move(field_path), std::move(lowered_value)}};
}

std::variant<FeStmt, Diagnostic> FrontendLowerer::lowerIfStmt(const Stmt& parent, const IfStmt& stmt) {
    (void)parent;
    TYSOR_ASSIGN_OR_RETURN(FeExprPtr condition, lowerExpr(*stmt.condition));
    TYSOR_ASSIGN_OR_RETURN(std::vector<FeStmt> thenBody, lowerScope(*stmt.thenStmt));
    std::vector<FeElifBody> elifs;
    for (const auto& branch : stmt.elifs) {
        TYSOR_ASSIGN_OR_RETURN(FeExprPtr branch_condition, lowerExpr(*branch.condition));
        TYSOR_ASSIGN_OR_RETURN(std::vector<FeStmt> body, lowerScope(*branch.body));
        elifs.push_back(FeElifBody{std::move(branch_condition), std::move(body)});
    }
    std::vector<FeStmt> elseBody;
    if (stmt.elseStmt) {
        TYSOR_ASSIGN_OR_RETURN(elseBody, lowerScope(*stmt.elseStmt));
    }
    return FeStmt{FeIfStmt{
        std::move(condition),
        std::move(thenBody),
        std::move(elifs),
        std::move(elseBody),
    }};
}

std::variant<FeStmt, Diagnostic> FrontendLowerer::lowerLoopStmt(const Stmt& parent, const LoopStmt& stmt) {
    if (stmt.isRange) {
        TYSOR_ASSIGN_OR_RETURN(FeExprPtr range_start, lowerExpr(*stmt.rangeStart));
        TYSOR_ASSIGN_OR_RETURN(FeExprPtr range_end, lowerExpr(*stmt.rangeEnd));
        auto saved = currentSymbols_;
        FeType iter_type = FeType::int32();
        if (stmt.iterVar) {
            if (auto declaration = semanticDeclarationForStmt(parent, *stmt.iterVar)) {
                iter_type = lowerType(declaration->finalType);
            }
            bindSymbol(*stmt.iterVar, iter_type);
        }
        std::vector<FeStmt> body;
        if (const auto* scope = std::get_if<ScopeStmt>(&stmt.body->kind)) {
            for (const auto& child : scope->statements) {
                auto stmt_result = lowerStmt(child);
                if (const auto* diagnostic = std::get_if<Diagnostic>(&stmt_result)) {
                    currentSymbols_ = saved;
                    return *diagnostic;
                }
                body.push_back(std::get<FeStmt>(std::move(stmt_result)));
            }
        } else {
            auto lowered_body = lowerScope(*stmt.body);
            if (const auto* diagnostic = std::get_if<Diagnostic>(&lowered_body)) {
                currentSymbols_ = saved;
                return *diagnostic;
            }
            body = std::get<std::vector<FeStmt>>(std::move(lowered_body));
        }
        currentSymbols_ = saved;
        return FeStmt{FeLoopStmt{
            true,
            stmt.iterVar,
            std::move(iter_type),
            nullptr,
            std::move(range_start),
            std::move(range_end),
            std::move(body),
        }};
    }
    TYSOR_ASSIGN_OR_RETURN(FeExprPtr condition, lowerExpr(*stmt.condition));
    TYSOR_ASSIGN_OR_RETURN(std::vector<FeStmt> body, lowerScope(*stmt.body));
    return FeStmt{FeLoopStmt{
        false,
        std::nullopt,
        FeType::none(),
        std::move(condition),
        nullptr,
        nullptr,
        std::move(body),
    }};
}

std::variant<FeStmt, Diagnostic> FrontendLowerer::lowerStmt(const Stmt& stmt) {
    return std::visit(
        [&](const auto& value) -> std::variant<FeStmt, Diagnostic> {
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
                return errorSpan(stmt.span, "Nested standalone scope statements are not supported in FE lowering");
            } else if constexpr (std::is_same_v<T, IfStmt>) {
                return lowerIfStmt(stmt, value);
            } else if constexpr (std::is_same_v<T, LoopStmt>) {
                return lowerLoopStmt(stmt, value);
            } else if constexpr (std::is_same_v<T, BreakStmt>) {
                return FeStmt{FeBreakStmt{}};
            }
        },
        stmt.kind
    );
}

std::variant<FeStructDecl, Diagnostic> FrontendLowerer::lowerStructDecl(const StructDecl& s) {
    FeStructDecl lowered;
    lowered.name = s.name;
    lowered.fields.reserve(s.fields.size());
    for (const auto& field : s.fields) {
        FeExprPtr default_val = nullptr;
        if (field.init != nullptr) {
            TYSOR_ASSIGN_OR_RETURN(default_val, lowerExpr(*field.init));
        }
        lowered.fields.push_back(FeStructField{field.name, lowerAstType(field.type), default_val});
    }
    return lowered;
}

std::variant<FeFunction, Diagnostic> FrontendLowerer::lowerFunction(const Function& function) {
    FeFunction lowered;
    lowered.name = function.name;
    lowered.returnType = lowerAstType(function.returnType);
    auto saved_symbols = currentSymbols_;
    auto saved_owner = currentOwner_;
    currentSymbols_.clear();
    currentOwner_ = function.name;
    for (const auto& arg : function.args) {
        FeType type = lowerAstType(arg.type);
        lowered.params.push_back({arg.name, type});
        bindSymbol(arg.name, type);
    }
    auto body = lowerScope(function.body);
    currentSymbols_ = saved_symbols;
    currentOwner_ = saved_owner;
    TYSOR_ASSIGN_OR_RETURN(lowered.body, std::move(body));
    if (lowered.returnType.kind == FeTypeKind::Unknown && !body_has_return(lowered.body)) {
        lowered.returnType = FeType::none();
    }
    return lowered;
}

std::variant<FeLayer, Diagnostic> FrontendLowerer::lowerLayer(const Layer& layer) {
    FeLayer lowered;
    lowered.name = layer.name;
    lowered.returnType = lowerAstType(layer.returnType);
    auto saved_symbols = currentSymbols_;
    auto saved_owner = currentOwner_;
    currentSymbols_.clear();
    currentOwner_ = layer.name;
    for (const auto& arg : layer.args) {
        FeType type = lowerAstType(arg.type);
        lowered.params.push_back({arg.name, type});
        bindSymbol(arg.name, type);
    }
    auto body = lowerScope(layer.body);
    currentSymbols_ = saved_symbols;
    currentOwner_ = saved_owner;
    TYSOR_ASSIGN_OR_RETURN(lowered.body, std::move(body));
    if (lowered.returnType.kind == FeTypeKind::Unknown && !body_has_return(lowered.body)) {
        lowered.returnType = FeType::none();
    }
    for (const auto& stmt : lowered.body) {
        if (const auto* ret = std::get_if<FeReturnStmt>(&stmt.kind)) {
            if (const auto* var = std::get_if<FeVarExpr>(&ret->value->kind)) {
                lowered.namedOutputs.push_back({var->symbol, ret->value->type});
            } else if (const auto* tuple = std::get_if<FeTupleExpr>(&ret->value->kind)) {
                for (const auto& element : tuple->elements) {
                    if (const auto* var = std::get_if<FeVarExpr>(&element->kind)) {
                        lowered.namedOutputs.push_back({var->symbol, element->type});
                    }
                }
            }
        }
    }
    return lowered;
}

std::variant<FeConfig, Diagnostic> FrontendLowerer::lowerConfig(const Config& config) {
    FeConfig lowered;
    lowered.name = config.name;
    for (const auto& field : config.fields) {
        TYSOR_ASSIGN_OR_RETURN(FeValue value, evalConfigField(config.name, field.name, config.span));
        lowered.fields[field.name] = std::move(value);
    }
    return lowered;
}

std::variant<FeTrain, Diagnostic> FrontendLowerer::lowerTrainConfig(const Config& config) {
    FeTrain lowered;
    lowered.name = config.name;
    lowered.variantCount = 1;
    for (const auto& field : config.fields) {
        std::vector<FeValue> values;
        if (field.init) {
            TYSOR_ASSIGN_OR_RETURN(values, evalConstantFieldValues(*field.init));
        } else {
            values = {FeValue::none()};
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

std::variant<FeExecutionPlan, Diagnostic> FrontendLowerer::buildExecutionPlan(const LoweredModule& module) {
    auto model = std::find_if(module.layers.begin(), module.layers.end(), [](const FeLayer& layer) {
        return layer.name == "model";
    });
    auto train = std::find_if(module.trains.begin(), module.trains.end(), [](const FeTrain& item) {
        return item.name == "model";
    });
    if (model == module.layers.end() || train == module.trains.end()) {
        return error("Training config lowering requires layer model and config model");
    }
    FeExecutionPlan plan;
    plan.modelEntry = model->name;
    for (std::size_t index = 0; index < train->variantCount; ++index) {
        FeExecutionRun run;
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

bool FrontendLowerer::resolveObjectiveStmt(
    const FeStmt& stmt,
    const std::string& objectiveSymbol,
    FeExecutionRun& run
) const {
    return std::visit(
        [&](const auto& value) -> bool {
            using T = std::decay_t<decltype(value)>;
            if constexpr (std::is_same_v<T, FeVarDeclStmt>) {
                if (value.name != objectiveSymbol) {
                    return false;
                }
                run.objectiveSource = ObjectiveSource::Local;
                run.objectiveType = value.type;
                return true;
            } else if constexpr (std::is_same_v<T, FeAssignStmt>) {
                if (value.name != objectiveSymbol) {
                    return false;
                }
                run.objectiveSource = ObjectiveSource::Local;
                run.objectiveType = value.value->type;
                return true;
            } else if constexpr (std::is_same_v<T, FeIfStmt>) {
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
            } else if constexpr (std::is_same_v<T, FeLoopStmt>) {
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

std::variant<FeValue, Diagnostic> FrontendLowerer::evalConstantExpr(const Expr& expr) {
    return std::visit(
        [&](const auto& value) -> std::variant<FeValue, Diagnostic> {
            using T = std::decay_t<decltype(value)>;
            if constexpr (std::is_same_v<T, IntLiteral>) {
                return FeValue::intValue(value.value);
            } else if constexpr (std::is_same_v<T, FloatLiteral>) {
                return FeValue::floatValue(value.value);
            } else if constexpr (std::is_same_v<T, BoolLiteral>) {
                return FeValue::boolValue(value.value);
            } else if constexpr (std::is_same_v<T, StringLiteral>) {
                return FeValue::stringValue(value.value);
            } else if constexpr (std::is_same_v<T, IdentifierExpr>) {
                if (value.name == "None") {
                    return FeValue::none();
                }
                return FeValue::stringValue(value.name);
            } else if constexpr (std::is_same_v<T, TupleExpr> || std::is_same_v<T, ListExpr>) {
                std::vector<FeValue> values;
                values.reserve(value.elements.size());
                for (const auto& element : value.elements) {
                    TYSOR_ASSIGN_OR_RETURN(FeValue item, evalConstantExpr(*element));
                    values.push_back(std::move(item));
                }
                if constexpr (std::is_same_v<T, TupleExpr>) {
                    return FeValue::tupleValue(std::move(values));
                } else {
                    return FeValue::listValue(std::move(values));
                }
            } else if constexpr (std::is_same_v<T, UnaryExpr>) {
                TYSOR_ASSIGN_OR_RETURN(FeValue operand, evalConstantExpr(*value.operand));
                return evalUnary(value.op, operand, expr.span);
            } else if constexpr (std::is_same_v<T, BinaryExpr>) {
                if (value.op == TokenType::Dot) {
                    if (auto access = semanticConfigFieldAccessForExpr(expr)) {
                        return evalConfigField(access->configName, access->fieldName, expr.span);
                    }
                    if (auto enum_access = semanticEnumAccessForExpr(expr)) {
                        return FeValue::enumValue(enum_access->enumName, enum_access->variantName,
                                                  static_cast<std::int64_t>(enum_access->ordinal));
                    }
                    return errorSpan(expr.span, "Frontend lowering missing semantic config/enum access info");
                }
                TYSOR_ASSIGN_OR_RETURN(FeValue lhs, evalConstantExpr(*value.lhs));
                TYSOR_ASSIGN_OR_RETURN(FeValue rhs, evalConstantExpr(*value.rhs));
                return evalBinary(value.op, lhs, rhs, expr.span);
            } else if constexpr (std::is_same_v<T, TernaryExpr>) {
                TYSOR_ASSIGN_OR_RETURN(FeValue condition, evalConstantExpr(*value.condition));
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

std::variant<std::vector<FeValue>, Diagnostic> FrontendLowerer::evalConstantFieldValues(const Expr& expr) {
    auto eval_elements = [&](const std::vector<ExprPtr>& elements) -> std::variant<std::vector<FeValue>, Diagnostic> {
        std::vector<FeValue> values;
        values.reserve(elements.size());
        for (const auto& element : elements) {
            TYSOR_ASSIGN_OR_RETURN(FeValue item, evalConstantExpr(*element));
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
    TYSOR_ASSIGN_OR_RETURN(FeValue value, evalConstantExpr(expr));
    return std::vector<FeValue>{std::move(value)};
}

std::variant<FeValue, Diagnostic> FrontendLowerer::evalConfigField(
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
    cache.value = std::get<FeValue>(std::move(value));
    cache.computed = true;
    cache.inProgress = false;
    return cache.value;
}

std::variant<FeValue, Diagnostic> FrontendLowerer::evalBinary(TokenType op, const FeValue& lhs, const FeValue& rhs, const SourceSpan& span) {
    auto lhs_num = [&]() -> std::variant<double, Diagnostic> { return as_double(lhs, span); };
    auto rhs_num = [&]() -> std::variant<double, Diagnostic> { return as_double(rhs, span); };
    const bool both_int = std::holds_alternative<std::int64_t>(lhs.value) && std::holds_alternative<std::int64_t>(rhs.value);
    if (op == TokenType::Plus && std::holds_alternative<std::string>(lhs.value) &&
        std::holds_alternative<std::string>(rhs.value)) {
        return FeValue::stringValue(std::get<std::string>(lhs.value) +
                                    std::get<std::string>(rhs.value));
    }
    if (op == TokenType::Lt || op == TokenType::Gt || op == TokenType::LtEq ||
        op == TokenType::GtEq) {
        if (std::holds_alternative<std::string>(lhs.value) &&
            std::holds_alternative<std::string>(rhs.value)) {
            const auto& l = std::get<std::string>(lhs.value);
            const auto& r = std::get<std::string>(rhs.value);
            if (op == TokenType::Lt) return FeValue::boolValue(l < r);
            if (op == TokenType::Gt) return FeValue::boolValue(l > r);
            if (op == TokenType::LtEq) return FeValue::boolValue(l <= r);
            return FeValue::boolValue(l >= r);
        }
    }
    if (op == TokenType::Plus || op == TokenType::Minus || op == TokenType::Star || op == TokenType::DoubleSlash) {
        if (both_int) {
            const auto left = std::get<std::int64_t>(lhs.value);
            const auto right = std::get<std::int64_t>(rhs.value);
            if (op == TokenType::Plus) {
                return FeValue::intValue(left + right);
            }
            if (op == TokenType::Minus) {
                return FeValue::intValue(left - right);
            }
            if (op == TokenType::Star) {
                return FeValue::intValue(left * right);
            }
            if (right == 0) {
                return Diagnostic::error(DiagnosticCode::FrontendIrError, "Division by zero").withSourceSpan(span);
            }
            return FeValue::intValue(static_cast<std::int64_t>(std::floor(static_cast<double>(left) / static_cast<double>(right))));
        }
    }
    if (op == TokenType::Plus || op == TokenType::Minus || op == TokenType::Star ||
        op == TokenType::Slash || op == TokenType::DoubleSlash || op == TokenType::Lt ||
        op == TokenType::Gt || op == TokenType::LtEq || op == TokenType::GtEq) {
        TYSOR_ASSIGN_OR_RETURN(double l, lhs_num());
        TYSOR_ASSIGN_OR_RETURN(double r, rhs_num());
        switch (op) {
            case TokenType::Plus:
                return FeValue::floatValue(l + r);
            case TokenType::Minus:
                return FeValue::floatValue(l - r);
            case TokenType::Star:
                return FeValue::floatValue(l * r);
            case TokenType::Slash:
                if (r == 0.0) {
                    return Diagnostic::error(DiagnosticCode::FrontendIrError, "Division by zero").withSourceSpan(span);
                }
                return FeValue::floatValue(l / r);
            case TokenType::DoubleSlash:
                if (r == 0.0) {
                    return Diagnostic::error(DiagnosticCode::FrontendIrError, "Division by zero").withSourceSpan(span);
                }
                return FeValue::floatValue(std::floor(l / r));
            case TokenType::Lt:
                return FeValue::boolValue(l < r);
            case TokenType::Gt:
                return FeValue::boolValue(l > r);
            case TokenType::LtEq:
                return FeValue::boolValue(l <= r);
            case TokenType::GtEq:
                return FeValue::boolValue(l >= r);
            default:
                break;
        }
    }
    if (op == TokenType::EqEq) {
        if (is_none(lhs) || is_none(rhs)) {
            return FeValue::boolValue(is_none(lhs) && is_none(rhs));
        }
        if (std::holds_alternative<bool>(lhs.value) && std::holds_alternative<bool>(rhs.value)) {
            return FeValue::boolValue(std::get<bool>(lhs.value) == std::get<bool>(rhs.value));
        }
        if (std::holds_alternative<std::string>(lhs.value) && std::holds_alternative<std::string>(rhs.value)) {
            return FeValue::boolValue(std::get<std::string>(lhs.value) == std::get<std::string>(rhs.value));
        }
        if (std::holds_alternative<FeEnumValue>(lhs.value) && std::holds_alternative<FeEnumValue>(rhs.value)) {
            const auto& l = std::get<FeEnumValue>(lhs.value);
            const auto& r = std::get<FeEnumValue>(rhs.value);
            return FeValue::boolValue(l.enumName == r.enumName && l.ordinal == r.ordinal);
        }
        TYSOR_ASSIGN_OR_RETURN(double left, as_double(lhs, span));
        TYSOR_ASSIGN_OR_RETURN(double right, as_double(rhs, span));
        return FeValue::boolValue(std::abs(left - right) < 1e-12);
    }
    if (op == TokenType::Neq) {
        TYSOR_ASSIGN_OR_RETURN(FeValue equal, evalBinary(TokenType::EqEq, lhs, rhs, span));
        return FeValue::boolValue(!std::get<bool>(equal.value));
    }
    if (op == TokenType::AmpAmp || op == TokenType::PipePipe) {
        TYSOR_ASSIGN_OR_RETURN(bool left, as_bool(lhs, span));
        TYSOR_ASSIGN_OR_RETURN(bool right, as_bool(rhs, span));
        return FeValue::boolValue(op == TokenType::AmpAmp ? (left && right) : (left || right));
    }
    return errorSpan(span, "Constant evaluation failed: unsupported binary operator");
}

std::variant<FeValue, Diagnostic> FrontendLowerer::evalUnary(TokenType op, const FeValue& operand, const SourceSpan& span) {
    if (op == TokenType::Minus) {
        if (std::holds_alternative<std::int64_t>(operand.value)) {
            return FeValue::intValue(-std::get<std::int64_t>(operand.value));
        }
        TYSOR_ASSIGN_OR_RETURN(double value, as_double(operand, span));
        return FeValue::floatValue(-value);
    }
    if (op == TokenType::Bang) {
        TYSOR_ASSIGN_OR_RETURN(bool value, as_bool(operand, span));
        return FeValue::boolValue(!value);
    }
    return errorSpan(span, "Constant evaluation failed: unsupported unary operator");
}

std::optional<SemanticCallInfo> FrontendLowerer::semanticCallForExpr(const Expr& expr, const std::string& callee) const {
    for (auto call = semanticInfo_.calls.rbegin(); call != semanticInfo_.calls.rend(); ++call) {
        bool id_match = (expr.id != 0 && call->nodeId == expr.id);
        if (call->callee == callee && (id_match || same_span(call->span, expr.span)) && !call->arrowStage &&
            owner_matches(call->owner, currentOwner_)) {
            return *call;
        }
    }
    return std::nullopt;
}

std::optional<SemanticCallInfo> FrontendLowerer::semanticCallForArrowStage(const std::string& callee, const SourceSpan& span) const {
    for (auto call = semanticInfo_.calls.rbegin(); call != semanticInfo_.calls.rend(); ++call) {
        if (call->callee == callee && same_span(call->span, span) && call->arrowStage &&
            owner_matches(call->owner, currentOwner_)) {
            return *call;
        }
    }
    return std::nullopt;
}

std::optional<SemanticIdentifierInfo> FrontendLowerer::semanticIdentifierForExpr(const Expr& expr, const std::string& name) const {
    for (auto identifier = semanticInfo_.identifiers.rbegin(); identifier != semanticInfo_.identifiers.rend(); ++identifier) {
        bool id_match = (expr.id != 0 && identifier->nodeId == expr.id);
        if (identifier->name == name && (id_match || same_span(identifier->span, expr.span)) &&
            owner_matches(identifier->owner, currentOwner_)) {
            return *identifier;
        }
    }
    return std::nullopt;
}

std::optional<SemanticAssignmentInfo> FrontendLowerer::semanticAssignmentForStmt(const Stmt& stmt, const std::string& name) const {
    for (auto assignment = semanticInfo_.assignments.rbegin(); assignment != semanticInfo_.assignments.rend(); ++assignment) {
        bool id_match = (stmt.id != 0 && assignment->nodeId == stmt.id);
        if (assignment->targetName == name && (id_match || same_span(assignment->span, stmt.span)) &&
            owner_matches(assignment->owner, currentOwner_)) {
            return *assignment;
        }
    }
    return std::nullopt;
}

std::optional<SemanticConfigFieldAccessInfo> FrontendLowerer::semanticConfigFieldAccessForExpr(const Expr& expr) const {
    for (auto access = semanticInfo_.configFieldAccesses.rbegin(); access != semanticInfo_.configFieldAccesses.rend(); ++access) {
        bool id_match = (expr.id != 0 && access->nodeId == expr.id);
        if ((id_match || same_span(access->span, expr.span)) &&
            owner_matches(access->owner, currentOwner_)) {
            return *access;
        }
    }
    return std::nullopt;
}

std::optional<SemanticEnumAccessInfo> FrontendLowerer::semanticEnumAccessForExpr(const Expr& expr) const {
    for (auto access = semanticInfo_.enumAccesses.rbegin(); access != semanticInfo_.enumAccesses.rend(); ++access) {
        bool id_match = (expr.id != 0 && access->nodeId == expr.id);
        if ((id_match || same_span(access->span, expr.span)) &&
            owner_matches(access->owner, currentOwner_)) {
            return *access;
        }
    }
    return std::nullopt;
}

FeType FrontendLowerer::lowerAstType(const Type& type) const {
    FeType lowered = lowerType(type);
    if (lowered.kind == FeTypeKind::Struct && lowered.structName &&
        enumDefs_.count(*lowered.structName) != 0) {
        return FeType::enumType(*lowered.structName);
    }
    if (lowered.kind == FeTypeKind::Tuple || lowered.kind == FeTypeKind::List) {
        for (std::size_t i = 0; i < lowered.elements.size() && i < type.elements.size(); ++i) {
            lowered.elements[i] = lowerAstType(type.elements[i]);
        }
    }
    if (lowered.kind == FeTypeKind::Callable && lowered.callableReturn && type.callableReturn) {
        *lowered.callableReturn = lowerAstType(*type.callableReturn);
    }
    return lowered;
}

std::optional<SemanticDeclarationInfo> FrontendLowerer::semanticDeclarationForStmt(const Stmt& stmt, const std::string& name) const {
    for (auto declaration = semanticInfo_.declarations.rbegin(); declaration != semanticInfo_.declarations.rend(); ++declaration) {
        bool id_match = (stmt.id != 0 && declaration->nodeId == stmt.id);
        if (declaration->name == name && (id_match || same_span(declaration->span, stmt.span)) &&
            owner_matches(declaration->owner, currentOwner_)) {
            return *declaration;
        }
    }
    return std::nullopt;
}

std::optional<FeType> FrontendLowerer::semanticTypeForExpr(const Expr& expr) const {
    for (auto info = semanticInfo_.exprs.rbegin(); info != semanticInfo_.exprs.rend(); ++info) {
        bool id_match = (expr.id != 0 && info->nodeId == expr.id);
        if ((id_match || same_span(info->span, expr.span)) &&
            owner_matches(info->owner, currentOwner_)) {
            return lowerType(info->type);
        }
    }
    return std::nullopt;
}

std::variant<FeType, Diagnostic> FrontendLowerer::requiredSemanticTypeForExpr(const Expr& expr, const std::string& context) {
    auto type = semanticTypeForExpr(expr);
    if (!type) {
        return errorSpan(expr.span, "Frontend lowering missing semantic expression type info for " + context);
    }
    return *type;
}

void FrontendLowerer::bindSymbol(const std::string& name, FeType type) {
    currentSymbols_[name] = std::move(type);
}

std::optional<FeType> FrontendLowerer::findSymbol(const std::string& name) const {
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

Diagnostic FrontendLowerer::error(const std::string& message) {
    Diagnostic diagnostic = Diagnostic::error(DiagnosticCode::FrontendIrError, message);
    lastDiagnostic_ = diagnostic;
    return diagnostic;
}

Diagnostic FrontendLowerer::errorSpan(const SourceSpan& span, const std::string& message) {
    Diagnostic diagnostic = Diagnostic::error(DiagnosticCode::FrontendIrError, message).withSourceSpan(span);
    lastDiagnostic_ = diagnostic;
    return diagnostic;
}
