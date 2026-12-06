#include "frontend_ir.h"

#include <sstream>
#include <type_traits>
#include <utility>

namespace {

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
