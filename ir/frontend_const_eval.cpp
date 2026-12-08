#include "frontend_internal.h"

#include <cmath>
#include <type_traits>
#include <utility>

namespace frontend_detail {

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

} // namespace frontend_detail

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
                TYSOR_ASSIGN_OR_RETURN(bool bool_condition, frontend_detail::as_bool(condition, value.condition->span));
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
    auto lhs_num = [&]() -> std::variant<double, Diagnostic> { return frontend_detail::as_double(lhs, span); };
    auto rhs_num = [&]() -> std::variant<double, Diagnostic> { return frontend_detail::as_double(rhs, span); };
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
        if (frontend_detail::is_none(lhs) || frontend_detail::is_none(rhs)) {
            return FeValue::boolValue(frontend_detail::is_none(lhs) && frontend_detail::is_none(rhs));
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
        TYSOR_ASSIGN_OR_RETURN(double left, frontend_detail::as_double(lhs, span));
        TYSOR_ASSIGN_OR_RETURN(double right, frontend_detail::as_double(rhs, span));
        return FeValue::boolValue(std::abs(left - right) < 1e-12);
    }
    if (op == TokenType::Neq) {
        TYSOR_ASSIGN_OR_RETURN(FeValue equal, evalBinary(TokenType::EqEq, lhs, rhs, span));
        return FeValue::boolValue(!std::get<bool>(equal.value));
    }
    if (op == TokenType::AmpAmp || op == TokenType::PipePipe) {
        TYSOR_ASSIGN_OR_RETURN(bool left, frontend_detail::as_bool(lhs, span));
        TYSOR_ASSIGN_OR_RETURN(bool right, frontend_detail::as_bool(rhs, span));
        return FeValue::boolValue(op == TokenType::AmpAmp ? (left && right) : (left || right));
    }
    return errorSpan(span, "Constant evaluation failed: unsupported binary operator");
}

std::variant<FeValue, Diagnostic> FrontendLowerer::evalUnary(TokenType op, const FeValue& operand, const SourceSpan& span) {
    if (op == TokenType::Minus) {
        if (std::holds_alternative<std::int64_t>(operand.value)) {
            return FeValue::intValue(-std::get<std::int64_t>(operand.value));
        }
        TYSOR_ASSIGN_OR_RETURN(double value, frontend_detail::as_double(operand, span));
        return FeValue::floatValue(-value);
    }
    if (op == TokenType::Bang) {
        TYSOR_ASSIGN_OR_RETURN(bool value, frontend_detail::as_bool(operand, span));
        return FeValue::boolValue(!value);
    }
    return errorSpan(span, "Constant evaluation failed: unsupported unary operator");
}

std::optional<SemanticCallInfo> FrontendLowerer::semanticCallForExpr(const Expr& expr, const std::string& callee) const {
    for (auto call = semanticInfo_.calls.rbegin(); call != semanticInfo_.calls.rend(); ++call) {
        bool id_match = (expr.id != 0 && call->nodeId == expr.id);
        if (call->callee == callee && (id_match || frontend_detail::same_span(call->span, expr.span)) && !call->arrowStage &&
            frontend_detail::owner_matches(call->owner, currentOwner_)) {
            return *call;
        }
    }
    return std::nullopt;
}

std::optional<SemanticCallInfo> FrontendLowerer::semanticCallForArrowStage(const std::string& callee, const SourceSpan& span) const {
    for (auto call = semanticInfo_.calls.rbegin(); call != semanticInfo_.calls.rend(); ++call) {
        if (call->callee == callee && frontend_detail::same_span(call->span, span) && call->arrowStage &&
            frontend_detail::owner_matches(call->owner, currentOwner_)) {
            return *call;
        }
    }
    return std::nullopt;
}

std::optional<SemanticIdentifierInfo> FrontendLowerer::semanticIdentifierForExpr(const Expr& expr, const std::string& name) const {
    for (auto identifier = semanticInfo_.identifiers.rbegin(); identifier != semanticInfo_.identifiers.rend(); ++identifier) {
        bool id_match = (expr.id != 0 && identifier->nodeId == expr.id);
        if (identifier->name == name && (id_match || frontend_detail::same_span(identifier->span, expr.span)) &&
            frontend_detail::owner_matches(identifier->owner, currentOwner_)) {
            return *identifier;
        }
    }
    return std::nullopt;
}

std::optional<SemanticAssignmentInfo> FrontendLowerer::semanticAssignmentForStmt(const Stmt& stmt, const std::string& name) const {
    for (auto assignment = semanticInfo_.assignments.rbegin(); assignment != semanticInfo_.assignments.rend(); ++assignment) {
        bool id_match = (stmt.id != 0 && assignment->nodeId == stmt.id);
        if (assignment->targetName == name && (id_match || frontend_detail::same_span(assignment->span, stmt.span)) &&
            frontend_detail::owner_matches(assignment->owner, currentOwner_)) {
            return *assignment;
        }
    }
    return std::nullopt;
}

std::optional<SemanticConfigFieldAccessInfo> FrontendLowerer::semanticConfigFieldAccessForExpr(const Expr& expr) const {
    for (auto access = semanticInfo_.configFieldAccesses.rbegin(); access != semanticInfo_.configFieldAccesses.rend(); ++access) {
        bool id_match = (expr.id != 0 && access->nodeId == expr.id);
        if ((id_match || frontend_detail::same_span(access->span, expr.span)) &&
            frontend_detail::owner_matches(access->owner, currentOwner_)) {
            return *access;
        }
    }
    return std::nullopt;
}

std::optional<SemanticEnumAccessInfo> FrontendLowerer::semanticEnumAccessForExpr(const Expr& expr) const {
    for (auto access = semanticInfo_.enumAccesses.rbegin(); access != semanticInfo_.enumAccesses.rend(); ++access) {
        bool id_match = (expr.id != 0 && access->nodeId == expr.id);
        if ((id_match || frontend_detail::same_span(access->span, expr.span)) &&
            frontend_detail::owner_matches(access->owner, currentOwner_)) {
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
        if (declaration->name == name && (id_match || frontend_detail::same_span(declaration->span, stmt.span)) &&
            frontend_detail::owner_matches(declaration->owner, currentOwner_)) {
            return *declaration;
        }
    }
    return std::nullopt;
}

std::optional<FeType> FrontendLowerer::semanticTypeForExpr(const Expr& expr) const {
    for (auto info = semanticInfo_.exprs.rbegin(); info != semanticInfo_.exprs.rend(); ++info) {
        bool id_match = (expr.id != 0 && info->nodeId == expr.id);
        if ((id_match || frontend_detail::same_span(info->span, expr.span)) &&
            frontend_detail::owner_matches(info->owner, currentOwner_)) {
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
