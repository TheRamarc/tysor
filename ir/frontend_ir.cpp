#include "frontend_internal.h"

#include "ops.h"
#include "parser.h"

#include <algorithm>
#include <iostream>
#include <sstream>
#include <type_traits>
#include <utility>

namespace {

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

} // namespace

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
        TYSOR_ASSIGN_OR_RETURN(std::int64_t repeat_value, frontend_detail::as_int(count, repeat->count->span));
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

