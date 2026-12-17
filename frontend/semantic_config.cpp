#include "semantic_internal.h"

#include "parser.h"

#include <algorithm>
#include <sstream>
#include <type_traits>
#include <utility>

namespace semantic_detail {

namespace {

void collect_expr_identifiers(const Expr &expr, std::set<std::string> &symbols);

void collect_expr_list_identifiers(const std::vector<ExprPtr> &exprs,
                                   std::set<std::string> &symbols) {
  for (const auto &expr : exprs) {
    collect_expr_identifiers(*expr, symbols);
  }
}

void collect_expr_identifiers(const Expr &expr,
                              std::set<std::string> &symbols) {
  std::visit(
      [&](const auto &value) {
        using T = std::decay_t<decltype(value)>;
        if constexpr (std::is_same_v<T, IdentifierExpr>) {
          if (value.name != "None") {
            symbols.insert(value.name);
          }
        } else if constexpr (std::is_same_v<T, CallExpr>) {
          for (const auto &arg : value.args) {
            collect_expr_identifiers(*arg.value, symbols);
          }
        } else if constexpr (std::is_same_v<T, RepeatExpr>) {
          collect_expr_identifiers(*value.stage, symbols);
          collect_expr_identifiers(*value.count, symbols);
        } else if constexpr (std::is_same_v<T, UnaryExpr>) {
          collect_expr_identifiers(*value.operand, symbols);
        } else if constexpr (std::is_same_v<T, BinaryExpr>) {
          collect_expr_identifiers(*value.lhs, symbols);
          collect_expr_identifiers(*value.rhs, symbols);
        } else if constexpr (std::is_same_v<T, TernaryExpr>) {
          collect_expr_identifiers(*value.thenExpr, symbols);
          collect_expr_identifiers(*value.condition, symbols);
          collect_expr_identifiers(*value.elseExpr, symbols);
        } else if constexpr (std::is_same_v<T, TupleExpr>) {
          collect_expr_list_identifiers(value.elements, symbols);
        } else if constexpr (std::is_same_v<T, ListExpr>) {
          collect_expr_list_identifiers(value.elements, symbols);
        } else if constexpr (std::is_same_v<T, ArrowExpr>) {
          collect_expr_identifiers(*value.source, symbols);
          collect_expr_list_identifiers(value.stages, symbols);
        }
      },
      expr.kind);
}

} // namespace

std::optional<std::size_t> tuple_arity(const Expr &expr) {
  if (const auto *tuple = std::get_if<TupleExpr>(&expr.kind)) {
    return tuple->elements.size();
  }
  return std::nullopt;
}

void collect_stmt_symbols(const Stmt &stmt, std::set<std::string> &symbols) {
  std::visit(
      [&](const auto &value) {
        using T = std::decay_t<decltype(value)>;
        if constexpr (std::is_same_v<T, VarDecl>) {
          symbols.insert(value.name);
          if (value.init) {
            collect_expr_identifiers(*value.init, symbols);
          }
        } else if constexpr (std::is_same_v<T, AssignStmt>) {
          symbols.insert(value.name);
          collect_expr_identifiers(*value.value, symbols);
        } else if constexpr (std::is_same_v<T, FieldAssignStmt>) {
          collect_expr_identifiers(*value.target, symbols);
          collect_expr_identifiers(*value.value, symbols);
        } else if constexpr (std::is_same_v<T, ReturnStmt>) {
          collect_expr_identifiers(*value.value, symbols);
        } else if constexpr (std::is_same_v<T, ExprStmt>) {
          collect_expr_identifiers(*value.value, symbols);
        } else if constexpr (std::is_same_v<T, ScopeStmt>) {
          for (const auto &inner : value.statements) {
            collect_stmt_symbols(inner, symbols);
          }
        } else if constexpr (std::is_same_v<T, IfStmt>) {
          collect_expr_identifiers(*value.condition, symbols);
          collect_stmt_symbols(*value.thenStmt, symbols);
          for (const auto &branch : value.elifs) {
            collect_expr_identifiers(*branch.condition, symbols);
            collect_stmt_symbols(*branch.body, symbols);
          }
          if (value.elseStmt) {
            collect_stmt_symbols(*value.elseStmt, symbols);
          }
        } else if constexpr (std::is_same_v<T, LoopStmt>) {
          if (value.isRange) {
            if (value.iterVar) {
              symbols.insert(*value.iterVar);
            }
            collect_expr_identifiers(*value.rangeStart, symbols);
            collect_expr_identifiers(*value.rangeEnd, symbols);
          } else {
            collect_expr_identifiers(*value.condition, symbols);
          }
          collect_stmt_symbols(*value.body, symbols);
        } else if constexpr (std::is_same_v<T, BreakStmt>) {
        }
      },
      stmt.kind);
}

bool is_train_config_field(const std::string &name) {
  return name == "backend" || name == "target" || name == "device" ||
         name == "optimizer" || name == "lr" || name == "learningRate" ||
         name == "objective" || name == "iteration";
}

bool is_train_config(const Config &config) {
  return std::any_of(
      config.fields.begin(), config.fields.end(), [](const Field &field) {
        return field.type.base == TypeBase::Unknown &&
               (is_train_config_field(field.name) || field.name == "subtrain");
      });
}

} // namespace semantic_detail

std::optional<Diagnostic>
SemanticAnalyzer::validateTrainConfig(const Config &config,
                                      const Program &program) {
  std::optional<std::size_t> variantCount;
  for (const auto &field : config.fields) {
    if (field.name == "subtrain") {
      const SourceSpan span = field.init ? field.init->span : config.span;
      return error(span, "Field 'subtrain' is no longer supported; use "
                         "tuple-valued fields on the training config instead");
    }
    if (!semantic_detail::is_train_config_field(field.name) || !field.init) {
      continue;
    }
    auto arity = semantic_detail::tuple_arity(*field.init);
    if (!arity) {
      continue;
    }
    if (*arity == 0) {
      return error(field.init->span, "Training config field '" + field.name +
                                         "' cannot use an empty tuple");
    }
    if (variantCount && *variantCount != *arity) {
      return error(field.init->span,
                   "Tuple-valued training config fields must have the same "
                   "length; use scalar values to broadcast");
    }
    if (!variantCount) {
      variantCount = *arity;
    }
  }

  std::vector<std::string> model_symbols = collectModelSymbols(program);
  for (const auto &field : config.fields) {
    if (field.name != "objective" || !field.init) {
      continue;
    }

    std::vector<const Expr *> objective_exprs;
    if (const auto *tuple = std::get_if<TupleExpr>(&field.init->kind)) {
      for (const auto &element : tuple->elements) {
        objective_exprs.push_back(element);
      }
    } else {
      objective_exprs.push_back(field.init);
    }

    for (const Expr *expr : objective_exprs) {
      const auto *identifier = std::get_if<IdentifierExpr>(&expr->kind);
      if (identifier == nullptr) {
        return error(expr->span,
                     "Field 'objective' must reference a named tensor root, "
                     "not a string literal or arbitrary expression");
      }
      if (!model_symbols.empty() &&
          std::find(model_symbols.begin(), model_symbols.end(),
                    identifier->name) == model_symbols.end()) {
        return error(expr->span,
                     "Field 'objective' references unknown model root '" +
                         identifier->name + "'");
      }
    }
  }

  return std::nullopt;
}

std::vector<std::string>
SemanticAnalyzer::collectModelSymbols(const Program &program) const {
  const Layer *model = nullptr;
  for (const auto &layer : program.layers) {
    if (layer.name == "model") {
      model = &layer;
      break;
    }
  }
  if (model == nullptr) {
    return {};
  }

  std::set<std::string> symbols;
  for (const auto &arg : model->args) {
    symbols.insert(arg.name);
  }
  semantic_detail::collect_stmt_symbols(model->body, symbols);
  return {symbols.begin(), symbols.end()};
}

std::optional<Diagnostic>
SemanticAnalyzer::validateDeclaredType(const Type &type,
                                       const SourceSpan &span) {
  static const std::vector<std::string> tensor_dtypes = {
      "float16", "float32", "float64", "bfloat16", "int16", "int32", "int64",
  };
  if (type.base == TypeBase::Int && type.scalarDtype &&
      !(*type.scalarDtype == "int16" || *type.scalarDtype == "int32" ||
        *type.scalarDtype == "int64")) {
    return error(span,
                 "Unsupported scalar integer type '" + *type.scalarDtype + "'");
  }
  if (type.base == TypeBase::Float && type.scalarDtype &&
      !(*type.scalarDtype == "float16" || *type.scalarDtype == "float32" ||
        *type.scalarDtype == "float64")) {
    return error(span,
                 "Unsupported scalar float type '" + *type.scalarDtype + "'");
  }
  if (type.base == TypeBase::Tensor && type.tensorDtype &&
      std::find(tensor_dtypes.begin(), tensor_dtypes.end(),
                *type.tensorDtype) == tensor_dtypes.end()) {
    return error(span, "Unsupported tensor dtype '" + *type.tensorDtype + "'");
  }
  for (const auto &element : type.elements) {
    if (auto diagnostic = validateDeclaredType(element, span)) {
      return diagnostic;
    }
  }
  if (type.callableReturn) {
    return validateDeclaredType(*type.callableReturn, span);
  }
  if (type.base == TypeBase::Struct || type.base == TypeBase::Enum) {
    if (!type.structName || (structs_.count(*type.structName) == 0 &&
                             enums_.count(*type.structName) == 0)) {
      return error(span, "Unknown type '" + type.structName.value_or("") + "'");
    }
  }
  return std::nullopt;
}

std::optional<Diagnostic>
SemanticAnalyzer::validateSignatureArity(const Signature &signature,
                                         std::size_t actual_arity,
                                         const SourceSpan &span) {
  if (actual_arity < signature.minArity || actual_arity > signature.maxArity) {
    std::ostringstream expected;
    if (signature.minArity == signature.maxArity) {
      expected << signature.minArity;
    } else {
      expected << signature.minArity << " to " << signature.maxArity;
    }
    return error(span, "Call to '" + signature.name + "' expects " +
                           expected.str() + " argument(s), but got " +
                           std::to_string(actual_arity));
  }
  return std::nullopt;
}

std::optional<Diagnostic>
SemanticAnalyzer::ensureConditionType(const Type &type, const SourceSpan &span,
                                      const std::string &context) {
  if (!(type.base == TypeBase::Bool || type.base == TypeBase::Unknown)) {
    return error(span, context + " must have type bool, but got " +
                           typeToString(type));
  }
  return std::nullopt;
}

std::optional<Diagnostic>
SemanticAnalyzer::ensureCallAllowed(const std::string &callee, bool is_layer,
                                    const SourceSpan &span) {
  if (is_layer && currentCallableKind_ == CallableKind::Function) {
    return error(span, "Function '" + callee +
                           "' is a layer and cannot be called from fn");
  }
  return std::nullopt;
}

Diagnostic SemanticAnalyzer::error(const SourceSpan &span,
                                   const std::string &message) {
  Diagnostic diagnostic =
      Diagnostic::error(DiagnosticCode::SemanticError, message)
          .withSourceSpan(span);
  lastDiagnostic_ = diagnostic;
  return diagnostic;
}

void SemanticAnalyzer::pushScope() { scopes_.push_back({}); }

void SemanticAnalyzer::popScope() {
  if (!scopes_.empty()) {
    scopes_.pop_back();
  }
}

void SemanticAnalyzer::recordSymbol(SemanticSymbol symbol) {
  semanticInfo_.symbols.push_back(std::move(symbol));
}

void SemanticAnalyzer::recordExprType(const Expr &expr, Type type) {
  std::size_t idx = semanticInfo_.exprs.size();
  semanticInfo_.exprs.push_back(SemanticExprInfo{
      expr.id, expr.span, std::move(type), currentCallableName_});
  if (expr.id != 0) {
    semanticInfo_.expr_index[expr.id] = idx;
  }
}

void SemanticAnalyzer::recordIdentifier(std::uint32_t nodeId,
                                        const SourceSpan &span,
                                        const std::string &name,
                                        SemanticSymbolKind target, Type type) {
  std::size_t idx = semanticInfo_.identifiers.size();
  semanticInfo_.identifiers.push_back(SemanticIdentifierInfo{
      nodeId, span, name, target, std::move(type), currentCallableName_});
  if (nodeId != 0) {
    semanticInfo_.identifier_index[nodeId] = idx;
  }
}

void SemanticAnalyzer::recordAssignment(std::uint32_t nodeId,
                                        const SourceSpan &span,
                                        const std::string &name,
                                        SemanticSymbolKind target,
                                        Type targetType, Type valueType) {
  std::size_t idx = semanticInfo_.assignments.size();
  semanticInfo_.assignments.push_back(SemanticAssignmentInfo{
      nodeId,
      span,
      name,
      target,
      std::move(targetType),
      std::move(valueType),
      currentCallableName_,
  });
  if (nodeId != 0) {
    semanticInfo_.assignment_index[nodeId] = idx;
  }
}

void SemanticAnalyzer::recordConfigFieldAccess(std::uint32_t nodeId,
                                               const SourceSpan &span,
                                               const std::string &configName,
                                               const std::string &fieldName,
                                               Type fieldType) {
  std::size_t idx = semanticInfo_.configFieldAccesses.size();
  semanticInfo_.configFieldAccesses.push_back(SemanticConfigFieldAccessInfo{
      nodeId, span, configName, fieldName, std::move(fieldType),
      currentCallableName_});
  if (nodeId != 0) {
    semanticInfo_.config_access_index[nodeId] = idx;
  }
}

void SemanticAnalyzer::recordEnumAccess(std::uint32_t nodeId,
                                        const SourceSpan &span,
                                        const std::string &enumName,
                                        const std::string &variantName,
                                        std::size_t ordinal, Type enumType) {
  std::size_t idx = semanticInfo_.enumAccesses.size();
  semanticInfo_.enumAccesses.push_back(
      SemanticEnumAccessInfo{nodeId, span, enumName, variantName, ordinal,
                             std::move(enumType), currentCallableName_});
  if (nodeId != 0) {
    semanticInfo_.enum_access_index[nodeId] = idx;
  }
}

void SemanticAnalyzer::recordDeclaration(std::uint32_t nodeId,
                                         const SourceSpan &span,
                                         const std::string &name,
                                         SemanticSymbolKind kind,
                                         Type finalType) {
  std::size_t idx = semanticInfo_.declarations.size();
  semanticInfo_.declarations.push_back(SemanticDeclarationInfo{
      nodeId, span, name, kind, std::move(finalType), currentCallableName_});
  if (nodeId != 0) {
    semanticInfo_.declaration_index[nodeId] = idx;
  }
}

void SemanticAnalyzer::recordCall(std::uint32_t nodeId, const SourceSpan &span,
                                  const std::string &callee,
                                  SemanticCallTargetKind target,
                                  Type resultType, bool arrowStage) {
  std::size_t idx = semanticInfo_.calls.size();
  semanticInfo_.calls.push_back(
      SemanticCallInfo{nodeId, span, callee, target, std::move(resultType),
                       currentCallableName_, arrowStage});
  if (nodeId != 0) {
    semanticInfo_.call_index[nodeId] = idx;
  }
}

const char *semanticSymbolKindName(SemanticSymbolKind kind) {
  switch (kind) {
  case SemanticSymbolKind::BuiltinFunction:
    return "builtin";
  case SemanticSymbolKind::Function:
    return "function";
  case SemanticSymbolKind::Layer:
    return "layer";
  case SemanticSymbolKind::Config:
    return "config";
  case SemanticSymbolKind::ConfigField:
    return "config_field";
  case SemanticSymbolKind::Struct:
    return "struct";
  case SemanticSymbolKind::Enum:
    return "enum";
  case SemanticSymbolKind::Global:
    return "global";
  case SemanticSymbolKind::Parameter:
    return "parameter";
  case SemanticSymbolKind::Local:
    return "local";
  }
  return "local";
}

const char *semanticCallTargetKindName(SemanticCallTargetKind kind) {
  switch (kind) {
  case SemanticCallTargetKind::BuiltinFunction:
    return "builtin";
  case SemanticCallTargetKind::Function:
    return "function";
  case SemanticCallTargetKind::Layer:
    return "layer";
  case SemanticCallTargetKind::CallableLocal:
    return "callable_local";
  case SemanticCallTargetKind::StructConstructor:
    return "struct_constructor";
  }
  return "function";
}

std::string semanticInfoSummary(const SemanticInfo &info,
                                const Program &program) {
  std::ostringstream out;
  out << "ok\n";
  out << "configs=" << program.configs.size() << '\n';
  out << "layers=" << program.layers.size() << '\n';
  out << "functions=" << program.functions.size() << '\n';
  out << "globals=" << program.globals.size() << '\n';
  out << "symbols=" << info.symbols.size() << '\n';
  out << "exprs=" << info.exprs.size() << '\n';
  out << "identifiers=" << info.identifiers.size() << '\n';
  out << "assignments=" << info.assignments.size() << '\n';
  out << "configFieldAccesses=" << info.configFieldAccesses.size() << '\n';
  out << "declarations=" << info.declarations.size() << '\n';
  out << "calls=" << info.calls.size();
  return out.str();
}
