#include "semantic_internal.h"

#include "ops.h"
#include "parser.h"

#include <algorithm>
#include <iostream>
#include <optional>
#include <set>
#include <sstream>
#include <type_traits>
#include <utility>

namespace {

Type default_unconstrained_numeric_type(Type type) {
  if (type.base == TypeBase::Int && !type.scalarDtype) {
    return Type::int32();
  }
  if (type.base == TypeBase::Float && !type.scalarDtype) {
    return Type::float64();
  }
  if (type.base == TypeBase::List || type.base == TypeBase::Tuple) {
    for (auto &element : type.elements) {
      element = default_unconstrained_numeric_type(std::move(element));
    }
  }
  return type;
}

} // namespace

SemanticAnalyzer::SemanticAnalyzer() { registerBuiltins(); }

std::optional<Diagnostic> SemanticAnalyzer::takeLastDiagnostic() {
  auto diagnostic = lastDiagnostic_;
  lastDiagnostic_.reset();
  return diagnostic;
}

SemanticResult SemanticAnalyzer::analyzeWithInfo(const Program &program) {
  beginAnalysis();
  if (auto diagnostic = analyze(program)) {
    return *diagnostic;
  }
  return semanticInfo_;
}

void SemanticAnalyzer::beginAnalysis() {
  scopes_.clear();
  functions_.clear();
  layers_.clear();
  configs_.clear();
  structs_.clear();
  enums_.clear();
  registerBuiltins();
  lastExprType_ = Type::noneType();
  currentReturnType_.reset();
  currentCallableHasReturn_ = false;
  loopDepth_ = 0;
  currentCallableKind_ = CallableKind::None;
  currentCallableName_.reset();
  semanticInfo_ = SemanticInfo{};
  lastDiagnostic_.reset();

  for (const auto &spec : allBuiltinSignatures()) {
    recordSymbol(SemanticSymbol{
        spec.name,
        SemanticSymbolKind::BuiltinFunction,
        spec.returnType,
        0,
        std::nullopt,
        std::nullopt,
    });
  }
}

void SemanticAnalyzer::registerBuiltins() {
  for (const auto &spec : allBuiltinSignatures()) {
    functions_[spec.name] = Signature{spec.name, spec.returnType, spec.argTypes,
                                      spec.minArity, spec.maxArity};
  }
}
// U-Review
std::optional<Diagnostic> SemanticAnalyzer::analyze(const Program &program) {
  if (auto diagnostic = collectConfigs(program)) {
    return diagnostic;
  }
  if (auto diagnostic = collectEnums(program)) {
    return diagnostic;
  }
  if (auto diagnostic = collectStructs(program)) {
    return diagnostic;
  }
  if (auto diagnostic = collectLayers(program)) {
    return diagnostic;
  }
  if (auto diagnostic = collectFunctions(program)) {
    return diagnostic;
  }

  pushScope();
  for (const auto &stmt : program.globals) {
    if (auto diagnostic = analyzeStmt(stmt, program)) {
      return diagnostic;
    }
  }
  for (const auto &layer : program.layers) {
    if (auto diagnostic =
            visitCallable(layer.args, layer.returnType, layer.body, layer.span,
                          layer.name, CallableKind::Layer, "Layer", program)) {
      return diagnostic;
    }
  }
  for (const auto &function : program.functions) {
    if (auto diagnostic = visitCallable(
            function.args, function.returnType, function.body, function.span,
            function.name, CallableKind::Function, "Function", program)) {
      return diagnostic;
    }
  }
  popScope();
  return std::nullopt;
}

// Reviewed
std::optional<Diagnostic>
SemanticAnalyzer::collectConfigs(const Program &program) {
  for (const auto &config : program.configs) {
    if (configs_.count(config.name) != 0) {
      return error(config.span, "Duplicate config '" + config.name + "'");
    }
    std::map<std::string, Type> fields;
    for (const auto &field : config.fields) {
      if (auto diagnostic = validateDeclaredType(field.type, config.span)) {
        return diagnostic;
      }
      if (fields.count(field.name) != 0) {
        return error(config.span, "Duplicate field '" + field.name +
                                      "' in config '" + config.name + "'");
      }
      fields[field.name] = field.type;
    }
    configs_[config.name] = fields;
    recordSymbol(SemanticSymbol{config.name, SemanticSymbolKind::Config,
                                Type::noneType(), 0, std::nullopt,
                                config.span});
    for (const auto &field : config.fields) {
      recordSymbol(SemanticSymbol{field.name, SemanticSymbolKind::ConfigField,
                                  field.type, 0, config.name, config.span});
    }
    if (semantic_detail::is_train_config(config)) {
      if (auto diagnostic = validateTrainConfig(config, program)) {
        return diagnostic;
      }
    }
  }
  return std::nullopt;
}

std::optional<Diagnostic>
SemanticAnalyzer::collectEnums(const Program &program) {
  for (const auto &e : program.enums) {
    if (enums_.count(e.name) != 0) {
      return error(e.span, "Duplicate enum '" + e.name + "'");
    }
    if (configs_.count(e.name) != 0 || functions_.count(e.name) != 0) {
      return error(e.span,
                   "Enum '" + e.name +
                       "' conflicts with an existing config or builtin");
    }
    std::set<std::string> seen_variants;
    for (const auto &variant : e.variants) {
      if (seen_variants.count(variant) != 0) {
        return error(e.span, "Duplicate variant '" + variant +
                                 "' in enum '" + e.name + "'");
      }
      seen_variants.insert(variant);
    }
    enums_[e.name] = e.variants;
    recordSymbol(SemanticSymbol{e.name, SemanticSymbolKind::Enum,
                                Type::enumType(e.name), 0, std::nullopt,
                                e.span});
  }
  return std::nullopt;
}

std::optional<Diagnostic>
SemanticAnalyzer::collectStructs(const Program &program) {
  for (const auto &s : program.structs) {
    if (structs_.count(s.name) != 0) {
      return error(s.span, "Duplicate struct '" + s.name + "'");
    }
    if (configs_.count(s.name) != 0 || enums_.count(s.name) != 0 ||
        functions_.count(s.name) != 0) {
      return error(s.span,
                   "Struct '" + s.name +
                       "' conflicts with an existing declaration or builtin");
    }
    structs_[s.name] = {};
    recordSymbol(SemanticSymbol{s.name, SemanticSymbolKind::Struct,
                                Type::structType(s.name), 0, std::nullopt,
                                s.span});
  }

  for (const auto &s : program.structs) {
    std::set<std::string> seen_fields;
    std::vector<StructFieldInfo> infos;
    infos.reserve(s.fields.size());
    for (const auto &field : s.fields) {
      if (seen_fields.count(field.name) != 0) {
        return error(s.span, "Duplicate field '" + field.name +
                                 "' in struct '" + s.name + "'");
      }
      if (auto diagnostic = validateDeclaredType(field.type, s.span)) {
        return diagnostic;
      }
      seen_fields.insert(field.name);
      infos.push_back(StructFieldInfo{
          field.name, resolveUserType(field.type), field.init});
    }
    structs_[s.name] = std::move(infos);
  }

  for (const auto &s : program.structs) {
    for (const auto &field : s.fields) {
      if (!field.init) {
        continue;
      }
      auto analyzed = analyzeExpr(*field.init, program);
      if (const auto *diagnostic = std::get_if<Diagnostic>(&analyzed)) {
        return *diagnostic;
      }
      Type init_type = std::get<Type>(std::move(analyzed));
      if (!isCompatible(field.type, init_type)) {
        return error(s.span, "Default value for field '" + field.name +
                                 "' in struct '" + s.name +
                                 "' has incompatible type. Expected " +
                                 typeToString(field.type) + ", got " +
                                 typeToString(init_type));
      }
    }
  }

  std::map<std::string, int> visit_state;
  auto check_type_cycle = [&](auto &self, const Type &type,
                              const SourceSpan &span) -> std::optional<Diagnostic> {
    if (type.base == TypeBase::Struct && type.structName) {
      const std::string &target = *type.structName;
      int state = visit_state[target];
      if (state == 1) {
        return error(span, "Recursive struct definition involving '" +
                               target + "' is not allowed");
      }
      if (state == 0) {
        visit_state[target] = 1;
        auto it = structs_.find(target);
        if (it != structs_.end()) {
          for (const auto &f : it->second) {
            if (auto diagnostic = self(self, f.type, span)) {
              return diagnostic;
            }
          }
        }
        visit_state[target] = 2;
      }
      return std::nullopt;
    }
    if (type.base == TypeBase::Tuple || type.base == TypeBase::List) {
      for (const auto &elem : type.elements) {
        if (auto diagnostic = self(self, elem, span)) {
          return diagnostic;
        }
      }
    }
    return std::nullopt;
  };

  for (const auto &s : program.structs) {
    if (visit_state[s.name] == 0) {
      if (auto diagnostic = check_type_cycle(
              check_type_cycle, Type::structType(s.name), s.span)) {
        return diagnostic;
      }
    }
  }
  return std::nullopt;
}

std::optional<Diagnostic>
SemanticAnalyzer::collectLayers(const Program &program) {
  for (const auto &layer : program.layers) {
    if (auto diagnostic = validateDeclaredType(layer.returnType, layer.span)) {
      return diagnostic;
    }
    for (const auto &arg : layer.args) {
      if (auto diagnostic = validateDeclaredType(arg.type, layer.span)) {
        return diagnostic;
      }
    }
    if (layers_.count(layer.name) != 0) {
      return error(layer.span, "Duplicate layer '" + layer.name + "'");
    }
    // need attention
    if (functions_.count(layer.name) != 0 || structs_.count(layer.name) != 0 ||
        enums_.count(layer.name) != 0) {
      return error(layer.span,
                   "Layer '" + layer.name +
                       "' conflicts with an existing declaration or builtin");
    }
    const auto minArity = static_cast<std::size_t>(
        std::count_if(layer.args.begin(), layer.args.end(),
                      [](const Arg &arg) { return !arg.defaultValue; }));
    std::vector<Type> argTypes;
    for (const auto &arg : layer.args) {
      argTypes.push_back(resolveUserType(arg.type));
    }
    Type resolvedReturn = resolveUserType(layer.returnType);
    layers_[layer.name] = Signature{layer.name, resolvedReturn, argTypes,
                                    minArity, layer.args.size()};
    recordSymbol(SemanticSymbol{layer.name, SemanticSymbolKind::Layer,
                                std::move(resolvedReturn), 0, std::nullopt,
                                layer.span});
  }
  return std::nullopt;
}
// Reviewed
std::optional<Diagnostic>
SemanticAnalyzer::collectFunctions(const Program &program) {
  for (const auto &function : program.functions) {
    if (auto diagnostic =
            validateDeclaredType(function.returnType, function.span)) {
      return diagnostic;
    }
    for (const auto &arg : function.args) {
      if (auto diagnostic = validateDeclaredType(arg.type, function.span)) {
        return diagnostic;
      }
    }
    if (functions_.count(function.name) != 0 ||
        layers_.count(function.name) != 0 ||
        structs_.count(function.name) != 0 ||
        enums_.count(function.name) != 0) {
      return error(function.span,
                   "Function '" + function.name +
                       "' conflicts with an existing declaration");
    }
    const auto minArity = static_cast<std::size_t>(
        std::count_if(function.args.begin(), function.args.end(),
                      [](const Arg &arg) { return !arg.defaultValue; }));
    std::vector<Type> argTypes;
    for (const auto &arg : function.args) {
      argTypes.push_back(resolveUserType(arg.type));
    }
    Type resolvedReturn = resolveUserType(function.returnType);
    functions_[function.name] =
        Signature{function.name, resolvedReturn, argTypes, minArity,
                  function.args.size()};
    recordSymbol(SemanticSymbol{function.name, SemanticSymbolKind::Function,
                                std::move(resolvedReturn), 0, std::nullopt,
                                function.span});
  }
  return std::nullopt;
}

std::optional<Diagnostic>
SemanticAnalyzer::analyzeReturnStmt(const ReturnStmt &value,
                                    const SourceSpan &span,
                                    const Program &program) {
  auto analyzed = analyzeExpr(*value.value, program);
  if (const auto *diagnostic = std::get_if<Diagnostic>(&analyzed)) {
    return *diagnostic;
  }
  Type valueType = std::get<Type>(std::move(analyzed));
  currentCallableHasReturn_ = true;
  if (currentReturnType_ &&
      !isCompatible(*currentReturnType_, valueType)) {
    return error(span, "Return type mismatch. Expected " +
                           typeToString(*currentReturnType_) +
                           ", got " + typeToString(valueType));
  }
  return std::nullopt;
}

std::optional<Diagnostic>
SemanticAnalyzer::analyzeExprStmt(const ExprStmt &value,
                                  const Program &program) {
  auto analyzed = analyzeExpr(*value.value, program);
  if (const auto *diagnostic = std::get_if<Diagnostic>(&analyzed)) {
    return *diagnostic;
  }
  return std::nullopt;
}

std::optional<Diagnostic>
SemanticAnalyzer::analyzeVarDeclStmt(const VarDecl &value,
                                     std::uint32_t nodeId,
                                     const SourceSpan &span,
                                     const Program &program) {
  Type finalType = resolveUserType(value.type);
  if (value.init) {
    auto analyzed = analyzeExpr(*value.init, program);
    if (const auto *diagnostic = std::get_if<Diagnostic>(&analyzed)) {
      return *diagnostic;
    }
    Type init_type = std::get<Type>(std::move(analyzed));
    if (value.type.base == TypeBase::Unknown) {
      finalType =
          default_unconstrained_numeric_type(std::move(init_type));
    } else {
      if (auto diagnostic =
              validateDeclaredType(value.type, span)) {
        return diagnostic;
      }
      if (!isCompatible(finalType, init_type)) {
        return error(span, "Initialization type mismatch for '" +
                               value.name + "'");
      }
    }
  } else if (auto diagnostic =
                 validateDeclaredType(value.type, span)) {
    return diagnostic;
  }
  const auto kind = currentCallableName_ ? SemanticSymbolKind::Local
                                         : SemanticSymbolKind::Global;
  recordDeclaration(nodeId, span, value.name, kind, finalType);
  return declareVar(value.name, std::move(finalType), kind, span);
}

std::optional<Diagnostic>
SemanticAnalyzer::analyzeAssignStmt(const AssignStmt &value,
                                    std::uint32_t nodeId,
                                    const SourceSpan &span,
                                    const Program &program) {
  auto analyzed = analyzeExpr(*value.value, program);
  if (const auto *diagnostic = std::get_if<Diagnostic>(&analyzed)) {
    return *diagnostic;
  }
  Type valueType = std::get<Type>(std::move(analyzed));
  const Symbol *symbol = findVar(value.name);
  if (symbol == nullptr) {
    // Variable not found, implicitly declare it in the current scope
    const auto kind = currentCallableName_ ? SemanticSymbolKind::Local
                                           : SemanticSymbolKind::Global;
    recordDeclaration(nodeId, span, value.name, kind, valueType);
    if (auto diagnostic =
            declareVar(value.name, valueType, kind, span)) {
      return diagnostic;
    }
    recordAssignment(nodeId, span, value.name, kind, valueType, valueType);
  } else {
    if (!isCompatible(symbol->type, valueType)) {
      return error(span,
                   "Assignment type mismatch for '" + value.name + "'");
    }
    recordAssignment(nodeId, span, value.name, symbol->kind, symbol->type,
                     valueType);
  }
  return std::nullopt;
}

std::optional<Diagnostic>
SemanticAnalyzer::analyzeFieldAssignStmt(const FieldAssignStmt &value,
                                         const SourceSpan &span,
                                         const Program &program) {
  const Expr *cursor = value.target;
  while (cursor != nullptr) {
    if (const auto *binary = std::get_if<BinaryExpr>(&cursor->kind)) {
      if (binary->op == TokenType::Dot) {
        cursor = binary->lhs;
        continue;
      }
    }
    break;
  }
  const auto *root_id =
      cursor != nullptr ? std::get_if<IdentifierExpr>(&cursor->kind) : nullptr;
  if (root_id == nullptr) {
    return error(span, "Field assignment target must be a variable");
  }
  if (findVar(root_id->name) == nullptr) {
    if (configs_.count(root_id->name) != 0) {
      return error(span, "Cannot assign to config field on '" + root_id->name +
                             "'");
    }
    return error(span, "Undefined variable '" + root_id->name + "'");
  }

  auto analyzed_target = analyzeExpr(*value.target, program);
  if (const auto *diagnostic = std::get_if<Diagnostic>(&analyzed_target)) {
    return *diagnostic;
  }
  Type target_type = std::get<Type>(std::move(analyzed_target));

  auto analyzed_value = analyzeExpr(*value.value, program);
  if (const auto *diagnostic = std::get_if<Diagnostic>(&analyzed_value)) {
    return *diagnostic;
  }
  Type rhs_type = std::get<Type>(std::move(analyzed_value));

  if (!isCompatible(target_type, rhs_type)) {
    return error(span, "Field assignment type mismatch. Expected " +
                           typeToString(target_type) + ", got " +
                           typeToString(rhs_type));
  }
  return std::nullopt;
}

std::optional<Diagnostic>
SemanticAnalyzer::analyzeScopeStmt(const ScopeStmt &value,
                                   const Program &program) {
  pushScope();
  for (const auto &inner : value.statements) {
    if (auto diagnostic = analyzeStmt(inner, program)) {
      return diagnostic;
    }
  }
  popScope();
  return std::nullopt;
}

std::optional<Diagnostic>
SemanticAnalyzer::analyzeIfStmt(const IfStmt &value,
                                const Program &program) {
  auto condition = analyzeExpr(*value.condition, program);
  if (const auto *diagnostic = std::get_if<Diagnostic>(&condition)) {
    return *diagnostic;
  }
  if (auto diagnostic =
          ensureConditionType(std::get<Type>(condition),
                              value.condition->span, "If condition")) {
    return diagnostic;
  }
  if (auto diagnostic = analyzeStmt(*value.thenStmt, program)) {
    return diagnostic;
  }
  for (const auto &branch : value.elifs) {
    auto branch_condition = analyzeExpr(*branch.condition, program);
    if (const auto *diagnostic =
            std::get_if<Diagnostic>(&branch_condition)) {
      return *diagnostic;
    }
    if (auto diagnostic = ensureConditionType(
            std::get<Type>(branch_condition), branch.condition->span,
            "Elif condition")) {
      return diagnostic;
    }
    if (auto diagnostic = analyzeStmt(*branch.body, program)) {
      return diagnostic;
    }
  }
  if (value.elseStmt) {
    return analyzeStmt(*value.elseStmt, program);
  }
  return std::nullopt;
}

std::optional<Diagnostic>
SemanticAnalyzer::analyzeLoopStmt(const LoopStmt &value, const Stmt &parent,
                                  const Program &program) {
  if (value.isRange) {
    auto start_result = analyzeExpr(*value.rangeStart, program);
    if (const auto *diagnostic = std::get_if<Diagnostic>(&start_result)) {
      return *diagnostic;
    }
    Type start_type = std::get<Type>(std::move(start_result));
    if (!(start_type.base == TypeBase::Int ||
          start_type.base == TypeBase::Unknown)) {
      return error(value.rangeStart->span,
                   "Loop range start must have type int, but got " +
                       typeToString(start_type));
    }
    auto end_result = analyzeExpr(*value.rangeEnd, program);
    if (const auto *diagnostic = std::get_if<Diagnostic>(&end_result)) {
      return *diagnostic;
    }
    Type end_type = std::get<Type>(std::move(end_result));
    if (!(end_type.base == TypeBase::Int ||
          end_type.base == TypeBase::Unknown)) {
      return error(value.rangeEnd->span,
                   "Loop range end must have type int, but got " +
                       typeToString(end_type));
    }

    pushScope();
    if (value.iterVar) {
      Type iter_type =
          start_type.base == TypeBase::Int && start_type.scalarDtype
              ? start_type
              : Type::int32();
      recordDeclaration(parent.id, parent.span, *value.iterVar,
                        SemanticSymbolKind::Local, iter_type);
      if (auto diagnostic = declareVar(*value.iterVar, std::move(iter_type),
                                       SemanticSymbolKind::Local,
                                       parent.span)) {
        popScope();
        return diagnostic;
      }
    }
    ++loopDepth_;
    std::optional<Diagnostic> body_diagnostic;
    if (const auto *scope = std::get_if<ScopeStmt>(&value.body->kind)) {
      for (const auto &inner : scope->statements) {
        body_diagnostic = analyzeStmt(inner, program);
        if (body_diagnostic) {
          break;
        }
      }
    } else {
      body_diagnostic = analyzeStmt(*value.body, program);
    }
    --loopDepth_;
    popScope();
    return body_diagnostic;
  }

  auto condition = analyzeExpr(*value.condition, program);
  if (const auto *diagnostic = std::get_if<Diagnostic>(&condition)) {
    return *diagnostic;
  }
  if (auto diagnostic =
          ensureConditionType(std::get<Type>(condition),
                              value.condition->span, "Loop condition")) {
    return diagnostic;
  }
  ++loopDepth_;
  auto body_diagnostic = analyzeStmt(*value.body, program);
  --loopDepth_;
  return body_diagnostic;
}

std::optional<Diagnostic>
SemanticAnalyzer::analyzeBreakStmt(const SourceSpan &span) {
  if (loopDepth_ == 0) {
    return error(span, "'break' is only valid inside a loop");
  }
  return std::nullopt;
}

std::optional<Diagnostic>
SemanticAnalyzer::analyzeStmt(const Stmt &stmt, const Program &program) {
  return std::visit(
      [&](const auto &value) -> std::optional<Diagnostic> {
        using T = std::decay_t<decltype(value)>;
        if constexpr (std::is_same_v<T, ReturnStmt>) {
          return analyzeReturnStmt(value, stmt.span, program);
        } else if constexpr (std::is_same_v<T, ExprStmt>) {
          return analyzeExprStmt(value, program);
        } else if constexpr (std::is_same_v<T, VarDecl>) {
          return analyzeVarDeclStmt(value, stmt.id, stmt.span, program);
        } else if constexpr (std::is_same_v<T, AssignStmt>) {
          return analyzeAssignStmt(value, stmt.id, stmt.span, program);
        } else if constexpr (std::is_same_v<T, FieldAssignStmt>) {
          return analyzeFieldAssignStmt(value, stmt.span, program);
        } else if constexpr (std::is_same_v<T, ScopeStmt>) {
          return analyzeScopeStmt(value, program);
        } else if constexpr (std::is_same_v<T, IfStmt>) {
          return analyzeIfStmt(value, program);
        } else if constexpr (std::is_same_v<T, LoopStmt>) {
          return analyzeLoopStmt(value, stmt, program);
        } else if constexpr (std::is_same_v<T, BreakStmt>) {
          return analyzeBreakStmt(stmt.span);
        }
        return std::nullopt;
      },
      stmt.kind);
}




std::optional<Diagnostic> SemanticAnalyzer::visitCallable(
    const std::vector<Arg> &args, const Type &returnType, const Stmt &body,
    const SourceSpan &span, const std::string &name, CallableKind kind,
    const char *label, const Program &program) {
  const auto previous_return = currentReturnType_;
  const auto previous_has_return = currentCallableHasReturn_;
  const auto previous_loop_depth = loopDepth_;
  const auto previous_kind = currentCallableKind_;
  const auto previous_name = currentCallableName_;
  currentReturnType_ = resolveUserType(returnType);
  currentCallableHasReturn_ = false;
  loopDepth_ = 0;
  currentCallableKind_ = kind;
  currentCallableName_ = name;

  pushScope();
  for (const auto &arg : args) {
    Type arg_type = resolveUserType(arg.type);
    if (arg.defaultValue) {
      auto default_type = analyzeExpr(*arg.defaultValue, program);
      if (const auto *diagnostic = std::get_if<Diagnostic>(&default_type)) {
        return *diagnostic;
      }
      if (!isCompatible(arg_type, std::get<Type>(default_type))) {
        return error(span, "Default value for argument '" + arg.name +
                               "' has incompatible type");
      }
    }
    if (auto diagnostic = declareVar(arg.name, arg_type,
                                     SemanticSymbolKind::Parameter, span)) {
      return diagnostic;
    }
  }
  if (auto diagnostic = analyzeStmt(body, program)) {
    return diagnostic;
  }
  popScope();

  if (!currentCallableHasReturn_) {
    if (returnType.base == TypeBase::Unknown) {
      auto &table = kind == CallableKind::Layer ? layers_ : functions_;
      auto found = table.find(name);
      if (found != table.end()) {
        found->second.returnType = Type::noneType();
      }
      const SemanticSymbolKind target_kind = kind == CallableKind::Layer
                                                 ? SemanticSymbolKind::Layer
                                                 : SemanticSymbolKind::Function;
      for (auto &symbol : semanticInfo_.symbols) {
        if (symbol.kind == target_kind && symbol.name == name) {
          symbol.type = Type::noneType();
        }
      }
    } else if (returnType.base != TypeBase::None) {
      return error(span, std::string(label) + " '" + name +
                             "' is missing a return statement");
    }
  }

  currentReturnType_ = previous_return;
  currentCallableHasReturn_ = previous_has_return;
  loopDepth_ = previous_loop_depth;
  currentCallableKind_ = previous_kind;
  currentCallableName_ = previous_name;
  return std::nullopt;
}

std::optional<Diagnostic> SemanticAnalyzer::declareVar(const std::string &name,
                                                       Type type,
                                                       SemanticSymbolKind kind,
                                                       const SourceSpan &span) {
  if (scopes_.empty()) {
    pushScope();
  }
  auto &scope = scopes_.back();
  if (scope.count(name) != 0) {
    return error(span,
                 "Variable '" + name + "' already declared in this scope");
  }
  Symbol symbol;
  symbol.type = type;
  symbol.isCallable = semantic_detail::isCallable(type);
  if (type.callableReturn) {
    symbol.callableReturnType = *type.callableReturn;
  }
  symbol.kind = kind;
  scope[name] = symbol;
  recordSymbol(SemanticSymbol{name, kind, type, scopes_.size(),
                              currentCallableName_, span});
  return std::nullopt;
}

const Symbol *SemanticAnalyzer::findVar(const std::string &name) const {
  for (auto scope = scopes_.rbegin(); scope != scopes_.rend(); ++scope) {
    auto found = scope->find(name);
    if (found != scope->end()) {
      return &found->second;
    }
  }
  return nullptr;
}
Type SemanticAnalyzer::resolveUserType(Type type) const {
  if (type.base == TypeBase::Struct && type.structName &&
      enums_.count(*type.structName) != 0) {
    return Type::enumType(*type.structName);
  }
  if (type.base == TypeBase::Tuple || type.base == TypeBase::List) {
    for (auto &elem : type.elements) {
      elem = resolveUserType(std::move(elem));
    }
  }
  if (type.base == TypeBase::Callable && type.callableReturn) {
    *type.callableReturn = resolveUserType(std::move(*type.callableReturn));
  }
  return type;
}

// i think here we are checking to type are compatible
bool SemanticAnalyzer::isCompatible(const Type &rawTarget,
                                    const Type &rawSource) const {
  const Type target = resolveUserType(rawTarget);
  const Type source = resolveUserType(rawSource);
  if (target.base == TypeBase::Unknown || source.base == TypeBase::Unknown) {
    return true;
  }
  if (target.base != source.base) {
    return false;
  }
  if ((target.base == TypeBase::Float || target.base == TypeBase::Int) &&
      target.scalarDtype && source.scalarDtype &&
      target.scalarDtype != source.scalarDtype) {
    return false;
  }
  if (target.base == TypeBase::Tensor) {
    if (target.tensorDtype && source.tensorDtype &&
        target.tensorDtype != source.tensorDtype) {
      return false;
    }
    if (target.tensorShapeExpr && source.tensorShapeExpr &&
        target.tensorShapeExpr != source.tensorShapeExpr) {
      return false;
    }
    if (target.tensorRank && source.tensorRank &&
        target.tensorRank != source.tensorRank) {
      return false;
    }
  }
  if (target.base == TypeBase::Tuple) {
    if (target.elements.size() != source.elements.size()) {
      return false;
    }
    for (std::size_t index = 0; index < target.elements.size(); ++index) {
      if (!isCompatible(target.elements[index], source.elements[index])) {
        return false;
      }
    }
  }
  if (target.base == TypeBase::List) {
    if (target.elements.empty() || source.elements.empty()) {
      return true;
    }
    return std::all_of(
        source.elements.begin(), source.elements.end(), [&](const Type &rhs) {
          return std::any_of(
              target.elements.begin(), target.elements.end(),
              [&](const Type &lhs) { return isCompatible(lhs, rhs); });
        });
  }
  if (target.base == TypeBase::Struct || target.base == TypeBase::Enum) {
    return target.structName && source.structName &&
           *target.structName == *source.structName;
  }
  if (target.base == TypeBase::Callable) {
    // here if we do 'c : callable' it doesn't have callableReturn, we need to
    // fix this if (!target.callableReturn || !source.callableReturn) {
    //     return !target.callableReturn && !source.callableReturn;
    // }
    // return isCompatible(*target.callableReturn, *source.callableReturn);
    return true;
  }
  return true;
}

Type SemanticAnalyzer::mergeTensorTypes(const Type &lhs,
                                        const Type &rhs) const {
  if (lhs.base != TypeBase::Tensor) {
    return rhs;
  }
  if (rhs.base != TypeBase::Tensor) {
    return lhs;
  }
  return Type::tensor(lhs.tensorDtype ? lhs.tensorDtype : rhs.tensorDtype,
                      lhs.tensorShapeExpr ? lhs.tensorShapeExpr
                                          : rhs.tensorShapeExpr,
                      lhs.tensorRank ? lhs.tensorRank : rhs.tensorRank);
}

