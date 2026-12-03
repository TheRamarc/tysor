#include "semantic_internal.h"

#include "ops.h"
#include "parser.h"

#include <algorithm>
#include <type_traits>
#include <utility>

namespace semantic_detail {

Type infer_call_result_type(const std::string &callee,
                            const Type &declared_type,
                            const std::vector<Type> &argTypes) {
  auto op_id = lookupOpId(callee);
  if (op_id) {
    return OpRegistry::instance().inferResultType(*op_id, declared_type, argTypes);
  }
  if (declared_type.base == TypeBase::Callable && !argTypes.empty()) {
    if (declared_type.callableReturn &&
        declared_type.callableReturn->base == TypeBase::Tensor &&
        argTypes[0].base == TypeBase::Tensor) {
      return Type::callable(
          Type::tensor(argTypes[0].tensorDtype,
                       declared_type.callableReturn->tensorShapeExpr,
                       argTypes[0].tensorRank));
    }
    return declared_type;
  }
  if (declared_type.base != TypeBase::Tensor || argTypes.empty() ||
      argTypes[0].base != TypeBase::Tensor) {
    return declared_type;
  }
  const Type &first = argTypes[0];
  return Type::tensor(first.tensorDtype, declared_type.tensorShapeExpr,
                      first.tensorRank);
}

Type merge_scalar_float_types(const Type &lhs, const Type &rhs) {
  auto rank = [](const Type &type) {
    if (type.scalarDtype == "float64") {
      return 3;
    }
    if (type.scalarDtype == "float16") {
      return 1;
    }
    return 2;
  };
  const int merged = std::max(rank(lhs), rank(rhs));
  if (merged == 3) {
    return Type::float64();
  }
  if (merged == 1) {
    return Type::float16();
  }
  if (!lhs.scalarDtype && !rhs.scalarDtype) {
    return Type::floatType();
  }
  return Type::float32();
}

Type merge_scalar_int_types(const Type &lhs, const Type &rhs) {
  auto rank = [](const Type &type) {
    if (type.scalarDtype == "int64") {
      return 3;
    }
    if (type.scalarDtype == "int16") {
      return 1;
    }
    return 2;
  };
  const int merged = std::max(rank(lhs), rank(rhs));
  if (merged == 3) {
    return Type::int64();
  }
  if (merged == 1) {
    return Type::int16();
  }
  if (!lhs.scalarDtype && !rhs.scalarDtype) {
    return Type::intType();
  }
  return Type::int32();
}

} // namespace semantic_detail

std::variant<Type, Diagnostic>
SemanticAnalyzer::analyzeExpr(const Expr &expr, const Program &program) {
  auto result = std::visit(
      [&](const auto &value) -> std::variant<Type, Diagnostic> {
        using T = std::decay_t<decltype(value)>;
        if constexpr (std::is_same_v<T, IntLiteral>) {
          return Type::intType();
        } else if constexpr (std::is_same_v<T, FloatLiteral>) {
          return Type::floatType();
        } else if constexpr (std::is_same_v<T, BoolLiteral>) {
          return Type::boolType();
        } else if constexpr (std::is_same_v<T, StringLiteral>) {
          return Type::strType();
        } else if constexpr (std::is_same_v<T, IdentifierExpr>) {
          return visitIdentifier(expr, value.name, expr.span);
        } else if constexpr (std::is_same_v<T, CallExpr>) {
          return visitCall(expr, value.callee, value.args, expr.span, program);
        } else if constexpr (std::is_same_v<T, RepeatExpr>) {
          return error(
              expr.span,
              "Repeat suffix '[n]' is only valid inside arrow pipeline stages");
        } else if constexpr (std::is_same_v<T, UnaryExpr>) {
          return visitUnary(*value.operand, value.op, expr.span, program);
        } else if constexpr (std::is_same_v<T, BinaryExpr>) {
          return visitBinary(expr, *value.lhs, *value.rhs, value.op, expr.span,
                             program);
        } else if constexpr (std::is_same_v<T, TernaryExpr>) {
          return visitTernary(*value.thenExpr, *value.condition,
                              *value.elseExpr, expr.span, program);
        } else if constexpr (std::is_same_v<T, TupleExpr>) {
          std::vector<Type> types;
          for (const auto &element : value.elements) {
            auto analyzed = analyzeExpr(*element, program);
            if (const auto *diagnostic = std::get_if<Diagnostic>(&analyzed)) {
              return *diagnostic;
            }
            types.push_back(std::get<Type>(std::move(analyzed)));
          }
          return Type::tuple(std::move(types));
        } else if constexpr (std::is_same_v<T, ListExpr>) {
          std::vector<Type> types;
          for (const auto &element : value.elements) {
            auto analyzed = analyzeExpr(*element, program);
            if (const auto *diagnostic = std::get_if<Diagnostic>(&analyzed)) {
              return *diagnostic;
            }
            Type element_type = std::get<Type>(std::move(analyzed));
            const bool known = std::any_of(
                types.begin(), types.end(), [&](const Type &known_type) {
                  return isCompatible(known_type, element_type);
                });
            if (!known) {
              types.push_back(std::move(element_type));
            }
          }
          return Type::list(std::move(types));
        } else if constexpr (std::is_same_v<T, ArrowExpr>) {
          return visitArrow(*value.source, value.stages, program);
        }
      },
      expr.kind);
  if (const auto *type = std::get_if<Type>(&result)) {
    lastExprType_ = *type;
    recordExprType(expr, *type);
  }
  return result;
}

std::variant<Type, Diagnostic>
SemanticAnalyzer::visitIdentifier(const Expr &expr, const std::string &name,
                                  const SourceSpan &span) {
  if (name == "None") {
    return Type::noneType();
  }
  if (const Symbol *symbol = findVar(name)) {
    recordIdentifier(expr.id, span, name, symbol->kind, symbol->type);
    return symbol->type;
  }
  if (configs_.count(name) != 0) {
    recordIdentifier(expr.id, span, name, SemanticSymbolKind::Config, Type::noneType());
    return Type::noneType();
  }
  return error(span, "Undefined variable '" + name + "'");
}

std::variant<Type, Diagnostic>
SemanticAnalyzer::visitCall(const Expr &expr, const std::string &callee,
                            const std::vector<CallArgument> &args,
                            const SourceSpan &span, const Program &program) {
  auto function = functions_.find(callee);
  if (function != functions_.end()) {
    if (auto diagnostic = ensureCallAllowed(callee, false, span)) {
      return *diagnostic;
    }
    if (auto diagnostic =
            validateSignatureArity(function->second, args.size(), span)) {
      return *diagnostic;
    }
    std::vector<Type> argTypes;
    for (std::size_t index = 0; index < args.size(); ++index) {
      auto analyzed = analyzeExpr(*args[index].value, program);
      if (const auto *diagnostic = std::get_if<Diagnostic>(&analyzed)) {
        return *diagnostic;
      }
      Type actual = std::get<Type>(std::move(analyzed));
      argTypes.push_back(actual);
      if (index < function->second.argTypes.size() &&
          !isCompatible(function->second.argTypes[index], actual)) {
        return error(span, "Argument " + std::to_string(index + 1) + " to '" +
                               callee + "' has incompatible type. Expected " +
                               typeToString(function->second.argTypes[index]) +
                               ", got " + typeToString(actual));
      }
    }
    Type result = semantic_detail::infer_call_result_type(
        callee, function->second.returnType, argTypes);
    recordCall(expr.id, span, callee,
               isBuiltinOp(callee) ? SemanticCallTargetKind::BuiltinFunction
                                   : SemanticCallTargetKind::Function,
               result, false);
    return result;
  }

  auto layer = layers_.find(callee);
  if (layer != layers_.end()) {
    if (auto diagnostic = ensureCallAllowed(callee, true, span)) {
      return *diagnostic;
    }
    if (auto diagnostic =
            validateSignatureArity(layer->second, args.size(), span)) {
      return *diagnostic;
    }
    std::vector<Type> argTypes;
    for (std::size_t index = 0; index < args.size(); ++index) {
      auto analyzed = analyzeExpr(*args[index].value, program);
      if (const auto *diagnostic = std::get_if<Diagnostic>(&analyzed)) {
        return *diagnostic;
      }
      Type actual = std::get<Type>(std::move(analyzed));
      argTypes.push_back(actual);
      if (index < layer->second.argTypes.size() &&
          !isCompatible(layer->second.argTypes[index], actual)) {
        return error(span, "Argument " + std::to_string(index + 1) + " to '" +
                               callee + "' has incompatible type");
      }
    }
    Type result = semantic_detail::infer_call_result_type(
        callee, layer->second.returnType, argTypes);
    recordCall(expr.id, span, callee, SemanticCallTargetKind::Layer, result, false);
    return result;
  }

  if (const Symbol *symbol = findVar(callee)) {
    if (!semantic_detail::isCallable(symbol->type)) {
      return error(span, "Variable '" + callee + "' is not callable");
    }
    if (args.size() != 1) {
      return error(
          span,
          "Callable value '" + callee +
              "' must be invoked with exactly one pipeline/input argument");
    }
    auto input = analyzeExpr(*args[0].value, program);
    if (const auto *diagnostic = std::get_if<Diagnostic>(&input)) {
      return *diagnostic;
    }
    Type input_type = std::get<Type>(std::move(input));
    Type result = semantic_detail::tensor_any();
    if (symbol->type.callableReturn) {
      if (symbol->type.callableReturn->base == TypeBase::Tensor &&
          input_type.base == TypeBase::Tensor) {
        result = Type::tensor(input_type.tensorDtype,
                              symbol->type.callableReturn->tensorShapeExpr,
                              input_type.tensorRank);
      } else {
        result = *symbol->type.callableReturn;
      }
    }
    recordCall(expr.id, span, callee, SemanticCallTargetKind::CallableLocal, result,
               false);
    return result;
  }

  return error(span, "Undefined function or layer '" + callee + "'");
}

std::variant<Type, Diagnostic>
SemanticAnalyzer::visitUnary(const Expr &operand, TokenType op,
                             const SourceSpan &span, const Program &program) {
  auto analyzed = analyzeExpr(operand, program);
  if (const auto *diagnostic = std::get_if<Diagnostic>(&analyzed)) {
    return *diagnostic;
  }
  Type operand_type = std::get<Type>(std::move(analyzed));
  if (op == TokenType::Bang) {
    if (auto diagnostic =
            ensureConditionType(operand_type, span, "Unary '!'")) {
      return *diagnostic;
    }
    return Type::boolType();
  }
  if (op == TokenType::Minus && !(operand_type.base == TypeBase::Int ||
                                  operand_type.base == TypeBase::Float ||
                                  operand_type.base == TypeBase::Tensor ||
                                  operand_type.base == TypeBase::Unknown)) {
    return error(span, "Unary '-' expects int, float, or tensor operand");
  }
  return operand_type;
}

std::variant<Type, Diagnostic>
SemanticAnalyzer::visitBinary(const Expr &expr, const Expr &lhs, const Expr &rhs, TokenType op,
                              const SourceSpan &span, const Program &program) {
  if (op == TokenType::Dot) {
    const auto *lhs_id = std::get_if<IdentifierExpr>(&lhs.kind);
    const auto *rhs_id = std::get_if<IdentifierExpr>(&rhs.kind);
    if (lhs_id && rhs_id) {
      auto config = configs_.find(lhs_id->name);
      if (config != configs_.end()) {
        auto field = config->second.find(rhs_id->name);
        if (field != config->second.end()) {
          recordConfigFieldAccess(expr.id, span, lhs_id->name, rhs_id->name,
                                  field->second);
          return field->second;
        }
        return error(span, "Unknown field '" + rhs_id->name + "' on config '" +
                               lhs_id->name + "'");
      }
    }
    return error(
        span,
        "Only config field access of the form configName.field is supported");
  }

  auto left = analyzeExpr(lhs, program);
  if (const auto *diagnostic = std::get_if<Diagnostic>(&left)) {
    return *diagnostic;
  }
  auto right = analyzeExpr(rhs, program);
  if (const auto *diagnostic = std::get_if<Diagnostic>(&right)) {
    return *diagnostic;
  }
  Type lhs_type = std::get<Type>(std::move(left));
  Type rhs_type = std::get<Type>(std::move(right));

  if (op == TokenType::Plus || op == TokenType::Minus ||
      op == TokenType::Star || op == TokenType::Slash ||
      op == TokenType::DoubleSlash) {
    if (lhs_type.base == TypeBase::Tensor ||
        rhs_type.base == TypeBase::Tensor) {
      return mergeTensorTypes(lhs_type, rhs_type);
    }
    if (lhs_type.base == TypeBase::Unknown ||
        rhs_type.base == TypeBase::Unknown) {
      return Type::unknown();
    }
    if (lhs_type.base == TypeBase::Float || rhs_type.base == TypeBase::Float) {
      return semantic_detail::merge_scalar_float_types(lhs_type, rhs_type);
    }
    if (lhs_type.base == TypeBase::Int && rhs_type.base == TypeBase::Int) {
      return semantic_detail::merge_scalar_int_types(lhs_type, rhs_type);
    }
    return error(span, "Arithmetic operation has incompatible operand types");
  }
  if (op == TokenType::EqEq || op == TokenType::Neq) {
    if (!isCompatible(lhs_type, rhs_type)) {
      return error(span, "Comparison expects compatible operand types");
    }
    return Type::boolType();
  }
  if (op == TokenType::Lt || op == TokenType::Gt || op == TokenType::LtEq ||
      op == TokenType::GtEq) {
    if (!((lhs_type.base == TypeBase::Int || lhs_type.base == TypeBase::Float ||
           lhs_type.base == TypeBase::Unknown) &&
          (rhs_type.base == TypeBase::Int || rhs_type.base == TypeBase::Float ||
           rhs_type.base == TypeBase::Unknown))) {
      return error(span, "Ordered comparisons require int or float operands");
    }
    return Type::boolType();
  }
  if (op == TokenType::AmpAmp || op == TokenType::PipePipe) {
    if (auto diagnostic =
            ensureConditionType(lhs_type, lhs.span, "Logical operand")) {
      return *diagnostic;
    }
    if (auto diagnostic =
            ensureConditionType(rhs_type, rhs.span, "Logical operand")) {
      return *diagnostic;
    }
    return Type::boolType();
  }
  return error(span, "Unsupported binary operator in semantic analysis");
}

std::variant<Type, Diagnostic>
SemanticAnalyzer::visitTernary(const Expr &thenExpr, const Expr &condition,
                               const Expr &elseExpr, const SourceSpan &span,
                               const Program &program) {
  auto condition_type = analyzeExpr(condition, program);
  if (const auto *diagnostic = std::get_if<Diagnostic>(&condition_type)) {
    return *diagnostic;
  }
  if (auto diagnostic =
          ensureConditionType(std::get<Type>(condition_type), condition.span,
                              "Ternary condition")) {
    return *diagnostic;
  }
  auto left = analyzeExpr(thenExpr, program);
  if (const auto *diagnostic = std::get_if<Diagnostic>(&left)) {
    return *diagnostic;
  }
  auto right = analyzeExpr(elseExpr, program);
  if (const auto *diagnostic = std::get_if<Diagnostic>(&right)) {
    return *diagnostic;
  }
  Type then_type = std::get<Type>(std::move(left));
  Type else_type = std::get<Type>(std::move(right));
  if (!isCompatible(then_type, else_type) &&
      !isCompatible(else_type, then_type)) {
    return error(span, "Ternary branches must have compatible types");
  }
  return then_type.base == TypeBase::None ? else_type : then_type;
}

std::variant<Type, Diagnostic>
SemanticAnalyzer::visitArrow(const Expr &source,
                             const std::vector<ExprPtr> &stages,
                             const Program &program) {
  TYSOR_ASSIGN_OR_RETURN(Type current_type, analyzeExpr(source, program));
  for (const auto &stage : stages) {
    TYSOR_ASSIGN_OR_RETURN(Type next,
                           analyzeStage(*stage, current_type, program));
    current_type = std::move(next);
    recordExprType(*stage, current_type);
  }
  return current_type;
}

std::variant<Type, Diagnostic>
SemanticAnalyzer::analyzeStage(const Expr &expr, const Type &input_type,
                               const Program &program) {
  auto analyze_sub = [&](const Expr &sub) -> std::variant<Type, Diagnostic> {
    return countStageSites(sub) > 0 ? analyzeStage(sub, input_type, program)
                                    : analyzeExpr(sub, program);
  };
  if (const auto *call = std::get_if<CallExpr>(&expr.kind)) {
    return analyzeArrowCall(expr, call->callee, call->args, expr.span, input_type,
                            program);
  }
  if (const auto *repeat = std::get_if<RepeatExpr>(&expr.kind)) {
    if (!std::holds_alternative<CallExpr>(repeat->stage->kind)) {
      return error(expr.span, "Repeated arrow stage must begin with a call");
    }
    TYSOR_ASSIGN_OR_RETURN(Type count, analyzeExpr(*repeat->count, program));
    if (count.base != TypeBase::Int) {
      return error(repeat->count->span,
                   "Repeated arrow stage count must have type int");
    }
    const auto &call = std::get<CallExpr>(repeat->stage->kind);
    return analyzeArrowCall(*repeat->stage, call.callee, call.args,
                            repeat->stage->span, input_type, program);
  }
  if (const auto *unary = std::get_if<UnaryExpr>(&expr.kind)) {
    TYSOR_ASSIGN_OR_RETURN(Type operand_type, analyze_sub(*unary->operand));
    if (unary->op == TokenType::Bang) {
      TYSOR_RETURN_IF_ERROR(
          ensureConditionType(operand_type, expr.span, "Unary '!'"));
      return Type::boolType();
    }
    if (unary->op == TokenType::Minus &&
        !(operand_type.base == TypeBase::Int ||
          operand_type.base == TypeBase::Float ||
          operand_type.base == TypeBase::Tensor ||
          operand_type.base == TypeBase::Unknown)) {
      return error(expr.span,
                   "Unary '-' expects int, float, or tensor operand");
    }
    return operand_type;
  }
  if (const auto *binary = std::get_if<BinaryExpr>(&expr.kind)) {
    TYSOR_ASSIGN_OR_RETURN(Type lhs_type, analyze_sub(*binary->lhs));
    TYSOR_ASSIGN_OR_RETURN(Type rhs_type, analyze_sub(*binary->rhs));

    if (binary->op == TokenType::Plus || binary->op == TokenType::Minus ||
        binary->op == TokenType::Star || binary->op == TokenType::Slash ||
        binary->op == TokenType::DoubleSlash) {
      if (lhs_type.base == TypeBase::Tensor ||
          rhs_type.base == TypeBase::Tensor) {
        return mergeTensorTypes(lhs_type, rhs_type);
      }
      if (lhs_type.base == TypeBase::Unknown ||
          rhs_type.base == TypeBase::Unknown) {
        return Type::unknown();
      }
      if (lhs_type.base == TypeBase::Float ||
          rhs_type.base == TypeBase::Float) {
        return semantic_detail::merge_scalar_float_types(lhs_type, rhs_type);
      }
      if (lhs_type.base == TypeBase::Int && rhs_type.base == TypeBase::Int) {
        return semantic_detail::merge_scalar_int_types(lhs_type, rhs_type);
      }
      return error(expr.span,
                   "Arithmetic operation has incompatible operand types");
    }
    if (binary->op == TokenType::EqEq || binary->op == TokenType::Neq) {
      if (!isCompatible(lhs_type, rhs_type)) {
        return error(expr.span, "Comparison expects compatible operand types");
      }
      return Type::boolType();
    }
    if (binary->op == TokenType::Lt || binary->op == TokenType::Gt ||
        binary->op == TokenType::LtEq || binary->op == TokenType::GtEq) {
      if (!((lhs_type.base == TypeBase::Int ||
             lhs_type.base == TypeBase::Float ||
             lhs_type.base == TypeBase::Unknown) &&
            (rhs_type.base == TypeBase::Int ||
             rhs_type.base == TypeBase::Float ||
             rhs_type.base == TypeBase::Unknown))) {
        return error(expr.span,
                     "Ordered comparisons require int or float operands");
      }
      return Type::boolType();
    }
    if (binary->op == TokenType::AmpAmp || binary->op == TokenType::PipePipe) {
      TYSOR_RETURN_IF_ERROR(
          ensureConditionType(lhs_type, binary->lhs->span, "Logical operand"));
      TYSOR_RETURN_IF_ERROR(
          ensureConditionType(rhs_type, binary->rhs->span, "Logical operand"));
      return Type::boolType();
    }
    return analyzeExpr(expr, program);
  }
  if (const auto *ternary = std::get_if<TernaryExpr>(&expr.kind)) {
    TYSOR_ASSIGN_OR_RETURN(Type condition, analyze_sub(*ternary->condition));
    TYSOR_RETURN_IF_ERROR(ensureConditionType(condition, ternary->condition->span,
                                              "Ternary condition"));
    TYSOR_ASSIGN_OR_RETURN(Type lhs, analyze_sub(*ternary->thenExpr));
    TYSOR_ASSIGN_OR_RETURN(Type rhs, analyze_sub(*ternary->elseExpr));
    if (!isCompatible(lhs, rhs) && !isCompatible(rhs, lhs)) {
      return error(expr.span, "Ternary branches must have compatible types");
    }
    return lhs.base == TypeBase::None ? rhs : lhs;
  }
  if (const auto *tuple = std::get_if<TupleExpr>(&expr.kind)) {
    std::vector<Type> types;
    for (const auto &element : tuple->elements) {
      TYSOR_ASSIGN_OR_RETURN(Type analyzed, analyze_sub(*element));
      types.push_back(std::move(analyzed));
    }
    return Type::tuple(std::move(types));
  }
  if (const auto *list = std::get_if<ListExpr>(&expr.kind)) {
    std::vector<Type> types;
    for (const auto &element : list->elements) {
      TYSOR_ASSIGN_OR_RETURN(Type element_type, analyze_sub(*element));
      const bool known =
          std::any_of(types.begin(), types.end(), [&](const Type &known_type) {
            return isCompatible(known_type, element_type);
          });
      if (!known) {
        types.push_back(std::move(element_type));
      }
    }
    return Type::list(std::move(types));
  }
  if (countStageSites(expr) == 0) {
    return analyzeExpr(expr, program);
  }
  return error(expr.span,
               "Unsupported compound arrow stage in semantic analysis");
}

std::variant<Type, Diagnostic> SemanticAnalyzer::analyzeArrowCall(
    const Expr &expr, const std::string &callee, const std::vector<CallArgument> &args,
    const SourceSpan &span, const Type &input_type, const Program &program) {
  std::vector<Type> argTypes{input_type};
  for (const auto &arg : args) {
    auto analyzed = analyzeExpr(*arg.value, program);
    if (const auto *diagnostic = std::get_if<Diagnostic>(&analyzed)) {
      return *diagnostic;
    }
    argTypes.push_back(std::get<Type>(std::move(analyzed)));
  }

  auto function = functions_.find(callee);
  if (function != functions_.end()) {
    Type stage_type;
    if (function->second.returnType.base == TypeBase::Callable) {
      if (currentCallableKind_ == CallableKind::Function) {
        return error(span, "Arrow stage '" + callee +
                               "' resolves to a callable/layer-like stage and "
                               "cannot be used inside fn");
      }
      std::vector<Type> ctor_arg_types(argTypes.begin() + 1, argTypes.end());
      if (auto diagnostic = validateSignatureArity(
              function->second, ctor_arg_types.size(), span)) {
        return *diagnostic;
      }
      stage_type = semantic_detail::infer_call_result_type(
          callee, function->second.returnType, ctor_arg_types);
    } else {
      if (auto diagnostic =
              validateSignatureArity(function->second, argTypes.size(), span)) {
        return *diagnostic;
      }
      stage_type = semantic_detail::infer_call_result_type(
          callee, function->second.returnType, argTypes);
    }
    auto unwrapped = unwrapCallableStage(stage_type, input_type);
    if (const auto *diagnostic = std::get_if<Diagnostic>(&unwrapped)) {
      return *diagnostic;
    }
    Type result = std::get<Type>(std::move(unwrapped));
    recordCall(expr.id, span, callee,
               isBuiltinOp(callee) ? SemanticCallTargetKind::BuiltinFunction
                                   : SemanticCallTargetKind::Function,
               result, true);
    return result;
  }

  auto layer = layers_.find(callee);
  if (layer != layers_.end()) {
    if (auto diagnostic = ensureCallAllowed(callee, true, span)) {
      return *diagnostic;
    }
    Type result = layer->second.returnType;
    recordCall(expr.id, span, callee, SemanticCallTargetKind::Layer, result, true);
    return result;
  }

  if (const Symbol *symbol = findVar(callee)) {
    if (!semantic_detail::isCallable(symbol->type)) {
      return error(span, "Arrow stage '" + callee + "' is not callable");
    }
    if (currentCallableKind_ == CallableKind::Function) {
      return error(span,
                   "Arrow stage '" + callee +
                       "' is a callable/layer value and cannot be used inside "
                       "fn; fn arrow stages must stay function-only");
    }
    auto unwrapped = unwrapCallableStage(symbol->type, input_type);
    if (const auto *diagnostic = std::get_if<Diagnostic>(&unwrapped)) {
      return *diagnostic;
    }
    Type result = std::get<Type>(std::move(unwrapped));
    recordCall(expr.id, span, callee, SemanticCallTargetKind::CallableLocal, result,
               true);
    return result;
  }
  return error(span, "Arrow stage '" + callee + "' is not callable");
}

std::variant<Type, Diagnostic>
SemanticAnalyzer::unwrapCallableStage(const Type &stage_type,
                                      const Type &input_type) {
  if (stage_type.base != TypeBase::Callable) {
    return stage_type;
  }
  if (!stage_type.callableReturn) {
    return semantic_detail::tensor_any();
  }
  if (stage_type.callableReturn->base == TypeBase::Tensor &&
      input_type.base == TypeBase::Tensor) {
    return Type::tensor(input_type.tensorDtype,
                        stage_type.callableReturn->tensorShapeExpr,
                        input_type.tensorRank);
  }
  return *stage_type.callableReturn;
}
