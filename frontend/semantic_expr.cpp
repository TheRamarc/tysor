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
            TYSOR_ASSIGN_OR_RETURN(Type item, analyzeExpr(*element, program));
            types.push_back(std::move(item));
          }
          return Type::tuple(std::move(types));
        } else if constexpr (std::is_same_v<T, ListExpr>) {
          std::vector<Type> types;
          for (const auto &element : value.elements) {
            TYSOR_ASSIGN_OR_RETURN(Type element_type,
                                   analyzeExpr(*element, program));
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
  if (enums_.count(name) != 0) {
    return error(span, "Enum '" + name + "' requires a variant access (e.g. '" +
                           name + ".Variant')");
  }
  return error(span, "Undefined variable '" + name + "'");
}

std::variant<Type, Diagnostic>
SemanticAnalyzer::visitCall(const Expr &expr, const std::string &callee,
                            const std::vector<CallArgument> &args,
                            const SourceSpan &span, const Program &program) {
  auto function = functions_.find(callee);
  if (function != functions_.end()) {
    TYSOR_RETURN_IF_ERROR(ensureCallAllowed(callee, false, span));
    TYSOR_RETURN_IF_ERROR(
        validateSignatureArity(function->second, args.size(), span));
    std::vector<Type> argTypes;
    const auto op_id = lookupOpId(callee);
    for (std::size_t index = 0; index < args.size(); ++index) {
      TYSOR_ASSIGN_OR_RETURN(Type actual,
                             analyzeExpr(*args[index].value, program));
      argTypes.push_back(actual);
      if (op_id == OpId::Len && index == 0) {
        if (!(actual.base == TypeBase::Str || actual.base == TypeBase::List ||
              actual.base == TypeBase::Unknown)) {
          return error(span, "Argument 1 to 'len' must have type str or list, got " +
                                 typeToString(actual));
        }
        continue;
      }
      if (op_id == OpId::ListAppend && index == 1 &&
          argTypes[0].base == TypeBase::List && !argTypes[0].elements.empty()) {
        if (!isCompatible(argTypes[0].elements[0], actual)) {
          return error(span, "Argument 2 to 'list_append' has incompatible type. Expected " +
                                 typeToString(argTypes[0].elements[0]) +
                                 ", got " + typeToString(actual));
        }
        continue;
      }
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
    TYSOR_RETURN_IF_ERROR(ensureCallAllowed(callee, true, span));
    TYSOR_RETURN_IF_ERROR(
        validateSignatureArity(layer->second, args.size(), span));
    std::vector<Type> argTypes;
    for (std::size_t index = 0; index < args.size(); ++index) {
      TYSOR_ASSIGN_OR_RETURN(Type actual,
                             analyzeExpr(*args[index].value, program));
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
    TYSOR_ASSIGN_OR_RETURN(Type input_type, analyzeExpr(*args[0].value, program));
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

  auto struct_iter = structs_.find(callee);
  if (struct_iter != structs_.end()) {
    const auto &fields = struct_iter->second;
    std::vector<bool> assigned(fields.size(), false);
    bool seen_named = false;
    for (std::size_t index = 0; index < args.size(); ++index) {
      std::size_t field_index = 0;
      if (args[index].name) {
        seen_named = true;
        auto found = std::find_if(fields.begin(), fields.end(),
                                  [&](const StructFieldInfo &f) {
                                    return f.name == *args[index].name;
                                  });
        if (found == fields.end()) {
          return error(span, "Unknown field '" + *args[index].name +
                                 "' in constructor for struct '" + callee + "'");
        }
        field_index = static_cast<std::size_t>(found - fields.begin());
      } else {
        if (seen_named) {
          return error(span, "Positional argument cannot follow named argument "
                             "in constructor for struct '" + callee + "'");
        }
        if (index >= fields.size()) {
          return error(span, "Struct '" + callee + "' expects at most " +
                                 std::to_string(fields.size()) +
                                 " argument(s), got " +
                                 std::to_string(args.size()));
        }
        field_index = index;
      }
      if (assigned[field_index]) {
        return error(span, "Duplicate value for field '" +
                               fields[field_index].name + "' on struct '" +
                               callee + "'");
      }
      TYSOR_ASSIGN_OR_RETURN(Type actual,
                             analyzeExpr(*args[index].value, program));
      if (!isCompatible(fields[field_index].type, actual)) {
        return error(span, "Field '" + fields[field_index].name +
                               "' on struct '" + callee +
                               "' has incompatible type. Expected " +
                               typeToString(fields[field_index].type) +
                               ", got " + typeToString(actual));
      }
      assigned[field_index] = true;
    }
    for (std::size_t index = 0; index < fields.size(); ++index) {
      if (!assigned[index] && fields[index].defaultValue == nullptr) {
        return error(span, "Missing required field '" + fields[index].name +
                               "' in constructor for struct '" + callee + "'");
      }
    }
    Type result = Type::structType(callee);
    recordCall(expr.id, span, callee, SemanticCallTargetKind::StructConstructor,
               result, false);
    return result;
  }

  if (enums_.count(callee) != 0) {
    return error(span, "Enum type '" + callee +
                           "' cannot be called like a function");
  }

  return error(span, "Undefined function or layer '" + callee + "'");
}

std::variant<Type, Diagnostic>
SemanticAnalyzer::visitUnary(const Expr &operand, TokenType op,
                             const SourceSpan &span, const Program &program) {
  TYSOR_ASSIGN_OR_RETURN(Type operand_type, analyzeExpr(operand, program));
  if (op == TokenType::Bang) {
    TYSOR_RETURN_IF_ERROR(ensureConditionType(operand_type, span, "Unary '!'"));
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
      if (!findVar(lhs_id->name)) {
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
        auto enum_it = enums_.find(lhs_id->name);
        if (enum_it != enums_.end()) {
          auto variant_it = std::find(enum_it->second.begin(),
                                      enum_it->second.end(), rhs_id->name);
          if (variant_it == enum_it->second.end()) {
            return error(span, "Unknown variant '" + rhs_id->name +
                                   "' on enum '" + lhs_id->name + "'");
          }
          const auto ordinal =
              static_cast<std::size_t>(variant_it - enum_it->second.begin());
          Type enum_type = Type::enumType(lhs_id->name);
          recordEnumAccess(expr.id, span, lhs_id->name, rhs_id->name, ordinal,
                           enum_type);
          return enum_type;
        }
      }
    }
    if (rhs_id == nullptr) {
      return error(span, "Expected field identifier after '.'");
    }
    TYSOR_ASSIGN_OR_RETURN(Type lhs_type, analyzeExpr(lhs, program));
    if (lhs_type.base != TypeBase::Struct || !lhs_type.structName) {
      return error(span, "Cannot access field '" + rhs_id->name +
                             "' on non-struct type " + typeToString(lhs_type));
    }
    auto s_iter = structs_.find(*lhs_type.structName);
    if (s_iter == structs_.end()) {
      return error(span, "Unknown struct '" + *lhs_type.structName + "'");
    }
    auto f_iter = std::find_if(
        s_iter->second.begin(), s_iter->second.end(),
        [&](const StructFieldInfo &f) { return f.name == rhs_id->name; });
    if (f_iter == s_iter->second.end()) {
      return error(span, "Unknown field '" + rhs_id->name + "' on struct '" +
                             *lhs_type.structName + "'");
    }
    return f_iter->type;
  }

  TYSOR_ASSIGN_OR_RETURN(Type lhs_type, analyzeExpr(lhs, program));
  TYSOR_ASSIGN_OR_RETURN(Type rhs_type, analyzeExpr(rhs, program));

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
    if (op == TokenType::Plus && lhs_type.base == TypeBase::Str &&
        rhs_type.base == TypeBase::Str) {
      return Type::strType();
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
    if (lhs_type.base == TypeBase::Str && rhs_type.base == TypeBase::Str) {
      return Type::boolType();
    }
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
  TYSOR_ASSIGN_OR_RETURN(Type condition_type, analyzeExpr(condition, program));
  TYSOR_RETURN_IF_ERROR(ensureConditionType(condition_type, condition.span,
                                            "Ternary condition"));
  TYSOR_ASSIGN_OR_RETURN(Type then_type, analyzeExpr(thenExpr, program));
  TYSOR_ASSIGN_OR_RETURN(Type else_type, analyzeExpr(elseExpr, program));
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
    TYSOR_ASSIGN_OR_RETURN(Type analyzed, analyzeExpr(*arg.value, program));
    argTypes.push_back(std::move(analyzed));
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
      TYSOR_RETURN_IF_ERROR(validateSignatureArity(
          function->second, ctor_arg_types.size(), span));
      stage_type = semantic_detail::infer_call_result_type(
          callee, function->second.returnType, ctor_arg_types);
    } else {
      TYSOR_RETURN_IF_ERROR(
          validateSignatureArity(function->second, argTypes.size(), span));
      stage_type = semantic_detail::infer_call_result_type(
          callee, function->second.returnType, argTypes);
    }
    TYSOR_ASSIGN_OR_RETURN(Type result,
                           unwrapCallableStage(stage_type, input_type));
    recordCall(expr.id, span, callee,
               isBuiltinOp(callee) ? SemanticCallTargetKind::BuiltinFunction
                                   : SemanticCallTargetKind::Function,
               result, true);
    return result;
  }

  auto layer = layers_.find(callee);
  if (layer != layers_.end()) {
    TYSOR_RETURN_IF_ERROR(ensureCallAllowed(callee, true, span));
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
    TYSOR_ASSIGN_OR_RETURN(Type result,
                           unwrapCallableStage(symbol->type, input_type));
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
