#include "parser.h"

#include <sstream>
#include <type_traits>
#include <utility>

namespace {

std::string indent(std::size_t count) { return std::string(count, ' '); }

void append_expr_summary(std::ostringstream &out, const Expr &expr);
void append_stmt_summary(std::ostringstream &out, const Stmt &stmt,
                         std::size_t level);

const char *operator_text(TokenType kind) {
  switch (kind) {
  case TokenType::Plus:
    return "+";
  case TokenType::Minus:
    return "-";
  case TokenType::Star:
    return "*";
  case TokenType::Slash:
    return "/";
  case TokenType::DoubleSlash:
    return "//";
  case TokenType::EqEq:
    return "==";
  case TokenType::Neq:
    return "!=";
  case TokenType::Lt:
    return "<";
  case TokenType::Gt:
    return ">";
  case TokenType::LtEq:
    return "<=";
  case TokenType::GtEq:
    return ">=";
  case TokenType::AmpAmp:
    return "&&";
  case TokenType::PipePipe:
    return "||";
  case TokenType::Bang:
    return "!";
  case TokenType::Dot:
    return ".";
  default:
    return tokenTypeName(kind);
  }
}

void append_joined_exprs(std::ostringstream &out,
                         const std::vector<ExprPtr> &exprs) {
  for (std::size_t index = 0; index < exprs.size(); ++index) {
    if (index != 0) {
      out << ", ";
    }
    append_expr_summary(out, *exprs[index]);
  }
}

void append_args(std::ostringstream &out, const std::vector<Arg> &args) {
  for (std::size_t index = 0; index < args.size(); ++index) {
    if (index != 0) {
      out << ", ";
    }
    const auto &arg = args[index];
    out << arg.name;
    if (arg.type.base != TypeBase::Unknown) {
      out << ": " << typeToString(arg.type);
    }
    if (arg.defaultValue) {
      out << " = ";
      append_expr_summary(out, *arg.defaultValue);
    }
  }
}

void append_expr_summary(std::ostringstream &out, const Expr &expr) {
  std::visit(
      [&](const auto &value) {
        using T = std::decay_t<decltype(value)>;
        if constexpr (std::is_same_v<T, IntLiteral>) {
          out << value.value;
        } else if constexpr (std::is_same_v<T, FloatLiteral>) {
          out << value.value;
        } else if constexpr (std::is_same_v<T, BoolLiteral>) {
          out << (value.value ? "true" : "false");
        } else if constexpr (std::is_same_v<T, StringLiteral>) {
          out << '"' << value.value << '"';
        } else if constexpr (std::is_same_v<T, IdentifierExpr>) {
          out << value.name;
        } else if constexpr (std::is_same_v<T, CallExpr>) {
          out << value.callee << '(';
          for (std::size_t index = 0; index < value.args.size(); ++index) {
            if (index != 0) {
              out << ", ";
            }
            const auto &arg = value.args[index];
            if (arg.name) {
              out << *arg.name << ": ";
            }
            append_expr_summary(out, *arg.value);
          }
          out << ')';
        } else if constexpr (std::is_same_v<T, RepeatExpr>) {
          append_expr_summary(out, *value.stage);
          out << '[';
          append_expr_summary(out, *value.count);
          out << ']';
        } else if constexpr (std::is_same_v<T, UnaryExpr>) {
          out << operator_text(value.op);
          append_expr_summary(out, *value.operand);
        } else if constexpr (std::is_same_v<T, BinaryExpr>) {
          out << '(';
          append_expr_summary(out, *value.lhs);
          out << ' ' << operator_text(value.op) << ' ';
          append_expr_summary(out, *value.rhs);
          out << ')';
        } else if constexpr (std::is_same_v<T, TernaryExpr>) {
          out << '(';
          append_expr_summary(out, *value.thenExpr);
          out << " if ";
          append_expr_summary(out, *value.condition);
          out << " else ";
          append_expr_summary(out, *value.elseExpr);
          out << ')';
        } else if constexpr (std::is_same_v<T, TupleExpr>) {
          out << '(';
          append_joined_exprs(out, value.elements);
          out << ')';
        } else if constexpr (std::is_same_v<T, ListExpr>) {
          out << '[';
          append_joined_exprs(out, value.elements);
          out << ']';
        } else if constexpr (std::is_same_v<T, ArrowExpr>) {
          append_expr_summary(out, *value.source);
          for (const auto &stage : value.stages) {
            out << " -> ";
            append_expr_summary(out, *stage);
          }
        }
      },
      expr.kind);
}

void append_stmt_summary(std::ostringstream &out, const Stmt &stmt,
                         std::size_t level) {
  out << indent(level);
  std::visit(
      [&](const auto &value) {
        using T = std::decay_t<decltype(value)>;
        if constexpr (std::is_same_v<T, ReturnStmt>) {
          out << "return ";
          append_expr_summary(out, *value.value);
          out << '\n';
        } else if constexpr (std::is_same_v<T, ExprStmt>) {
          out << "expr ";
          append_expr_summary(out, *value.value);
          out << '\n';
        } else if constexpr (std::is_same_v<T, VarDecl>) {
          out << value.name << ": " << typeToString(value.type);
          if (value.init) {
            out << " = ";
            append_expr_summary(out, *value.init);
          }
          out << '\n';
        } else if constexpr (std::is_same_v<T, AssignStmt>) {
          out << "assign " << value.name << " = ";
          append_expr_summary(out, *value.value);
          out << '\n';
        } else if constexpr (std::is_same_v<T, FieldAssignStmt>) {
          out << "field_assign ";
          append_expr_summary(out, *value.target);
          out << " = ";
          append_expr_summary(out, *value.value);
          out << '\n';
        } else if constexpr (std::is_same_v<T, ScopeStmt>) {
          out << "scope statements=" << value.statements.size() << '\n';
          for (const auto &child : value.statements) {
            append_stmt_summary(out, child, level + 2);
          }
        } else if constexpr (std::is_same_v<T, IfStmt>) {
          out << "if ";
          append_expr_summary(out, *value.condition);
          out << '\n';
          append_stmt_summary(out, *value.thenStmt, level + 2);
          for (const auto &branch : value.elifs) {
            out << indent(level) << "elif ";
            append_expr_summary(out, *branch.condition);
            out << '\n';
            append_stmt_summary(out, *branch.body, level + 2);
          }
          if (value.elseStmt) {
            out << indent(level) << "else\n";
            append_stmt_summary(out, *value.elseStmt, level + 2);
          }
        } else if constexpr (std::is_same_v<T, LoopStmt>) {
          out << "loop ";
          if (value.isRange) {
            if (value.iterVar) {
              out << *value.iterVar << " = ";
            }
            append_expr_summary(out, *value.rangeStart);
            out << " to ";
            append_expr_summary(out, *value.rangeEnd);
          } else {
            append_expr_summary(out, *value.condition);
          }
          out << '\n';
          append_stmt_summary(out, *value.body, level + 2);
        } else if constexpr (std::is_same_v<T, BreakStmt>) {
          out << "break\n";
        }
      },
      stmt.kind);
}

} // namespace

Type::Type(const Type &other)
    : base(other.base), elements(other.elements),
      scalarDtype(other.scalarDtype), tensorDtype(other.tensorDtype),
      tensorShapeExpr(other.tensorShapeExpr), tensorRank(other.tensorRank),
      structName(other.structName) {
  if (other.callableReturn) {
    callableReturn = std::make_unique<Type>(*other.callableReturn);
  }
}

Type &Type::operator=(const Type &other) {
  if (this == &other) {
    return *this;
  }
  base = other.base;
  elements = other.elements;
  scalarDtype = other.scalarDtype;
  tensorDtype = other.tensorDtype;
  tensorShapeExpr = other.tensorShapeExpr;
  tensorRank = other.tensorRank;
  structName = other.structName;
  callableReturn = other.callableReturn
                       ? std::make_unique<Type>(*other.callableReturn)
                       : nullptr;
  return *this;
}

Type Type::unknown() {
  Type type;
  type.base = TypeBase::Unknown;
  return type;
}

Type Type::intType() {
  Type type;
  type.base = TypeBase::Int;
  return type;
}

Type Type::int16() {
  Type type = intType();
  type.scalarDtype = "int16";
  return type;
}

Type Type::int32() {
  Type type = intType();
  type.scalarDtype = "int32";
  return type;
}

Type Type::int64() {
  Type type = intType();
  type.scalarDtype = "int64";
  return type;
}

Type Type::floatType() {
  Type type;
  type.base = TypeBase::Float;
  return type;
}

Type Type::float16() {
  Type type = floatType();
  type.scalarDtype = "float16";
  return type;
}

Type Type::float32() {
  Type type = floatType();
  type.scalarDtype = "float32";
  return type;
}

Type Type::float64() {
  Type type = floatType();
  type.scalarDtype = "float64";
  return type;
}

Type Type::boolType() {
  Type type;
  type.base = TypeBase::Bool;
  return type;
}

Type Type::strType() {
  Type type;
  type.base = TypeBase::Str;
  return type;
}

Type Type::noneType() { return Type{}; }

Type Type::tensor(std::optional<std::string> dtype,
                  std::optional<std::string> shape_expr,
                  std::optional<std::size_t> rank) {
  Type type;
  type.base = TypeBase::Tensor;
  type.tensorDtype = std::move(dtype);
  type.tensorShapeExpr = std::move(shape_expr);
  type.tensorRank = rank;
  return type;
}

Type Type::tuple(std::vector<Type> elements) {
  Type type;
  type.base = TypeBase::Tuple;
  type.elements = std::move(elements);
  return type;
}

Type Type::list(std::vector<Type> elements) {
  Type type;
  type.base = TypeBase::List;
  type.elements = std::move(elements);
  return type;
}

Type Type::callable(std::optional<Type> returnType) {
  Type type;
  if (returnType.has_value()) {
    type.callableReturn = std::make_unique<Type>(std::move(returnType.value()));
  }
  type.base = TypeBase::Callable;
  return type;
}

Type Type::structType(std::string name) {
  Type type;
  type.base = TypeBase::Struct;
  type.structName = std::move(name);
  return type;
}

Type Type::enumType(std::string name) {
  Type type;
  type.base = TypeBase::Enum;
  type.structName = std::move(name);
  return type;
}

std::string typeToString(const Type &type) {
  switch (type.base) {
  case TypeBase::Unknown:
    return "unknown";
  case TypeBase::Bool:
    return "bool";
  case TypeBase::Int:
    return type.scalarDtype.value_or("int");
  case TypeBase::Str:
    return "str";
  case TypeBase::Float:
    return type.scalarDtype.value_or("float");
  case TypeBase::Tensor:
    if (type.tensorDtype || type.tensorShapeExpr) {
      std::string result = "tensor[";
      if (type.tensorDtype) {
        result += *type.tensorDtype;
      }
      if (type.tensorShapeExpr) {
        result += ", " + *type.tensorShapeExpr;
      }
      result += ']';
      return result;
    }
    return "tensor";
  case TypeBase::Tuple: {
    std::string result = "tuple[";
    for (std::size_t index = 0; index < type.elements.size(); ++index) {
      if (index != 0) {
        result += ", ";
      }
      result += typeToString(type.elements[index]);
    }
    result += ']';
    return result;
  }
  case TypeBase::List:
    return type.elements.empty()
               ? "list[unknown]"
               : "list[" + typeToString(type.elements[0]) + "]";
  case TypeBase::Callable:
    return type.callableReturn
               ? "callable -> " + typeToString(*type.callableReturn)
               : "callable";
  case TypeBase::Struct:
    return type.structName.value_or("struct");
  case TypeBase::Enum:
    return type.structName.value_or("enum");
  case TypeBase::None:
    return "None";
  }
  return "unknown";
}

std::string programSummary(const Program &program) {
  std::ostringstream out;
  out << "configs=" << program.configs.size() << '\n';
  out << "layers=" << program.layers.size() << '\n';
  out << "functions=" << program.functions.size() << '\n';
  out << "globals=" << program.globals.size();
  return out.str();
}

std::string astToString(const Program &program) {
  std::ostringstream out;
  out << programSummary(program) << '\n';
  for (const auto &config : program.configs) {
    out << "config " << config.name << " fields=" << config.fields.size()
        << '\n';
    for (const auto &field : config.fields) {
      out << "  field " << field.name << ": " << typeToString(field.type);
      if (field.init) {
        out << " = ";
        append_expr_summary(out, *field.init);
      }
      out << '\n';
    }
  }
  for (const auto &s : program.structs) {
    out << "struct " << s.name << " fields=" << s.fields.size() << '\n';
    for (const auto &field : s.fields) {
      out << "  field " << field.name << ": " << typeToString(field.type);
      if (field.init) {
        out << " = ";
        append_expr_summary(out, *field.init);
      }
      out << '\n';
    }
  }
  for (const auto &e : program.enums) {
    out << "enum " << e.name << " variants=" << e.variants.size() << '\n';
    for (const auto &variant : e.variants) {
      out << "  " << variant << '\n';
    }
  }
  for (const auto &layer : program.layers) {
    out << "layer " << layer.name << '(';
    append_args(out, layer.args);
    out << ") -> " << typeToString(layer.returnType) << '\n';
    append_stmt_summary(out, layer.body, 2);
  }
  for (const auto &function : program.functions) {
    out << "fn " << function.name << '(';
    append_args(out, function.args);
    out << ") -> " << typeToString(function.returnType) << '\n';
    append_stmt_summary(out, function.body, 2);
  }
  for (const auto &global : program.globals) {
    append_stmt_summary(out, global, 0);
  }
  return out.str();
}

int countStageSites(const Expr &expr) {
  return std::visit(
      [](const auto &value) -> int {
        using T = std::decay_t<decltype(value)>;
        if constexpr (std::is_same_v<T, CallExpr>) {
          return 1;
        } else if constexpr (std::is_same_v<T, RepeatExpr>) {
          return countStageSites(*value.stage) + countStageSites(*value.count);
        } else if constexpr (std::is_same_v<T, UnaryExpr>) {
          return countStageSites(*value.operand);
        } else if constexpr (std::is_same_v<T, BinaryExpr>) {
          return countStageSites(*value.lhs) + countStageSites(*value.rhs);
        } else if constexpr (std::is_same_v<T, TernaryExpr>) {
          return countStageSites(*value.thenExpr) +
                 countStageSites(*value.condition) +
                 countStageSites(*value.elseExpr);
        } else if constexpr (std::is_same_v<T, TupleExpr> ||
                             std::is_same_v<T, ListExpr>) {
          int count = 0;
          for (const auto &element : value.elements) {
            count += countStageSites(*element);
          }
          return count;
        } else {
          return 0;
        }
      },
      expr.kind);
}
