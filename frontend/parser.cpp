#include "parser_internal.h"

#include <algorithm>
#include <iostream>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace parser_detail {

bool is_ident_like(TokenType kind) {
  switch (kind) {
  case TokenType::Ident:
  case TokenType::Config:
  case TokenType::True:
  case TokenType::False:
  case TokenType::Int:
  case TokenType::Float:
  case TokenType::Bool:
  case TokenType::Layer:
  case TokenType::Fn:
  case TokenType::If:
  case TokenType::Else:
  case TokenType::Elif:
  case TokenType::Return:
    return true;
  default:
    return false;
  }
}

std::string expect_string(const Token &token) {
  if (const auto *value = std::get_if<std::string>(&token.value)) {
    return *value;
  }
  throw std::runtime_error("Expected string token at " +
                           std::to_string(token.line) + ":" +
                           std::to_string(token.column));
}

std::int64_t expect_int(const Token &token) {
  if (const auto *value = std::get_if<std::int64_t>(&token.value)) {
    return *value;
  }
  throw std::runtime_error("Expected int literal at " +
                           std::to_string(token.line) + ":" +
                           std::to_string(token.column));
}

double expect_float(const Token &token) {
  if (const auto *value = std::get_if<double>(&token.value)) {
    return *value;
  }
  throw std::runtime_error("Expected float literal at " +
                           std::to_string(token.line) + ":" +
                           std::to_string(token.column));
}

bool contains_token(const std::vector<TokenType> &values, TokenType kind) {
  return std::find(values.begin(), values.end(), kind) != values.end();
}

static int count_expr_list(const std::vector<ExprPtr> &exprs) {
  int count = 0;
  for (const auto &expr : exprs) {
    count += count_stage_sites(*expr);
  }
  return count;
}

int count_stage_sites(const Expr &expr) {
  return std::visit(
      [](const auto &value) -> int {
        using T = std::decay_t<decltype(value)>;
        if constexpr (std::is_same_v<T, CallExpr>) {
          return 1;
        } else if constexpr (std::is_same_v<T, RepeatExpr>) {
          return count_stage_sites(*value.stage) +
                 count_stage_sites(*value.count);
        } else if constexpr (std::is_same_v<T, UnaryExpr>) {
          return count_stage_sites(*value.operand);
        } else if constexpr (std::is_same_v<T, BinaryExpr>) {
          return count_stage_sites(*value.lhs) + count_stage_sites(*value.rhs);
        } else if constexpr (std::is_same_v<T, TernaryExpr>) {
          return count_stage_sites(*value.thenExpr) +
                 count_stage_sites(*value.condition) +
                 count_stage_sites(*value.elseExpr);
        } else if constexpr (std::is_same_v<T, TupleExpr>) {
          return count_expr_list(value.elements);
        } else if constexpr (std::is_same_v<T, ListExpr>) {
          return count_expr_list(value.elements);
        } else if constexpr (std::is_same_v<T, ArrowExpr>) {
          return count_stage_sites(*value.source) +
                 count_expr_list(value.stages);
        } else {
          return 0;
        }
      },
      expr.kind);
}

} // namespace parser_detail

namespace {

using parser_detail::expect_string;
using parser_detail::span_of;

struct ParseFailure final : std::runtime_error {
  using std::runtime_error::runtime_error;
};

} // namespace

Parser::Parser(std::vector<Token> tokens)
    : tokens_(std::move(tokens)), arena_(std::make_unique<Arena>()) {}

ExprPtr Parser::makeExpr(SourceSpan span, ExprKind kind) {
  return arena_->allocate<Expr>(Expr{nextNodeId_++, span, std::move(kind)});
}

Stmt Parser::makeStmt(SourceSpan span, StmtKind kind) {
  Stmt stmt;
  stmt.id = nextNodeId_++;
  stmt.span = span;
  stmt.kind = std::move(kind);
  return stmt;
}

std::optional<Diagnostic> Parser::takeLastDiagnostic() {
  auto diagnostic = lastDiagnostic_;
  lastDiagnostic_.reset();
  return diagnostic;
}

/**
 * @brief Parses the entire token stream into a Program AST.
 *
 * Top-level definitions can be layers, functions, configs, or statements.
 * @return A ParseResult containing the Program or a Diagnostic on failure.
 */
ParseResult Parser::parseProgram() {
  try {
    Program program;
    while (const Token *token = peek(0)) {
      switch (token->kind) {
      case TokenType::Newline:
      case TokenType::Dedent:
        consume();
        break;
      case TokenType::Eof:
        program.arena = std::move(arena_);
        return program;
      case TokenType::Layer:
        program.layers.push_back(parseLayer());
        break;
      case TokenType::Fn:
        program.functions.push_back(parseFunction());
        break;
      case TokenType::Config:
        program.configs.push_back(parseConfig());
        break;
      case TokenType::Struct:
        program.structs.push_back(parseStruct());
        break;
      case TokenType::Enum:
        program.enums.push_back(parseEnum());
        break;
      case TokenType::Ident:
        if (peekKind(1) == TokenType::Eq || peekKind(1) == TokenType::Colon) {
          program.globals.push_back(parseStmt());
        } else {
          failHere("Unexpected token at top level");
        }
        break;
      default:
        failHere("Unexpected token at top level");
      }
    }
    program.arena = std::move(arena_);
    return program;
  } catch (const ParseFailure &) {
    return lastDiagnostic_.value_or(
        Diagnostic::error(DiagnosticCode::ParserError, "Parser error"));
  }
}

Stmt Parser::parseScope() {
  DepthGuard depth_guard(recursionDepth_, *this);
  while (peekKind(0) == TokenType::Newline) {
    consume();
  }
  Token indent_token =
      expect(TokenType::Indent, "Expected indentation for block");
  std::vector<Stmt> statements;
  while (peekKind(0) != TokenType::Dedent) {
    if (peekKind(0) == TokenType::Newline) {
      consume();
      continue;
    }
    if (peekKind(0) == TokenType::Eof) {
      failHere("Expected DEDENT");
    }
    statements.push_back(parseStmt());
  }
  expect(TokenType::Dedent, "Expected DEDENT");
  return makeStmt(span_of(indent_token), ScopeStmt{std::move(statements)});
}

Stmt Parser::parseStmt() {
  const Token *token = peek(0);
  if (token == nullptr) {
    failHere("Expected statement");
  }

  switch (token->kind) {
  case TokenType::Return: {
    Token start = consume();
    ExprPtr expr;
    auto next = peekKind(0);
    if (!next || *next == TokenType::Semi || *next == TokenType::Newline ||
        *next == TokenType::Dedent || *next == TokenType::Eof) {
      expr = makeExpr(span_of(start), IdentifierExpr{"None"});
    } else {
      expr = parseExpression();
    }
    consumeTerminator();
    return makeStmt(span_of(start), ReturnStmt{std::move(expr)});
  }
  // case TokenType::Let:
  //     return parseLetVarDecl();
  case TokenType::Ident:
    if (peekKind(1) == TokenType::Colon || peekKind(1) == TokenType::Eq) {
      Token start = *token;
      std::string name = consumeIdent("Expected assignment target");

      Type type = Type::unknown();
      if (peekKind(0) == TokenType::Colon) {
        consume();
        type = parseType();
      }

      ExprPtr init;
      if (peekKind(0) == TokenType::Eq) {
        consume();
        init = parseExpression();
      } else if (type.base == TypeBase::Unknown) {
        failToken("Variable declaration needs a type annotation or initializer",
                  start);
      }

      consumeTerminator();

      if (type.base != TypeBase::Unknown) {
        return makeStmt(span_of(start),
                        VarDecl{std::move(name), std::move(type),
                                std::move(init), std::nullopt});
      } else {
        return makeStmt(span_of(start),
                        AssignStmt{std::move(name), std::move(init)});
      }
    } else if (peekKind(1) == TokenType::Dot) {
      Token start = *token;
      auto target = parseMemberAccessExpression();
      if (peekKind(0) == TokenType::Eq) {
        consume();
        auto value = parseExpression();
        consumeTerminator();
        return makeStmt(span_of(start),
                        FieldAssignStmt{std::move(target), std::move(value)});
      }
      consumeTerminator();
      return makeStmt(span_of(start), ExprStmt{std::move(target)});
    } else if (peekKind(1) == TokenType::OpenParen) {
      Token start = *token;
      auto expr = parseExpression();
      consumeTerminator();
      return makeStmt(span_of(start), ExprStmt{std::move(expr)});
    }
    failToken("Unexpected identifier or missing assignment.", *token);
  // case TokenType::Mut:
  //     failToken("Mutable declarations must start with 'let mut'", *token);
  case TokenType::Indent:
    return parseScope();
  case TokenType::If: {
    Token start = consume();
    auto condition = parseExpression();
    expect(TokenType::Colon, "Expected ':' after if condition");
    auto thenStmt = std::make_unique<Stmt>(parseScope());
    std::vector<IfBranch> elifs;
    while (peekKind(0) == TokenType::Elif) {
      consume();
      auto elif_condition = parseExpression();
      expect(TokenType::Colon, "Expected ':' after elif condition");
      auto elif_body = std::make_unique<Stmt>(parseScope());
      elifs.push_back(
          IfBranch{std::move(elif_condition), std::move(elif_body)});
    }
    StmtPtr elseStmt;
    if (peekKind(0) == TokenType::Else) {
      consume();
      if (peekKind(0) == TokenType::Colon) {
        consume();
      }
      elseStmt = std::make_unique<Stmt>(parseScope());
    }
    return makeStmt(span_of(start), IfStmt{
                                        std::move(condition),
                                        std::move(thenStmt),
                                        std::move(elifs),
                                        std::move(elseStmt),
                                    });
  }
  case TokenType::Break: {
    Token start = consume();
    consumeTerminator();
    return makeStmt(span_of(start), BreakStmt{});
  }
  case TokenType::Loop: {
    Token start = consume();
    if (peekKind(0) == TokenType::Colon) {
      consume();
      auto body = std::make_unique<Stmt>(parseScope());
      return makeStmt(span_of(start),
                      LoopStmt{false, std::nullopt,
                               makeExpr(span_of(start), BoolLiteral{true}),
                               nullptr, nullptr, std::move(body)});
    }
    if (peekKind(0) == TokenType::Ident && peekKind(1) == TokenType::Eq) {
      std::string iter_var = consumeIdent("Expected loop variable name");
      expect(TokenType::Eq, "Expected '=' after loop variable");
      auto range_start = parseExpression();
      expect(TokenType::To, "Expected 'to' in loop range");
      auto range_end = parseExpression();
      expect(TokenType::Colon, "Expected ':' after loop range");
      auto body = std::make_unique<Stmt>(parseScope());
      return makeStmt(span_of(start),
                      LoopStmt{true, std::move(iter_var), nullptr,
                               std::move(range_start), std::move(range_end),
                               std::move(body)});
    }
    auto first = parseExpression();
    if (peekKind(0) == TokenType::To) {
      consume();
      auto range_end = parseExpression();
      expect(TokenType::Colon, "Expected ':' after loop range");
      auto body = std::make_unique<Stmt>(parseScope());
      return makeStmt(span_of(start),
                      LoopStmt{true, std::nullopt, nullptr, std::move(first),
                               std::move(range_end), std::move(body)});
    }
    expect(TokenType::Colon, "Expected ':' after loop condition");
    auto body = std::make_unique<Stmt>(parseScope());
    return makeStmt(span_of(start),
                    LoopStmt{false, std::nullopt, std::move(first), nullptr,
                             nullptr, std::move(body)});
  }
  default:
    failToken("Unexpected token in statement", *token);
  }
}
// this fn parseing the let keyword and assign wheather it mutable or not.
// Stmt Parser::parseLetVarDecl() {
//     Token start = expect(TokenType::Let, "Expected 'let'");
//     bool is_mutable = false;
//     if (peekKind(0) == TokenType::Mut) {
//         consume();
//         is_mutable = true;
//     }
//     std::string name = consumeIdent("Expected variable name");
//     Type type = Type::unknown();
//     if (peekKind(0) == TokenType::Colon) {
//         consume();
//         type = parseType();
//     }
//     ExprPtr init;
//     if (peekKind(0) == TokenType::Eq) {
//         consume();
//         init = parseExpression();
//     }
//     if (type.base == TypeBase::Unknown && !init) {
//         failToken("Variable declaration needs a type annotation or
//         initializer", start);
//     }
//     consumeTerminator();
//     return make_stmt(
//         span_of(start),
//         VarDecl{std::move(name), std::move(type), std::move(init),
//         std::nullopt, is_mutable}
//     );
// }

Layer Parser::parseLayer() {
  Token start = expect(TokenType::Layer, "Expected 'layer' keyword");
  std::string name = consumeIdent("Expected layer name");
  auto args = parseCallableArgs();
  Type returnType =
      parseCallableReturnType("Expected ':' after layer signature");
  Stmt body = parseScope();
  return Layer{span_of(start), std::move(name), std::move(args),
               std::move(returnType), std::move(body)};
}

Function Parser::parseFunction() {
  Token start = expect(TokenType::Fn, "Expected 'fn' keyword");
  std::string name = consumeIdent("Expected function name");
  auto args = parseCallableArgs();
  Type returnType =
      parseCallableReturnType("Expected ':' after function signature");
  Stmt body = parseScope();
  return Function{span_of(start), std::move(name), std::move(args),
                  std::move(returnType), std::move(body)};
}

Config Parser::parseConfig() {
  Token start = expect(TokenType::Config, "Expected 'config' keyword");
  std::string name = consumeIdent("Expected config name");
  expect(TokenType::Colon, "Expected ':' after config name");
  while (peekKind(0) == TokenType::Newline) {
    consume();
  }

  std::vector<Field> fields;
  if (peekKind(0) == TokenType::Indent) {
    consume();
    while (peekKind(0) != TokenType::Dedent) {
      if (peekKind(0) == TokenType::Newline) {
        consume();
        continue;
      }
      std::string field_name = consumeIdent("Expected field name");
      Type type = Type::unknown();
      if (peekKind(0) == TokenType::Colon) {
        consume();
        type = parseType();
      }
      ExprPtr init = nullptr;
      if (peekKind(0) == TokenType::Eq) {
        consume();
        init = parseExpression();
      }
      fields.push_back(
          Field{std::move(field_name), std::move(type), std::move(init)});
      consumeTerminator();
    }
    expect(TokenType::Dedent, "Expected DEDENT");
  }
  return Config{span_of(start), std::move(name), std::move(fields)};
}

StructDecl Parser::parseStruct() {
  Token start = expect(TokenType::Struct, "Expected 'struct' keyword");
  std::string name = consumeIdent("Expected struct name");
  expect(TokenType::Colon, "Expected ':' after struct name");
  while (peekKind(0) == TokenType::Newline) {
    consume();
  }

  std::vector<Field> fields;
  if (peekKind(0) == TokenType::Indent) {
    consume();
    while (peekKind(0) != TokenType::Dedent) {
      if (peekKind(0) == TokenType::Newline) {
        consume();
        continue;
      }
      std::string field_name = consumeIdent("Expected field name");
      Type type = Type::unknown();
      if (peekKind(0) == TokenType::Colon) {
        consume();
        type = parseType();
      }
      ExprPtr init = nullptr;
      if (peekKind(0) == TokenType::Eq) {
        consume();
        init = parseExpression();
      }
      fields.push_back(
          Field{std::move(field_name), std::move(type), std::move(init)});
      consumeTerminator();
    }
    expect(TokenType::Dedent, "Expected DEDENT");
  }
  return StructDecl{span_of(start), std::move(name), std::move(fields)};
}

EnumDecl Parser::parseEnum() {
  Token start = expect(TokenType::Enum, "Expected 'enum' keyword");
  std::string name = consumeIdent("Expected enum name");
  expect(TokenType::Colon, "Expected ':' after enum name");
  while (peekKind(0) == TokenType::Newline) {
    consume();
  }

  std::vector<std::string> variants;
  if (peekKind(0) == TokenType::Indent) {
    consume();
    while (peekKind(0) != TokenType::Dedent) {
      if (peekKind(0) == TokenType::Newline) {
        consume();
        continue;
      }
      variants.push_back(consumeIdent("Expected enum variant name"));
      consumeTerminator();
    }
    expect(TokenType::Dedent, "Expected DEDENT");
  } else {
    failHere("Expected indented variants block for enum '" + name + "'");
  }
  if (variants.empty()) {
    failHere("Enum '" + name + "' must define at least one variant");
  }
  return EnumDecl{span_of(start), std::move(name), std::move(variants)};
}

std::vector<Arg> Parser::parseCallableArgs() {
  expect(TokenType::OpenParen, "Expected '('");
  std::vector<Arg> args;
  if (peekKind(0) != TokenType::CloseParen) {
    while (true) {
      std::string arg_name = consumeIdent("Expected argument name");
      Type type = Type::unknown();
      if (peekKind(0) == TokenType::Colon) {
        consume();
        type = parseType();
      }
      ExprPtr defaultValue = nullptr;
      if (peekKind(0) == TokenType::Eq) {
        consume();
        defaultValue = parseExpression();
      }
      args.push_back(
          Arg{std::move(arg_name), std::move(type), std::move(defaultValue)});
      if (peekKind(0) == TokenType::Comma) {
        consume();
      } else {
        break;
      }
    }
  }
  expect(TokenType::CloseParen, "Expected ')'");
  return args;
}

Type Parser::parseCallableReturnType(const std::string &colon_error) {
  expect(TokenType::Colon, colon_error);
  if (peekKind(0) == TokenType::Newline || peekKind(0) == TokenType::Indent) {
    return Type::unknown();
  }
  Type returnType = parseType();
  expect(TokenType::Colon, "Expected ':' after return type");
  return returnType;
}

const Token *Parser::peek(std::size_t offset) const {
  const std::size_t position = index_ + offset;
  if (position >= tokens_.size()) {
    return nullptr;
  }
  return &tokens_[position];
}

std::optional<TokenType> Parser::peekKind(std::size_t offset) const {
  const Token *token = peek(offset);
  if (token == nullptr) {
    return std::nullopt;
  }
  return token->kind;
}

Token Parser::consume() {
  if (index_ >= tokens_.size()) {
    failHere("Unexpected end of tokens");
  }
  return tokens_[index_++];
}

Token Parser::expect(TokenType kind, const std::string &message) {
  const Token *token = peek(0);
  if (token == nullptr) {
    failHere(message);
  }
  if (token->kind != kind) {
    failToken(message, *token);
  }
  return consume();
}

std::string Parser::consumeIdent(const std::string &message) {
  Token token = consume();
  switch (token.kind) {
  case TokenType::Ident:
    return expect_string(token);
  case TokenType::Config:
    return "config";
  case TokenType::True:
    return "true";
  case TokenType::False:
    return "false";
  case TokenType::Int:
    return "int";
  case TokenType::Float:
    return "float";
  case TokenType::Bool:
    return "bool";
  case TokenType::Layer:
    return "layer";
  case TokenType::Fn:
    return "fn";
  case TokenType::If:
    return "if";
  case TokenType::Else:
    return "else";
  case TokenType::Elif:
    return "elif";
  case TokenType::Return:
    return "return";
  case TokenType::Tensor:
    return "tensor";
  default:
    failToken(message, token);
  }
}

void Parser::consumeTerminator() {
  bool found = false;
  while (peekKind(0) == TokenType::Semi || peekKind(0) == TokenType::Newline) {
    consume();
    found = true;
  }
  if (!found &&
      !(peekKind(0) == TokenType::Dedent || peekKind(0) == TokenType::Eof)) {
    failHere("Expected ';' or newline at end of statement");
  }
}

void Parser::failHere(const std::string &message) {
  if (const Token *token = peek(0)) {
    failToken(message, *token);
  }
  if (!tokens_.empty()) {
    const Token &last = tokens_.back();
    record(Diagnostic::error(DiagnosticCode::ParserError, message)
               .withSpan(last.line, last.column)
               .withHelp("Reached end of file after " +
                         std::to_string(last.line) + ":" +
                         std::to_string(last.column)));
  } else {
    record(Diagnostic::error(DiagnosticCode::ParserError, message)
               .withHelp("The parser did not receive any tokens"));
  }
  throw ParseFailure(message);
}

void Parser::failToken(const std::string &message, const Token &token) {
  record(Diagnostic::error(DiagnosticCode::ParserError, message)
             .withSpan(token.line, token.column));
  throw ParseFailure(message);
}

void Parser::record(Diagnostic diagnostic) {
  lastDiagnostic_ = std::move(diagnostic);
}

