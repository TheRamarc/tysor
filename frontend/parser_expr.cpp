#include "parser_internal.h"

#include <sstream>
#include <utility>

namespace {

std::optional<std::size_t>
derive_rank_from_shape_expr(const std::string &shape_expr) {
  const auto colon = shape_expr.find(':');
  const auto close = shape_expr.rfind(']');
  const auto open = shape_expr.rfind('[');
  if (colon == std::string::npos || close == std::string::npos ||
      open == std::string::npos) {
    return std::nullopt;
  }
  if (colon < open || colon > close) {
    return std::nullopt;
  }

  const std::string start = shape_expr.substr(open + 1, colon - open - 1);
  const std::string end = shape_expr.substr(colon + 1, close - colon - 1);
  if (end.empty()) {
    return std::nullopt;
  }

  try {
    const int start_value = start.empty() ? 0 : std::stoi(start);
    const int end_value = std::stoi(end);
    if (end_value < start_value) {
      return std::nullopt;
    }
    return static_cast<std::size_t>(end_value - start_value);
  } catch (...) {
    return std::nullopt;
  }
}

} // namespace

ExprPtr Parser::parseExpression() { return parseTupleExpression(); }

ExprPtr Parser::parseTupleExpression() {
  DepthGuard depth_guard(recursionDepth_, *this);
  auto first = parseConditionalExpression();
  if (peekKind(0) != TokenType::Comma) {
    return first;
  }
  const SourceSpan span = first->span;
  std::vector<ExprPtr> elements;
  elements.push_back(std::move(first));
  while (peekKind(0) == TokenType::Comma) {
    consume();
    elements.push_back(parseConditionalExpression());
  }
  return makeExpr(span, TupleExpr{std::move(elements)});
}

ExprPtr Parser::parseConditionalExpression() {
  DepthGuard depth_guard(recursionDepth_, *this);
  auto expr = parsePipelineExpression();
  if (peekKind(0) != TokenType::If) {
    return expr;
  }
  Token if_token = consume();
  auto condition = parsePipelineExpression();
  expect(TokenType::Else, "Expected 'else' in ternary expression");
  auto elseExpr = parseConditionalExpression();
  return makeExpr(
      parser_detail::span_of(if_token),
      TernaryExpr{std::move(expr), std::move(condition), std::move(elseExpr)});
}

ExprPtr Parser::parsePipelineExpression() {
  auto lhs = parseLogicalOrExpression();
  if (peekKind(0) != TokenType::Arrow) {
    return lhs;
  }
  const SourceSpan span =
      peek(0) ? parser_detail::span_of(*peek(0)) : SourceSpan{};
  std::vector<ExprPtr> stages;
  while (peekKind(0) == TokenType::Arrow) {
    Token arrow = consume();
    auto rhs = parseLogicalOrExpression();
    if (parser_detail::count_stage_sites(*rhs) != 1) {
      failToken("RHS of '->' must contain exactly one callable stage site. Use "
                "'stage()[n]' for repetition.",
                arrow);
    }
    stages.push_back(std::move(rhs));
  }
  return makeExpr(span, ArrowExpr{std::move(lhs), std::move(stages)});
}

ExprPtr Parser::parseLogicalOrExpression() {
  auto lhs = parseLogicalAndExpression();
  while (peekKind(0) == TokenType::PipePipe) {
    Token op = consume();
    auto rhs = parseLogicalAndExpression();
    lhs = makeExpr(parser_detail::span_of(op),
                   BinaryExpr{std::move(lhs), std::move(rhs), op.kind});
  }
  return lhs;
}

ExprPtr Parser::parseLogicalAndExpression() {
  auto lhs = parseComparisonExpression();
  while (peekKind(0) == TokenType::AmpAmp) {
    Token op = consume();
    auto rhs = parseComparisonExpression();
    lhs = makeExpr(parser_detail::span_of(op),
                   BinaryExpr{std::move(lhs), std::move(rhs), op.kind});
  }
  return lhs;
}

ExprPtr Parser::parseComparisonExpression() {
  auto lhs = parseAdditiveExpression();
  while (true) {
    auto kind = peekKind(0);
    if (!(kind == TokenType::EqEq || kind == TokenType::Neq ||
          kind == TokenType::Lt || kind == TokenType::Gt ||
          kind == TokenType::LtEq || kind == TokenType::GtEq)) {
      return lhs;
    }
    Token op = consume();
    auto rhs = parseAdditiveExpression();
    lhs = makeExpr(parser_detail::span_of(op),
                   BinaryExpr{std::move(lhs), std::move(rhs), op.kind});
  }
}

ExprPtr Parser::parseAdditiveExpression() {
  auto lhs = parseMultiplicativeExpression();
  while (peekKind(0) == TokenType::Plus || peekKind(0) == TokenType::Minus) {
    Token op = consume();
    auto rhs = parseMultiplicativeExpression();
    lhs = makeExpr(parser_detail::span_of(op),
                   BinaryExpr{std::move(lhs), std::move(rhs), op.kind});
  }
  return lhs;
}

ExprPtr Parser::parseMultiplicativeExpression() {
  auto lhs = parseUnaryExpression();
  while (peekKind(0) == TokenType::Star || peekKind(0) == TokenType::Slash ||
         peekKind(0) == TokenType::DoubleSlash) {
    Token op = consume();
    auto rhs = parseUnaryExpression();
    lhs = makeExpr(parser_detail::span_of(op),
                   BinaryExpr{std::move(lhs), std::move(rhs), op.kind});
  }
  return lhs;
}

ExprPtr Parser::parseUnaryExpression() {
  DepthGuard depth_guard(recursionDepth_, *this);
  if (peekKind(0) == TokenType::Bang || peekKind(0) == TokenType::Minus) {
    Token op = consume();
    auto operand = parseUnaryExpression();
    return makeExpr(parser_detail::span_of(op),
                    UnaryExpr{std::move(operand), op.kind});
  }
  return parseMemberAccessExpression();
}

ExprPtr Parser::parseMemberAccessExpression() {
  auto lhs = parsePrimaryExpression();
  while (peekKind(0) == TokenType::Dot) {
    Token op = consume();
    const Token *ident = peek(0);
    if (ident == nullptr) {
      failHere("Expected identifier after '.'");
    }
    std::string name = consumeIdent("Expected identifier after '.'");
    auto rhs =
        makeExpr(parser_detail::span_of(*ident), IdentifierExpr{std::move(name)});
    lhs = makeExpr(parser_detail::span_of(op),
                   BinaryExpr{std::move(lhs), std::move(rhs), op.kind});
  }
  return lhs;
}

ExprPtr Parser::parsePrimaryExpression() {
  DepthGuard depth_guard(recursionDepth_, *this);
  auto kind = peekKind(0);
  if (!kind.has_value()) {
    failHere("Expected expression");
  }

  ExprPtr result;
  switch (*kind) {
  case TokenType::IntLit: {
    Token token = consume();
    result = makeExpr(parser_detail::span_of(token),
                      IntLiteral{parser_detail::expect_int(token)});
    break;
  }
  case TokenType::FloatLit: {
    Token token = consume();
    result = makeExpr(parser_detail::span_of(token),
                      FloatLiteral{parser_detail::expect_float(token)});
    break;
  }
  case TokenType::True: {
    Token token = consume();
    result = makeExpr(parser_detail::span_of(token), BoolLiteral{true});
    break;
  }
  case TokenType::False: {
    Token token = consume();
    result = makeExpr(parser_detail::span_of(token), BoolLiteral{false});
    break;
  }
  case TokenType::StringLit: {
    Token token = consume();
    result = makeExpr(parser_detail::span_of(token),
                      StringLiteral{parser_detail::expect_string(token)});
    break;
  }
  case TokenType::Ident:
  case TokenType::Config:
  case TokenType::Int:
  case TokenType::Float:
  case TokenType::Bool:
  case TokenType::Layer:
  case TokenType::Tensor:
  case TokenType::Fn: {
    const Token token = *peek(0);
    if (peekKind(1) == TokenType::OpenParen) {
      std::string name = consumeIdent("Expected callee");
      expect(TokenType::OpenParen, "Expected '('");
      std::vector<CallArgument> args;
      if (peekKind(0) != TokenType::CloseParen) {
        while (true) {
          std::optional<std::string> arg_name;
          if (peekKind(1) == TokenType::Colon && peekKind(0).has_value() &&
              parser_detail::is_ident_like(*peekKind(0))) {
            arg_name = consumeIdent("Expected named argument");
            expect(TokenType::Colon, "Expected ':' after named argument");
          }
          args.push_back(
              CallArgument{std::move(arg_name), parseConditionalExpression()});
          if (peekKind(0) == TokenType::Comma) {
            consume();
          } else {
            break;
          }
        }
      }
      expect(TokenType::CloseParen,
             "Expected ')' after function call arguments");
      result = makeExpr(parser_detail::span_of(token),
                        CallExpr{std::move(name), std::move(args)});
    } else {
      std::string name = consumeIdent("Expected identifier");
      result = makeExpr(parser_detail::span_of(token),
                        IdentifierExpr{std::move(name)});
    }
    break;
  }
  case TokenType::OpenParen: {
    consume();
    result = parseExpression();
    expect(TokenType::CloseParen, "Expected ')'");
    break;
  }
  case TokenType::OpenBracket:
    result = parseListExpression();
    break;
  default:
    failHere("Expected expression");
  }

  while (peekKind(0) == TokenType::OpenBracket) {
    if (!std::holds_alternative<CallExpr>(result->kind)) {
      failToken("Repeat suffix '[n]' must follow a call expression", *peek(0));
    }
    Token bracket = consume();
    auto repeat_count = parseConditionalExpression();
    expect(TokenType::CloseBracket, "Expected ']' after repetition count");
    result = makeExpr(parser_detail::span_of(bracket),
                      RepeatExpr{std::move(result), std::move(repeat_count)});
  }

  return result;
}

ExprPtr Parser::parseListExpression() {
  Token start = expect(TokenType::OpenBracket, "Expected '['");
  std::vector<ExprPtr> elements;
  if (peekKind(0) != TokenType::CloseBracket) {
    while (true) {
      elements.push_back(parseConditionalExpression());
      if (peekKind(0) == TokenType::Comma) {
        consume();
        if (peekKind(0) == TokenType::CloseBracket) {
          break;
        }
      } else {
        break;
      }
    }
  }
  expect(TokenType::CloseBracket, "Expected ']' after list literal");
  return makeExpr(parser_detail::span_of(start), ListExpr{std::move(elements)});
}

Type Parser::parseType() {
  DepthGuard depth_guard(recursionDepth_, *this);
  const Token *token = peek(0);
  if (token == nullptr) {
    failHere("Expected type");
  }

  switch (token->kind) {
  case TokenType::Int:
    failToken("Use an explicit integer width such as int16, int32, or int64",
              *token);
  case TokenType::Bool:
    consume();
    return Type::boolType();
  case TokenType::Float:
    failToken(
        "Use an explicit float width such as float16, float32, or float64",
        *token);
  case TokenType::Str:
    consume();
    return Type::strType();
  case TokenType::Callable:
    consume();
    return Type::callable(std::nullopt);
  case TokenType::Ident: {
    std::string name = parser_detail::expect_string(*token);
    consume();
    if (name == "int16") {
      return Type::int16();
    }
    if (name == "int32") {
      return Type::int32();
    }
    if (name == "int64") {
      return Type::int64();
    }
    if (name == "float16") {
      return Type::float16();
    }
    if (name == "float32") {
      return Type::float32();
    }
    if (name == "float64") {
      return Type::float64();
    }
    if (name == "None") {
      return Type::noneType();
    }
    return Type::structType(std::move(name));
  }
  case TokenType::Tensor: {
    consume();
    if (peekKind(0) != TokenType::OpenBracket) {
      return Type::tensor(std::nullopt, std::nullopt, std::nullopt);
    }
    consume();
    std::string first =
        parseTypeTokenSequence({TokenType::Comma, TokenType::CloseBracket});
    std::optional<std::string> dtype;
    std::optional<std::string> shape_expr;
    if (peekKind(0) == TokenType::Comma) {
      if (!first.empty()) {
        dtype = first;
      }
      consume();
      shape_expr = parseTypeTokenSequence({TokenType::CloseBracket});
    } else if (!first.empty()) {
      dtype = first;
    }
    expect(TokenType::CloseBracket,
           "Expected ']' after tensor type annotation");
    return Type::tensor(dtype, shape_expr,
                        shape_expr ? derive_rank_from_shape_expr(*shape_expr)
                                   : std::nullopt);
  }
  case TokenType::List:
    consume();
    return parseListTypeAfterOpen("Expected '[' after list type");
  case TokenType::Tuple:
    consume();
    return parseTupleTypeAfterOpen(
        TokenType::OpenBracket, TokenType::CloseBracket,
        "Expected '[' after tuple type", "Expected ']' after tuple type");
  case TokenType::OpenParen:
    return parseTupleTypeAfterOpen(TokenType::OpenParen, TokenType::CloseParen,
                                   "Expected '(' before tuple type",
                                   "Expected ')' after tuple type");
  case TokenType::OpenBracket:
    return parseListTypeAfterOpen("Expected '[' before list type");
  default:
    failToken("Expected type", *token);
  }
}

Type Parser::parseListTypeAfterOpen(const std::string &open_error) {
  expect(TokenType::OpenBracket, open_error);
  Type element_type = parseType();
  if (peekKind(0) == TokenType::Comma) {
    failHere("List types take exactly one element type");
  }
  expect(TokenType::CloseBracket, "Expected ']' after list element type");
  std::vector<Type> elements;
  elements.push_back(std::move(element_type));
  return Type::list(std::move(elements));
}

Type Parser::parseTupleTypeAfterOpen(TokenType open, TokenType close,
                                     const std::string &open_error,
                                     const std::string &close_error) {
  expect(open, open_error);
  std::vector<Type> elements = parseTypeList(close);
  expect(close, close_error);
  return Type::tuple(std::move(elements));
}

std::vector<Type> Parser::parseTypeList(TokenType terminator) {
  if (peekKind(0) == terminator) {
    failHere("Expected at least one type");
  }
  std::vector<Type> elements;
  elements.push_back(parseType());
  while (peekKind(0) == TokenType::Comma) {
    consume();
    if (peekKind(0) == terminator) {
      break;
    }
    elements.push_back(parseType());
  }
  return elements;
}

std::string
Parser::parseTypeTokenSequence(const std::vector<TokenType> &terminators) {
  std::string result;
  int bracket_depth = 0;
  while (const Token *token = peek(0)) {
    if (bracket_depth == 0 &&
        parser_detail::contains_token(terminators, token->kind)) {
      break;
    }
    Token consumed = consume();
    switch (consumed.kind) {
    case TokenType::Ident:
    case TokenType::StringLit:
      result += parser_detail::expect_string(consumed);
      break;
    case TokenType::IntLit:
      result += std::to_string(parser_detail::expect_int(consumed));
      break;
    case TokenType::FloatLit: {
      std::ostringstream out;
      out << parser_detail::expect_float(consumed);
      result += out.str();
      break;
    }
    case TokenType::Int:
      result += "int";
      break;
    case TokenType::Float:
      result += "float";
      break;
    case TokenType::Bool:
      result += "bool";
      break;
    case TokenType::Tensor:
      result += "tensor";
      break;
    case TokenType::Colon:
      result += ':';
      break;
    case TokenType::Comma:
      result += ", ";
      break;
    case TokenType::Dot:
      result += '.';
      break;
    case TokenType::Plus:
      result += '+';
      break;
    case TokenType::Minus:
      result += '-';
      break;
    case TokenType::Star:
      result += '*';
      break;
    case TokenType::Slash:
      result += '/';
      break;
    case TokenType::DoubleSlash:
      result += "//";
      break;
    case TokenType::OpenBracket:
      result += '[';
      bracket_depth += 1;
      break;
    case TokenType::CloseBracket:
      result += ']';
      bracket_depth -= 1;
      break;
    default:
      failToken("Unsupported token in tensor type annotation", consumed);
    }
  }
  return result;
}
