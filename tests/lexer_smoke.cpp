#include "lexer.h"

#include <cmath>
#include <iostream>
#include <string>
#include <variant>
#include <vector>

namespace {

bool check_lex_ok(const std::string &name, const std::string &source,
                  const std::vector<TokenType> &expected_kinds) {
  TokenizeResult result = tokenizeWithDiagnostic(source);
  if (const auto *diag = std::get_if<Diagnostic>(&result)) {
    std::cerr << name << ": unexpected lexer diagnostic: " << diag->toString()
              << '\n';
    return false;
  }
  const auto &tokens = std::get<std::vector<Token>>(result);
  if (tokens.size() != expected_kinds.size()) {
    std::cerr << name << ": expected " << expected_kinds.size()
              << " tokens, got " << tokens.size() << '\n';
    return false;
  }
  for (std::size_t i = 0; i < expected_kinds.size(); ++i) {
    if (tokens[i].kind != expected_kinds[i]) {
      std::cerr << name << ": mismatch at index " << i << ", expected "
                << tokenTypeName(expected_kinds[i]) << ", got "
                << tokenTypeName(tokens[i].kind) << '\n';
      return false;
    }
  }
  return true;
}

bool check_lex_fails(const std::string &name, const std::string &source,
                     const std::string &expected_substr) {
  TokenizeResult result = tokenizeWithDiagnostic(source);
  if (const auto *tokens = std::get_if<std::vector<Token>>(&result)) {
    std::cerr << name << ": expected error, got " << tokens->size()
              << " tokens\n";
    return false;
  }
  const std::string msg = std::get<Diagnostic>(result).toString();
  if (msg.find(expected_substr) == std::string::npos) {
    std::cerr << name << ": expected '" << expected_substr << "', got '" << msg
              << "'\n";
    return false;
  }
  return true;
}

bool keywords_and_identifiers() {
  return check_lex_ok(
      "keywords-and-ident",
      "return int float str bool tensor tuple list true false callable layer "
      "fn config struct enum if elif else loop to break int32 None",
      {
          TokenType::Return,     TokenType::Int,        TokenType::Float,
          TokenType::Str,        TokenType::Bool,       TokenType::Tensor,
          TokenType::Tuple,      TokenType::List,       TokenType::True,
          TokenType::False,      TokenType::Callable,   TokenType::Layer,
          TokenType::Fn,         TokenType::Config,     TokenType::Struct,
          TokenType::Enum,       TokenType::If,         TokenType::Elif,
          TokenType::Else,       TokenType::Loop,       TokenType::To,
          TokenType::Break,      TokenType::Ident,      TokenType::Ident,
          TokenType::Eof,
      });
}

bool operators_and_punctuation() {
  return check_lex_ok(
      "operators-and-punct",
      "+ - * / // == != < > <= >= & && | || ! = ; : , . .. -> *= ( ) [ ]",
      {
          TokenType::Plus,        TokenType::Minus,        TokenType::Star,
          TokenType::Slash,       TokenType::DoubleSlash,  TokenType::EqEq,
          TokenType::Neq,         TokenType::Lt,           TokenType::Gt,
          TokenType::LtEq,        TokenType::GtEq,         TokenType::Amp,
          TokenType::AmpAmp,      TokenType::Pipe,         TokenType::PipePipe,
          TokenType::Bang,        TokenType::Eq,           TokenType::Semi,
          TokenType::Colon,       TokenType::Comma,        TokenType::Dot,
          TokenType::DotDot,      TokenType::Arrow,        TokenType::StarEq,
          TokenType::OpenParen,   TokenType::CloseParen,   TokenType::OpenBracket,
          TokenType::CloseBracket, TokenType::Eof,
      });
}

bool string_escapes_and_numbers() {
  TokenizeResult result = tokenizeWithDiagnostic(
      "\"a\\nb\\tc\\rd\\\\e\\\"f\" 42 3.5 1e-4 2.5E+2");
  if (const auto *diag = std::get_if<Diagnostic>(&result)) {
    std::cerr << "string-escapes-numbers: failed: " << diag->toString() << '\n';
    return false;
  }
  const auto &tokens = std::get<std::vector<Token>>(result);
  if (tokens.size() != 6) {
    std::cerr << "string-escapes-numbers: unexpected count\n";
    return false;
  }
  const std::string expected_str = "a\nb\tc\rd\\e\"f";
  if (tokens[0].kind != TokenType::StringLit ||
      std::get<std::string>(tokens[0].value) != expected_str) {
    std::cerr << "string-escapes-numbers: escape decoding mismatch\n";
    return false;
  }
  if (tokens[1].kind != TokenType::IntLit ||
      std::get<std::int64_t>(tokens[1].value) != 42) {
    std::cerr << "string-escapes-numbers: int mismatch\n";
    return false;
  }
  if (tokens[2].kind != TokenType::FloatLit ||
      std::abs(std::get<double>(tokens[2].value) - 3.5) > 1e-12 ||
      tokens[3].kind != TokenType::FloatLit ||
      std::abs(std::get<double>(tokens[3].value) - 1e-4) > 1e-12 ||
      tokens[4].kind != TokenType::FloatLit ||
      std::abs(std::get<double>(tokens[4].value) - 250.0) > 1e-12) {
    std::cerr << "string-escapes-numbers: float mismatch\n";
    return false;
  }
  return true;
}

bool indentation_tabs_and_continuations() {
  // Nested indent with spaces and tab expansion, comment lines, trailing dedents
  const std::string nested =
      "if true:\n"
      "\tx = 1\n"
      "        # comment only line\n"
      "\tif false:\n"
      "\t\ty = 2\n"
      "z = 3\n";
  if (!check_lex_ok("nested-tabs-dedents", nested,
                    {
                        TokenType::If, TokenType::True, TokenType::Colon,
                        TokenType::Newline, TokenType::Indent, TokenType::Ident,
                        TokenType::Eq, TokenType::IntLit, TokenType::Newline,
                        TokenType::Newline, TokenType::If, TokenType::False,
                        TokenType::Colon, TokenType::Newline, TokenType::Indent,
                        TokenType::Ident, TokenType::Eq, TokenType::IntLit,
                        TokenType::Newline, TokenType::Dedent,
                        TokenType::Dedent, TokenType::Ident, TokenType::Eq,
                        TokenType::IntLit, TokenType::Newline, TokenType::Eof,
                    })) {
    return false;
  }

  // Multi-line arrow pipeline & parentheses suppress NEWLINE/INDENT
  const std::string cont =
      "y = (x\n"
      "  + 1)\n"
      "z = y -> relu()\n"
      "      -> scale(0.5)\n";
  return check_lex_ok(
      "parens-and-arrow-continuation", cont,
      {
          TokenType::Ident, TokenType::Eq, TokenType::OpenParen,
          TokenType::Ident, TokenType::Plus, TokenType::IntLit,
          TokenType::CloseParen, TokenType::Newline, TokenType::Ident,
          TokenType::Eq, TokenType::Ident, TokenType::Arrow, TokenType::Ident,
          TokenType::OpenParen, TokenType::CloseParen, TokenType::Arrow,
          TokenType::Ident, TokenType::OpenParen, TokenType::FloatLit,
          TokenType::CloseParen, TokenType::Newline, TokenType::Eof,
      });
}

bool lexer_errors() {
  return check_lex_fails("unterminated-str-newline", "x = \"abc\n",
                         "Unterminated string literal") &&
         check_lex_fails("unterminated-str-eof", "x = \"abc",
                         "Unterminated string literal") &&
         check_lex_fails("unterminated-escape", "x = \"abc\\",
                         "Unterminated escape sequence") &&
         check_lex_fails("bad-indentation", "if true:\n    x = 1\n  y = 2\n",
                         "Indentation error") &&
         check_lex_fails("unknown-char", "x = @\n",
                         "Unknown character '@'");
}

} // namespace

int main() {
  const std::vector<bool> checks = {
      keywords_and_identifiers(),
      operators_and_punctuation(),
      string_escapes_and_numbers(),
      indentation_tabs_and_continuations(),
      lexer_errors(),
  };
  for (bool ok : checks) {
    if (!ok) {
      return 1;
    }
  }
  return 0;
}
