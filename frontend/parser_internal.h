#pragma once

#include "parser.h"

#include <cstdint>
#include <string>
#include <vector>

namespace parser_detail {

inline SourceSpan span_of(const Token &token) {
  return SourceSpan{token.line, token.column};
}

bool is_ident_like(TokenType kind);
std::string expect_string(const Token &token);
std::int64_t expect_int(const Token &token);
double expect_float(const Token &token);
bool contains_token(const std::vector<TokenType> &values, TokenType kind);
int count_stage_sites(const Expr &expr);

} // namespace parser_detail
