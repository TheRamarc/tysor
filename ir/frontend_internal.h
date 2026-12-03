#pragma once

#include "frontend_ir.h"

#include <cstdint>
#include <variant>

namespace frontend_detail {

bool same_span(const SourceSpan& lhs, const SourceSpan& rhs);
bool owner_matches(const std::optional<std::string>& lhs, const std::optional<std::string>& rhs);
bool is_none(const FeValue& value);
std::variant<double, Diagnostic> as_double(const FeValue& value, const SourceSpan& span);
std::variant<std::int64_t, Diagnostic> as_int(const FeValue& value, const SourceSpan& span);
std::variant<bool, Diagnostic> as_bool(const FeValue& value, const SourceSpan& span);

} // namespace frontend_detail
