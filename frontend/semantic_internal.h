#pragma once

#include "semantic_analyzer.h"

#include <cstddef>
#include <optional>
#include <set>
#include <string>
#include <vector>

namespace semantic_detail {

inline bool isCallable(const Type &type) { return type.base == TypeBase::Callable; }

inline Type tensor_any() {
  return Type::tensor(std::nullopt, std::nullopt, std::nullopt);
}

Type infer_call_result_type(const std::string &callee,
                            const Type &declared_type,
                            const std::vector<Type> &argTypes);
Type merge_scalar_float_types(const Type &lhs, const Type &rhs);
Type merge_scalar_int_types(const Type &lhs, const Type &rhs);
int count_stage_sites(const Expr &expr);
std::optional<std::size_t> tuple_arity(const Expr &expr);
void collect_stmt_symbols(const Stmt &stmt, std::set<std::string> &symbols);
bool is_train_config_field(const std::string &name);
bool is_train_config(const Config &config);

} // namespace semantic_detail
