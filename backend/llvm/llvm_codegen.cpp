#include "llvm_codegen.h"

#include "ops.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <optional>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#if defined(__APPLE__)
#include <mach-o/dyld.h>
#endif

#if defined(__unix__) || defined(__APPLE__)
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace {

std::string sanitize_ident(const std::string& raw) {
  std::string out;
  out.reserve(raw.size() + 4);
  for (unsigned char ch : raw) {
    if (std::isalnum(ch) || ch == '_' || ch == '.') {
      out.push_back(static_cast<char>(ch));
    } else {
      out.push_back('_');
    }
  }
  if (out.empty()) {
    return "_";
  }
  return out;
}

std::string format_double_ll(double v) {
  if (std::isnan(v) || std::isinf(v)) {
    std::uint64_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    std::ostringstream oss;
    oss << "0x" << std::hex << std::uppercase << std::setw(16)
        << std::setfill('0') << bits;
    return oss.str();
  }
  std::ostringstream oss;
  oss << std::setprecision(17) << std::scientific << v;
  return oss.str();
}

std::string format_float_ll(float v) {
  return format_double_ll(static_cast<double>(v));
}

std::string escape_ll_bytes(const std::string& s, bool null_terminate) {
  std::ostringstream oss;
  oss << "c\"";
  for (unsigned char ch : s) {
    if (ch >= 32 && ch <= 126 && ch != '"' && ch != '\\') {
      oss << static_cast<char>(ch);
    } else {
      const char hex[] = "0123456789ABCDEF";
      oss << '\\' << hex[(ch >> 4) & 0xF] << hex[ch & 0xF];
    }
  }
  if (null_terminate) {
    oss << "\\00";
  }
  oss << "\"";
  return oss.str();
}

struct EnumMeta {
  std::string name;
  std::vector<std::string> variants;
  std::unordered_map<std::string, std::int64_t> ordinals;
};

struct StructMeta {
  const MirStructDecl* decl = nullptr;
  std::string ll_name;
  std::unordered_map<std::string, std::size_t> field_indices;
};

struct CallableMeta {
  std::string name;
  MirType return_type;
  std::vector<std::pair<std::string, MirType>> params;
  const std::vector<MirStmt>* body = nullptr;
};

struct ValueRef {
  std::string reg;
  std::string ll_ty;
  MirType mir_ty;
};

struct SlotRef {
  std::string ptr_reg;
  std::string ll_ty;
  MirType mir_ty;
  bool is_global = false;
};

struct FlattenedTensorLiteral {
  std::vector<std::int64_t> dims;
  std::vector<MirExprPtr> leaves;
};

std::optional<double> eval_static_number(MirExprPtr expr) {
  if (expr == nullptr) {
    return std::nullopt;
  }
  if (const auto* c = std::get_if<MirConstantExpr>(&expr->kind)) {
    if (const auto* iv = std::get_if<std::int64_t>(&c->value.value)) {
      return static_cast<double>(*iv);
    }
    if (const auto* dv = std::get_if<double>(&c->value.value)) {
      return *dv;
    }
  }
  if (const auto* b = std::get_if<MirBinaryExpr>(&expr->kind)) {
    auto lhs = eval_static_number(b->lhs);
    auto rhs = eval_static_number(b->rhs);
    if (lhs && rhs) {
      switch (b->op) {
      case MirBinaryOp::Add:
        return *lhs + *rhs;
      case MirBinaryOp::Sub:
        return *lhs - *rhs;
      case MirBinaryOp::Mul:
        return *lhs * *rhs;
      case MirBinaryOp::Div:
        if (*rhs != 0.0) {
          return *lhs / *rhs;
        }
        break;
      default:
        break;
      }
    }
  }
  return std::nullopt;
}

std::optional<std::vector<std::int64_t>> parse_shape_expr(const std::string& raw) {
  std::vector<std::int64_t> dims;
  std::size_t i = 0;
  while (i < raw.size()) {
    while (i < raw.size() && !std::isdigit(static_cast<unsigned char>(raw[i]))) {
      ++i;
    }
    if (i >= raw.size()) {
      break;
    }
    std::size_t start = i;
    while (i < raw.size() && std::isdigit(static_cast<unsigned char>(raw[i]))) {
      ++i;
    }
    try {
      dims.push_back(std::stoll(raw.substr(start, i - start)));
    } catch (...) {
      return std::nullopt;
    }
  }
  if (dims.empty()) {
    return std::nullopt;
  }
  return dims;
}

std::optional<std::string> flatten_tensor_literal(MirExprPtr expr,
                                                  FlattenedTensorLiteral& out) {
  if (expr == nullptr) {
    return "tensor() expects a list literal argument";
  }
  const auto* list = std::get_if<MirListExpr>(&expr->kind);
  if (list == nullptr) {
    return "tensor() expects a list literal argument";
  }
  if (list->elements.empty()) {
    return "tensor() cannot be constructed from an empty list";
  }
  const bool first_is_list =
      list->elements.front() != nullptr &&
      std::holds_alternative<MirListExpr>(list->elements.front()->kind);
  out.dims.push_back(static_cast<std::int64_t>(list->elements.size()));
  if (!first_is_list) {
    for (MirExprPtr elem : list->elements) {
      if (elem == nullptr || std::holds_alternative<MirListExpr>(elem->kind)) {
        return "tensor() nested lists must have uniform depth";
      }
      out.leaves.push_back(elem);
    }
    return std::nullopt;
  }

  std::optional<std::vector<std::int64_t>> expected_sub_dims;
  for (MirExprPtr elem : list->elements) {
    if (elem == nullptr || !std::holds_alternative<MirListExpr>(elem->kind)) {
      return "tensor() nested lists must have uniform depth";
    }
    FlattenedTensorLiteral sub;
    if (auto err = flatten_tensor_literal(elem, sub)) {
      return err;
    }
    if (!expected_sub_dims) {
      expected_sub_dims = sub.dims;
    } else if (*expected_sub_dims != sub.dims) {
      return "tensor() nested lists must have rectangular shape";
    }
    out.leaves.insert(out.leaves.end(), sub.leaves.begin(), sub.leaves.end());
  }
  if (expected_sub_dims) {
    out.dims.insert(out.dims.end(), expected_sub_dims->begin(),
                    expected_sub_dims->end());
  }
  return std::nullopt;
}

class LlvmCodeGenerator {
public:
  explicit LlvmCodeGenerator(const MirModule& module) : module_(module) {}

  std::variant<std::string, Diagnostic>
  generate(const std::string& entry_name,
           const std::map<std::string, std::vector<std::int64_t>>& tensor_shapes) {
    collect_metadata();
    if (error_) {
      return *error_;
    }

    const CallableMeta* entry_fn = find_callable(entry_name);
    if (entry_fn == nullptr) {
      return Diagnostic::error(DiagnosticCode::BackendError,
                               "Unknown entry function for LLVM codegen: " +
                                   entry_name);
    }

    emit_declarations();
    emit_struct_types();
    emit_enum_tables();

    // Emit global slots & initializer.
    if (!module_.globals.empty()) {
      emit_globals_init();
      if (error_) {
        return *error_;
      }
    }

    // Emit all user functions & layers.
    for (const auto& fn : callables_order_) {
      emit_function(*fn);
      if (error_) {
        return *error_;
      }
    }

    // Emit C main harness.
    emit_main(*entry_fn, tensor_shapes);
    if (error_) {
      return *error_;
    }

    // Emit struct helpers requested by functions, globals, or main.
    emit_struct_eq_helpers();
    emit_struct_print_helpers();
    emit_struct_arc_helpers();

    std::ostringstream full;
#if defined(__APPLE__)
    full << "; ModuleID = 'tysor_module'\n";
#if defined(__aarch64__) || defined(__arm64__)
    full << "target triple = \"arm64-apple-macosx\"\n\n";
#endif
#endif
    full << decls_.str() << '\n';
    full << type_defs_.str() << '\n';
    full << globals_.str() << '\n';
    full << str_consts_.str() << '\n';
    full << funcs_.str() << '\n';
    return full.str();
  }

private:
  const MirModule& module_;
  std::optional<Diagnostic> error_;

  std::unordered_map<std::string, EnumMeta> enums_;
  std::unordered_map<std::string, StructMeta> structs_;
  std::vector<const StructMeta*> structs_order_;
  std::unordered_set<std::string> struct_eq_needed_;
  std::unordered_set<std::string> struct_print_needed_;
  std::unordered_set<std::string> struct_arc_needed_;
  std::unordered_set<std::string> struct_box_dtor_needed_;
  std::unordered_map<std::string, bool> struct_has_handles_cache_;

  std::unordered_map<std::string, CallableMeta> callables_;
  std::vector<const CallableMeta*> callables_order_;

  std::map<std::string, SlotRef> global_slots_;

  std::ostringstream decls_;
  std::ostringstream type_defs_;
  std::ostringstream globals_;
  std::ostringstream str_consts_;
  std::ostringstream funcs_;

  std::unordered_map<std::string, std::pair<std::string, std::size_t>>
      cstr_pool_;
  std::unordered_map<std::string, std::string> enum_table_globals_;
  std::size_t const_counter_ = 0;

  // Per-function emission state.
  std::ostringstream fn_allocas_;
  std::ostringstream fn_body_;
  std::size_t tmp_counter_ = 0;
  std::size_t label_counter_ = 0;
  std::size_t var_counter_ = 0;
  std::string current_bb_;
  bool terminated_ = false;
  MirType current_ret_type_ = MirType::none();
  std::vector<std::map<std::string, SlotRef>> scopes_;
  std::vector<std::pair<std::string, std::size_t>> break_targets_;

  Diagnostic fail(const std::string& msg) {
    Diagnostic d = Diagnostic::error(DiagnosticCode::BackendError, msg);
    if (!error_) {
      error_ = d;
    }
    return d;
  }

  std::string fresh_tmp(const std::string& prefix = "t") {
    return "%" + prefix + "." + std::to_string(tmp_counter_++);
  }

  std::string fresh_label(const std::string& prefix) {
    return prefix + "." + std::to_string(label_counter_++);
  }

  void begin_block(const std::string& label) {
    fn_body_ << label << ":\n";
    current_bb_ = label;
    terminated_ = false;
  }

  std::string intern_cstr(const std::string& text) {
    auto it = cstr_pool_.find(text);
    if (it != cstr_pool_.end()) {
      return it->second.first;
    }
    std::string sym = "@.cstr." + std::to_string(const_counter_++);
    const std::size_t arr_len = text.size() + 1;
    str_consts_ << sym << " = private unnamed_addr constant [" << arr_len
                << " x i8] " << escape_ll_bytes(text, true) << ", align 1\n";
    cstr_pool_[text] = {sym, arr_len};
    return sym;
  }

  std::string ll_val_type(const MirType& t) {
    switch (t.kind) {
    case MirTypeKind::Int:
    case MirTypeKind::Enum:
      return "i64";
    case MirTypeKind::Float:
      return "double";
    case MirTypeKind::Bool:
      return "i1";
    case MirTypeKind::Str:
    case MirTypeKind::Tensor:
    case MirTypeKind::List:
    case MirTypeKind::Callable:
      return "ptr";
    case MirTypeKind::Struct: {
      if (t.structName) {
        auto it = structs_.find(*t.structName);
        if (it != structs_.end()) {
          return it->second.ll_name;
        }
      }
      fail("Unknown struct type in LLVM codegen");
      return "i64";
    }
    case MirTypeKind::Tuple: {
      if (t.elements.empty()) {
        return "{ i8 }";
      }
      std::string out = "{ ";
      for (std::size_t i = 0; i < t.elements.size(); ++i) {
        if (i > 0) {
          out += ", ";
        }
        out += ll_val_type(t.elements[i]);
      }
      out += " }";
      return out;
    }
    case MirTypeKind::None:
    case MirTypeKind::Unknown:
      return "i64";
    }
    return "i64";
  }

  std::string ll_ret_type(const MirType& t) {
    if (t.kind == MirTypeKind::None || t.kind == MirTypeKind::Unknown) {
      return "void";
    }
    return ll_val_type(t);
  }

  std::string zero_init_literal(const MirType& t) {
    switch (t.kind) {
    case MirTypeKind::Int:
    case MirTypeKind::Enum:
    case MirTypeKind::None:
    case MirTypeKind::Unknown:
      return "0";
    case MirTypeKind::Float:
      return "0.0";
    case MirTypeKind::Bool:
      return "false";
    case MirTypeKind::Str:
    case MirTypeKind::Tensor:
    case MirTypeKind::List:
    case MirTypeKind::Callable:
      return "null";
    case MirTypeKind::Struct:
    case MirTypeKind::Tuple:
      return "zeroinitializer";
    }
    return "0";
  }

  void collect_metadata() {
    for (const auto& e : module_.enums) {
      EnumMeta em;
      em.name = e.name;
      em.variants = e.variants;
      for (std::size_t i = 0; i < e.variants.size(); ++i) {
        em.ordinals[e.variants[i]] = static_cast<std::int64_t>(i);
      }
      enums_[e.name] = std::move(em);
    }

    for (const auto& s : module_.structs) {
      StructMeta sm;
      sm.decl = &s;
      sm.ll_name = "%struct." + sanitize_ident(s.name);
      for (std::size_t i = 0; i < s.fields.size(); ++i) {
        sm.field_indices[s.fields[i].name] = i;
      }
      structs_[s.name] = std::move(sm);
    }

    // Topological sort of structs so nested struct fields are declared first.
    std::unordered_set<std::string> visited;
    std::unordered_set<std::string> visiting;
    auto visit_struct = [&](auto& self, const std::string& name) -> void {
      if (visited.count(name)) {
        return;
      }
      if (visiting.count(name)) {
        fail("Recursive struct value definition not supported: " + name);
        return;
      }
      auto it = structs_.find(name);
      if (it == structs_.end()) {
        return;
      }
      visiting.insert(name);
      for (const auto& field : it->second.decl->fields) {
        if (field.type.kind == MirTypeKind::Struct && field.type.structName) {
          self(self, *field.type.structName);
        }
      }
      visiting.erase(name);
      visited.insert(name);
      structs_order_.push_back(&it->second);
    };
    for (const auto& s : module_.structs) {
      visit_struct(visit_struct, s.name);
    }

    for (const auto& fn : module_.functions) {
      CallableMeta cm;
      cm.name = fn.name;
      cm.return_type = fn.returnType;
      cm.params = fn.params;
      cm.body = &fn.body;
      auto [it, inserted] = callables_.emplace(fn.name, std::move(cm));
      if (inserted) {
        callables_order_.push_back(&it->second);
      }
    }
    for (const auto& layer : module_.layers) {
      CallableMeta cm;
      cm.name = layer.name;
      cm.return_type = layer.returnType;
      cm.params = layer.params;
      cm.body = &layer.body;
      auto [it, inserted] = callables_.emplace(layer.name, std::move(cm));
      if (inserted) {
        callables_order_.push_back(&it->second);
      }
    }
  }

  const CallableMeta* find_callable(const std::string& name) const {
    auto it = callables_.find(name);
    if (it != callables_.end()) {
      return &it->second;
    }
    return nullptr;
  }

  void emit_declarations() {
    decls_ << "declare double @floor(double)\n";
    decls_ << "declare void @tysor_rt_init()\n";
    decls_ << "declare void @tysor_rt_shutdown()\n";
    decls_ << "declare void @tysor_rt_fail(ptr)\n";
    decls_ << "declare void @tysor_rt_retain(ptr)\n";
    decls_ << "declare void @tysor_rt_release(ptr)\n";
    decls_ << "declare void @tysor_rt_handle_retain_elem(i64)\n";
    decls_ << "declare void @tysor_rt_handle_release_elem(i64)\n";
    decls_ << "declare ptr @tysor_rt_box_alloc(i64, ptr)\n";
    decls_ << "declare void @tysor_rt_box_retain_elem(i64)\n";
    decls_ << "declare void @tysor_rt_box_release_elem(i64)\n\n";

    decls_ << "declare void @tysor_rt_print_space()\n";
    decls_ << "declare void @tysor_rt_print_nl()\n";
    decls_ << "declare void @tysor_rt_print_i64(i64)\n";
    decls_ << "declare void @tysor_rt_print_f64(double)\n";
    decls_ << "declare void @tysor_rt_print_bool(i8)\n";
    decls_ << "declare void @tysor_rt_print_str(ptr)\n";
    decls_ << "declare void @tysor_rt_print_cstr(ptr)\n";
    decls_ << "declare void @tysor_rt_print_tensor(ptr)\n";
    decls_ << "declare void @tysor_rt_print_none()\n\n";

    decls_ << "declare void @tysor_rt_print_result_i64(i64)\n";
    decls_ << "declare void @tysor_rt_print_result_f64(double)\n";
    decls_ << "declare void @tysor_rt_print_result_bool(i8)\n";
    decls_ << "declare void @tysor_rt_print_result_str(ptr)\n";
    decls_ << "declare void @tysor_rt_print_result_enum(ptr, ptr)\n";
    decls_ << "declare void @tysor_rt_print_result_tensor(ptr)\n\n";

    decls_ << "declare ptr @tysor_rt_str_lit(ptr, i64)\n";
    decls_ << "declare i64 @tysor_rt_str_len(ptr)\n";
    decls_ << "declare ptr @tysor_rt_str_char_at(ptr, i64)\n";
    decls_ << "declare ptr @tysor_rt_str_substr(ptr, i64, i64)\n";
    decls_ << "declare ptr @tysor_rt_str_concat(ptr, ptr)\n";
    decls_ << "declare i8 @tysor_rt_str_eq(ptr, ptr)\n";
    decls_ << "declare i32 @tysor_rt_str_cmp(ptr, ptr)\n";
    decls_ << "declare ptr @tysor_rt_int_to_str(i64)\n\n";

    decls_ << "declare ptr @tysor_rt_list_new(ptr, i64)\n";
    decls_ << "declare ptr @tysor_rt_list_new_typed(ptr, i64, ptr, ptr)\n";
    decls_ << "declare ptr @tysor_rt_list_clone(ptr)\n";
    decls_ << "declare i64 @tysor_rt_list_len(ptr)\n";
    decls_ << "declare i64 @tysor_rt_list_get(ptr, i64)\n";
    decls_ << "declare ptr @tysor_rt_list_append(ptr, i64, i8)\n";
    decls_ << "declare ptr @tysor_rt_list_pop(ptr, i8)\n";
    decls_ << "declare i8 @tysor_rt_list_eq(ptr, ptr)\n\n";

    decls_ << "declare ptr @tysor_rt_tensor_from_data(i64, ptr, ptr, i64, ptr)\n";
    decls_ << "declare ptr @tysor_rt_tensor_zeros(i64, ptr, ptr)\n";
    decls_ << "declare ptr @tysor_rt_tensor_ones(i64, ptr, ptr)\n";
    decls_ << "declare ptr @tysor_rt_tensor_randn(i64, ptr, ptr)\n";
    decls_ << "declare ptr @tysor_rt_tensor_synthetic(i64, ptr, ptr)\n";
    decls_ << "declare i8 @tysor_rt_tensor_eq(ptr, ptr)\n";
    decls_ << "declare ptr @tysor_rt_tensor_binary(i32, ptr, ptr)\n";
    decls_ << "declare ptr @tysor_rt_tensor_scalar(i32, ptr, double)\n";
    decls_ << "declare ptr @tysor_rt_scalar_tensor(i32, double, ptr)\n";
    decls_ << "declare ptr @tysor_rt_tensor_unary_op(ptr, ptr)\n";
    decls_ << "declare ptr @tysor_rt_tensor_matmul(ptr, ptr)\n";
    decls_ << "declare ptr @tysor_rt_tensor_matmul_relu(ptr, ptr)\n";
    decls_ << "declare ptr @tysor_rt_tensor_scale(ptr, double)\n";
    decls_ << "declare ptr @tysor_rt_tensor_rms_norm(ptr, i64)\n";
    decls_ << "declare ptr @tysor_rt_tensor_cross_entropy(ptr, ptr)\n";
    decls_ << "declare ptr @tysor_rt_tensor_sum(ptr, i8, i64)\n";
    decls_ << "declare ptr @tysor_rt_tensor_mean(ptr, i8, i64)\n";
    decls_ << "declare ptr @tysor_rt_tensor_reshape(ptr, i64, ptr)\n";
    decls_ << "declare ptr @tysor_rt_tensor_repeat_kv(ptr, i64)\n";
    decls_ << "declare ptr @tysor_rt_tensor_rope(ptr, i64, double)\n\n";

    decls_ << "declare ptr @tysor_rt_make_linear(i8, i64, i64, i8, ptr)\n";
    decls_ << "declare ptr @tysor_rt_make_embedding(i64, i64, ptr)\n";
    decls_ << "declare ptr @tysor_rt_make_activation(ptr, double)\n";
    decls_ << "declare ptr @tysor_rt_apply(ptr, ptr, ptr)\n";
  }

  void emit_struct_types() {
    for (const StructMeta* sm : structs_order_) {
      type_defs_ << sm->ll_name << " = type { ";
      if (sm->decl->fields.empty()) {
        type_defs_ << "i8";
      } else {
        for (std::size_t i = 0; i < sm->decl->fields.size(); ++i) {
          if (i > 0) {
            type_defs_ << ", ";
          }
          type_defs_ << ll_val_type(sm->decl->fields[i].type);
        }
      }
      type_defs_ << " }\n";
    }
  }

  void emit_enum_tables() {
    for (const auto& [name, em] : enums_) {
      if (em.variants.empty()) {
        continue;
      }
      std::vector<std::string> cstrs;
      cstrs.reserve(em.variants.size());
      for (const auto& var : em.variants) {
        cstrs.push_back(intern_cstr(name + "." + var));
      }
      std::string tbl = "@.enum_tbl." + sanitize_ident(name);
      globals_ << tbl << " = private unnamed_addr constant ["
               << em.variants.size() << " x ptr] [ ";
      for (std::size_t i = 0; i < cstrs.size(); ++i) {
        if (i > 0) {
          globals_ << ", ";
        }
        globals_ << "ptr " << cstrs[i];
      }
      globals_ << " ]\n";
      enum_table_globals_[name] = tbl;
    }
  }

  void reset_fn_state(const MirType& ret_ty) {
    fn_allocas_.str("");
    fn_allocas_.clear();
    fn_body_.str("");
    fn_body_.clear();
    tmp_counter_ = 0;
    label_counter_ = 0;
    var_counter_ = 0;
    current_bb_ = "entry";
    terminated_ = false;
    current_ret_type_ = ret_ty;
    scopes_.clear();
    scopes_.push_back({});
    break_targets_.clear();
  }

  SlotRef alloc_local_slot(const std::string& name, const MirType& ty,
                           bool zero_init = true) {
    std::string ll_ty = ll_val_type(ty);
    std::string reg = "%" + sanitize_ident(name) + ".slot." +
                      std::to_string(var_counter_++);
    fn_allocas_ << "  " << reg << " = alloca " << ll_ty << "\n";
    if (zero_init && type_has_handles(ty)) {
      fn_allocas_ << "  store " << ll_ty << " " << zero_init_literal(ty)
                  << ", ptr " << reg << "\n";
    }
    return SlotRef{reg, ll_ty, ty, false};
  }

  bool type_has_handles(const MirType& t) {
    switch (t.kind) {
    case MirTypeKind::Str:
    case MirTypeKind::Tensor:
    case MirTypeKind::List:
    case MirTypeKind::Callable:
      return true;
    case MirTypeKind::Struct: {
      if (!t.structName) {
        return false;
      }
      auto cit = struct_has_handles_cache_.find(*t.structName);
      if (cit != struct_has_handles_cache_.end()) {
        return cit->second;
      }
      struct_has_handles_cache_[*t.structName] = false;
      auto sit = structs_.find(*t.structName);
      bool has = false;
      if (sit != structs_.end()) {
        for (const auto& f : sit->second.decl->fields) {
          if (type_has_handles(f.type)) {
            has = true;
            break;
          }
        }
      }
      struct_has_handles_cache_[*t.structName] = has;
      return has;
    }
    case MirTypeKind::Tuple:
      for (const auto& elem : t.elements) {
        if (type_has_handles(elem)) {
          return true;
        }
      }
      return false;
    default:
      return false;
    }
  }

  void emit_retain_value(const ValueRef& val) {
    if (!type_has_handles(val.mir_ty)) {
      return;
    }
    if (val.mir_ty.kind == MirTypeKind::Str ||
        val.mir_ty.kind == MirTypeKind::Tensor ||
        val.mir_ty.kind == MirTypeKind::List ||
        val.mir_ty.kind == MirTypeKind::Callable) {
      fn_body_ << "  call void @tysor_rt_retain(ptr " << val.reg << ")\n";
      return;
    }
    if (val.mir_ty.kind == MirTypeKind::Struct && val.mir_ty.structName) {
      struct_arc_needed_.insert(*val.mir_ty.structName);
      fn_body_ << "  call void @__tysor_retain_"
               << sanitize_ident(*val.mir_ty.structName) << "(" << val.ll_ty
               << " " << val.reg << ")\n";
      return;
    }
    if (val.mir_ty.kind == MirTypeKind::Tuple) {
      for (std::size_t i = 0; i < val.mir_ty.elements.size(); ++i) {
        if (type_has_handles(val.mir_ty.elements[i])) {
          std::string ev = fresh_tmp("tret");
          std::string ety = ll_val_type(val.mir_ty.elements[i]);
          fn_body_ << "  " << ev << " = extractvalue " << val.ll_ty << " "
                   << val.reg << ", " << i << "\n";
          emit_retain_value(ValueRef{ev, ety, val.mir_ty.elements[i]});
        }
      }
    }
  }

  void emit_release_value(const ValueRef& val) {
    if (!type_has_handles(val.mir_ty)) {
      return;
    }
    if (val.mir_ty.kind == MirTypeKind::Str ||
        val.mir_ty.kind == MirTypeKind::Tensor ||
        val.mir_ty.kind == MirTypeKind::List ||
        val.mir_ty.kind == MirTypeKind::Callable) {
      fn_body_ << "  call void @tysor_rt_release(ptr " << val.reg << ")\n";
      return;
    }
    if (val.mir_ty.kind == MirTypeKind::Struct && val.mir_ty.structName) {
      struct_arc_needed_.insert(*val.mir_ty.structName);
      fn_body_ << "  call void @__tysor_release_"
               << sanitize_ident(*val.mir_ty.structName) << "(" << val.ll_ty
               << " " << val.reg << ")\n";
      return;
    }
    if (val.mir_ty.kind == MirTypeKind::Tuple) {
      for (std::size_t i = 0; i < val.mir_ty.elements.size(); ++i) {
        if (type_has_handles(val.mir_ty.elements[i])) {
          std::string ev = fresh_tmp("trel");
          std::string ety = ll_val_type(val.mir_ty.elements[i]);
          fn_body_ << "  " << ev << " = extractvalue " << val.ll_ty << " "
                   << val.reg << ", " << i << "\n";
          emit_release_value(ValueRef{ev, ety, val.mir_ty.elements[i]});
        }
      }
    }
  }

  void emit_release_scope(const std::map<std::string, SlotRef>& scope,
                          bool zero_slots) {
    for (const auto& [name, slot] : scope) {
      (void)name;
      if (!type_has_handles(slot.mir_ty)) {
        continue;
      }
      std::string cur = fresh_tmp("rel");
      fn_body_ << "  " << cur << " = load " << slot.ll_ty << ", ptr "
               << slot.ptr_reg << "\n";
      emit_release_value(ValueRef{cur, slot.ll_ty, slot.mir_ty});
      if (zero_slots) {
        fn_body_ << "  store " << slot.ll_ty << " "
                 << zero_init_literal(slot.mir_ty) << ", ptr " << slot.ptr_reg
                 << "\n";
      }
    }
  }

  void emit_release_scopes_down_to(std::size_t target_depth, bool zero_slots) {
    for (std::size_t i = scopes_.size(); i > target_depth; --i) {
      emit_release_scope(scopes_[i - 1], zero_slots);
    }
  }

  std::pair<std::string, std::string> list_callbacks(const MirType& list_ty) {
    if (list_ty.elements.empty()) {
      return {"ptr null", "ptr null"};
    }
    const MirType& elem_ty = list_ty.elements.front();
    if (elem_ty.kind == MirTypeKind::Str || elem_ty.kind == MirTypeKind::Tensor ||
        elem_ty.kind == MirTypeKind::List ||
        elem_ty.kind == MirTypeKind::Callable) {
      return {"ptr @tysor_rt_handle_retain_elem",
              "ptr @tysor_rt_handle_release_elem"};
    }
    if (elem_ty.kind == MirTypeKind::Struct ||
        elem_ty.kind == MirTypeKind::Tuple) {
      return {"ptr @tysor_rt_box_retain_elem",
              "ptr @tysor_rt_box_release_elem"};
    }
    return {"ptr null", "ptr null"};
  }

  std::optional<SlotRef> lookup_slot(const std::string& name) const {
    for (auto it = scopes_.rbegin(); it != scopes_.rend(); ++it) {
      auto found = it->find(name);
      if (found != it->end()) {
        return found->second;
      }
    }
    auto git = global_slots_.find(name);
    if (git != global_slots_.end()) {
      return git->second;
    }
    return std::nullopt;
  }

  void emit_globals_init() {
    reset_fn_state(MirType::none());
    begin_block("init");
    for (const auto& stmt : module_.globals) {
      if (const auto* vd = std::get_if<MirVarDeclStmt>(&stmt.kind)) {
        MirType var_ty = vd->type;
        if ((var_ty.kind == MirTypeKind::Unknown ||
             var_ty.kind == MirTypeKind::None) &&
            vd->hasValue && vd->value != nullptr) {
          var_ty = vd->value->type;
        }
        std::string g_reg = "@tysor_g_" + sanitize_ident(vd->name);
        std::string ll_ty = ll_val_type(var_ty);
        globals_ << g_reg << " = internal global " << ll_ty << " "
                 << zero_init_literal(var_ty) << "\n";
        SlotRef slot{g_reg, ll_ty, var_ty, true};
        global_slots_[vd->name] = slot;
        if (vd->hasValue && vd->value != nullptr) {
          ValueRef v = emit_expr(vd->value, var_ty);
          fn_body_ << "  store " << slot.ll_ty << " " << v.reg << ", ptr "
                   << slot.ptr_reg << "\n";
        }
      } else if (const auto* as = std::get_if<MirAssignStmt>(&stmt.kind)) {
        auto slot_opt = lookup_slot(as->name);
        if (!slot_opt) {
          MirType ty = as->value != nullptr ? as->value->type : MirType::intType();
          std::string g_reg = "@tysor_g_" + sanitize_ident(as->name);
          std::string ll_ty = ll_val_type(ty);
          globals_ << g_reg << " = internal global " << ll_ty << " "
                   << zero_init_literal(ty) << "\n";
          SlotRef slot{g_reg, ll_ty, ty, true};
          global_slots_[as->name] = slot;
          slot_opt = slot;
        }
        ValueRef v = emit_expr(as->value, slot_opt->mir_ty);
        if (type_has_handles(slot_opt->mir_ty)) {
          std::string old = fresh_tmp("gold");
          fn_body_ << "  " << old << " = load " << slot_opt->ll_ty << ", ptr "
                   << slot_opt->ptr_reg << "\n";
          fn_body_ << "  store " << slot_opt->ll_ty << " " << v.reg << ", ptr "
                   << slot_opt->ptr_reg << "\n";
          emit_release_value(ValueRef{old, slot_opt->ll_ty, slot_opt->mir_ty});
        } else {
          fn_body_ << "  store " << slot_opt->ll_ty << " " << v.reg << ", ptr "
                   << slot_opt->ptr_reg << "\n";
        }
      } else {
        emit_stmt(stmt);
      }
      if (error_) {
        return;
      }
    }
    if (!terminated_) {
      fn_body_ << "  ret void\n";
    }
    funcs_ << "define internal void @__tysor_init_globals() {\nentry:\n"
           << fn_allocas_.str() << "  br label %init\n"
           << fn_body_.str() << "}\n\n";
  }

  void emit_function(const CallableMeta& cm) {
    reset_fn_state(cm.return_type);
    std::string ll_fn = "@tysor_fn_" + sanitize_ident(cm.name);

    std::ostringstream sig;
    sig << "define internal " << ll_ret_type(cm.return_type) << " " << ll_fn
        << "(";
    for (std::size_t i = 0; i < cm.params.size(); ++i) {
      if (i > 0) {
        sig << ", ";
      }
      sig << ll_val_type(cm.params[i].second) << " %arg." << i;
    }
    sig << ") {\nentry:\n";

    // Bind params to entry alloca slots (ownership moved from caller).
    std::ostringstream entry_stores;
    for (std::size_t i = 0; i < cm.params.size(); ++i) {
      SlotRef slot =
          alloc_local_slot(cm.params[i].first, cm.params[i].second, false);
      scopes_.back()[cm.params[i].first] = slot;
      entry_stores << "  store " << slot.ll_ty << " %arg." << i << ", ptr "
                   << slot.ptr_reg << "\n";
    }

    begin_block("body");
    if (cm.body != nullptr) {
      for (const auto& stmt : *cm.body) {
        emit_stmt(stmt);
        if (error_) {
          return;
        }
      }
    }
    if (!terminated_) {
      emit_release_scopes_down_to(0, false);
      if (cm.return_type.kind == MirTypeKind::None ||
          cm.return_type.kind == MirTypeKind::Unknown) {
        fn_body_ << "  ret void\n";
      } else {
        fn_body_ << "  ret " << ll_val_type(cm.return_type) << " "
                 << zero_init_literal(cm.return_type) << "\n";
      }
    }

    funcs_ << sig.str() << fn_allocas_.str() << entry_stores.str()
           << "  br label %body\n"
           << fn_body_.str() << "}\n\n";
  }

  void emit_struct_eq_helpers() {
    std::vector<std::string> queue(struct_eq_needed_.begin(),
                                   struct_eq_needed_.end());
    std::unordered_set<std::string> emitted;
    while (!queue.empty()) {
      std::string name = queue.back();
      queue.pop_back();
      if (emitted.count(name)) {
        continue;
      }
      emitted.insert(name);
      auto it = structs_.find(name);
      if (it == structs_.end()) {
        continue;
      }
      const StructMeta& sm = it->second;
      std::size_t before_count = struct_eq_needed_.size();
      reset_fn_state(MirType::boolType());
      std::string fn_sym = "@__tysor_eq_" + sanitize_ident(name);
      funcs_ << "define internal i1 " << fn_sym << "(" << sm.ll_name << " %a, "
             << sm.ll_name << " %b) {\nentry:\n";
      std::string sa = "%a.addr";
      std::string sb = "%b.addr";
      fn_allocas_ << "  " << sa << " = alloca " << sm.ll_name << "\n";
      fn_allocas_ << "  store " << sm.ll_name << " %a, ptr " << sa << "\n";
      fn_allocas_ << "  " << sb << " = alloca " << sm.ll_name << "\n";
      fn_allocas_ << "  store " << sm.ll_name << " %b, ptr " << sb << "\n";
      begin_block("cmp");
      ValueRef acc{"true", "i1", MirType::boolType()};
      for (std::size_t i = 0; i < sm.decl->fields.size(); ++i) {
        const auto& f = sm.decl->fields[i];
        std::string fty = ll_val_type(f.type);
        std::string pa = fresh_tmp("fa");
        std::string pb = fresh_tmp("fb");
        std::string va = fresh_tmp("va");
        std::string vb = fresh_tmp("vb");
        fn_body_ << "  " << pa << " = getelementptr inbounds " << sm.ll_name
                 << ", ptr " << sa << ", i32 0, i32 " << i << "\n";
        fn_body_ << "  " << va << " = load " << fty << ", ptr " << pa << "\n";
        fn_body_ << "  " << pb << " = getelementptr inbounds " << sm.ll_name
                 << ", ptr " << sb << ", i32 0, i32 " << i << "\n";
        fn_body_ << "  " << vb << " = load " << fty << ", ptr " << pb << "\n";
        ValueRef eq = emit_eq_values(ValueRef{va, fty, f.type},
                                     ValueRef{vb, fty, f.type}, false);
        std::string next = fresh_tmp("and");
        fn_body_ << "  " << next << " = and i1 " << acc.reg << ", " << eq.reg
                 << "\n";
        acc.reg = next;
      }
      fn_body_ << "  ret i1 " << acc.reg << "\n";
      funcs_ << fn_allocas_.str() << "  br label %cmp\n"
             << fn_body_.str() << "}\n\n";
      if (struct_eq_needed_.size() > before_count) {
        for (const auto& s : struct_eq_needed_) {
          if (!emitted.count(s)) {
            queue.push_back(s);
          }
        }
      }
    }
  }

  void emit_struct_print_helpers() {
    std::vector<std::string> queue(struct_print_needed_.begin(),
                                   struct_print_needed_.end());
    std::unordered_set<std::string> emitted;
    while (!queue.empty()) {
      std::string name = queue.back();
      queue.pop_back();
      if (emitted.count(name)) {
        continue;
      }
      emitted.insert(name);
      auto it = structs_.find(name);
      if (it == structs_.end()) {
        continue;
      }
      const StructMeta& sm = it->second;
      std::size_t before_count = struct_print_needed_.size();
      reset_fn_state(MirType::none());
      std::string fn_sym = "@__tysor_print_" + sanitize_ident(name);
      funcs_ << "define internal void " << fn_sym << "(" << sm.ll_name
             << " %val) {\nentry:\n";
      begin_block("print");
      std::string open = intern_cstr(name + "(");
      std::string close = intern_cstr(")");
      std::string sep = intern_cstr(", ");
      fn_body_ << "  call void @tysor_rt_print_cstr(ptr " << open << ")\n";
      for (std::size_t i = 0; i < sm.decl->fields.size(); ++i) {
        if (i > 0) {
          fn_body_ << "  call void @tysor_rt_print_cstr(ptr " << sep << ")\n";
        }
        const auto& f = sm.decl->fields[i];
        std::string flabel = intern_cstr(f.name + ": ");
        fn_body_ << "  call void @tysor_rt_print_cstr(ptr " << flabel << ")\n";
        std::string fty = ll_val_type(f.type);
        std::string fv = fresh_tmp("pf");
        fn_body_ << "  " << fv << " = extractvalue " << sm.ll_name
                 << " %val, " << i << "\n";
        emit_print_value(ValueRef{fv, fty, f.type});
      }
      fn_body_ << "  call void @tysor_rt_print_cstr(ptr " << close << ")\n";
      fn_body_ << "  ret void\n";
      funcs_ << fn_allocas_.str() << "  br label %print\n"
             << fn_body_.str() << "}\n\n";
      if (struct_print_needed_.size() > before_count) {
        for (const auto& s : struct_print_needed_) {
          if (!emitted.count(s)) {
            queue.push_back(s);
          }
        }
      }
    }
  }

  void emit_struct_arc_helpers() {
    std::vector<std::string> queue(struct_arc_needed_.begin(),
                                   struct_arc_needed_.end());
    for (const auto& s : struct_box_dtor_needed_) {
      queue.push_back(s);
    }
    std::unordered_set<std::string> emitted_arc;
    std::unordered_set<std::string> emitted_box;
    while (!queue.empty()) {
      std::string name = queue.back();
      queue.pop_back();
      auto it = structs_.find(name);
      if (it == structs_.end()) {
        continue;
      }
      const StructMeta& sm = it->second;
      std::size_t before_arc = struct_arc_needed_.size();
      if (!emitted_arc.count(name) && struct_arc_needed_.count(name)) {
        emitted_arc.insert(name);
        // Emit retain helper
        reset_fn_state(MirType::none());
        std::string ret_sym = "@__tysor_retain_" + sanitize_ident(name);
        funcs_ << "define internal void " << ret_sym << "(" << sm.ll_name
               << " %val) {\nentry:\n";
        begin_block("retain");
        for (std::size_t i = 0; i < sm.decl->fields.size(); ++i) {
          const auto& f = sm.decl->fields[i];
          if (type_has_handles(f.type)) {
            std::string fty = ll_val_type(f.type);
            std::string fv = fresh_tmp("rf");
            fn_body_ << "  " << fv << " = extractvalue " << sm.ll_name
                     << " %val, " << i << "\n";
            emit_retain_value(ValueRef{fv, fty, f.type});
          }
        }
        fn_body_ << "  ret void\n";
        funcs_ << fn_allocas_.str() << "  br label %retain\n"
               << fn_body_.str() << "}\n\n";

        // Emit release helper
        reset_fn_state(MirType::none());
        std::string rel_sym = "@__tysor_release_" + sanitize_ident(name);
        funcs_ << "define internal void " << rel_sym << "(" << sm.ll_name
               << " %val) {\nentry:\n";
        begin_block("release");
        for (std::size_t i = 0; i < sm.decl->fields.size(); ++i) {
          const auto& f = sm.decl->fields[i];
          if (type_has_handles(f.type)) {
            std::string fty = ll_val_type(f.type);
            std::string fv = fresh_tmp("lf");
            fn_body_ << "  " << fv << " = extractvalue " << sm.ll_name
                     << " %val, " << i << "\n";
            emit_release_value(ValueRef{fv, fty, f.type});
          }
        }
        fn_body_ << "  ret void\n";
        funcs_ << fn_allocas_.str() << "  br label %release\n"
               << fn_body_.str() << "}\n\n";
      }

      if (!emitted_box.count(name) && struct_box_dtor_needed_.count(name)) {
        emitted_box.insert(name);
        reset_fn_state(MirType::none());
        std::string dtor_sym = "@__tysor_box_dtor_" + sanitize_ident(name);
        funcs_ << "define internal void " << dtor_sym
               << "(ptr %payload) {\nentry:\n";
        begin_block("dtor");
        std::string sv = fresh_tmp("boxv");
        fn_body_ << "  " << sv << " = load " << sm.ll_name << ", ptr %payload\n";
        emit_release_value(
            ValueRef{sv, sm.ll_name, MirType::structType(name)});
        fn_body_ << "  ret void\n";
        funcs_ << fn_allocas_.str() << "  br label %dtor\n"
               << fn_body_.str() << "}\n\n";
      }

      if (struct_arc_needed_.size() > before_arc) {
        for (const auto& s : struct_arc_needed_) {
          if (!emitted_arc.count(s)) {
            queue.push_back(s);
          }
        }
      }
    }
  }

  ValueRef coerce_value(const ValueRef& val, const MirType& target) {
    if (target.kind == MirTypeKind::Float && val.mir_ty.kind == MirTypeKind::Int) {
      std::string r = fresh_tmp("fp");
      fn_body_ << "  " << r << " = sitofp i64 " << val.reg << " to double\n";
      return ValueRef{r, "double", target};
    }
    if (target.kind == MirTypeKind::Bool && val.mir_ty.kind == MirTypeKind::Int) {
      std::string r = fresh_tmp("b");
      fn_body_ << "  " << r << " = icmp ne i64 " << val.reg << ", 0\n";
      return ValueRef{r, "i1", target};
    }
    return val;
  }

  ValueRef pack_to_i64(const ValueRef& val) {
    switch (val.mir_ty.kind) {
    case MirTypeKind::Int:
    case MirTypeKind::Enum:
    case MirTypeKind::None:
    case MirTypeKind::Unknown:
      return ValueRef{val.reg, "i64", MirType::intType()};
    case MirTypeKind::Float: {
      std::string r = fresh_tmp("bits");
      fn_body_ << "  " << r << " = bitcast double " << val.reg << " to i64\n";
      return ValueRef{r, "i64", MirType::intType()};
    }
    case MirTypeKind::Bool: {
      std::string r = fresh_tmp("zext");
      fn_body_ << "  " << r << " = zext i1 " << val.reg << " to i64\n";
      return ValueRef{r, "i64", MirType::intType()};
    }
    case MirTypeKind::Str:
    case MirTypeKind::Tensor:
    case MirTypeKind::List:
    case MirTypeKind::Callable: {
      // Moves caller's +1 ownership directly into the list storage.
      std::string r = fresh_tmp("pi");
      fn_body_ << "  " << r << " = ptrtoint ptr " << val.reg << " to i64\n";
      return ValueRef{r, "i64", MirType::intType()};
    }
    case MirTypeKind::Struct:
    case MirTypeKind::Tuple: {
      std::string sz = fresh_tmp("sz");
      fn_body_ << "  " << sz << " = ptrtoint ptr getelementptr (" << val.ll_ty
               << ", ptr null, i32 1) to i64\n";
      std::string dtor_arg = "ptr null";
      if (val.mir_ty.kind == MirTypeKind::Struct && val.mir_ty.structName &&
          type_has_handles(val.mir_ty)) {
        struct_box_dtor_needed_.insert(*val.mir_ty.structName);
        dtor_arg =
            "ptr @__tysor_box_dtor_" + sanitize_ident(*val.mir_ty.structName);
      }
      std::string box = fresh_tmp("box");
      fn_body_ << "  " << box << " = call ptr @tysor_rt_box_alloc(i64 " << sz
               << ", " << dtor_arg << ")\n";
      fn_body_ << "  store " << val.ll_ty << " " << val.reg << ", ptr " << box
               << "\n";
      std::string r = fresh_tmp("bi");
      fn_body_ << "  " << r << " = ptrtoint ptr " << box << " to i64\n";
      return ValueRef{r, "i64", MirType::intType()};
    }
    }
    return ValueRef{"0", "i64", MirType::intType()};
  }

  ValueRef unpack_from_i64(const std::string& raw_i64, const MirType& elem_ty,
                           bool retain_result = true) {
    switch (elem_ty.kind) {
    case MirTypeKind::Int:
    case MirTypeKind::Enum:
    case MirTypeKind::None:
    case MirTypeKind::Unknown:
      return ValueRef{raw_i64, "i64", elem_ty};
    case MirTypeKind::Float: {
      std::string r = fresh_tmp("unfp");
      fn_body_ << "  " << r << " = bitcast i64 " << raw_i64 << " to double\n";
      return ValueRef{r, "double", elem_ty};
    }
    case MirTypeKind::Bool: {
      std::string r = fresh_tmp("unb");
      fn_body_ << "  " << r << " = trunc i64 " << raw_i64 << " to i1\n";
      return ValueRef{r, "i1", elem_ty};
    }
    case MirTypeKind::Str:
    case MirTypeKind::Tensor:
    case MirTypeKind::List:
    case MirTypeKind::Callable: {
      std::string r = fresh_tmp("unp");
      fn_body_ << "  " << r << " = inttoptr i64 " << raw_i64 << " to ptr\n";
      ValueRef out{r, "ptr", elem_ty};
      if (retain_result) {
        emit_retain_value(out);
      }
      return out;
    }
    case MirTypeKind::Struct:
    case MirTypeKind::Tuple: {
      std::string ty = ll_val_type(elem_ty);
      std::string p = fresh_tmp("unbox");
      fn_body_ << "  " << p << " = inttoptr i64 " << raw_i64 << " to ptr\n";
      std::string v = fresh_tmp("unval");
      fn_body_ << "  " << v << " = load " << ty << ", ptr " << p << "\n";
      ValueRef out{v, ty, elem_ty};
      if (retain_result) {
        emit_retain_value(out);
      }
      return out;
    }
    }
    return ValueRef{raw_i64, "i64", elem_ty};
  }

  ValueRef emit_zero_value(const MirType& ty) {
    return ValueRef{zero_init_literal(ty), ll_val_type(ty), ty};
  }

  void emit_div_zero_guard_i64(const std::string& rhs_reg) {
    if (rhs_reg != "0" &&
        !rhs_reg.empty() &&
        (std::isdigit(static_cast<unsigned char>(rhs_reg[0])) ||
         rhs_reg[0] == '-')) {
      return;
    }
    std::string is_zero = fresh_tmp("dz");
    std::string fail_bb = fresh_label("divz.fail");
    std::string ok_bb = fresh_label("divz.ok");
    fn_body_ << "  " << is_zero << " = icmp eq i64 " << rhs_reg << ", 0\n";
    fn_body_ << "  br i1 " << is_zero << ", label %" << fail_bb << ", label %"
             << ok_bb << "\n";
    begin_block(fail_bb);
    std::string msg = intern_cstr("Division by zero");
    fn_body_ << "  call void @tysor_rt_fail(ptr " << msg << ")\n";
    fn_body_ << "  unreachable\n";
    begin_block(ok_bb);
  }

  void emit_div_zero_guard_f64(const std::string& rhs_reg) {
    if (auto val = parse_literal_double(rhs_reg); val && *val != 0.0) {
      return;
    }
    std::string is_zero = fresh_tmp("fdz");
    std::string fail_bb = fresh_label("fdivz.fail");
    std::string ok_bb = fresh_label("fdivz.ok");
    fn_body_ << "  " << is_zero << " = fcmp oeq double " << rhs_reg
             << ", 0.0\n";
    fn_body_ << "  br i1 " << is_zero << ", label %" << fail_bb << ", label %"
             << ok_bb << "\n";
    begin_block(fail_bb);
    std::string msg = intern_cstr("Division by zero");
    fn_body_ << "  call void @tysor_rt_fail(ptr " << msg << ")\n";
    fn_body_ << "  unreachable\n";
    begin_block(ok_bb);
  }

  std::optional<double> parse_literal_double(const std::string& reg) const {
    if (reg.empty() || reg[0] == '%' || reg[0] == '@') {
      return std::nullopt;
    }
    try {
      std::size_t idx = 0;
      double v = std::stod(reg, &idx);
      if (idx == reg.size()) {
        return v;
      }
    } catch (...) {
    }
    return std::nullopt;
  }

  void emit_stmt(const MirStmt& stmt) {
    if (terminated_ || error_) {
      return;
    }
    if (const auto* vd = std::get_if<MirVarDeclStmt>(&stmt.kind)) {
      MirType decl_ty = vd->type;
      if ((decl_ty.kind == MirTypeKind::Unknown ||
           decl_ty.kind == MirTypeKind::None) &&
          vd->hasValue && vd->value != nullptr) {
        decl_ty = vd->value->type;
      }
      SlotRef slot;
      bool reused_slot = false;
      auto existing = scopes_.back().find(vd->name);
      if (existing != scopes_.back().end() &&
          (decl_ty.kind == MirTypeKind::Unknown ||
           decl_ty.kind == MirTypeKind::None ||
           existing->second.ll_ty == ll_val_type(decl_ty))) {
        slot = existing->second;
        reused_slot = true;
      } else if (vd->hasValue && vd->value != nullptr &&
                 (decl_ty.kind == MirTypeKind::Unknown ||
                  decl_ty.kind == MirTypeKind::None)) {
        ValueRef val = emit_expr(vd->value, std::nullopt);
        if (terminated_ || error_) {
          return;
        }
        slot = alloc_local_slot(vd->name, val.mir_ty);
        scopes_.back()[vd->name] = slot;
        fn_body_ << "  store " << slot.ll_ty << " " << val.reg << ", ptr "
                 << slot.ptr_reg << "\n";
        return;
      } else {
        slot = alloc_local_slot(vd->name, decl_ty);
        scopes_.back()[vd->name] = slot;
      }
      if (vd->hasValue && vd->value != nullptr) {
        if (reused_slot && try_emit_inplace_list_stmt(slot, vd->value)) {
          return;
        }
        ValueRef val = emit_expr(vd->value, slot.mir_ty);
        if (terminated_ || error_) {
          return;
        }
        if (reused_slot && type_has_handles(slot.mir_ty)) {
          std::string old = fresh_tmp("old");
          fn_body_ << "  " << old << " = load " << slot.ll_ty << ", ptr "
                   << slot.ptr_reg << "\n";
          fn_body_ << "  store " << slot.ll_ty << " " << val.reg << ", ptr "
                   << slot.ptr_reg << "\n";
          emit_release_value(ValueRef{old, slot.ll_ty, slot.mir_ty});
        } else {
          fn_body_ << "  store " << slot.ll_ty << " " << val.reg << ", ptr "
                   << slot.ptr_reg << "\n";
        }
      } else {
        if (reused_slot && type_has_handles(slot.mir_ty)) {
          std::string old = fresh_tmp("old");
          fn_body_ << "  " << old << " = load " << slot.ll_ty << ", ptr "
                   << slot.ptr_reg << "\n";
          fn_body_ << "  store " << slot.ll_ty << " "
                   << zero_init_literal(decl_ty) << ", ptr " << slot.ptr_reg
                   << "\n";
          emit_release_value(ValueRef{old, slot.ll_ty, slot.mir_ty});
        } else {
          fn_body_ << "  store " << slot.ll_ty << " "
                   << zero_init_literal(decl_ty) << ", ptr " << slot.ptr_reg
                   << "\n";
        }
      }
      return;
    }
    if (const auto* as = std::get_if<MirAssignStmt>(&stmt.kind)) {
      auto slot_opt = lookup_slot(as->name);
      if (slot_opt && try_emit_inplace_list_stmt(*slot_opt, as->value)) {
        return;
      }
      std::optional<MirType> hint;
      if (slot_opt) {
        hint = slot_opt->mir_ty;
      }
      ValueRef val = emit_expr(as->value, hint);
      if (terminated_ || error_) {
        return;
      }
      bool is_new_slot = false;
      if (!slot_opt) {
        MirType ty = as->value != nullptr &&
                            as->value->type.kind != MirTypeKind::Unknown &&
                            as->value->type.kind != MirTypeKind::None
                        ? as->value->type
                        : val.mir_ty;
        slot_opt = alloc_local_slot(as->name, ty);
        scopes_.back()[as->name] = *slot_opt;
        val = coerce_value(val, slot_opt->mir_ty);
        is_new_slot = true;
      }
      if (!is_new_slot && type_has_handles(slot_opt->mir_ty)) {
        std::string old = fresh_tmp("old");
        fn_body_ << "  " << old << " = load " << slot_opt->ll_ty << ", ptr "
                 << slot_opt->ptr_reg << "\n";
        fn_body_ << "  store " << slot_opt->ll_ty << " " << val.reg << ", ptr "
                 << slot_opt->ptr_reg << "\n";
        emit_release_value(ValueRef{old, slot_opt->ll_ty, slot_opt->mir_ty});
      } else {
        fn_body_ << "  store " << slot_opt->ll_ty << " " << val.reg << ", ptr "
                 << slot_opt->ptr_reg << "\n";
      }
      return;
    }
    if (const auto* fa = std::get_if<MirFieldAssignStmt>(&stmt.kind)) {
      auto root_opt = lookup_slot(fa->rootVar);
      if (!root_opt) {
        fail("Field assign on undeclared root variable: " + fa->rootVar);
        return;
      }
      std::string cur_ptr = root_opt->ptr_reg;
      MirType cur_ty = root_opt->mir_ty;
      for (const auto& field_name : fa->fieldPath) {
        if (cur_ty.kind != MirTypeKind::Struct || !cur_ty.structName) {
          fail("Field assign target is not a struct");
          return;
        }
        auto sm_it = structs_.find(*cur_ty.structName);
        if (sm_it == structs_.end()) {
          fail("Unknown struct in field assign: " + *cur_ty.structName);
          return;
        }
        const StructMeta& sm = sm_it->second;
        auto fi_it = sm.field_indices.find(field_name);
        if (fi_it == sm.field_indices.end()) {
          fail("Unknown field '" + field_name + "' on struct " + sm.decl->name);
          return;
        }
        std::size_t idx = fi_it->second;
        std::string next_ptr = fresh_tmp("fldp");
        fn_body_ << "  " << next_ptr << " = getelementptr inbounds "
                 << sm.ll_name << ", ptr " << cur_ptr << ", i32 0, i32 " << idx
                 << "\n";
        cur_ptr = next_ptr;
        cur_ty = sm.decl->fields[idx].type;
      }
      ValueRef rhs = emit_expr(fa->value, cur_ty);
      if (terminated_ || error_) {
        return;
      }
      std::string f_ll_ty = ll_val_type(cur_ty);
      if (type_has_handles(cur_ty)) {
        std::string old = fresh_tmp("fold");
        fn_body_ << "  " << old << " = load " << f_ll_ty << ", ptr " << cur_ptr
                 << "\n";
        fn_body_ << "  store " << f_ll_ty << " " << rhs.reg << ", ptr "
                 << cur_ptr << "\n";
        emit_release_value(ValueRef{old, f_ll_ty, cur_ty});
      } else {
        fn_body_ << "  store " << f_ll_ty << " " << rhs.reg << ", ptr "
                 << cur_ptr << "\n";
      }
      return;
    }
    if (const auto* ret = std::get_if<MirReturnStmt>(&stmt.kind)) {
      if (current_ret_type_.kind == MirTypeKind::None ||
          current_ret_type_.kind == MirTypeKind::Unknown) {
        if (ret->value != nullptr) {
          ValueRef v = emit_expr(ret->value, std::nullopt);
          if (!terminated_ && !error_) {
            emit_release_value(v);
          }
        }
        if (!terminated_) {
          emit_release_scopes_down_to(0, false);
          fn_body_ << "  ret void\n";
          terminated_ = true;
        }
        return;
      }
      if (ret->value == nullptr) {
        emit_release_scopes_down_to(0, false);
        fn_body_ << "  ret " << ll_val_type(current_ret_type_) << " "
                 << zero_init_literal(current_ret_type_) << "\n";
        terminated_ = true;
        return;
      }
      ValueRef v = emit_expr(ret->value, current_ret_type_);
      if (terminated_ || error_) {
        return;
      }
      emit_release_scopes_down_to(0, false);
      fn_body_ << "  ret " << ll_val_type(current_ret_type_) << " " << v.reg
               << "\n";
      terminated_ = true;
      return;
    }
    if (const auto* es = std::get_if<MirExprStmt>(&stmt.kind)) {
      if (es->value != nullptr) {
        ValueRef v = emit_expr(es->value, std::nullopt);
        if (!terminated_ && !error_) {
          emit_release_value(v);
        }
      }
      return;
    }
    if (std::holds_alternative<MirBreakStmt>(stmt.kind)) {
      if (break_targets_.empty()) {
        fail("break statement outside loop");
        return;
      }
      emit_release_scopes_down_to(break_targets_.back().second, true);
      fn_body_ << "  br label %" << break_targets_.back().first << "\n";
      terminated_ = true;
      return;
    }
    if (const auto* ifs = std::get_if<MirIfStmt>(&stmt.kind)) {
      emit_if_stmt(*ifs);
      return;
    }
    if (const auto* lp = std::get_if<MirLoopStmt>(&stmt.kind)) {
      emit_loop_stmt(*lp);
      return;
    }
  }

  bool try_emit_inplace_list_stmt(const SlotRef& dst_slot, MirExprPtr expr) {
    if (dst_slot.mir_ty.kind != MirTypeKind::List || expr == nullptr) {
      return false;
    }
    const auto* call = std::get_if<MirCallExpr>(&expr->kind);
    if (call == nullptr) {
      return false;
    }
    const auto op_id = lookupOpId(call->callee);
    if (!op_id || (*op_id != OpId::ListAppend && *op_id != OpId::ListPop)) {
      return false;
    }
    if (call->args.empty() || call->args[0].value == nullptr) {
      return false;
    }
    const auto* var = std::get_if<MirVarExpr>(&call->args[0].value->kind);
    if (var == nullptr) {
      return false;
    }
    auto src_slot = lookup_slot(var->symbol);
    if (!src_slot || src_slot->ptr_reg != dst_slot.ptr_reg) {
      return false;
    }
    std::string lst_ptr = fresh_tmp("lself");
    fn_body_ << "  " << lst_ptr << " = load ptr, ptr " << dst_slot.ptr_reg
             << "\n";
    if (*op_id == OpId::ListAppend) {
      if (call->args.size() != 2) {
        return false;
      }
      std::optional<MirType> elem_hint;
      if (!dst_slot.mir_ty.elements.empty()) {
        elem_hint = dst_slot.mir_ty.elements.front();
      }
      ValueRef item = emit_expr(call->args[1].value, elem_hint);
      ValueRef packed = pack_to_i64(item);
      std::string res = fresh_tmp("lapp");
      fn_body_ << "  " << res << " = call ptr @tysor_rt_list_append(ptr "
               << lst_ptr << ", i64 " << packed.reg << ", i8 1)\n";
      fn_body_ << "  store ptr " << res << ", ptr " << dst_slot.ptr_reg << "\n";
      return true;
    }
    std::string res = fresh_tmp("lpop");
    fn_body_ << "  " << res << " = call ptr @tysor_rt_list_pop(ptr " << lst_ptr
             << ", i8 1)\n";
    fn_body_ << "  store ptr " << res << ", ptr " << dst_slot.ptr_reg << "\n";
    return true;
  }

  void emit_if_stmt(const MirIfStmt& ifs) {
    struct Branch {
      MirExprPtr cond;
      const std::vector<MirStmt>* body;
    };
    std::vector<Branch> branches;
    branches.push_back({ifs.condition, &ifs.thenBody});
    for (const auto& elif : ifs.elifBodies) {
      branches.push_back({elif.condition, &elif.body});
    }

    const std::string merge_bb = fresh_label("if.end");
    bool any_merge = false;

    for (std::size_t i = 0; i < branches.size(); ++i) {
      const bool has_more =
          (i + 1 < branches.size()) || !ifs.elseBody.empty();
      const std::string then_bb = fresh_label("if.then");
      const std::string false_bb =
          has_more ? fresh_label("if.next") : merge_bb;
      if (!has_more) {
        any_merge = true;
      }

      ValueRef cond = emit_expr(branches[i].cond, MirType::boolType());
      if (terminated_ || error_) {
        return;
      }
      fn_body_ << "  br i1 " << cond.reg << ", label %" << then_bb
               << ", label %" << false_bb << "\n";

      begin_block(then_bb);
      scopes_.push_back({});
      for (const auto& s : *branches[i].body) {
        emit_stmt(s);
        if (error_) {
          return;
        }
      }
      if (!terminated_) {
        emit_release_scope(scopes_.back(), true);
        fn_body_ << "  br label %" << merge_bb << "\n";
        any_merge = true;
      }
      scopes_.pop_back();

      if (has_more) {
        begin_block(false_bb);
      }
    }

    if (!ifs.elseBody.empty()) {
      scopes_.push_back({});
      for (const auto& s : ifs.elseBody) {
        emit_stmt(s);
        if (error_) {
          return;
        }
      }
      if (!terminated_) {
        emit_release_scope(scopes_.back(), true);
        fn_body_ << "  br label %" << merge_bb << "\n";
        any_merge = true;
      }
      scopes_.pop_back();
    }

    if (any_merge) {
      begin_block(merge_bb);
    } else {
      terminated_ = true;
    }
  }

  void emit_loop_stmt(const MirLoopStmt& lp) {
    if (lp.isRange) {
      ValueRef start = emit_expr(lp.rangeStart, MirType::intType());
      ValueRef end = emit_expr(lp.rangeEnd, MirType::intType());
      if (error_) {
        return;
      }
      scopes_.push_back({});
      SlotRef iter_slot = alloc_local_slot(
          lp.iterVar.value_or("__range_i"), MirType::intType());
      if (lp.iterVar) {
        scopes_.back()[*lp.iterVar] = iter_slot;
      }
      fn_body_ << "  store i64 " << start.reg << ", ptr " << iter_slot.ptr_reg
               << "\n";

      const std::string cond_bb = fresh_label("for.cond");
      const std::string body_bb = fresh_label("for.body");
      const std::string step_bb = fresh_label("for.step");
      const std::string end_bb = fresh_label("for.end");

      fn_body_ << "  br label %" << cond_bb << "\n";
      begin_block(cond_bb);
      std::string cur_i = fresh_tmp("i");
      fn_body_ << "  " << cur_i << " = load i64, ptr " << iter_slot.ptr_reg
               << "\n";
      std::string cmp = fresh_tmp("fcmp");
      fn_body_ << "  " << cmp << " = icmp slt i64 " << cur_i << ", " << end.reg
               << "\n";
      fn_body_ << "  br i1 " << cmp << ", label %" << body_bb << ", label %"
               << end_bb << "\n";

      begin_block(body_bb);
      const std::size_t loop_outer_depth = scopes_.size();
      scopes_.push_back({});
      break_targets_.push_back({end_bb, loop_outer_depth});
      for (const auto& s : lp.body) {
        emit_stmt(s);
        if (error_) {
          return;
        }
      }
      break_targets_.pop_back();
      if (!terminated_) {
        emit_release_scope(scopes_.back(), true);
        fn_body_ << "  br label %" << step_bb << "\n";
      }
      scopes_.pop_back();

      begin_block(step_bb);
      std::string cur_i2 = fresh_tmp("i2");
      std::string next_i = fresh_tmp("inext");
      fn_body_ << "  " << cur_i2 << " = load i64, ptr " << iter_slot.ptr_reg
               << "\n";
      fn_body_ << "  " << next_i << " = add i64 " << cur_i2 << ", 1\n";
      fn_body_ << "  store i64 " << next_i << ", ptr " << iter_slot.ptr_reg
               << "\n";
      fn_body_ << "  br label %" << cond_bb << "\n";

      begin_block(end_bb);
      scopes_.pop_back();
      return;
    }

    const std::string cond_bb = fresh_label("while.cond");
    const std::string body_bb = fresh_label("while.body");
    const std::string end_bb = fresh_label("while.end");

    fn_body_ << "  br label %" << cond_bb << "\n";
    begin_block(cond_bb);
    if (lp.condition != nullptr) {
      ValueRef c = emit_expr(lp.condition, MirType::boolType());
      if (error_) {
        return;
      }
      fn_body_ << "  br i1 " << c.reg << ", label %" << body_bb << ", label %"
               << end_bb << "\n";
    } else {
      fn_body_ << "  br label %" << body_bb << "\n";
    }

    begin_block(body_bb);
    const std::size_t loop_outer_depth = scopes_.size();
    scopes_.push_back({});
    break_targets_.push_back({end_bb, loop_outer_depth});
    for (const auto& s : lp.body) {
      emit_stmt(s);
      if (error_) {
        return;
      }
    }
    break_targets_.pop_back();
    if (!terminated_) {
      emit_release_scope(scopes_.back(), true);
      fn_body_ << "  br label %" << cond_bb << "\n";
    }
    scopes_.pop_back();
    begin_block(end_bb);
  }

  ValueRef emit_constant(const MirConstantExpr& c, const MirType& expr_ty) {
    if (std::holds_alternative<std::monostate>(c.value.value)) {
      return emit_zero_value(expr_ty);
    }
    if (const auto* iv = std::get_if<std::int64_t>(&c.value.value)) {
      return ValueRef{std::to_string(*iv), "i64", MirType::intType()};
    }
    if (const auto* dv = std::get_if<double>(&c.value.value)) {
      return ValueRef{format_double_ll(*dv), "double", MirType::floatType()};
    }
    if (const auto* bv = std::get_if<bool>(&c.value.value)) {
      return ValueRef{*bv ? "true" : "false", "i1", MirType::boolType()};
    }
    if (const auto* sv = std::get_if<std::string>(&c.value.value)) {
      std::string cp = intern_cstr(*sv);
      std::string r = fresh_tmp("s");
      fn_body_ << "  " << r << " = call ptr @tysor_rt_str_lit(ptr " << cp
               << ", i64 " << sv->size() << ")\n";
      return ValueRef{r, "ptr", MirType::strType()};
    }
    if (const auto* ev = std::get_if<MirEnumValue>(&c.value.value)) {
      MirType et = expr_ty.kind == MirTypeKind::Enum
                      ? expr_ty
                      : MirType::enumType(ev->enumName);
      return ValueRef{std::to_string(ev->ordinal), "i64", std::move(et)};
    }
    if (const auto* tv = std::get_if<MirTupleValue>(&c.value.value)) {
      std::string ty = ll_val_type(expr_ty);
      std::string cur = "zeroinitializer";
      for (std::size_t i = 0; i < tv->values.size(); ++i) {
        MirType fty = i < expr_ty.elements.size() ? expr_ty.elements[i]
                                                 : MirType::intType();
        ValueRef fv = emit_constant(MirConstantExpr{tv->values[i]}, fty);
        fv = coerce_value(fv, fty);
        std::string next = fresh_tmp("tup");
        fn_body_ << "  " << next << " = insertvalue " << ty << " " << cur
                 << ", " << fv.ll_ty << " " << fv.reg << ", " << i << "\n";
        cur = next;
      }
      return ValueRef{cur, ty, expr_ty};
    }
    if (const auto* lv = std::get_if<MirListValue>(&c.value.value)) {
      auto [ret_cb, rel_cb] = list_callbacks(expr_ty);
      if (lv->values.empty()) {
        std::string r = fresh_tmp("lst");
        fn_body_ << "  " << r
                 << " = call ptr @tysor_rt_list_new_typed(ptr null, i64 0, "
                 << ret_cb << ", " << rel_cb << ")\n";
        return ValueRef{r, "ptr", expr_ty};
      }
      std::string arr = fresh_tmp("larr");
      fn_allocas_ << "  " << arr << " = alloca [" << lv->values.size()
                  << " x i64]\n";
      MirType elem_ty = !expr_ty.elements.empty() ? expr_ty.elements.front()
                                                 : MirType::intType();
      for (std::size_t i = 0; i < lv->values.size(); ++i) {
        ValueRef ev = emit_constant(MirConstantExpr{lv->values[i]}, elem_ty);
        ev = coerce_value(ev, elem_ty);
        ValueRef packed = pack_to_i64(ev);
        std::string ep = fresh_tmp("lep");
        fn_body_ << "  " << ep << " = getelementptr inbounds ["
                 << lv->values.size() << " x i64], ptr " << arr
                 << ", i32 0, i64 " << i << "\n";
        fn_body_ << "  store i64 " << packed.reg << ", ptr " << ep << "\n";
      }
      std::string r = fresh_tmp("lst");
      fn_body_ << "  " << r << " = call ptr @tysor_rt_list_new_typed(ptr "
               << arr << ", i64 " << lv->values.size() << ", " << ret_cb
               << ", " << rel_cb << ")\n";
      return ValueRef{r, "ptr", expr_ty};
    }
    return emit_zero_value(expr_ty);
  }

  ValueRef emit_eq_values(const ValueRef& lhs_raw, const ValueRef& rhs_raw,
                          bool negate, bool release_operands = false) {
    ValueRef l = lhs_raw;
    ValueRef r = rhs_raw;
    if ((l.mir_ty.kind == MirTypeKind::Int && r.mir_ty.kind == MirTypeKind::Float) ||
        (l.mir_ty.kind == MirTypeKind::Float && r.mir_ty.kind == MirTypeKind::Int)) {
      l = coerce_value(l, MirType::floatType());
      r = coerce_value(r, MirType::floatType());
    }
    std::string eq_reg;
    if (l.mir_ty.kind == MirTypeKind::Str && r.mir_ty.kind == MirTypeKind::Str) {
      std::string c = fresh_tmp("seq");
      fn_body_ << "  " << c << " = call i8 @tysor_rt_str_eq(ptr " << l.reg
               << ", ptr " << r.reg << ")\n";
      eq_reg = fresh_tmp("seqb");
      fn_body_ << "  " << eq_reg << " = icmp ne i8 " << c << ", 0\n";
    } else if (l.mir_ty.kind == MirTypeKind::List &&
               r.mir_ty.kind == MirTypeKind::List) {
      std::string c = fresh_tmp("leq");
      fn_body_ << "  " << c << " = call i8 @tysor_rt_list_eq(ptr " << l.reg
               << ", ptr " << r.reg << ")\n";
      eq_reg = fresh_tmp("leqb");
      fn_body_ << "  " << eq_reg << " = icmp ne i8 " << c << ", 0\n";
    } else if (l.mir_ty.kind == MirTypeKind::Tensor &&
               r.mir_ty.kind == MirTypeKind::Tensor) {
      std::string c = fresh_tmp("teq");
      fn_body_ << "  " << c << " = call i8 @tysor_rt_tensor_eq(ptr " << l.reg
               << ", ptr " << r.reg << ")\n";
      eq_reg = fresh_tmp("teqb");
      fn_body_ << "  " << eq_reg << " = icmp ne i8 " << c << ", 0\n";
    } else if (l.mir_ty.kind == MirTypeKind::Struct && l.mir_ty.structName &&
               r.mir_ty.kind == MirTypeKind::Struct) {
      struct_eq_needed_.insert(*l.mir_ty.structName);
      eq_reg = fresh_tmp("steq");
      fn_body_ << "  " << eq_reg << " = call i1 @__tysor_eq_"
               << sanitize_ident(*l.mir_ty.structName) << "(" << l.ll_ty << " "
               << l.reg << ", " << r.ll_ty << " " << r.reg << ")\n";
    } else if (l.mir_ty.kind == MirTypeKind::Float) {
      eq_reg = fresh_tmp("feq");
      fn_body_ << "  " << eq_reg << " = fcmp oeq double " << l.reg << ", "
               << r.reg << "\n";
    } else if (l.mir_ty.kind == MirTypeKind::Bool) {
      eq_reg = fresh_tmp("beq");
      fn_body_ << "  " << eq_reg << " = icmp eq i1 " << l.reg << ", " << r.reg
               << "\n";
    } else {
      eq_reg = fresh_tmp("ieq");
      fn_body_ << "  " << eq_reg << " = icmp eq " << l.ll_ty << " " << l.reg
               << ", " << r.reg << "\n";
    }
    if (negate) {
      std::string ne = fresh_tmp("ne");
      fn_body_ << "  " << ne << " = xor i1 " << eq_reg << ", true\n";
      eq_reg = ne;
    }
    if (release_operands) {
      emit_release_value(lhs_raw);
      emit_release_value(rhs_raw);
    }
    return ValueRef{eq_reg, "i1", MirType::boolType()};
  }

  ValueRef emit_binary(const MirBinaryExpr& b, const MirType& expr_ty) {
    if (b.op == MirBinaryOp::Not) {
      ValueRef v = emit_expr(b.lhs, MirType::boolType());
      std::string r = fresh_tmp("not");
      fn_body_ << "  " << r << " = xor i1 " << v.reg << ", true\n";
      return ValueRef{r, "i1", MirType::boolType()};
    }

    if (b.op == MirBinaryOp::And) {
      ValueRef l = emit_expr(b.lhs, MirType::boolType());
      const std::string lhs_bb = current_bb_;
      const std::string rhs_bb = fresh_label("and.rhs");
      const std::string end_bb = fresh_label("and.end");
      fn_body_ << "  br i1 " << l.reg << ", label %" << rhs_bb << ", label %"
               << end_bb << "\n";
      begin_block(rhs_bb);
      ValueRef r = emit_expr(b.rhs, MirType::boolType());
      const std::string rhs_end_bb = current_bb_;
      fn_body_ << "  br label %" << end_bb << "\n";
      begin_block(end_bb);
      std::string phi = fresh_tmp("and");
      fn_body_ << "  " << phi << " = phi i1 [ false, %" << lhs_bb << " ], [ "
               << r.reg << ", %" << rhs_end_bb << " ]\n";
      return ValueRef{phi, "i1", MirType::boolType()};
    }

    if (b.op == MirBinaryOp::Or) {
      ValueRef l = emit_expr(b.lhs, MirType::boolType());
      const std::string lhs_bb = current_bb_;
      const std::string rhs_bb = fresh_label("or.rhs");
      const std::string end_bb = fresh_label("or.end");
      fn_body_ << "  br i1 " << l.reg << ", label %" << end_bb << ", label %"
               << rhs_bb << "\n";
      begin_block(rhs_bb);
      ValueRef r = emit_expr(b.rhs, MirType::boolType());
      const std::string rhs_end_bb = current_bb_;
      fn_body_ << "  br label %" << end_bb << "\n";
      begin_block(end_bb);
      std::string phi = fresh_tmp("or");
      fn_body_ << "  " << phi << " = phi i1 [ true, %" << lhs_bb << " ], [ "
               << r.reg << ", %" << rhs_end_bb << " ]\n";
      return ValueRef{phi, "i1", MirType::boolType()};
    }

    ValueRef l = emit_expr(b.lhs, std::nullopt);
    ValueRef r = emit_expr(b.rhs, std::nullopt);
    if (error_) {
      return emit_zero_value(expr_ty);
    }

    if (b.op == MirBinaryOp::Eq || b.op == MirBinaryOp::NotEq) {
      return emit_eq_values(l, r, b.op == MirBinaryOp::NotEq, true);
    }

    if (l.mir_ty.kind == MirTypeKind::Tensor ||
        r.mir_ty.kind == MirTypeKind::Tensor) {
      const std::int32_t op_i32 = static_cast<std::int32_t>(b.op);
      std::string res = fresh_tmp("tbin");
      if (l.mir_ty.kind == MirTypeKind::Tensor &&
          r.mir_ty.kind == MirTypeKind::Tensor) {
        fn_body_ << "  " << res << " = call ptr @tysor_rt_tensor_binary(i32 "
                 << op_i32 << ", ptr " << l.reg << ", ptr " << r.reg << ")\n";
      } else if (l.mir_ty.kind == MirTypeKind::Tensor) {
        ValueRef rf = coerce_value(r, MirType::floatType());
        fn_body_ << "  " << res << " = call ptr @tysor_rt_tensor_scalar(i32 "
                 << op_i32 << ", ptr " << l.reg << ", double " << rf.reg
                 << ")\n";
      } else {
        ValueRef lf = coerce_value(l, MirType::floatType());
        fn_body_ << "  " << res << " = call ptr @tysor_rt_scalar_tensor(i32 "
                 << op_i32 << ", double " << lf.reg << ", ptr " << r.reg
                 << ")\n";
      }
      emit_release_value(l);
      emit_release_value(r);
      return ValueRef{res, "ptr", expr_ty};
    }

    if (l.mir_ty.kind == MirTypeKind::Str && r.mir_ty.kind == MirTypeKind::Str) {
      if (b.op == MirBinaryOp::Add) {
        std::string res = fresh_tmp("sadd");
        fn_body_ << "  " << res << " = call ptr @tysor_rt_str_concat(ptr "
                 << l.reg << ", ptr " << r.reg << ")\n";
        emit_release_value(l);
        emit_release_value(r);
        return ValueRef{res, "ptr", MirType::strType()};
      }
      std::string cmp = fresh_tmp("scmp");
      fn_body_ << "  " << cmp << " = call i32 @tysor_rt_str_cmp(ptr " << l.reg
               << ", ptr " << r.reg << ")\n";
      emit_release_value(l);
      emit_release_value(r);
      const char* pred = nullptr;
      switch (b.op) {
      case MirBinaryOp::Lt:
        pred = "slt";
        break;
      case MirBinaryOp::Gt:
        pred = "sgt";
        break;
      case MirBinaryOp::LtEq:
        pred = "sle";
        break;
      case MirBinaryOp::GtEq:
        pred = "sge";
        break;
      default:
        fail("Unsupported string binary operator");
        return emit_zero_value(expr_ty);
      }
      std::string res = fresh_tmp("scmpb");
      fn_body_ << "  " << res << " = icmp " << pred << " i32 " << cmp << ", 0\n";
      return ValueRef{res, "i1", MirType::boolType()};
    }

    if (l.mir_ty.kind == MirTypeKind::Int && r.mir_ty.kind == MirTypeKind::Int &&
        b.op != MirBinaryOp::Div) {
      switch (b.op) {
      case MirBinaryOp::Add: {
        std::string res = fresh_tmp("iadd");
        fn_body_ << "  " << res << " = add i64 " << l.reg << ", " << r.reg
                 << "\n";
        return ValueRef{res, "i64", MirType::intType()};
      }
      case MirBinaryOp::Sub: {
        std::string res = fresh_tmp("isub");
        fn_body_ << "  " << res << " = sub i64 " << l.reg << ", " << r.reg
                 << "\n";
        return ValueRef{res, "i64", MirType::intType()};
      }
      case MirBinaryOp::Mul: {
        std::string res = fresh_tmp("imul");
        fn_body_ << "  " << res << " = mul i64 " << l.reg << ", " << r.reg
                 << "\n";
        return ValueRef{res, "i64", MirType::intType()};
      }
      case MirBinaryOp::FloorDiv: {
        emit_div_zero_guard_i64(r.reg);
        std::string q = fresh_tmp("q");
        std::string rem = fresh_tmp("rem");
        std::string rem_nz = fresh_tmp("rnz");
        std::string x = fresh_tmp("x");
        std::string diff = fresh_tmp("ds");
        std::string adj = fresh_tmp("adj");
        std::string adj64 = fresh_tmp("adj64");
        std::string res = fresh_tmp("fdiv");
        fn_body_ << "  " << q << " = sdiv i64 " << l.reg << ", " << r.reg << "\n";
        fn_body_ << "  " << rem << " = srem i64 " << l.reg << ", " << r.reg
                 << "\n";
        fn_body_ << "  " << rem_nz << " = icmp ne i64 " << rem << ", 0\n";
        fn_body_ << "  " << x << " = xor i64 " << l.reg << ", " << r.reg << "\n";
        fn_body_ << "  " << diff << " = icmp slt i64 " << x << ", 0\n";
        fn_body_ << "  " << adj << " = and i1 " << rem_nz << ", " << diff
                 << "\n";
        fn_body_ << "  " << adj64 << " = zext i1 " << adj << " to i64\n";
        fn_body_ << "  " << res << " = sub i64 " << q << ", " << adj64 << "\n";
        return ValueRef{res, "i64", MirType::intType()};
      }
      case MirBinaryOp::Lt:
      case MirBinaryOp::Gt:
      case MirBinaryOp::LtEq:
      case MirBinaryOp::GtEq: {
        const char* pred = b.op == MirBinaryOp::Lt     ? "slt"
                           : b.op == MirBinaryOp::Gt   ? "sgt"
                           : b.op == MirBinaryOp::LtEq ? "sle"
                                                      : "sge";
        std::string res = fresh_tmp("icmp");
        fn_body_ << "  " << res << " = icmp " << pred << " i64 " << l.reg
                 << ", " << r.reg << "\n";
        return ValueRef{res, "i1", MirType::boolType()};
      }
      default:
        break;
      }
    }

    ValueRef lf = coerce_value(l, MirType::floatType());
    ValueRef rf = coerce_value(r, MirType::floatType());
    switch (b.op) {
    case MirBinaryOp::Add: {
      std::string res = fresh_tmp("fadd");
      fn_body_ << "  " << res << " = fadd double " << lf.reg << ", " << rf.reg
               << "\n";
      return ValueRef{res, "double", MirType::floatType()};
    }
    case MirBinaryOp::Sub: {
      std::string res = fresh_tmp("fsub");
      fn_body_ << "  " << res << " = fsub double " << lf.reg << ", " << rf.reg
               << "\n";
      return ValueRef{res, "double", MirType::floatType()};
    }
    case MirBinaryOp::Mul: {
      std::string res = fresh_tmp("fmul");
      fn_body_ << "  " << res << " = fmul double " << lf.reg << ", " << rf.reg
               << "\n";
      return ValueRef{res, "double", MirType::floatType()};
    }
    case MirBinaryOp::Div: {
      emit_div_zero_guard_f64(rf.reg);
      std::string res = fresh_tmp("fdiv");
      fn_body_ << "  " << res << " = fdiv double " << lf.reg << ", " << rf.reg
               << "\n";
      return ValueRef{res, "double", MirType::floatType()};
    }
    case MirBinaryOp::FloorDiv: {
      emit_div_zero_guard_f64(rf.reg);
      std::string q = fresh_tmp("fq");
      std::string res = fresh_tmp("ffloor");
      fn_body_ << "  " << q << " = fdiv double " << lf.reg << ", " << rf.reg
               << "\n";
      fn_body_ << "  " << res << " = call double @floor(double " << q << ")\n";
      return ValueRef{res, "double", MirType::floatType()};
    }
    case MirBinaryOp::Lt:
    case MirBinaryOp::Gt:
    case MirBinaryOp::LtEq:
    case MirBinaryOp::GtEq: {
      const char* pred = b.op == MirBinaryOp::Lt     ? "olt"
                         : b.op == MirBinaryOp::Gt   ? "ogt"
                         : b.op == MirBinaryOp::LtEq ? "ole"
                                                    : "oge";
      std::string res = fresh_tmp("fcmp");
      fn_body_ << "  " << res << " = fcmp " << pred << " double " << lf.reg
               << ", " << rf.reg << "\n";
      return ValueRef{res, "i1", MirType::boolType()};
    }
    default:
      fail("Unsupported binary operator in LLVM codegen");
      return emit_zero_value(expr_ty);
    }
  }

  void emit_print_value(const ValueRef& val) {
    switch (val.mir_ty.kind) {
    case MirTypeKind::Int:
      fn_body_ << "  call void @tysor_rt_print_i64(i64 " << val.reg << ")\n";
      break;
    case MirTypeKind::Float:
      fn_body_ << "  call void @tysor_rt_print_f64(double " << val.reg << ")\n";
      break;
    case MirTypeKind::Bool: {
      std::string z = fresh_tmp("pb");
      fn_body_ << "  " << z << " = zext i1 " << val.reg << " to i8\n";
      fn_body_ << "  call void @tysor_rt_print_bool(i8 " << z << ")\n";
      break;
    }
    case MirTypeKind::Str:
      fn_body_ << "  call void @tysor_rt_print_str(ptr " << val.reg << ")\n";
      break;
    case MirTypeKind::Tensor:
      fn_body_ << "  call void @tysor_rt_print_tensor(ptr " << val.reg << ")\n";
      break;
    case MirTypeKind::Enum: {
      if (val.mir_ty.enumName) {
        auto tbl_it = enum_table_globals_.find(*val.mir_ty.enumName);
        auto em_it = enums_.find(*val.mir_ty.enumName);
        if (tbl_it != enum_table_globals_.end() && em_it != enums_.end() &&
            !em_it->second.variants.empty()) {
          std::string ep = fresh_tmp("ep");
          std::string cs = fresh_tmp("ecs");
          fn_body_ << "  " << ep << " = getelementptr inbounds ["
                   << em_it->second.variants.size() << " x ptr], ptr "
                   << tbl_it->second << ", i32 0, i64 " << val.reg << "\n";
          fn_body_ << "  " << cs << " = load ptr, ptr " << ep << "\n";
          fn_body_ << "  call void @tysor_rt_print_cstr(ptr " << cs << ")\n";
          break;
        }
      }
      fn_body_ << "  call void @tysor_rt_print_i64(i64 " << val.reg << ")\n";
      break;
    }
    case MirTypeKind::None:
    case MirTypeKind::Unknown:
      fn_body_ << "  call void @tysor_rt_print_none()\n";
      break;
    case MirTypeKind::Struct: {
      if (val.mir_ty.structName && structs_.count(*val.mir_ty.structName)) {
        struct_print_needed_.insert(*val.mir_ty.structName);
        fn_body_ << "  call void @__tysor_print_"
                 << sanitize_ident(*val.mir_ty.structName) << "(" << val.ll_ty
                 << " " << val.reg << ")\n";
        break;
      }
      std::string label =
          "<struct " + val.mir_ty.structName.value_or("") + ">";
      std::string cs = intern_cstr(label);
      fn_body_ << "  call void @tysor_rt_print_cstr(ptr " << cs << ")\n";
      break;
    }
    case MirTypeKind::List: {
      std::string open = intern_cstr("[");
      std::string close = intern_cstr("]");
      std::string sep = intern_cstr(", ");
      fn_body_ << "  call void @tysor_rt_print_cstr(ptr " << open << ")\n";
      std::string n = fresh_tmp("plen");
      fn_body_ << "  " << n << " = call i64 @tysor_rt_list_len(ptr " << val.reg
               << ")\n";
      std::string i_slot = fresh_tmp("pi.slot");
      fn_allocas_ << "  " << i_slot << " = alloca i64\n";
      fn_body_ << "  store i64 0, ptr " << i_slot << "\n";
      std::string cond_bb = fresh_label("pl.cond");
      std::string body_bb = fresh_label("pl.body");
      std::string sep_bb = fresh_label("pl.sep");
      std::string elem_bb = fresh_label("pl.elem");
      std::string end_bb = fresh_label("pl.end");
      fn_body_ << "  br label %" << cond_bb << "\n";
      begin_block(cond_bb);
      std::string iv = fresh_tmp("pi");
      std::string cmp = fresh_tmp("pcmp");
      fn_body_ << "  " << iv << " = load i64, ptr " << i_slot << "\n";
      fn_body_ << "  " << cmp << " = icmp slt i64 " << iv << ", " << n << "\n";
      fn_body_ << "  br i1 " << cmp << ", label %" << body_bb << ", label %"
               << end_bb << "\n";
      begin_block(body_bb);
      std::string gt0 = fresh_tmp("pgt");
      fn_body_ << "  " << gt0 << " = icmp sgt i64 " << iv << ", 0\n";
      fn_body_ << "  br i1 " << gt0 << ", label %" << sep_bb << ", label %"
               << elem_bb << "\n";
      begin_block(sep_bb);
      fn_body_ << "  call void @tysor_rt_print_cstr(ptr " << sep << ")\n";
      fn_body_ << "  br label %" << elem_bb << "\n";
      begin_block(elem_bb);
      std::string raw = fresh_tmp("praw");
      fn_body_ << "  " << raw << " = call i64 @tysor_rt_list_get(ptr "
               << val.reg << ", i64 " << iv << ")\n";
      MirType elem_ty = !val.mir_ty.elements.empty() ? val.mir_ty.elements.front()
                                                   : MirType::intType();
      ValueRef ev = unpack_from_i64(raw, elem_ty, false);
      emit_print_value(ev);
      std::string next_i = fresh_tmp("pinext");
      fn_body_ << "  " << next_i << " = add i64 " << iv << ", 1\n";
      fn_body_ << "  store i64 " << next_i << ", ptr " << i_slot << "\n";
      fn_body_ << "  br label %" << cond_bb << "\n";
      begin_block(end_bb);
      fn_body_ << "  call void @tysor_rt_print_cstr(ptr " << close << ")\n";
      break;
    }
    case MirTypeKind::Tuple: {
      std::string open = intern_cstr("(");
      std::string close = intern_cstr(")");
      std::string sep = intern_cstr(", ");
      fn_body_ << "  call void @tysor_rt_print_cstr(ptr " << open << ")\n";
      for (std::size_t i = 0; i < val.mir_ty.elements.size(); ++i) {
        if (i > 0) {
          fn_body_ << "  call void @tysor_rt_print_cstr(ptr " << sep << ")\n";
        }
        std::string ety = ll_val_type(val.mir_ty.elements[i]);
        std::string ev = fresh_tmp("ptup");
        fn_body_ << "  " << ev << " = extractvalue " << val.ll_ty << " "
                 << val.reg << ", " << i << "\n";
        emit_print_value(ValueRef{ev, ety, val.mir_ty.elements[i]});
      }
      fn_body_ << "  call void @tysor_rt_print_cstr(ptr " << close << ")\n";
      break;
    }
    case MirTypeKind::Callable: {
      std::string cs = intern_cstr("<callable>");
      fn_body_ << "  call void @tysor_rt_print_cstr(ptr " << cs << ")\n";
      break;
    }
    }
  }

  std::string make_i64_dims_array(const std::vector<ValueRef>& dims) {
    std::string arr = fresh_tmp("dims");
    fn_allocas_ << "  " << arr << " = alloca [" << dims.size() << " x i64]\n";
    for (std::size_t i = 0; i < dims.size(); ++i) {
      std::string dp = fresh_tmp("dp");
      fn_body_ << "  " << dp << " = getelementptr inbounds [" << dims.size()
               << " x i64], ptr " << arr << ", i32 0, i64 " << i << "\n";
      fn_body_ << "  store i64 " << dims[i].reg << ", ptr " << dp << "\n";
    }
    return arr;
  }

  ValueRef emit_call(const MirCallExpr& call, const MirType& expr_ty) {
    // 1. User-defined function or layer.
    if (const CallableMeta* cm = find_callable(call.callee)) {
      std::vector<std::optional<ValueRef>> ordered(cm->params.size());
      std::size_t pos_idx = 0;
      for (const auto& arg : call.args) {
        std::optional<std::size_t> target_idx;
        if (arg.name) {
          for (std::size_t j = 0; j < cm->params.size(); ++j) {
            if (cm->params[j].first == *arg.name) {
              target_idx = j;
              break;
            }
          }
        } else {
          while (pos_idx < ordered.size() && ordered[pos_idx].has_value()) {
            ++pos_idx;
          }
          if (pos_idx < ordered.size()) {
            target_idx = pos_idx++;
          }
        }
        if (!target_idx) {
          fail("Invalid argument binding calling " + cm->name);
          return emit_zero_value(expr_ty);
        }
        ValueRef av = emit_expr(arg.value, cm->params[*target_idx].second);
        ordered[*target_idx] = std::move(av);
      }
      for (std::size_t j = 0; j < ordered.size(); ++j) {
        if (!ordered[j]) {
          fail("Missing argument calling " + cm->name);
          return emit_zero_value(expr_ty);
        }
      }
      std::string ll_ret = ll_ret_type(cm->return_type);
      std::string res_reg;
      if (ll_ret != "void") {
        res_reg = fresh_tmp("call");
        fn_body_ << "  " << res_reg << " = ";
      } else {
        fn_body_ << "  ";
      }
      fn_body_ << "call " << ll_ret << " @tysor_fn_" << sanitize_ident(cm->name)
               << "(";
      for (std::size_t j = 0; j < ordered.size(); ++j) {
        if (j > 0) {
          fn_body_ << ", ";
        }
        fn_body_ << ll_val_type(cm->params[j].second) << " "
                 << ordered[j]->reg;
      }
      fn_body_ << ")\n";
      if (ll_ret == "void") {
        return emit_zero_value(expr_ty);
      }
      return ValueRef{res_reg, ll_ret, cm->return_type};
    }

    // 2. Builtin ops.
    const std::optional<OpId> op_id = lookupOpId(call.callee);
    if (!op_id) {
      fail("Unsupported call in LLVM codegen: " + call.callee);
      return emit_zero_value(expr_ty);
    }

    const char* dtype_cstr =
        expr_ty.tensorDtype ? expr_ty.tensorDtype->c_str() : "float32";
    if (expr_ty.kind == MirTypeKind::Callable && expr_ty.callableReturn &&
        expr_ty.callableReturn->tensorDtype) {
      dtype_cstr = expr_ty.callableReturn->tensorDtype->c_str();
    }

    switch (*op_id) {
    case OpId::Print: {
      for (std::size_t i = 0; i < call.args.size(); ++i) {
        if (i > 0) {
          fn_body_ << "  call void @tysor_rt_print_space()\n";
        }
        ValueRef v = emit_expr(call.args[i].value, std::nullopt);
        emit_print_value(v);
        emit_release_value(v);
      }
      fn_body_ << "  call void @tysor_rt_print_nl()\n";
      return emit_zero_value(expr_ty);
    }
    case OpId::Len: {
      ValueRef v = emit_expr(call.args[0].value, std::nullopt);
      std::string r = fresh_tmp("len");
      if (v.mir_ty.kind == MirTypeKind::Str) {
        fn_body_ << "  " << r << " = call i64 @tysor_rt_str_len(ptr " << v.reg
                 << ")\n";
      } else {
        fn_body_ << "  " << r << " = call i64 @tysor_rt_list_len(ptr " << v.reg
                 << ")\n";
      }
      emit_release_value(v);
      return ValueRef{r, "i64", MirType::intType()};
    }
    case OpId::CharAt: {
      ValueRef s = emit_expr(call.args[0].value, MirType::strType());
      ValueRef idx = emit_expr(call.args[1].value, MirType::intType());
      std::string r = fresh_tmp("ch");
      fn_body_ << "  " << r << " = call ptr @tysor_rt_str_char_at(ptr " << s.reg
               << ", i64 " << idx.reg << ")\n";
      emit_release_value(s);
      return ValueRef{r, "ptr", MirType::strType()};
    }
    case OpId::Substr: {
      ValueRef s = emit_expr(call.args[0].value, MirType::strType());
      ValueRef st = emit_expr(call.args[1].value, MirType::intType());
      ValueRef cnt = emit_expr(call.args[2].value, MirType::intType());
      std::string r = fresh_tmp("sub");
      fn_body_ << "  " << r << " = call ptr @tysor_rt_str_substr(ptr " << s.reg
               << ", i64 " << st.reg << ", i64 " << cnt.reg << ")\n";
      emit_release_value(s);
      return ValueRef{r, "ptr", MirType::strType()};
    }
    case OpId::IntToStr: {
      ValueRef n = emit_expr(call.args[0].value, MirType::intType());
      std::string r = fresh_tmp("itos");
      fn_body_ << "  " << r << " = call ptr @tysor_rt_int_to_str(i64 " << n.reg
               << ")\n";
      return ValueRef{r, "ptr", MirType::strType()};
    }
    case OpId::ListGet: {
      ValueRef lst = emit_expr(call.args[0].value, std::nullopt);
      ValueRef idx = emit_expr(call.args[1].value, MirType::intType());
      std::string raw = fresh_tmp("lg");
      fn_body_ << "  " << raw << " = call i64 @tysor_rt_list_get(ptr "
               << lst.reg << ", i64 " << idx.reg << ")\n";
      MirType elem_ty = expr_ty;
      if ((elem_ty.kind == MirTypeKind::Unknown ||
           elem_ty.kind == MirTypeKind::None) &&
          !lst.mir_ty.elements.empty()) {
        elem_ty = lst.mir_ty.elements.front();
      }
      ValueRef res = unpack_from_i64(raw, elem_ty, true);
      emit_release_value(lst);
      return res;
    }
    case OpId::ListAppend: {
      ValueRef lst = emit_expr(call.args[0].value, std::nullopt);
      std::optional<MirType> elem_hint;
      if (!lst.mir_ty.elements.empty()) {
        elem_hint = lst.mir_ty.elements.front();
      }
      ValueRef item = emit_expr(call.args[1].value, elem_hint);
      ValueRef packed = pack_to_i64(item);
      std::string r = fresh_tmp("lapp");
      fn_body_ << "  " << r << " = call ptr @tysor_rt_list_append(ptr "
               << lst.reg << ", i64 " << packed.reg << ", i8 0)\n";
      emit_release_value(lst);
      return ValueRef{r, "ptr", expr_ty.kind == MirTypeKind::List ? expr_ty : lst.mir_ty};
    }
    case OpId::ListPop: {
      ValueRef lst = emit_expr(call.args[0].value, std::nullopt);
      std::string r = fresh_tmp("lpop");
      fn_body_ << "  " << r << " = call ptr @tysor_rt_list_pop(ptr " << lst.reg
               << ", i8 0)\n";
      emit_release_value(lst);
      return ValueRef{r, "ptr", expr_ty.kind == MirTypeKind::List ? expr_ty : lst.mir_ty};
    }
    case OpId::Tensor: {
      if (call.args.empty()) {
        fail("tensor() expects 1 argument");
        return emit_zero_value(expr_ty);
      }
      FlattenedTensorLiteral flat;
      if (auto err = flatten_tensor_literal(call.args[0].value, flat)) {
        fail(*err);
        return emit_zero_value(expr_ty);
      }
      // Check if all elements and dims are compile-time constants.
      std::vector<float> static_vals;
      static_vals.reserve(flat.leaves.size());
      bool all_const = true;
      for (MirExprPtr leaf : flat.leaves) {
        if (auto v = eval_static_number(leaf)) {
          static_vals.push_back(static_cast<float>(*v));
        } else {
          all_const = false;
          break;
        }
      }
      std::string dims_sym = "@.tdims." + std::to_string(const_counter_++);
      globals_ << dims_sym << " = private unnamed_addr constant ["
               << flat.dims.size() << " x i64] [ ";
      for (std::size_t i = 0; i < flat.dims.size(); ++i) {
        if (i > 0) {
          globals_ << ", ";
        }
        globals_ << "i64 " << flat.dims[i];
      }
      globals_ << " ]\n";

      std::string dtype_ptr = intern_cstr(dtype_cstr);
      if (all_const) {
        std::string data_sym = "@.tdata." + std::to_string(const_counter_++);
        globals_ << data_sym << " = private unnamed_addr constant ["
                 << static_vals.size() << " x float] [ ";
        for (std::size_t i = 0; i < static_vals.size(); ++i) {
          if (i > 0) {
            globals_ << ", ";
          }
          globals_ << "float " << format_float_ll(static_vals[i]);
        }
        globals_ << " ]\n";
        std::string r = fresh_tmp("tens");
        fn_body_ << "  " << r << " = call ptr @tysor_rt_tensor_from_data(i64 "
                 << flat.dims.size() << ", ptr " << dims_sym << ", ptr "
                 << data_sym << ", i64 " << static_vals.size() << ", ptr "
                 << dtype_ptr << ")\n";
        return ValueRef{r, "ptr", expr_ty};
      }
      std::string darr = fresh_tmp("tdarr");
      fn_allocas_ << "  " << darr << " = alloca [" << flat.leaves.size()
                  << " x float]\n";
      for (std::size_t i = 0; i < flat.leaves.size(); ++i) {
        ValueRef lv = emit_expr(flat.leaves[i], MirType::floatType());
        std::string f32 = fresh_tmp("f32");
        fn_body_ << "  " << f32 << " = fptrunc double " << lv.reg
                 << " to float\n";
        std::string fp = fresh_tmp("tp");
        fn_body_ << "  " << fp << " = getelementptr inbounds ["
                 << flat.leaves.size() << " x float], ptr " << darr
                 << ", i32 0, i64 " << i << "\n";
        fn_body_ << "  store float " << f32 << ", ptr " << fp << "\n";
      }
      std::string r = fresh_tmp("tens");
      fn_body_ << "  " << r << " = call ptr @tysor_rt_tensor_from_data(i64 "
               << flat.dims.size() << ", ptr " << dims_sym << ", ptr " << darr
               << ", i64 " << flat.leaves.size() << ", ptr " << dtype_ptr
               << ")\n";
      return ValueRef{r, "ptr", expr_ty};
    }
    case OpId::Zeros:
    case OpId::Ones:
    case OpId::Randn: {
      std::vector<ValueRef> dims;
      dims.reserve(call.args.size());
      for (const auto& arg : call.args) {
        dims.push_back(emit_expr(arg.value, MirType::intType()));
      }
      std::string dims_arr = make_i64_dims_array(dims);
      std::string dtype_ptr = intern_cstr(dtype_cstr);
      const char* callee = *op_id == OpId::Zeros ? "@tysor_rt_tensor_zeros"
                           : *op_id == OpId::Ones ? "@tysor_rt_tensor_ones"
                                                  : "@tysor_rt_tensor_randn";
      std::string r = fresh_tmp("tfill");
      fn_body_ << "  " << r << " = call ptr " << callee << "(i64 "
               << dims.size() << ", ptr " << dims_arr << ", ptr " << dtype_ptr
               << ")\n";
      return ValueRef{r, "ptr", expr_ty};
    }
    case OpId::Matmul:
    case OpId::MatmulRelu: {
      ValueRef lhs = emit_expr(call.args[0].value, std::nullopt);
      ValueRef rhs = emit_expr(call.args[1].value, std::nullopt);
      std::string r = fresh_tmp("mm");
      fn_body_ << "  " << r << " = call ptr "
               << (*op_id == OpId::Matmul ? "@tysor_rt_tensor_matmul"
                                          : "@tysor_rt_tensor_matmul_relu")
               << "(ptr " << lhs.reg << ", ptr " << rhs.reg << ")\n";
      emit_release_value(lhs);
      emit_release_value(rhs);
      return ValueRef{r, "ptr", expr_ty};
    }
    case OpId::Scale: {
      ValueRef t = emit_expr(call.args[0].value, std::nullopt);
      ValueRef s = emit_expr(call.args[1].value, MirType::floatType());
      std::string r = fresh_tmp("scl");
      fn_body_ << "  " << r << " = call ptr @tysor_rt_tensor_scale(ptr "
               << t.reg << ", double " << s.reg << ")\n";
      emit_release_value(t);
      return ValueRef{r, "ptr", expr_ty};
    }
    case OpId::Relu:
    case OpId::Silu:
    case OpId::Gelu:
    case OpId::Tanh:
    case OpId::Sigmoid:
    case OpId::Softmax:
    case OpId::Transpose:
    case OpId::Sqrt:
    case OpId::Rsqrt:
    case OpId::FlattenHeads:
    case OpId::CausalMask: {
      if (call.args.empty()) {
        // Callable constructor e.g. SiLU(), Softmax(), etc.
        std::string op_cstr = intern_cstr(call.callee);
        std::string r = fresh_tmp("act");
        fn_body_ << "  " << r << " = call ptr @tysor_rt_make_activation(ptr "
                 << op_cstr << ", double 0.0)\n";
        return ValueRef{r, "ptr", expr_ty};
      }
      const char* op_name = nullptr;
      switch (*op_id) {
      case OpId::Relu:
        op_name = "relu";
        break;
      case OpId::Silu:
        op_name = "silu";
        break;
      case OpId::Gelu:
        op_name = "gelu";
        break;
      case OpId::Tanh:
        op_name = "tanh";
        break;
      case OpId::Sigmoid:
        op_name = "sigmoid";
        break;
      case OpId::Softmax:
        op_name = "softmax";
        break;
      case OpId::Transpose:
        op_name = "transpose";
        break;
      case OpId::Sqrt:
        op_name = "sqrt";
        break;
      case OpId::Rsqrt:
        op_name = "rsqrt";
        break;
      case OpId::FlattenHeads:
        op_name = "flatten_heads";
        break;
      case OpId::CausalMask:
        op_name = "causal_mask";
        break;
      default:
        op_name = "";
      }
      ValueRef t = emit_expr(call.args[0].value, std::nullopt);
      std::string op_cstr = intern_cstr(op_name);
      std::string r = fresh_tmp("tu");
      fn_body_ << "  " << r << " = call ptr @tysor_rt_tensor_unary_op(ptr "
               << op_cstr << ", ptr " << t.reg << ")\n";
      emit_release_value(t);
      return ValueRef{r, "ptr", expr_ty};
    }
    case OpId::RmsNormCall:
    case OpId::RmsNorm: {
      if (call.args.size() < 2) {
        fail("rms_norm() expects 2 arguments");
        return emit_zero_value(expr_ty);
      }
      ValueRef t = emit_expr(call.args[0].value, std::nullopt);
      ValueRef hidden = emit_expr(call.args[1].value, MirType::intType());
      std::string r = fresh_tmp("rms");
      fn_body_ << "  " << r << " = call ptr @tysor_rt_tensor_rms_norm(ptr "
               << t.reg << ", i64 " << hidden.reg << ")\n";
      emit_release_value(t);
      return ValueRef{r, "ptr", expr_ty};
    }
    case OpId::CrossEntropy: {
      ValueRef logits = emit_expr(call.args[0].value, std::nullopt);
      ValueRef target = emit_expr(call.args[1].value, std::nullopt);
      std::string r = fresh_tmp("ce");
      fn_body_ << "  " << r << " = call ptr @tysor_rt_tensor_cross_entropy(ptr "
               << logits.reg << ", ptr " << target.reg << ")\n";
      emit_release_value(logits);
      emit_release_value(target);
      return ValueRef{r, "ptr", expr_ty};
    }
    case OpId::Sum:
    case OpId::Mean: {
      ValueRef t = emit_expr(call.args[0].value, std::nullopt);
      std::string has_axis = call.args.size() > 1 ? "1" : "0";
      std::string axis_reg = "0";
      if (call.args.size() > 1) {
        axis_reg = emit_expr(call.args[1].value, MirType::intType()).reg;
      }
      const char* callee = *op_id == OpId::Sum ? "@tysor_rt_tensor_sum"
                                               : "@tysor_rt_tensor_mean";
      std::string r = fresh_tmp("red");
      fn_body_ << "  " << r << " = call ptr " << callee << "(ptr " << t.reg
               << ", i8 " << has_axis << ", i64 " << axis_reg << ")\n";
      emit_release_value(t);
      return ValueRef{r, "ptr", expr_ty};
    }
    case OpId::Reshape: {
      ValueRef t = emit_expr(call.args[0].value, std::nullopt);
      std::vector<ValueRef> dims;
      for (std::size_t i = 1; i < call.args.size(); ++i) {
        dims.push_back(emit_expr(call.args[i].value, MirType::intType()));
      }
      std::string dims_arr = make_i64_dims_array(dims);
      std::string r = fresh_tmp("rsh");
      fn_body_ << "  " << r << " = call ptr @tysor_rt_tensor_reshape(ptr "
               << t.reg << ", i64 " << dims.size() << ", ptr " << dims_arr
               << ")\n";
      emit_release_value(t);
      return ValueRef{r, "ptr", expr_ty};
    }
    case OpId::RepeatKv: {
      ValueRef t = emit_expr(call.args[0].value, std::nullopt);
      ValueRef rep = emit_expr(call.args[1].value, MirType::intType());
      std::string r = fresh_tmp("rkv");
      fn_body_ << "  " << r << " = call ptr @tysor_rt_tensor_repeat_kv(ptr "
               << t.reg << ", i64 " << rep.reg << ")\n";
      emit_release_value(t);
      return ValueRef{r, "ptr", expr_ty};
    }
    case OpId::Rope: {
      ValueRef t = emit_expr(call.args[0].value, std::nullopt);
      ValueRef hdim = emit_expr(call.args[1].value, MirType::intType());
      ValueRef theta = emit_expr(call.args[2].value, MirType::floatType());
      std::string r = fresh_tmp("rope");
      fn_body_ << "  " << r << " = call ptr @tysor_rt_tensor_rope(ptr " << t.reg
               << ", i64 " << hdim.reg << ", double " << theta.reg << ")\n";
      emit_release_value(t);
      return ValueRef{r, "ptr", expr_ty};
    }
    case OpId::Linear: {
      std::optional<ValueRef> in_f;
      std::optional<ValueRef> out_f;
      std::optional<ValueRef> with_bias;
      std::vector<ValueRef> pos;
      for (const auto& a : call.args) {
        if (a.name) {
          if (*a.name == "in_features" || *a.name == "in") {
            in_f = emit_expr(a.value, MirType::intType());
          } else if (*a.name == "out_features" || *a.name == "out") {
            out_f = emit_expr(a.value, MirType::intType());
          } else if (*a.name == "bias" || *a.name == "with_bias") {
            with_bias = emit_expr(a.value, MirType::boolType());
          }
        } else {
          pos.push_back(emit_expr(a.value, std::nullopt));
        }
      }
      if (!out_f && pos.size() == 1 && !in_f) {
        out_f = coerce_value(pos[0], MirType::intType());
      } else if (pos.size() >= 2 && !in_f && !out_f) {
        in_f = coerce_value(pos[0], MirType::intType());
        out_f = coerce_value(pos[1], MirType::intType());
        if (pos.size() >= 3 && !with_bias) {
          with_bias = coerce_value(pos[2], MirType::boolType());
        }
      } else if (!out_f && pos.size() == 1 && in_f) {
        out_f = coerce_value(pos[0], MirType::intType());
      }
      std::string bias_i8 = "1";
      if (with_bias) {
        std::string b8 = fresh_tmp("bz");
        fn_body_ << "  " << b8 << " = zext i1 " << with_bias->reg << " to i8\n";
        bias_i8 = b8;
      }
      std::string dtype_ptr = intern_cstr(dtype_cstr);
      std::string r = fresh_tmp("lin");
      fn_body_ << "  " << r << " = call ptr @tysor_rt_make_linear(i8 "
               << (in_f ? "1" : "0") << ", i64 " << (in_f ? in_f->reg : "0")
               << ", i64 " << (out_f ? out_f->reg : "1") << ", i8 " << bias_i8
               << ", ptr " << dtype_ptr << ")\n";
      return ValueRef{r, "ptr", expr_ty};
    }
    case OpId::Embedding: {
      ValueRef n = emit_expr(call.args[0].value, MirType::intType());
      ValueRef d = emit_expr(call.args[1].value, MirType::intType());
      std::string dtype_ptr = intern_cstr(dtype_cstr);
      std::string r = fresh_tmp("emb");
      fn_body_ << "  " << r << " = call ptr @tysor_rt_make_embedding(i64 "
               << n.reg << ", i64 " << d.reg << ", ptr " << dtype_ptr << ")\n";
      return ValueRef{r, "ptr", expr_ty};
    }
    case OpId::Dropout: {
      ValueRef prob = emit_expr(call.args[0].value, MirType::floatType());
      std::string op_cstr = intern_cstr("Dropout");
      std::string r = fresh_tmp("drop");
      fn_body_ << "  " << r << " = call ptr @tysor_rt_make_activation(ptr "
               << op_cstr << ", double " << prob.reg << ")\n";
      return ValueRef{r, "ptr", expr_ty};
    }
    }
    fail("Unhandled builtin in LLVM codegen: " + call.callee);
    return emit_zero_value(expr_ty);
  }

  ValueRef emit_expr(MirExprPtr expr, const std::optional<MirType>& expected) {
    if (error_) {
      return emit_zero_value(expected.value_or(MirType::intType()));
    }
    if (expr == nullptr) {
      return emit_zero_value(expected.value_or(MirType::none()));
    }

    ValueRef out = [&]() -> ValueRef {
      if (const auto* c = std::get_if<MirConstantExpr>(&expr->kind)) {
        return emit_constant(*c, expr->type);
      }
      if (const auto* v = std::get_if<MirVarExpr>(&expr->kind)) {
        auto slot = lookup_slot(v->symbol);
        if (!slot) {
          fail("Undefined variable in LLVM codegen: " + v->symbol);
          return emit_zero_value(expr->type);
        }
        std::string r = fresh_tmp("v");
        fn_body_ << "  " << r << " = load " << slot->ll_ty << ", ptr "
                 << slot->ptr_reg << "\n";
        ValueRef loaded{r, slot->ll_ty, slot->mir_ty};
        emit_retain_value(loaded);
        return loaded;
      }
      if (const auto* call = std::get_if<MirCallExpr>(&expr->kind)) {
        return emit_call(*call, expr->type);
      }
      if (const auto* app = std::get_if<MirApplyExpr>(&expr->kind)) {
        ValueRef callee = emit_expr(app->callee, std::nullopt);
        if (app->args.empty()) {
          emit_release_value(callee);
          fail("Apply expression requires at least 1 argument");
          return emit_zero_value(expr->type);
        }
        ValueRef t = emit_expr(app->args[0].value, std::nullopt);
        std::string dtype_ptr =
            intern_cstr(expr->type.tensorDtype ? expr->type.tensorDtype->c_str()
                                               : "");
        std::string r = fresh_tmp("app");
        fn_body_ << "  " << r << " = call ptr @tysor_rt_apply(ptr " << callee.reg
                 << ", ptr " << t.reg << ", ptr " << dtype_ptr << ")\n";
        emit_release_value(callee);
        emit_release_value(t);
        return ValueRef{r, "ptr", expr->type};
      }
      if (const auto* tup = std::get_if<MirTupleExpr>(&expr->kind)) {
        std::string ty = ll_val_type(expr->type);
        std::string cur = "zeroinitializer";
        for (std::size_t i = 0; i < tup->elements.size(); ++i) {
          std::optional<MirType> ety;
          if (i < expr->type.elements.size()) {
            ety = expr->type.elements[i];
          }
          ValueRef ev = emit_expr(tup->elements[i], ety);
          std::string next = fresh_tmp("tup");
          fn_body_ << "  " << next << " = insertvalue " << ty << " " << cur
                   << ", " << ev.ll_ty << " " << ev.reg << ", " << i << "\n";
          cur = next;
        }
        return ValueRef{cur, ty, expr->type};
      }
      if (const auto* lst = std::get_if<MirListExpr>(&expr->kind)) {
        auto [ret_cb, rel_cb] = list_callbacks(expr->type);
        if (lst->elements.empty()) {
          std::string r = fresh_tmp("lst");
          fn_body_ << "  " << r
                   << " = call ptr @tysor_rt_list_new_typed(ptr null, i64 0, "
                   << ret_cb << ", " << rel_cb << ")\n";
          return ValueRef{r, "ptr", expr->type};
        }
        std::optional<MirType> elem_ty;
        if (!expr->type.elements.empty()) {
          elem_ty = expr->type.elements.front();
        }
        std::string arr = fresh_tmp("larr");
        fn_allocas_ << "  " << arr << " = alloca [" << lst->elements.size()
                    << " x i64]\n";
        for (std::size_t i = 0; i < lst->elements.size(); ++i) {
          ValueRef ev = emit_expr(lst->elements[i], elem_ty);
          ValueRef packed = pack_to_i64(ev);
          std::string ep = fresh_tmp("lep");
          fn_body_ << "  " << ep << " = getelementptr inbounds ["
                   << lst->elements.size() << " x i64], ptr " << arr
                   << ", i32 0, i64 " << i << "\n";
          fn_body_ << "  store i64 " << packed.reg << ", ptr " << ep << "\n";
        }
        std::string r = fresh_tmp("lst");
        fn_body_ << "  " << r << " = call ptr @tysor_rt_list_new_typed(ptr "
                 << arr << ", i64 " << lst->elements.size() << ", " << ret_cb
                 << ", " << rel_cb << ")\n";
        return ValueRef{r, "ptr", expr->type};
      }
      if (const auto* bin = std::get_if<MirBinaryExpr>(&expr->kind)) {
        return emit_binary(*bin, expr->type);
      }
      if (const auto* ite = std::get_if<MirIfThenElseExpr>(&expr->kind)) {
        ValueRef cond = emit_expr(ite->condition, MirType::boolType());
        const std::string then_bb = fresh_label("ite.then");
        const std::string else_bb = fresh_label("ite.else");
        const std::string merge_bb = fresh_label("ite.end");
        fn_body_ << "  br i1 " << cond.reg << ", label %" << then_bb
                 << ", label %" << else_bb << "\n";

        begin_block(then_bb);
        ValueRef tv = emit_expr(ite->thenExpr, expr->type);
        const std::string then_end_bb = current_bb_;
        fn_body_ << "  br label %" << merge_bb << "\n";

        begin_block(else_bb);
        ValueRef fv = emit_expr(ite->elseExpr, expr->type);
        const std::string else_end_bb = current_bb_;
        fn_body_ << "  br label %" << merge_bb << "\n";

        begin_block(merge_bb);
        std::string r = fresh_tmp("ite");
        std::string ll_ty = ll_val_type(expr->type);
        fn_body_ << "  " << r << " = phi " << ll_ty << " [ " << tv.reg << ", %"
                 << then_end_bb << " ], [ " << fv.reg << ", %" << else_end_bb
                 << " ]\n";
        return ValueRef{r, ll_ty, expr->type};
      }
      if (const auto* con = std::get_if<MirConstructExpr>(&expr->kind)) {
        auto sm_it = structs_.find(con->structName);
        if (sm_it == structs_.end()) {
          fail("Unknown struct in construct: " + con->structName);
          return emit_zero_value(expr->type);
        }
        const StructMeta& sm = sm_it->second;
        std::unordered_map<std::string, MirExprPtr> provided;
        for (const auto& [fname, fval] : con->fields) {
          provided[fname] = fval;
        }
        std::string cur = "zeroinitializer";
        for (std::size_t i = 0; i < sm.decl->fields.size(); ++i) {
          const auto& fd = sm.decl->fields[i];
          MirExprPtr fexpr = fd.defaultValue;
          auto pit = provided.find(fd.name);
          if (pit != provided.end()) {
            fexpr = pit->second;
          }
          ValueRef fv = fexpr != nullptr ? emit_expr(fexpr, fd.type)
                                         : emit_zero_value(fd.type);
          std::string next = fresh_tmp("st");
          fn_body_ << "  " << next << " = insertvalue " << sm.ll_name << " "
                   << cur << ", " << fv.ll_ty << " " << fv.reg << ", " << i
                   << "\n";
          cur = next;
        }
        return ValueRef{cur, sm.ll_name, expr->type};
      }
      if (const auto* fa = std::get_if<MirFieldAccessExpr>(&expr->kind)) {
        ValueRef obj = emit_expr(fa->object, std::nullopt);
        if (obj.mir_ty.kind != MirTypeKind::Struct || !obj.mir_ty.structName) {
          fail("Field access on non-struct value");
          return emit_zero_value(expr->type);
        }
        auto sm_it = structs_.find(*obj.mir_ty.structName);
        if (sm_it == structs_.end()) {
          fail("Unknown struct in field access: " + *obj.mir_ty.structName);
          return emit_zero_value(expr->type);
        }
        const StructMeta& sm = sm_it->second;
        auto fi_it = sm.field_indices.find(fa->fieldName);
        if (fi_it == sm.field_indices.end()) {
          fail("Unknown field '" + fa->fieldName + "' on struct " +
               sm.decl->name);
          return emit_zero_value(expr->type);
        }
        std::size_t idx = fi_it->second;
        const MirType& fty = sm.decl->fields[idx].type;
        std::string r = fresh_tmp("fld");
        fn_body_ << "  " << r << " = extractvalue " << sm.ll_name << " "
                 << obj.reg << ", " << idx << "\n";
        ValueRef out_fld{r, ll_val_type(fty), fty};
        if (type_has_handles(obj.mir_ty)) {
          emit_retain_value(out_fld);
          emit_release_value(obj);
        }
        return out_fld;
      }
      return emit_zero_value(expr->type);
    }();

    if (expected) {
      out = coerce_value(out, *expected);
    }
    return out;
  }

  void emit_main(
      const CallableMeta& entry,
      const std::map<std::string, std::vector<std::int64_t>>& tensor_shapes) {
    reset_fn_state(MirType::intType());
    begin_block("start");
    fn_body_ << "  call void @tysor_rt_init()\n";
    if (!module_.globals.empty()) {
      fn_body_ << "  call void @__tysor_init_globals()\n";
    }

    std::vector<ValueRef> args;
    for (const auto& [pname, ptype] : entry.params) {
      if (ptype.kind == MirTypeKind::Tensor) {
        std::vector<std::int64_t> dims;
        auto it = tensor_shapes.find(pname);
        if (it != tensor_shapes.end() && !it->second.empty()) {
          dims = it->second;
        } else if (ptype.tensorShapeExpr) {
          if (auto parsed = parse_shape_expr(*ptype.tensorShapeExpr)) {
            dims = *parsed;
          }
        }
        if (dims.empty()) {
          dims = {1, 1};
        }
        std::string dsym = "@.entry_dims." + std::to_string(const_counter_++);
        globals_ << dsym << " = private unnamed_addr constant [" << dims.size()
                 << " x i64] [ ";
        for (std::size_t i = 0; i < dims.size(); ++i) {
          if (i > 0) {
            globals_ << ", ";
          }
          globals_ << "i64 " << dims[i];
        }
        globals_ << " ]\n";
        std::string dtype_ptr =
            intern_cstr(ptype.tensorDtype ? *ptype.tensorDtype : "float32");
        std::string r = fresh_tmp("in");
        fn_body_ << "  " << r << " = call ptr @tysor_rt_tensor_synthetic(i64 "
                 << dims.size() << ", ptr " << dsym << ", ptr " << dtype_ptr
                 << ")\n";
        args.push_back(ValueRef{r, "ptr", ptype});
      } else {
        args.push_back(emit_zero_value(ptype));
      }
    }

    std::string ret_ll = ll_ret_type(entry.return_type);
    std::string res_reg;
    if (ret_ll != "void") {
      res_reg = fresh_tmp("ret");
      fn_body_ << "  " << res_reg << " = ";
    } else {
      fn_body_ << "  ";
    }
    fn_body_ << "call " << ret_ll << " @tysor_fn_"
             << sanitize_ident(entry.name) << "(";
    for (std::size_t i = 0; i < args.size(); ++i) {
      if (i > 0) {
        fn_body_ << ", ";
      }
      fn_body_ << args[i].ll_ty << " " << args[i].reg;
    }
    fn_body_ << ")\n";

    if (ret_ll != "void") {
      switch (entry.return_type.kind) {
      case MirTypeKind::Int:
        fn_body_ << "  call void @tysor_rt_print_result_i64(i64 " << res_reg
                 << ")\n";
        break;
      case MirTypeKind::Float:
        fn_body_ << "  call void @tysor_rt_print_result_f64(double " << res_reg
                 << ")\n";
        break;
      case MirTypeKind::Bool: {
        std::string z = fresh_tmp("rb");
        fn_body_ << "  " << z << " = zext i1 " << res_reg << " to i8\n";
        fn_body_ << "  call void @tysor_rt_print_result_bool(i8 " << z
                 << ")\n";
        break;
      }
      case MirTypeKind::Str:
        fn_body_ << "  call void @tysor_rt_print_result_str(ptr " << res_reg
                 << ")\n";
        break;
      case MirTypeKind::Tensor:
        fn_body_ << "  call void @tysor_rt_print_result_tensor(ptr " << res_reg
                 << ")\n";
        break;
      case MirTypeKind::Enum: {
        if (entry.return_type.enumName) {
          auto tbl_it = enum_table_globals_.find(*entry.return_type.enumName);
          auto em_it = enums_.find(*entry.return_type.enumName);
          if (tbl_it != enum_table_globals_.end() && em_it != enums_.end() &&
              !em_it->second.variants.empty()) {
            std::string eq = intern_cstr("\n--- Execution Output ---\nvalue=");
            std::string footer = intern_cstr("\n------------------------\n");
            std::string ep = fresh_tmp("ep");
            std::string cs = fresh_tmp("ecs");
            fn_body_ << "  " << ep << " = getelementptr inbounds ["
                     << em_it->second.variants.size() << " x ptr], ptr "
                     << tbl_it->second << ", i32 0, i64 " << res_reg << "\n";
            fn_body_ << "  " << cs << " = load ptr, ptr " << ep << "\n";
            fn_body_ << "  call void @tysor_rt_print_cstr(ptr " << eq << ")\n";
            fn_body_ << "  call void @tysor_rt_print_cstr(ptr " << cs << ")\n";
            fn_body_ << "  call void @tysor_rt_print_cstr(ptr " << footer
                     << ")\n";
            break;
          }
        }
        fn_body_ << "  call void @tysor_rt_print_result_i64(i64 " << res_reg
                 << ")\n";
        break;
      }
      case MirTypeKind::Struct:
      case MirTypeKind::List:
      case MirTypeKind::Tuple: {
        std::string hdr = intern_cstr("\n--- Execution Output ---\nvalue=");
        std::string ftr = intern_cstr("\n------------------------\n");
        fn_body_ << "  call void @tysor_rt_print_cstr(ptr " << hdr << ")\n";
        emit_print_value(ValueRef{res_reg, ret_ll, entry.return_type});
        fn_body_ << "  call void @tysor_rt_print_cstr(ptr " << ftr << ")\n";
        break;
      }
      default:
        break;
      }
      emit_release_value(ValueRef{res_reg, ret_ll, entry.return_type});
    }

    for (const auto& [gname, gslot] : global_slots_) {
      (void)gname;
      if (!type_has_handles(gslot.mir_ty)) {
        continue;
      }
      std::string gv = fresh_tmp("grel");
      fn_body_ << "  " << gv << " = load " << gslot.ll_ty << ", ptr "
               << gslot.ptr_reg << "\n";
      emit_release_value(ValueRef{gv, gslot.ll_ty, gslot.mir_ty});
    }

    fn_body_ << "  call void @tysor_rt_shutdown()\n";
    fn_body_ << "  ret i32 0\n";

    funcs_ << "define i32 @main() {\nentry:\n"
           << fn_allocas_.str() << "  br label %start\n"
           << fn_body_.str() << "}\n";
  }
};

std::optional<std::filesystem::path> current_executable_dir() {
#if defined(__APPLE__)
  std::uint32_t size = 0;
  _NSGetExecutablePath(nullptr, &size);
  if (size > 0) {
    std::string buf(size, '\0');
    if (_NSGetExecutablePath(buf.data(), &size) == 0) {
      return std::filesystem::weakly_canonical(buf.c_str()).parent_path();
    }
  }
#elif defined(__linux__)
  std::error_code ec;
  auto p = std::filesystem::read_symlink("/proc/self/exe", ec);
  if (!ec && !p.empty()) {
    return p.parent_path();
  }
#endif
  return std::nullopt;
}

std::optional<std::pair<std::filesystem::path, std::filesystem::path>>
find_runtime_archives() {
  std::vector<std::filesystem::path> candidates;
  if (auto exe_dir = current_executable_dir()) {
    candidates.push_back(*exe_dir);
    candidates.push_back(exe_dir->parent_path());
  }
  candidates.push_back(std::filesystem::current_path() / "build_release");
  candidates.push_back(std::filesystem::current_path() / "build");
  candidates.push_back(std::filesystem::current_path());

  for (const auto& dir : candidates) {
    auto cpu = dir / "libtysor_cpu_forward.a";
    auto fe = dir / "libtysor_frontend.a";
    std::error_code ec;
    if (std::filesystem::exists(cpu, ec) && std::filesystem::exists(fe, ec)) {
      return std::make_pair(cpu, fe);
    }
  }
  return std::nullopt;
}

struct TempFileGuard {
  std::vector<std::filesystem::path> paths;
  ~TempFileGuard() {
    std::error_code ec;
    for (const auto& p : paths) {
      std::filesystem::remove(p, ec);
    }
  }
};

std::variant<int, Diagnostic>
run_subprocess(const std::vector<std::string>& args) {
#if defined(__unix__) || defined(__APPLE__)
  std::cout.flush();
  std::cerr.flush();

  std::vector<char*> c_args;
  c_args.reserve(args.size() + 1);
  for (const auto& a : args) {
    c_args.push_back(const_cast<char*>(a.c_str()));
  }
  c_args.push_back(nullptr);

  pid_t pid = ::fork();
  if (pid < 0) {
    return Diagnostic::error(DiagnosticCode::BackendError,
                             "Failed to fork subprocess for LLVM execution");
  }
  if (pid == 0) {
    ::execvp(c_args[0], c_args.data());
    ::_exit(127);
  }
  int status = 0;
  if (::waitpid(pid, &status, 0) < 0) {
    return Diagnostic::error(DiagnosticCode::BackendError,
                             "Failed waiting for LLVM subprocess");
  }
  if (WIFEXITED(status)) {
    return WEXITSTATUS(status);
  }
  if (WIFSIGNALED(status)) {
    return 128 + WTERMSIG(status);
  }
  return 1;
#else
  (void)args;
  return Diagnostic::error(
      DiagnosticCode::BackendError,
      "LLVM backend execution is currently supported on POSIX hosts");
#endif
}

} // namespace

std::variant<std::string, Diagnostic> generate_llvm_ir(
    const MirModule& module,
    const std::string& entry_function,
    const std::map<std::string, std::vector<std::int64_t>>& tensor_shapes) {
  LlvmCodeGenerator gen(module);
  return gen.generate(entry_function, tensor_shapes);
}

std::optional<Diagnostic> compile_llvm_executable(
    const MirModule& module,
    const std::string& entry_function,
    const std::map<std::string, std::vector<std::int64_t>>& tensor_shapes,
    const std::string& output_binary_path) {
  auto ir_res = generate_llvm_ir(module, entry_function, tensor_shapes);
  if (const auto* diag = std::get_if<Diagnostic>(&ir_res)) {
    return *diag;
  }
  auto archives = find_runtime_archives();
  if (!archives) {
    return Diagnostic::error(
        DiagnosticCode::BackendError,
        "Could not locate libtysor_cpu_forward.a / libtysor_frontend.a to "
        "link LLVM binary");
  }

  static std::atomic<std::uint64_t> counter{0};
  const std::uint64_t seq = counter.fetch_add(1);
#if defined(__unix__) || defined(__APPLE__)
  const std::uint64_t pid = static_cast<std::uint64_t>(::getpid());
#else
  const std::uint64_t pid = 0;
#endif
  const std::string stem =
      "tysor_llvm_" + std::to_string(pid) + "_" + std::to_string(seq);
  const auto tmp_dir = std::filesystem::temp_directory_path();
  const auto ll_path = tmp_dir / (stem + ".ll");

  TempFileGuard cleanup{{ll_path}};
  {
    std::ofstream ofs(ll_path, std::ios::binary);
    if (!ofs) {
      return Diagnostic::error(DiagnosticCode::BackendError,
                               "Failed to write temporary LLVM IR file");
    }
    ofs << std::get<std::string>(ir_res);
  }

  std::vector<std::string> compile_args = {
      "c++",
      "-O3",
      "-Wno-override-module",
      "-x",
      "ir",
      ll_path.string(),
      "-x",
      "none",
      archives->first.string(),
      archives->second.string(),
#if defined(__APPLE__)
      "-framework",
      "Accelerate",
#endif
      "-lm",
      "-o",
      output_binary_path,
  };

  auto comp_res = run_subprocess(compile_args);
  if (const auto* diag = std::get_if<Diagnostic>(&comp_res)) {
    return *diag;
  }
  if (std::get<int>(comp_res) != 0) {
    return Diagnostic::error(DiagnosticCode::BackendError,
                             "LLVM AOT compilation via c++ failed (exit code " +
                                 std::to_string(std::get<int>(comp_res)) + ")");
  }
  return std::nullopt;
}

std::variant<int, Diagnostic> execute_llvm_module(
    const MirModule& module,
    const std::string& entry_function,
    const std::map<std::string, std::vector<std::int64_t>>& tensor_shapes) {
  static std::atomic<std::uint64_t> counter{0};
  const std::uint64_t seq = counter.fetch_add(1);
#if defined(__unix__) || defined(__APPLE__)
  const std::uint64_t pid = static_cast<std::uint64_t>(::getpid());
#else
  const std::uint64_t pid = 0;
#endif
  const auto exe_path =
      std::filesystem::temp_directory_path() /
      ("tysor_llvm_bin_" + std::to_string(pid) + "_" + std::to_string(seq) +
       ".out");
  TempFileGuard cleanup{{exe_path}};
  if (auto diag = compile_llvm_executable(module, entry_function, tensor_shapes,
                                          exe_path.string())) {
    return *diag;
  }
  return run_subprocess({exe_path.string()});
}
