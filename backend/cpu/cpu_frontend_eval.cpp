#include "cpu_forward_internal.h"
#include "graph_internal.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

namespace {

using namespace cpu_forward_detail;

constexpr std::size_t kMaxEvalDepth = 512;
constexpr std::size_t kMaxExecSteps = 10'000'000;

struct CallableView {
  std::string name;
  MirType return_type;
  const std::vector<std::pair<std::string, MirType>> *params = nullptr;
  const std::vector<MirStmt> *body = nullptr;
};

struct StructLayout {
  std::string name;
  std::shared_ptr<const std::vector<std::string>> field_order;
  std::unordered_map<std::string, std::size_t> field_index;
  std::unordered_map<std::string, MirType> field_types;
};

enum class OperandKind : std::uint8_t {
  Local,
  Temp,
  Global,
  Const,
};

struct Operand {
  OperandKind kind = OperandKind::Const;
  std::uint32_t index = 0;
};

enum class OpCode : std::uint8_t {
  Move,
  AssignGlobal,
  SetNone,
  Jump,
  JumpIfFalse,
  JumpIfTrue,
  StepCheck,
  LoopInit,
  LoopStep,
  Binary,
  Construct,
  GetField,
  SetField,
  MakeList,
  CallUser,
  CallBuiltin,
  CallTensorConst,
  CallTensorDyn,
  Apply,
  Return,
  ReturnNone,
  RuntimeError,
};

struct Instruction {
  OpCode opcode = OpCode::ReturnNone;
  std::uint8_t flag = 0;
  std::uint16_t count = 0;
  std::uint32_t dst = 0;
  std::uint32_t aux = 0;
  Operand a{};
  Operand b{};
};

struct FieldAccessInfo {
  std::int32_t field_idx = -1;
  std::string field_name;
};

struct SetFieldMeta {
  bool root_is_global = false;
  std::uint32_t root_slot = 0;
  std::vector<FieldAccessInfo> path;
  std::string root_name;
};

struct ConstructMeta {
  std::string type_name;
  std::shared_ptr<const std::vector<std::string>> field_order;
  std::uint32_t arg_start = 0;
  std::uint32_t arg_count = 0;
};

struct CallUserMeta {
  std::uint32_t fn_id = 0;
  std::uint32_t arg_start = 0;
  std::uint32_t arg_count = 0;
};

struct CallBuiltinMeta {
  OpId op_id = OpId::Relu;
  GraphNode node;
  GraphValue output;
  std::uint32_t arg_start = 0;
  std::uint32_t arg_count = 0;
  bool use_direct_ab = false;
  bool move_self_arg0 = false;
};

struct TensorConstMeta {
  std::vector<std::int64_t> shape;
  std::vector<float> flat_values;
  std::string dtype;
};

struct TensorDynMeta {
  std::vector<std::int64_t> shape;
  std::uint32_t arg_start = 0;
  std::uint32_t arg_count = 0;
  std::string dtype;
};

struct ApplyMeta {
  std::string result_dtype;
};

struct CompiledFunction {
  std::string name;
  MirType return_type;
  std::uint32_t param_count = 0;
  std::uint32_t total_slots = 0;
  std::vector<Instruction> code;
  std::vector<Operand> extra_operands;
  std::vector<FieldAccessInfo> field_accesses;
  std::vector<SetFieldMeta> set_fields;
  std::vector<ConstructMeta> constructs;
  std::vector<CallUserMeta> user_calls;
  std::vector<CallBuiltinMeta> builtin_calls;
  std::vector<TensorConstMeta> tensor_consts;
  std::vector<TensorDynMeta> tensor_dyns;
  std::vector<ApplyMeta> applies;
  std::vector<std::string> apply_dtypes;
  std::vector<std::string> errors;
  bool compiled = false;
  std::optional<Diagnostic> compile_error;
};

std::optional<std::size_t> find_field_index(const RuntimeStructStorage &storage,
                                            const std::string &name) {
  if (!storage.field_order) {
    return std::nullopt;
  }
  const auto &order = *storage.field_order;
  for (std::size_t i = 0; i < order.size(); ++i) {
    if (order[i] == name) {
      return i;
    }
  }
  return std::nullopt;
}

std::variant<bool, Diagnostic>
runtime_values_equal(const RuntimeValue &lhs, const RuntimeValue &rhs) {
  if (std::holds_alternative<std::monostate>(lhs) ||
      std::holds_alternative<std::monostate>(rhs)) {
    return std::holds_alternative<std::monostate>(lhs) &&
           std::holds_alternative<std::monostate>(rhs);
  }
  if (std::holds_alternative<bool>(lhs) && std::holds_alternative<bool>(rhs)) {
    return std::get<bool>(lhs) == std::get<bool>(rhs);
  }
  if (std::holds_alternative<std::string>(lhs) &&
      std::holds_alternative<std::string>(rhs)) {
    return std::get<std::string>(lhs) == std::get<std::string>(rhs);
  }
  if (std::holds_alternative<RuntimeEnum>(lhs) &&
      std::holds_alternative<RuntimeEnum>(rhs)) {
    const auto &le = std::get<RuntimeEnum>(lhs);
    const auto &re = std::get<RuntimeEnum>(rhs);
    return le.type_name == re.type_name && le.ordinal == re.ordinal;
  }
  if (std::holds_alternative<RuntimeStruct>(lhs) &&
      std::holds_alternative<RuntimeStruct>(rhs)) {
    const auto &ls = std::get<RuntimeStruct>(lhs);
    const auto &rs = std::get<RuntimeStruct>(rhs);
    if (ls.type_name != rs.type_name) {
      return false;
    }
    if (ls.storage == rs.storage) {
      return true;
    }
    if (!ls.storage || !rs.storage) {
      return !ls.storage && !rs.storage;
    }
    if (!ls.storage->field_order || !rs.storage->field_order) {
      return !ls.storage->field_order && !rs.storage->field_order;
    }
    const auto &lorder = *ls.storage->field_order;
    const auto &rorder = *rs.storage->field_order;
    if (lorder != rorder ||
        ls.storage->field_values.size() != rs.storage->field_values.size()) {
      return false;
    }
    for (std::size_t i = 0; i < lorder.size(); ++i) {
      TYSOR_ASSIGN_OR_RETURN(
          bool eq, runtime_values_equal(ls.storage->field_values[i],
                                        rs.storage->field_values[i]));
      if (!eq) {
        return false;
      }
    }
    return true;
  }
  if (std::holds_alternative<RuntimeList>(lhs) &&
      std::holds_alternative<RuntimeList>(rhs)) {
    const auto &ll = std::get<RuntimeList>(lhs);
    const auto &rl = std::get<RuntimeList>(rhs);
    if (ll.storage == rl.storage) {
      return true;
    }
    if (!ll.storage || !rl.storage) {
      return !ll.storage && !rl.storage;
    }
    if (ll.storage->elements.size() != rl.storage->elements.size()) {
      return false;
    }
    for (std::size_t i = 0; i < ll.storage->elements.size(); ++i) {
      TYSOR_ASSIGN_OR_RETURN(
          bool eq, runtime_values_equal(ll.storage->elements[i],
                                        rl.storage->elements[i]));
      if (!eq) {
        return false;
      }
    }
    return true;
  }
  if (std::holds_alternative<Tensor>(lhs) &&
      std::holds_alternative<Tensor>(rhs)) {
    const auto &lt = std::get<Tensor>(lhs);
    const auto &rt = std::get<Tensor>(rhs);
    if (lt.shape != rt.shape || lt.dtype != rt.dtype ||
        lt.data.size() != rt.data.size()) {
      return false;
    }
    for (std::size_t i = 0; i < lt.data.size(); ++i) {
      if (std::abs(lt.data[i] - rt.data[i]) >= 1e-12) {
        return false;
      }
    }
    return true;
  }
  TYSOR_ASSIGN_OR_RETURN(double l, require_number(lhs));
  TYSOR_ASSIGN_OR_RETURN(double r, require_number(rhs));
  return std::abs(l - r) < 1e-12;
}

class FrontendInterpreter {
public:
  FrontendInterpreter(const MirModule &module,
                      const GraphExecutorOptions &options,
                      RuntimeTensorWorkspace &workspace)
      : module_(module), options_(options), workspace_(workspace),
        scratch_store_(8) {
    for (const auto &s : module_.structs) {
      StructLayout layout;
      layout.name = s.name;
      auto order = std::make_shared<std::vector<std::string>>();
      order->reserve(s.fields.size());
      for (std::size_t i = 0; i < s.fields.size(); ++i) {
        order->push_back(s.fields[i].name);
        layout.field_index[s.fields[i].name] = i;
        layout.field_types[s.fields[i].name] = s.fields[i].type;
      }
      layout.field_order = std::move(order);
      struct_layouts_.emplace(s.name, std::move(layout));
    }
    const std::size_t total_callables =
        module_.layers.size() + module_.functions.size();
    callables_.reserve(total_callables);
    compiled_fns_.resize(total_callables);
    in_call_.assign(total_callables, 0);
    for (const auto &layer : module_.layers) {
      std::uint32_t id = static_cast<std::uint32_t>(callables_.size());
      callable_ids_.emplace(layer.name, id);
      callables_.push_back(
          CallableView{layer.name, layer.returnType, &layer.params, &layer.body});
    }
    for (const auto &fn : module_.functions) {
      std::uint32_t id = static_cast<std::uint32_t>(callables_.size());
      callable_ids_.emplace(fn.name, id);
      callables_.push_back(
          CallableView{fn.name, fn.returnType, &fn.params, &fn.body});
    }
    stack_.reserve(4096);
  }

  std::variant<GraphExecutionResult, Diagnostic>
  run(const std::string &entry) {
    if (!module_.globals.empty()) {
      CompiledFunction init_fn;
      init_fn.name = "__globals__";
      init_fn.return_type = MirType::none();
      if (auto diag = compile_globals_fn(init_fn)) {
        return *diag;
      }
      TYSOR_ASSIGN_OR_RETURN(RuntimeValue ignored,
                             execute_compiled_fn(init_fn, {}, 0));
      (void)ignored;
    }

    auto found_entry = callable_ids_.find(entry);
    if (found_entry == callable_ids_.end()) {
      return runtime_error("Entry function '" + entry +
                           "' not found in lowered module");
    }
    const std::uint32_t entry_id = found_entry->second;
    const CallableView &target = callables_[entry_id];

    std::vector<RuntimeValue> args;
    args.reserve(target.params->size());
    for (const auto &param : *target.params) {
      if (param.second.kind != MirTypeKind::Tensor) {
        return runtime_error(
            "Runtime interpreter currently supports tensor entry parameters only");
      }
      GraphValue synthetic;
      synthetic.name = param.first;
      synthetic.type = param.second;
      synthetic.isParameter = true;
      synthetic.tensorType =
          graph_detail::tensor_type_from_mir_type(param.second);
      auto shape = resolve_tensor_argument_shape(synthetic, options_,
                                                 DiagnosticCode::RuntimeError);
      if (const auto *diagnostic = std::get_if<Diagnostic>(&shape)) {
        return *diagnostic;
      }
      args.push_back(make_synthetic_tensor(
          std::get<std::vector<std::int64_t>>(shape),
          param.second.tensorDtype.value_or("float32"), &workspace_));
    }

    if (auto diag = ensure_compiled(entry_id)) {
      return *diag;
    }
    in_call_[entry_id] = 1;
    auto value_or_err =
        execute_compiled_fn(compiled_fns_[entry_id], args.data(), args.size());
    in_call_[entry_id] = 0;
    TYSOR_ASSIGN_OR_RETURN(RuntimeValue value, std::move(value_or_err));

    GraphExecutionResult result;
    if (target.return_type.kind != MirTypeKind::None) {
      TYSOR_ASSIGN_OR_RETURN(GraphRuntimeValue public_value,
                             to_graph_value(value));
      result.outputs[0] = std::move(public_value);
    }
    return result;
  }

private:
  const MirModule &module_;
  const GraphExecutorOptions &options_;
  RuntimeTensorWorkspace &workspace_;
  RuntimeValueStore scratch_store_;

  std::unordered_map<std::string, StructLayout> struct_layouts_;
  std::unordered_map<std::string, std::uint32_t> callable_ids_;
  std::vector<CallableView> callables_;
  std::vector<CompiledFunction> compiled_fns_;
  std::vector<std::uint8_t> in_call_;

  std::vector<RuntimeValue> consts_;
  std::vector<RuntimeValue> globals_;
  std::unordered_map<std::string, std::uint32_t> global_slots_;
  std::vector<RuntimeValue> stack_;

  std::size_t exec_steps_ = 0;

  struct FunctionCompiler {
    FrontendInterpreter &vm;
    CompiledFunction &fn;
    bool is_global_scope = false;
    std::vector<std::unordered_map<std::string, std::uint32_t>> scopes;
    std::unordered_map<std::string, MirType> scope_types;
    std::vector<std::vector<std::size_t>> loop_breaks;
    std::uint32_t num_locals = 0;
    std::uint32_t cur_temp = 0;
    std::uint32_t max_temps = 0;

    FunctionCompiler(FrontendInterpreter &vm_ref, CompiledFunction &fn_ref,
                     bool global)
        : vm(vm_ref), fn(fn_ref), is_global_scope(global) {}

    std::uint32_t alloc_local() { return num_locals++; }
    Operand alloc_temp() {
      std::uint32_t idx = cur_temp++;
      if (cur_temp > max_temps) {
        max_temps = cur_temp;
      }
      return Operand{OperandKind::Temp, idx};
    }

    std::uint32_t intern_error(std::string msg) {
      std::uint32_t id = static_cast<std::uint32_t>(fn.errors.size());
      fn.errors.push_back(std::move(msg));
      return id;
    }

    std::uint32_t add_const(RuntimeValue val) {
      std::uint32_t idx = static_cast<std::uint32_t>(vm.consts_.size());
      vm.consts_.push_back(std::move(val));
      return idx;
    }

    std::optional<Operand> lookup_var(const std::string &name) const {
      for (auto it = scopes.rbegin(); it != scopes.rend(); ++it) {
        auto found = it->find(name);
        if (found != it->end()) {
          return Operand{OperandKind::Local, found->second};
        }
      }
      auto gfound = vm.global_slots_.find(name);
      if (gfound != vm.global_slots_.end()) {
        return Operand{OperandKind::Global, gfound->second};
      }
      return std::nullopt;
    }

    std::pair<bool, std::uint32_t> resolve_or_bind_assign(const std::string &name,
                                                          const MirType *ty) {
      if (is_global_scope && scopes.size() == 1) {
        auto gfound = vm.global_slots_.find(name);
        if (gfound != vm.global_slots_.end()) {
          if (ty) {
            scope_types[name] = *ty;
          }
          return {true, gfound->second};
        }
        std::uint32_t slot = static_cast<std::uint32_t>(vm.globals_.size());
        vm.globals_.emplace_back(std::monostate{});
        vm.global_slots_[name] = slot;
        if (ty) {
          scope_types[name] = *ty;
        }
        return {true, slot};
      }
      for (auto it = scopes.rbegin(); it != scopes.rend(); ++it) {
        auto found = it->find(name);
        if (found != it->end()) {
          if (ty) {
            scope_types[name] = *ty;
          }
          return {false, found->second};
        }
      }
      auto gfound = vm.global_slots_.find(name);
      if (gfound != vm.global_slots_.end()) {
        return {true, gfound->second};
      }
      std::uint32_t slot = alloc_local();
      scopes.back()[name] = slot;
      if (ty) {
        scope_types[name] = *ty;
      }
      return {false, slot};
    }

    std::pair<bool, std::uint32_t> bind_decl(const std::string &name,
                                             const MirType &ty) {
      if (is_global_scope && scopes.size() == 1) {
        auto gfound = vm.global_slots_.find(name);
        std::uint32_t slot = 0;
        if (gfound != vm.global_slots_.end()) {
          slot = gfound->second;
        } else {
          slot = static_cast<std::uint32_t>(vm.globals_.size());
          vm.globals_.emplace_back(std::monostate{});
          vm.global_slots_[name] = slot;
        }
        scope_types[name] = ty;
        return {true, slot};
      }
      std::uint32_t slot = alloc_local();
      scopes.back()[name] = slot;
      scope_types[name] = ty;
      return {false, slot};
    }

    std::size_t emit(Instruction inst) {
      std::size_t idx = fn.code.size();
      fn.code.push_back(inst);
      return idx;
    }

    void patch_jump(std::size_t inst_idx, std::uint32_t target_ip) {
      fn.code[inst_idx].aux = target_ip;
    }

    void emit_step_check() {
      Instruction inst;
      inst.opcode = OpCode::StepCheck;
      emit(inst);
    }

    static bool is_const_tensor_list(const MirExprPtr &expr) {
      if (!expr) {
        return false;
      }
      const auto *list = std::get_if<MirListExpr>(&expr->kind);
      if (list == nullptr || list->elements.empty()) {
        return false;
      }
      for (const auto &elem : list->elements) {
        if (!elem) {
          return false;
        }
        if (std::holds_alternative<MirListExpr>(elem->kind)) {
          if (!is_const_tensor_list(elem)) {
            return false;
          }
        } else if (!std::holds_alternative<MirConstantExpr>(elem->kind)) {
          return false;
        }
      }
      return true;
    }

    std::optional<Diagnostic> extract_dyn_tensor_list(
        const MirExprPtr &expr, std::vector<std::int64_t> &shape,
        std::vector<Operand> &leaf_ops, std::size_t depth) {
      if (depth >= kMaxEvalDepth) {
        return runtime_error("Maximum expression evaluation depth exceeded");
      }
      const auto *list = expr ? std::get_if<MirListExpr>(&expr->kind) : nullptr;
      if (list == nullptr) {
        return runtime_error("tensor() expects a list literal argument");
      }
      if (list->elements.empty()) {
        return runtime_error("tensor() cannot be constructed from an empty list");
      }
      shape.push_back(static_cast<std::int64_t>(list->elements.size()));
      const bool expect_nested =
          std::holds_alternative<MirListExpr>(list->elements.front()->kind);
      std::vector<std::int64_t> expected_subshape;
      for (std::size_t idx = 0; idx < list->elements.size(); ++idx) {
        const MirExprPtr &element = list->elements[idx];
        if (expect_nested) {
          if (!element || !std::holds_alternative<MirListExpr>(element->kind)) {
            return runtime_error(
                "tensor() nested lists must have uniform depth");
          }
          std::vector<std::int64_t> subshape;
          if (auto diag = extract_dyn_tensor_list(element, subshape, leaf_ops,
                                                  depth + 1)) {
            return diag;
          }
          if (idx == 0) {
            expected_subshape = std::move(subshape);
          } else if (subshape != expected_subshape) {
            return runtime_error(
                "tensor() nested lists must have rectangular shape");
          }
        } else {
          if (element && std::holds_alternative<MirListExpr>(element->kind)) {
            return runtime_error(
                "tensor() nested lists must have uniform depth");
          }
          TYSOR_ASSIGN_OR_RETURN(Operand op, compile_expr(element, depth + 1));
          leaf_ops.push_back(op);
        }
      }
      if (expect_nested) {
        shape.insert(shape.end(), expected_subshape.begin(),
                     expected_subshape.end());
      }
      return std::nullopt;
    }

    static std::optional<Diagnostic>
    extract_const_tensor_list(const MirExprPtr &expr,
                              std::vector<std::int64_t> &shape,
                              std::vector<float> &flat_values) {
      const auto *list = expr ? std::get_if<MirListExpr>(&expr->kind) : nullptr;
      if (list == nullptr) {
        return runtime_error("tensor() expects a list literal argument");
      }
      if (list->elements.empty()) {
        return runtime_error("tensor() cannot be constructed from an empty list");
      }
      shape.push_back(static_cast<std::int64_t>(list->elements.size()));
      const bool expect_nested =
          std::holds_alternative<MirListExpr>(list->elements.front()->kind);
      std::vector<std::int64_t> expected_subshape;
      for (std::size_t idx = 0; idx < list->elements.size(); ++idx) {
        const MirExprPtr &element = list->elements[idx];
        if (expect_nested) {
          if (!element || !std::holds_alternative<MirListExpr>(element->kind)) {
            return runtime_error(
                "tensor() nested lists must have uniform depth");
          }
          std::vector<std::int64_t> subshape;
          if (auto diag = extract_const_tensor_list(element, subshape,
                                                    flat_values)) {
            return diag;
          }
          if (idx == 0) {
            expected_subshape = std::move(subshape);
          } else if (subshape != expected_subshape) {
            return runtime_error(
                "tensor() nested lists must have rectangular shape");
          }
        } else {
          if (element && std::holds_alternative<MirListExpr>(element->kind)) {
            return runtime_error(
                "tensor() nested lists must have uniform depth");
          }
          const auto &c = std::get<MirConstantExpr>(element->kind);
          TYSOR_ASSIGN_OR_RETURN(RuntimeValue rv,
                                 constant_to_runtime_value(c.value));
          TYSOR_ASSIGN_OR_RETURN(double number, require_number(rv));
          flat_values.push_back(static_cast<float>(number));
        }
      }
      if (expect_nested) {
        shape.insert(shape.end(), expected_subshape.begin(),
                     expected_subshape.end());
      }
      return std::nullopt;
    }

    std::variant<Operand, Diagnostic> compile_expr(const MirExprPtr &expr,
                                                   std::size_t depth) {
      if (!expr) {
        return runtime_error("Runtime interpreter expected expression");
      }
      if (depth >= kMaxEvalDepth) {
        return runtime_error("Maximum expression evaluation depth exceeded");
      }
      if (std::holds_alternative<MirConstantExpr>(expr->kind)) {
        const auto &c = std::get<MirConstantExpr>(expr->kind);
        TYSOR_ASSIGN_OR_RETURN(RuntimeValue rv,
                               constant_to_runtime_value(c.value));
        return Operand{OperandKind::Const, add_const(std::move(rv))};
      }
      if (const auto *var = std::get_if<MirVarExpr>(&expr->kind)) {
        auto op = lookup_var(var->symbol);
        if (!op) {
          return runtime_error("Undefined runtime variable '" + var->symbol +
                               "'");
        }
        return *op;
      }
      Operand dst = alloc_temp();
      if (auto diag = compile_expr_into(expr, dst, depth)) {
        return *diag;
      }
      return dst;
    }

    std::optional<Diagnostic> compile_expr_into(const MirExprPtr &expr,
                                                Operand dst,
                                                std::size_t depth) {
      if (!expr) {
        return runtime_error("Runtime interpreter expected expression");
      }
      if (depth >= kMaxEvalDepth) {
        return runtime_error("Maximum expression evaluation depth exceeded");
      }
      const std::uint32_t temp_mark = cur_temp;
      auto restore_temps = [&]() {
        if (dst.kind == OperandKind::Temp && dst.index >= temp_mark) {
          cur_temp = dst.index + 1;
        } else {
          cur_temp = temp_mark;
        }
      };

      if (const auto *constant = std::get_if<MirConstantExpr>(&expr->kind)) {
        TYSOR_ASSIGN_OR_RETURN(RuntimeValue rv,
                               constant_to_runtime_value(constant->value));
        Instruction inst;
        inst.opcode = OpCode::Move;
        inst.dst = dst.index;
        inst.flag = dst.kind == OperandKind::Temp ? 1 : 0;
        inst.a = Operand{OperandKind::Const, add_const(std::move(rv))};
        emit(inst);
        restore_temps();
        return std::nullopt;
      }

      if (const auto *var = std::get_if<MirVarExpr>(&expr->kind)) {
        auto op = lookup_var(var->symbol);
        if (!op) {
          return runtime_error("Undefined runtime variable '" + var->symbol +
                               "'");
        }
        if (op->kind != dst.kind || op->index != dst.index) {
          Instruction inst;
          inst.opcode = OpCode::Move;
          inst.dst = dst.index;
          inst.flag = dst.kind == OperandKind::Temp ? 1 : 0;
          inst.a = *op;
          emit(inst);
        }
        restore_temps();
        return std::nullopt;
      }

      if (const auto *binary = std::get_if<MirBinaryExpr>(&expr->kind)) {
        if (binary->op == MirBinaryOp::Not) {
          TYSOR_ASSIGN_OR_RETURN(Operand lhs_op,
                                 compile_expr(binary->lhs, depth + 1));
          Instruction inst;
          inst.opcode = OpCode::Binary;
          inst.flag = static_cast<std::uint8_t>(MirBinaryOp::Not);
          inst.aux = dst.kind == OperandKind::Temp ? 1 : 0;
          inst.dst = dst.index;
          inst.a = lhs_op;
          emit(inst);
          restore_temps();
          return std::nullopt;
        }
        if (binary->op == MirBinaryOp::And || binary->op == MirBinaryOp::Or) {
          TYSOR_ASSIGN_OR_RETURN(Operand lhs_op,
                                 compile_expr(binary->lhs, depth + 1));
          Instruction jmp;
          jmp.opcode = (binary->op == MirBinaryOp::And) ? OpCode::JumpIfFalse
                                                       : OpCode::JumpIfTrue;
          jmp.a = lhs_op;
          std::size_t branch_idx = emit(jmp);

          if (auto diag = compile_expr_into(binary->rhs, dst, depth + 1)) {
            return diag;
          }
          Instruction check_rhs;
          check_rhs.opcode = OpCode::Binary;
          check_rhs.flag = static_cast<std::uint8_t>(MirBinaryOp::And);
          check_rhs.aux = dst.kind == OperandKind::Temp ? 1 : 0;
          check_rhs.dst = dst.index;
          check_rhs.a = dst;
          emit(check_rhs);

          Instruction jump_end;
          jump_end.opcode = OpCode::Jump;
          std::size_t end_jmp_idx = emit(jump_end);

          patch_jump(branch_idx, static_cast<std::uint32_t>(fn.code.size()));
          Instruction short_circ;
          short_circ.opcode = OpCode::Move;
          short_circ.flag = dst.kind == OperandKind::Temp ? 1 : 0;
          short_circ.dst = dst.index;
          short_circ.a = Operand{
              OperandKind::Const,
              add_const(RuntimeValue{binary->op == MirBinaryOp::Or})};
          emit(short_circ);
          patch_jump(end_jmp_idx, static_cast<std::uint32_t>(fn.code.size()));
          restore_temps();
          return std::nullopt;
        }

        TYSOR_ASSIGN_OR_RETURN(Operand lhs_op,
                               compile_expr(binary->lhs, depth + 1));
        TYSOR_ASSIGN_OR_RETURN(Operand rhs_op,
                               compile_expr(binary->rhs, depth + 1));
        Instruction inst;
        inst.opcode = OpCode::Binary;
        inst.flag = static_cast<std::uint8_t>(binary->op);
        inst.aux = dst.kind == OperandKind::Temp ? 1 : 0;
        inst.dst = dst.index;
        inst.a = lhs_op;
        inst.b = rhs_op;
        emit(inst);
        restore_temps();
        return std::nullopt;
      }

      if (const auto *ternary = std::get_if<MirIfThenElseExpr>(&expr->kind)) {
        TYSOR_ASSIGN_OR_RETURN(Operand cond_op,
                               compile_expr(ternary->condition, depth + 1));
        Instruction jmp_else;
        jmp_else.opcode = OpCode::JumpIfFalse;
        jmp_else.a = cond_op;
        std::size_t else_idx = emit(jmp_else);

        if (auto diag = compile_expr_into(ternary->thenExpr, dst, depth + 1)) {
          return diag;
        }
        Instruction jmp_end;
        jmp_end.opcode = OpCode::Jump;
        std::size_t end_idx = emit(jmp_end);

        patch_jump(else_idx, static_cast<std::uint32_t>(fn.code.size()));
        if (auto diag = compile_expr_into(ternary->elseExpr, dst, depth + 1)) {
          return diag;
        }
        patch_jump(end_idx, static_cast<std::uint32_t>(fn.code.size()));
        restore_temps();
        return std::nullopt;
      }

      if (const auto *call = std::get_if<MirCallExpr>(&expr->kind)) {
        if (identifiesOp(call->callee, OpId::Tensor)) {
          if (call->args.size() != 1) {
            return runtime_error("tensor() expects exactly 1 list argument");
          }
          if (is_const_tensor_list(call->args[0].value)) {
            TensorConstMeta meta;
            meta.dtype = expr->type.tensorDtype.value_or("float32");
            if (auto diag = extract_const_tensor_list(
                    call->args[0].value, meta.shape, meta.flat_values)) {
              return diag;
            }
            std::uint32_t meta_id =
                static_cast<std::uint32_t>(fn.tensor_consts.size());
            fn.tensor_consts.push_back(std::move(meta));
            Instruction inst;
            inst.opcode = OpCode::CallTensorConst;
            inst.flag = dst.kind == OperandKind::Temp ? 1 : 0;
            inst.dst = dst.index;
            inst.aux = meta_id;
            emit(inst);
            restore_temps();
            return std::nullopt;
          }
          TensorDynMeta meta;
          meta.dtype = expr->type.tensorDtype.value_or("float32");
          std::vector<Operand> leaf_ops;
          if (auto diag = extract_dyn_tensor_list(
                  call->args[0].value, meta.shape, leaf_ops, depth + 1)) {
            return diag;
          }
          meta.arg_start = static_cast<std::uint32_t>(fn.extra_operands.size());
          meta.arg_count = static_cast<std::uint32_t>(leaf_ops.size());
          fn.extra_operands.insert(fn.extra_operands.end(), leaf_ops.begin(),
                                   leaf_ops.end());
          std::uint32_t meta_id =
              static_cast<std::uint32_t>(fn.tensor_dyns.size());
          fn.tensor_dyns.push_back(std::move(meta));
          Instruction inst;
          inst.opcode = OpCode::CallTensorDyn;
          inst.flag = dst.kind == OperandKind::Temp ? 1 : 0;
          inst.dst = dst.index;
          inst.aux = meta_id;
          emit(inst);
          restore_temps();
          return std::nullopt;
        }

        const std::optional<OpId> op_id = lookupOpId(call->callee);
        if (!op_id) {
          auto fn_it = vm.callable_ids_.find(call->callee);
          if (fn_it == vm.callable_ids_.end()) {
            Instruction err;
            err.opcode = OpCode::RuntimeError;
            err.aux = intern_error("Undefined runtime callable '" +
                                   call->callee + "'");
            emit(err);
            restore_temps();
            return std::nullopt;
          }
          std::vector<Operand> arg_ops;
          arg_ops.reserve(call->args.size());
          for (const auto &arg : call->args) {
            TYSOR_ASSIGN_OR_RETURN(Operand arg_op,
                                   compile_expr(arg.value, depth + 1));
            arg_ops.push_back(arg_op);
          }
          std::uint32_t arg_start =
              static_cast<std::uint32_t>(fn.extra_operands.size());
          fn.extra_operands.insert(fn.extra_operands.end(), arg_ops.begin(),
                                   arg_ops.end());
          std::uint32_t meta_id =
              static_cast<std::uint32_t>(fn.user_calls.size());
          fn.user_calls.push_back(CallUserMeta{
              fn_it->second, arg_start, static_cast<std::uint32_t>(arg_ops.size())});
          Instruction inst;
          inst.opcode = OpCode::CallUser;
          inst.flag = dst.kind == OperandKind::Temp ? 1 : 0;
          inst.dst = dst.index;
          inst.aux = meta_id;
          emit(inst);
          restore_temps();
          return std::nullopt;
        }

        bool move_self = false;
        if ((*op_id == OpId::ListAppend && call->args.size() == 2) ||
            (*op_id == OpId::ListPop && call->args.size() == 1)) {
          if (dst.kind == OperandKind::Local) {
            if (const auto *v0 =
                    std::get_if<MirVarExpr>(&call->args[0].value->kind)) {
              auto op0 = lookup_var(v0->symbol);
              if (op0 && op0->kind == OperandKind::Local &&
                  op0->index == dst.index) {
                move_self = true;
              }
            }
          }
        }

        std::vector<Operand> arg_ops;
        arg_ops.reserve(call->args.size());
        if (move_self) {
          // Evaluate remaining arguments first before touching dst for CoW move.
          Operand self_op{OperandKind::Local, dst.index};
          arg_ops.push_back(self_op);
          for (std::size_t i = 1; i < call->args.size(); ++i) {
            TYSOR_ASSIGN_OR_RETURN(Operand arg_op,
                                   compile_expr(call->args[i].value, depth + 1));
            arg_ops.push_back(arg_op);
          }
        } else {
          for (const auto &arg : call->args) {
            TYSOR_ASSIGN_OR_RETURN(Operand arg_op,
                                   compile_expr(arg.value, depth + 1));
            arg_ops.push_back(arg_op);
          }
        }

        const bool direct_ab = arg_ops.size() <= 2;
        std::uint32_t arg_start = 0;
        if (!direct_ab) {
          arg_start = static_cast<std::uint32_t>(fn.extra_operands.size());
          fn.extra_operands.insert(fn.extra_operands.end(), arg_ops.begin(),
                                   arg_ops.end());
        }

        const bool is_ctor = expr->type.kind == MirTypeKind::Callable ||
                             isCallableLibraryOp(call->callee);
        const GraphNodeKind kind =
            is_ctor ? GraphNodeKind::LibraryCtor
                    : (isPrimitiveTensorOp(call->callee)
                           ? GraphNodeKind::PrimitiveCall
                           : GraphNodeKind::LibraryCall);
        std::vector<std::size_t> input_ids;
        input_ids.reserve(arg_ops.size());
        for (std::size_t i = 0; i < arg_ops.size(); ++i) {
          input_ids.push_back(i);
        }
        GraphNode node{
            kind,
            arg_ops.size(),
            call->callee,
            std::string(opIdName(*op_id)),
            MirBinaryOp::Add,
            MirValue::none(),
            std::move(input_ids),
            BackendKind::Host,
            op_id,
        };
        GraphValue output{arg_ops.size(), std::string{}, expr->type};

        std::uint32_t meta_id =
            static_cast<std::uint32_t>(fn.builtin_calls.size());
        fn.builtin_calls.push_back(CallBuiltinMeta{
            *op_id, std::move(node), std::move(output), arg_start,
            static_cast<std::uint32_t>(arg_ops.size()), direct_ab, move_self});
        Instruction inst;
        inst.opcode = OpCode::CallBuiltin;
        inst.flag = dst.kind == OperandKind::Temp ? 1 : 0;
        inst.dst = dst.index;
        inst.aux = meta_id;
        if (direct_ab) {
          if (!arg_ops.empty()) {
            inst.a = arg_ops[0];
          }
          if (arg_ops.size() >= 2) {
            inst.b = arg_ops[1];
          }
        }
        emit(inst);
        restore_temps();
        return std::nullopt;
      }

      if (const auto *apply = std::get_if<MirApplyExpr>(&expr->kind)) {
        if (apply->args.size() != 1) {
          return runtime_error("Runtime apply expects a single tensor argument");
        }
        TYSOR_ASSIGN_OR_RETURN(Operand callee_op,
                               compile_expr(apply->callee, depth + 1));
        TYSOR_ASSIGN_OR_RETURN(Operand arg_op,
                               compile_expr(apply->args[0].value, depth + 1));
        std::uint32_t dtype_id =
            static_cast<std::uint32_t>(fn.apply_dtypes.size());
        fn.apply_dtypes.push_back(expr->type.tensorDtype.value_or(""));
        Instruction inst;
        inst.opcode = OpCode::Apply;
        inst.flag = dst.kind == OperandKind::Temp ? 1 : 0;
        inst.dst = dst.index;
        inst.aux = dtype_id;
        inst.a = callee_op;
        inst.b = arg_op;
        emit(inst);
        restore_temps();
        return std::nullopt;
      }

      if (const auto *construct = std::get_if<MirConstructExpr>(&expr->kind)) {
        std::vector<Operand> field_ops;
        field_ops.reserve(construct->fields.size());
        for (const auto &field : construct->fields) {
          TYSOR_ASSIGN_OR_RETURN(Operand val_op,
                                 compile_expr(field.second, depth + 1));
          field_ops.push_back(val_op);
        }
        std::shared_ptr<const std::vector<std::string>> field_order;
        auto lit = vm.struct_layouts_.find(construct->structName);
        if (lit != vm.struct_layouts_.end() &&
            lit->second.field_order->size() == construct->fields.size()) {
          bool same_order = true;
          for (std::size_t i = 0; i < construct->fields.size(); ++i) {
            if ((*lit->second.field_order)[i] != construct->fields[i].first) {
              same_order = false;
              break;
            }
          }
          if (same_order) {
            field_order = lit->second.field_order;
          }
        }
        if (!field_order) {
          auto order = std::make_shared<std::vector<std::string>>();
          order->reserve(construct->fields.size());
          for (const auto &f : construct->fields) {
            order->push_back(f.first);
          }
          field_order = std::move(order);
        }
        std::uint32_t arg_start =
            static_cast<std::uint32_t>(fn.extra_operands.size());
        fn.extra_operands.insert(fn.extra_operands.end(), field_ops.begin(),
                                 field_ops.end());
        std::uint32_t meta_id =
            static_cast<std::uint32_t>(fn.constructs.size());
        fn.constructs.push_back(ConstructMeta{
            construct->structName, std::move(field_order), arg_start,
            static_cast<std::uint32_t>(field_ops.size())});
        Instruction inst;
        inst.opcode = OpCode::Construct;
        inst.flag = dst.kind == OperandKind::Temp ? 1 : 0;
        inst.dst = dst.index;
        inst.aux = meta_id;
        emit(inst);
        restore_temps();
        return std::nullopt;
      }

      if (const auto *access = std::get_if<MirFieldAccessExpr>(&expr->kind)) {
        TYSOR_ASSIGN_OR_RETURN(Operand obj_op,
                               compile_expr(access->object, depth + 1));
        std::int32_t field_idx = -1;
        if (access->object->type.kind == MirTypeKind::Struct &&
            access->object->type.structName) {
          auto lit = vm.struct_layouts_.find(*access->object->type.structName);
          if (lit != vm.struct_layouts_.end()) {
            auto fit = lit->second.field_index.find(access->fieldName);
            if (fit != lit->second.field_index.end()) {
              field_idx = static_cast<std::int32_t>(fit->second);
            }
          }
        }
        std::uint32_t meta_id =
            static_cast<std::uint32_t>(fn.field_accesses.size());
        fn.field_accesses.push_back(
            FieldAccessInfo{field_idx, access->fieldName});
        Instruction inst;
        inst.opcode = OpCode::GetField;
        inst.flag = dst.kind == OperandKind::Temp ? 1 : 0;
        inst.dst = dst.index;
        inst.aux = meta_id;
        inst.a = obj_op;
        emit(inst);
        restore_temps();
        return std::nullopt;
      }

      if (const auto *list = std::get_if<MirListExpr>(&expr->kind)) {
        std::vector<Operand> elem_ops;
        elem_ops.reserve(list->elements.size());
        for (const auto &element : list->elements) {
          TYSOR_ASSIGN_OR_RETURN(Operand elem_op,
                                 compile_expr(element, depth + 1));
          elem_ops.push_back(elem_op);
        }
        std::uint32_t arg_start =
            static_cast<std::uint32_t>(fn.extra_operands.size());
        fn.extra_operands.insert(fn.extra_operands.end(), elem_ops.begin(),
                                 elem_ops.end());
        Instruction inst;
        inst.opcode = OpCode::MakeList;
        inst.flag = dst.kind == OperandKind::Temp ? 1 : 0;
        inst.dst = dst.index;
        inst.aux = arg_start;
        inst.count = static_cast<std::uint16_t>(elem_ops.size());
        emit(inst);
        restore_temps();
        return std::nullopt;
      }

      return runtime_error("Unsupported expression in runtime interpreter");
    }

    std::optional<Diagnostic> compile_block(const std::vector<MirStmt> &body,
                                            std::size_t depth) {
      scopes.push_back({});
      for (const auto &stmt : body) {
        if (auto diag = compile_stmt(stmt, depth)) {
          return diag;
        }
      }
      scopes.pop_back();
      return std::nullopt;
    }

    std::optional<Diagnostic> compile_stmt(const MirStmt &stmt,
                                           std::size_t depth) {
      if (depth >= kMaxEvalDepth) {
        return runtime_error("Maximum statement nesting depth exceeded");
      }
      cur_temp = 0;
      if (const auto *decl = std::get_if<MirVarDeclStmt>(&stmt.kind)) {
        auto [is_glob, slot] = bind_decl(decl->name, decl->type);
        if (decl->hasValue && decl->value) {
          if (is_glob) {
            TYSOR_ASSIGN_OR_RETURN(Operand val_op,
                                   compile_expr(decl->value, depth + 1));
            Instruction inst;
            inst.opcode = OpCode::AssignGlobal;
            inst.dst = slot;
            inst.a = val_op;
            emit(inst);
          } else {
            if (auto diag = compile_expr_into(
                    decl->value, Operand{OperandKind::Local, slot}, depth + 1)) {
              return diag;
            }
          }
        } else {
          Instruction inst;
          inst.opcode = is_glob ? OpCode::AssignGlobal : OpCode::SetNone;
          inst.dst = slot;
          if (is_glob) {
            inst.a = Operand{OperandKind::Const, add_const(RuntimeValue{std::monostate{}})};
          }
          emit(inst);
        }
        cur_temp = 0;
        return std::nullopt;
      }

      if (const auto *assign = std::get_if<MirAssignStmt>(&stmt.kind)) {
        auto [is_glob, slot] = resolve_or_bind_assign(
            assign->name, assign->value ? &assign->value->type : nullptr);
        if (is_glob) {
          TYSOR_ASSIGN_OR_RETURN(Operand val_op,
                                 compile_expr(assign->value, depth + 1));
          Instruction inst;
          inst.opcode = OpCode::AssignGlobal;
          inst.dst = slot;
          inst.a = val_op;
          emit(inst);
        } else {
          if (auto diag = compile_expr_into(
                  assign->value, Operand{OperandKind::Local, slot}, depth + 1)) {
            return diag;
          }
        }
        cur_temp = 0;
        return std::nullopt;
      }

      if (const auto *fa = std::get_if<MirFieldAssignStmt>(&stmt.kind)) {
        auto root_op = lookup_var(fa->rootVar);
        if (!root_op) {
          Instruction err;
          err.opcode = OpCode::RuntimeError;
          err.aux =
              intern_error("Undefined runtime variable '" + fa->rootVar + "'");
          emit(err);
          cur_temp = 0;
          return std::nullopt;
        }
        TYSOR_ASSIGN_OR_RETURN(Operand val_op,
                               compile_expr(fa->value, depth + 1));
        SetFieldMeta meta;
        meta.root_is_global = (root_op->kind == OperandKind::Global);
        meta.root_slot = root_op->index;
        meta.root_name = fa->rootVar;
        const StructLayout *cur_layout = nullptr;
        auto ty_it = scope_types.find(fa->rootVar);
        if (ty_it != scope_types.end() &&
            ty_it->second.kind == MirTypeKind::Struct &&
            ty_it->second.structName) {
          auto lit = vm.struct_layouts_.find(*ty_it->second.structName);
          if (lit != vm.struct_layouts_.end()) {
            cur_layout = &lit->second;
          }
        }
        for (const auto &fname : fa->fieldPath) {
          FieldAccessInfo info;
          info.field_name = fname;
          if (cur_layout != nullptr) {
            auto fit = cur_layout->field_index.find(fname);
            if (fit != cur_layout->field_index.end()) {
              info.field_idx = static_cast<std::int32_t>(fit->second);
              auto ft_it = cur_layout->field_types.find(fname);
              if (ft_it != cur_layout->field_types.end() &&
                  ft_it->second.kind == MirTypeKind::Struct &&
                  ft_it->second.structName) {
                auto next_lit =
                    vm.struct_layouts_.find(*ft_it->second.structName);
                cur_layout = (next_lit != vm.struct_layouts_.end())
                                 ? &next_lit->second
                                 : nullptr;
              } else {
                cur_layout = nullptr;
              }
            } else {
              cur_layout = nullptr;
            }
          }
          meta.path.push_back(std::move(info));
        }
        std::uint32_t meta_id =
            static_cast<std::uint32_t>(fn.set_fields.size());
        fn.set_fields.push_back(std::move(meta));
        Instruction inst;
        inst.opcode = OpCode::SetField;
        inst.aux = meta_id;
        inst.a = val_op;
        emit(inst);
        cur_temp = 0;
        return std::nullopt;
      }

      if (const auto *es = std::get_if<MirExprStmt>(&stmt.kind)) {
        TYSOR_ASSIGN_OR_RETURN(Operand val_op,
                               compile_expr(es->value, depth + 1));
        (void)val_op;
        cur_temp = 0;
        return std::nullopt;
      }

      if (const auto *rs = std::get_if<MirReturnStmt>(&stmt.kind)) {
        TYSOR_ASSIGN_OR_RETURN(Operand val_op,
                               compile_expr(rs->value, depth + 1));
        Instruction inst;
        inst.opcode = OpCode::Return;
        inst.a = val_op;
        emit(inst);
        cur_temp = 0;
        return std::nullopt;
      }

      if (std::holds_alternative<MirBreakStmt>(stmt.kind)) {
        if (loop_breaks.empty()) {
          Instruction err;
          err.opcode = OpCode::RuntimeError;
          err.aux = intern_error("'break' escaped loop boundary");
          emit(err);
        } else {
          Instruction jmp;
          jmp.opcode = OpCode::Jump;
          loop_breaks.back().push_back(emit(jmp));
        }
        cur_temp = 0;
        return std::nullopt;
      }

      if (const auto *if_stmt = std::get_if<MirIfStmt>(&stmt.kind)) {
        emit_step_check();
        std::vector<std::size_t> end_jumps;

        TYSOR_ASSIGN_OR_RETURN(Operand cond_op,
                               compile_expr(if_stmt->condition, depth + 1));
        Instruction jf;
        jf.opcode = OpCode::JumpIfFalse;
        jf.a = cond_op;
        std::size_t next_branch = emit(jf);
        cur_temp = 0;

        if (auto diag = compile_block(if_stmt->thenBody, depth + 1)) {
          return diag;
        }
        const bool has_more =
            !if_stmt->elifBodies.empty() || !if_stmt->elseBody.empty();
        if (has_more) {
          Instruction jend;
          jend.opcode = OpCode::Jump;
          end_jumps.push_back(emit(jend));
        }
        patch_jump(next_branch, static_cast<std::uint32_t>(fn.code.size()));

        for (std::size_t i = 0; i < if_stmt->elifBodies.size(); ++i) {
          cur_temp = 0;
          TYSOR_ASSIGN_OR_RETURN(
              Operand bcond,
              compile_expr(if_stmt->elifBodies[i].condition, depth + 1));
          Instruction bjf;
          bjf.opcode = OpCode::JumpIfFalse;
          bjf.a = bcond;
          next_branch = emit(bjf);
          cur_temp = 0;

          if (auto diag =
                  compile_block(if_stmt->elifBodies[i].body, depth + 1)) {
            return diag;
          }
          if (i + 1 < if_stmt->elifBodies.size() || !if_stmt->elseBody.empty()) {
            Instruction jend;
            jend.opcode = OpCode::Jump;
            end_jumps.push_back(emit(jend));
          }
          patch_jump(next_branch, static_cast<std::uint32_t>(fn.code.size()));
        }

        if (!if_stmt->elseBody.empty()) {
          if (auto diag = compile_block(if_stmt->elseBody, depth + 1)) {
            return diag;
          }
        }
        const std::uint32_t end_ip =
            static_cast<std::uint32_t>(fn.code.size());
        for (std::size_t idx : end_jumps) {
          patch_jump(idx, end_ip);
        }
        cur_temp = 0;
        return std::nullopt;
      }

      if (const auto *loop_stmt = std::get_if<MirLoopStmt>(&stmt.kind)) {
        if (loop_stmt->isRange) {
          TYSOR_ASSIGN_OR_RETURN(Operand start_op,
                                 compile_expr(loop_stmt->rangeStart, depth + 1));
          TYSOR_ASSIGN_OR_RETURN(Operand end_op,
                                 compile_expr(loop_stmt->rangeEnd, depth + 1));
          scopes.push_back({});
          std::uint32_t iter_slot = alloc_local();
          if (loop_stmt->iterVar) {
            scopes.back()[*loop_stmt->iterVar] = iter_slot;
            scope_types[*loop_stmt->iterVar] = loop_stmt->iterType;
          }
          std::uint32_t limit_slot = alloc_local();
          (void)limit_slot;
          Instruction init_inst;
          init_inst.opcode = OpCode::LoopInit;
          init_inst.dst = iter_slot;
          init_inst.a = start_op;
          init_inst.b = end_op;
          std::size_t init_ip = emit(init_inst);
          cur_temp = 0;

          loop_breaks.push_back({});
          std::uint32_t body_start =
              static_cast<std::uint32_t>(fn.code.size());
          for (const auto &body_stmt : loop_stmt->body) {
            if (auto diag = compile_stmt(body_stmt, depth + 1)) {
              return diag;
            }
          }
          Instruction step_inst;
          step_inst.opcode = OpCode::LoopStep;
          step_inst.dst = iter_slot;
          step_inst.b = Operand{OperandKind::Local, limit_slot};
          step_inst.aux = body_start;
          emit(step_inst);

          std::uint32_t end_ip = static_cast<std::uint32_t>(fn.code.size());
          patch_jump(init_ip, end_ip);
          for (std::size_t bidx : loop_breaks.back()) {
            patch_jump(bidx, end_ip);
          }
          loop_breaks.pop_back();
          scopes.pop_back();
          cur_temp = 0;
          return std::nullopt;
        }

        // While-style loop
        std::uint32_t loop_top = static_cast<std::uint32_t>(fn.code.size());
        emit_step_check();
        TYSOR_ASSIGN_OR_RETURN(Operand cond_op,
                               compile_expr(loop_stmt->condition, depth + 1));
        Instruction jf;
        jf.opcode = OpCode::JumpIfFalse;
        jf.a = cond_op;
        std::size_t exit_jmp = emit(jf);
        cur_temp = 0;

        loop_breaks.push_back({});
        if (auto diag = compile_block(loop_stmt->body, depth + 1)) {
          return diag;
        }
        Instruction back;
        back.opcode = OpCode::Jump;
        back.aux = loop_top;
        emit(back);

        std::uint32_t end_ip = static_cast<std::uint32_t>(fn.code.size());
        patch_jump(exit_jmp, end_ip);
        for (std::size_t bidx : loop_breaks.back()) {
          patch_jump(bidx, end_ip);
        }
        loop_breaks.pop_back();
        cur_temp = 0;
        return std::nullopt;
      }

      return runtime_error("Unsupported statement in runtime interpreter");
    }

    void finalize() {
      auto patch_op = [&](Operand &op) {
        if (op.kind == OperandKind::Temp) {
          op.kind = OperandKind::Local;
          op.index += num_locals;
        }
      };
      for (auto &inst : fn.code) {
        if (inst.flag != 0 &&
            (inst.opcode == OpCode::Move || inst.opcode == OpCode::Construct ||
             inst.opcode == OpCode::GetField || inst.opcode == OpCode::MakeList ||
             inst.opcode == OpCode::CallUser ||
             inst.opcode == OpCode::CallBuiltin ||
             inst.opcode == OpCode::CallTensorConst ||
             inst.opcode == OpCode::CallTensorDyn ||
             inst.opcode == OpCode::Apply)) {
          inst.dst += num_locals;
          inst.flag = 0;
        } else if (inst.opcode == OpCode::Binary && inst.aux != 0) {
          inst.dst += num_locals;
          inst.aux = 0;
        }
        patch_op(inst.a);
        patch_op(inst.b);
      }
      for (auto &op : fn.extra_operands) {
        patch_op(op);
      }
      fn.total_slots = num_locals + max_temps;
      fn.compiled = true;
    }
  };

  std::optional<Diagnostic> compile_globals_fn(CompiledFunction &out) {
    FunctionCompiler compiler{*this, out, true};
    compiler.scopes.push_back({});
    for (const auto &stmt : module_.globals) {
      if (auto diag = compiler.compile_stmt(stmt, 0)) {
        return diag;
      }
    }
    Instruction ret;
    ret.opcode = OpCode::ReturnNone;
    compiler.emit(ret);
    compiler.finalize();
    return std::nullopt;
  }

  std::optional<Diagnostic> ensure_compiled(std::uint32_t fn_id) {
    CompiledFunction &out = compiled_fns_[fn_id];
    if (out.compiled) {
      return out.compile_error;
    }
    const CallableView &cv = callables_[fn_id];
    out.name = cv.name;
    out.return_type = cv.return_type;
    out.param_count = static_cast<std::uint32_t>(cv.params->size());

    FunctionCompiler compiler{*this, out, false};
    compiler.scopes.push_back({});
    for (const auto &param : *cv.params) {
      std::uint32_t slot = compiler.alloc_local();
      compiler.scopes.back()[param.first] = slot;
      compiler.scope_types[param.first] = param.second;
    }
    for (const auto &stmt : *cv.body) {
      if (auto diag = compiler.compile_stmt(stmt, 0)) {
        out.compiled = true;
        out.compile_error = *diag;
        return diag;
      }
    }
    if (cv.return_type.kind == MirTypeKind::None) {
      Instruction ret;
      ret.opcode = OpCode::ReturnNone;
      compiler.emit(ret);
    } else {
      Instruction err;
      err.opcode = OpCode::RuntimeError;
      err.aux = compiler.intern_error("Function '" + cv.name +
                                      "' exited without returning a value");
      compiler.emit(err);
    }
    compiler.finalize();
    return std::nullopt;
  }

  const RuntimeValue &read_op(std::size_t fp, const Operand &op) const {
    switch (op.kind) {
    case OperandKind::Local:
    case OperandKind::Temp:
      return stack_[fp + op.index];
    case OperandKind::Global:
      return globals_[op.index];
    case OperandKind::Const:
      return consts_[op.index];
    }
    return consts_[op.index];
  }

  std::optional<Diagnostic>
  set_struct_field_cow(RuntimeValue &target, const SetFieldMeta &meta,
                       std::size_t depth, RuntimeValue new_val) {
    auto *s = std::get_if<RuntimeStruct>(&target);
    if (s == nullptr || !s->storage) {
      return runtime_error("Cannot assign field on non-struct runtime value");
    }
    if (s->storage.use_count() > 1) {
      s->storage = std::make_shared<RuntimeStructStorage>(*s->storage);
    }
    const FieldAccessInfo &seg = meta.path[depth];
    std::optional<std::size_t> fidx;
    if (seg.field_idx >= 0 && s->storage->field_order &&
        static_cast<std::size_t>(seg.field_idx) <
            s->storage->field_order->size() &&
        (*s->storage->field_order)[static_cast<std::size_t>(seg.field_idx)] ==
            seg.field_name) {
      fidx = static_cast<std::size_t>(seg.field_idx);
    } else {
      fidx = find_field_index(*s->storage, seg.field_name);
    }
    if (!fidx || *fidx >= s->storage->field_values.size()) {
      return runtime_error("Unknown runtime field '" + seg.field_name +
                           "' on struct '" + s->type_name + "'");
    }
    if (depth + 1 == meta.path.size()) {
      s->storage->field_values[*fidx] = std::move(new_val);
      return std::nullopt;
    }
    return set_struct_field_cow(s->storage->field_values[*fidx], meta,
                                depth + 1, std::move(new_val));
  }

  std::variant<RuntimeValue, Diagnostic>
  eval_binary_fast(MirBinaryOp op, const RuntimeValue &lhs,
                   const RuntimeValue &rhs) {
    if (op == MirBinaryOp::Not) {
      TYSOR_ASSIGN_OR_RETURN(bool value, require_bool(lhs));
      return RuntimeValue{!value};
    }
    if (std::holds_alternative<Tensor>(lhs) ||
        std::holds_alternative<Tensor>(rhs)) {
      scratch_store_.set(0, lhs);
      scratch_store_.set(1, rhs);
      GraphNode node{GraphNodeKind::Binary, 2,         std::string{},
                     std::nullopt,          op,        MirValue::none(),
                     {0, 1}};
      auto res = execute_binary(node, scratch_store_, workspace_);
      scratch_store_.reset(0);
      scratch_store_.reset(1);
      return res;
    }
    if (op == MirBinaryOp::And) {
      // Used on rhs of short-circuit AND purely to validate rhs bool.
      TYSOR_ASSIGN_OR_RETURN(bool value, require_bool(lhs));
      return RuntimeValue{value};
    }
    if (op == MirBinaryOp::Eq || op == MirBinaryOp::NotEq) {
      TYSOR_ASSIGN_OR_RETURN(bool eq, runtime_values_equal(lhs, rhs));
      return RuntimeValue{op == MirBinaryOp::Eq ? eq : !eq};
    }
    if (std::holds_alternative<std::string>(lhs) &&
        std::holds_alternative<std::string>(rhs)) {
      const auto &l = std::get<std::string>(lhs);
      const auto &r = std::get<std::string>(rhs);
      switch (op) {
      case MirBinaryOp::Add:
        return RuntimeValue{l + r};
      case MirBinaryOp::Lt:
        return RuntimeValue{l < r};
      case MirBinaryOp::Gt:
        return RuntimeValue{l > r};
      case MirBinaryOp::LtEq:
        return RuntimeValue{l <= r};
      case MirBinaryOp::GtEq:
        return RuntimeValue{l >= r};
      default:
        return runtime_error("Unsupported binary operator for strings");
      }
    }
    if (std::holds_alternative<std::int64_t>(lhs) &&
        std::holds_alternative<std::int64_t>(rhs)) {
      const auto l = std::get<std::int64_t>(lhs);
      const auto r = std::get<std::int64_t>(rhs);
      switch (op) {
      case MirBinaryOp::Add:
        return RuntimeValue{l + r};
      case MirBinaryOp::Sub:
        return RuntimeValue{l - r};
      case MirBinaryOp::Mul:
        return RuntimeValue{l * r};
      case MirBinaryOp::FloorDiv:
        if (r == 0) {
          return runtime_error("Division by zero");
        }
        return RuntimeValue{static_cast<std::int64_t>(
            std::floor(static_cast<double>(l) / static_cast<double>(r)))};
      case MirBinaryOp::Lt:
        return RuntimeValue{l < r};
      case MirBinaryOp::Gt:
        return RuntimeValue{l > r};
      case MirBinaryOp::LtEq:
        return RuntimeValue{l <= r};
      case MirBinaryOp::GtEq:
        return RuntimeValue{l >= r};
      default:
        break;
      }
    }
    TYSOR_ASSIGN_OR_RETURN(double l, require_number(lhs));
    TYSOR_ASSIGN_OR_RETURN(double r, require_number(rhs));
    switch (op) {
    case MirBinaryOp::Add:
      return RuntimeValue{l + r};
    case MirBinaryOp::Sub:
      return RuntimeValue{l - r};
    case MirBinaryOp::Mul:
      return RuntimeValue{l * r};
    case MirBinaryOp::Div:
      if (r == 0.0) {
        return runtime_error("Division by zero");
      }
      return RuntimeValue{l / r};
    case MirBinaryOp::FloorDiv:
      if (r == 0.0) {
        return runtime_error("Division by zero");
      }
      return RuntimeValue{std::floor(l / r)};
    case MirBinaryOp::Lt:
      return RuntimeValue{l < r};
    case MirBinaryOp::Gt:
      return RuntimeValue{l > r};
    case MirBinaryOp::LtEq:
      return RuntimeValue{l <= r};
    case MirBinaryOp::GtEq:
      return RuntimeValue{l >= r};
    default:
      return runtime_error("Unsupported scalar binary operator");
    }
  }

  std::variant<RuntimeValue, Diagnostic>
  exec_builtin(std::size_t fp, const CompiledFunction &fn,
               const Instruction &inst, const CallBuiltinMeta &meta) {
    const std::uint32_t argc = meta.arg_count;
    auto arg_ref = [&](std::uint32_t i) -> const RuntimeValue & {
      if (meta.use_direct_ab) {
        return read_op(fp, i == 0 ? inst.a : inst.b);
      }
      return read_op(fp, fn.extra_operands[meta.arg_start + i]);
    };

    switch (meta.op_id) {
    case OpId::Len: {
      if (argc != 1) {
        return runtime_error("len() expects 1 argument");
      }
      const RuntimeValue &v0 = arg_ref(0);
      if (const auto *s = std::get_if<std::string>(&v0)) {
        return RuntimeValue{static_cast<std::int64_t>(s->size())};
      }
      if (const auto *lst = std::get_if<RuntimeList>(&v0)) {
        return RuntimeValue{static_cast<std::int64_t>(
            lst->storage ? lst->storage->elements.size() : 0)};
      }
      return runtime_error("len() expects a str or list argument");
    }
    case OpId::CharAt: {
      if (argc != 2) {
        return runtime_error("char_at() expects 2 arguments");
      }
      const auto *s = std::get_if<std::string>(&arg_ref(0));
      if (s == nullptr) {
        return runtime_error("char_at() expects a str first argument");
      }
      TYSOR_ASSIGN_OR_RETURN(std::int64_t idx, require_int(arg_ref(1)));
      if (idx < 0 || static_cast<std::size_t>(idx) >= s->size()) {
        return runtime_error("char_at() index out of bounds");
      }
      return RuntimeValue{std::string(1, (*s)[static_cast<std::size_t>(idx)])};
    }
    case OpId::Substr: {
      if (argc != 3) {
        return runtime_error("substr() expects 3 arguments");
      }
      const auto *s = std::get_if<std::string>(&arg_ref(0));
      if (s == nullptr) {
        return runtime_error("substr() expects a str first argument");
      }
      TYSOR_ASSIGN_OR_RETURN(std::int64_t start, require_int(arg_ref(1)));
      TYSOR_ASSIGN_OR_RETURN(std::int64_t count, require_int(arg_ref(2)));
      if (start < 0 || count < 0 ||
          static_cast<std::size_t>(start) > s->size()) {
        return runtime_error("substr() range out of bounds");
      }
      return RuntimeValue{s->substr(static_cast<std::size_t>(start),
                                    static_cast<std::size_t>(count))};
    }
    case OpId::IntToStr: {
      if (argc != 1) {
        return runtime_error("int_to_str() expects 1 argument");
      }
      TYSOR_ASSIGN_OR_RETURN(std::int64_t n, require_int(arg_ref(0)));
      return RuntimeValue{std::to_string(n)};
    }
    case OpId::ListGet: {
      if (argc != 2) {
        return runtime_error("list_get() expects 2 arguments");
      }
      const auto *lst = std::get_if<RuntimeList>(&arg_ref(0));
      if (lst == nullptr || !lst->storage) {
        return runtime_error("list_get() expects a list first argument");
      }
      TYSOR_ASSIGN_OR_RETURN(std::int64_t idx, require_int(arg_ref(1)));
      if (idx < 0 ||
          static_cast<std::size_t>(idx) >= lst->storage->elements.size()) {
        return runtime_error("list_get() index out of bounds");
      }
      return lst->storage->elements[static_cast<std::size_t>(idx)];
    }
    case OpId::ListAppend: {
      if (argc != 2) {
        return runtime_error("list_append() expects 2 arguments");
      }
      RuntimeValue item = arg_ref(1);
      RuntimeList lst;
      if (meta.move_self_arg0) {
        RuntimeValue moved = std::move(stack_[fp + inst.dst]);
        auto *pl = std::get_if<RuntimeList>(&moved);
        if (pl == nullptr || !pl->storage) {
          return runtime_error("list_append() expects a list first argument");
        }
        lst = std::move(*pl);
      } else {
        const auto *pl = std::get_if<RuntimeList>(&arg_ref(0));
        if (pl == nullptr || !pl->storage) {
          return runtime_error("list_append() expects a list first argument");
        }
        lst = *pl;
      }
      if (lst.storage.use_count() > 1) {
        lst.storage = std::make_shared<RuntimeListStorage>(*lst.storage);
      }
      lst.storage->elements.push_back(std::move(item));
      return RuntimeValue{std::move(lst)};
    }
    case OpId::ListPop: {
      if (argc != 1) {
        return runtime_error("list_pop() expects 1 argument");
      }
      RuntimeList lst;
      if (meta.move_self_arg0) {
        RuntimeValue moved = std::move(stack_[fp + inst.dst]);
        auto *pl = std::get_if<RuntimeList>(&moved);
        if (pl == nullptr || !pl->storage || pl->storage->elements.empty()) {
          return runtime_error("list_pop() expects a non-empty list");
        }
        lst = std::move(*pl);
      } else {
        const auto *pl = std::get_if<RuntimeList>(&arg_ref(0));
        if (pl == nullptr || !pl->storage || pl->storage->elements.empty()) {
          return runtime_error("list_pop() expects a non-empty list");
        }
        lst = *pl;
      }
      if (lst.storage.use_count() > 1) {
        lst.storage = std::make_shared<RuntimeListStorage>(*lst.storage);
      }
      lst.storage->elements.pop_back();
      return RuntimeValue{std::move(lst)};
    }
    default:
      break;
    }

    for (std::uint32_t i = 0; i < argc; ++i) {
      scratch_store_.set(i, arg_ref(i));
    }
    std::variant<RuntimeValue, Diagnostic> result;
    if (meta.node.kind == GraphNodeKind::PrimitiveCall) {
      result = execute_primitive(meta.node, scratch_store_, workspace_);
    } else if (meta.node.kind == GraphNodeKind::LibraryCtor) {
      result = execute_library_ctor(meta.node, meta.output, scratch_store_);
    } else {
      result =
          execute_library_call(meta.node, meta.output, scratch_store_, workspace_);
    }
    for (std::uint32_t i = 0; i < argc; ++i) {
      scratch_store_.reset(i);
    }
    return result;
  }

  std::variant<RuntimeValue, Diagnostic>
  eval_apply_fast(const RuntimeValue &callee, const RuntimeValue &input_val,
                  const std::string &result_dtype) {
    TYSOR_ASSIGN_OR_RETURN(const Tensor *tensor,
                           require_tensor_ref(input_val));
    if (const auto *closure = std::get_if<LinearClosure>(&callee)) {
      TYSOR_ASSIGN_OR_RETURN(Tensor out,
                             apply_linear(*closure, *tensor, &workspace_));
      return RuntimeValue{std::move(out)};
    }
    if (const auto *closure = std::get_if<EmbeddingClosure>(&callee)) {
      if (closure->num_embeddings <= 0 || closure->embedding_dim <= 0) {
        return runtime_error("Embedding dimensions must be positive");
      }
      const std::vector<std::int64_t> weight_shape{closure->num_embeddings,
                                                   closure->embedding_dim};
      if (!checked_num_elements(weight_shape)) {
        return runtime_error("Embedding weight shape overflows element limit");
      }
      const std::string &dtype =
          result_dtype.empty() ? closure->dtype : result_dtype;
      Tensor weight =
          make_embedding_weight(closure->num_embeddings, closure->embedding_dim,
                                dtype, &workspace_);
      auto result = apply_embedding_with_parameters(
          *tensor, weight, closure->num_embeddings, closure->embedding_dim,
          &workspace_);
      workspace_.release(std::move(weight));
      TYSOR_ASSIGN_OR_RETURN(Tensor out, std::move(result));
      return RuntimeValue{std::move(out)};
    }
    if (const auto *closure = std::get_if<ActivationClosure>(&callee)) {
      switch (closure->op) {
      case OpId::Silu:
        return RuntimeValue{apply_silu(*tensor, &workspace_)};
      case OpId::Gelu:
        return RuntimeValue{apply_gelu(*tensor, &workspace_)};
      case OpId::Tanh:
        return RuntimeValue{apply_tanh(*tensor, &workspace_)};
      case OpId::Sigmoid:
        return RuntimeValue{apply_sigmoid(*tensor, &workspace_)};
      case OpId::Softmax: {
        TYSOR_ASSIGN_OR_RETURN(Tensor out,
                               apply_softmax(*tensor, &workspace_));
        return RuntimeValue{std::move(out)};
      }
      case OpId::Dropout: {
        TYSOR_ASSIGN_OR_RETURN(
            Tensor out,
            apply_dropout(*tensor, closure->probability, &workspace_));
        return RuntimeValue{std::move(out)};
      }
      default:
        break;
      }
    }
    return runtime_error("Unsupported apply callable in runtime interpreter");
  }

  std::variant<RuntimeValue, Diagnostic>
  execute_compiled_fn(const CompiledFunction &fn, const RuntimeValue *args,
                      std::size_t arg_count) {
    if (arg_count != fn.param_count) {
      return runtime_error("Call to '" + fn.name + "' expected " +
                           std::to_string(fn.param_count) +
                           " argument(s), got " + std::to_string(arg_count));
    }
    const std::size_t fp = stack_.size();
    const std::size_t needed = fp + fn.total_slots;
    if (needed > stack_.capacity()) {
      stack_.reserve(std::max(needed, stack_.capacity() * 2));
    }
    stack_.resize(needed);
    for (std::size_t i = 0; i < arg_count; ++i) {
      stack_[fp + i] = args[i];
    }
    auto res = execute_frame(fn, fp);
    stack_.resize(fp);
    return res;
  }

  std::variant<RuntimeValue, Diagnostic>
  execute_frame(const CompiledFunction &fn, std::size_t fp) {
    // Runs on already-allocated [fp .. fp + fn.total_slots] frame without resizing fp away.
    RuntimeValue *locals = stack_.data() + fp;
    const RuntimeValue *globals = globals_.data();
    const RuntimeValue *consts = consts_.data();
    auto read_local = [&](const Operand &op) -> const RuntimeValue & {
      switch (op.kind) {
      case OperandKind::Local:
      case OperandKind::Temp:
        return locals[op.index];
      case OperandKind::Global:
        return globals[op.index];
      case OperandKind::Const:
        return consts[op.index];
      }
      return consts[op.index];
    };
    const Instruction *code = fn.code.data();
    const std::size_t code_len = fn.code.size();
    std::size_t ip = 0;
    while (ip < code_len) {
      const Instruction &inst = code[ip];
      switch (inst.opcode) {
      case OpCode::Move: {
        locals[inst.dst] = read_local(inst.a);
        ++ip;
        break;
      }
      case OpCode::AssignGlobal: {
        globals_[inst.dst] = read_local(inst.a);
        globals = globals_.data();
        ++ip;
        break;
      }
      case OpCode::SetNone: {
        locals[inst.dst] = std::monostate{};
        ++ip;
        break;
      }
      case OpCode::Jump: {
        if (inst.aux <= ip && ++exec_steps_ > kMaxExecSteps) {
          return runtime_error("Execution step limit exceeded");
        }
        ip = inst.aux;
        break;
      }
      case OpCode::JumpIfFalse: {
        const RuntimeValue &cv = read_local(inst.a);
        bool cond = false;
        if (const auto *b = std::get_if<bool>(&cv)) {
          cond = *b;
        } else {
          return runtime_error("Expected bool value");
        }
        ip = cond ? (ip + 1) : inst.aux;
        break;
      }
      case OpCode::JumpIfTrue: {
        const RuntimeValue &cv = read_local(inst.a);
        bool cond = false;
        if (const auto *b = std::get_if<bool>(&cv)) {
          cond = *b;
        } else {
          return runtime_error("Expected bool value");
        }
        ip = cond ? inst.aux : (ip + 1);
        break;
      }
      case OpCode::StepCheck: {
        if (++exec_steps_ > kMaxExecSteps) {
          return runtime_error("Execution step limit exceeded");
        }
        ++ip;
        break;
      }
      case OpCode::LoopInit: {
        TYSOR_ASSIGN_OR_RETURN(std::int64_t start,
                               require_int(read_local(inst.a)));
        TYSOR_ASSIGN_OR_RETURN(std::int64_t end,
                               require_int(read_local(inst.b)));
        if (start >= end) {
          ip = inst.aux;
        } else {
          if (++exec_steps_ > kMaxExecSteps) {
            return runtime_error("Execution step limit exceeded");
          }
          locals[inst.dst] = start;
          locals[inst.dst + 1] = end;
          ++ip;
        }
        break;
      }
      case OpCode::LoopStep: {
        if (++exec_steps_ > kMaxExecSteps) {
          return runtime_error("Execution step limit exceeded");
        }
        auto &iter = std::get<std::int64_t>(locals[inst.dst]);
        const auto limit = std::get<std::int64_t>(locals[inst.b.index]);
        ++iter;
        ip = (iter < limit) ? inst.aux : (ip + 1);
        break;
      }
      case OpCode::Binary: {
        const RuntimeValue &lhs = read_local(inst.a);
        const RuntimeValue &rhs = read_local(inst.b);
        const MirBinaryOp bop = static_cast<MirBinaryOp>(inst.flag);
        if (const auto *li = std::get_if<std::int64_t>(&lhs)) {
          if (const auto *ri = std::get_if<std::int64_t>(&rhs)) {
            const std::int64_t l = *li;
            const std::int64_t r = *ri;
            switch (bop) {
            case MirBinaryOp::Add: {
              const std::int64_t res = l + r;
              if (auto *p = std::get_if<std::int64_t>(&locals[inst.dst])) {
                *p = res;
              } else {
                locals[inst.dst] = res;
              }
              ++ip;
              continue;
            }
            case MirBinaryOp::Sub: {
              const std::int64_t res = l - r;
              if (auto *p = std::get_if<std::int64_t>(&locals[inst.dst])) {
                *p = res;
              } else {
                locals[inst.dst] = res;
              }
              ++ip;
              continue;
            }
            case MirBinaryOp::Mul: {
              const std::int64_t res = l * r;
              if (auto *p = std::get_if<std::int64_t>(&locals[inst.dst])) {
                *p = res;
              } else {
                locals[inst.dst] = res;
              }
              ++ip;
              continue;
            }
            case MirBinaryOp::FloorDiv: {
              if (r == 0) {
                return runtime_error("Division by zero");
              }
              const std::int64_t res =
                  (l == std::numeric_limits<std::int64_t>::min() && r == -1)
                      ? std::numeric_limits<std::int64_t>::min()
                      : ((l / r) - ((l ^ r) < 0 && l % r != 0 ? 1 : 0));
              if (auto *p = std::get_if<std::int64_t>(&locals[inst.dst])) {
                *p = res;
              } else {
                locals[inst.dst] = res;
              }
              ++ip;
              continue;
            }
            case MirBinaryOp::Lt:
              locals[inst.dst] = (l < r);
              ++ip;
              continue;
            case MirBinaryOp::Gt:
              locals[inst.dst] = (l > r);
              ++ip;
              continue;
            case MirBinaryOp::LtEq:
              locals[inst.dst] = (l <= r);
              ++ip;
              continue;
            case MirBinaryOp::GtEq:
              locals[inst.dst] = (l >= r);
              ++ip;
              continue;
            case MirBinaryOp::Eq:
              locals[inst.dst] = (l == r);
              ++ip;
              continue;
            case MirBinaryOp::NotEq:
              locals[inst.dst] = (l != r);
              ++ip;
              continue;
            default:
              break;
            }
          }
        }
        if (const auto *ld = std::get_if<double>(&lhs)) {
          if (const auto *rd = std::get_if<double>(&rhs)) {
            const double l = *ld;
            const double r = *rd;
            switch (bop) {
            case MirBinaryOp::Add: {
              const double res = l + r;
              if (auto *p = std::get_if<double>(&locals[inst.dst])) {
                *p = res;
              } else {
                locals[inst.dst] = res;
              }
              ++ip;
              continue;
            }
            case MirBinaryOp::Sub: {
              const double res = l - r;
              if (auto *p = std::get_if<double>(&locals[inst.dst])) {
                *p = res;
              } else {
                locals[inst.dst] = res;
              }
              ++ip;
              continue;
            }
            case MirBinaryOp::Mul: {
              const double res = l * r;
              if (auto *p = std::get_if<double>(&locals[inst.dst])) {
                *p = res;
              } else {
                locals[inst.dst] = res;
              }
              ++ip;
              continue;
            }
            case MirBinaryOp::Div: {
              if (r == 0.0) {
                return runtime_error("Division by zero");
              }
              const double res = l / r;
              if (auto *p = std::get_if<double>(&locals[inst.dst])) {
                *p = res;
              } else {
                locals[inst.dst] = res;
              }
              ++ip;
              continue;
            }
            default:
              break;
            }
          }
        }
        TYSOR_ASSIGN_OR_RETURN(RuntimeValue val, eval_binary_fast(bop, lhs, rhs));
        locals[inst.dst] = std::move(val);
        ++ip;
        break;
      }
      case OpCode::Construct: {
        const ConstructMeta &meta = fn.constructs[inst.aux];
        RuntimeStruct instance;
        instance.type_name = meta.type_name;
        instance.storage = std::make_shared<RuntimeStructStorage>();
        instance.storage->field_order = meta.field_order;
        instance.storage->field_values.reserve(meta.arg_count);
        for (std::uint32_t i = 0; i < meta.arg_count; ++i) {
          instance.storage->field_values.push_back(
              read_op(fp, fn.extra_operands[meta.arg_start + i]));
        }
        stack_[fp + inst.dst] = RuntimeValue{std::move(instance)};
        ++ip;
        break;
      }
      case OpCode::GetField: {
        const FieldAccessInfo &info = fn.field_accesses[inst.aux];
        const RuntimeValue &obj = read_op(fp, inst.a);
        const auto *s = std::get_if<RuntimeStruct>(&obj);
        if (s == nullptr || !s->storage) {
          return runtime_error("Cannot access field '" + info.field_name +
                               "' on non-struct runtime value");
        }
        std::optional<std::size_t> fidx;
        if (info.field_idx >= 0 && s->storage->field_order &&
            static_cast<std::size_t>(info.field_idx) <
                s->storage->field_order->size() &&
            (*s->storage->field_order)[static_cast<std::size_t>(
                info.field_idx)] == info.field_name) {
          fidx = static_cast<std::size_t>(info.field_idx);
        } else {
          fidx = find_field_index(*s->storage, info.field_name);
        }
        if (!fidx || *fidx >= s->storage->field_values.size()) {
          return runtime_error("Unknown runtime field '" + info.field_name +
                               "' on struct '" + s->type_name + "'");
        }
        stack_[fp + inst.dst] = s->storage->field_values[*fidx];
        ++ip;
        break;
      }
      case OpCode::SetField: {
        const SetFieldMeta &meta = fn.set_fields[inst.aux];
        RuntimeValue new_val = read_op(fp, inst.a);
        RuntimeValue &root_ref = meta.root_is_global
                                     ? globals_[meta.root_slot]
                                     : stack_[fp + meta.root_slot];
        if (auto diag =
                set_struct_field_cow(root_ref, meta, 0, std::move(new_val))) {
          return *diag;
        }
        ++ip;
        break;
      }
      case OpCode::MakeList: {
        RuntimeList out;
        out.storage = std::make_shared<RuntimeListStorage>();
        out.storage->elements.reserve(inst.count);
        for (std::uint16_t i = 0; i < inst.count; ++i) {
          out.storage->elements.push_back(
              read_op(fp, fn.extra_operands[inst.aux + i]));
        }
        stack_[fp + inst.dst] = RuntimeValue{std::move(out)};
        ++ip;
        break;
      }
      case OpCode::CallUser: {
        const CallUserMeta &meta = fn.user_calls[inst.aux];
        if (++exec_steps_ > kMaxExecSteps) {
          return runtime_error("Execution step limit exceeded");
        }
        if (in_call_[meta.fn_id]) {
          return runtime_error(
              "Recursive execution is not supported for function '" +
              callables_[meta.fn_id].name + "'");
        }
        if (auto diag = ensure_compiled(meta.fn_id)) {
          return *diag;
        }
        consts = consts_.data();
        const CompiledFunction &callee = compiled_fns_[meta.fn_id];
        if (meta.arg_count != callee.param_count) {
          return runtime_error("Call to '" + callee.name + "' expected " +
                               std::to_string(callee.param_count) +
                               " argument(s), got " +
                               std::to_string(meta.arg_count));
        }
        const std::size_t child_fp = stack_.size();
        const std::size_t needed = child_fp + callee.total_slots;
        if (needed > stack_.capacity()) {
          stack_.reserve(std::max(needed, stack_.capacity() * 2));
        }
        stack_.resize(needed);
        locals = stack_.data() + fp;
        for (std::uint32_t i = 0; i < meta.arg_count; ++i) {
          stack_[child_fp + i] =
              read_local(fn.extra_operands[meta.arg_start + i]);
        }
        in_call_[meta.fn_id] = 1;
        auto call_res = execute_frame(callee, child_fp);
        in_call_[meta.fn_id] = 0;
        stack_.resize(child_fp);
        locals = stack_.data() + fp;
        globals = globals_.data();
        consts = consts_.data();
        TYSOR_ASSIGN_OR_RETURN(RuntimeValue val, std::move(call_res));
        locals[inst.dst] = std::move(val);
        ++ip;
        break;
      }
      case OpCode::CallBuiltin: {
        const CallBuiltinMeta &meta = fn.builtin_calls[inst.aux];
        TYSOR_ASSIGN_OR_RETURN(RuntimeValue val,
                               exec_builtin(fp, fn, inst, meta));
        stack_[fp + inst.dst] = std::move(val);
        ++ip;
        break;
      }
      case OpCode::CallTensorConst: {
        const TensorConstMeta &meta = fn.tensor_consts[inst.aux];
        TensorData data = workspace_.acquire(meta.flat_values.size());
        auto &storage = data.writable_storage();
        storage.insert(storage.end(), meta.flat_values.begin(),
                       meta.flat_values.end());
        stack_[fp + inst.dst] = RuntimeValue{
            Tensor{meta.shape, std::move(data), meta.dtype}};
        ++ip;
        break;
      }
      case OpCode::CallTensorDyn: {
        const TensorDynMeta &meta = fn.tensor_dyns[inst.aux];
        TensorData data = workspace_.acquire(meta.arg_count);
        auto &storage = data.writable_storage();
        storage.reserve(meta.arg_count);
        for (std::uint32_t i = 0; i < meta.arg_count; ++i) {
          TYSOR_ASSIGN_OR_RETURN(
              double number,
              require_number(read_op(fp, fn.extra_operands[meta.arg_start + i])));
          storage.push_back(static_cast<float>(number));
        }
        stack_[fp + inst.dst] = RuntimeValue{
            Tensor{meta.shape, std::move(data), meta.dtype}};
        ++ip;
        break;
      }
      case OpCode::Apply: {
        TYSOR_ASSIGN_OR_RETURN(
            RuntimeValue val,
            eval_apply_fast(read_op(fp, inst.a), read_op(fp, inst.b),
                            fn.apply_dtypes[inst.aux]));
        stack_[fp + inst.dst] = std::move(val);
        ++ip;
        break;
      }
      case OpCode::Return: {
        return read_op(fp, inst.a);
      }
      case OpCode::ReturnNone: {
        return RuntimeValue{std::monostate{}};
      }
      case OpCode::RuntimeError: {
        return runtime_error(fn.errors[inst.aux]);
      }
      }
    }
    return RuntimeValue{std::monostate{}};
  }
};

} // namespace

GraphExecutionResultVariant execute_frontend_module(
    const MirModule &module, const std::string &entry,
    const GraphExecutorOptions &options) {
  RuntimeTensorWorkspace local_workspace;
  RuntimeTensorWorkspace &workspace = options.tensor_workspace != nullptr
                                          ? *options.tensor_workspace
                                          : local_workspace;
  FrontendInterpreter interpreter(module, options, workspace);
  return interpreter.run(entry);
}
