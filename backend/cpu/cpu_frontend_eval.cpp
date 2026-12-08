#include "cpu_forward_internal.h"
#include "graph_internal.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace {

using namespace cpu_forward_detail;

enum class ControlFlowSignal {
  None,
  Break,
  Return,
};

struct CallableView {
  std::string name;
  FeType return_type;
  const std::vector<std::pair<std::string, FeType>> *params = nullptr;
  const std::vector<FeStmt> *body = nullptr;
};

std::optional<CallableView> find_callable(const LoweredModule &module,
                                          const std::string &name) {
  for (const auto &layer : module.layers) {
    if (layer.name == name) {
      return CallableView{layer.name, layer.returnType, &layer.params,
                          &layer.body};
    }
  }
  for (const auto &fn : module.functions) {
    if (fn.name == name) {
      return CallableView{fn.name, fn.returnType, &fn.params, &fn.body};
    }
  }
  return std::nullopt;
}

class FrontendInterpreter {
public:
  FrontendInterpreter(const LoweredModule &module,
                      const GraphExecutorOptions &options,
                      RuntimeTensorWorkspace &workspace)
      : module_(module), options_(options), workspace_(workspace) {}

  std::variant<GraphExecutionResult, Diagnostic>
  run(const std::string &entry) {
    scopes_.push_back({});
    ControlFlowSignal flow = ControlFlowSignal::None;
    std::optional<RuntimeValue> ret;
    for (const auto &stmt : module_.globals) {
      if (auto diagnostic = exec_stmt(stmt, flow, ret)) {
        return *diagnostic;
      }
      if (flow != ControlFlowSignal::None) {
        return runtime_error("Invalid control flow in global scope");
      }
    }

    auto target = find_callable(module_, entry);
    if (!target) {
      return runtime_error("Entry function '" + entry +
                           "' not found in lowered module");
    }

    std::vector<RuntimeValue> args;
    args.reserve(target->params->size());
    for (const auto &param : *target->params) {
      if (param.second.kind != FeTypeKind::Tensor) {
        return runtime_error(
            "Runtime interpreter currently supports tensor entry parameters only");
      }
      GraphValue synthetic;
      synthetic.name = param.first;
      synthetic.type = param.second;
      synthetic.isParameter = true;
      synthetic.tensorType =
          graph_detail::tensor_type_from_fe_type(param.second);
      auto shape = resolve_tensor_argument_shape(synthetic, options_,
                                                 DiagnosticCode::RuntimeError);
      if (const auto *diagnostic = std::get_if<Diagnostic>(&shape)) {
        return *diagnostic;
      }
      args.push_back(make_synthetic_tensor(
          std::get<std::vector<std::int64_t>>(shape),
          param.second.tensorDtype.value_or("float32"), &workspace_));
    }

    TYSOR_ASSIGN_OR_RETURN(RuntimeValue value,
                           invoke_callable(*target, args));
    GraphExecutionResult result;
    if (target->return_type.kind != FeTypeKind::None) {
      TYSOR_ASSIGN_OR_RETURN(GraphRuntimeValue public_value,
                             to_graph_value(value));
      result.outputs[0] = std::move(public_value);
    }
    return result;
  }

private:
  const LoweredModule &module_;
  const GraphExecutorOptions &options_;
  RuntimeTensorWorkspace &workspace_;
  std::vector<std::map<std::string, RuntimeValue>> scopes_;
  std::set<std::string> active_calls_;
  std::size_t eval_depth_ = 0;
  std::size_t exec_steps_ = 0;
  static constexpr std::size_t kMaxEvalDepth = 512;
  static constexpr std::size_t kMaxExecSteps = 10'000'000;

  struct EvalDepthGuard {
    std::size_t &depth;
    explicit EvalDepthGuard(std::size_t &d) : depth(d) { ++depth; }
    ~EvalDepthGuard() { --depth; }
  };

  void bind_var(const std::string &name, RuntimeValue value) {
    scopes_.back()[name] = std::move(value);
  }

  void assign_var(const std::string &name, RuntimeValue value) {
    for (auto scope = scopes_.rbegin(); scope != scopes_.rend(); ++scope) {
      auto found = scope->find(name);
      if (found != scope->end()) {
        found->second = std::move(value);
        return;
      }
    }
    scopes_.back()[name] = std::move(value);
  }

  std::optional<RuntimeValue> lookup_var(const std::string &name) const {
    for (auto scope = scopes_.rbegin(); scope != scopes_.rend(); ++scope) {
      auto found = scope->find(name);
      if (found != scope->end()) {
        return found->second;
      }
    }
    return std::nullopt;
  }

  RuntimeValue *lookup_var_mut(const std::string &name) {
    for (auto scope = scopes_.rbegin(); scope != scopes_.rend(); ++scope) {
      auto found = scope->find(name);
      if (found != scope->end()) {
        return &found->second;
      }
    }
    return nullptr;
  }

  std::optional<Diagnostic>
  set_struct_field_cow(RuntimeValue &target,
                       const std::vector<std::string> &field_path,
                       std::size_t depth, RuntimeValue new_val) {
    auto *s = std::get_if<RuntimeStruct>(&target);
    if (s == nullptr || !s->storage) {
      return runtime_error("Cannot assign field on non-struct runtime value");
    }
    if (s->storage.use_count() > 1) {
      s->storage = std::make_shared<RuntimeStructStorage>(*s->storage);
    }
    const std::string &fname = field_path[depth];
    auto field_it = s->storage->fields.find(fname);
    if (field_it == s->storage->fields.end()) {
      return runtime_error("Unknown runtime field '" + fname + "' on struct '" +
                           s->type_name + "'");
    }
    if (depth + 1 == field_path.size()) {
      field_it->second = std::move(new_val);
      return std::nullopt;
    }
    return set_struct_field_cow(field_it->second, field_path, depth + 1,
                                std::move(new_val));
  }

  static std::variant<bool, Diagnostic>
  runtime_values_equal(const RuntimeValue &lhs, const RuntimeValue &rhs) {
    if (std::holds_alternative<std::monostate>(lhs) ||
        std::holds_alternative<std::monostate>(rhs)) {
      return std::holds_alternative<std::monostate>(lhs) &&
             std::holds_alternative<std::monostate>(rhs);
    }
    if (std::holds_alternative<bool>(lhs) &&
        std::holds_alternative<bool>(rhs)) {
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
      if (ls.storage->field_order != rs.storage->field_order) {
        return false;
      }
      for (const auto &fname : ls.storage->field_order) {
        auto lit = ls.storage->fields.find(fname);
        auto rit = rs.storage->fields.find(fname);
        if (lit == ls.storage->fields.end() ||
            rit == rs.storage->fields.end()) {
          return false;
        }
        TYSOR_ASSIGN_OR_RETURN(bool eq,
                               runtime_values_equal(lit->second, rit->second));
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
            bool eq,
            runtime_values_equal(ll.storage->elements[i],
                                 rl.storage->elements[i]));
        if (!eq) {
          return false;
        }
      }
      return true;
    }
    if (std::holds_alternative<SimpleTensor>(lhs) &&
        std::holds_alternative<SimpleTensor>(rhs)) {
      const auto &lt = std::get<SimpleTensor>(lhs);
      const auto &rt = std::get<SimpleTensor>(rhs);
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

  std::variant<RuntimeValue, Diagnostic>
  invoke_callable(const CallableView &callable,
                  const std::vector<RuntimeValue> &args) {
    if (active_calls_.find(callable.name) != active_calls_.end()) {
      return runtime_error(
          "Recursive execution is not supported for function '" +
          callable.name + "'");
    }
    if (args.size() != callable.params->size()) {
      return runtime_error("Call to '" + callable.name + "' expected " +
                           std::to_string(callable.params->size()) +
                           " argument(s), got " + std::to_string(args.size()));
    }
    active_calls_.insert(callable.name);
    scopes_.push_back({});
    for (std::size_t index = 0; index < args.size(); ++index) {
      bind_var((*callable.params)[index].first, args[index]);
    }
    ControlFlowSignal flow = ControlFlowSignal::None;
    std::optional<RuntimeValue> ret;
    std::optional<Diagnostic> failure;
    for (const auto &stmt : *callable.body) {
      failure = exec_stmt(stmt, flow, ret);
      if (failure || flow != ControlFlowSignal::None) {
        break;
      }
    }
    scopes_.pop_back();
    active_calls_.erase(callable.name);
    if (failure) {
      return *failure;
    }
    if (flow == ControlFlowSignal::Break) {
      return runtime_error("'break' escaped loop boundary");
    }
    if (ret) {
      return std::move(*ret);
    }
    if (callable.return_type.kind == FeTypeKind::None) {
      return RuntimeValue{std::monostate{}};
    }
    return runtime_error("Function '" + callable.name +
                         "' exited without returning a value");
  }

  std::optional<Diagnostic> exec_stmt(const FeStmt &stmt,
                                      ControlFlowSignal &flow,
                                      std::optional<RuntimeValue> &ret) {
    if (++exec_steps_ > kMaxExecSteps) {
      return runtime_error("Execution step limit exceeded");
    }
    if (eval_depth_ >= kMaxEvalDepth) {
      return runtime_error("Maximum statement nesting depth exceeded");
    }
    EvalDepthGuard depth_guard(eval_depth_);
    if (const auto *decl = std::get_if<FeVarDeclStmt>(&stmt.kind)) {
      if (decl->hasValue && decl->value) {
        TYSOR_ASSIGN_OR_RETURN(RuntimeValue val, eval_expr(decl->value));
        bind_var(decl->name, std::move(val));
      } else {
        bind_var(decl->name, RuntimeValue{std::monostate{}});
      }
      return std::nullopt;
    }
    if (const auto *assign = std::get_if<FeAssignStmt>(&stmt.kind)) {
      TYSOR_ASSIGN_OR_RETURN(RuntimeValue val, eval_expr(assign->value));
      assign_var(assign->name, std::move(val));
      return std::nullopt;
    }
    if (const auto *field_assign = std::get_if<FeFieldAssignStmt>(&stmt.kind)) {
      RuntimeValue *root_var = lookup_var_mut(field_assign->rootVar);
      if (root_var == nullptr) {
        return runtime_error("Undefined runtime variable '" +
                             field_assign->rootVar + "'");
      }
      TYSOR_ASSIGN_OR_RETURN(RuntimeValue val, eval_expr(field_assign->value));
      return set_struct_field_cow(*root_var, field_assign->fieldPath, 0,
                                  std::move(val));
    }
    if (const auto *expr_stmt = std::get_if<FeExprStmt>(&stmt.kind)) {
      TYSOR_ASSIGN_OR_RETURN(RuntimeValue val, eval_expr(expr_stmt->value));
      (void)val;
      return std::nullopt;
    }
    if (const auto *ret_stmt = std::get_if<FeReturnStmt>(&stmt.kind)) {
      TYSOR_ASSIGN_OR_RETURN(RuntimeValue val, eval_expr(ret_stmt->value));
      ret = std::move(val);
      flow = ControlFlowSignal::Return;
      return std::nullopt;
    }
    if (std::holds_alternative<FeBreakStmt>(stmt.kind)) {
      flow = ControlFlowSignal::Break;
      return std::nullopt;
    }
    if (const auto *if_stmt = std::get_if<FeIfStmt>(&stmt.kind)) {
      TYSOR_ASSIGN_OR_RETURN(RuntimeValue cond_val,
                             eval_expr(if_stmt->condition));
      TYSOR_ASSIGN_OR_RETURN(bool cond, require_bool(cond_val));
      if (cond) {
        return exec_block(if_stmt->thenBody, flow, ret);
      }
      for (const auto &branch : if_stmt->elifBodies) {
        TYSOR_ASSIGN_OR_RETURN(RuntimeValue branch_val,
                               eval_expr(branch.condition));
        TYSOR_ASSIGN_OR_RETURN(bool branch_cond, require_bool(branch_val));
        if (branch_cond) {
          return exec_block(branch.body, flow, ret);
        }
      }
      if (!if_stmt->elseBody.empty()) {
        return exec_block(if_stmt->elseBody, flow, ret);
      }
      return std::nullopt;
    }
    if (const auto *loop_stmt = std::get_if<FeLoopStmt>(&stmt.kind)) {
      return exec_loop(*loop_stmt, flow, ret);
    }
    return runtime_error("Unsupported statement in runtime interpreter");
  }

  std::optional<Diagnostic> exec_block(const std::vector<FeStmt> &body,
                                       ControlFlowSignal &flow,
                                       std::optional<RuntimeValue> &ret) {
    scopes_.push_back({});
    std::optional<Diagnostic> failure;
    for (const auto &stmt : body) {
      failure = exec_stmt(stmt, flow, ret);
      if (failure || flow != ControlFlowSignal::None) {
        break;
      }
    }
    scopes_.pop_back();
    return failure;
  }

  std::optional<Diagnostic> exec_loop(const FeLoopStmt &loop_stmt,
                                      ControlFlowSignal &flow,
                                      std::optional<RuntimeValue> &ret) {
    if (loop_stmt.isRange) {
      TYSOR_ASSIGN_OR_RETURN(RuntimeValue start_val,
                             eval_expr(loop_stmt.rangeStart));
      TYSOR_ASSIGN_OR_RETURN(RuntimeValue end_val,
                             eval_expr(loop_stmt.rangeEnd));
      TYSOR_ASSIGN_OR_RETURN(std::int64_t start, require_int(start_val));
      TYSOR_ASSIGN_OR_RETURN(std::int64_t end, require_int(end_val));
      for (std::int64_t i = start; i < end; ++i) {
        if (++exec_steps_ > kMaxExecSteps) {
          return runtime_error("Execution step limit exceeded");
        }
        scopes_.push_back({});
        if (loop_stmt.iterVar) {
          bind_var(*loop_stmt.iterVar, RuntimeValue{i});
        }
        std::optional<Diagnostic> failure;
        for (const auto &stmt : loop_stmt.body) {
          failure = exec_stmt(stmt, flow, ret);
          if (failure || flow != ControlFlowSignal::None) {
            break;
          }
        }
        scopes_.pop_back();
        if (failure) {
          return failure;
        }
        if (flow == ControlFlowSignal::Break) {
          flow = ControlFlowSignal::None;
          break;
        }
        if (flow == ControlFlowSignal::Return) {
          break;
        }
      }
      return std::nullopt;
    }

    while (true) {
      if (++exec_steps_ > kMaxExecSteps) {
        return runtime_error("Execution step limit exceeded");
      }
      TYSOR_ASSIGN_OR_RETURN(RuntimeValue cond_val,
                             eval_expr(loop_stmt.condition));
      TYSOR_ASSIGN_OR_RETURN(bool cond, require_bool(cond_val));
      if (!cond) {
        break;
      }
      if (auto diagnostic = exec_block(loop_stmt.body, flow, ret)) {
        return diagnostic;
      }
      if (flow == ControlFlowSignal::Break) {
        flow = ControlFlowSignal::None;
        break;
      }
      if (flow == ControlFlowSignal::Return) {
        break;
      }
    }
    return std::nullopt;
  }

  std::variant<RuntimeValue, Diagnostic> eval_expr(const FeExprPtr &expr) {
    if (!expr) {
      return runtime_error("Runtime interpreter expected expression");
    }
    if (eval_depth_ >= kMaxEvalDepth) {
      return runtime_error("Maximum expression evaluation depth exceeded");
    }
    EvalDepthGuard depth_guard(eval_depth_);
    if (const auto *constant = std::get_if<FeConstantExpr>(&expr->kind)) {
      return constant_to_runtime_value(constant->value);
    }
    if (const auto *var = std::get_if<FeVarExpr>(&expr->kind)) {
      auto found = lookup_var(var->symbol);
      if (!found) {
        return runtime_error("Undefined runtime variable '" + var->symbol +
                             "'");
      }
      return *found;
    }
    if (const auto *binary = std::get_if<FeBinaryExpr>(&expr->kind)) {
      return eval_binary(*binary);
    }
    if (const auto *ternary = std::get_if<FeIfThenElseExpr>(&expr->kind)) {
      TYSOR_ASSIGN_OR_RETURN(RuntimeValue cond_val,
                             eval_expr(ternary->condition));
      TYSOR_ASSIGN_OR_RETURN(bool cond, require_bool(cond_val));
      return eval_expr(cond ? ternary->thenExpr : ternary->elseExpr);
    }
    if (const auto *call = std::get_if<FeCallExpr>(&expr->kind)) {
      return eval_call(*call, expr->type);
    }
    if (const auto *apply = std::get_if<FeApplyExpr>(&expr->kind)) {
      return eval_apply(*apply, expr->type);
    }
    if (const auto *construct = std::get_if<FeConstructExpr>(&expr->kind)) {
      RuntimeStruct instance;
      instance.type_name = construct->structName;
      instance.storage = std::make_shared<RuntimeStructStorage>();
      instance.storage->field_order.reserve(construct->fields.size());
      for (const auto &field : construct->fields) {
        TYSOR_ASSIGN_OR_RETURN(RuntimeValue val, eval_expr(field.second));
        instance.storage->field_order.push_back(field.first);
        instance.storage->fields[field.first] = std::move(val);
      }
      return RuntimeValue{std::move(instance)};
    }
    if (const auto *access = std::get_if<FeFieldAccessExpr>(&expr->kind)) {
      TYSOR_ASSIGN_OR_RETURN(RuntimeValue obj, eval_expr(access->object));
      const auto *s = std::get_if<RuntimeStruct>(&obj);
      if (s == nullptr || !s->storage) {
        return runtime_error("Cannot access field '" + access->fieldName +
                             "' on non-struct runtime value");
      }
      auto it = s->storage->fields.find(access->fieldName);
      if (it == s->storage->fields.end()) {
        return runtime_error("Unknown runtime field '" + access->fieldName +
                             "' on struct '" + s->type_name + "'");
      }
      return it->second;
    }
    if (const auto *list = std::get_if<FeListExpr>(&expr->kind)) {
      RuntimeList out;
      out.storage = std::make_shared<RuntimeListStorage>();
      out.storage->elements.reserve(list->elements.size());
      for (const auto &element : list->elements) {
        TYSOR_ASSIGN_OR_RETURN(RuntimeValue item, eval_expr(element));
        out.storage->elements.push_back(std::move(item));
      }
      return RuntimeValue{std::move(out)};
    }
    return runtime_error("Unsupported expression in runtime interpreter");
  }

  std::variant<RuntimeValue, Diagnostic>
  eval_binary(const FeBinaryExpr &binary) {
    if (binary.op == FeBinaryOp::Not) {
      TYSOR_ASSIGN_OR_RETURN(RuntimeValue lhs, eval_expr(binary.lhs));
      TYSOR_ASSIGN_OR_RETURN(bool value, require_bool(lhs));
      return RuntimeValue{!value};
    }
    if (binary.op == FeBinaryOp::And || binary.op == FeBinaryOp::Or) {
      TYSOR_ASSIGN_OR_RETURN(RuntimeValue lhs, eval_expr(binary.lhs));
      TYSOR_ASSIGN_OR_RETURN(bool left, require_bool(lhs));
      if (binary.op == FeBinaryOp::And && !left) {
        return RuntimeValue{false};
      }
      if (binary.op == FeBinaryOp::Or && left) {
        return RuntimeValue{true};
      }
      TYSOR_ASSIGN_OR_RETURN(RuntimeValue rhs, eval_expr(binary.rhs));
      TYSOR_ASSIGN_OR_RETURN(bool right, require_bool(rhs));
      return RuntimeValue{right};
    }

    TYSOR_ASSIGN_OR_RETURN(RuntimeValue lhs, eval_expr(binary.lhs));
    TYSOR_ASSIGN_OR_RETURN(RuntimeValue rhs, eval_expr(binary.rhs));
    if (std::holds_alternative<SimpleTensor>(lhs) ||
        std::holds_alternative<SimpleTensor>(rhs)) {
      RuntimeValueStore store(2);
      store.set(0, std::move(lhs));
      store.set(1, std::move(rhs));
      GraphNode node{
          GraphNodeKind::Binary, 2,         std::string{}, std::nullopt,
          binary.op,             FeValue::none(), {0, 1},
      };
      return execute_binary(node, store, workspace_);
    }

    if (binary.op == FeBinaryOp::Eq || binary.op == FeBinaryOp::NotEq) {
      TYSOR_ASSIGN_OR_RETURN(bool equal, runtime_values_equal(lhs, rhs));
      return RuntimeValue{binary.op == FeBinaryOp::Eq ? equal : !equal};
    }

    if (std::holds_alternative<std::string>(lhs) &&
        std::holds_alternative<std::string>(rhs)) {
      const auto &l = std::get<std::string>(lhs);
      const auto &r = std::get<std::string>(rhs);
      switch (binary.op) {
      case FeBinaryOp::Add:
        return RuntimeValue{l + r};
      case FeBinaryOp::Lt:
        return RuntimeValue{l < r};
      case FeBinaryOp::Gt:
        return RuntimeValue{l > r};
      case FeBinaryOp::LtEq:
        return RuntimeValue{l <= r};
      case FeBinaryOp::GtEq:
        return RuntimeValue{l >= r};
      default:
        return runtime_error("Unsupported binary operator for strings");
      }
    }

    if (std::holds_alternative<std::int64_t>(lhs) &&
        std::holds_alternative<std::int64_t>(rhs)) {
      const auto l = std::get<std::int64_t>(lhs);
      const auto r = std::get<std::int64_t>(rhs);
      switch (binary.op) {
      case FeBinaryOp::Add:
        return RuntimeValue{l + r};
      case FeBinaryOp::Sub:
        return RuntimeValue{l - r};
      case FeBinaryOp::Mul:
        return RuntimeValue{l * r};
      case FeBinaryOp::FloorDiv:
        if (r == 0) {
          return runtime_error("Division by zero");
        }
        return RuntimeValue{static_cast<std::int64_t>(
            std::floor(static_cast<double>(l) / static_cast<double>(r)))};
      case FeBinaryOp::Lt:
        return RuntimeValue{l < r};
      case FeBinaryOp::Gt:
        return RuntimeValue{l > r};
      case FeBinaryOp::LtEq:
        return RuntimeValue{l <= r};
      case FeBinaryOp::GtEq:
        return RuntimeValue{l >= r};
      default:
        break;
      }
    }

    TYSOR_ASSIGN_OR_RETURN(double l, require_number(lhs));
    TYSOR_ASSIGN_OR_RETURN(double r, require_number(rhs));
    switch (binary.op) {
    case FeBinaryOp::Add:
      return RuntimeValue{l + r};
    case FeBinaryOp::Sub:
      return RuntimeValue{l - r};
    case FeBinaryOp::Mul:
      return RuntimeValue{l * r};
    case FeBinaryOp::Div:
      if (r == 0.0) {
        return runtime_error("Division by zero");
      }
      return RuntimeValue{l / r};
    case FeBinaryOp::FloorDiv:
      if (r == 0.0) {
        return runtime_error("Division by zero");
      }
      return RuntimeValue{std::floor(l / r)};
    case FeBinaryOp::Lt:
      return RuntimeValue{l < r};
    case FeBinaryOp::Gt:
      return RuntimeValue{l > r};
    case FeBinaryOp::LtEq:
      return RuntimeValue{l <= r};
    case FeBinaryOp::GtEq:
      return RuntimeValue{l >= r};
    default:
      return runtime_error("Unsupported scalar binary operator");
    }
  }

  std::optional<Diagnostic>
  extract_tensor_list(const FeExprPtr &expr, std::vector<std::int64_t> &shape,
                      std::vector<float> &flat_values) {
    const auto *list = expr ? std::get_if<FeListExpr>(&expr->kind) : nullptr;
    if (list == nullptr) {
      return runtime_error("tensor() expects a list literal argument");
    }
    if (list->elements.empty()) {
      return runtime_error("tensor() cannot be constructed from an empty list");
    }
    shape.push_back(static_cast<std::int64_t>(list->elements.size()));
    const bool expect_nested =
        std::holds_alternative<FeListExpr>(list->elements.front()->kind);
    std::vector<std::int64_t> expected_subshape;
    for (std::size_t idx = 0; idx < list->elements.size(); ++idx) {
      const FeExprPtr &element = list->elements[idx];
      if (expect_nested) {
        if (!element || !std::holds_alternative<FeListExpr>(element->kind)) {
          return runtime_error("tensor() nested lists must have uniform depth");
        }
        std::vector<std::int64_t> subshape;
        if (auto diagnostic =
                extract_tensor_list(element, subshape, flat_values)) {
          return diagnostic;
        }
        if (idx == 0) {
          expected_subshape = std::move(subshape);
        } else if (subshape != expected_subshape) {
          return runtime_error(
              "tensor() nested lists must have rectangular shape");
        }
      } else {
        if (element && std::holds_alternative<FeListExpr>(element->kind)) {
          return runtime_error("tensor() nested lists must have uniform depth");
        }
        TYSOR_ASSIGN_OR_RETURN(RuntimeValue item, eval_expr(element));
        TYSOR_ASSIGN_OR_RETURN(double number, require_number(item));
        flat_values.push_back(static_cast<float>(number));
      }
    }
    if (expect_nested) {
      shape.insert(shape.end(), expected_subshape.begin(),
                   expected_subshape.end());
    }
    return std::nullopt;
  }

  std::variant<RuntimeValue, Diagnostic> eval_call(const FeCallExpr &call,
                                                   const FeType &result_type) {
    if (identifiesOp(call.callee, OpId::Tensor)) {
      if (call.args.size() != 1) {
        return runtime_error("tensor() expects exactly 1 list argument");
      }
      std::vector<std::int64_t> shape;
      std::vector<float> flat_values;
      TYSOR_RETURN_IF_ERROR(
          extract_tensor_list(call.args[0].value, shape, flat_values));
      TensorData data = workspace_.acquire(flat_values.size());
      auto &storage = data.writable_storage();
      storage.insert(storage.end(), flat_values.begin(), flat_values.end());
      return RuntimeValue{SimpleTensor{
          std::move(shape), std::move(data),
          result_type.tensorDtype.value_or("float32")}};
    }

    std::vector<RuntimeValue> evaluated_args;
    evaluated_args.reserve(call.args.size());
    for (const auto &arg : call.args) {
      TYSOR_ASSIGN_OR_RETURN(RuntimeValue val, eval_expr(arg.value));
      evaluated_args.push_back(std::move(val));
    }

    const std::optional<OpId> op_id = lookupOpId(call.callee);
    if (!op_id) {
      if (auto callee = find_callable(module_, call.callee)) {
        return invoke_callable(*callee, evaluated_args);
      }
      return runtime_error("Undefined runtime callable '" + call.callee + "'");
    }

    if (*op_id == OpId::Len) {
      if (evaluated_args.size() != 1) {
        return runtime_error("len() expects 1 argument");
      }
      if (const auto *s = std::get_if<std::string>(&evaluated_args[0])) {
        return RuntimeValue{static_cast<std::int64_t>(s->size())};
      }
      if (const auto *lst = std::get_if<RuntimeList>(&evaluated_args[0])) {
        return RuntimeValue{static_cast<std::int64_t>(
            lst->storage ? lst->storage->elements.size() : 0)};
      }
      return runtime_error("len() expects a str or list argument");
    }
    if (*op_id == OpId::CharAt) {
      if (evaluated_args.size() != 2) {
        return runtime_error("char_at() expects 2 arguments");
      }
      const auto *s = std::get_if<std::string>(&evaluated_args[0]);
      if (s == nullptr) {
        return runtime_error("char_at() expects a str first argument");
      }
      TYSOR_ASSIGN_OR_RETURN(std::int64_t idx, require_int(evaluated_args[1]));
      if (idx < 0 || static_cast<std::size_t>(idx) >= s->size()) {
        return runtime_error("char_at() index out of bounds");
      }
      return RuntimeValue{std::string(1, (*s)[static_cast<std::size_t>(idx)])};
    }
    if (*op_id == OpId::Substr) {
      if (evaluated_args.size() != 3) {
        return runtime_error("substr() expects 3 arguments");
      }
      const auto *s = std::get_if<std::string>(&evaluated_args[0]);
      if (s == nullptr) {
        return runtime_error("substr() expects a str first argument");
      }
      TYSOR_ASSIGN_OR_RETURN(std::int64_t start,
                             require_int(evaluated_args[1]));
      TYSOR_ASSIGN_OR_RETURN(std::int64_t count,
                             require_int(evaluated_args[2]));
      if (start < 0 || count < 0 ||
          static_cast<std::size_t>(start) > s->size()) {
        return runtime_error("substr() range out of bounds");
      }
      return RuntimeValue{s->substr(static_cast<std::size_t>(start),
                                    static_cast<std::size_t>(count))};
    }
    if (*op_id == OpId::IntToStr) {
      if (evaluated_args.size() != 1) {
        return runtime_error("int_to_str() expects 1 argument");
      }
      TYSOR_ASSIGN_OR_RETURN(std::int64_t n, require_int(evaluated_args[0]));
      return RuntimeValue{std::to_string(n)};
    }
    if (*op_id == OpId::ListGet) {
      if (evaluated_args.size() != 2) {
        return runtime_error("list_get() expects 2 arguments");
      }
      const auto *lst = std::get_if<RuntimeList>(&evaluated_args[0]);
      if (lst == nullptr || !lst->storage) {
        return runtime_error("list_get() expects a list first argument");
      }
      TYSOR_ASSIGN_OR_RETURN(std::int64_t idx, require_int(evaluated_args[1]));
      if (idx < 0 ||
          static_cast<std::size_t>(idx) >= lst->storage->elements.size()) {
        return runtime_error("list_get() index out of bounds");
      }
      return lst->storage->elements[static_cast<std::size_t>(idx)];
    }
    if (*op_id == OpId::ListAppend) {
      if (evaluated_args.size() != 2) {
        return runtime_error("list_append() expects 2 arguments");
      }
      auto *lst = std::get_if<RuntimeList>(&evaluated_args[0]);
      if (lst == nullptr || !lst->storage) {
        return runtime_error("list_append() expects a list first argument");
      }
      if (lst->storage.use_count() > 1) {
        lst->storage = std::make_shared<RuntimeListStorage>(*lst->storage);
      }
      lst->storage->elements.push_back(std::move(evaluated_args[1]));
      return RuntimeValue{std::move(*lst)};
    }
    if (*op_id == OpId::ListPop) {
      if (evaluated_args.size() != 1) {
        return runtime_error("list_pop() expects 1 argument");
      }
      auto *lst = std::get_if<RuntimeList>(&evaluated_args[0]);
      if (lst == nullptr || !lst->storage || lst->storage->elements.empty()) {
        return runtime_error("list_pop() expects a non-empty list");
      }
      if (lst->storage.use_count() > 1) {
        lst->storage = std::make_shared<RuntimeListStorage>(*lst->storage);
      }
      lst->storage->elements.pop_back();
      return RuntimeValue{std::move(*lst)};
    }

    RuntimeValueStore store(evaluated_args.size());
    std::vector<std::size_t> input_ids;
    input_ids.reserve(evaluated_args.size());
    for (std::size_t index = 0; index < evaluated_args.size(); ++index) {
      store.set(index, std::move(evaluated_args[index]));
      input_ids.push_back(index);
    }

    const bool is_ctor = result_type.kind == FeTypeKind::Callable ||
                         isCallableLibraryOp(call.callee);
    const GraphNodeKind kind = is_ctor
                                   ? GraphNodeKind::LibraryCtor
                                   : (isPrimitiveTensorOp(call.callee)
                                          ? GraphNodeKind::PrimitiveCall
                                          : GraphNodeKind::LibraryCall);
    GraphNode node{
        kind,
        evaluated_args.size(),
        call.callee,
        std::string(opIdName(*op_id)),
        FeBinaryOp::Add,
        FeValue::none(),
        std::move(input_ids),
        BackendKind::Host,
        op_id,
    };
    GraphValue output{evaluated_args.size(), std::string{}, result_type};
    if (kind == GraphNodeKind::PrimitiveCall) {
      return execute_primitive(node, store, workspace_);
    }
    if (kind == GraphNodeKind::LibraryCtor) {
      return execute_library_ctor(node, output, store);
    }
    return execute_library_call(node, output, store, workspace_);
  }

  std::variant<RuntimeValue, Diagnostic> eval_apply(const FeApplyExpr &apply,
                                                    const FeType &result_type) {
    if (apply.args.size() != 1) {
      return runtime_error("Runtime apply expects a single tensor argument");
    }
    TYSOR_ASSIGN_OR_RETURN(RuntimeValue callee, eval_expr(apply.callee));
    TYSOR_ASSIGN_OR_RETURN(RuntimeValue input_val,
                           eval_expr(apply.args[0].value));
    TYSOR_ASSIGN_OR_RETURN(const SimpleTensor *tensor,
                           require_tensor_ref(input_val));

    if (const auto *closure = std::get_if<LinearClosure>(&callee)) {
      TYSOR_ASSIGN_OR_RETURN(SimpleTensor out,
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
      const std::string dtype =
          result_type.tensorDtype.value_or(closure->dtype);
      SimpleTensor weight =
          make_embedding_weight(closure->num_embeddings, closure->embedding_dim,
                                dtype, &workspace_);
      auto result = apply_embedding_with_parameters(
          *tensor, weight, closure->num_embeddings, closure->embedding_dim,
          &workspace_);
      workspace_.release(std::move(weight));
      TYSOR_ASSIGN_OR_RETURN(SimpleTensor out, std::move(result));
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
        TYSOR_ASSIGN_OR_RETURN(SimpleTensor out,
                               apply_softmax(*tensor, &workspace_));
        return RuntimeValue{std::move(out)};
      }
      case OpId::Dropout: {
        TYSOR_ASSIGN_OR_RETURN(
            SimpleTensor out,
            apply_dropout(*tensor, closure->probability, &workspace_));
        return RuntimeValue{std::move(out)};
      }
      default:
        break;
      }
    }
    return runtime_error("Unsupported apply callable in runtime interpreter");
  }
};

} // namespace

GraphExecutionResultVariant execute_frontend_module(
    const LoweredModule &module, const std::string &entry,
    const GraphExecutorOptions &options) {
  RuntimeTensorWorkspace local_workspace;
  RuntimeTensorWorkspace &workspace = options.tensor_workspace != nullptr
                                          ? *options.tensor_workspace
                                          : local_workspace;
  FrontendInterpreter interpreter(module, options, workspace);
  return interpreter.run(entry);
}
