#pragma once

#include "cpu_executor.h"
#include "cpu_kernels.h"

#include "diagnostic.h"
#include "ops.h"
#include "runtime_tensor.h"
#include "runtime_utils.h"

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <variant>
#include <vector>

namespace cpu_forward_detail {

struct RuntimeStructStorage;
struct RuntimeListStorage;

struct RuntimeEnum {
  std::string type_name;
  std::string variant_name;
  std::int64_t ordinal = 0;
};

struct RuntimeStruct {
  std::string type_name;
  std::shared_ptr<RuntimeStructStorage> storage;
};

struct RuntimeList {
  std::shared_ptr<RuntimeListStorage> storage;
};

// RuntimeValue includes callable closures because graph lowering represents
// layer constructors and later application as separate graph operations.
using RuntimeValue =
    std::variant<std::monostate, std::int64_t, double, bool, std::string,
                 SimpleTensor, LinearClosure, EmbeddingClosure,
                 ActivationClosure, RuntimeEnum, RuntimeStruct, RuntimeList>;

struct RuntimeStructStorage {
  std::shared_ptr<const std::vector<std::string>> field_order;
  std::vector<RuntimeValue> field_values;
};

struct RuntimeListStorage {
  std::vector<RuntimeValue> elements;
};

struct RuntimeValueStore {
  explicit RuntimeValueStore(std::size_t size) : slots(size) {}

  void set(std::size_t id, RuntimeValue value) {
    if (id >= slots.size()) {
      slots.resize(id + 1);
    }
    slots[id] = std::move(value);
  }

  const RuntimeValue *get(std::size_t id) const {
    if (id >= slots.size() || !slots[id]) {
      return nullptr;
    }
    return &*slots[id];
  }

  RuntimeValue *get_mut(std::size_t id) {
    if (id >= slots.size() || !slots[id]) {
      return nullptr;
    }
    return &*slots[id];
  }

  void reset(std::size_t id) {
    if (id < slots.size()) {
      slots[id].reset();
    }
  }

  // ExecutionPlan validation keeps value ids dense and index-matched, so a
  // vector is cheaper than map lookup for the local executor's hot path.
  std::vector<std::optional<RuntimeValue>> slots;
};

Diagnostic runtime_error(std::string message);

std::variant<double, Diagnostic> require_number(const RuntimeValue &value);
std::variant<std::int64_t, Diagnostic> require_int(const RuntimeValue &value);
std::variant<bool, Diagnostic> require_bool(const RuntimeValue &value);
std::variant<const SimpleTensor *, Diagnostic>
require_tensor_ref(const RuntimeValue &value);

std::variant<RuntimeValue, Diagnostic>
require_value(const RuntimeValueStore &values, std::size_t id,
              std::string label);
std::variant<const RuntimeValue *, Diagnostic>
require_value_ref(const RuntimeValueStore &values, std::size_t id,
                  std::string label);

std::variant<const SimpleTensor *, Diagnostic>
require_tensor_input(const RuntimeValueStore &values, std::size_t id,
                     std::string label);
std::variant<std::int64_t, Diagnostic>
require_int_input(const RuntimeValueStore &values, std::size_t id,
                  std::string label);
std::variant<bool, Diagnostic>
require_bool_input(const RuntimeValueStore &values, std::size_t id,
                   std::string label);
std::variant<double, Diagnostic>
require_number_input(const RuntimeValueStore &values, std::size_t id,
                     std::string label);

std::variant<RuntimeValue, Diagnostic>
constant_to_runtime_value(const FeValue &value);

std::variant<GraphRuntimeValue, Diagnostic>
to_graph_value(const RuntimeValue &value);

std::variant<RuntimeValue, Diagnostic>
execute_primitive(const GraphNode &op, const RuntimeValueStore &values,
                  RuntimeTensorWorkspace &workspace);

std::variant<RuntimeValue, Diagnostic>
execute_binary(const GraphNode &op, const RuntimeValueStore &values,
               RuntimeTensorWorkspace &workspace);

std::variant<RuntimeValue, Diagnostic>
execute_library_call(const GraphNode &op, const GraphValue &output,
                     const RuntimeValueStore &values,
                     RuntimeTensorWorkspace &workspace);

std::variant<RuntimeValue, Diagnostic>
execute_library_ctor(const GraphNode &op, const GraphValue &output,
                     const RuntimeValueStore &values);

std::variant<RuntimeValue, Diagnostic>
execute_apply(const GraphNode &op, const Graph &plan, const GraphValue &output,
              const RuntimeValueStore &values,
              const GraphExecutorOptions &options,
              RuntimeTensorWorkspace &workspace);

} // namespace cpu_forward_detail
