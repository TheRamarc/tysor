#pragma once

#include "graph_ir.h"
#include "frontend_ir.h"
#include "runtime_tensor.h"

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <variant>
#include <vector>

struct GraphExecutorOptions {
    std::map<std::string, std::vector<std::int64_t>> tensor_shapes;
    // Keep true for debugging/backward passes that need every intermediate.
    // Inference-only paths can set this false so temporary buffers are recycled.
    bool collect_intermediate_values = true;
    RuntimeTensorWorkspace* tensor_workspace = nullptr;
    // Optional persistent parameter store (keyed by parameter name) reused across
    // repeated training steps so parameter updates persist between runs.
    std::map<std::string, SimpleTensor>* persistent_parameters = nullptr;
};

struct GraphRuntimeStructStorage;
struct GraphRuntimeListStorage;

struct GraphRuntimeEnum {
    std::string type_name;
    std::string variant_name;
    std::int64_t ordinal = 0;
};

struct GraphRuntimeStruct {
    std::string type_name;
    std::shared_ptr<GraphRuntimeStructStorage> storage;
};

struct GraphRuntimeList {
    std::shared_ptr<GraphRuntimeListStorage> storage;
};

using GraphRuntimeValue = std::variant<std::monostate, std::int64_t, double, bool, std::string, SimpleTensor, GraphRuntimeEnum, GraphRuntimeStruct, GraphRuntimeList>;

struct GraphRuntimeStructStorage {
    std::vector<std::string> field_order;
    std::map<std::string, GraphRuntimeValue> fields;
};

struct GraphRuntimeListStorage {
    std::vector<GraphRuntimeValue> elements;
};

struct GraphExecutionResult {
    std::map<std::size_t, GraphRuntimeValue> values;
    std::map<std::size_t, GraphRuntimeValue> outputs;
};

using GraphExecutionResultVariant = std::variant<GraphExecutionResult, Diagnostic>;

// Forward execution routines for the local CPU backend.
GraphExecutionResultVariant execute_graph(const Graph& graph, const GraphExecutorOptions& options);
GraphExecutionResultVariant execute_graph_module(const GraphModule& module, const std::string& entry, const GraphExecutorOptions& options);
GraphExecutionResultVariant execute_frontend_module(const LoweredModule& module, const std::string& entry, const GraphExecutorOptions& options);
void print_graph_runtime_value(const GraphRuntimeValue& value);

struct BackwardResult {
    std::map<std::size_t, SimpleTensor> value_grads;
    std::map<std::string, SimpleTensor> param_grads;
};

// Reverse-mode autodiff over a completed forward execution on the CPU backend.
std::variant<BackwardResult, Diagnostic> compute_parameter_gradients(
    const Graph& graph,
    const GraphExecutionResult& execution,
    std::size_t objective_id,
    const std::map<std::string, SimpleTensor>* parameters = nullptr
);

// Runs forward + backward pass for a named entry and prints parameter gradients.
std::optional<Diagnostic> run_backward_graph_module(
    const LoweredModule& lowered,
    const GraphModule& module,
    const std::string& entry,
    const GraphExecutorOptions& options
);
