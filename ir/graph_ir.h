#pragma once

#include "diagnostic.h"
#include "mir.h"
#include "ops.h"

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <variant>
#include <vector>

// Graph IR is a compact dataflow form after MIR lowering. Values are
// referenced by numeric ids, and nodes describe how each value is produced.
// --- Graph Types & Dimensions ---

enum class GraphNodeKind {
    Constant,
    Binary,
    PrimitiveCall,
    LibraryCall,
    LibraryCtor,
    Apply,
};

enum class GraphDimKind {
    Unknown,
    Known,
    Symbolic,
};

// Graph dimensions are compiler facts, not runtime storage. Known dimensions
// come from source annotations or op arguments; symbolic dimensions keep names
// such as "batch" when the graph can prove equality but not a concrete size.
struct GraphDim {
    GraphDimKind kind = GraphDimKind::Unknown;
    std::int64_t value = 0;
    std::string symbol;

    static GraphDim unknown();
    static GraphDim known(std::int64_t dim);
    static GraphDim symbolic(std::string name);
};

// Describes a multidimensional array type (tensor) within the graph.
// If the rank is known, the shape is populated with GraphDims.
struct GraphTensorType {
    std::optional<std::string> dtype;
    std::vector<GraphDim> shape;
    bool hasKnownRank = false;
};

// Represents a trainable or non-trainable parameter associated with a graph value.
// It links the underlying valueId with parameter metadata such as name and shape.
struct GraphParameter {
    std::string name;
    std::string role;
    std::size_t ownerValue = 0;
    std::size_t valueId = 0;
    GraphTensorType tensorType;
    bool trainable = true;
};

// --- Graph Placement, Values & Nodes ---

enum class Placement {
    Host,
    Device,
};

// Value ids are expected to be dense and stable. Execution planning validates
// this and the local executor uses it for vector-backed runtime storage.
struct GraphValue {
    std::size_t id = 0;
    std::string name;
    MirType type;
    bool isParameter = false;
    bool requiresGrad = false;
    bool isModelParameter = false;
    std::optional<GraphTensorType> tensorType = std::nullopt;
    Placement placement = Placement::Host;
};

// Operation names are kept for diagnostics/backends, while opId carries the
// resolved builtin identity when the node maps to a known operation.
struct GraphNode {
    GraphNode() = default;

    GraphNode(GraphNodeKind node_kind, std::size_t output_id, std::string op_name,
              std::optional<std::string> op_identifier, MirBinaryOp binary,
              MirValue constant_value, std::vector<std::size_t> input_ids,
              BackendKind target_backend = BackendKind::Host,
              std::optional<OpId> resolved = std::nullopt)
        : kind(node_kind), output(output_id), op(std::move(op_name)),
          opId(std::move(op_identifier)), binaryOp(binary),
          constant(std::move(constant_value)), inputs(std::move(input_ids)),
          backend(target_backend), resolvedOp(resolved) {}

    GraphNodeKind kind = GraphNodeKind::Constant;
    std::size_t output = 0;
    std::string op;
    std::optional<std::string> opId;
    MirBinaryOp binaryOp = MirBinaryOp::Add;
    MirValue constant = MirValue::none();
    std::vector<std::size_t> inputs;
    BackendKind backend = BackendKind::Host;
    std::optional<OpId> resolvedOp;
};

inline bool graphNodeIsOp(const GraphNode& op, OpId id) {
    if (op.resolvedOp) {
        return *op.resolvedOp == id;
    }
    return identifiesOp(op.op, op.opId, id);
}

// --- Capabilities & Schedule Steps ---

enum class GraphStepKind {
    AllocateHostValue,
    AllocateDeviceValue,
    ExecuteOp,
    MaterializeOutput,
    UploadToDevice,
    DispatchDeviceOp,
    DownloadToHost,
};

enum class CapabilityStatus {
    Supported,
    Unsupported,
};

struct CapabilityCheck {
    CapabilityStatus status = CapabilityStatus::Supported;
    std::optional<std::string> reason;
};

struct BackendCapabilitySummary {
    BackendKind backend = BackendKind::Host;
    std::vector<std::string> primitiveOps;
    std::vector<std::string> libraryOps;
    std::vector<std::string> constructors;
    bool supportsBinaryOps = true;
    std::vector<std::string> notes;
};

struct GraphStep {
    GraphStepKind kind = GraphStepKind::AllocateHostValue;
    std::size_t valueId = 0;
    std::optional<std::size_t> opIndex;
};

// Graph is the unified middle-end IR for both stateless functions and stateful layers.
// During building it holds SSA-like dataflow values/nodes/parameters; scheduling
// populates value placement, node backend/resolvedOp, and ordered execution steps.
// --- Graph & GraphModule ---

struct Graph {
    std::string name;
    MirType returnType;
    std::vector<GraphValue> values;
    std::vector<GraphParameter> parameters;
    std::vector<GraphNode> nodes;
    std::vector<std::size_t> inputs;
    std::vector<std::size_t> outputs;
    std::map<std::string, std::size_t> namedValues;
    BackendKind backend = BackendKind::Host;
    std::vector<GraphStep> steps;
    bool isLayer = false;
};

struct GraphBuildSkipped {
    std::string functionName;
    std::string reason;
    std::optional<Diagnostic> diagnostic;
};

struct GraphModule {
    BackendKind backend = BackendKind::Host;
    bool scheduled = false;
    std::vector<Graph> functions;
    std::vector<Graph> layers;
    std::vector<GraphBuildSkipped> skipped;
};

struct GraphOptimizationOptions {
    bool preserveIntermediateValues = true;
    bool enableOperatorFusion = true;
};

using GraphResult = std::variant<Graph, Diagnostic>;
using GraphModuleResult = std::variant<GraphModule, Diagnostic>;

inline GraphModule makeGraphModule(Graph graph) {
    GraphModule module;
    if (graph.isLayer) {
        module.layers.push_back(std::move(graph));
    } else {
        module.functions.push_back(std::move(graph));
    }
    return module;
}

// --- Public Graph Builder, Validation & Scheduling API ---

GraphResult buildGraphFunction(const MirFunction& function);
GraphResult buildGraphLayer(const MirLayer& layer);
GraphModuleResult buildGraphModule(const MirModule& module);
std::optional<Diagnostic> validateGraph(const Graph& graph);

// --- Graph Printing & String Helpers ---
std::string graphDimToString(const GraphDim& dim);
std::string graphTensorTypeToString(const GraphTensorType& type);
std::optional<GraphTensorType> graphTensorTypeFromMirType(const MirType& type);
std::string graphModuleSummary(const GraphModule& module);
std::string graphIrToString(const GraphModule& module);

Graph scheduleGraph(Graph graph, BackendKind backend);
GraphModuleResult scheduleGraphModule(GraphModule module, BackendKind backend);
Graph optimizeGraph(Graph graph, const GraphOptimizationOptions& options);
GraphModule optimizeGraphModule(GraphModule module, const GraphOptimizationOptions& options);
BackendCapabilitySummary backendCapabilitySummary(BackendKind backend);
CapabilityCheck checkGraphOpCapability(BackendKind backend, const GraphNode& op);
std::optional<Diagnostic> validateGraphCapabilities(const Graph& graph);

// --- Graph Plan Printing ---
std::string graphPlanSummary(const GraphModule& module);
std::string graphPlanToString(const GraphModule& module);
