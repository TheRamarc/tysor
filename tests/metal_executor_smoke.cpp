#include "metal_executor.h"

#include <iostream>
#include <string>
#include <variant>
#include <vector>

namespace {

bool unsupported_plan_rejects_before_native_context() {
    GraphModule module;
    module.backend = BackendKind::Metal;
    module.scheduled = true;

    Graph plan;
    plan.backend = BackendKind::Metal;
    plan.name = "model";
    plan.nodes.push_back(GraphNode{
        GraphNodeKind::LibraryCall,
        0,
        "unsupported_metal_op",
        std::string("unsupported_metal_op"),
        MirBinaryOp::Add,
        MirValue::none(),
        {},
        BackendKind::Metal,
    });
    module.layers.push_back(std::move(plan));

    auto result = execute_metal_graph_module(module, "model", GraphExecutorOptions{});
    const auto* diagnostic = std::get_if<Diagnostic>(&result);
    if (diagnostic == nullptr ||
        diagnostic->code != DiagnosticCode::RuntimeExecutionError ||
        diagnostic->message.find("unsupported_metal_op") == std::string::npos) {
        std::cerr << "metal-executor: expected unsupported op diagnostic before native context\n";
        return false;
    }
    return true;
}

bool metal_device_probe_reports_status() {
    auto result = probe_native_metal_device();
    if (const auto* report = std::get_if<std::string>(&result)) {
        if (report->empty()) {
            std::cerr << "metal-executor: device probe returned an empty report\n";
            return false;
        }
        return true;
    }
    const auto* diagnostic = std::get_if<Diagnostic>(&result);
    if (diagnostic == nullptr || diagnostic->message.empty() || diagnostic->code != DiagnosticCode::RuntimeExecutionError) {
        std::cerr << "metal-executor: device probe returned an invalid diagnostic\n";
        return false;
    }
    return true;
}

bool activation_plan_passes_preflight() {
    GraphModule module;
    module.backend = BackendKind::Metal;
    module.scheduled = true;

    Graph plan;
    plan.backend = BackendKind::Metal;
    plan.name = "model";
    plan.values.push_back(GraphValue{0, "x", MirType::tensor("float32", std::nullopt, 2), true, true, false, std::nullopt, Placement::Host});
    plan.values.push_back(GraphValue{1, "act", MirType::callable(MirType::tensor("float32", std::nullopt, 2)), false, false, false, std::nullopt, Placement::Host});
    plan.values.push_back(GraphValue{2, "", MirType::tensor("float32", std::nullopt, 2), false, false, false, std::nullopt, Placement::Device});
    plan.outputs = {2};
    plan.nodes.push_back(GraphNode{GraphNodeKind::LibraryCtor, 1, "GELU", std::string("Gelu"), MirBinaryOp::Add, MirValue::none(), {}, BackendKind::Metal});
    plan.nodes.push_back(GraphNode{GraphNodeKind::Apply, 2, "", std::nullopt, MirBinaryOp::Add, MirValue::none(), {1, 0}, BackendKind::Metal});
    plan.steps.push_back(GraphStep{GraphStepKind::AllocateHostValue, 0, std::nullopt});
    plan.steps.push_back(GraphStep{GraphStepKind::UploadToDevice, 0, std::nullopt});
    plan.steps.push_back(GraphStep{GraphStepKind::AllocateHostValue, 1, std::nullopt});
    plan.steps.push_back(GraphStep{GraphStepKind::AllocateDeviceValue, 2, std::nullopt});
    plan.steps.push_back(GraphStep{GraphStepKind::DispatchDeviceOp, 1, 0});
    plan.steps.push_back(GraphStep{GraphStepKind::DispatchDeviceOp, 2, 1});
    plan.steps.push_back(GraphStep{GraphStepKind::DownloadToHost, 2, std::nullopt});
    plan.steps.push_back(GraphStep{GraphStepKind::MaterializeOutput, 2, std::nullopt});
    module.layers.push_back(std::move(plan));

    GraphExecutorOptions options;
    options.tensor_shapes["x"] = {2, 3};
    auto result = execute_metal_graph_module(module, "model", options);
    if (const auto* diagnostic = std::get_if<Diagnostic>(&result)) {
        if (diagnostic->message.find("does not support") != std::string::npos ||
            diagnostic->message.find("GELU") != std::string::npos) {
            std::cerr << "metal-executor: activation should pass unsupported-op preflight\n";
            return false;
        }
    }
    return true;
}

bool linear_plan_passes_preflight() {
    GraphModule module;
    module.backend = BackendKind::Metal;
    module.scheduled = true;

    Graph plan;
    plan.backend = BackendKind::Metal;
    plan.name = "model";
    plan.values.push_back(GraphValue{0, "x", MirType::tensor("float32", std::nullopt, 2), true, true, false, std::nullopt, Placement::Host});
    plan.values.push_back(GraphValue{1, "", MirType::intType(), false, false, false, std::nullopt, Placement::Host});
    plan.values.push_back(GraphValue{2, "", MirType::intType(), false, false, false, std::nullopt, Placement::Host});
    plan.values.push_back(GraphValue{3, "proj", MirType::callable(MirType::tensor("float32", std::nullopt, 2)), false, false, false, std::nullopt, Placement::Host});
    plan.values.push_back(GraphValue{4, "", MirType::tensor("float32", std::nullopt, 2), false, false, false, std::nullopt, Placement::Device});
    plan.outputs = {4};
    plan.nodes.push_back(GraphNode{GraphNodeKind::Constant, 1, "", std::nullopt, MirBinaryOp::Add, MirValue::intValue(3), {}, BackendKind::Metal});
    plan.nodes.push_back(GraphNode{GraphNodeKind::Constant, 2, "", std::nullopt, MirBinaryOp::Add, MirValue::intValue(2), {}, BackendKind::Metal});
    plan.nodes.push_back(GraphNode{GraphNodeKind::LibraryCtor, 3, "linear", std::string("Linear"), MirBinaryOp::Add, MirValue::none(), {1, 2}, BackendKind::Metal});
    plan.nodes.push_back(GraphNode{GraphNodeKind::Apply, 4, "", std::nullopt, MirBinaryOp::Add, MirValue::none(), {3, 0}, BackendKind::Metal});
    plan.steps.push_back(GraphStep{GraphStepKind::AllocateHostValue, 0, std::nullopt});
    plan.steps.push_back(GraphStep{GraphStepKind::UploadToDevice, 0, std::nullopt});
    plan.steps.push_back(GraphStep{GraphStepKind::AllocateHostValue, 1, std::nullopt});
    plan.steps.push_back(GraphStep{GraphStepKind::AllocateHostValue, 2, std::nullopt});
    plan.steps.push_back(GraphStep{GraphStepKind::AllocateHostValue, 3, std::nullopt});
    plan.steps.push_back(GraphStep{GraphStepKind::AllocateDeviceValue, 4, std::nullopt});
    plan.steps.push_back(GraphStep{GraphStepKind::DispatchDeviceOp, 1, 0});
    plan.steps.push_back(GraphStep{GraphStepKind::DispatchDeviceOp, 2, 1});
    plan.steps.push_back(GraphStep{GraphStepKind::DispatchDeviceOp, 3, 2});
    plan.steps.push_back(GraphStep{GraphStepKind::DispatchDeviceOp, 4, 3});
    plan.steps.push_back(GraphStep{GraphStepKind::DownloadToHost, 4, std::nullopt});
    plan.steps.push_back(GraphStep{GraphStepKind::MaterializeOutput, 4, std::nullopt});
    module.layers.push_back(std::move(plan));

    GraphExecutorOptions options;
    options.tensor_shapes["x"] = {2, 3};
    auto result = execute_metal_graph_module(module, "model", options);
    if (const auto* diagnostic = std::get_if<Diagnostic>(&result)) {
        if (diagnostic->message.find("does not support") != std::string::npos ||
            diagnostic->message.find("linear") != std::string::npos) {
            std::cerr << "metal-executor: linear should pass unsupported-op preflight\n";
            return false;
        }
    }
    return true;
}

bool embedding_oob_rejects_safely() {
    GraphModule module;
    module.backend = BackendKind::Metal;
    module.scheduled = true;

    Graph plan;
    plan.backend = BackendKind::Metal;
    plan.name = "model";
    plan.values.push_back(GraphValue{0, "idx", MirType::tensor("float32", std::nullopt, 2), false, false, false, std::nullopt, Placement::Host});
    plan.values.push_back(GraphValue{1, "", MirType::intType(), false, false, false, std::nullopt, Placement::Host});
    plan.values.push_back(GraphValue{2, "", MirType::intType(), false, false, false, std::nullopt, Placement::Host});
    plan.values.push_back(GraphValue{3, "emb", MirType::callable(MirType::tensor("float32", std::nullopt, 3)), false, false, false, std::nullopt, Placement::Host});
    plan.values.push_back(GraphValue{4, "", MirType::tensor("float32", std::nullopt, 3), false, false, false, std::nullopt, Placement::Device});
    plan.values[0].tensorType = GraphTensorType{"float32", {GraphDim::known(1), GraphDim::known(1)}, true};
    plan.outputs = {4};

    // Constant index tensor [[99.0]] via tensor() op, out of bounds for Embedding(4, 2)
    plan.nodes.push_back(GraphNode{
        GraphNodeKind::LibraryCall,
        0,
        "tensor",
        std::string("Tensor"),
        MirBinaryOp::Add,
        MirValue::listValue({MirValue::floatValue(99.0)}),
        {},
        BackendKind::Metal,
    });
    plan.nodes.push_back(GraphNode{GraphNodeKind::Constant, 1, "", std::nullopt, MirBinaryOp::Add, MirValue::intValue(4), {}, BackendKind::Metal});
    plan.nodes.push_back(GraphNode{GraphNodeKind::Constant, 2, "", std::nullopt, MirBinaryOp::Add, MirValue::intValue(2), {}, BackendKind::Metal});
    plan.nodes.push_back(GraphNode{GraphNodeKind::LibraryCtor, 3, "Embedding", std::string("Embedding"), MirBinaryOp::Add, MirValue::none(), {1, 2}, BackendKind::Metal});
    plan.nodes.push_back(GraphNode{GraphNodeKind::Apply, 4, "", std::nullopt, MirBinaryOp::Add, MirValue::none(), {3, 0}, BackendKind::Metal});

    plan.steps.push_back(GraphStep{GraphStepKind::DispatchDeviceOp, 0, 0});
    plan.steps.push_back(GraphStep{GraphStepKind::DispatchDeviceOp, 1, 1});
    plan.steps.push_back(GraphStep{GraphStepKind::DispatchDeviceOp, 2, 2});
    plan.steps.push_back(GraphStep{GraphStepKind::DispatchDeviceOp, 3, 3});
    plan.steps.push_back(GraphStep{GraphStepKind::DispatchDeviceOp, 4, 4});
    plan.steps.push_back(GraphStep{GraphStepKind::DownloadToHost, 4, std::nullopt});
    plan.steps.push_back(GraphStep{GraphStepKind::MaterializeOutput, 4, std::nullopt});
    module.layers.push_back(std::move(plan));

    const bool has_metal_device = std::holds_alternative<std::string>(probe_native_metal_device());
    auto result = execute_metal_graph_module(module, "model", GraphExecutorOptions{});
    const auto* diagnostic = std::get_if<Diagnostic>(&result);
    if (diagnostic == nullptr) {
        std::cerr << "metal-executor: expected embedding OOB diagnostic\n";
        return false;
    }
    if (has_metal_device) {
        if (diagnostic->message.find("Embedding index out of range") == std::string::npos) {
            std::cerr << "metal-executor: expected 'Embedding index out of range', got: "
                      << diagnostic->toString() << '\n';
            return false;
        }
    } else if (diagnostic->message.find("Metal") == std::string::npos) {
        std::cerr << "metal-executor: unexpected diagnostic for embedding OOB: "
                  << diagnostic->toString() << '\n';
        return false;
    }
    return true;
}

} // namespace

int main() {
    const std::vector<bool> checks{
        metal_device_probe_reports_status(),
        unsupported_plan_rejects_before_native_context(),
        linear_plan_passes_preflight(),
        activation_plan_passes_preflight(),
        embedding_oob_rejects_safely(),
    };
    for (bool check : checks) {
        if (!check) {
            return 1;
        }
    }
    return 0;
}
