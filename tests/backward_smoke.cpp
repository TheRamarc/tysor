#include "cpu_executor.h"
#include "cli_pipeline.h"

#include <cmath>
#include <iostream>
#include <string>
#include <variant>
#include <vector>

namespace {

bool approx_eq(float a, float b, float tol = 1e-4F) {
    return std::fabs(a - b) <= tol;
}

bool verify_grad(
    const std::string& name,
    const std::string& source,
    const std::string& target_symbol,
    const std::vector<float>& expected
) {
    CliOptions options;
    options.input_path = name + ".ty";
    options.plan = true;
    options.backend = BackendKind::Host;

    auto compiled_result = compile_source(source, options);
    if (const auto* diagnostic = std::get_if<Diagnostic>(&compiled_result)) {
        std::cerr << name << ": " << diagnostic->toString() << '\n';
        return false;
    }
    CompiledProgram compiled = std::get<CompiledProgram>(std::move(compiled_result));
    if (!compiled.graph || !compiled.graph->scheduled || compiled.graph->layers.empty()) {
        std::cerr << name << ": expected scheduled layer graph\n";
        return false;
    }
    const Graph& plan = compiled.graph->layers.front();
    auto named_target = plan.namedValues.find(target_symbol);
    if (named_target == plan.namedValues.end()) {
        std::cerr << name << ": missing named value '" << target_symbol << "'\n";
        return false;
    }

    GraphExecutorOptions exec_options;
    exec_options.collect_intermediate_values = true;
    auto execution = execute_graph(plan, exec_options);
    if (const auto* diagnostic = std::get_if<Diagnostic>(&execution)) {
        std::cerr << name << ": " << diagnostic->toString() << '\n';
        return false;
    }
    const GraphExecutionResult& result = std::get<GraphExecutionResult>(execution);
    auto backward = compute_parameter_gradients(plan, result, plan.outputs.front(), nullptr);
    if (const auto* diagnostic = std::get_if<Diagnostic>(&backward)) {
        std::cerr << name << ": " << diagnostic->toString() << '\n';
        return false;
    }
    const auto& grads = std::get<BackwardResult>(backward).value_grads;
    auto found = grads.find(named_target->second);
    if (found == grads.end()) {
        std::cerr << name << ": missing gradient for '" << target_symbol << "'\n";
        return false;
    }
    if (found->second.data.size() != expected.size()) {
        std::cerr << name << ": gradient size mismatch\n";
        return false;
    }
    for (std::size_t i = 0; i < expected.size(); ++i) {
        if (!approx_eq(found->second.data[i], expected[i])) {
            std::cerr << name << ": gradient mismatch at [" << i << "] got "
                      << found->second.data[i] << ", expected " << expected[i] << '\n';
            return false;
        }
    }
    return true;
}

} // namespace

int main() {
    const std::string source =
        "layer model(x: tensor[float32]): tensor[float32]:\n"
        "  y = x -> SiLU()\n"
        "  return y\n"
        "\n"
        "config model:\n"
        "  optimizer = \"sgd\"\n"
        "  lr = 0.1\n"
        "  objective = y\n";

    CliOptions options;
    options.input_path = "backward_smoke.ty";
    options.backward = true;
    options.backend = BackendKind::Host;
    options.tensor_shapes["x"] = {2, 3};

    auto compiled_result = compile_source(source, options);
    if (const auto* diagnostic = std::get_if<Diagnostic>(&compiled_result)) {
        std::cerr << diagnostic->toString() << '\n';
        return 1;
    }
    CompiledProgram compiled = std::get<CompiledProgram>(std::move(compiled_result));
    if (!compiled.graph || !compiled.graph->scheduled) {
        std::cerr << "backward-smoke: expected scheduled graph\n";
        return 1;
    }

    GraphExecutorOptions executor_options;
    executor_options.tensor_shapes = options.tensor_shapes;
    if (auto diagnostic = run_backward_graph_module(compiled.lowered, *compiled.graph, "model", executor_options)) {
        std::cerr << diagnostic->toString() << '\n';
        return 1;
    }

    const std::string sqrt_source =
        "layer model(): tensor[float32]:\n"
        "  x = tensor([[1.0, 4.0]])\n"
        "  y = sum(sqrt(x))\n"
        "  return y\n";
    if (!verify_grad("sqrt_backward", sqrt_source, "x", {0.5F, 0.25F})) {
        return 1;
    }

    const std::string rsqrt_source =
        "layer model(): tensor[float32]:\n"
        "  x = tensor([[1.0, 4.0]])\n"
        "  y = sum(rsqrt(x))\n"
        "  return y\n";
    if (!verify_grad("rsqrt_backward", rsqrt_source, "x", {-0.5F, -0.0625F})) {
        return 1;
    }

    const std::string scalar_div_source =
        "layer model(): tensor[float32]:\n"
        "  x = tensor([[1.0, 2.0]])\n"
        "  y = sum(4.0 / x)\n"
        "  return y\n";
    if (!verify_grad("scalar_div_backward", scalar_div_source, "x", {-4.0F, -1.0F})) {
        return 1;
    }

    const float inv_rms = 1.0F / std::sqrt(2.5F + 1e-5F);
    const float coeff = 5.0F * inv_rms * inv_rms / 2.0F;
    const std::string rms_norm_source =
        "layer model(): tensor[float32]:\n"
        "  x = tensor([[1.0, 2.0]])\n"
        "  w = tensor([[1.0, 2.0]])\n"
        "  y = sum(rms_norm(x, 2) * w)\n"
        "  return y\n";
    if (!verify_grad(
            "rms_norm_backward",
            rms_norm_source,
            "x",
            {inv_rms * (1.0F - coeff * 1.0F), inv_rms * (2.0F - coeff * 2.0F)})) {
        return 1;
    }

    const std::string ce_mean_source =
        "layer model(): tensor[float32]:\n"
        "  logits = tensor([[0.0, 0.0], [0.0, 0.0]])\n"
        "  target = tensor([[1.0, 0.0], [0.0, 1.0]])\n"
        "  loss = mean(cross_entropy(logits, target))\n"
        "  return loss\n";
    if (!verify_grad(
            "cross_entropy_mean_backward",
            ce_mean_source,
            "logits",
            {-0.25F, 0.25F, 0.25F, -0.25F})) {
        return 1;
    }

    return 0;
}
