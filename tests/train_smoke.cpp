#include "cli_pipeline.h"
#include "optimizer.h"
#include "train_executor.h"

#include <cmath>
#include <iostream>
#include <map>
#include <string>
#include <variant>
#include <vector>

namespace {

int run_train_smoke(
    const std::string& name,
    const std::string& source,
    const std::map<std::string, std::vector<std::int64_t>>& shapes
) {
    CliOptions options;
    options.input_path = name + ".ty";
    options.train = true;
    options.backend = BackendKind::Host;
    options.tensor_shapes = shapes;

    auto compiled_result = compile_source(source, options);
    if (const auto* diagnostic = std::get_if<Diagnostic>(&compiled_result)) {
        std::cerr << diagnostic->toString() << '\n';
        return 1;
    }
    CompiledProgram compiled = std::get<CompiledProgram>(std::move(compiled_result));
    if (!compiled.graph || !compiled.graph->scheduled) {
        std::cerr << name << ": expected scheduled graph\n";
        return 1;
    }

    GraphExecutorOptions executor_options;
    executor_options.tensor_shapes = options.tensor_shapes;
    if (auto diagnostic = run_train_graph_module(compiled.lowered, *compiled.graph, "model", executor_options)) {
        std::cerr << diagnostic->toString() << '\n';
        return 1;
    }
    return 0;
}

} // namespace

int main() {
    const std::string linear_source =
        "layer model(x: tensor[float32], target: tensor[float32]): tensor[float32]:\n"
        "  proj = linear(3, 3, true)\n"
        "  logits = x -> proj()\n"
        "  loss = cross_entropy(logits, target)\n"
        "  return loss\n"
        "\n"
        "config model:\n"
        "  optimizer = \"sgd\"\n"
        "  lr = 0.05\n"
        "  iteration = 2\n"
        "  objective = loss\n";

    const std::string transformer_source =
        "layer model(idx: tensor[float16], target: tensor[float16]): tensor[float16]:\n"
        "  tok = Embedding(32, 8)\n"
        "  out_proj = linear(16, 3, false)\n"
        "\n"
        "  x = tok(idx)\n"
        "  x = rms_norm(x, 8)\n"
        "  x = reshape(x, 1, 2, 4)\n"
        "  x = rope(x, 4, 10000.0)\n"
        "  x = repeat_kv(x, 2)\n"
        "  x = causal_mask(x)\n"
        "  x = flatten_heads(x)\n"
        "  logits = x -> out_proj()\n"
        "  loss = cross_entropy(logits, target)\n"
        "  return loss\n"
        "\n"
        "config model:\n"
        "  optimizer = \"sgd\"\n"
        "  lr = 0.1\n"
        "  iteration = 3\n"
        "  objective = loss\n";

    const std::string adam_source =
        "layer model(x: tensor[float32], target: tensor[float32]): tensor[float32]:\n"
        "  proj = linear(3, 3, true)\n"
        "  logits = x -> proj()\n"
        "  loss = cross_entropy(logits, target)\n"
        "  return loss\n"
        "\n"
        "config model:\n"
        "  optimizer = \"adam\"\n"
        "  lr = 0.05\n"
        "  iteration = 5\n"
        "  objective = loss\n";

    const std::string adamw_source =
        "layer model(): tensor[float32]:\n"
        "  x = tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])\n"
        "  target = tensor([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0], [1.0, 0.0]])\n"
        "  fc1 = linear(2, 8, true)\n"
        "  fc2 = linear(8, 2, true)\n"
        "  hidden = fc1(x) -> Tanh()\n"
        "  logits = fc2(hidden)\n"
        "  loss = cross_entropy(logits, target)\n"
        "  return loss\n"
        "\n"
        "config model:\n"
        "  optimizer = \"adamw\"\n"
        "  lr = 0.05\n"
        "  weight_decay = 0.01\n"
        "  iteration = 10\n"
        "  objective = loss\n";

    if (run_train_smoke("linear_train_smoke", linear_source, {{"x", {2, 3}}, {"target", {2, 3}}}) != 0) {
        return 1;
    }
    if (run_train_smoke("adam_train_smoke", adam_source, {{"x", {2, 3}}, {"target", {2, 3}}}) != 0) {
        return 1;
    }
    if (run_train_smoke("adamw_xor_train_smoke", adamw_source, {}) != 0) {
        return 1;
    }
    if (run_train_smoke("transformer_train_smoke", transformer_source, {{"idx", {1}}, {"target", {1, 3}}}) != 0) {
        return 1;
    }

    {
        const std::string invalid_beta_source =
            "layer model(): tensor[float32]:\n"
            "  x = tensor([[1.0, 2.0]])\n"
            "  target = tensor([[1.0, 0.0]])\n"
            "  proj = linear(2, 2, true)\n"
            "  loss = cross_entropy(proj(x), target)\n"
            "  return loss\n"
            "\n"
            "config model:\n"
            "  optimizer = \"adam\"\n"
            "  beta1 = 1.0\n"
            "  lr = 0.01\n"
            "  iteration = 1\n"
            "  objective = loss\n";
        CliOptions opts;
        opts.input_path = "invalid_beta.ty";
        opts.train = true;
        opts.backend = BackendKind::Host;
        auto compiled = compile_source(invalid_beta_source, opts);
        if (const auto* prog = std::get_if<CompiledProgram>(&compiled)) {
            if (prog->graph && prog->graph->scheduled) {
                auto diag = run_train_graph_module(prog->lowered, *prog->graph, "model", GraphExecutorOptions{});
                if (!diag) {
                    std::cerr << "invalid-beta: expected diagnostic for beta1 = 1.0\n";
                    return 1;
                }
            }
        }
    }

    {
        std::map<std::string, SimpleTensor> params{{"w", SimpleTensor{{1}, {2.0F}}}};
        std::map<std::string, SimpleTensor> grads{{"w", SimpleTensor{{1}, {1.0F}}}};
        OptimizerState state;
        OptimizerConfig sgd{OptimizerKind::Sgd, 0.1, 0.9, 0.999, 1e-8, 0.0};
        if (auto diag = apply_optimizer_step(params, grads, sgd, 1, state)) {
            std::cerr << "sgd step failed: " << diag->toString() << '\n';
            return 1;
        }
        if (std::abs(params.at("w").data[0] - 1.9F) > 1e-5F) {
            std::cerr << "sgd step mismatch\n";
            return 1;
        }
        OptimizerConfig adamw{OptimizerKind::AdamW, 0.1, 0.9, 0.999, 1e-8, 0.1};
        if (auto diag = apply_optimizer_step(params, grads, adamw, 1, state)) {
            std::cerr << "adamw step failed: " << diag->toString() << '\n';
            return 1;
        }
        if (!std::isfinite(params.at("w").data[0]) || state.moments.count("w") == 0) {
            std::cerr << "adamw state mismatch\n";
            return 1;
        }
    }

    return 0;
}
