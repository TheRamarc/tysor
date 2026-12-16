#include "frontend_ir.h"
#include "cpu_executor.h"
#include "cpu_kernels.h"
#include "graph_ir.h"
#include "lexer.h"
#include "parser.h"
#include "runtime_utils.h"
#include "semantic_analyzer.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace {

std::variant<GraphModule, Diagnostic> plan_module(const std::string& source) {
    TokenizeResult tokenized = tokenizeWithDiagnostic(source);
    if (const auto* diagnostic = std::get_if<Diagnostic>(&tokenized)) {
        return *diagnostic;
    }
    Parser parser(std::get<std::vector<Token>>(std::move(tokenized)));
    ParseResult parsed = parser.parseProgram();
    if (const auto* diagnostic = std::get_if<Diagnostic>(&parsed)) {
        return *diagnostic;
    }

    Program program = std::get<Program>(std::move(parsed));
    SemanticAnalyzer analyzer;
    SemanticResult semantic_result = analyzer.analyzeWithInfo(program);
    if (const auto* diagnostic = std::get_if<Diagnostic>(&semantic_result)) {
        return *diagnostic;
    }

    FrontendLowerer lowerer(program, std::get<SemanticInfo>(semantic_result));
    FrontendResult frontend_result = lowerer.lower();
    if (const auto* diagnostic = std::get_if<Diagnostic>(&frontend_result)) {
        return *diagnostic;
    }

    auto graph_result = buildGraphModule(std::get<LoweredModule>(std::move(frontend_result)));
    if (const auto* diagnostic = std::get_if<Diagnostic>(&graph_result)) {
        return *diagnostic;
    }

    auto plan_result = scheduleGraphModule(std::get<GraphModule>(std::move(graph_result)), BackendKind::Host);
    if (const auto* diagnostic = std::get_if<Diagnostic>(&plan_result)) {
        return *diagnostic;
    }
    return std::get<GraphModule>(std::move(plan_result));
}

const SimpleTensor* single_tensor_output(const GraphExecutionResult& result) {
    if (result.outputs.size() != 1) {
        return nullptr;
    }
    return std::get_if<SimpleTensor>(&result.outputs.begin()->second);
}

bool matmul_relu_executes() {
    auto module_result = plan_module(
        "layer model(x: tensor[float32], w: tensor[float32]): tensor[float32]:\n"
        "  return relu(matmul(x, w))\n"
    );
    if (const auto* diagnostic = std::get_if<Diagnostic>(&module_result)) {
        std::cerr << "executor-matmul: plan failed: " << diagnostic->toString() << '\n';
        return false;
    }

    GraphExecutorOptions options;
    options.tensor_shapes["x"] = {8, 1};
    options.tensor_shapes["w"] = {1, 8};
    auto reference_execution = execute_graph_module(std::get<GraphModule>(module_result), "model", options);
    if (const auto* diagnostic = std::get_if<Diagnostic>(&reference_execution)) {
        std::cerr << "executor-matmul: reference execution failed: " << diagnostic->toString() << '\n';
        return false;
    }
    const SimpleTensor* reference_output = single_tensor_output(std::get<GraphExecutionResult>(reference_execution));
    if (reference_output == nullptr) {
        std::cerr << "executor-matmul: missing reference output\n";
        return false;
    }

    RuntimeTensorWorkspace workspace;
    options.collect_intermediate_values = false;
    options.tensor_workspace = &workspace;
    auto execution = execute_graph_module(std::get<GraphModule>(module_result), "model", options);
    if (const auto* diagnostic = std::get_if<Diagnostic>(&execution)) {
        std::cerr << "executor-matmul: execution failed: " << diagnostic->toString() << '\n';
        return false;
    }

    const SimpleTensor* output = single_tensor_output(std::get<GraphExecutionResult>(execution));
    if (output == nullptr || output->shape != std::vector<std::int64_t>{8, 8} || output->data.size() != 64) {
        std::cerr << "executor-matmul: unexpected output shape\n";
        return false;
    }
    if (output->data != reference_output->data) {
        std::cerr << "executor-matmul: fused output changed the result\n";
        return false;
    }
    if (!tensor_data_is_aligned(*output)) {
        std::cerr << "executor-matmul: tensor data is not aligned to " << tensor_data_alignment << " bytes\n";
        return false;
    }
    if (workspace.stats().allocations > 3) {
        std::cerr << "executor-matmul: fused execution allocated an intermediate tensor\n";
        return false;
    }
    return output->data[0] > 0.0F;
}

bool runtime_tensor_data_is_aligned() {
    SimpleTensor tensor = make_synthetic_tensor(std::vector<std::int64_t>{2, 3}, "float32");
    if (!tensor_data_is_aligned(tensor)) {
        std::cerr << "executor-alignment: synthetic tensor data is not aligned\n";
        return false;
    }
    auto reshaped = apply_reshape(tensor, std::vector<std::int64_t>{3, 2});
    if (const auto* diagnostic = std::get_if<Diagnostic>(&reshaped)) {
        std::cerr << "executor-alignment: reshape failed: " << diagnostic->toString() << '\n';
        return false;
    }
    SimpleTensor reshaped_tensor = std::get<SimpleTensor>(std::move(reshaped));
    if (!tensor_data_is_aligned(reshaped_tensor) || !tensor_data_shares_storage(tensor, reshaped_tensor)) {
        std::cerr << "executor-alignment: reshape should preserve aligned shared storage\n";
        return false;
    }

    const float original = static_cast<const SimpleTensor&>(tensor).data[0];
    reshaped_tensor.data[0] = -99.0F;
    if (static_cast<const SimpleTensor&>(tensor).data[0] != original ||
        tensor_data_shares_storage(tensor, reshaped_tensor)) {
        std::cerr << "executor-alignment: reshape view did not detach safely on mutation\n";
        return false;
    }

    SimpleTensor source_mutation = make_synthetic_tensor(std::vector<std::int64_t>{2, 3}, "float32");
    auto source_view_result = apply_reshape(source_mutation, std::vector<std::int64_t>{3, 2});
    if (const auto* diagnostic = std::get_if<Diagnostic>(&source_view_result)) {
        std::cerr << "executor-alignment: source reshape failed: " << diagnostic->toString() << '\n';
        return false;
    }
    SimpleTensor source_view = std::get<SimpleTensor>(std::move(source_view_result));
    const float view_original = static_cast<const SimpleTensor&>(source_view).data[0];
    source_mutation.data[0] = -123.0F;
    if (static_cast<const SimpleTensor&>(source_view).data[0] != view_original ||
        tensor_data_shares_storage(source_mutation, source_view)) {
        std::cerr << "executor-alignment: source tensor did not detach safely from reshape view\n";
        return false;
    }

    SimpleTensor heads = make_synthetic_tensor(std::vector<std::int64_t>{2, 3, 4}, "float32");
    auto flattened = apply_flatten_heads(heads);
    if (const auto* diagnostic = std::get_if<Diagnostic>(&flattened)) {
        std::cerr << "executor-alignment: flatten_heads failed: " << diagnostic->toString() << '\n';
        return false;
    }
    SimpleTensor flattened_tensor = std::get<SimpleTensor>(std::move(flattened));
    if (flattened_tensor.shape != std::vector<std::int64_t>{2, 12} ||
        !tensor_data_shares_storage(heads, flattened_tensor)) {
        std::cerr << "executor-alignment: flatten_heads should be a metadata-only view\n";
        return false;
    }
    return true;
}

bool callable_linear_and_tanh_execute() {
    auto module_result = plan_module(
        "layer model(x: tensor[float32]): tensor[float32]:\n"
        "  proj = linear(3, 2, true)\n"
        "  return proj(x) -> Tanh()\n"
    );
    if (const auto* diagnostic = std::get_if<Diagnostic>(&module_result)) {
        std::cerr << "executor-linear: plan failed: " << diagnostic->toString() << '\n';
        return false;
    }

    GraphExecutorOptions options;
    options.tensor_shapes["x"] = {2, 3};
    auto execution = execute_graph_module(std::get<GraphModule>(module_result), "model", options);
    if (const auto* diagnostic = std::get_if<Diagnostic>(&execution)) {
        std::cerr << "executor-linear: execution failed: " << diagnostic->toString() << '\n';
        return false;
    }

    const SimpleTensor* output = single_tensor_output(std::get<GraphExecutionResult>(execution));
    if (output == nullptr || output->shape != std::vector<std::int64_t>{2, 2}) {
        std::cerr << "executor-linear: unexpected output shape\n";
        return false;
    }
    return std::all_of(output->data.begin(), output->data.end(), [](float value) {
        return value > -1.0F && value < 1.0F;
    });
}

bool module_local_function_calls_execute() {
    auto module_result = plan_module(
        "fn helper(x: tensor[float32]): tensor[float32]:\n"
        "  return sqrt(x)\n"
        "\n"
        "layer model(x: tensor[float32]): tensor[float32]:\n"
        "  return helper(x)\n"
    );
    if (const auto* diagnostic = std::get_if<Diagnostic>(&module_result)) {
        std::cerr << "executor-helper: plan failed: " << diagnostic->toString() << '\n';
        return false;
    }

    GraphExecutorOptions options;
    options.tensor_shapes["x"] = {1, 4};
    auto execution = execute_graph_module(std::get<GraphModule>(module_result), "model", options);
    if (const auto* diagnostic = std::get_if<Diagnostic>(&execution)) {
        std::cerr << "executor-helper: execution failed: " << diagnostic->toString() << '\n';
        return false;
    }

    const SimpleTensor* output = single_tensor_output(std::get<GraphExecutionResult>(execution));
    if (output == nullptr || output->shape != std::vector<std::int64_t>{1, 4}) {
        std::cerr << "executor-helper: unexpected output shape\n";
        return false;
    }
    return std::abs(output->data[0] - std::sqrt(0.125F)) < 0.0001F;
}

bool missing_shape_returns_runtime_diagnostic() {
    auto module_result = plan_module(
        "layer model(x: tensor[float32]): tensor[float32]:\n"
        "  return relu(x)\n"
    );
    if (const auto* diagnostic = std::get_if<Diagnostic>(&module_result)) {
        std::cerr << "executor-missing-shape: plan failed: " << diagnostic->toString() << '\n';
        return false;
    }

    auto execution = execute_graph_module(std::get<GraphModule>(module_result), "model", GraphExecutorOptions{});
    const auto* diagnostic = std::get_if<Diagnostic>(&execution);
    if (diagnostic == nullptr ||
        diagnostic->code != DiagnosticCode::RuntimeError ||
        diagnostic->message.find("--shape") == std::string::npos ||
        !diagnostic->help ||
        diagnostic->help->find("--shape x=") == std::string::npos) {
        std::cerr << "executor-missing-shape: expected runtime shape diagnostic with --shape help\n";
        return false;
    }
    return true;
}

bool skipped_and_unknown_entry_diagnostics() {
    auto skipped_module = plan_module(
        "layer model(x: tensor[float32]): tensor[float32]:\n"
        "  if true:\n"
        "    return x\n"
        "  else:\n"
        "    return x\n"
    );
    if (const auto* diagnostic = std::get_if<Diagnostic>(&skipped_module)) {
        std::cerr << "executor-skipped-entry: plan failed: " << diagnostic->toString() << '\n';
        return false;
    }
    auto skipped_exec = execute_graph_module(std::get<GraphModule>(skipped_module), "model", GraphExecutorOptions{});
    const auto* skipped_diag = std::get_if<Diagnostic>(&skipped_exec);
    if (skipped_diag == nullptr ||
        skipped_diag->message.find("skipped during graph lowering") == std::string::npos ||
        skipped_diag->message.find("straight-line") == std::string::npos) {
        std::cerr << "executor-skipped-entry: expected skip reason diagnostic\n";
        return false;
    }

    auto valid_module = plan_module(
        "layer model(): tensor[float32]:\n"
        "  return tensor([1.0])\n"
    );
    if (const auto* diagnostic = std::get_if<Diagnostic>(&valid_module)) {
        std::cerr << "executor-unknown-entry: plan failed: " << diagnostic->toString() << '\n';
        return false;
    }
    auto unknown_exec = execute_graph_module(std::get<GraphModule>(valid_module), "other", GraphExecutorOptions{});
    const auto* unknown_diag = std::get_if<Diagnostic>(&unknown_exec);
    if (unknown_diag == nullptr ||
        !unknown_diag->help ||
        unknown_diag->help->find("Available entries: model") == std::string::npos) {
        std::cerr << "executor-unknown-entry: expected available entries help hint\n";
        return false;
    }
    return true;
}

bool print_builtin_executes() {
    auto module_result = plan_module(
        "layer model(x: tensor[float32]): tensor[float32]:\n"
        "  print(x)\n"
        "  return x\n"
    );
    if (const auto* diagnostic = std::get_if<Diagnostic>(&module_result)) {
        std::cerr << "executor-print: plan failed: " << diagnostic->toString() << '\n';
        return false;
    }

    GraphExecutorOptions options;
    options.tensor_shapes["x"] = {2, 2};
    auto execution = execute_graph_module(std::get<GraphModule>(module_result), "model", options);
    if (const auto* diagnostic = std::get_if<Diagnostic>(&execution)) {
        std::cerr << "executor-print: execution failed: " << diagnostic->toString() << '\n';
        return false;
    }
    return true;
}

bool none_return_and_implicit_none_execute() {
    for (const std::string& source : {
        std::string(
            "layer model(): None:\n"
            "  print(\"hi\")\n"
        ),
        std::string(
            "fn helper():\n"
            "  print(\"from helper\")\n"
            "\n"
            "layer model():\n"
            "  helper()\n"
            "  print(\"from model\")\n"
        ),
        std::string(
            "layer model(): None:\n"
            "  print(\"bare return\")\n"
            "  return\n"
        )
    }) {
        auto module_result = plan_module(source);
        if (const auto* diagnostic = std::get_if<Diagnostic>(&module_result)) {
            std::cerr << "executor-none-return: plan failed: " << diagnostic->toString() << '\n';
            return false;
        }
        const GraphModule& module = std::get<GraphModule>(module_result);
        const Graph* model = find_graph(module, "model");
        if (model == nullptr || model->returnType.kind != FeTypeKind::None || !model->outputs.empty()) {
            std::cerr << "executor-none-return: expected None return type with 0 outputs\n";
            return false;
        }
        auto execution = execute_graph_module(module, "model", GraphExecutorOptions{});
        if (const auto* diagnostic = std::get_if<Diagnostic>(&execution)) {
            std::cerr << "executor-none-return: execution failed: " << diagnostic->toString() << '\n';
            return false;
        }
        if (!std::get<GraphExecutionResult>(execution).outputs.empty()) {
            std::cerr << "executor-none-return: expected empty runtime outputs for None function\n";
            return false;
        }
    }
    return true;
}

std::variant<LoweredModule, Diagnostic> compile_to_fe(const std::string& source) {
    TokenizeResult tokenized = tokenizeWithDiagnostic(source);
    if (const auto* diagnostic = std::get_if<Diagnostic>(&tokenized)) {
        return *diagnostic;
    }
    Parser parser(std::get<std::vector<Token>>(std::move(tokenized)));
    ParseResult parsed = parser.parseProgram();
    if (const auto* diagnostic = std::get_if<Diagnostic>(&parsed)) {
        return *diagnostic;
    }
    SemanticAnalyzer analyzer;
    SemanticResult semantic_result = analyzer.analyzeWithInfo(std::get<Program>(parsed));
    if (const auto* diagnostic = std::get_if<Diagnostic>(&semantic_result)) {
        return *diagnostic;
    }
    FrontendLowerer lowerer(std::get<Program>(parsed), std::get<SemanticInfo>(semantic_result));
    return lowerer.lower();
}

bool loop_and_control_flow_execute() {
    auto compile = compile_to_fe;

    // Range loop 1 to 5 (half-open: 1 + 2 + 3 + 4 = 10) + anonymous range (3 iters = 30)
    {
        auto lowered = compile(
            "layer model(): int32:\n"
            "  total = 0\n"
            "  loop i = 1 to 5:\n"
            "    total = total + i\n"
            "  loop 0 to 3:\n"
            "    total = total + 10\n"
            "  return total\n"
        );
        if (const auto* diagnostic = std::get_if<Diagnostic>(&lowered)) {
            std::cerr << "executor-loop-range: compile failed: " << diagnostic->toString() << '\n';
            return false;
        }
        auto exec = execute_frontend_module(std::get<LoweredModule>(lowered), "model", GraphExecutorOptions{});
        if (const auto* diagnostic = std::get_if<Diagnostic>(&exec)) {
            std::cerr << "executor-loop-range: run failed: " << diagnostic->toString() << '\n';
            return false;
        }
        const auto& outputs = std::get<GraphExecutionResult>(exec).outputs;
        if (outputs.size() != 1 || std::get<std::int64_t>(outputs.begin()->second) != 40) {
            std::cerr << "executor-loop-range: expected 40\n";
            return false;
        }
    }

    // Condition loop + infinite loop with break + nested inner break
    {
        auto lowered = compile(
            "layer model(): int32:\n"
            "  x = 0\n"
            "  running = true\n"
            "  loop running:\n"
            "    x = x + 1\n"
            "    if x == 3:\n"
            "      running = false\n"
            "  loop:\n"
            "    x = x + 10\n"
            "    if x >= 23:\n"
            "      break\n"
            "  loop i = 0 to 2:\n"
            "    loop:\n"
            "      x = x + 1\n"
            "      break\n"
            "  return x\n"
        );
        if (const auto* diagnostic = std::get_if<Diagnostic>(&lowered)) {
            std::cerr << "executor-loop-cond-break: compile failed: " << diagnostic->toString() << '\n';
            return false;
        }
        auto exec = execute_frontend_module(std::get<LoweredModule>(lowered), "model", GraphExecutorOptions{});
        if (const auto* diagnostic = std::get_if<Diagnostic>(&exec)) {
            std::cerr << "executor-loop-cond-break: run failed: " << diagnostic->toString() << '\n';
            return false;
        }
        const auto& outputs = std::get<GraphExecutionResult>(exec).outputs;
        if (outputs.size() != 1 || std::get<std::int64_t>(outputs.begin()->second) != 25) {
            std::cerr << "executor-loop-cond-break: expected 25\n";
            return false;
        }
    }

    // Tensor ops inside loop + None return
    {
        auto lowered = compile(
            "layer model(): None:\n"
            "  acc = zeros(2, 2)\n"
            "  loop 0 to 3:\n"
            "    acc = acc + ones(2, 2)\n"
            "  print(acc)\n"
        );
        if (const auto* diagnostic = std::get_if<Diagnostic>(&lowered)) {
            std::cerr << "executor-loop-tensor: compile failed: " << diagnostic->toString() << '\n';
            return false;
        }
        auto exec = execute_frontend_module(std::get<LoweredModule>(lowered), "model", GraphExecutorOptions{});
        if (const auto* diagnostic = std::get_if<Diagnostic>(&exec)) {
            std::cerr << "executor-loop-tensor: run failed: " << diagnostic->toString() << '\n';
            return false;
        }
        if (!std::get<GraphExecutionResult>(exec).outputs.empty()) {
            std::cerr << "executor-loop-tensor: expected empty outputs for None return\n";
            return false;
        }
    }

    return true;
}

bool structs_execute_with_copy_semantics() {
    // Positional, named, default, copy-on-assign, nested mutation, fn pass-by-value, and struct return
    {
        auto lowered = compile_to_fe(
            "struct Point:\n"
            "  x: float64\n"
            "  y: float64 = 2.0\n"
            "\n"
            "struct Rect:\n"
            "  origin: Point\n"
            "  w: float64\n"
            "\n"
            "fn bump_x(p: Point, dx: float64): Point:\n"
            "  p.x = p.x + dx\n"
            "  return p\n"
            "\n"
            "layer model(): float64:\n"
            "  p1 = Point(1.0)\n"
            "  p2 = p1\n"
            "  p2.x = 10.0\n"
            "  p3 = bump_x(p1, 5.0)\n"
            "  r1 = Rect(origin: Point(y: 4.0, x: 3.0), w: 8.0)\n"
            "  r2 = r1\n"
            "  r2.origin.x = 50.0\n"
            "  same = p1 == Point(1.0, 2.0)\n"
            "  if !same:\n"
            "    return -1.0\n"
            "  return p1.x + p2.x + p3.x + r1.origin.x + r2.origin.x + r1.w\n"
        );
        if (const auto* diagnostic = std::get_if<Diagnostic>(&lowered)) {
            std::cerr << "executor-struct-copy: compile failed: " << diagnostic->toString() << '\n';
            return false;
        }
        auto exec = execute_frontend_module(std::get<LoweredModule>(lowered), "model", GraphExecutorOptions{});
        if (const auto* diagnostic = std::get_if<Diagnostic>(&exec)) {
            std::cerr << "executor-struct-copy: run failed: " << diagnostic->toString() << '\n';
            return false;
        }
        const auto& outputs = std::get<GraphExecutionResult>(exec).outputs;
        // Expected: p1.x(1) + p2.x(10) + p3.x(6) + r1.origin.x(3) + r2.origin.x(50) + r1.w(8) = 78.0
        if (outputs.size() != 1 || std::abs(std::get<double>(outputs.begin()->second) - 78.0) > 1e-9) {
            std::cerr << "executor-struct-copy: expected 78.0\n";
            return false;
        }
    }

    // Returning a struct directly into GraphExecutionResult + tensor field inside struct
    {
        auto lowered = compile_to_fe(
            "struct State:\n"
            "  step: int32\n"
            "  w: tensor[float32]\n"
            "\n"
            "layer model(): State:\n"
            "  s = State(0, ones(2, 2))\n"
            "  s.step = s.step + 1\n"
            "  s.w = s.w + ones(2, 2)\n"
            "  return s\n"
        );
        if (const auto* diagnostic = std::get_if<Diagnostic>(&lowered)) {
            std::cerr << "executor-struct-tensor: compile failed: " << diagnostic->toString() << '\n';
            return false;
        }
        auto exec = execute_frontend_module(std::get<LoweredModule>(lowered), "model", GraphExecutorOptions{});
        if (const auto* diagnostic = std::get_if<Diagnostic>(&exec)) {
            std::cerr << "executor-struct-tensor: run failed: " << diagnostic->toString() << '\n';
            return false;
        }
        const auto& outputs = std::get<GraphExecutionResult>(exec).outputs;
        if (outputs.size() != 1 || !std::holds_alternative<GraphRuntimeStruct>(outputs.begin()->second)) {
            std::cerr << "executor-struct-tensor: expected GraphRuntimeStruct output\n";
            return false;
        }
        const auto& st = std::get<GraphRuntimeStruct>(outputs.begin()->second);
        if (st.type_name != "State" ||
            std::get<std::int64_t>(st.storage->fields.at("step")) != 1 ||
            std::abs(std::get<SimpleTensor>(st.storage->fields.at("w")).data[0] - 2.0f) > 1e-6f) {
            std::cerr << "executor-struct-tensor: unexpected struct fields\n";
            return false;
        }
    }

    return true;
}

bool enums_execute_with_structs_and_equality() {
    // Enum in FrontendInterpreter (with if branching, structs, and function pass/return)
    {
        auto lowered = compile_to_fe(
            "enum Color:\n"
            "  Red\n"
            "  Green\n"
            "  Blue\n"
            "\n"
            "struct Palette:\n"
            "  primary: Color = Color.Green\n"
            "  accent: Color\n"
            "\n"
            "fn score(c: Color): int32:\n"
            "  if c == Color.Red:\n"
            "    return 10\n"
            "  elif c == Color.Green:\n"
            "    return 20\n"
            "  return 30\n"
            "\n"
            "layer model(): int32:\n"
            "  p1 = Palette(accent: Color.Blue)\n"
            "  p2 = p1\n"
            "  p2.primary = Color.Red\n"
            "  return score(p1.primary) + score(p2.primary) + score(p1.accent)\n"
        );
        if (const auto* diagnostic = std::get_if<Diagnostic>(&lowered)) {
            std::cerr << "executor-enum-fe: compile failed: " << diagnostic->toString() << '\n';
            return false;
        }
        auto exec = execute_frontend_module(std::get<LoweredModule>(lowered), "model", GraphExecutorOptions{});
        if (const auto* diagnostic = std::get_if<Diagnostic>(&exec)) {
            std::cerr << "executor-enum-fe: run failed: " << diagnostic->toString() << '\n';
            return false;
        }
        const auto& outputs = std::get<GraphExecutionResult>(exec).outputs;
        // score(Green)=20 + score(Red)=10 + score(Blue)=30 => 60
        if (outputs.size() != 1 || std::get<std::int64_t>(outputs.begin()->second) != 60) {
            std::cerr << "executor-enum-fe: expected 60\n";
            return false;
        }
    }

    // Returning an enum directly + straight-line GraphModule equality
    {
        auto module_result = plan_module(
            "enum Mode:\n"
            "  Train\n"
            "  Eval\n"
            "\n"
            "layer model(): Mode:\n"
            "  m = Mode.Eval\n"
            "  print(m)\n"
            "  return m\n"
        );
        if (const auto* diagnostic = std::get_if<Diagnostic>(&module_result)) {
            std::cerr << "executor-enum-graph: plan failed: " << diagnostic->toString() << '\n';
            return false;
        }
        auto exec = execute_graph_module(std::get<GraphModule>(module_result), "model", GraphExecutorOptions{});
        if (const auto* diagnostic = std::get_if<Diagnostic>(&exec)) {
            std::cerr << "executor-enum-graph: run failed: " << diagnostic->toString() << '\n';
            return false;
        }
        const auto& outputs = std::get<GraphExecutionResult>(exec).outputs;
        if (outputs.size() != 1 || !std::holds_alternative<GraphRuntimeEnum>(outputs.begin()->second)) {
            std::cerr << "executor-enum-graph: expected GraphRuntimeEnum output\n";
            return false;
        }
        const auto& en = std::get<GraphRuntimeEnum>(outputs.begin()->second);
        if (en.type_name != "Mode" || en.variant_name != "Eval" || en.ordinal != 1) {
            std::cerr << "executor-enum-graph: unexpected enum value\n";
            return false;
        }
    }

    return true;
}

bool strings_and_lists_execute() {
    auto lowered = compile_to_fe(
        "layer model(): str:\n"
        "  s = \"ab\" + \"cd\\n\"\n"
        "  xs: [int32] = [10, 20]\n"
        "  xs = list_append(xs, 30)\n"
        "  xs = list_pop(xs)\n"
        "  first = list_get(xs, 0)\n"
        "  sub = substr(s, 1, 2)\n"
        "  ch = char_at(s, 0)\n"
        "  ok = ch < \"z\" && len(s) == 5 && len(xs) == 2\n"
        "  if !ok:\n"
        "    return \"fail\"\n"
        "  return sub + \":\" + int_to_str(first)\n"
    );
    if (const auto* diagnostic = std::get_if<Diagnostic>(&lowered)) {
        std::cerr << "executor-str-list: compile failed: " << diagnostic->toString() << '\n';
        return false;
    }
    auto exec = execute_frontend_module(std::get<LoweredModule>(lowered), "model", GraphExecutorOptions{});
    if (const auto* diagnostic = std::get_if<Diagnostic>(&exec)) {
        std::cerr << "executor-str-list: run failed: " << diagnostic->toString() << '\n';
        return false;
    }
    const auto& outputs = std::get<GraphExecutionResult>(exec).outputs;
    if (outputs.size() != 1 || std::get<std::string>(outputs.begin()->second) != "bc:10") {
        std::cerr << "executor-str-list: expected bc:10\n";
        return false;
    }
    return true;
}

bool edge_cases_and_runtime_errors() {
    // 1. 3-level deep nested struct CoW + list CoW + nested loop break + negative floor div
    {
        auto lowered = compile_to_fe(
            "struct Leaf:\n"
            "  v: int32\n"
            "struct Mid:\n"
            "  leaf: Leaf\n"
            "struct Outer:\n"
            "  mid: Mid\n"
            "\n"
            "layer model(): int32:\n"
            "  o1 = Outer(Mid(Leaf(5)))\n"
            "  o2 = o1\n"
            "  o2.mid.leaf.v = 99\n"
            "\n"
            "  a: [int32] = [1, 2]\n"
            "  b = a\n"
            "  b = list_append(b, 3)\n"
            "  eq_same = a == [1, 2]\n"
            "  eq_diff = a == b\n"
            "  if !eq_same || eq_diff:\n"
            "    return -1\n"
            "\n"
            "  hits = 0\n"
            "  loop i = 0 to 3:\n"
            "    loop j = 0 to 5:\n"
            "      if j == 2:\n"
            "        break\n"
            "      hits = hits + 1\n"
            "\n"
            "  neg_div = -7 // 2\n"
            "  return o1.mid.leaf.v + o2.mid.leaf.v + hits + len(a) + len(b) + neg_div\n"
        );
        if (const auto* diagnostic = std::get_if<Diagnostic>(&lowered)) {
            std::cerr << "executor-edge-cases: compile failed: " << diagnostic->toString() << '\n';
            return false;
        }
        auto exec = execute_frontend_module(std::get<LoweredModule>(lowered), "model", GraphExecutorOptions{});
        if (const auto* diagnostic = std::get_if<Diagnostic>(&exec)) {
            std::cerr << "executor-edge-cases: run failed: " << diagnostic->toString() << '\n';
            return false;
        }
        const auto& outputs = std::get<GraphExecutionResult>(exec).outputs;
        // 5 + 99 + (3*2=6) + 2 + 3 + (-4) = 111
        if (outputs.size() != 1 || std::get<std::int64_t>(outputs.begin()->second) != 111) {
            std::cerr << "executor-edge-cases: expected 111\n";
            return false;
        }
    }

    // 2. Runtime boundary & error diagnostics
    const std::vector<std::pair<std::string, std::string>> error_cases{
        {"char_at(\"hi\", 5)", "out of bounds"},
        {"substr(\"hi\", 5, 1)", "out of bounds"},
        {"list_get([1, 2], 5)", "out of bounds"},
        {"list_pop([1])", ""},
        {"1 // 0", "Division by zero"},
        {"1.0 / 0.0", "Division by zero"},
        {"1.0 // 0.0", "Division by zero"},
    };
    for (std::size_t idx = 0; idx < error_cases.size(); ++idx) {
        const bool is_float_case = idx >= 5;
        std::string body = is_float_case ? "layer model(): float64:\n" : "layer model(): int32:\n";
        if (idx == 3) {
            body += "  xs: [int32] = []\n  xs = list_pop(xs)\n  return 0\n";
        } else if (idx < 2) {
            body += "  s = " + error_cases[idx].first + "\n  return len(s)\n";
        } else {
            body += "  return " + error_cases[idx].first + "\n";
        }
        auto lowered = compile_to_fe(body);
        if (const auto* diagnostic = std::get_if<Diagnostic>(&lowered)) {
            std::cerr << "executor-runtime-error[" << idx << "]: compile failed: "
                      << diagnostic->toString() << '\n';
            return false;
        }
        auto exec = execute_frontend_module(std::get<LoweredModule>(lowered), "model", GraphExecutorOptions{});
        if (std::holds_alternative<GraphExecutionResult>(exec)) {
            std::cerr << "executor-runtime-error[" << idx << "]: expected runtime error\n";
            return false;
        }
        if (!error_cases[idx].second.empty() &&
            std::get<Diagnostic>(exec).toString().find(error_cases[idx].second) == std::string::npos) {
            std::cerr << "executor-runtime-error[" << idx << "]: unexpected diagnostic: "
                      << std::get<Diagnostic>(exec).toString() << '\n';
            return false;
        }
    }

    // 3. Local struct variable shadows config of the same name
    {
        auto lowered = compile_to_fe(
            "config cfg:\n"
            "  val: int32 = 99\n"
            "struct Box:\n"
            "  val: int32 = 7\n"
            "layer model(): int32:\n"
            "  cfg = Box(42)\n"
            "  return cfg.val\n"
        );
        if (const auto* diagnostic = std::get_if<Diagnostic>(&lowered)) {
            std::cerr << "executor-config-shadow: compile failed: " << diagnostic->toString() << '\n';
            return false;
        }
        auto exec = execute_frontend_module(std::get<LoweredModule>(lowered), "model", GraphExecutorOptions{});
        if (const auto* diagnostic = std::get_if<Diagnostic>(&exec)) {
            std::cerr << "executor-config-shadow: run failed: " << diagnostic->toString() << '\n';
            return false;
        }
        const auto& outputs = std::get<GraphExecutionResult>(exec).outputs;
        if (outputs.size() != 1 || std::get<std::int64_t>(outputs.begin()->second) != 42) {
            std::cerr << "executor-config-shadow: expected 42\n";
            return false;
        }
    }

    return true;
}

bool tensor_safety_bounds_and_overflow_checks() {
    if (checked_num_elements(std::vector<std::int64_t>{-1, 4}).has_value() ||
        checked_num_elements(std::vector<std::int64_t>{0, 4}).has_value() ||
        checked_num_elements(std::vector<std::int64_t>{10000000000LL, 10000000000LL}).has_value() ||
        numElements(std::vector<std::int64_t>{-2, 3}) != 0 ||
        numElements(std::vector<std::int64_t>{0, 3}) != 0) {
        std::cerr << "safety: invalid/overflowing shapes should be rejected\n";
        return false;
    }

    if (!make_linear_weight(-2, 3, "float32").data.empty() ||
        !make_embedding_weight(-2, 3, "float32").data.empty()) {
        std::cerr << "safety: negative weight dims should yield empty tensor\n";
        return false;
    }

    SimpleTensor x{{1, 2}, {1.0F, 2.0F}, "float32"};
    if (!std::holds_alternative<Diagnostic>(apply_rms_norm(x, 0)) ||
        !std::holds_alternative<Diagnostic>(apply_rms_norm(x, -2))) {
        std::cerr << "safety: rms_norm should reject non-positive hidden_size\n";
        return false;
    }

    if (!std::holds_alternative<Diagnostic>(apply_rope(x, 0, 10000.0)) ||
        !std::holds_alternative<Diagnostic>(apply_rope(x, -2, 10000.0))) {
        std::cerr << "safety: rope should reject non-positive head_dim\n";
        return false;
    }

    SimpleTensor truncated_target{{1, 2}, {1.0F}, "float32"};
    if (!std::holds_alternative<Diagnostic>(apply_cross_entropy(x, truncated_target))) {
        std::cerr << "safety: cross_entropy should reject mismatched target data length\n";
        return false;
    }

    SimpleTensor weight{{2, 2}, {0.1F, 0.2F, 0.3F, 0.4F}, "float32"};
    SimpleTensor nan_idx{{1}, {std::numeric_limits<float>::quiet_NaN()}, "float32"};
    SimpleTensor oob_idx{{1}, {2.0F}, "float32"};
    if (!std::holds_alternative<Diagnostic>(apply_embedding_with_parameters(nan_idx, weight, 2, 2)) ||
        !std::holds_alternative<Diagnostic>(apply_embedding_with_parameters(oob_idx, weight, 2, 2))) {
        std::cerr << "safety: embedding should reject NaN and out-of-range indices\n";
        return false;
    }

    SimpleTensor bad_lhs{{-2, 2}, {1.0F, 2.0F}, "float32"};
    SimpleTensor rhs{{2, 1}, {1.0F, 2.0F}, "float32"};
    if (!std::holds_alternative<Diagnostic>(matmul(bad_lhs, rhs))) {
        std::cerr << "safety: matmul should reject invalid tensor shape/data\n";
        return false;
    }

    return true;
}

bool vm_cow_list_append_and_dyn_tensor_execute() {
    auto lowered = compile_to_fe(
        "layer model(): int32:\n"
        "  a = [1, 2]\n"
        "  b = a\n"
        "  b = list_append(b, 3)\n"
        "  b = list_append(b, 4)\n"
        "  x = 5\n"
        "  t = tensor([[x, x + 1], [x + 2, x + 3]])\n"
        "  s = sum(t)\n"
        "  print(s)\n"
        "  return len(a) * 100 + len(b)\n"
    );
    if (const auto* diagnostic = std::get_if<Diagnostic>(&lowered)) {
        std::cerr << "vm-cow-dyn: compile failed: " << diagnostic->toString() << '\n';
        return false;
    }
    auto exec = execute_frontend_module(std::get<LoweredModule>(lowered), "model", GraphExecutorOptions{});
    if (const auto* diagnostic = std::get_if<Diagnostic>(&exec)) {
        std::cerr << "vm-cow-dyn: run failed: " << diagnostic->toString() << '\n';
        return false;
    }
    const auto& outputs = std::get<GraphExecutionResult>(exec).outputs;
    // len(a) = 2, len(b) = 4 => 204
    if (outputs.size() != 1 || std::get<std::int64_t>(outputs.begin()->second) != 204) {
        std::cerr << "vm-cow-dyn: expected 204\n";
        return false;
    }
    return true;
}

} // namespace

int main() {
    const std::vector<bool> checks{
        matmul_relu_executes(),
        runtime_tensor_data_is_aligned(),
        callable_linear_and_tanh_execute(),
        module_local_function_calls_execute(),
        missing_shape_returns_runtime_diagnostic(),
        skipped_and_unknown_entry_diagnostics(),
        print_builtin_executes(),
        none_return_and_implicit_none_execute(),
        loop_and_control_flow_execute(),
        structs_execute_with_copy_semantics(),
        enums_execute_with_structs_and_equality(),
        strings_and_lists_execute(),
        edge_cases_and_runtime_errors(),
        tensor_safety_bounds_and_overflow_checks(),
        vm_cow_list_append_and_dyn_tensor_execute(),
    };

    for (bool check : checks) {
        if (!check) {
            return 1;
        }
    }
    return 0;
}
