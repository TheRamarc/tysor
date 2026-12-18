#include "cli_driver.h"

#include "cli_args.h"
#include "cli_pipeline.h"
#include "cpu_executor.h"
#include "llvm_codegen.h"
#include "metal_executor.h"
#include "runtime_utils.h"
#include "train_executor.h"

#include <fstream>
#include <iostream>
#include <optional>
#include <sstream>
#include <utility>
#include <vector>

namespace {

// Helper function to read the entire contents of a source file into a string
std::variant<std::string, Diagnostic> read_source_file(const std::string& path) {
    std::ifstream input(path);
    if (!input) {
        return Diagnostic::error(DiagnosticCode::CliFileError, "could not read " + path);
    }
    std::ostringstream buffer;
    buffer << input.rdbuf();
    return buffer.str();
}

// Intercepts and executes standalone commands like --help, --version, or --metal-device
std::optional<int> handle_builtin_command(const std::vector<std::string>& raw_args) {
    if (raw_args.empty() ||
        (raw_args.size() == 1 && (raw_args[0] == "-h" || raw_args[0] == "--help"))) {
        std::cout << usage();
        return 0;
    }
    if (raw_args.size() == 1 && (raw_args[0] == "-V" || raw_args[0] == "--version")) {
        std::cout << "tysor 0.1.0\n";
        return 0;
    }
    if (raw_args.size() == 1 && raw_args[0] == "--metal-device") {
        auto result = probe_native_metal_device();
        if (const auto* diagnostic = std::get_if<Diagnostic>(&result)) {
            std::cerr << diagnostic->toString() << '\n';
            return 1;
        }
        std::cout << "metal_device " << std::get<std::string>(result) << '\n';
        return 0;
    }
    return std::nullopt;
}

std::variant<CliOptions, int> parse_or_report(const std::vector<std::string>& raw_args) {
    CliParseResult parsed = parse_cli(raw_args);
    if (const auto* diagnostic = std::get_if<Diagnostic>(&parsed)) {
        std::cerr << diagnostic->toString() << '\n';
        std::cerr << "usage: " << usage();
        return 2;
    }
    return std::get<CliOptions>(std::move(parsed));
}

int fail_with_diagnostic(
    const std::string& path,
    const std::string& source,
    const Diagnostic& diagnostic
) {
    std::cout.flush();
    std::cerr << diagnostic.formatWithSource(path, source) << '\n';
    return 1;
}

// Checks if the user requested any actions that are not yet implemented in the C++ port
std::optional<Diagnostic> unsupported_requested_actions(const CliOptions& options) {
    std::vector<std::string> actions;
    if (options.emit_metal) {
        actions.push_back("--emit-metal");
    }
    if (options.emit_pytorch) {
        actions.push_back("--emit-pytorch");
    }
    if (options.emit_cuda) {
        actions.push_back("--emit-cuda");
    }
    if (actions.empty()) {
        return std::nullopt;
    }

    std::ostringstream message;
    message << "requested action";
    if (actions.size() > 1) {
        message << "s";
    }
    message << (actions.size() == 1 ? " requires" : " require");
    message << " backend codegen/runtime, which is not supported in tysor yet:";
    for (const auto& action : actions) {
        message << ' ' << action;
    }
    return Diagnostic::error(DiagnosticCode::CliArgsError, message.str())
        .withHelp("tysor currently supports compiler pipeline dumps and host --run execution");
}

// Executes the compiled entry function using the appropriate backend runtime
std::optional<Diagnostic> run_entry_function(const CompiledProgram& compiled, const CliOptions& options) {
    if (options.backend == BackendKind::Llvm) {
        auto res = execute_llvm_module(compiled.lowered, options.entry, options.tensor_shapes);
        if (const auto* diagnostic = std::get_if<Diagnostic>(&res)) {
            return *diagnostic;
        }
        if (std::get<int>(res) != 0) {
            return Diagnostic::error(
                DiagnosticCode::RuntimeError,
                "LLVM native binary exited with code " + std::to_string(std::get<int>(res)));
        }
        return std::nullopt;
    }

    if (!compiled.graph || !compiled.graph->scheduled) {
        return Diagnostic::error(DiagnosticCode::RuntimeError, "scheduled graph was not built for --run");
    }

    GraphExecutorOptions executor_options;
    executor_options.tensor_shapes = options.tensor_shapes;
    
    const Graph* entry_graph = find_graph(*compiled.graph, options.entry);
    bool entry_returns_none = entry_graph != nullptr && entry_graph->returnType.kind == FeTypeKind::None;
    bool use_frontend_eval = false;
    if (entry_graph == nullptr && options.backend == BackendKind::Host) {
        for (const auto& layer : compiled.lowered.layers) {
            if (layer.name == options.entry) {
                use_frontend_eval = true;
                entry_returns_none = layer.returnType.kind == FeTypeKind::None;
                break;
            }
        }
        if (!use_frontend_eval) {
            for (const auto& fn : compiled.lowered.functions) {
                if (fn.name == options.entry) {
                    use_frontend_eval = true;
                    entry_returns_none = fn.returnType.kind == FeTypeKind::None;
                    break;
                }
            }
        }
    }

    // Dispatch to the correct backend executor
    auto execution = options.backend == BackendKind::Metal
        ? execute_metal_graph_module(*compiled.graph, options.entry, executor_options)
        : (use_frontend_eval
            ? execute_frontend_module(compiled.lowered, options.entry, executor_options)
            : execute_graph_module(*compiled.graph, options.entry, executor_options));
        
    if (const auto* diagnostic = std::get_if<Diagnostic>(&execution)) {
        return *diagnostic;
    }
    
    const GraphExecutionResult& result = std::get<GraphExecutionResult>(execution);
    if (result.outputs.empty()) {
        if (entry_returns_none) {
            return std::nullopt;
        }
        return Diagnostic::error(DiagnosticCode::RuntimeError, "Entry function did not return a value");
    }
    if (result.outputs.size() != 1) {
        return Diagnostic::error(DiagnosticCode::RuntimeError, "Runtime interpreter currently supports a single return value");
    }
    
    // Print the result to stdout
    print_graph_runtime_value(result.outputs.begin()->second);
    return std::nullopt;
}

// Core driver function for executing the full compiler pipeline and runtime actions
int run_program(CliOptions options) {
    // Read the source file from disk
    auto source_result = read_source_file(*options.input_path);
    if (const auto* diagnostic = std::get_if<Diagnostic>(&source_result)) {
        std::cerr << diagnostic->toString() << '\n';
        return 1;
    }

    const std::string source = std::get<std::string>(std::move(source_result));
    const bool show_summary = options.verbose || options.tokens || options.ast ||
                              options.semantics || options.ir || options.graph ||
                              options.plan || options.print_pipeline;
    if (show_summary) {
        print_bootstrap_summary(options, source.size());
        std::cout.flush();
    }

    // Compile the source code to an execution plan
    CompileResult compiled_result = compile_source(source, options);
    if (const auto* diagnostic = std::get_if<Diagnostic>(&compiled_result)) {
        return fail_with_diagnostic(*options.input_path, source, *diagnostic);
    }

    // Output any requested debug dumps
    const auto compiled = std::get<CompiledProgram>(std::move(compiled_result));
    if (show_summary) {
        print_compile_summary(compiled);
    }
    print_requested_dumps(compiled);

    if (options.emit_llvm) {
        auto ll_result = generate_llvm_ir(compiled.lowered, options.entry, options.tensor_shapes);
        if (const auto* diagnostic = std::get_if<Diagnostic>(&ll_result)) {
            return fail_with_diagnostic(*options.input_path, source, *diagnostic);
        }
        if (options.output_path) {
            std::ofstream ofs(*options.output_path, std::ios::binary);
            if (!ofs) {
                return fail_with_diagnostic(
                    *options.input_path,
                    source,
                    Diagnostic::error(DiagnosticCode::CliFileError, "could not write " + *options.output_path));
            }
            ofs << std::get<std::string>(ll_result);
        } else {
            std::cout << std::get<std::string>(ll_result);
        }
    }

    // Validate that the requested actions are supported
    if (const auto unsupported = unsupported_requested_actions(options)) {
        return fail_with_diagnostic(*options.input_path, source, *unsupported);
    }

    if (options.output_path && !options.emit_llvm) {
        if (options.backend != BackendKind::Llvm) {
            return fail_with_diagnostic(
                *options.input_path,
                source,
                Diagnostic::error(DiagnosticCode::CliArgsError, "-o / --output is only supported with --backend llvm or --emit-llvm"));
        }
        if (const auto diagnostic = compile_llvm_executable(
                compiled.lowered, options.entry, options.tensor_shapes, *options.output_path)) {
            return fail_with_diagnostic(*options.input_path, source, *diagnostic);
        }
    }

    // Execute the forward pass if requested
    if (options.run) {
        if (const auto diagnostic = run_entry_function(compiled, options)) {
            return fail_with_diagnostic(*options.input_path, source, *diagnostic);
        }
    }

    // Execute the backward pass (gradients) if requested
    if (options.backward) {
        if (!compiled.graph || !compiled.graph->scheduled) {
            return fail_with_diagnostic(
                *options.input_path,
                source,
                Diagnostic::error(DiagnosticCode::RuntimeBackwardError, "scheduled graph was not built for --backward")
            );
        }
        GraphExecutorOptions executor_options;
        executor_options.tensor_shapes = options.tensor_shapes;
        if (const auto diagnostic = run_backward_graph_module(compiled.lowered, *compiled.graph, options.entry, executor_options)) {
            return fail_with_diagnostic(*options.input_path, source, *diagnostic);
        }
    }

    // Execute the training loop if requested
    if (options.train) {
        if (!compiled.graph || !compiled.graph->scheduled) {
            return fail_with_diagnostic(
                *options.input_path,
                source,
                Diagnostic::error(DiagnosticCode::RuntimeTrainError, "scheduled graph was not built for --train")
            );
        }
        GraphExecutorOptions executor_options;
        executor_options.tensor_shapes = options.tensor_shapes;
        if (const auto diagnostic = run_train_graph_module(compiled.lowered, *compiled.graph, options.entry, executor_options)) {
            return fail_with_diagnostic(*options.input_path, source, *diagnostic);
        }
    }

    if (options.print_pipeline) {
        std::cout << "pipeline=lexer->parser->semantic->frontend_ir->graph_ir->runtime\n";
    }

    return 0;
}

} // namespace

int run_cli(const std::vector<std::string>& raw_args) {
    if (const auto exit_code = handle_builtin_command(raw_args)) {
        return *exit_code;
    }

    auto parsed = parse_or_report(raw_args);
    if (const auto* exit_code = std::get_if<int>(&parsed)) {
        return *exit_code;
    }

    return run_program(std::get<CliOptions>(std::move(parsed)));
}
