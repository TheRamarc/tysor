#include "train_executor.h"

#include "cpu_executor.h"
#include "optimizer.h"
#include "runtime_utils.h"

#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <optional>
#include <string>
#include <variant>

namespace {

Diagnostic train_error(std::string message) {
    return Diagnostic::error(DiagnosticCode::RuntimeTrainError, std::move(message));
}

const FeExecutionRun* find_train_run(const LoweredModule& lowered, const std::string& entry) {
    if (!lowered.executionPlan) {
        return nullptr;
    }
    for (const auto& run : lowered.executionPlan->runs) {
        if (run.modelName == entry) {
            return &run;
        }
    }
    return nullptr;
}

const FeTrain* find_train_config(const LoweredModule& lowered, const std::string& train_name) {
    for (const auto& train : lowered.trains) {
        if (train.name == train_name) {
            return &train;
        }
    }
    return nullptr;
}

std::int64_t train_iterations(const FeExecutionRun& run) {
    if (!run.iteration) {
        return 1;
    }
    if (const auto* value = std::get_if<std::int64_t>(&run.iteration->value)) {
        return *value;
    }
    return 1;
}

std::variant<std::size_t, Diagnostic> resolve_objective_id(const FeExecutionRun& run, const Graph& plan) {
    if (run.objectiveSymbol) {
        auto found = plan.namedValues.find(*run.objectiveSymbol);
        if (found == plan.namedValues.end()) {
            return train_error("Could not resolve objective '" + *run.objectiveSymbol + "' in execution plan");
        }
        return found->second;
    }
    if (plan.outputs.empty()) {
        return train_error("Graph does not have a return value");
    }
    return plan.outputs.front();
}

float tensor_sum(const SimpleTensor& tensor) {
    return std::accumulate(tensor.data.begin(), tensor.data.end(), 0.0F);
}

} // namespace

std::optional<Diagnostic> run_train_graph_module(
    const LoweredModule& lowered,
    const GraphModule& module,
    const std::string& entry,
    const GraphExecutorOptions& options
) {
    if (module.backend != BackendKind::Host) {
        return train_error("C++ train currently supports the host backend only");
    }
    TYSOR_ASSIGN_OR_RETURN(
        const Graph* graph,
        require_entry_graph(module, entry, DiagnosticCode::RuntimeTrainError)
    );
    const FeExecutionRun* run = find_train_run(lowered, entry);
    if (run == nullptr) {
        return train_error("Train executor requires a resolved 'config model' execution run");
    }
    const FeTrain* train_config = find_train_config(lowered, run->trainName);
    TYSOR_ASSIGN_OR_RETURN(OptimizerConfig config, build_optimizer_config(*run, train_config));
    TYSOR_ASSIGN_OR_RETURN(std::size_t objective_id, resolve_objective_id(*run, *graph));

    const std::int64_t iterations = train_iterations(*run);
    if (iterations <= 0) {
        return train_error("Train iterations must be positive");
    }

    std::map<std::string, SimpleTensor> parameters;
    OptimizerState optimizer_state;

    GraphExecutorOptions step_options = options;
    step_options.collect_intermediate_values = true;
    step_options.persistent_parameters = &parameters;

    std::cout << "\n--- Training Output ---\n";
    std::cout << "backend=host\n";
    for (std::int64_t step = 0; step < iterations; ++step) {
        TYSOR_ASSIGN_OR_RETURN(GraphExecutionResult result, execute_graph(*graph, step_options));
        TYSOR_ASSIGN_OR_RETURN(
            const SimpleTensor* objective,
            require_tensor(result, objective_id, "objective runtime value", DiagnosticCode::RuntimeTrainError)
        );
        TYSOR_ASSIGN_OR_RETURN(
            BackwardResult backward,
            compute_parameter_gradients(*graph, result, objective_id, &parameters)
        );
        const float loss = tensor_sum(*objective);
        TYSOR_RETURN_IF_ERROR(
            apply_optimizer_step(parameters, backward.param_grads, config, step + 1, optimizer_state)
        );
        std::cout << "step=" << (step + 1)
                  << " loss=" << std::fixed << std::setprecision(6) << loss
                  << " params=" << parameters.size() << '\n';
    }
    std::cout << "-----------------------\n";
    return std::nullopt;
}
