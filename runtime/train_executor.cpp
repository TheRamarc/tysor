#include "train_executor.h"

#include "cpu_executor.h"
#include "runtime_utils.h"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <optional>
#include <string>
#include <variant>
#include <vector>

namespace {

enum class OptimizerKind {
    Sgd,
    Adam,
    AdamW,
};

struct OptimizerConfig {
    OptimizerKind kind = OptimizerKind::Sgd;
    double lr = 0.01;
    double beta1 = 0.9;
    double beta2 = 0.999;
    double eps = 1e-8;
    double weight_decay = 0.0;
};

struct AdamMoments {
    std::vector<float> m;
    std::vector<float> v;
};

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

double extra_scalar_or(const FeTrain* train_config, const std::string& key, double fallback) {
    if (train_config == nullptr) {
        return fallback;
    }
    auto found = train_config->extraProperties.find(key);
    if (found == train_config->extraProperties.end()) {
        return fallback;
    }
    if (const auto* value = std::get_if<double>(&found->second.value)) {
        return *value;
    }
    if (const auto* value = std::get_if<std::int64_t>(&found->second.value)) {
        return static_cast<double>(*value);
    }
    return fallback;
}

std::variant<OptimizerKind, Diagnostic> parse_optimizer_kind(const FeExecutionRun& run) {
    if (!run.optimizer) {
        return OptimizerKind::Sgd;
    }
    const auto* value = std::get_if<std::string>(&run.optimizer->value);
    if (value == nullptr) {
        return train_error("Train optimizer must be a string");
    }
    if (*value == "sgd") {
        return OptimizerKind::Sgd;
    }
    if (*value == "adam") {
        return OptimizerKind::Adam;
    }
    if (*value == "adamw") {
        return OptimizerKind::AdamW;
    }
    return train_error("Train executor supports optimizer='sgd', 'adam', or 'adamw'");
}

double train_learning_rate(const FeExecutionRun& run) {
    if (!run.learningRate) {
        return 0.01;
    }
    if (const auto* value = std::get_if<double>(&run.learningRate->value)) {
        return *value;
    }
    if (const auto* value = std::get_if<std::int64_t>(&run.learningRate->value)) {
        return static_cast<double>(*value);
    }
    return 0.01;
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

std::optional<Diagnostic> apply_optimizer_step(
    std::map<std::string, SimpleTensor>& parameters,
    const std::map<std::string, SimpleTensor>& gradients,
    const OptimizerConfig& config,
    std::int64_t step_number,
    std::map<std::string, AdamMoments>& moments
) {
    if (step_number <= 0) {
        return train_error("Train step number must be positive");
    }
    const double bias_correction1 = 1.0 - std::pow(config.beta1, static_cast<double>(step_number));
    const double bias_correction2 = 1.0 - std::pow(config.beta2, static_cast<double>(step_number));
    if (config.kind != OptimizerKind::Sgd &&
        (bias_correction1 == 0.0 || bias_correction2 == 0.0)) {
        return train_error("Optimizer beta1 and beta2 must be strictly less than 1.0");
    }

    for (const auto& [name, grad] : gradients) {
        auto parameter = parameters.find(name);
        if (parameter == parameters.end()) {
            continue;
        }
        if (parameter->second.shape != grad.shape || parameter->second.data.size() != grad.data.size()) {
            return train_error("Parameter gradient shape mismatch for '" + name + "'");
        }
        const std::size_t count = parameter->second.data.size();
        if (config.kind == OptimizerKind::Sgd) {
            const float lr = static_cast<float>(config.lr);
            const float wd = static_cast<float>(config.weight_decay);
            for (std::size_t index = 0; index < count; ++index) {
                const float g = wd != 0.0F
                    ? grad.data[index] + wd * parameter->second.data[index]
                    : grad.data[index];
                parameter->second.data[index] -= lr * g;
            }
            continue;
        }

        auto& state = moments[name];
        if (state.m.size() != count) {
            state.m.assign(count, 0.0F);
            state.v.assign(count, 0.0F);
        }
        const float b1 = static_cast<float>(config.beta1);
        const float b2 = static_cast<float>(config.beta2);
        const float one_minus_b1 = 1.0F - b1;
        const float one_minus_b2 = 1.0F - b2;
        const float inv_bc1 = static_cast<float>(1.0 / bias_correction1);
        const float inv_bc2 = static_cast<float>(1.0 / bias_correction2);
        const float lr = static_cast<float>(config.lr);
        const float eps = static_cast<float>(config.eps);
        const float wd = static_cast<float>(config.weight_decay);

        for (std::size_t index = 0; index < count; ++index) {
            float p = parameter->second.data[index];
            float g = grad.data[index];
            if (config.kind == OptimizerKind::AdamW) {
                if (wd != 0.0F) {
                    p -= lr * wd * p;
                }
            } else if (wd != 0.0F) {
                g += wd * p;
            }
            state.m[index] = b1 * state.m[index] + one_minus_b1 * g;
            state.v[index] = b2 * state.v[index] + one_minus_b2 * g * g;
            const float m_hat = state.m[index] * inv_bc1;
            const float v_hat = state.v[index] * inv_bc2;
            parameter->second.data[index] = p - lr * m_hat / (std::sqrt(v_hat) + eps);
        }
    }
    return std::nullopt;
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
    TYSOR_ASSIGN_OR_RETURN(OptimizerKind optimizer_kind, parse_optimizer_kind(*run));
    TYSOR_ASSIGN_OR_RETURN(std::size_t objective_id, resolve_objective_id(*run, *graph));

    const FeTrain* train_config = find_train_config(lowered, run->trainName);
    OptimizerConfig config;
    config.kind = optimizer_kind;
    config.lr = train_learning_rate(*run);
    config.beta1 = extra_scalar_or(train_config, "beta1", 0.9);
    config.beta2 = extra_scalar_or(train_config, "beta2", 0.999);
    config.eps = extra_scalar_or(train_config, "eps", 1e-8);
    config.weight_decay = extra_scalar_or(
        train_config,
        "weight_decay",
        optimizer_kind == OptimizerKind::AdamW ? 0.01 : 0.0
    );

    const std::int64_t iterations = train_iterations(*run);
    if (iterations <= 0) {
        return train_error("Train iterations must be positive");
    }
    if (!std::isfinite(config.lr) || config.lr <= 0.0) {
        return train_error("Train learning rate must be finite and positive");
    }
    if (!std::isfinite(config.beta1) || config.beta1 < 0.0 || config.beta1 >= 1.0 ||
        !std::isfinite(config.beta2) || config.beta2 < 0.0 || config.beta2 >= 1.0) {
        return train_error("Optimizer beta1 and beta2 must be in [0, 1)");
    }
    if (!std::isfinite(config.eps) || config.eps <= 0.0) {
        return train_error("Optimizer eps must be finite and positive");
    }
    if (!std::isfinite(config.weight_decay) || config.weight_decay < 0.0) {
        return train_error("Optimizer weight_decay must be finite and non-negative");
    }

    std::map<std::string, SimpleTensor> parameters;
    std::map<std::string, AdamMoments> moments;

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
            apply_optimizer_step(parameters, backward.param_grads, config, step + 1, moments)
        );
        std::cout << "step=" << (step + 1)
                  << " loss=" << std::fixed << std::setprecision(6) << loss
                  << " params=" << parameters.size() << '\n';
    }
    std::cout << "-----------------------\n";
    return std::nullopt;
}
