#include "optimizer.h"

#include <cmath>
#include <utility>

namespace {

Diagnostic optimizer_error(std::string message) {
    return Diagnostic::error(DiagnosticCode::RuntimeTrainError, std::move(message));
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

void apply_sgd_update(
    SimpleTensor& parameter,
    const SimpleTensor& grad,
    const OptimizerConfig& config
) {
    const std::size_t count = parameter.data.size();
    const float lr = static_cast<float>(config.lr);
    const float wd = static_cast<float>(config.weight_decay);
    for (std::size_t index = 0; index < count; ++index) {
        const float g = wd != 0.0F
            ? grad.data[index] + wd * parameter.data[index]
            : grad.data[index];
        parameter.data[index] -= lr * g;
    }
}

void apply_adam_update(
    SimpleTensor& parameter,
    const SimpleTensor& grad,
    const OptimizerConfig& config,
    double bias_correction1,
    double bias_correction2,
    AdamMoments& moments
) {
    const std::size_t count = parameter.data.size();
    if (moments.m.size() != count) {
        moments.m.assign(count, 0.0F);
        moments.v.assign(count, 0.0F);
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
        float p = parameter.data[index];
        float g = grad.data[index];
        if (config.kind == OptimizerKind::AdamW) {
            if (wd != 0.0F) {
                p -= lr * wd * p;
            }
        } else if (wd != 0.0F) {
            g += wd * p;
        }
        moments.m[index] = b1 * moments.m[index] + one_minus_b1 * g;
        moments.v[index] = b2 * moments.v[index] + one_minus_b2 * g * g;
        const float m_hat = moments.m[index] * inv_bc1;
        const float v_hat = moments.v[index] * inv_bc2;
        parameter.data[index] = p - lr * m_hat / (std::sqrt(v_hat) + eps);
    }
}

} // namespace

std::variant<OptimizerKind, Diagnostic> parse_optimizer_kind(const FeExecutionRun& run) {
    if (!run.optimizer) {
        return OptimizerKind::Sgd;
    }
    const auto* value = std::get_if<std::string>(&run.optimizer->value);
    if (value == nullptr) {
        return optimizer_error("Train optimizer must be a string");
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
    return optimizer_error("Train executor supports optimizer='sgd', 'adam', or 'adamw'");
}

std::variant<OptimizerConfig, Diagnostic> build_optimizer_config(
    const FeExecutionRun& run,
    const FeTrain* train_config
) {
    TYSOR_ASSIGN_OR_RETURN(OptimizerKind optimizer_kind, parse_optimizer_kind(run));

    OptimizerConfig config;
    config.kind = optimizer_kind;
    config.lr = train_learning_rate(run);
    config.beta1 = extra_scalar_or(train_config, "beta1", 0.9);
    config.beta2 = extra_scalar_or(train_config, "beta2", 0.999);
    config.eps = extra_scalar_or(train_config, "eps", 1e-8);
    config.weight_decay = extra_scalar_or(
        train_config,
        "weight_decay",
        optimizer_kind == OptimizerKind::AdamW ? 0.01 : 0.0
    );

    if (!std::isfinite(config.lr) || config.lr <= 0.0) {
        return optimizer_error("Train learning rate must be finite and positive");
    }
    if (!std::isfinite(config.beta1) || config.beta1 < 0.0 || config.beta1 >= 1.0 ||
        !std::isfinite(config.beta2) || config.beta2 < 0.0 || config.beta2 >= 1.0) {
        return optimizer_error("Optimizer beta1 and beta2 must be in [0, 1)");
    }
    if (!std::isfinite(config.eps) || config.eps <= 0.0) {
        return optimizer_error("Optimizer eps must be finite and positive");
    }
    if (!std::isfinite(config.weight_decay) || config.weight_decay < 0.0) {
        return optimizer_error("Optimizer weight_decay must be finite and non-negative");
    }
    return config;
}

std::optional<Diagnostic> apply_optimizer_step(
    std::map<std::string, SimpleTensor>& parameters,
    const std::map<std::string, SimpleTensor>& gradients,
    const OptimizerConfig& config,
    std::int64_t step_number,
    OptimizerState& state
) {
    if (step_number <= 0) {
        return optimizer_error("Train step number must be positive");
    }
    const double bias_correction1 = 1.0 - std::pow(config.beta1, static_cast<double>(step_number));
    const double bias_correction2 = 1.0 - std::pow(config.beta2, static_cast<double>(step_number));
    if (config.kind != OptimizerKind::Sgd &&
        (bias_correction1 == 0.0 || bias_correction2 == 0.0)) {
        return optimizer_error("Optimizer beta1 and beta2 must be strictly less than 1.0");
    }

    for (const auto& [name, grad] : gradients) {
        auto parameter = parameters.find(name);
        if (parameter == parameters.end()) {
            continue;
        }
        if (parameter->second.shape != grad.shape || parameter->second.data.size() != grad.data.size()) {
            return optimizer_error("Parameter gradient shape mismatch for '" + name + "'");
        }
        if (config.kind == OptimizerKind::Sgd) {
            apply_sgd_update(parameter->second, grad, config);
        } else {
            apply_adam_update(
                parameter->second,
                grad,
                config,
                bias_correction1,
                bias_correction2,
                state.moments[name]
            );
        }
    }
    return std::nullopt;
}
