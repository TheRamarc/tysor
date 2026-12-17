#pragma once

#include "diagnostic.h"
#include "frontend_ir.h"
#include "runtime_tensor.h"

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <variant>
#include <vector>

/**
 * @brief Supported parameter optimization algorithms.
 */
enum class OptimizerKind {
    Sgd,
    Adam,
    AdamW,
};

/**
 * @brief Hyperparameter configuration for a training optimizer.
 */
struct OptimizerConfig {
    OptimizerKind kind = OptimizerKind::Sgd;
    double lr = 0.01;
    double beta1 = 0.9;
    double beta2 = 0.999;
    double eps = 1e-8;
    double weight_decay = 0.0;
};

/**
 * @brief First and second moment vectors tracked per parameter for Adam/AdamW.
 */
struct AdamMoments {
    std::vector<float> m;
    std::vector<float> v;
};

/**
 * @brief Mutable optimizer state persisted across training iterations.
 */
struct OptimizerState {
    std::map<std::string, AdamMoments> moments;
};

/**
 * @brief Parses an optimizer identifier from an execution run configuration.
 */
std::variant<OptimizerKind, Diagnostic> parse_optimizer_kind(const FeExecutionRun& run);

/**
 * @brief Builds and validates an OptimizerConfig from lowered execution and train metadata.
 */
std::variant<OptimizerConfig, Diagnostic> build_optimizer_config(
    const FeExecutionRun& run,
    const FeTrain* train_config
);

/**
 * @brief Applies a single optimizer parameter update step in-place.
 */
std::optional<Diagnostic> apply_optimizer_step(
    std::map<std::string, SimpleTensor>& parameters,
    const std::map<std::string, SimpleTensor>& gradients,
    const OptimizerConfig& config,
    std::int64_t step_number,
    OptimizerState& state
);
