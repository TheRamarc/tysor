#pragma once

#include "ops.h"

#include <cstdint>
#include <optional>
#include <string>

struct LinearClosure {
    // Why it exists: To define the input size expected by the linear layer.
    // What it tracks: The innermost dimension of the incoming tensor.
    // What mutates it: Parsed from model architecture definitions.
    std::optional<std::int64_t> in_features;
    // Why it exists: To define the output size produced by the linear layer.
    // What it tracks: The size of the newly projected dimension.
    // What mutates it: Parsed from model architecture definitions.
    std::int64_t out_features = 0;
    // Why it exists: To control whether an additive bias is applied.
    // What it tracks: True if a bias parameter should be added after matmul.
    // What mutates it: Configured by layer properties.
    bool with_bias = true;
    std::string dtype = "float32";
};

struct EmbeddingClosure {
    // Why it exists: To define the vocabulary size for the embedding table.
    // What it tracks: The number of discrete indices this embedding can map.
    // What mutates it: Defined at model instantiation.
    std::int64_t num_embeddings = 0;
    // Why it exists: To specify the size of the continuous vector space.
    // What it tracks: The size of the vector assigned to each index.
    // What mutates it: Defined at model instantiation.
    std::int64_t embedding_dim = 0;
    std::string dtype = "float32";
};

struct ActivationClosure {
    OpId op = OpId::Silu;
    double probability = 0.0;
};
