#pragma once

#include "diagnostic.h"
#include "mir.h"

#include <cstdint>
#include <map>
#include <string>
#include <variant>
#include <vector>

std::variant<std::string, Diagnostic> generate_llvm_ir(
    const LoweredModule& module,
    const std::string& entry_function,
    const std::map<std::string, std::vector<std::int64_t>>& tensor_shapes = {});

std::optional<Diagnostic> compile_llvm_executable(
    const LoweredModule& module,
    const std::string& entry_function,
    const std::map<std::string, std::vector<std::int64_t>>& tensor_shapes,
    const std::string& output_binary_path);

std::variant<int, Diagnostic> execute_llvm_module(
    const LoweredModule& module,
    const std::string& entry_function,
    const std::map<std::string, std::vector<std::int64_t>>& tensor_shapes);
