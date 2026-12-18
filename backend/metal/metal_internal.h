#pragma once

#include "closures.h"
#include "metal_executor.h"
#include "runtime_utils.h"
#include "tensor.h"

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <variant>
#include <vector>

#if defined(__APPLE__)
extern "C" {
const char *tysor_metal_last_error(void);
const char *tysor_metal_device_report(void);
bool tysor_metal_probe_device(void);
void *tysor_metal_context_new(const char *source);
void tysor_metal_context_free(void *context);
void *tysor_metal_buffer_new_with_data(void *context, const float *data,
                                       std::size_t count);
void *tysor_metal_buffer_new_zeroed(void *context, std::size_t count);
void tysor_metal_buffer_free(void *buffer);
bool tysor_metal_buffer_read(void *buffer, float *out_data, std::size_t count);
bool tysor_metal_dispatch_matmul(void *context, const char *kernel_name,
                                 void *lhs, void *rhs, void *out,
                                 std::uint32_t m, std::uint32_t n,
                                 std::uint32_t k);
bool tysor_metal_dispatch_unary(void *context, const char *kernel_name,
                                void *input, void *out, std::uint32_t count);
bool tysor_metal_dispatch_reduction(void *context, const char *kernel_name,
                                    void *input, void *out, std::uint32_t rows,
                                    std::uint32_t cols, std::int32_t axis,
                                    std::uint32_t output_count);
bool tysor_metal_dispatch_binary_tt(void *context, const char *kernel_name,
                                    void *lhs, void *rhs, void *out,
                                    std::uint32_t count);
bool tysor_metal_dispatch_binary_ts_scalar(void *context,
                                           const char *kernel_name, void *input,
                                           void *out, std::uint32_t count,
                                           float scalar);
bool tysor_metal_dispatch_binary_st_scalar(void *context,
                                           const char *kernel_name, void *input,
                                           void *out, std::uint32_t count,
                                           float scalar);
bool tysor_metal_dispatch_transpose(void *context, const char *kernel_name,
                                    void *input, void *out, std::uint32_t rows,
                                    std::uint32_t cols);
bool tysor_metal_dispatch_linear(void *context, const char *kernel_name,
                                 void *input, void *weight, void *bias,
                                 void *out, std::uint32_t m, std::uint32_t n,
                                 std::uint32_t k, bool with_bias);
bool tysor_metal_dispatch_embedding(void *context, const char *kernel_name,
                                    void *indices, void *weight, void *out,
                                    std::uint32_t index_count,
                                    std::uint32_t embedding_dim);
bool tysor_metal_dispatch_softmax(void *context, const char *kernel_name,
                                  void *input, void *out, std::uint32_t rows,
                                  std::uint32_t width);
bool tysor_metal_dispatch_repeat_kv(void *context, const char *kernel_name,
                                    void *input, void *out, std::uint32_t outer,
                                    std::uint32_t out_heads,
                                    std::uint32_t inner, std::uint32_t repeats);
bool tysor_metal_dispatch_causal_mask(void *context, const char *kernel_name,
                                      void *input, void *out,
                                      std::uint32_t outer, std::uint32_t q,
                                      std::uint32_t k);
bool tysor_metal_dispatch_rope_runtime(void *context, const char *kernel_name,
                                       void *input, void *out,
                                       std::uint32_t outer,
                                       std::uint32_t seq_len,
                                       std::uint32_t half_dim, float theta);
bool tysor_metal_dispatch_rms_norm(void *context, const char *kernel_name,
                                   void *input, void *out, std::uint32_t rows,
                                   std::uint32_t width);
bool tysor_metal_dispatch_cross_entropy(void *context, const char *kernel_name,
                                        void *logits, void *target, void *out,
                                        std::uint32_t rows,
                                        std::uint32_t width);
}
#endif

namespace metal_detail {

Diagnostic metal_error(std::string message);

#if defined(__APPLE__)

std::string last_metal_error();

// Custom deleter for bridging C++ unique_ptr with Objective-C ARC buffer
// deallocation.
struct MetalBufferDeleter {
  void operator()(void *buffer) const {
    if (buffer != nullptr) {
      tysor_metal_buffer_free(buffer);
    }
  }
};

using MetalBufferPtr = std::unique_ptr<void, MetalBufferDeleter>;

// Represents an allocated memory buffer on the Metal GPU device.
struct DeviceTensor {
  Tensor tensor;
  MetalBufferPtr buffer;
};

using MetalHostValue =
    std::variant<std::int64_t, double, bool, Tensor, LinearClosure,
                 EmbeddingClosure, ActivationClosure>;

struct HostValue {
  MetalHostValue value;
};

// Represents a value living either on the CPU (HostValue) or GPU (DeviceTensor).
using MetalValue = std::variant<HostValue, DeviceTensor>;

std::variant<DeviceTensor, Diagnostic> upload_tensor(void *context,
                                                     Tensor tensor);

std::variant<DeviceTensor, Diagnostic>
allocate_device_tensor(void *context, std::vector<std::int64_t> shape,
                       std::string dtype);

DeviceTensor *require_device_tensor(std::map<std::size_t, MetalValue> &values,
                                    std::size_t id, const std::string &label);

std::variant<const DeviceTensor *, Diagnostic>
require_device_tensor_checked(std::map<std::size_t, MetalValue> &values,
                              std::size_t id, const std::string &label);

HostValue *require_host_value(std::map<std::size_t, MetalValue> &values,
                              std::size_t id);

std::variant<double, Diagnostic>
require_host_number(std::map<std::size_t, MetalValue> &values, std::size_t id,
                    const std::string &label);

std::variant<std::int64_t, Diagnostic>
require_host_int(std::map<std::size_t, MetalValue> &values, std::size_t id,
                 const std::string &label);

std::variant<bool, Diagnostic>
require_host_bool(std::map<std::size_t, MetalValue> &values, std::size_t id,
                  const std::string &label);

bool is_activation_op(OpId op);

std::variant<ActivationClosure, Diagnostic>
build_activation_closure(const GraphNode &op,
                         std::map<std::size_t, MetalValue> &values);

std::variant<DeviceTensor, Diagnostic>
dispatch_matmul(void *context, const DeviceTensor &lhs,
                const DeviceTensor &rhs);

std::variant<DeviceTensor, Diagnostic>
dispatch_unary(void *context, const DeviceTensor &input,
               const char *kernel_name);

std::variant<DeviceTensor, Diagnostic>
dispatch_tensor_tensor_binary(void *context, const DeviceTensor &lhs,
                              const DeviceTensor &rhs, MirBinaryOp binaryOp);

std::variant<DeviceTensor, Diagnostic>
dispatch_tensor_scalar_binary(void *context, const DeviceTensor &tensor,
                              double scalar, MirBinaryOp binaryOp,
                              bool scalar_first);

std::variant<DeviceTensor, Diagnostic>
dispatch_copy(void *context, const DeviceTensor &input,
              std::vector<std::int64_t> output_shape);

std::variant<DeviceTensor, Diagnostic>
dispatch_transpose(void *context, const DeviceTensor &input);

std::variant<DeviceTensor, Diagnostic>
dispatch_reduction(void *context, const DeviceTensor &input,
                   const std::string &op_name,
                   std::optional<std::int64_t> axis);

std::variant<DeviceTensor, Diagnostic>
dispatch_linear(void *context, const LinearClosure &closure,
                const DeviceTensor &input);

std::variant<DeviceTensor, Diagnostic>
dispatch_embedding(void *context, const EmbeddingClosure &closure,
                   const DeviceTensor &indices);

std::variant<DeviceTensor, Diagnostic>
dispatch_softmax(void *context, const DeviceTensor &input);

std::variant<DeviceTensor, Diagnostic>
dispatch_repeat_kv(void *context, const DeviceTensor &input,
                   std::int64_t repeats);

std::variant<DeviceTensor, Diagnostic>
dispatch_causal_mask(void *context, const DeviceTensor &input);

std::variant<DeviceTensor, Diagnostic>
dispatch_rope(void *context, const DeviceTensor &input, std::int64_t head_dim,
              double theta);

std::variant<DeviceTensor, Diagnostic>
dispatch_rms_norm(void *context, const DeviceTensor &input,
                  std::int64_t hidden_size);

std::variant<DeviceTensor, Diagnostic>
dispatch_cross_entropy(void *context, const DeviceTensor &logits,
                       const DeviceTensor &target);

std::variant<DeviceTensor, Diagnostic>
dispatch_activation(void *context, const ActivationClosure &closure,
                    const DeviceTensor &input);

#endif

} // namespace metal_detail
