#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

thread_local std::string g_last_error;
thread_local std::string g_last_device_report;

void SetError(const std::string& message) { g_last_error = message; }

std::string DescribeMetalDevice(id<MTLDevice> device) {
  if (!device) {
    return "default_device=no";
  }
  std::ostringstream out;
  out << "default_device=yes";
  out << " name=\"" << [[device name] UTF8String] << "\"";
  out << " registry_id=" << [device registryID];
  out << " low_power=" << ([device isLowPower] ? "yes" : "no");
  out << " removable=" << ([device isRemovable] ? "yes" : "no");
  out << " unified_memory=" << ([device hasUnifiedMemory] ? "yes" : "no");
  return out.str();
}

std::string DescribeMetalAvailability(id<MTLDevice> default_device) {
  std::ostringstream out;
  out << DescribeMetalDevice(default_device);
  NSArray<id<MTLDevice>>* devices = MTLCopyAllDevices();
  out << " all_devices=" << (devices ? [devices count] : 0);
  if (devices) {
    for (NSUInteger index = 0; index < [devices count]; ++index) {
      id<MTLDevice> device = [devices objectAtIndex:index];
      out << " [" << index << "]=\"" << [[device name] UTF8String] << "\"";
    }
  }
  return out.str();
}

struct Context {
  id<MTLDevice> device;
  id<MTLCommandQueue> queue;
  id<MTLLibrary> library;
  std::unordered_map<std::string, id<MTLComputePipelineState>> pipelines;
};

struct Buffer {
  id<MTLBuffer> handle;
  std::size_t count;
};

id<MTLComputePipelineState> RequirePipeline(Context* context, const char* kernel_name) {
  auto it = context->pipelines.find(kernel_name);
  if (it != context->pipelines.end()) {
    return it->second;
  }
  NSString* name = [NSString stringWithUTF8String:kernel_name];
  id<MTLFunction> function = [context->library newFunctionWithName:name];
  if (!function) {
    throw std::runtime_error("Metal bridge could not resolve kernel function");
  }
  NSError* error = nil;
  id<MTLComputePipelineState> pipeline =
      [context->device newComputePipelineStateWithFunction:function error:&error];
  if (!pipeline) {
    std::string message = error ? [[error localizedDescription] UTF8String] : "unknown error";
    throw std::runtime_error("Metal bridge could not create compute pipeline: " + message);
  }
  context->pipelines.emplace(kernel_name, pipeline);
  return pipeline;
}

id<MTLBuffer> MakeScalarBuffer(id<MTLDevice> device, uint32_t value) {
  return [device newBufferWithBytes:&value length:sizeof(uint32_t) options:MTLResourceStorageModeShared];
}

id<MTLBuffer> MakeFloatBuffer(id<MTLDevice> device, float value) {
  return [device newBufferWithBytes:&value length:sizeof(float) options:MTLResourceStorageModeShared];
}

uint16_t FloatToHalf(float value) {
  uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  uint32_t sign = (bits >> 16) & 0x8000u;
  int32_t exponent = static_cast<int32_t>((bits >> 23) & 0xffu) - 127 + 15;
  uint32_t mantissa = bits & 0x7fffffu;

  if (exponent <= 0) {
    if (exponent < -10) {
      return static_cast<uint16_t>(sign);
    }
    mantissa |= 0x800000u;
    uint32_t shifted = mantissa >> (14 - exponent);
    if ((mantissa >> (13 - exponent)) & 1u) {
      shifted += 1u;
    }
    return static_cast<uint16_t>(sign | shifted);
  }
  if (exponent >= 31) {
    if (mantissa == 0) {
      return static_cast<uint16_t>(sign | 0x7c00u);
    }
    return static_cast<uint16_t>(sign | 0x7c00u | (mantissa >> 13));
  }

  uint32_t half = sign | (static_cast<uint32_t>(exponent) << 10) | (mantissa >> 13);
  if (mantissa & 0x1000u) {
    half += 1u;
  }
  return static_cast<uint16_t>(half);
}

float HalfToFloat(uint16_t value) {
  uint32_t sign = (static_cast<uint32_t>(value & 0x8000u)) << 16;
  int32_t exponent = static_cast<int32_t>((value >> 10) & 0x1fu);
  uint32_t mantissa = value & 0x03ffu;
  uint32_t bits = 0;

  if (exponent == 0) {
    if (mantissa == 0) {
      bits = sign;
    } else {
      exponent = 1;
      while ((mantissa & 0x0400u) == 0) {
        mantissa <<= 1;
        exponent -= 1;
      }
      mantissa &= 0x03ffu;
      bits = sign | (static_cast<uint32_t>(exponent + 127 - 15) << 23) | (mantissa << 13);
    }
  } else if (exponent == 31) {
    bits = sign | 0x7f800000u | (mantissa << 13);
  } else {
    bits = sign | (static_cast<uint32_t>(exponent + 127 - 15) << 23) | (mantissa << 13);
  }

  float result = 0.0f;
  std::memcpy(&result, &bits, sizeof(result));
  return result;
}

void Dispatch1D(id<MTLComputeCommandEncoder> encoder, id<MTLComputePipelineState> pipeline, uint32_t count) {
  MTLSize threadsPerGrid = MTLSizeMake(count, 1, 1);
  NSUInteger width = pipeline.maxTotalThreadsPerThreadgroup;
  if (width == 0) width = 1;
  MTLSize threadsPerThreadgroup = MTLSizeMake(std::min<NSUInteger>(width, count == 0 ? 1u : count), 1, 1);
  [encoder dispatchThreads:threadsPerGrid threadsPerThreadgroup:threadsPerThreadgroup];
}

void Dispatch2D(id<MTLComputeCommandEncoder> encoder, id<MTLComputePipelineState> pipeline,
                uint32_t width, uint32_t height) {
  MTLSize threadsPerGrid = MTLSizeMake(width, height, 1);
  NSUInteger tw = std::min<NSUInteger>(pipeline.threadExecutionWidth ? pipeline.threadExecutionWidth : 8, width);
  NSUInteger th = std::max<NSUInteger>(1, std::min<NSUInteger>(pipeline.maxTotalThreadsPerThreadgroup / tw, height));
  MTLSize threadsPerThreadgroup = MTLSizeMake(tw == 0 ? 1 : tw, th == 0 ? 1 : th, 1);
  [encoder dispatchThreads:threadsPerGrid threadsPerThreadgroup:threadsPerThreadgroup];
}

template <typename ConfigureFn, typename DispatchFn>
bool WithEncoder(Context* context, const char* kernel_name, ConfigureFn configure, DispatchFn dispatch) {
  @autoreleasepool {
    try {
      if (!context || !context->device || !context->queue || !context->library) {
        throw std::runtime_error("Metal bridge received uninitialized context");
      }
      id<MTLComputePipelineState> pipeline = RequirePipeline(context, kernel_name);
      id<MTLCommandBuffer> command_buffer = [context->queue commandBuffer];
      if (!command_buffer) {
        throw std::runtime_error("Metal bridge could not create command buffer");
      }
      id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
      if (!encoder) {
        throw std::runtime_error("Metal bridge could not create compute encoder");
      }
      [encoder setComputePipelineState:pipeline];
      configure(encoder);
      dispatch(encoder, pipeline);
      [encoder endEncoding];
      [command_buffer commit];
      [command_buffer waitUntilCompleted];
      if ([command_buffer status] == MTLCommandBufferStatusError) {
        NSError* cmd_err = [command_buffer error];
        std::string message = cmd_err ? [[cmd_err localizedDescription] UTF8String]
                                      : "unknown Metal command buffer error";
        throw std::runtime_error("Metal bridge GPU execution failed: " + message);
      }
      return true;
    } catch (const std::exception& err) {
      SetError(err.what());
      return false;
    }
  }
}

bool ValidateGridMul(uint32_t lhs, uint32_t rhs, uint32_t& out) {
  if (rhs != 0 && lhs > std::numeric_limits<uint32_t>::max() / rhs) {
    SetError("Metal bridge 2D grid dimension overflows uint32 range");
    return false;
  }
  out = lhs * rhs;
  return true;
}

}  // namespace

extern "C" {

const char* tysor_metal_last_error(void) { return g_last_error.c_str(); }

const char* tysor_metal_device_report(void) { return g_last_device_report.c_str(); }

bool tysor_metal_probe_device(void) {
  @autoreleasepool {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    g_last_device_report = DescribeMetalAvailability(device);
    if (!device) {
      SetError("Metal bridge could not create a default device; " + g_last_device_report);
      return false;
    }
    SetError("");
    return true;
  }
}

void* tysor_metal_context_new(const char* source) {
  @autoreleasepool {
    try {
      auto context = std::make_unique<Context>();
      context->device = MTLCreateSystemDefaultDevice();
      if (!context->device) {
        throw std::runtime_error(
            "Metal bridge could not create a default device; " + DescribeMetalAvailability(context->device));
      }
      context->queue = [context->device newCommandQueue];
      if (!context->queue) {
        throw std::runtime_error("Metal bridge could not create command queue");
      }
      NSString* metal_source = [NSString stringWithUTF8String:source];
      NSError* error = nil;
      context->library = [context->device newLibraryWithSource:metal_source options:nil error:&error];
      if (!context->library) {
        std::string message = error ? [[error localizedDescription] UTF8String] : "unknown error";
        throw std::runtime_error("Metal bridge failed to compile source: " + message);
      }
      return context.release();
    } catch (const std::exception& err) {
      SetError(err.what());
      return nullptr;
    }
  }
}

void tysor_metal_context_free(void* context) { delete static_cast<Context*>(context); }

void* tysor_metal_buffer_new_with_data(void* context, const float* data, std::size_t count) {
  @autoreleasepool {
    try {
      auto* metal = static_cast<Context*>(context);
      if (!metal || !metal->device) {
        throw std::runtime_error("Metal bridge received null context for upload buffer");
      }
      if (count == 0 || !data) {
        throw std::runtime_error("Metal bridge upload buffer requires non-null data and count > 0");
      }
      if (count > std::numeric_limits<std::size_t>::max() / sizeof(float)) {
        throw std::runtime_error("Metal bridge upload buffer size overflows");
      }
      std::size_t bytes = count * sizeof(float);
      id<MTLBuffer> buffer =
          [metal->device newBufferWithBytes:data length:bytes options:MTLResourceStorageModeShared];
      if (!buffer) {
        throw std::runtime_error("Metal bridge failed to create upload buffer");
      }
      return new Buffer{buffer, count};
    } catch (const std::exception& err) {
      SetError(err.what());
      return nullptr;
    }
  }
}

void* tysor_metal_buffer_new_with_f16_data(void* context, const float* data, std::size_t count) {
  @autoreleasepool {
    try {
      auto* metal = static_cast<Context*>(context);
      if (!metal || !metal->device) {
        throw std::runtime_error("Metal bridge received null context for float16 upload buffer");
      }
      if (count == 0 || !data) {
        throw std::runtime_error("Metal bridge float16 upload requires non-null data and count > 0");
      }
      if (count > std::numeric_limits<std::size_t>::max() / sizeof(uint16_t)) {
        throw std::runtime_error("Metal bridge float16 upload buffer size overflows");
      }
      std::vector<uint16_t> half_data(count);
      for (std::size_t i = 0; i < count; ++i) {
        half_data[i] = FloatToHalf(data[i]);
      }
      id<MTLBuffer> buffer = [metal->device newBufferWithBytes:half_data.data()
                                                        length:count * sizeof(uint16_t)
                                                       options:MTLResourceStorageModeShared];
      if (!buffer) {
        throw std::runtime_error("Metal bridge failed to create float16 upload buffer");
      }
      return new Buffer{buffer, count};
    } catch (const std::exception& err) {
      SetError(err.what());
      return nullptr;
    }
  }
}

void* tysor_metal_buffer_new_zeroed(void* context, std::size_t count) {
  @autoreleasepool {
    try {
      auto* metal = static_cast<Context*>(context);
      if (!metal || !metal->device) {
        throw std::runtime_error("Metal bridge received null context for device buffer");
      }
      if (count == 0 || count > std::numeric_limits<std::size_t>::max() / sizeof(float)) {
        throw std::runtime_error("Metal bridge device buffer count out of range");
      }
      id<MTLBuffer> buffer =
          [metal->device newBufferWithLength:count * sizeof(float) options:MTLResourceStorageModeShared];
      if (!buffer) {
        throw std::runtime_error("Metal bridge failed to allocate device buffer");
      }
      std::memset([buffer contents], 0, count * sizeof(float));
      return new Buffer{buffer, count};
    } catch (const std::exception& err) {
      SetError(err.what());
      return nullptr;
    }
  }
}

void* tysor_metal_buffer_new_f16_zeroed(void* context, std::size_t count) {
  @autoreleasepool {
    try {
      auto* metal = static_cast<Context*>(context);
      if (!metal || !metal->device) {
        throw std::runtime_error("Metal bridge received null context for float16 device buffer");
      }
      if (count == 0 || count > std::numeric_limits<std::size_t>::max() / sizeof(uint16_t)) {
        throw std::runtime_error("Metal bridge float16 device buffer count out of range");
      }
      id<MTLBuffer> buffer =
          [metal->device newBufferWithLength:count * sizeof(uint16_t) options:MTLResourceStorageModeShared];
      if (!buffer) {
        throw std::runtime_error("Metal bridge failed to allocate float16 device buffer");
      }
      std::memset([buffer contents], 0, count * sizeof(uint16_t));
      return new Buffer{buffer, count};
    } catch (const std::exception& err) {
      SetError(err.what());
      return nullptr;
    }
  }
}

void tysor_metal_buffer_free(void* buffer) { delete static_cast<Buffer*>(buffer); }

bool tysor_metal_buffer_read(void* buffer, float* out_data, std::size_t count) {
  try {
    auto* metal_buffer = static_cast<Buffer*>(buffer);
    if (!metal_buffer || !metal_buffer->handle) {
      throw std::runtime_error("Metal bridge read received null buffer");
    }
    if (count > 0 && !out_data) {
      throw std::runtime_error("Metal bridge read received null output pointer");
    }
    if (count > metal_buffer->count) {
      throw std::runtime_error("Metal bridge read exceeds buffer length");
    }
    if (count > 0) {
      std::memcpy(out_data, [metal_buffer->handle contents], count * sizeof(float));
    }
    return true;
  } catch (const std::exception& err) {
    SetError(err.what());
    return false;
  }
}

bool tysor_metal_buffer_read_f16(void* buffer, float* out_data, std::size_t count) {
  try {
    auto* metal_buffer = static_cast<Buffer*>(buffer);
    if (!metal_buffer || !metal_buffer->handle) {
      throw std::runtime_error("Metal bridge read received null float16 buffer");
    }
    if (count > 0 && !out_data) {
      throw std::runtime_error("Metal bridge float16 read received null output pointer");
    }
    if (count > metal_buffer->count) {
      throw std::runtime_error("Metal bridge read exceeds float16 buffer length");
    }
    if (count > 0) {
      auto* half_data = static_cast<const uint16_t*>([metal_buffer->handle contents]);
      for (std::size_t i = 0; i < count; ++i) {
        out_data[i] = HalfToFloat(half_data[i]);
      }
    }
    return true;
  } catch (const std::exception& err) {
    SetError(err.what());
    return false;
  }
}

bool tysor_metal_dispatch_matmul(void* context, const char* kernel_name, void* lhs, void* rhs, void* out,
                                 uint32_t m, uint32_t n, uint32_t k) {
  auto* metal = static_cast<Context*>(context);
  auto* lhs_buffer = static_cast<Buffer*>(lhs);
  auto* rhs_buffer = static_cast<Buffer*>(rhs);
  auto* out_buffer = static_cast<Buffer*>(out);
  return WithEncoder(
      metal, kernel_name,
      [&](id<MTLComputeCommandEncoder> encoder) {
        id<MTLBuffer> m_buf = MakeScalarBuffer(metal->device, m);
        id<MTLBuffer> n_buf = MakeScalarBuffer(metal->device, n);
        id<MTLBuffer> k_buf = MakeScalarBuffer(metal->device, k);
        [encoder setBuffer:lhs_buffer->handle offset:0 atIndex:0];
        [encoder setBuffer:rhs_buffer->handle offset:0 atIndex:1];
        [encoder setBuffer:out_buffer->handle offset:0 atIndex:2];
        [encoder setBuffer:m_buf offset:0 atIndex:3];
        [encoder setBuffer:n_buf offset:0 atIndex:4];
        [encoder setBuffer:k_buf offset:0 atIndex:5];
      },
      [&](id<MTLComputeCommandEncoder> encoder, id<MTLComputePipelineState> pipeline) {
        Dispatch2D(encoder, pipeline, n, m);
      });
}

bool tysor_metal_dispatch_unary(void* context, const char* kernel_name, void* input, void* out, uint32_t count) {
  auto* metal = static_cast<Context*>(context);
  auto* in_buffer = static_cast<Buffer*>(input);
  auto* out_buffer = static_cast<Buffer*>(out);
  return WithEncoder(
      metal, kernel_name,
      [&](id<MTLComputeCommandEncoder> encoder) {
        id<MTLBuffer> count_buf = MakeScalarBuffer(metal->device, count);
        [encoder setBuffer:in_buffer->handle offset:0 atIndex:0];
        [encoder setBuffer:out_buffer->handle offset:0 atIndex:1];
        [encoder setBuffer:count_buf offset:0 atIndex:2];
      },
      [&](id<MTLComputeCommandEncoder> encoder, id<MTLComputePipelineState> pipeline) {
        Dispatch1D(encoder, pipeline, count);
      });
}

bool tysor_metal_dispatch_reduction(void* context, const char* kernel_name, void* input, void* out,
                                    uint32_t rows, uint32_t cols, int32_t axis,
                                    uint32_t output_count) {
  auto* metal = static_cast<Context*>(context);
  auto* in_buffer = static_cast<Buffer*>(input);
  auto* out_buffer = static_cast<Buffer*>(out);
  return WithEncoder(
      metal, kernel_name,
      [&](id<MTLComputeCommandEncoder> encoder) {
        id<MTLBuffer> rows_buf = MakeScalarBuffer(metal->device, rows);
        id<MTLBuffer> cols_buf = MakeScalarBuffer(metal->device, cols);
        id<MTLBuffer> axis_buf = MakeScalarBuffer(metal->device, axis);
        [encoder setBuffer:in_buffer->handle offset:0 atIndex:0];
        [encoder setBuffer:out_buffer->handle offset:0 atIndex:1];
        [encoder setBuffer:rows_buf offset:0 atIndex:2];
        [encoder setBuffer:cols_buf offset:0 atIndex:3];
        [encoder setBuffer:axis_buf offset:0 atIndex:4];
      },
      [&](id<MTLComputeCommandEncoder> encoder, id<MTLComputePipelineState> pipeline) {
        Dispatch1D(encoder, pipeline, output_count);
      });
}

bool tysor_metal_dispatch_binary_tt(void* context, const char* kernel_name, void* lhs, void* rhs, void* out, uint32_t count) {
  auto* metal = static_cast<Context*>(context);
  auto* lhs_buffer = static_cast<Buffer*>(lhs);
  auto* rhs_buffer = static_cast<Buffer*>(rhs);
  auto* out_buffer = static_cast<Buffer*>(out);
  return WithEncoder(
      metal, kernel_name,
      [&](id<MTLComputeCommandEncoder> encoder) {
        id<MTLBuffer> count_buf = MakeScalarBuffer(metal->device, count);
        [encoder setBuffer:lhs_buffer->handle offset:0 atIndex:0];
        [encoder setBuffer:rhs_buffer->handle offset:0 atIndex:1];
        [encoder setBuffer:out_buffer->handle offset:0 atIndex:2];
        [encoder setBuffer:count_buf offset:0 atIndex:3];
      },
      [&](id<MTLComputeCommandEncoder> encoder, id<MTLComputePipelineState> pipeline) {
        Dispatch1D(encoder, pipeline, count);
      });
}

bool tysor_metal_dispatch_binary_ts(void* context, const char* kernel_name, void* input, void* out, uint32_t count) {
  auto* metal = static_cast<Context*>(context);
  auto* in_buffer = static_cast<Buffer*>(input);
  auto* out_buffer = static_cast<Buffer*>(out);
  return WithEncoder(
      metal, kernel_name,
      [&](id<MTLComputeCommandEncoder> encoder) {
        id<MTLBuffer> count_buf = MakeScalarBuffer(metal->device, count);
        [encoder setBuffer:in_buffer->handle offset:0 atIndex:0];
        [encoder setBuffer:out_buffer->handle offset:0 atIndex:1];
        [encoder setBuffer:count_buf offset:0 atIndex:2];
      },
      [&](id<MTLComputeCommandEncoder> encoder, id<MTLComputePipelineState> pipeline) {
        Dispatch1D(encoder, pipeline, count);
      });
}

bool tysor_metal_dispatch_binary_st(void* context, const char* kernel_name, void* input, void* out, uint32_t count) {
  return tysor_metal_dispatch_binary_ts(context, kernel_name, input, out, count);
}

bool tysor_metal_dispatch_binary_ts_scalar(void* context, const char* kernel_name, void* input, void* out, uint32_t count,
                                           float scalar) {
  auto* metal = static_cast<Context*>(context);
  auto* in_buffer = static_cast<Buffer*>(input);
  auto* out_buffer = static_cast<Buffer*>(out);
  return WithEncoder(
      metal, kernel_name,
      [&](id<MTLComputeCommandEncoder> encoder) {
        id<MTLBuffer> count_buf = MakeScalarBuffer(metal->device, count);
        id<MTLBuffer> scalar_buf = MakeFloatBuffer(metal->device, scalar);
        [encoder setBuffer:in_buffer->handle offset:0 atIndex:0];
        [encoder setBuffer:out_buffer->handle offset:0 atIndex:1];
        [encoder setBuffer:count_buf offset:0 atIndex:2];
        [encoder setBuffer:scalar_buf offset:0 atIndex:3];
      },
      [&](id<MTLComputeCommandEncoder> encoder, id<MTLComputePipelineState> pipeline) {
        Dispatch1D(encoder, pipeline, count);
      });
}

bool tysor_metal_dispatch_binary_st_scalar(void* context, const char* kernel_name, void* input, void* out, uint32_t count,
                                           float scalar) {
  return tysor_metal_dispatch_binary_ts_scalar(context, kernel_name, input, out, count, scalar);
}

bool tysor_metal_dispatch_rms_norm(void* context, const char* kernel_name, void* input, void* out,
                                   uint32_t rows, uint32_t width) {
  auto* metal = static_cast<Context*>(context);
  auto* in_buffer = static_cast<Buffer*>(input);
  auto* out_buffer = static_cast<Buffer*>(out);
  return WithEncoder(
      metal, kernel_name,
      [&](id<MTLComputeCommandEncoder> encoder) {
        id<MTLBuffer> rows_buf = MakeScalarBuffer(metal->device, rows);
        id<MTLBuffer> width_buf = MakeScalarBuffer(metal->device, width);
        [encoder setBuffer:in_buffer->handle offset:0 atIndex:0];
        [encoder setBuffer:out_buffer->handle offset:0 atIndex:1];
        [encoder setBuffer:rows_buf offset:0 atIndex:2];
        [encoder setBuffer:width_buf offset:0 atIndex:3];
      },
      [&](id<MTLComputeCommandEncoder> encoder, id<MTLComputePipelineState> pipeline) {
        Dispatch1D(encoder, pipeline, rows);
      });
}

bool tysor_metal_dispatch_softmax(void* context, const char* kernel_name, void* input, void* out,
                                  uint32_t rows, uint32_t width) {
  return tysor_metal_dispatch_rms_norm(context, kernel_name, input, out, rows, width);
}

bool tysor_metal_dispatch_cross_entropy(void* context, const char* kernel_name, void* logits, void* target, void* out,
                                        uint32_t rows, uint32_t width) {
  auto* metal = static_cast<Context*>(context);
  auto* logits_buffer = static_cast<Buffer*>(logits);
  auto* target_buffer = static_cast<Buffer*>(target);
  auto* out_buffer = static_cast<Buffer*>(out);
  return WithEncoder(
      metal, kernel_name,
      [&](id<MTLComputeCommandEncoder> encoder) {
        id<MTLBuffer> rows_buf = MakeScalarBuffer(metal->device, rows);
        id<MTLBuffer> width_buf = MakeScalarBuffer(metal->device, width);
        [encoder setBuffer:logits_buffer->handle offset:0 atIndex:0];
        [encoder setBuffer:target_buffer->handle offset:0 atIndex:1];
        [encoder setBuffer:out_buffer->handle offset:0 atIndex:2];
        [encoder setBuffer:rows_buf offset:0 atIndex:3];
        [encoder setBuffer:width_buf offset:0 atIndex:4];
      },
      [&](id<MTLComputeCommandEncoder> encoder, id<MTLComputePipelineState> pipeline) {
        Dispatch1D(encoder, pipeline, rows);
      });
}

bool tysor_metal_dispatch_linear(void* context, const char* kernel_name, void* input, void* weight, void* bias,
                                 void* out, uint32_t m, uint32_t n, uint32_t k, bool with_bias) {
  auto* metal = static_cast<Context*>(context);
  auto* in_buffer = static_cast<Buffer*>(input);
  auto* weight_buffer = static_cast<Buffer*>(weight);
  auto* bias_buffer = static_cast<Buffer*>(bias);
  auto* out_buffer = static_cast<Buffer*>(out);
  return WithEncoder(
      metal, kernel_name,
      [&](id<MTLComputeCommandEncoder> encoder) {
        id<MTLBuffer> m_buf = MakeScalarBuffer(metal->device, m);
        id<MTLBuffer> n_buf = MakeScalarBuffer(metal->device, n);
        id<MTLBuffer> k_buf = MakeScalarBuffer(metal->device, k);
        [encoder setBuffer:in_buffer->handle offset:0 atIndex:0];
        [encoder setBuffer:weight_buffer->handle offset:0 atIndex:1];
        if (with_bias) {
          [encoder setBuffer:bias_buffer->handle offset:0 atIndex:2];
          [encoder setBuffer:out_buffer->handle offset:0 atIndex:3];
          [encoder setBuffer:m_buf offset:0 atIndex:4];
          [encoder setBuffer:n_buf offset:0 atIndex:5];
          [encoder setBuffer:k_buf offset:0 atIndex:6];
        } else {
          [encoder setBuffer:out_buffer->handle offset:0 atIndex:2];
          [encoder setBuffer:m_buf offset:0 atIndex:3];
          [encoder setBuffer:n_buf offset:0 atIndex:4];
          [encoder setBuffer:k_buf offset:0 atIndex:5];
        }
      },
      [&](id<MTLComputeCommandEncoder> encoder, id<MTLComputePipelineState> pipeline) {
        Dispatch2D(encoder, pipeline, n, m);
      });
}

bool tysor_metal_dispatch_embedding(void* context, const char* kernel_name, void* indices, void* weight, void* out,
                                    uint32_t index_count, uint32_t embedding_dim) {
  auto* metal = static_cast<Context*>(context);
  auto* indices_buffer = static_cast<Buffer*>(indices);
  auto* weight_buffer = static_cast<Buffer*>(weight);
  auto* out_buffer = static_cast<Buffer*>(out);
  return WithEncoder(
      metal, kernel_name,
      [&](id<MTLComputeCommandEncoder> encoder) {
        id<MTLBuffer> count_buf = MakeScalarBuffer(metal->device, index_count);
        id<MTLBuffer> dim_buf = MakeScalarBuffer(metal->device, embedding_dim);
        [encoder setBuffer:indices_buffer->handle offset:0 atIndex:0];
        [encoder setBuffer:weight_buffer->handle offset:0 atIndex:1];
        [encoder setBuffer:out_buffer->handle offset:0 atIndex:2];
        [encoder setBuffer:count_buf offset:0 atIndex:3];
        [encoder setBuffer:dim_buf offset:0 atIndex:4];
      },
      [&](id<MTLComputeCommandEncoder> encoder, id<MTLComputePipelineState> pipeline) {
        Dispatch2D(encoder, pipeline, embedding_dim, index_count);
      });
}

bool tysor_metal_dispatch_repeat_kv(void* context, const char* kernel_name, void* input, void* out,
                                    uint32_t outer, uint32_t out_heads, uint32_t inner, uint32_t repeats) {
  uint32_t grid_height = 0;
  if (!ValidateGridMul(outer, out_heads, grid_height)) {
    return false;
  }
  auto* metal = static_cast<Context*>(context);
  auto* in_buffer = static_cast<Buffer*>(input);
  auto* out_buffer = static_cast<Buffer*>(out);
  return WithEncoder(
      metal, kernel_name,
      [&](id<MTLComputeCommandEncoder> encoder) {
        id<MTLBuffer> outer_buf = MakeScalarBuffer(metal->device, outer);
        id<MTLBuffer> heads_buf = MakeScalarBuffer(metal->device, out_heads);
        id<MTLBuffer> inner_buf = MakeScalarBuffer(metal->device, inner);
        id<MTLBuffer> repeats_buf = MakeScalarBuffer(metal->device, repeats);
        [encoder setBuffer:in_buffer->handle offset:0 atIndex:0];
        [encoder setBuffer:out_buffer->handle offset:0 atIndex:1];
        [encoder setBuffer:outer_buf offset:0 atIndex:2];
        [encoder setBuffer:heads_buf offset:0 atIndex:3];
        [encoder setBuffer:inner_buf offset:0 atIndex:4];
        [encoder setBuffer:repeats_buf offset:0 atIndex:5];
      },
      [&](id<MTLComputeCommandEncoder> encoder, id<MTLComputePipelineState> pipeline) {
        Dispatch2D(encoder, pipeline, inner, grid_height);
      });
}

bool tysor_metal_dispatch_transpose(void* context, const char* kernel_name, void* input, void* out,
                                    uint32_t rows, uint32_t cols) {
  auto* metal = static_cast<Context*>(context);
  auto* in_buffer = static_cast<Buffer*>(input);
  auto* out_buffer = static_cast<Buffer*>(out);
  return WithEncoder(
      metal, kernel_name,
      [&](id<MTLComputeCommandEncoder> encoder) {
        id<MTLBuffer> rows_buf = MakeScalarBuffer(metal->device, rows);
        id<MTLBuffer> cols_buf = MakeScalarBuffer(metal->device, cols);
        [encoder setBuffer:in_buffer->handle offset:0 atIndex:0];
        [encoder setBuffer:out_buffer->handle offset:0 atIndex:1];
        [encoder setBuffer:rows_buf offset:0 atIndex:2];
        [encoder setBuffer:cols_buf offset:0 atIndex:3];
      },
      [&](id<MTLComputeCommandEncoder> encoder, id<MTLComputePipelineState> pipeline) {
        Dispatch2D(encoder, pipeline, cols, rows);
      });
}

bool tysor_metal_dispatch_causal_mask(void* context, const char* kernel_name, void* input, void* out,
                                      uint32_t outer, uint32_t q, uint32_t k) {
  uint32_t grid_height = 0;
  if (!ValidateGridMul(outer, q, grid_height)) {
    return false;
  }
  auto* metal = static_cast<Context*>(context);
  auto* in_buffer = static_cast<Buffer*>(input);
  auto* out_buffer = static_cast<Buffer*>(out);
  return WithEncoder(
      metal, kernel_name,
      [&](id<MTLComputeCommandEncoder> encoder) {
        id<MTLBuffer> outer_buf = MakeScalarBuffer(metal->device, outer);
        id<MTLBuffer> q_buf = MakeScalarBuffer(metal->device, q);
        id<MTLBuffer> k_buf = MakeScalarBuffer(metal->device, k);
        [encoder setBuffer:in_buffer->handle offset:0 atIndex:0];
        [encoder setBuffer:out_buffer->handle offset:0 atIndex:1];
        [encoder setBuffer:outer_buf offset:0 atIndex:2];
        [encoder setBuffer:q_buf offset:0 atIndex:3];
        [encoder setBuffer:k_buf offset:0 atIndex:4];
      },
      [&](id<MTLComputeCommandEncoder> encoder, id<MTLComputePipelineState> pipeline) {
        Dispatch2D(encoder, pipeline, k, grid_height);
      });
}

bool tysor_metal_dispatch_rope(void* context, const char* kernel_name, void* input, void* out,
                               uint32_t outer, uint32_t seq_len, uint32_t half_dim) {
  uint32_t grid_height = 0;
  if (!ValidateGridMul(outer, seq_len, grid_height)) {
    return false;
  }
  auto* metal = static_cast<Context*>(context);
  auto* in_buffer = static_cast<Buffer*>(input);
  auto* out_buffer = static_cast<Buffer*>(out);
  return WithEncoder(
      metal, kernel_name,
      [&](id<MTLComputeCommandEncoder> encoder) {
        id<MTLBuffer> outer_buf = MakeScalarBuffer(metal->device, outer);
        id<MTLBuffer> seq_buf = MakeScalarBuffer(metal->device, seq_len);
        [encoder setBuffer:in_buffer->handle offset:0 atIndex:0];
        [encoder setBuffer:out_buffer->handle offset:0 atIndex:1];
        [encoder setBuffer:outer_buf offset:0 atIndex:2];
        [encoder setBuffer:seq_buf offset:0 atIndex:3];
      },
      [&](id<MTLComputeCommandEncoder> encoder, id<MTLComputePipelineState> pipeline) {
        Dispatch2D(encoder, pipeline, half_dim, grid_height);
      });
}

bool tysor_metal_dispatch_rope_runtime(void* context, const char* kernel_name, void* input, void* out,
                                       uint32_t outer, uint32_t seq_len, uint32_t half_dim, float theta) {
  uint32_t grid_height = 0;
  if (!ValidateGridMul(outer, seq_len, grid_height)) {
    return false;
  }
  auto* metal = static_cast<Context*>(context);
  auto* in_buffer = static_cast<Buffer*>(input);
  auto* out_buffer = static_cast<Buffer*>(out);
  return WithEncoder(
      metal, kernel_name,
      [&](id<MTLComputeCommandEncoder> encoder) {
        id<MTLBuffer> outer_buf = MakeScalarBuffer(metal->device, outer);
        id<MTLBuffer> seq_buf = MakeScalarBuffer(metal->device, seq_len);
        id<MTLBuffer> half_buf = MakeScalarBuffer(metal->device, half_dim);
        id<MTLBuffer> theta_buf = MakeFloatBuffer(metal->device, theta);
        [encoder setBuffer:in_buffer->handle offset:0 atIndex:0];
        [encoder setBuffer:out_buffer->handle offset:0 atIndex:1];
        [encoder setBuffer:outer_buf offset:0 atIndex:2];
        [encoder setBuffer:seq_buf offset:0 atIndex:3];
        [encoder setBuffer:half_buf offset:0 atIndex:4];
        [encoder setBuffer:theta_buf offset:0 atIndex:5];
      },
      [&](id<MTLComputeCommandEncoder> encoder, id<MTLComputePipelineState> pipeline) {
        Dispatch2D(encoder, pipeline, half_dim, grid_height);
      });
}

}  // extern "C"
