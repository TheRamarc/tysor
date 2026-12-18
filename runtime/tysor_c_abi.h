#pragma once

#include <cstdint>

extern "C" {

void tysor_rt_init(void);
void tysor_rt_shutdown(void);
[[noreturn]] void tysor_rt_fail(const char* message);

void tysor_rt_retain(const void* handle);
void tysor_rt_release(const void* handle);
void tysor_rt_handle_retain_elem(std::int64_t raw_handle);
void tysor_rt_handle_release_elem(std::int64_t raw_handle);
void* tysor_rt_box_alloc(std::int64_t payload_bytes, void (*dtor)(void*));
void tysor_rt_box_retain_elem(std::int64_t raw_payload);
void tysor_rt_box_release_elem(std::int64_t raw_payload);

void tysor_rt_print_space(void);
void tysor_rt_print_nl(void);
void tysor_rt_print_i64(std::int64_t value);
void tysor_rt_print_f64(double value);
void tysor_rt_print_bool(std::int8_t value);
void tysor_rt_print_str(const void* str_handle);
void tysor_rt_print_cstr(const char* text);
void tysor_rt_print_tensor(const void* tensor_handle);
void tysor_rt_print_none(void);

void tysor_rt_print_result_i64(std::int64_t value);
void tysor_rt_print_result_f64(double value);
void tysor_rt_print_result_bool(std::int8_t value);
void tysor_rt_print_result_str(const void* str_handle);
void tysor_rt_print_result_enum(const char* type_name, const char* variant_name);
void tysor_rt_print_result_tensor(const void* tensor_handle);

void* tysor_rt_str_lit(const char* bytes, std::int64_t len);
std::int64_t tysor_rt_str_len(const void* str_handle);
void* tysor_rt_str_char_at(const void* str_handle, std::int64_t index);
void* tysor_rt_str_substr(const void* str_handle, std::int64_t start, std::int64_t count);
void* tysor_rt_str_concat(const void* lhs, const void* rhs);
std::int8_t tysor_rt_str_eq(const void* lhs, const void* rhs);
std::int32_t tysor_rt_str_cmp(const void* lhs, const void* rhs);
void* tysor_rt_int_to_str(std::int64_t value);

void* tysor_rt_list_new(const std::int64_t* items, std::int64_t count);
void* tysor_rt_list_new_typed(const std::int64_t* items, std::int64_t count,
                              void (*elem_retain)(std::int64_t),
                              void (*elem_release)(std::int64_t));
void* tysor_rt_list_clone(void* list_handle);
std::int64_t tysor_rt_list_len(const void* list_handle);
std::int64_t tysor_rt_list_get(const void* list_handle, std::int64_t index);
void* tysor_rt_list_append(void* list_handle, std::int64_t item, std::int8_t in_place);
void* tysor_rt_list_pop(void* list_handle, std::int8_t in_place);
std::int8_t tysor_rt_list_eq(const void* lhs, const void* rhs);

void* tysor_rt_tensor_from_data(std::int64_t rank, const std::int64_t* dims, const float* data,
                                std::int64_t count, const char* dtype);
void* tysor_rt_tensor_zeros(std::int64_t rank, const std::int64_t* dims, const char* dtype);
void* tysor_rt_tensor_ones(std::int64_t rank, const std::int64_t* dims, const char* dtype);
void* tysor_rt_tensor_randn(std::int64_t rank, const std::int64_t* dims, const char* dtype);
void* tysor_rt_tensor_synthetic(std::int64_t rank, const std::int64_t* dims, const char* dtype);
std::int8_t tysor_rt_tensor_eq(const void* lhs, const void* rhs);

void* tysor_rt_tensor_binary(std::int32_t mir_binary_op, const void* lhs, const void* rhs);
void* tysor_rt_tensor_scalar(std::int32_t mir_binary_op, const void* tensor_handle, double scalar);
void* tysor_rt_scalar_tensor(std::int32_t mir_binary_op, double scalar, const void* tensor_handle);
void* tysor_rt_tensor_unary_op(const char* op_name, const void* input_handle);
void* tysor_rt_tensor_matmul(const void* lhs, const void* rhs);
void* tysor_rt_tensor_matmul_relu(const void* lhs, const void* rhs);
void* tysor_rt_tensor_scale(const void* input_handle, double scale);
void* tysor_rt_tensor_rms_norm(const void* input_handle, std::int64_t hidden_size);
void* tysor_rt_tensor_cross_entropy(const void* logits, const void* target);
void* tysor_rt_tensor_sum(const void* input_handle, std::int8_t has_axis, std::int64_t axis);
void* tysor_rt_tensor_mean(const void* input_handle, std::int8_t has_axis, std::int64_t axis);
void* tysor_rt_tensor_reshape(const void* input_handle, std::int64_t rank, const std::int64_t* dims);
void* tysor_rt_tensor_repeat_kv(const void* input_handle, std::int64_t repeats);
void* tysor_rt_tensor_rope(const void* input_handle, std::int64_t head_dim, double theta);

void* tysor_rt_make_linear(std::int8_t has_in, std::int64_t in_features, std::int64_t out_features,
                           std::int8_t with_bias, const char* dtype);
void* tysor_rt_make_embedding(std::int64_t num_embeddings, std::int64_t embedding_dim, const char* dtype);
void* tysor_rt_make_activation(const char* op_name, double probability);
void* tysor_rt_apply(const void* callee_handle, const void* tensor_handle, const char* out_dtype);

} // extern "C"
