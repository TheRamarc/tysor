#include "tysor_c_abi.h"

#include "closures.h"
#include "cpu_executor.h"
#include "cpu_forward_internal.h"
#include "cpu_kernels.h"
#include "tensor.h"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace {

enum class RtKind : std::uint32_t {
  Str,
  List,
  Tensor,
  Callable,
};

struct RtHeader {
  std::uint32_t rc = 1;
  RtKind kind = RtKind::Str;
};

struct RtStr {
  RtHeader hdr;
  std::string value;
};

struct RtListStorage {
  std::vector<std::int64_t> elements;
  void (*elem_retain)(std::int64_t) = nullptr;
  void (*elem_release)(std::int64_t) = nullptr;

  RtListStorage() = default;
  RtListStorage(const RtListStorage&) = delete;
  RtListStorage& operator=(const RtListStorage&) = delete;

  ~RtListStorage() {
    if (elem_release != nullptr) {
      for (const std::int64_t elem : elements) {
        elem_release(elem);
      }
    }
  }
};

struct RtList {
  RtHeader hdr;
  std::shared_ptr<RtListStorage> storage;
};

struct RtTensor {
  RtHeader hdr;
  Tensor value;
};

struct RtCallable {
  RtHeader hdr;
  std::variant<LinearClosure, EmbeddingClosure, ActivationClosure> value;
};

struct RtBoxHeader {
  std::uint64_t rc = 1;
  void (*dtor)(void*) = nullptr;
};

struct RtState {
  RuntimeTensorWorkspace workspace;
  void clear() { workspace.clear(); }
};

RtState& rt_state() {
  static RtState state;
  return state;
}

std::shared_ptr<RtListStorage> clone_storage(const RtListStorage& src) {
  auto dst = std::make_shared<RtListStorage>();
  dst->elements = src.elements;
  dst->elem_retain = src.elem_retain;
  dst->elem_release = src.elem_release;
  if (dst->elem_retain != nullptr) {
    for (const std::int64_t elem : dst->elements) {
      dst->elem_retain(elem);
    }
  }
  return dst;
}

void* track_str(std::string s) {
  return new RtStr{{1, RtKind::Str}, std::move(s)};
}

void* track_list(std::shared_ptr<RtListStorage> storage) {
  return new RtList{{1, RtKind::List}, std::move(storage)};
}

void* track_tensor(Tensor tensor) {
  return new RtTensor{{1, RtKind::Tensor}, std::move(tensor)};
}

template <typename T>
void* track_callable(T closure) {
  return new RtCallable{{1, RtKind::Callable}, std::move(closure)};
}

const std::string& as_str(const void* h, const char* label) {
  if (h == nullptr) {
    tysor_rt_fail(label);
  }
  return static_cast<const RtStr*>(h)->value;
}

const Tensor& as_tensor(const void* h, const char* label) {
  if (h == nullptr) {
    tysor_rt_fail(label);
  }
  return static_cast<const RtTensor*>(h)->value;
}

template <typename T>
T unwrap_or_fail(std::variant<T, Diagnostic> res) {
  if (const auto* diag = std::get_if<Diagnostic>(&res)) {
    tysor_rt_fail(diag->toString().c_str());
  }
  return std::get<T>(std::move(res));
}

std::vector<std::int64_t> make_dims(std::int64_t rank, const std::int64_t* dims) {
  if (rank <= 0 || dims == nullptr) {
    return {};
  }
  return std::vector<std::int64_t>(dims, dims + static_cast<std::size_t>(rank));
}

} // namespace

extern "C" {

void tysor_rt_init(void) { rt_state().clear(); }

void tysor_rt_shutdown(void) { rt_state().clear(); }

void tysor_rt_fail(const char* message) {
  std::cerr << (message != nullptr ? message : "Runtime Error") << '\n';
  std::exit(1);
}

void tysor_rt_retain(const void* handle) {
  if (handle == nullptr) {
    return;
  }
  auto* hdr = const_cast<RtHeader*>(static_cast<const RtHeader*>(handle));
  ++hdr->rc;
}

void tysor_rt_release(const void* handle) {
  if (handle == nullptr) {
    return;
  }
  auto* hdr = const_cast<RtHeader*>(static_cast<const RtHeader*>(handle));
  if (--hdr->rc != 0) {
    return;
  }
  switch (hdr->kind) {
  case RtKind::Str:
    delete reinterpret_cast<RtStr*>(hdr);
    break;
  case RtKind::List:
    delete reinterpret_cast<RtList*>(hdr);
    break;
  case RtKind::Tensor: {
    auto* t = reinterpret_cast<RtTensor*>(hdr);
    rt_state().workspace.release(std::move(t->value));
    delete t;
    break;
  }
  case RtKind::Callable:
    delete reinterpret_cast<RtCallable*>(hdr);
    break;
  }
}

void tysor_rt_handle_retain_elem(std::int64_t raw_handle) {
  tysor_rt_retain(reinterpret_cast<const void*>(static_cast<std::uintptr_t>(raw_handle)));
}

void tysor_rt_handle_release_elem(std::int64_t raw_handle) {
  tysor_rt_release(reinterpret_cast<const void*>(static_cast<std::uintptr_t>(raw_handle)));
}

void* tysor_rt_box_alloc(std::int64_t payload_bytes, void (*dtor)(void*)) {
  const std::size_t total =
      sizeof(RtBoxHeader) +
      (payload_bytes > 0 ? static_cast<std::size_t>(payload_bytes) : 0);
  auto* raw = static_cast<unsigned char*>(std::malloc(total));
  if (raw == nullptr) {
    tysor_rt_fail("Out of memory allocating boxed element");
  }
  auto* hdr = reinterpret_cast<RtBoxHeader*>(raw);
  hdr->rc = 1;
  hdr->dtor = dtor;
  return raw + sizeof(RtBoxHeader);
}

void tysor_rt_box_retain_elem(std::int64_t raw_payload) {
  if (raw_payload == 0) {
    return;
  }
  auto* payload = reinterpret_cast<unsigned char*>(
      static_cast<std::uintptr_t>(raw_payload));
  auto* hdr = reinterpret_cast<RtBoxHeader*>(payload - sizeof(RtBoxHeader));
  ++hdr->rc;
}

void tysor_rt_box_release_elem(std::int64_t raw_payload) {
  if (raw_payload == 0) {
    return;
  }
  auto* payload = reinterpret_cast<unsigned char*>(
      static_cast<std::uintptr_t>(raw_payload));
  auto* hdr = reinterpret_cast<RtBoxHeader*>(payload - sizeof(RtBoxHeader));
  if (--hdr->rc != 0) {
    return;
  }
  if (hdr->dtor != nullptr) {
    hdr->dtor(payload);
  }
  std::free(hdr);
}

void tysor_rt_print_space(void) { std::cout << ' '; }

void tysor_rt_print_nl(void) { std::cout << '\n'; }

void tysor_rt_print_i64(std::int64_t value) { std::cout << value; }

void tysor_rt_print_f64(double value) { std::cout << value; }

void tysor_rt_print_bool(std::int8_t value) {
  std::cout << (value != 0 ? "true" : "false");
}

void tysor_rt_print_str(const void* str_handle) {
  std::cout << as_str(str_handle, "Null string handle");
}

void tysor_rt_print_cstr(const char* text) {
  if (text != nullptr) {
    std::cout << text;
  }
}

void tysor_rt_print_tensor(const void* tensor_handle) {
  print_tensor(as_tensor(tensor_handle, "Null tensor handle"));
}

void tysor_rt_print_none(void) { std::cout << "None"; }

void tysor_rt_print_result_i64(std::int64_t value) {
  std::cout << "\n--- Execution Output ---\nvalue=" << value
            << "\n------------------------\n";
}

void tysor_rt_print_result_f64(double value) {
  std::cout << "\n--- Execution Output ---\nvalue=" << value
            << "\n------------------------\n";
}

void tysor_rt_print_result_bool(std::int8_t value) {
  std::cout << "\n--- Execution Output ---\nvalue="
            << (value != 0 ? "true" : "false")
            << "\n------------------------\n";
}

void tysor_rt_print_result_str(const void* str_handle) {
  std::cout << "\n--- Execution Output ---\nvalue="
            << as_str(str_handle, "Null string handle")
            << "\n------------------------\n";
}

void tysor_rt_print_result_enum(const char* type_name,
                                const char* variant_name) {
  std::cout << "\n--- Execution Output ---\nvalue="
            << (type_name != nullptr ? type_name : "") << '.'
            << (variant_name != nullptr ? variant_name : "")
            << "\n------------------------\n";
}

void tysor_rt_print_result_tensor(const void* tensor_handle) {
  print_tensor(as_tensor(tensor_handle, "Null tensor handle"));
}

void* tysor_rt_str_lit(const char* bytes, std::int64_t len) {
  if (bytes == nullptr || len <= 0) {
    return track_str(std::string());
  }
  return track_str(std::string(bytes, static_cast<std::size_t>(len)));
}

std::int64_t tysor_rt_str_len(const void* str_handle) {
  return static_cast<std::int64_t>(as_str(str_handle, "Null string handle").size());
}

void* tysor_rt_str_char_at(const void* str_handle, std::int64_t index) {
  const auto& s = as_str(str_handle, "Null string handle");
  if (index < 0 || static_cast<std::size_t>(index) >= s.size()) {
    tysor_rt_fail("char_at() index out of bounds");
  }
  return track_str(std::string(1, s[static_cast<std::size_t>(index)]));
}

void* tysor_rt_str_substr(const void* str_handle, std::int64_t start,
                          std::int64_t count) {
  const auto& s = as_str(str_handle, "Null string handle");
  if (start < 0 || count < 0 || static_cast<std::size_t>(start) > s.size()) {
    tysor_rt_fail("substr() range out of bounds");
  }
  return track_str(
      s.substr(static_cast<std::size_t>(start), static_cast<std::size_t>(count)));
}

void* tysor_rt_str_concat(const void* lhs, const void* rhs) {
  return track_str(as_str(lhs, "Null string handle") +
                   as_str(rhs, "Null string handle"));
}

std::int8_t tysor_rt_str_eq(const void* lhs, const void* rhs) {
  return as_str(lhs, "Null string handle") == as_str(rhs, "Null string handle")
             ? 1
             : 0;
}

std::int32_t tysor_rt_str_cmp(const void* lhs, const void* rhs) {
  const auto& l = as_str(lhs, "Null string handle");
  const auto& r = as_str(rhs, "Null string handle");
  if (l < r) {
    return -1;
  }
  if (l > r) {
    return 1;
  }
  return 0;
}

void* tysor_rt_int_to_str(std::int64_t value) {
  return track_str(std::to_string(value));
}

void* tysor_rt_list_new(const std::int64_t* items, std::int64_t count) {
  return tysor_rt_list_new_typed(items, count, nullptr, nullptr);
}

void* tysor_rt_list_new_typed(const std::int64_t* items, std::int64_t count,
                              void (*elem_retain)(std::int64_t),
                              void (*elem_release)(std::int64_t)) {
  auto storage = std::make_shared<RtListStorage>();
  storage->elem_retain = elem_retain;
  storage->elem_release = elem_release;
  if (count > 0 && items != nullptr) {
    storage->elements.assign(items, items + static_cast<std::size_t>(count));
  }
  return track_list(std::move(storage));
}

void* tysor_rt_list_clone(void* list_handle) {
  if (list_handle == nullptr) {
    tysor_rt_fail("Null list handle");
  }
  auto* lst = static_cast<RtList*>(list_handle);
  return track_list(lst->storage);
}

std::int64_t tysor_rt_list_len(const void* list_handle) {
  if (list_handle == nullptr) {
    tysor_rt_fail("Null list handle");
  }
  const auto* lst = static_cast<const RtList*>(list_handle);
  return lst->storage
             ? static_cast<std::int64_t>(lst->storage->elements.size())
             : 0;
}

std::int64_t tysor_rt_list_get(const void* list_handle, std::int64_t index) {
  if (list_handle == nullptr) {
    tysor_rt_fail("Null list handle");
  }
  const auto* lst = static_cast<const RtList*>(list_handle);
  if (!lst->storage || index < 0 ||
      static_cast<std::size_t>(index) >= lst->storage->elements.size()) {
    tysor_rt_fail("list_get() index out of bounds");
  }
  return lst->storage->elements[static_cast<std::size_t>(index)];
}

void* tysor_rt_list_append(void* list_handle, std::int64_t item,
                           std::int8_t in_place) {
  if (list_handle == nullptr) {
    tysor_rt_fail("Null list handle");
  }
  auto* lst = static_cast<RtList*>(list_handle);
  if (in_place != 0) {
    if (lst->hdr.rc > 1) {
      auto storage = lst->storage ? clone_storage(*lst->storage)
                                  : std::make_shared<RtListStorage>();
      storage->elements.push_back(item);
      --lst->hdr.rc;
      return track_list(std::move(storage));
    }
    if (!lst->storage) {
      lst->storage = std::make_shared<RtListStorage>();
    } else if (lst->storage.use_count() > 1) {
      lst->storage = clone_storage(*lst->storage);
    }
    lst->storage->elements.push_back(item);
    return lst;
  }
  auto storage = lst->storage ? clone_storage(*lst->storage)
                              : std::make_shared<RtListStorage>();
  storage->elements.push_back(item);
  return track_list(std::move(storage));
}

void* tysor_rt_list_pop(void* list_handle, std::int8_t in_place) {
  if (list_handle == nullptr) {
    tysor_rt_fail("Null list handle");
  }
  auto* lst = static_cast<RtList*>(list_handle);
  if (!lst->storage || lst->storage->elements.empty()) {
    tysor_rt_fail("list_pop() expects a non-empty list");
  }
  auto pop_and_release = [](RtListStorage& st) {
    if (st.elem_release != nullptr) {
      st.elem_release(st.elements.back());
    }
    st.elements.pop_back();
  };
  if (in_place != 0) {
    if (lst->hdr.rc > 1) {
      auto storage = clone_storage(*lst->storage);
      pop_and_release(*storage);
      --lst->hdr.rc;
      return track_list(std::move(storage));
    }
    if (lst->storage.use_count() > 1) {
      lst->storage = clone_storage(*lst->storage);
    }
    pop_and_release(*lst->storage);
    return lst;
  }
  auto storage = clone_storage(*lst->storage);
  pop_and_release(*storage);
  return track_list(std::move(storage));
}

std::int8_t tysor_rt_list_eq(const void* lhs, const void* rhs) {
  if (lhs == rhs) {
    return 1;
  }
  const auto* ll = static_cast<const RtList*>(lhs);
  const auto* rl = static_cast<const RtList*>(rhs);
  if (!ll || !rl || !ll->storage || !rl->storage) {
    return 0;
  }
  return ll->storage->elements == rl->storage->elements ? 1 : 0;
}

void* tysor_rt_tensor_from_data(std::int64_t rank, const std::int64_t* dims,
                                const float* data, std::int64_t count,
                                const char* dtype) {
  auto shape = make_dims(rank, dims);
  TensorData td = rt_state().workspace.acquire(static_cast<std::size_t>(count));
  auto& storage = td.writable_storage();
  if (count > 0 && data != nullptr) {
    storage.assign(data, data + static_cast<std::size_t>(count));
  }
  return track_tensor(Tensor{
      std::move(shape), std::move(td), dtype != nullptr ? dtype : "float32"});
}

void* tysor_rt_tensor_zeros(std::int64_t rank, const std::int64_t* dims,
                            const char* dtype) {
  return track_tensor(make_filled_tensor(
      make_dims(rank, dims), 0.0F, dtype != nullptr ? dtype : "float32",
      &rt_state().workspace));
}

void* tysor_rt_tensor_ones(std::int64_t rank, const std::int64_t* dims,
                           const char* dtype) {
  return track_tensor(make_filled_tensor(
      make_dims(rank, dims), 1.0F, dtype != nullptr ? dtype : "float32",
      &rt_state().workspace));
}

void* tysor_rt_tensor_randn(std::int64_t rank, const std::int64_t* dims,
                            const char* dtype) {
  return track_tensor(make_randn_tensor(
      make_dims(rank, dims), dtype != nullptr ? dtype : "float32",
      &rt_state().workspace));
}

void* tysor_rt_tensor_synthetic(std::int64_t rank, const std::int64_t* dims,
                                const char* dtype) {
  return track_tensor(make_synthetic_tensor(
      make_dims(rank, dims), dtype != nullptr ? dtype : "float32",
      &rt_state().workspace));
}

std::int8_t tysor_rt_tensor_eq(const void* lhs, const void* rhs) {
  const auto& lt = as_tensor(lhs, "Null tensor handle");
  const auto& rt = as_tensor(rhs, "Null tensor handle");
  if (lt.shape != rt.shape || lt.dtype != rt.dtype ||
      lt.data.size() != rt.data.size()) {
    return 0;
  }
  for (std::size_t i = 0; i < lt.data.size(); ++i) {
    if (std::abs(lt.data[i] - rt.data[i]) >= 1e-12) {
      return 0;
    }
  }
  return 1;
}

void* tysor_rt_tensor_binary(std::int32_t mir_binary_op, const void* lhs,
                             const void* rhs) {
  return track_tensor(unwrap_or_fail(elementwise_binary(
      static_cast<MirBinaryOp>(mir_binary_op), as_tensor(lhs, "Null lhs tensor"),
      as_tensor(rhs, "Null rhs tensor"), &rt_state().workspace)));
}

void* tysor_rt_tensor_scalar(std::int32_t mir_binary_op,
                             const void* tensor_handle, double scalar) {
  return track_tensor(unwrap_or_fail(tensor_scalar_binary(
      static_cast<MirBinaryOp>(mir_binary_op),
      as_tensor(tensor_handle, "Null tensor"), scalar, &rt_state().workspace)));
}

void* tysor_rt_scalar_tensor(std::int32_t mir_binary_op, double scalar,
                             const void* tensor_handle) {
  return track_tensor(unwrap_or_fail(scalar_tensor_binary(
      static_cast<MirBinaryOp>(mir_binary_op), scalar,
      as_tensor(tensor_handle, "Null tensor"), &rt_state().workspace)));
}

void* tysor_rt_tensor_unary_op(const char* op_name, const void* input_handle) {
  const auto& t = as_tensor(input_handle, "Null tensor");
  const std::string op = op_name != nullptr ? op_name : "";
  if (op == "relu") {
    return track_tensor(apply_relu(t, &rt_state().workspace));
  }
  if (op == "silu") {
    return track_tensor(apply_silu(t, &rt_state().workspace));
  }
  if (op == "gelu") {
    return track_tensor(apply_gelu(t, &rt_state().workspace));
  }
  if (op == "tanh") {
    return track_tensor(apply_tanh(t, &rt_state().workspace));
  }
  if (op == "sigmoid") {
    return track_tensor(apply_sigmoid(t, &rt_state().workspace));
  }
  if (op == "softmax") {
    return track_tensor(
        unwrap_or_fail(apply_softmax(t, &rt_state().workspace)));
  }
  if (op == "transpose") {
    return track_tensor(
        unwrap_or_fail(transpose_2d(t, &rt_state().workspace)));
  }
  if (op == "sqrt") {
    return track_tensor(apply_sqrt(t, &rt_state().workspace));
  }
  if (op == "rsqrt") {
    return track_tensor(apply_rsqrt(t, &rt_state().workspace));
  }
  if (op == "flatten_heads") {
    return track_tensor(
        unwrap_or_fail(apply_flatten_heads(t, &rt_state().workspace)));
  }
  if (op == "causal_mask") {
    return track_tensor(
        unwrap_or_fail(apply_causal_mask(t, &rt_state().workspace)));
  }
  tysor_rt_fail(("Unsupported tensor op: " + op).c_str());
}

void* tysor_rt_tensor_matmul(const void* lhs, const void* rhs) {
  return track_tensor(unwrap_or_fail(matmul(as_tensor(lhs, "Null lhs"),
                                            as_tensor(rhs, "Null rhs"),
                                            &rt_state().workspace)));
}

void* tysor_rt_tensor_matmul_relu(const void* lhs, const void* rhs) {
  return track_tensor(unwrap_or_fail(matmul_relu(as_tensor(lhs, "Null lhs"),
                                                 as_tensor(rhs, "Null rhs"),
                                                 &rt_state().workspace)));
}

void* tysor_rt_tensor_scale(const void* input_handle, double scale) {
  return track_tensor(unwrap_or_fail(
      tensor_scalar_binary(MirBinaryOp::Mul, as_tensor(input_handle, "Null t"),
                           scale, &rt_state().workspace)));
}

void* tysor_rt_tensor_rms_norm(const void* input_handle,
                               std::int64_t hidden_size) {
  return track_tensor(unwrap_or_fail(apply_rms_norm(
      as_tensor(input_handle, "Null tensor"), hidden_size,
      &rt_state().workspace)));
}

void* tysor_rt_tensor_cross_entropy(const void* logits, const void* target) {
  return track_tensor(unwrap_or_fail(apply_cross_entropy(
      as_tensor(logits, "Null logits"), as_tensor(target, "Null target"),
      &rt_state().workspace)));
}

void* tysor_rt_tensor_sum(const void* input_handle, std::int8_t has_axis,
                          std::int64_t axis) {
  const auto& t = as_tensor(input_handle, "Null tensor");
  if (has_axis != 0) {
    return track_tensor(
        unwrap_or_fail(apply_sum_axis(t, axis, &rt_state().workspace)));
  }
  return track_tensor(apply_sum(t, &rt_state().workspace));
}

void* tysor_rt_tensor_mean(const void* input_handle, std::int8_t has_axis,
                           std::int64_t axis) {
  const auto& t = as_tensor(input_handle, "Null tensor");
  if (has_axis != 0) {
    return track_tensor(
        unwrap_or_fail(apply_mean_axis(t, axis, &rt_state().workspace)));
  }
  return track_tensor(apply_mean(t, &rt_state().workspace));
}

void* tysor_rt_tensor_reshape(const void* input_handle, std::int64_t rank,
                              const std::int64_t* dims) {
  return track_tensor(unwrap_or_fail(apply_reshape(
      as_tensor(input_handle, "Null tensor"), make_dims(rank, dims),
      &rt_state().workspace)));
}

void* tysor_rt_tensor_repeat_kv(const void* input_handle,
                                std::int64_t repeats) {
  return track_tensor(unwrap_or_fail(apply_repeat_kv(
      as_tensor(input_handle, "Null tensor"), repeats, &rt_state().workspace)));
}

void* tysor_rt_tensor_rope(const void* input_handle, std::int64_t head_dim,
                           double theta) {
  return track_tensor(unwrap_or_fail(apply_rope(
      as_tensor(input_handle, "Null tensor"), head_dim, theta,
      &rt_state().workspace)));
}

void* tysor_rt_make_linear(std::int8_t has_in, std::int64_t in_features,
                           std::int64_t out_features, std::int8_t with_bias,
                           const char* dtype) {
  LinearClosure closure;
  if (has_in != 0) {
    closure.in_features = in_features;
  }
  closure.out_features = out_features;
  closure.with_bias = (with_bias != 0);
  closure.dtype = dtype != nullptr ? dtype : "float32";
  return track_callable(std::move(closure));
}

void* tysor_rt_make_embedding(std::int64_t num_embeddings,
                              std::int64_t embedding_dim, const char* dtype) {
  EmbeddingClosure closure;
  closure.num_embeddings = num_embeddings;
  closure.embedding_dim = embedding_dim;
  closure.dtype = dtype != nullptr ? dtype : "float32";
  return track_callable(std::move(closure));
}

void* tysor_rt_make_activation(const char* op_name, double probability) {
  ActivationClosure closure;
  const auto op_id = lookupOpId(op_name != nullptr ? op_name : "");
  if (!op_id) {
    tysor_rt_fail("Unknown activation closure");
  }
  closure.op = *op_id;
  closure.probability = probability;
  return track_callable(std::move(closure));
}

void* tysor_rt_apply(const void* callee_handle, const void* tensor_handle,
                     const char* out_dtype) {
  if (callee_handle == nullptr) {
    tysor_rt_fail("Null callable handle");
  }
  const auto* callee = static_cast<const RtCallable*>(callee_handle);
  const auto& tensor = as_tensor(tensor_handle, "Null tensor handle");
  if (const auto* linear = std::get_if<LinearClosure>(&callee->value)) {
    return track_tensor(unwrap_or_fail(
        apply_linear(*linear, tensor, &rt_state().workspace)));
  }
  if (const auto* emb = std::get_if<EmbeddingClosure>(&callee->value)) {
    if (emb->num_embeddings <= 0 || emb->embedding_dim <= 0) {
      tysor_rt_fail("Embedding dimensions must be positive");
    }
    const std::string dtype =
        (out_dtype != nullptr && out_dtype[0] != '\0') ? out_dtype : emb->dtype;
    Tensor weight = make_embedding_weight(
        emb->num_embeddings, emb->embedding_dim, dtype, &rt_state().workspace);
    auto res = apply_embedding_with_parameters(
        tensor, weight, emb->num_embeddings, emb->embedding_dim,
        &rt_state().workspace);
    rt_state().workspace.release(std::move(weight));
    return track_tensor(unwrap_or_fail(std::move(res)));
  }
  if (const auto* act = std::get_if<ActivationClosure>(&callee->value)) {
    switch (act->op) {
    case OpId::Silu:
      return track_tensor(apply_silu(tensor, &rt_state().workspace));
    case OpId::Gelu:
      return track_tensor(apply_gelu(tensor, &rt_state().workspace));
    case OpId::Tanh:
      return track_tensor(apply_tanh(tensor, &rt_state().workspace));
    case OpId::Sigmoid:
      return track_tensor(apply_sigmoid(tensor, &rt_state().workspace));
    case OpId::Softmax:
      return track_tensor(
          unwrap_or_fail(apply_softmax(tensor, &rt_state().workspace)));
    case OpId::Dropout:
      return track_tensor(unwrap_or_fail(
          apply_dropout(tensor, act->probability, &rt_state().workspace)));
    default:
      break;
    }
  }
  tysor_rt_fail("Unsupported callable in native apply");
}

} // extern "C"
