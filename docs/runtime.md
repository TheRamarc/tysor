# `runtime/` — Tensor Storage, Buffer Pooling & Training Loop

`runtime/` manages tensor memory, aligned allocation, shape/closure helpers, and the local training loop. `runtime_tensor.cpp` compiles into `tysor_cpu_forward`; `train_executor.cpp` links into the `tysor` binary (and `cpptysor_train_smoke`).

## Files

| File | Purpose |
| :--- | :--- |
| [runtime_tensor.h](../runtime/runtime_tensor.h), [runtime_tensor.cpp](../runtime/runtime_tensor.cpp) | `AlignedAllocator<T, 64>`, copy-on-write `TensorData`, `RuntimeTensorWorkspace` pool, `SimpleTensor`, `ShapeView`, `checked_num_elements`, parameter/synthetic initializers |
| [runtime_utils.h](../runtime/runtime_utils.h) | Header-only Graph lookup, `--shape` resolution (`resolve_tensor_argument_shape`), constant tensor construction, closure builders |
| [train_executor.h](../runtime/train_executor.h), [train_executor.cpp](../runtime/train_executor.cpp) | `run_train_graph_module` implementing `--train` over host `Graph`s with SGD, Adam, and AdamW |

---

## 1. Tensor Memory Model (`runtime_tensor.h`, `runtime_tensor.cpp`)

- **64-Byte Alignment (`AlignedAllocator<T, 64>`):** Uses aligned C++17 `::operator new(count * sizeof(T), std::align_val_t{64})` and rejects size overflows with `std::bad_array_new_length`. `TensorDataStorage = std::vector<float, AlignedAllocator<float, 64>>`.
- **Deep Copy vs. Copy-on-Write (`TensorData`):**
  - Wraps `std::shared_ptr<TensorDataStorage> storage_`.
  - Ordinary copy construction/assignment performs a deep copy (`std::make_shared<TensorDataStorage>(*other.storage_)`).
  - `TensorData::shared_view(other)` shares `storage_` without copying (used by `apply_reshape` and `apply_flatten_heads`).
  - Any mutating call (`reserve`, `assign`, `clear`, `push_back`, `writable_storage`, non-const `begin`/`end`/`data`/`operator[]`, `insert`) invokes `detach_for_write()`, cloning `*storage_` whenever `storage_.use_count() != 1`.
- **Buffer Workspace Pool (`RuntimeTensorWorkspace`):**
  - `acquire(element_count)` picks the smallest cached buffer in `free_buffers_` whose `capacity() >= element_count`, `clear()`s it, and tracks `reuses_` (otherwise allocates and increments `allocations_`).
  - `release(...)` returns buffers with `capacity() > 0 && data.unique_storage()` back to `free_buffers_`.
  - Tracked via `RuntimeTensorWorkspaceStats` (`allocations`, `reuses`, `releases`, `cached_buffers`, `cached_bytes`).
- **Shape & Overflow Validation:**
  - `checked_num_elements(ShapeView)` verifies every dimension `> 0` and checks multiplication against `SIZE_MAX / sizeof(float)`, returning `std::nullopt` on invalid/overflowing shapes.
  - `numElements(ShapeView)` returns `checked_num_elements(shape).value_or(0)`.
- **Builders & Closures:** `SimpleTensor` holds `{ shape, data, dtype = "float32" }`. Builders include `make_synthetic_tensor` (deterministic `(index % 17 + 1) / 8.0F`), `make_filled_tensor`, `make_randn_tensor`, `make_linear_weight` (`N(0, 1/sqrt(in_features))`), `make_linear_bias`, and `make_embedding_weight` (`N(0, 1/sqrt(embedding_dim))`). Closure structs hold runtime parameters (`LinearClosure`, `EmbeddingClosure`, `ActivationClosure`).

---

## 2. Graph Lookup & Shape Resolution Helpers (`runtime_utils.h`)

- `find_graph` / `require_entry_graph`: locates an entry `Graph` in `layers` then `functions`, or surfaces helpful diagnostics if the entry was skipped into `GraphModule::skipped`.
- `resolve_tensor_argument_shape(value, options, code)`: prefers CLI `--shape` entries (`options.tensor_shapes`), validating rank & known-dim compatibility against `value.tensorType`, then falls back to fully-known static `value.tensorType->shape`.
- `build_tensor_from_plan_constant`: converts `tensor([[...]])` IR `FeListValue` constants into `SimpleTensor`s.
- `build_linear_closure` / `build_embedding_closure`: validates positive dimensions and checked weight element counts before creating closures.

---

## 3. Training Loop (`train_executor.h`, `train_executor.cpp`)

`run_train_graph_module(lowered, module, entry, options)` orchestrates `--train`:

1. **Setup:** Requires `BackendKind::Host`, entry `Graph`, and a matching `FeExecutionRun` in `lowered.executionPlan->runs` (`find_train_run`). Parses `OptimizerKind` (`Sgd`, `Adam`, `AdamW`), `lr` (default `0.01`), `iterations` (default `1`), `objective_id` (from `run.objectiveSymbol` or `plan.outputs.front()`), and optional `FeTrain` properties (`beta1 = 0.9`, `beta2 = 0.999`, `eps = 1e-8`, `weight_decay = 0.01` for `AdamW` / `0.0` otherwise).
2. **Step Loop:** Creates `std::map<std::string, SimpleTensor> parameters` and `std::map<std::string, AdamMoments> moments`, sets `collect_intermediate_values = true` and `persistent_parameters = &parameters`, and repeats for `iterations` steps:
   - `execute_graph(*graph, step_options)` (forward pass)
   - `compute_parameter_gradients(*graph, result, objective_id, &parameters)` (backward pass)
   - `apply_optimizer_step(...)`:
     - **SGD:** optional coupled weight decay `g = grad + wd * p`, `p -= lr * g`.
     - **Adam:** bias-corrected first/second moments `m_hat`, `v_hat` with coupled weight decay `g += wd * p`.
     - **AdamW:** decoupled weight decay `p -= lr * wd * p` followed by bias-corrected Adam step.
   - Prints `step=<n> loss=<sum(objective)> params=<count>`.
