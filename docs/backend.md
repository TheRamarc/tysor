# `backend/` — CPU Execution, Autodiff & Metal GPU

`backend/` splits execution cleanly into two subdirectories:
- `backend/cpu/` — scheduled `Graph` forward execution (`tysor_cpu_forward`), `FrontendInterpreter` host evaluator, CPU kernels, and reverse-mode autodiff (`tysor_cpu_backward`).
- `backend/metal/` — Apple Metal GPU graph executor, host dispatch bounds checking, and embedded MSL compute shaders (`tysor_metal`).

## Files

| Directory | Files | Purpose |
| :--- | :--- | :--- |
| `backend/cpu/` | [cpu_executor.h](../backend/cpu/cpu_executor.h), [cpu_forward_internal.h](../backend/cpu/cpu_forward_internal.h), [cpu_forward.cpp](../backend/cpu/cpu_forward.cpp), [cpu_forward_ops.cpp](../backend/cpu/cpu_forward_ops.cpp) | `GraphExecutionResult`, `GraphRuntimeValue`, `RuntimeValueStore`, scheduled forward pass & liveness buffer recycling |
| `backend/cpu/` | [cpu_frontend_eval.cpp](../backend/cpu/cpu_frontend_eval.cpp) | `FrontendInterpreter` executing `LoweredModule` directly for control flow, structs, enums, lists, strings |
| `backend/cpu/` | [cpu_kernels.h](../backend/cpu/cpu_kernels.h), [cpu_kernels.cpp](../backend/cpu/cpu_kernels.cpp) | Bounds-checked CPU float32 kernels (`matmul`, `linear`, `embedding`, `softmax`, `rms_norm`, `rope`, `cross_entropy`, etc.) |
| `backend/cpu/` | [cpu_backward_internal.h](../backend/cpu/cpu_backward_internal.h), [cpu_backward.cpp](../backend/cpu/cpu_backward.cpp), [cpu_backward_ops.cpp](../backend/cpu/cpu_backward_ops.cpp) | Reverse-mode autodiff (`compute_parameter_gradients`, `run_backward_graph_module`) |
| `backend/metal/` | [metal_executor.h](../backend/metal/metal_executor.h), [metal_internal.h](../backend/metal/metal_internal.h), [metal_executor.cpp](../backend/metal/metal_executor.cpp), [metal_dispatch.cpp](../backend/metal/metal_dispatch.cpp), [metal_shaders.h](../backend/metal/metal_shaders.h) | Metal preflight & step loop, `DeviceTensor`/`MetalBufferPtr`, `uint32_t` & embedding bounds checks, embedded MSL kernels |

---

## 1. CPU Scheduled Graph Forward (`cpu_forward.cpp`, `cpu_forward_ops.cpp`)

`execute_graph` / `execute_graph_module` executes a scheduled `BackendKind::Host` `Graph`:

1. **Optimization & Workspace:** When `options.collect_intermediate_values == false` (standard `--run` without `--backward`/`--train`), runs `optimizeGraph` / `optimizeGraphModule` (`MatmulRelu` fusion) and uses either `options.tensor_workspace` or a local `RuntimeTensorWorkspace`.
2. **Dense `RuntimeValueStore`:** Stores per-ID `RuntimeValue`s in a flat `std::vector<std::optional<RuntimeValue>>`. Tracks active call names in `std::set<std::string>` to reject recursive graph calls.
3. **Liveness-Based Recycling:** `compute_runtime_use_counts(plan)` counts input references and `MaterializeOutput` uses. As each `ExecuteOp` finishes when `!collect_intermediate_values`, `release_consumed_inputs` decrements input use counts and hands unique `SimpleTensor` buffers back to `workspace.release(...)`.
4. **Step Execution:**
   - `AllocateHostValue`: synthesizes input tensor parameters (`resolve_tensor_argument_shape` + `make_synthetic_tensor`) and reuses/initializes `isModelParameter` weights & biases (`linear_*.weight`/`bias`, `embedding_*.weight`), skipping dead model params (`use_counts == 0`).
   - `ExecuteOp`: resolves user-defined callable `Graph`s in `*module` recursively, or dispatches `Constant`, `Binary` (`execute_binary`), `PrimitiveCall` (`Matmul`, `MatmulRelu`, `Relu`, `Scale`, `Print`), `LibraryCall`, `LibraryCtor`, and `Apply`.
   - `MaterializeOutput`: moves/copies output values into `outputs`.

---

## 2. CPU Frontend Interpreter (`cpu_frontend_eval.cpp`)

`execute_frontend_module(lowered, entry, options)` runs `FrontendInterpreter` directly on `LoweredModule` (used automatically on `--backend host` when `GraphBuilder` skipped an entry due to control flow or data structures):

- **Lexical Scoping & Call Protection:** Maintains a stack of variable maps (`scopes_`), handles `ControlFlowSignal { None, Break, Return }` across `FeIfStmt` and `FeLoopStmt` (both `isRange` and `while` condition loops), and rejects recursion via `active_calls_`.
- **Copy-on-Write Structs & Lists:** `RuntimeStruct` (`set_struct_field_cow` along `field_path`) and `RuntimeList` (`OpId::ListAppend`, `OpId::ListPop`) clone shared `std::shared_ptr` storage when `use_count() > 1`.
- **Builtins & Tensor Delegation:** Directly handles `tensor(...)`, `len`, `char_at`, `substr`, `int_to_str`, `list_get`, `list_append`, `list_pop`, plus `eval_binary` (`Not`, short-circuit `And`/`Or`, `Eq`/`NotEq`, strings, `int64_t`, `double`, tensors). Standard tensor ops (`PrimitiveCall`, `LibraryCtor`, `LibraryCall`, `Apply`) pack evaluated inputs into a `RuntimeValueStore` and delegate to `cpu_forward_ops.cpp` & `cpu_kernels.cpp` using the shared `RuntimeTensorWorkspace`.

---

## 3. CPU Kernels & Reverse-Mode Autodiff (`cpu_kernels.cpp`, `cpu_backward*.cpp`)

- **`cpu_kernels.cpp`:** Validates tensor shapes and element lengths via `checked_tensor_elements` / `checked_num_elements`, checks `std::isfinite` and range `[0, num_embeddings)` on embedding indices, rejects `<= 0` dimensions (`rms_norm`, `rope`, `linear`, `embedding`), and shares storage via `TensorData::shared_view` for `apply_reshape` and `apply_flatten_heads`.
- **Autodiff (`cpu_backward.cpp`, `cpu_backward_ops.cpp`):**
  - `compute_parameter_gradients` seeds `gradients[objective_id] = ones_like(*objective)` and walks `plan.nodes` in reverse order (`rbegin()` to `rend()`).
  - Accumulates gradients into `value_grads` and `param_grads` (handling trailing-vector broadcast reduction for `Add`/`Sub`/`Mul` and `Linear` bias, `Matmul`/`MatmulRelu`, `Embedding`, `RMSNorm`, `RoPE`, `RepeatKv`, `CausalMask`, `CrossEntropy`, activations, `Sum`/`Mean`, `Sqrt`/`Rsqrt`, `Transpose`, `Reshape`/`FlattenHeads`).
  - `run_backward_graph_module` runs a host forward pass with intermediate capture, computes gradients, and prints `<name>_grad` for tensor parameters.

---

## 4. Metal GPU Backend (`backend/metal/`)

`execute_metal_graph_module` executes scheduled `BackendKind::Metal` graphs on macOS (`probe_native_metal_device` exposes `--metal-device`):

1. **Preflight Validation (`is_supported_metal_op`):** Before creating a Metal context, verifies every node in `plan.nodes` is supported on Metal (`Constant`, `Binary`, `Matmul`/`Relu`/`Scale`, `Linear`/`Embedding`/activations `Apply`, and Metal `LibraryCall`s).
2. **Context & Buffer Lifetime:** Wraps `tysor_metal_context_new(metal_source())` and `tysor_metal_buffer_free` (`MetalBufferDeleter` / `MetalBufferPtr`). Device-resident tensors live in `DeviceTensor { SimpleTensor tensor; MetalBufferPtr buffer; }`; host scalars, strings/closures, and downloaded tensors live in `HostValue`.
3. **Dispatch & Bounds Safety (`metal_dispatch.cpp`):**
   - `to_metal_u32` and `checked_metal_count` verify positive `int64_t` dimensions and element counts fit within `uint32_t` before calling the C-ABI `tysor_metal_dispatch_*` bridge (`metal_internal.h`, implemented in Objective-C++ `metal_bridge.mm`).
   - `dispatch_embedding` reads back the `indices` Metal buffer via `tysor_metal_buffer_read` and checks every index is finite and in `[0, num_embeddings)` before dispatching the GPU `embedding` kernel.
4. **MSL Compute Shaders (`metal_shaders.h`):** Embedded Metal Shading Language source compiled by `tysor_metal_context_new`, defining `matmul`, `linear`, `linear_no_bias`, `embedding`, activations (`relu`, `silu`, `gelu`, `tanh_op`, `sigmoid`), `softmax`, `rms_norm`, `cross_entropy`, `sqrt_op`, `rsqrt_op`, `copy_op`, `transpose_2d`, `repeat_kv`, `causal_mask`, `rope`, `sum_reduce`, `mean_reduce`, and elementwise binary kernels (`add`/`sub`/`mul`/`div`/`floordiv` for `_tt`, `_ts`, `_st`).
