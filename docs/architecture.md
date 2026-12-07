# cpptysor Architecture

`cpptysor` is a C++17 compiler and runtime for the **Tysor** (`.ty`) language. It separates compilation cleanly into a frontend (`lexer → parser → semantic analyzer → frontend IR`), a tensor graph planner (`graph IR → scheduler`), and backend executors (`CPU forward/backward`, `FrontendInterpreter`, `Metal`, and `train_executor`).

## Folder Documentation

| Folder | Doc | Covers |
| :--- | :--- | :--- |
| `core/` | [core.md](core.md) | `SourceSpan`, `BackendKind`, bump `Arena` allocation, `Diagnostic` codes & formatting |
| `frontend/` | [frontend.md](frontend.md) | `Lexer` indentation/tokens, `OpRegistry`, `Parser` & AST, 7-stage `SemanticAnalyzer` |
| `ir/` | [ir.md](ir.md) | `FrontendLowerer`, constant folding, `GraphBuilder`, parameter registration, shapes & scheduling |
| `runtime/` | [runtime.md](runtime.md) | 64-byte aligned CoW `TensorData`, `RuntimeTensorWorkspace` pool, `train_executor` (SGD/Adam/AdamW) |
| `backend/` | [backend.md](backend.md) | CPU Graph forward, `FrontendInterpreter`, CPU kernels, autodiff, Metal GPU & MSL shaders |
| `cli/` | [cli.md](cli.md) | `CliOptions`/`--shape` parsing, 6-stage `compile_source`, host/Metal `run_entry_function` routing |

---

## End-to-End Pipeline

```text
source (.ty)
  └─▶ Lexer (frontend/lexer.cpp)                  ──▶ std::vector<Token>
        └─▶ Parser (frontend/parser*.cpp)         ──▶ Program (AST + Arena)
              └─▶ SemanticAnalyzer (frontend/semantic*.cpp) ──▶ SemanticInfo
                    └─▶ FrontendLowerer (ir/frontend_ir.cpp) ──▶ LoweredModule
                          │
                          ├─[--run host with non-graph entry]─▶ FrontendInterpreter (backend/cpu/cpu_frontend_eval.cpp)
                          │
                          └─▶ buildGraphModule (ir/graph_builder.cpp) ──▶ GraphModule
                                └─▶ scheduleGraphModule (ir/graph_scheduler.cpp)
                                      ├─[--run --backend host]   ──▶ execute_graph_module (backend/cpu/cpu_forward.cpp)
                                      ├─[--run --backend metal]  ──▶ execute_metal_graph_module (backend/metal/metal_executor.cpp)
                                      ├─[--backward]             ──▶ compute_parameter_gradients (backend/cpu/cpu_backward.cpp)
                                      └─[--train]                ──▶ run_train_graph_module (runtime/train_executor.cpp)
```

Pipeline orchestration is implemented in [`compile_source`](../cli/cli_pipeline.cpp) and [`run_entry_function`](../cli/cli_driver.cpp).

---

## Why There Are Two Host Execution Paths

During lowering in `buildGraphModule`:

- **Straight-line tensor `layer` / `fn` bodies** lower cleanly into a static DAG (`Graph` inside `GraphModule`) where every intermediate value has an explicit ID, inferred shape/rank (`ir/graph_shape.cpp`), parameter ownership (`ir/graph_params.cpp`), and explicit `Host` / `Device` schedule steps (`ir/graph_scheduler.cpp`).
- **Imperative / structured code** using `if`/`elif`/`else`, `loop`/`break`, `struct`, `enum`, lists, or string helpers is recorded in `GraphModule::skipped` rather than forced into the static tensor DAG.

At `--run` time on the `host` backend (`cli/cli_driver.cpp`):
1. If the `--entry` target is present as a scheduled `Graph`, `execute_graph_module` executes the planned DAG with buffer pooling (`RuntimeTensorWorkspace`).
2. If the `--entry` target was skipped from graph lowering, `run_entry_function` falls back to `execute_frontend_module` (`FrontendInterpreter`), which evaluates `LoweredModule` directly (supporting `struct` copy-on-write mutation, `enum` variants, lists, strings, control flow, and host CPU tensor ops).

`--backward`, `--train`, and `--backend metal` currently require a scheduled `Graph`.

---

## Static Library & Module Map

Defined in [meson.build](../meson.build):

| Target | Directory / Files | Responsibility |
| :--- | :--- | :--- |
| `tysor_frontend` | `core/`, `frontend/`, `ir/` | Source spans, bump `Arena`, `Diagnostic`, lexer, recursive-descent parser, type checker, Frontend IR lowering, Graph IR builder, shape inference, parameter resolution, execution-plan scheduler |
| `tysor_cli_common` | `cli/cli_args.cpp`, `cli/cli_pipeline.cpp` | CLI option & `--shape` parsing, end-to-end compilation & debug dump generation |
| `tysor_cpu_forward` | `runtime/runtime_tensor.cpp`, `backend/cpu/cpu_forward*.cpp`, `cpu_frontend_eval.cpp`, `cpu_kernels.cpp` | Aligned tensor storage & buffer workspace pool, Graph forward executor, `FrontendInterpreter`, CPU tensor kernels |
| `tysor_cpu_backward` | `backend/cpu/cpu_backward*.cpp` | Reverse-mode autograd over scheduled host `Graph`s (`Matmul`, `Linear`, `Embedding`, `RMSNorm`, `RoPE`, `RepeatKv`, `CausalMask`, `CrossEntropy`, activations, reductions, binary ops) |
| `tysor_metal` | `backend/metal/metal_*.cpp` + `metal_bridge.mm` | Apple Metal execution engine, host-to-GPU upload/readback, runtime bounds checks, kernel dispatch over embedded MSL shaders (`metal_shaders.h`) |
| `tysor` | `cli/main.cpp`, `cli/cli_driver.cpp`, `runtime/train_executor.cpp` | Main CLI binary and SGD / Adam / AdamW training loop (`--train`) |

---

## Key Memory, Runtime & Error-Handling Contracts

### 1. Error Propagation (`std::variant<T, Diagnostic>` / `std::optional<Diagnostic>`)
Compilation and runtime APIs avoid throwing exceptions across subsystem boundaries for user errors. Instead, failures return `Diagnostic` (`core/diagnostic.h`) tagged by stage code:
- `L0001` (`LexerError`), `P0001` (`ParserError`), `S0001` (`SemanticError`)
- `F0001` (`FrontendIrError`), `G0001` (`GraphIrError`), `B0001` (`BackendError`)
- `R0001`–`R0004` (`RuntimeError`, `RuntimeExecutionError`, `RuntimeBackwardError`, `RuntimeTrainError`)
- `C0001`–`C0003` (`CliError`, `CliFileError`, `CliArgsError`), `T0001` (`TestError`)

`TYSOR_ASSIGN_OR_RETURN` and `TYSOR_RETURN_IF_ERROR` macros simplify propagation in executors.

### 2. Tensor Storage (`runtime/runtime_tensor.h`)
- **64-byte Alignment:** `TensorDataStorage` uses `AlignedAllocator<float, 64>` for cache-line/SIMD alignment.
- **Copy-on-Write Views:** `TensorData` wraps `std::shared_ptr<TensorDataStorage>`. View ops like `apply_reshape` and `apply_flatten_heads` share underlying storage via `TensorData::shared_view`, and any mutable access triggers `detach_for_write()` if `use_count() != 1`.
- **Buffer Pooling:** `RuntimeTensorWorkspace` caches freed `TensorData` allocations during forward execution and matches new requests against the smallest cached buffer that satisfies `element_count`.
- **Shape Overflow & Dimension Safety:** `checked_num_elements(ShapeView)` validates every dimension `> 0` and checks `SIZE_MAX / sizeof(float)` overflow before computing counts. Tensor factories and CPU/Metal kernels validate tensor shapes and data sizes before indexing.

### 3. Bump Arena (`core/arena.h`, `core/arena.cpp`)
`Parser` and `frontend_ir_print.cpp` allocate expression nodes inside a bump `Arena`. Note that `Arena::~Arena()` frees backing `char[]` blocks directly without invoking per-node destructors, so `Arena` instances are meant to be short-lived per compilation/print pass.

### 4. Metal Bridge (`backend/metal/`)
- `backend/metal/metal_shaders.h` holds the embedded Metal Shading Language (MSL) kernels compiled at runtime via `tysor_metal_context_new`.
- `backend/metal/metal_internal.h` declares the `extern "C"` bridge interface implemented in Objective-C++ (`metal_bridge.mm`, located by `meson.build` in `backend/metal/`, `../native/`, or `../tysor/native/`).
- `backend/metal/metal_dispatch.cpp` validates `uint32_t` kernel dimensions and validates embedding indices on host via `tysor_metal_buffer_read` (`[0, num_embeddings)`, finite) before launching GPU kernels.

---

## How-To: Adding a New Built-In Op

1. **Register the Op ID** in `frontend/ops.h` (`OpId`) and `frontend/ops.cpp` (`lookupOpId`, `opIdName`, category helpers).
2. **Type-Check & Validate Arity** in `frontend/semantic_analyzer.cpp` / `frontend/semantic_expr.cpp` (register return type, parameter requirements, callable constructors if applicable).
3. **Lower to IR**:
   - Emit `FeCallExpr` / `FeApplyExpr` in `ir/frontend_ir.cpp`.
   - Map into `GraphNode` and infer output shape in `ir/graph_builder.cpp` and `ir/graph_shape.cpp`.
   - Declare backend support in `ir/graph_scheduler.cpp` (`checkGraphOpCapability`) and `backend/metal/metal_executor.cpp` (`is_supported_metal_op`).
4. **Implement Execution**:
   - **CPU Kernel:** `backend/cpu/cpu_kernels.h` & `cpu_kernels.cpp` (use `checked_num_elements` and length checks) and wire into `cpu_forward_ops.cpp`. (`FrontendInterpreter` automatically delegates standard ops to `execute_library_call` / `execute_primitive` / `eval_apply`, or handles special builtins in `cpu_frontend_eval.cpp`.)
   - **Autograd (if differentiable):** Add reverse rule in `backend/cpu/cpu_backward_ops.cpp` and dispatch in `cpu_backward.cpp`.
   - **Metal (if GPU-supported):** Add MSL kernel in `backend/metal/metal_shaders.h`, host dispatcher in `metal_dispatch.cpp` (`to_metal_u32` / `checked_metal_count`), and wire into `dispatch_node` in `metal_executor.cpp`.
5. **Add Tests:** Add parser/semantic/IR/executor/backward/E2E coverage in `tests/` and verify with `meson test`.
