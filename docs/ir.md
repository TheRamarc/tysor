# `ir/` — Frontend IR Lowering, Graph IR, Shapes & Scheduling

`ir/` converts the AST + `SemanticInfo` into two intermediate representations inside `tysor_frontend`:
1. **Frontend IR (`LoweredModule`)** — semantically resolved, constant-folded, desugared representation used both by `FrontendInterpreter` and as input to Graph lowering.
2. **Graph IR & Execution Plan (`GraphModule`)** — static SSA-like tensor computation DAG with inferred shapes, explicit trainable parameters, and backend-placed execution steps.

## Files

| File | Purpose |
| :--- | :--- |
| [frontend_internal.h](../ir/frontend_internal.h), [frontend_ir.h](../ir/frontend_ir.h), [frontend_ir.cpp](../ir/frontend_ir.cpp) | `Fe*` types/IR nodes and `FrontendLowerer` (AST -> `LoweredModule`) |
| [frontend_const_eval.cpp](../ir/frontend_const_eval.cpp) | Compile-time evaluator for constants, `config` fields, enums, and `config model` hyperparameter sweeps |
| [frontend_ir_print.cpp](../ir/frontend_ir_print.cpp) | Human-readable `--ir` printer and `FeType::strType` helper |
| [graph_internal.h](../ir/graph_internal.h), [graph_ir.h](../ir/graph_ir.h), [graph_ir.cpp](../ir/graph_ir.cpp) | `GraphModule` / `Graph` / `GraphNode` / `GraphValue` / `GraphStep` data model and `validateGraph` |
| [graph_builder.cpp](../ir/graph_builder.cpp) | `buildGraphModule`: lowers straight-line `FeLayer`/`FeFunction` bodies into `Graph`s or records `GraphBuildSkipped` |
| [graph_params.cpp](../ir/graph_params.cpp) | Resolves trainable `Linear`/`Embedding` weights & biases and lowers known-dim `linear` calls to `matmul` + `Add` |
| [graph_shape.cpp](../ir/graph_shape.cpp) | Propagates static/symbolic tensor shapes (`GraphDim`) and validates operator shape rules |
| [graph_scheduler.cpp](../ir/graph_scheduler.cpp) | Capability checks (`BackendKind`), `Host`/`Device` placement, `GraphStep` emission, and `optimizeGraph` (`MatmulRelu` fusion) |

---

## 1. Frontend IR & `FrontendLowerer` (`frontend_ir.*`, `frontend_const_eval.cpp`)

`LoweredModule` contains `arena` (owning all `FeExpr` nodes), `configs`, `enums`, `structs` (`FeStructDecl`), `trains` (`FeTrain`), `functions` (`FeFunction`), `layers` (`FeLayer`), `globals`, and an optional `FeExecutionPlan`.

### Key Lowering Transformations (`FrontendLowerer::lower`)
- **Pipeline `->` desugaring (`lowerArrowExpr` / `lowerArrowStageExpr`):** Threads `current` left-to-right across stages:
  - Calling a local `callable` variable (`CallableLocal`) lowers to `FeApplyExpr(FeVarExpr, {current})`.
  - Calling a `Callable`-returning constructor/builtin (`linear`, `Embedding`, `SiLU`, etc.) lowers to `FeApplyExpr(FeCallExpr(args), {current})`.
  - Calling a plain function/op prepends `current` as arg 0 in `FeCallExpr`.
  - Compound stage expressions (`+`, `*`, ternary, etc.) recurse only into sub-expressions containing a stage placeholder (`countStageSites(sub) > 0`).
- **Repeat `[n]` expansion:** Inside arrow stages, `RepeatExpr` evaluates its constant count via `evalConstantExpr` and unrolls `stage` `n` times in series.
- **Configs & Enums (`lowerBinaryExpr`):** `Config.field` accesses are folded to `FeConstantExpr` via `evalConfigField` (memoized with cycle detection); `Enum.Variant` accesses become `FeConstantExpr` holding `FeValue::enumValue(enumName, variantName, ordinal)`.
- **Struct Constructors (`FeConstructExpr`):** Binds positional and named args onto `FeStructDecl::fields` and populates omitted fields with lowered default initializers.
- **Execution Plan Binding (`buildExecutionPlan`):** When both `layer model` and a training `config model` (`FeTrain`) exist, builds `FeExecutionPlan` with `variantCount` `FeExecutionRun` records (broadcasting scalar hyperparameters across sweep tuples) and resolves `objectiveSymbol` against outputs, params, or locals.

---

## 2. Graph IR Building (`graph_builder.cpp`, `graph_ir.cpp`)

`buildGraphModule(LoweredModule)` attempts to lower every `FeLayer` and `FeFunction` into a `Graph`:

- **Accepted constructs:** Straight-line `FeVarDeclStmt`, `FeAssignStmt`, `FeReturnStmt`, `FeExprStmt` over constants, variables, binary ops, calls, and applies. `tensor([[...]])` validates rectangular numeric list literals via `extract_tensor_literal` and stores flat float data on the `LibraryCall` node.
- **Skipped callables (`GraphBuildSkipped`):** Callables containing `FeIfStmt`, `FeLoopStmt`, `FeBreakStmt`, `FeFieldAssignStmt`, `FeListExpr`/`FeTupleExpr`/`FeConstructExpr`/`FeFieldAccessExpr`, or other graph-unsupported expressions are appended to `GraphModule::skipped` with diagnostic context instead of failing compilation—allowing the `host` runtime to execute them via `FrontendInterpreter` while `--graph`, `--backward`, `--train`, and `--backend metal` report why a function was skipped.
- **Structural Verification (`validateGraph`):** Confirms dense `0..N-1` `GraphValue` IDs, SSA single-assignment/topological ordering, valid input IDs and arities, and step consistency.

---

## 3. Parameter Resolution & Shape Propagation (`graph_params.cpp`, `graph_shape.cpp`)

Every `graph_detail::append_node` call runs type/shape inference first and parameter materialization second:

- **Shape propagation (`graph_shape.cpp`):**
  - `tensor_type_from_fe_type` parses `tensor[dtype, shape]` specs into `GraphDim` (`Known`, `Symbolic`, or `Unknown`).
  - Enforces rank/shape compatibility across ops: trailing-vector `[N, M] + [M]` broadcast for binary `Add`/`Sub`/`Mul`, rank-2 `matmul` `[M, K] x [K, N] -> [M, N]` (preserving symbolic dims like `"batch"`), `cross_entropy -> [prefix_product, 1]`, `repeat_kv`, `flatten_heads`, `rms_norm`, `rope`, `sum`/`mean`, `reshape`, `linear`, and `Embedding`.
- **Trainable parameter registration (`graph_params.cpp`, layer graphs only):**
  - **`linear`:** Registers `"linear_<ctor>_weight"` (`[in_dim, out_dim]`) and, when `with_bias` is true, `"linear_<ctor>_bias"` (`[out_dim]`) with `isModelParameter = true, requiresGrad = true`. If weight and bias dims are statically `GraphDimKind::Known`, `try_lower_linear_apply` lowers `Apply(linear, x)` directly into `matmul(x, weight) [+ bias]` (otherwise keeping an `Apply` node).
  - **`Embedding`:** Registers `"embedding_<ctor>_weight"` (`[num_embeddings, embedding_dim]`).

---

## 4. Backend Scheduling & Optimization (`graph_scheduler.cpp`)

`scheduleGraphModule(module, backend)`:

1. **Placement & Steps (`scheduleGraph`):**
   - On `BackendKind::Metal`: input parameters and model weights start `Placement::Host` (`AllocateHostValue` + `UploadToDevice`), intermediate tensors are `Placement::Device` (`AllocateDeviceValue`), nodes emit `DispatchDeviceOp`, and graph outputs emit `DownloadToHost` + `MaterializeOutput`.
   - On `BackendKind::Host` (and other backends): all values stay `Placement::Host` (`AllocateHostValue`), nodes emit `ExecuteOp`, and outputs emit `MaterializeOutput`.
2. **Validation & Capability Checking:** Re-runs `validateGraph` and checks every node against `checkGraphOpCapability` (allowing `LibraryCall`s targeting other lowered functions/layers in the same `GraphModule`; `OpId::MatmulRelu` is restricted to `Host`).
3. **Graph Optimization (`optimizeGraph`):** When `preserveIntermediateValues == false` and `enableOperatorFusion == true` (used automatically when executing forward passes without `--backward`/intermediate capture), fuses `Host` `matmul(a, b)` followed by a single-use `relu(...)` into `OpId::MatmulRelu`.
