# Tysor Language Rules & User Guide

This document describes the syntax, type system, compiler rules, built-in operations, and backend constraints of `cpptysor` as implemented in the current C++17 compiler and runtime.

A `.ty` program passes through the following compiler stages:

```text
lexer -> parser -> semantic_analyzer -> frontend_ir -> graph_ir -> execution_plan -> runtime/backend
```

- **`semantic_analyzer`** checks language-level correctness: scoping, types, arity, `layer` vs `fn` isolation, and `config` structure.
- **`graph_ir`** checks tensor graph correctness: straight-line dataflow, static/symbolic shapes, dtypes, and trainable parameter materialization.
- **`execution_plan`** assigns host/device placement, validates backend capabilities, and applies local optimizations (such as `matmul + relu` fusion).

---

## 1. Quick Start

Every runnable program needs an entry `layer` or `fn` (named `model` by default, or selected via `--entry <name>`):

```tysor
# Run: ./build/tysor program.ty --run

layer model(): tensor[float32]:
  x = tensor([[1.0, -2.0, 3.0], [4.0, 5.0, 6.0]])
  target = tensor([[1.0, 0.0], [0.0, 1.0]])
  proj = linear(3, 2, true)
  logits = proj(x)
  loss = cross_entropy(logits, target)
  return loss

config model:
  optimizer = "sgd"
  lr = 0.05
  iteration = 20
  objective = loss
```

Inspect or execute with the CLI:

```bash
./build/tysor program.ty --tokens --ast --semantics --ir --graph --plan
./build/tysor program.ty --run
./build/tysor program.ty --backward
./build/tysor program.ty --train
```

---

## 2. Lexical Rules

### Comments
Line comments begin with `#` and run to the end of the line.

### Significant Whitespace & Indentation
- Blocks are delimited by indentation (like Python), emitting `INDENT` and `DEDENT` tokens.
- Spaces count as 1 column; tabs advance to the next 8-space boundary. Consistent indentation within a block is required (`Indentation error` on misaligned dedents).
- Statements are terminated by newlines or `;`.
- **Line continuation**:
  - Newlines and indentation changes are ignored inside `(...)` and `[...]`.
  - A line whose first non-whitespace characters are `->` continues the previous expression without ending the statement.

### Identifiers & Keywords
- Identifiers must start with an ASCII letter (`A-Z`, `a-z`) followed by letters, digits, or underscores (`[A-Za-z][A-Za-z0-9_]*`). Leading underscores are not valid identifier starts.
- Reserved keywords:
  - Declarations & control flow: `layer`, `fn`, `config`, `return`, `if`, `elif`, `else`, `while`, `for` *(note: `while` and `for` are reserved by the lexer but do not have parser rules yet)*
  - Types & literals: `int`, `float`, `bool`, `str`, `tensor`, `tuple`, `list`, `callable`, `true`, `false`
  - Special identifier: `None` (evaluates to type `none`)

### Literals
- **Integer**: `[0-9]+` (parsed as 64-bit signed integer).
- **Float**: digits with decimal point `.` and/or scientific notation (`e`/`E` with optional `+`/`-`, e.g., `1e-8`, `10000.0`).
- **Boolean**: `true`, `false`.
- **String**: `"..."` on a single line (newlines inside string literals are rejected).

---

## 3. Program Structure (Top-Level Rules)

At the top level of a `.ty` file, the parser allows **only**:
1. `layer` definitions
2. `fn` definitions
3. `config` blocks
4. Variable declarations or assignments (`x: int32 = 10` or `x = 10`)

> **Important:** Bare call/expression statements such as top-level `print("hi")` are **not** allowed at top level and fail with `Parser Error [P0001]: Unexpected token at top level`. Put executable statements inside a `layer` or `fn`.

---

## 4. `layer`, `fn`, and Calling Rules

### `layer` vs `fn`
| Feature | `layer` | `fn` |
| --- | --- | --- |
| Parameter tracking | Tracked (`nn.Module`-like); materializes trainable parameters in Graph IR | Untracked (pure computation) |
| Can call `fn` | Yes | Yes |
| Can call `layer` | Yes | **No** (semantic error) |
| Can use layer/activation constructors (`linear`, `Embedding`, `Tanh`, ...) in `->` stages or as callables | Yes | **No** (semantic error) |

### Signatures & Returns
```tysor
fn helper(x: tensor[float32]): tensor[float32]:
  return sqrt(x)

layer block(x: tensor[float32], scale_factor: float32 = 1.0): tensor[float32]:
  return scale(x, scale_factor)
```

- Parameters may include a type (`arg: Type`) and/or a default value (`arg = expr`), or omit the type (`idx, targets=true`).
- Return type syntax is `: ReturnType:` after `(...)`, or just `:` to leave the return type inferred/unannotated (`Unknown`).
- Any `layer` or `fn` whose return type is not `none` must contain at least one `return` statement.
- **Runtime entry rules**:
  - Default entry point is `model` (override with `--entry <name>`).
  - `--run` and function calls in the local graph interpreter currently support a **single return value** (`outputs.size() == 1`).
  - Entry parameters without supplied runtime arguments must be tensor parameters whose shapes are either statically known or provided via `--shape`.

---

## 5. Type System

### Scalar Types
Explicit bit-width names are required in type annotations:
- **Integers**: `int16`, `int32`, `int64` *(writing bare `int` in an annotation is rejected)*
- **Floats**: `float16`, `float32`, `float64` *(writing bare `float` in an annotation is rejected)*
- **Other scalars**: `bool`, `str`, `callable`

Unannotated integer literals default to `int32` on variable declaration; unannotated float literals default to `float64`.

### Tensor Types
Tensor annotations have three forms:
- `tensor` — unannotated dtype and shape
- `tensor[<dtype>]` — dtype only (e.g., `tensor[float32]`)
- `tensor[<dtype>, [<dim0>, <dim1>, ...]]` — dtype and shape/symbolic dimensions

Supported tensor dtypes in semantic analysis:
`float16`, `float32`, `float64`, `bfloat16`, `int16`, `int32`, `int64`.

Dimension entries inside `[...]` can be:
- Concrete positive integers: `tensor[float32, [2, 3]]`
- Symbolic dimension names: `tensor[float32, [batch, 3]]`
- Unknown placeholders: `?` or `_`

> **Runtime dtype note:** Runtime tensor storage (`SimpleTensor`) currently stores `float` (`float32`) data; tensor `dtype` acts primarily as compiler/runtime metadata.

### Composite Types
- **Tuple**: `tuple[T1, T2]` or `(T1, T2)`
- **List**: `list[T]` or `[T]` (takes exactly one element type)

---

## 6. Variables, Scoping, and Assignments

- **Typed declaration**: `x: int32 = 10` or `x: tensor[float32]`
  - Declares a new variable in the current scope. Redeclaring an existing name in the same scope is a semantic error.
- **Assignment / implicit declaration**: `x = expr`
  - If `x` is not yet declared in scope, implicitly declares `x` with the expression's inferred type.
  - If `x` already exists in scope, reassigns it and checks that the new value's type is compatible with the existing variable's type.
- *(Note: `let` and `let mut` syntax is not enabled in the current parser.)*
- `if` / `elif` / `else` blocks introduce nested lexical scopes.

---

## 7. Expressions, Operators, and Pipelines

### Operator Precedence (lowest to highest)
1. Tuple construction: `a, b`
2. Ternary conditional: `then_expr if cond else else_expr` (`cond` must have type `bool`)
3. Pipeline: `lhs -> stage1() -> stage2()`
4. Logical OR: `||` (`bool` operands)
5. Logical AND: `&&` (`bool` operands)
6. Comparisons: `==`, `!=`, `<`, `>`, `<=`, `>=` (`<`, `>`, `<=`, `>=` require `int` or `float`)
7. Addition / subtraction: `+`, `-`
8. Multiplication / division: `*`, `/`, `//`
9. Unary: `!` (`bool`), `-` (`int`, `float`, or `tensor`)
10. Config member access: `configName.field`
11. Primary expressions & calls: literals, identifiers, `callee(args...)`, `(expr)`, list literals `[a, b]`, and repeat suffix `call()[n]`

### Tensor Arithmetic & Broadcasting
- Elementwise `+`, `-`, `*`, `/`, `//` work on same-shape tensors and tensor-scalar / scalar-tensor pairs (`//` is supported in forward execution, not backward).
- **Trailing 1D vector broadcast**: Binary `+`, `-`, `*` also support broadcasting a 1D tensor `[N]` over the last dimension of a 2D tensor `[M, N]` (with corresponding reduction in backward).

### Pipeline Operator (`->`) & Stage Repetition (`[n]`)
- `x -> f(a, b)` passes `x` as the first argument to `f`, equivalent to `f(x, a, b)`.
- For callable constructors or local callable variables:
  - `x -> Tanh()` constructs and applies `Tanh` to `x`.
  - `x -> proj()` applies the local callable `proj` to `x`.
- **Stage rule**: The right-hand side of `->` must contain **exactly one** callable stage site.
- **Repetition**: `stage()[n]` repeats a stage `n` times in a pipeline, e.g.:
  ```tysor
  y = x -> relu()[2]
  ```
  - `[n]` is **only valid inside a `->` pipeline stage**.
  - `n` must have type `int` and evaluate to a compile-time constant integer.

---

## 8. Control Flow & Straight-Line Graph IR Rule

The parser and semantic analyzer accept `if` / `elif` / `else` blocks and ternary expressions (`a if cond else b`), and lower them to Frontend IR (`--ir`).

However, **Graph IR and execution currently support straight-line functions/layers only**:
- Any `layer` or `fn` containing `if` / `elif` / `else`, ternary expressions, or non-tensor list expressions is skipped during Graph IR lowering (`skipped` count increases).
- Attempting `--run`, `--backward`, or `--train` on a skipped entry reports a diagnostic explaining why it could not be lowered to Graph IR.

---

## 9. `config` Blocks & Training Rules

### Constant Configuration Blocks
`config` blocks define compile-time constants accessible via `configName.field`:

```tysor
config modelconfig:
  hidden_dim : int32 = 128
  dropout    : float32 = 0.1
  double_dim : int32 = modelconfig.hidden_dim * 2
```

- Fields are evaluated at compile time during Frontend IR lowering.
- Supports constant arithmetic, comparisons, boolean logic, ternaries, lists/tuples, and references to other config fields (with cycle detection).
- Only `configName.field` member access is supported for `.`; arbitrary object field access is rejected.

### Training Configuration (`config model:`)
A `config` block is treated as a **training configuration** when it contains untyped fields using any of the training keys:
`backend`, `target`, `device`, `optimizer`, `lr`, `learningRate`, `objective`, `iteration`.

*(Legacy `subtrain` fields are rejected; use tuple-valued fields for parameter sweeps instead.)*

When both `layer model` and `config model` are present, Frontend IR builds an execution plan (`FeExecutionPlan`). Supported training fields for `--train`:

| Field | Accepted Values / Default | Notes |
| --- | --- | --- |
| `optimizer` | `"sgd"` (default), `"adam"`, `"adamw"` | String literal |
| `lr` / `learningRate` | Number (default `0.01`) | Scalar float or int |
| `iteration` | Integer (default `1`) | Number of training steps |
| `objective` | Identifier (defaults to `model` return value if omitted) | Must name a tensor variable/parameter/output in `model` (not a string or expression) |
| `beta1` | Number (default `0.9`) | Used by `adam` / `adamw` |
| `beta2` | Number (default `0.999`) | Used by `adam` / `adamw` |
| `eps` | Number (default `1e-8`) | Used by `adam` / `adamw` |
| `weight_decay` | Number (default `0.01` for `adamw`, `0.0` otherwise) | Decoupled for `adamw`, L2 for `sgd`/`adam` |
| `backend` / `target` / `device` | Config metadata | `--train` currently executes on the local CPU backend only |

- **Tuple sweeps**: Core training fields (`optimizer`, `lr`, `learningRate`, `iteration`, `objective`, `backend`, `target`, `device`) accept equal-length non-empty tuples (scalars broadcast across variants). Extra fields (`beta1`, `beta2`, `eps`, `weight_decay`) must be scalar.

---

## 10. Built-in Operations Reference

### Tensor Literals & Generators
| Op | Signature | Output Type | Rules & Backend Support |
| --- | --- | --- | --- |
| `tensor` | `tensor(nested_list)` | `tensor[float32, [...]]` | 1 arg: non-empty rectangular numeric list literal (e.g. `[[1.0, 2.0], [3.0, 4.0]]`). CPU forward/backward, Metal. |
| `zeros` | `zeros(d1, ...)` | `tensor[float32, [d1, ...]]` | 1–8 positive integer dims. Zero-filled tensor. CPU forward/backward, Metal. |
| `ones` | `ones(d1, ...)` | `tensor[float32, [d1, ...]]` | 1–8 positive integer dims. One-filled tensor. CPU forward/backward, Metal. |
| `randn` | `randn(d1, ...)` | `tensor[float32, [d1, ...]]` | 1–8 positive integer dims. Standard normal PRNG tensor. CPU forward/backward, Metal. |

### Trainable Layer Constructors (use inside `layer`)
Construct a callable stored in a variable (e.g. `proj = linear(3, 2, true)`) and invoke as `proj(x)` or `x -> proj()`:

| Op | Signature | Shape & Semantics | Backend Support |
| --- | --- | --- | --- |
| `linear` | `linear(out)` / `linear(out, bias)` / `linear(in, out, bias)` | 1–3 args (`int`, `int`, `bool`; `bias` defaults to `true`). Requires compile-time constant `out_features` (and `in_features` if given) and rank-2 input `[B, in]` -> `[B, out]`. Materializes `weight` (`[in, out]`, normal `1/sqrt(in)`) and optional `bias` (`[out]`, zeros). | CPU forward, backward, train; Metal |
| `Embedding` | `Embedding(num_embeddings, embedding_dim)` | 2 positive compile-time `int` args. Maps integer-valued index tensor `[...]` to `[..., embedding_dim]`. | CPU forward, backward, train; Metal |

### Activation & Regularization Callables (use inside `layer`)
Construct with `()` and apply via `act(x)` or `x -> Act()`:

| Op | Signature | Semantics | Backend Support |
| --- | --- | --- | --- |
| `SiLU` | `SiLU()` | Elementwise $x \cdot \sigma(x)$, shape-preserving | CPU forward, backward; Metal |
| `GELU` | `GELU()` | Elementwise tanh-approx GELU, shape-preserving | CPU forward, backward; Metal |
| `Tanh` | `Tanh()` | Elementwise $\tanh(x)$, shape-preserving | CPU forward, backward; Metal |
| `Sigmoid` | `Sigmoid()` | Elementwise $\sigma(x)$, shape-preserving | CPU forward, backward; Metal |
| `Softmax` | `Softmax()` | Softmax along last dimension, shape-preserving | CPU forward, backward; Metal |
| `Dropout` | `Dropout(p)` | 1 float arg $p \in [0, 1)$; scales elements by $1 - p$ | CPU forward, backward; Metal |
| `RMSNorm` | `RMSNorm()` | Registered in frontend, **unsupported in execution plans** (`planSupported = false`); use `rms_norm(x, hidden_size)` instead | Not runnable |

### Primitive & Library Tensor Operations
| Op | Signature | Shape & Semantics | Backend Support |
| --- | --- | --- | --- |
| `matmul` | `matmul(a, b)` | Rank-2 `[M, K]` and `[K, N]` -> `[M, N]`. Fuses with immediate single-use `relu` on Host when intermediate preservation is off. | CPU forward, backward; Metal |
| `relu` | `relu(x)` | Elementwise $\max(x, 0)$, shape-preserving | CPU forward, backward; Metal |
| `scale` | `scale(x, factor)` | Multiplies tensor `x` by float `factor`, shape-preserving | CPU forward, backward; Metal |
| `rms_norm` | `rms_norm(x, hidden_size)` | Normalizes along last dim (`hidden_size` must match last dim; $\epsilon = 10^{-5}$), shape-preserving | CPU forward, backward; Metal |
| `cross_entropy` | `cross_entropy(logits, target)` | Identical-shape `logits` and `target`; softmax + cross-entropy over last dim -> `[rows, 1]` | CPU forward, backward; Metal |
| `rope` | `rope(x, head_dim, theta)` | Applies rotary embeddings; `head_dim` must be even and match last dim | CPU forward, backward; Metal |
| `reshape` | `reshape(x, d1, ...)` | 1–7 compile-time `int` dims; total element count must match | CPU forward, backward; Metal |
| `transpose` | `transpose(x)` | Rank-2 `[M, N]` -> `[N, M]` | CPU forward, backward; Metal |
| `sum` | `sum(x [, axis])` | No axis: reduces all elements to `[1]`. With compile-time int `axis` (`0` or `1`): reduces rank-2 `[M, N]` along that axis | CPU forward, backward; Metal |
| `mean` | `mean(x [, axis])` | Same shape rules as `sum`, dividing by reduced element count | CPU forward, backward; Metal |
| `sqrt` | `sqrt(x)` | Elementwise $\sqrt{x}$, shape-preserving | CPU forward, backward; Metal |
| `rsqrt` | `rsqrt(x)` | Elementwise $1/\sqrt{x}$, shape-preserving | CPU forward, backward; Metal |
| `causal_mask` | `causal_mask(x)` | Rank $\ge 2$; sets upper triangular entries ($col > row$) in last two dims to `-1e4` | CPU forward, backward; Metal |
| `flatten_heads` | `flatten_heads(x)` | For rank $\ge 3$, merges last two dims `[..., H, D]` -> `[..., H*D]` | CPU forward, backward; Metal |
| `repeat_kv` | `repeat_kv(x, repeats)` | Rank $\ge 2$, positive compile-time int `repeats`; repeats dim 1 `repeats` times | CPU forward, backward; Metal |

### Utility Operations
| Op | Signature | Semantics & Support |
| --- | --- | --- |
| `print` | `print(arg0, ...)` | 0–8 arguments (`tensor`, `int`, `float`, `bool`, `str`), returns `none` (runtime `0`). Supported inside `layer`/`fn` on the **local CPU backend** (and tolerated by `--backward`). **Not** valid at top level; **not** yet supported on Metal. |

---

## 11. Runtime Shape Resolution & CLI Rules

### Resolving Entry Parameter Shapes
When running `--run`, `--backward`, or `--train`:
- Parameters with concrete types (`tensor[float32, [2, 3]]`) resolve automatically without `--shape`.
- Parameters without shapes (`tensor`, `tensor[float32]`) or with symbolic dimensions (`tensor[float32, [batch, 3]]`) require `--shape <param>=<dim0>x<dim1>...` (positive integers separated by `x`).
- Supplying a `--shape` whose rank or fixed dimensions disagree with the parameter's static annotation produces a diagnostic error.
- Unsupplied tensor arguments are synthesized with deterministic runtime values during standalone `--run` / `--backward`.

### CLI Options
- Inspection dumps: `--tokens`, `--ast`, `--semantics`, `--ir`, `--graph`, `--plan`, `--print-pipeline`
- Execution modes: `--run`, `--backward`, `--train`
- Entry & shapes: `--entry <name>` (default `model`), `--shape <name=d0xd1>` (repeatable)
- Backends: `--backend <Host|metal|pytorch|cuda|rocm>` (defaults to `Host`, i.e. local CPU; `--metal-device` probes Metal hardware on macOS). Currently local CPU (`Host`) supports `--run`, `--backward`, and `--train`; Metal supports `--run` for supported ops; CUDA, ROCm, PyTorch, and `--emit-*` flags are planning/stubbed only.
