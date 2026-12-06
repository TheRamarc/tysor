# Tysor Language Reference

Tysor (`.ty`) is a Python-like tensor and neural-network programming language. This guide covers variables, primitive and tensor types, printing, functions, layers, pipelines, control flow, structs, enums, configs, and built-in operations.

---

## 1. Your First Program

Every runnable Tysor program defines an entry `layer` or `fn` named `model` (or another name passed with `--entry <name>`):

```tysor
layer model(): None:
  print("Hello from Tysor!")
```

Or omit the return type when nothing is returned (it defaults to `None` automatically):

```tysor
layer model():
  print("Hello from Tysor!")
```

Run it with:

```bash
tysor hello.ty
```

---

## 2. Syntax & Program Structure

### Comments and Indentation
- Comments start with `#` and run to the end of the line.
- Blocks after `:` (inside `struct`, `enum`, `layer`, `fn`, `config`, `if`, `elif`, `else`, `loop`) use **indentation**, just like Python. Keep indentation consistent within each block.
- Statements end with a newline or `;`.
- Expressions inside `(...)` or `[...]` can span multiple lines without indentation rules, and lines starting with `->` automatically continue the previous pipeline:

```tysor
layer model(): tensor[float32]:
  x = tensor([[1.0, 2.0], [3.0, 4.0]])
  y = x -> linear(2, 2, true)
        -> relu()
  return y
```

### What Can Appear at the Top Level
At the top level of a `.ty` file, you can write:
1. `layer` definitions
2. `fn` definitions
3. `struct` definitions
4. `enum` definitions
5. `config` blocks
6. Variable declarations and assignments (`x = 10`, `limit: int32 = 100`)

> **Note:** Standalone expressions or function calls (such as `print("hi")`) cannot be placed directly at the top level of a file. Always put statements like `print(...)` inside a `layer` or `fn`.

### Naming Rules (Identifiers)
Variable, function, layer, struct, enum, and config names must start with a letter (`A-Z` or `a-z`) followed by letters, digits, or underscores (`_`). Names cannot start with `_`. Top-level declarations share one namespace (`struct`, `enum`, `config`, `layer`, `fn`, and builtins cannot share names).

---

## 3. Variables

### Creating Variables
You can create a variable by assigning a value directly (its type is inferred automatically), or by writing an explicit type annotation:

```tysor
layer model(): int32:
  # Type inferred automatically
  count = 10            # int32
  rate = 0.05           # float64
  active = true         # bool
  msg = "ready"         # str
  w = ones(3, 2)        # tensor[float32]

  # Explicit type annotation
  steps: int64 = 100
  lr: float32 = 0.01
  x: tensor[float32, [2, 3]] = zeros(2, 3)

  return 0
```

You can also declare a typed variable without an initial value (for example, `buf: tensor[float32]`) and assign to it later.

### Updating (Reassigning) Variables
Assign to an existing variable using `=`. The new value must match the variable's type:

```tysor
layer model(): int32:
  x: int32 = 10
  print("x =", x)

  x = 42
  print("updated x =", x)
  return x
```

- You cannot redeclare an already existing variable with `: Type` in the same block (`x: int32 = 1` followed by `x: int32 = 2` is an error; use `x = 2` instead).
- Variables created inside an `if` / `elif` / `else` or `loop` block live in that inner block's scope.

---

## 4. Data Types

### Numbers, Booleans, Strings, and `None`
When writing a type annotation for numbers, **always specify the bit width** (`int32`, `float32`, etc.)—bare `int` or `float` are not valid type names.

| Type | Description | Example |
| --- | --- | --- |
| `int16`, `int32`, `int64` | Signed integers (unannotated integer literals default to `int32`) | `n: int32 = 42` |
| `float16`, `float32`, `float64` | Floating-point numbers (unannotated float literals default to `float64`) | `lr: float32 = 0.01` |
| `bool` | Boolean (`true` or `false`) | `flag: bool = true` |
| `str` | Double-quoted string with `\n`, `\t`, `\r`, `\\`, `\"` escapes | `name: str = "sgd\n"` |
| `None` | Empty / no-value type and literal (also used for functions/layers that return nothing) | `x = None`, `fn log(): None:` |

### Tensors
Tensors can be annotated with no shape, with a dtype, or with both dtype and dimensions:

```tysor
a: tensor                              # any dtype, any shape
b: tensor[float32]                     # float32, any shape
c: tensor[float32, [2, 3]]             # concrete 2x3 float32 tensor
d: tensor[float32, [batch, 3]]         # symbolic batch dimension
e: tensor[float32, [?, 3]]             # unknown first dimension (? or _)
```

Supported tensor dtypes: `float16`, `float32`, `float64`, `bfloat16`, `int16`, `int32`, `int64`.
*(In the current runtime, tensor values are stored as 32-bit floats while the dtype annotation is tracked for type checking.)*

### Tuples, Lists, and Callables
- **Tuple**: `(int32, float32)` or `tuple[int32, float32]`, created with commas: `pair = 1, 2.0` or `(1, 2.0)`
- **List**: `[float32]` or `list[float32]`, created with brackets (`row = [1.0, 2.0, 3.0]`, or typed empty lists `tokens: [LexToken] = []`). Runtime lists support `==`/`!=`, `len`, `list_get`, `list_append`, `list_pop`, and `print` on the host CPU backend (`--run`).
- **Callable**: `callable` — represents a layer/activation object such as `proj = linear(3, 2, true)`

### Structs and Enums
User-defined `struct` types (for typed data records with value/copy semantics) and `enum` types (for fixed named variants) are referenced by name (for example `p: Point`, `act: Activation`). See [Section 10](#10-structs-enums--configuration-struct-enum-config) for full details.

---

## 5. Printing (`print`)

Use `print(...)` inside any `layer` or `fn` to print up to 8 values separated by spaces. It accepts strings, integers, floats, booleans, `None`, tensors, `struct` values, and `enum` values:

```tysor
layer model(): None:
  x: int32 = 10
  ok = true
  t = ones(2, 2)

  print("hello from Tysor")
  print("x =", x, "ok =", ok)
  print("tensor =", t)
  print()
```

> **Note:** `print` works on the default CPU backend (`--run`) and is skipped safely during `--backward`. It is not yet supported on `--backend metal`.

---

## 6. Operators & Expressions

### Arithmetic
- Binary operators: `+`, `-`, `*`, `/`, `//` (floor division); `+` also concatenates strings (`"a" + "b"`).
- Unary negation: `-x` (works on integers, floats, and tensors)

Arithmetic works on scalars, two tensors of the same shape, or a tensor and a scalar:

```tysor
a = ones(2, 3)
b = ones(2, 3) * 2.0
c = (a + b) / 2.0
```

**Broadcasting:** `+`, `-`, and `*` also broadcast a 1D vector `[N]` across the rows of a 2D matrix `[M, N]` (commonly used for adding bias vectors):

```tysor
proj = matmul(x, w) + b   # [2, 4] + [4] -> [2, 4]
```

### Comparisons and Logic
- Comparisons: `==`, `!=`, `<`, `>`, `<=`, `>=` (return `bool`; `==` and `!=` work across numbers, booleans, strings, `None`, matching `struct` values, and matching `enum` values; ordered comparisons `<`, `>`, `<=`, `>=` work on numbers and strings)
- Logical operators: `&&` (and), `||` (or), `!` (not) — operands must be `bool`
- Inline conditional (ternary): `value_if_true if condition else value_if_false`

```tysor
rate = 0.01 if use_small_lr else 0.1
```

---

## 7. Pipelines (`->`) and Repetition (`[n]`)

The pipeline operator `->` passes the value on the left as the first input to the call on the right:

```tysor
# These two lines mean the same thing:
out = relu(matmul(a, w) + b)
out = (matmul(a, w) + b) -> relu()
```

You can chain multiple stages, including activation constructors (`Tanh()`, `SiLU()`, `Softmax()`, etc.) and layer variables (`proj()`):

```tysor
fc1 = linear(2, 8, true)
fc2 = linear(8, 2, true)
logits = x -> fc1() -> Tanh() -> fc2()
```

**Rules for `->`:**
- Each stage after `->` must contain **exactly one** call.
- To run a stage multiple times in a row, attach `[n]` to a call inside `->` (where `n` is a constant integer):

```tysor
y = x -> relu()[2]
```

`[n]` repetition only works inside `->` pipeline stages.

---

## 8. Functions (`fn`) and Layers (`layer`)

Tysor distinguishes between **layers** (which track neural-network parameters) and **functions** (which are pure helpers):

```tysor
fn normalize_scale(x: tensor[float32], factor: float32 = 0.5): tensor[float32]:
  return scale(sqrt(x), factor)

fn log_banner(): None:
  print("running block")
  return                  # optional; `return` or `return None` exits early

layer block(x: tensor[float32]): tensor[float32]:
  log_banner()
  proj = linear(4, 4, true)
  h = proj(x) -> relu()
  return normalize_scale(h)

layer main():             # no return type and no `return` -> defaults to None
  print("done")
```

### Rules for `fn` and `layer`
- **Parameters**: Write `name: Type`, `name: Type = default`, or just `name` (if unannotated).
- **Return types & returning nothing (`None`)**:
  - Write `: ReturnType:` after the parameter list (for example `: tensor[float32]:` or `: None:`), or write `:` to omit the return type.
  - **Explicit `: None:`**: Does not require a `return` statement. You can still write bare `return` or `return None` to exit early, and returning a non-`None` value (such as `return 1`) is a type error.
  - **Omitted return type (`layer model():` / `fn f():`)**: If there is no `return` statement, it automatically defaults to `None`. If there is a `return expr`, its return type is inferred from `expr`.
  - **Explicit non-`None` return type** (such as `: int32:` or `: tensor[float32]:`): A `return` statement is required.
- **Calling rules**:
  - A `layer` can call other `layer`s, `fn`s, and neural-network constructors (`linear`, `Embedding`, `Tanh`, etc.).
  - A `fn` **cannot** call a `layer`, cannot instantiate or apply `linear`/`Embedding`/activation constructors, and cannot use layer values in `->` stages.
- **Running from CLI**: `--run` and function calls support either `None` (no output) or a single returned value (for example, `return loss`).
- **Recursion**: Recursive function/layer calls are not yet supported at runtime.

---

## 9. Conditionals & Loops (`if` / `elif` / `else`, `loop` / `to` / `break`)

### Conditionals (`if` / `elif` / `else`)
Tysor supports Python-style `if` / `elif` / `else` blocks with `bool` conditions:

```tysor
fn clamp_positive(x: int32): int32:
  if x > 0:
    return x
  elif x == 0:
    return 0
  else:
    return -x
```

### Loops (`loop`, `to`, `break`)
Tysor uses a single `loop` keyword for condition loops, infinite loops, and Python-style half-open ranges:

```tysor
layer model():
  # 1. Range loop with a bound variable: runs i = 1, 2, ..., 19 (excludes 20)
  total = 0
  loop i = 1 to 20:
    total = total + i

  # 2. Anonymous range loop: repeats 5 times (0, 1, 2, 3, 4)
  loop 0 to 5:
    print("tick")

  # 3. Condition loop (condition must be bool)
  n = 3
  loop n > 0:
    n = n - 1

  # 4. Infinite loop (`loop:` or `loop true:`) with `break`
  count = 0
  loop:
    count = count + 1
    if count == 3:
      break
```

- **Half-open ranges (`start to end`)**: Just like Python's `range(start, end)`, `loop 1 to 20:` runs from `1` up to `19` (`start <= i < end`). Both `start` and `end` must be integers.
- **Loop variable scope (`loop i = start to end:`)**: The bound variable `i` (integer) is scoped to the loop body and updated on each iteration.
- **Condition loops (`loop cond:` / `loop:`)**: `cond` must have type `bool`. Writing `loop:` with no condition is shorthand for `loop true:`.
- **`break`**: Exits only the innermost enclosing `loop`. Using `break` outside a loop is a semantic error. (`continue` is not yet supported; use `if`/`elif`/`else` inside the loop body.)
- **Examples**: See `examples/09_looping_statement.ty`, `examples/10_loops_and_break.ty`, and `examples/11_loop_tensor_accumulation.ty`.

> **Backend Note:** Functions and layers containing `if`/`elif`/`else` or `loop` execute on the host CPU backend (`--run`). Differentiation (`--backward`), training (`--train`), and `--backend metal` currently require straight-line `layer` and `fn` bodies without control flow.

---

## 10. Structs, Enums & Configuration (`struct`, `enum`, `config`)

### Structs (`struct`)
Use `struct` to group typed data fields with value (copy) semantics:

```tysor
struct Point:
  x: float64
  y: float64 = 0.0

struct Rect:
  origin: Point
  w: float64 = 1.0
  h: float64 = 1.0

fn shift_x(p: Point, dx: float64): Point:
  p.x = p.x + dx
  return p

layer model(): None:
  p1 = Point(1.0, 2.0)        # positional construction
  p2 = Point(x: 3.0)          # named arguments + default y = 0.0
  p3 = p1                     # copies p1 (value semantics)
  p3.x = 10.0                 # p1.x remains 1.0

  shifted = shift_x(p1, 5.0)  # p1 passed by value (p1.x remains 1.0)
  rect = Rect(Point(0.0, 0.0), w: 4.0, h: 2.0)
  print("p1 =", p1, "shifted =", shifted, "rect.origin.x =", rect.origin.x)
```

- **Data fields only**: Every field has `name: Type` or `name: Type = default_expr`. Methods inside `struct` are not supported; pass structs to `fn` or `layer` instead.
- **Value/copy semantics**: Assigning a struct (`p3 = p1`), mutating a nested field (`r2.origin.x = 5.0`), or passing a struct into a function preserves value independence of the original copy.
- **No recursive structs**: Directly or indirectly self-referential `struct` definitions are rejected semantically.
- **Examples**: See `examples/13_structs.ty` and `examples/15_struct_enum_ml_state.ty`.
- **Backend Note**: Code using `struct` runs on the host CPU backend (`--run`).

### Enums (`enum`)
Use `enum` to define a finite set of named variants:

```tysor
enum Activation:
  Relu
  Gelu
  Silu

struct BlockConfig:
  act: Activation = Activation.Gelu
  hidden: int32 = 128

fn describe(act: Activation): str:
  if act == Activation.Gelu:
    return "gelu"
  return "other"

layer model(): None:
  cfg = BlockConfig(hidden: 256)
  print("act =", cfg.act, "name =", describe(cfg.act))
```

- **Simple variants only**: Variants are named identifiers (`Activation.Gelu`), support `==`/`!=`, `print(...)`, function parameters/returns, and `struct` fields.
- **Type-checked**: Accessing an unknown variant (`Activation.Unknown`) or comparing/assigning mismatched enum types is a semantic error.
- **Examples**: See `examples/14_enums.ty` and `examples/15_struct_enum_ml_state.ty`.
- **Backend Note**: Code using `enum` values executes on the host CPU backend (`--run`).

### Constant Configs (`config`)
Use `config` to group hyperparameters and compile-time constants, then read them anywhere with `configName.field`:

```tysor
config hparams:
  in_dim: int32 = 3
  out_dim: int32 = 2
  scale_by: float32 = 0.5

layer model(x: tensor[float32, [2, 3]]): tensor[float32]:
  proj = linear(hparams.in_dim, hparams.out_dim, true)
  return proj(x) -> scale(hparams.scale_by)
```

`configName.field` constants are read-only; mutating config fields is a semantic error.

### Training Configs (`config model:`)
To train `layer model` with `--train`, add a `config model:` block using untyped training fields:

```tysor
layer model(): tensor[float32]:
  x = tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
  target = tensor([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0], [1.0, 0.0]])

  fc1 = linear(2, 8, true)
  fc2 = linear(8, 2, true)
  logits = x -> fc1() -> Tanh() -> fc2()
  loss = cross_entropy(logits, target)
  return loss

config model:
  optimizer = "adamw"
  lr = 0.05
  beta1 = 0.9
  beta2 = 0.999
  eps = 1e-8
  weight_decay = 0.01
  iteration = 40
  objective = loss
```

Training config fields:
- `optimizer`: `"sgd"` (default), `"adam"`, or `"adamw"`
- `lr` (or `learningRate`): learning rate (default `0.01`)
- `iteration`: number of steps (default `1`)
- `objective`: **variable name** (not a string) of the loss tensor in `model` (defaults to `model`'s return value)
- `beta1` (default `0.9`), `beta2` (default `0.999`), `eps` (default `1e-8`), `weight_decay` (default `0.01` for `"adamw"`, `0.0` otherwise)
- `backend` / `target` / `device`: optional metadata (`--train` currently runs on the host CPU backend)

---

## 11. Built-in Functions & Layers

### Creating Tensors
| Function | Example | Description |
| --- | --- | --- |
| `tensor(list)` | `tensor([[1.0, 2.0], [3.0, 4.0]])` | Creates a `float32` tensor from a rectangular numeric list literal |
| `zeros(d1, ...)` | `zeros(2, 3)` | Creates a zero-filled tensor (1 to 8 positive integer dimensions) |
| `ones(d1, ...)` | `ones(4, 8)` | Creates a one-filled tensor (1 to 8 positive integer dimensions) |
| `randn(d1, ...)` | `randn(2, 3)` | Creates a standard-normal random tensor (1 to 8 positive integer dimensions) |

### Trainable Layers (Use Inside `layer`)
Create a layer object and call it on an input tensor (`layer_var(x)` or `x -> layer_var()`):

| Constructor | Example | Description |
| --- | --- | --- |
| `linear(...)` | `proj = linear(3, 2, true)` | Linear projection for 2D inputs `[B, in] -> [B, out]`. Forms: `linear(out)`, `linear(out, with_bias)`, `linear(in, out, with_bias)`. Bias defaults to `true`. |
| `Embedding(vocab, dim)` | `tok = Embedding(16, 8)` | Lookup table mapping token indices `[...]` to `[..., dim]`. |

### Activations & Regularization (Use Inside `layer`)
| Constructor | Example | Description |
| --- | --- | --- |
| `SiLU()` | `x -> SiLU()` | SiLU / Swish activation |
| `GELU()` | `x -> GELU()` | GELU activation |
| `Tanh()` | `x -> Tanh()` | Hyperbolic tangent |
| `Sigmoid()` | `x -> Sigmoid()` | Logistic sigmoid |
| `Softmax()` | `x -> Softmax()` | Softmax along the last dimension |
| `Dropout(p)` | `x -> Dropout(0.1)` | Scales by `1 - p` (`p` in `[0, 1)`) |

### Math, Shape, and Transformer Operations
| Function | Example | Description |
| --- | --- | --- |
| `matmul(a, b)` | `matmul(a, w)` | 2D matrix multiply `[M, K] @ [K, N] -> [M, N]` |
| `relu(x)` | `relu(x)` | ReLU activation ($\max(x, 0)$) |
| `scale(x, factor)` | `scale(x, 0.5)` | Multiplies tensor by scalar float `factor` |
| `sqrt(x)` / `rsqrt(x)` | `rsqrt(v)` | Elementwise $\sqrt{x}$ and $1/\sqrt{x}$ |
| `reshape(x, d1, ...)` | `reshape(x, 3, 2, 4)` | Reshapes tensor to 1–7 constant integer dimensions (same element count) |
| `transpose(x)` | `transpose(x)` | Swaps axes of a 2D tensor `[M, N] -> [N, M]` |
| `sum(x [, axis])` | `sum(x)` or `sum(x, 1)` | Sums all elements to `[1]`, or reduces a 2D tensor along axis `0` or `1` |
| `mean(x [, axis])` | `mean(x)` or `mean(x, 0)` | Averages all elements to `[1]`, or reduces a 2D tensor along axis `0` or `1` |
| `rms_norm(x, hidden)` | `rms_norm(x, 8)` | RMS normalization along the last dimension (must equal `hidden`) |
| `cross_entropy(logits, target)` | `cross_entropy(logits, target)` | Softmax cross-entropy loss over the last dimension |
| `rope(x, head_dim, theta)` | `rope(x, 4, 10000.0)` | Rotary positional embeddings (`head_dim` must be even and match last dim) |
| `causal_mask(x)` | `causal_mask(x)` | Applies causal upper-triangular mask (`-1e4`) on last two dims |
| `flatten_heads(x)` | `flatten_heads(x)` | Merges the last two dimensions `[..., H, D] -> [..., H*D]` |
| `repeat_kv(x, repeats)` | `repeat_kv(x, 2)` | Repeats head dimension (dim 1) `repeats` times |
| `print(...)` | `print("loss =", loss)` | Prints 0–8 strings, scalars, tensors, structs, lists, or enums (CPU backend only) |

### Strings & Lists Utilities (CPU Backend)
| Function | Example | Description |
| --- | --- | --- |
| `len(x)` | `len(s)` or `len(xs)` | Returns the `int32` length of a `str` or `list` |
| `char_at(s, i)` | `char_at("abc", 1)` | Returns the 1-character string at index `i` (bounds-checked) |
| `substr(s, start, count)` | `substr("hello", 1, 3)` | Returns substring starting at `start` of length `count` (bounds-checked) |
| `int_to_str(n)` | `int_to_str(42)` | Formats an integer as a `str` |
| `list_get(xs, i)` | `list_get(xs, 0)` | Returns element `i` from a list (bounds-checked) |
| `list_append(xs, v)` | `xs = list_append(xs, v)` | Returns a copy of list `xs` with `v` appended |
| `list_pop(xs)` | `xs = list_pop(xs)` | Returns a copy of non-empty list `xs` without its last element |

*(Note: Python-style subscript indexing `x[i]` / `x[a:b]` and `.append()` / `.pop()` methods are not implemented yet.)*

---

## 12. Running & Inspecting Programs

```bash
# Run directly (same as --run, on host CPU by default)
tysor program.ty

# Run on Apple Metal GPU
tysor program.ty --backend metal

# Compute gradients
tysor program.ty --backward

# Run training loop (requires config model)
tysor program.ty --train

# Supply shapes for unannotated or symbolic model parameters
tysor program.ty --shape x=2x3 --shape target=2x2

# Select a different entry layer/fn
tysor program.ty --entry helper

# Inspect compiler stages (or add -v / --verbose for compilation summary)
tysor program.ty --tokens --ast --semantics --ir --graph --plan

# Show CLI help, version, or probe Metal GPU device
tysor --help
tysor --version
tysor --metal-device
```

---

## 13. Example Programs

Runnable examples are in `examples/`:

| Example | Topic |
| --- | --- |
| `examples/01_hello_print.ty` | Basic entry layer and `print` |
| `examples/02_tensors_and_ops.ty` | Tensor creation, arithmetic, broadcasting, pipelines |
| `examples/03_linear_training.ty` | Linear regression training with `--train` |
| `examples/04_xor_mlp_training.ty` | XOR neural network training with `--train` |
| `examples/05_dynamic_shapes.ty` | Symbolic/dynamic tensor dimensions and `--shape` |
| `examples/06_transformer_ops.ty` | Transformer ops (`rms_norm`, `rope`, `causal_mask`, attention helpers) |
| `examples/07_adamw_rms_norm_training.ty` | AdamW optimization and RMSNorm training |
| `examples/08_printing_statement.ty` | Formatting scalars and tensors with `print` |
| `examples/09_looping_statement.ty` | Range and condition `loop` basics |
| `examples/10_loops_and_break.ty` | Nested loops and `break` |
| `examples/11_loop_tensor_accumulation.ty` | Accumulating tensors inside loops |
| `examples/12_xor_manual_backprop.ty` | End-to-end XOR MLP with manual backprop and SGD in pure Tysor |
| `examples/13_structs.ty` | Data structs, named/default fields, nested mutation, copy semantics |
| `examples/14_enums.ty` | Simple named-variant enums, equality, structs, and helper functions |
| `examples/15_struct_enum_ml_state.ty` | Tracking ML weights, optimizer choice, and train/eval split via structs & enums |
| `examples/16_tysor_lexer.ty` | Experimental indentation-aware Tysor lexer written in Tysor itself |
