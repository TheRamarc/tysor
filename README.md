<p align="center">
  <img src="docs/logo_tysor.webp" alt="Tysor" width="420" />
</p>

# cpptysor

`cpptysor` is a C++17 compiler and runtime for **Tysor** (`.ty`), a Python-like tensor and neural-network language.

```text
lexer -> parser -> semantic_analyzer -> frontend_ir -> graph_ir -> execution_plan -> runtime/backend
```

- **Frontend & IR** (`frontend/`, `ir/`): parses `.ty` files (including `struct`, `enum`, `if`/`loop`), type-checks variables/layers/functions, lowers straight-line tensor graphs, and plans execution.
- **CPU & Metal Backends** (`backend/cpu/`, `backend/metal/`, `runtime/`): runs forward passes (graph executor + host Frontend IR interpreter), reverse-mode autodiff (`--backward`), SGD/Adam/AdamW training (`--train`), and Apple Metal GPU execution (`--backend metal`).

For full language syntax and built-in ops, see **[docs/language.md](docs/language.md)**. For compiler internals and development setup, see **[docs/architecture.md](docs/architecture.md)** and **[CONTRIBUTING.md](CONTRIBUTING.md)**.

---

## Build & Test

Requirements: **Meson**, **Ninja**, and a **C++17** compiler (on macOS, `metal_bridge.mm` is resolved by `meson.build`).

```bash
meson setup build --buildtype=debug
meson compile -C build
meson test -C build
```

For an optimized build (`build_release/tysor`), build with `--buildtype=release`:

```bash
meson setup build_release --buildtype=release
meson compile -C build_release
meson test -C build_release
```

---

## Quick Start

Create a `.ty` file (or run [examples/03_linear_training.ty](examples/03_linear_training.ty)):

```tysor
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

Run, train, or inspect compiler stages:

```bash
tysor examples/03_linear_training.ty              # runs directly (same as --run)
tysor examples/03_linear_training.ty --train
tysor examples/03_linear_training.ty --backward
tysor examples/03_linear_training.ty --graph --plan
```

Common flags (`tysor --help` for full list):
- `--run` — run the program (default when no action/inspect flag is passed)
- `--train` / `--backward` — run training loop or compute gradients
- `--shape name=2x3` — supply shapes for symbolic/unannotated tensor parameters (repeatable)
- `--entry <name>` — run a layer/fn other than `model`
- `--backend <host|metal>` — select execution backend (`--metal-device` probes GPU)
- `--tokens --ast --semantics --ir --graph --plan` — inspect compiler stages (`-v` / `--verbose` for summary)

---

## Examples

- [examples/01_hello_print.ty](examples/01_hello_print.ty) — variables and `print(...)` (`--run`)
- [examples/02_tensors_and_ops.ty](examples/02_tensors_and_ops.ty) — `tensor`, `ones`, `zeros`, `matmul`, `relu`, `sum` (`--run`, `--run --backend metal`)
- [examples/03_linear_training.ty](examples/03_linear_training.ty) — single-layer classifier training (`--train`)
- [examples/04_xor_mlp_training.ty](examples/04_xor_mlp_training.ty) — 2-layer MLP solving XOR (`--train`)
- [examples/05_dynamic_shapes.ty](examples/05_dynamic_shapes.ty) — symbolic `[batch, 3]` shapes (`--train --shape x=2x3 --shape target=2x2`)
- [examples/06_transformer_ops.ty](examples/06_transformer_ops.ty) — `Embedding`, `rms_norm`, `rope`, `repeat_kv`, `causal_mask`, `Softmax`, `flatten_heads` (`--train`)
- [examples/07_adamw_rms_norm_training.ty](examples/07_adamw_rms_norm_training.ty) — residual MLP with `rms_norm`, `rsqrt`, and `adamw` (`--run`, `--backward`, `--train`)
- [examples/08_printing_statement.ty](examples/08_printing_statement.ty) — minimal `print` with implicit `None` return (`--run`)
- [examples/09_looping_statement.ty](examples/09_looping_statement.ty) — `loop:`, condition loops, and `loop i = ... to ...:` (`--run`)
- [examples/10_loops_and_break.ty](examples/10_loops_and_break.ty) — range loops, condition loops, nested loops, and `break` (`--run`)
- [examples/11_loop_tensor_accumulation.ty](examples/11_loop_tensor_accumulation.ty) — tensor accumulation in a loop (`--run`)
- [examples/12_xor_manual_backprop.ty](examples/12_xor_manual_backprop.ty) — 2-layer XOR MLP with manual backprop written in pure Tysor (`--run`)
- [examples/13_structs.ty](examples/13_structs.ty) — data `struct`s with named/default fields, nested mutation, and copy semantics (`--run`)
- [examples/14_enums.ty](examples/14_enums.ty) — simple named-variant `enum`s with structs and `if`/`elif` (`--run`)
- [examples/15_struct_enum_ml_state.ty](examples/15_struct_enum_ml_state.ty) — ML training loop tracking weights and split/optimizer enums in structs (`--run`)
- [examples/16_tysor_lexer.ty](examples/16_tysor_lexer.ty) — experimental indentation-aware Tysor lexer written in Tysor itself (`--run`)

---

## Editor Support

Syntax highlighting for `.ty` files lives in [editors/vscode-tysor](editors/vscode-tysor). Link it into VS Code, Antigravity, or Cursor and reload the window:

```bash
ln -s "$(pwd)/editors/vscode-tysor" ~/.vscode/extensions/tysor
# or ~/.antigravity/extensions/tysor / ~/.cursor/extensions/tysor
```

---

## Repository Layout

```text
core/          diagnostics, arena allocator, source spans
frontend/      lexer, parser, semantic analyzer, op registry
ir/            frontend IR, graph IR, execution plan scheduler
runtime/       tensor storage, runtime utils, training loop
backend/cpu/   CPU forward/backward kernels and control-flow evaluator
backend/metal/ Metal executor and kernel dispatch
cli/           CLI driver and pipeline runner
tests/         13 unit, smoke, and end-to-end CLI/examples test suites (meson test -C build)
bench/         runtime microbenchmarks (./build/cpptysor_runtime_bench)
examples/      runnable .ty programs (01..16) + llama_sketch.ty
docs/          language reference ([language.md](docs/language.md)), architecture ([architecture.md](docs/architecture.md)), and per-folder docs ([core](docs/core.md), [frontend](docs/frontend.md), [ir](docs/ir.md), [runtime](docs/runtime.md), [backend](docs/backend.md), [cli](docs/cli.md))
editors/       VS Code / Antigravity / Cursor syntax extension
```

---

## Current Limits

- Codebase uses **C++17** (no C++20-only APIs).
- Runtime tensors are backed by `float32` storage; dtype annotations act primarily as metadata.
- Control flow (`if`/`elif`/`else`, `loop`/`break`), `struct`, `enum`, lists, and string utilities run on the host CPU (`--run`), while `--backward`, `--train`, and Metal require straight-line tensor functions.
- Recursive function calls, module `import`s, and subscript indexing (`x[i]`) are not yet supported (strings/lists currently use `len`, `char_at`, `substr`, `int_to_str`, `list_get`, `list_append`, `list_pop`).
- Training runs locally on CPU without external dataset loaders or checkpoint saving yet.
- PyTorch, CUDA, and ROCm backends are planned/stubbed in capability enums only.
