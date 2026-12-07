<div align="center">

<img alt="tysor logo" src="docs/logo_tysor.webp" width="420">

Tysor (`cpptysor`): A C++17 tensor language, graph compiler, and runtime built from scratch.

<h3>

[Language Reference](docs/language.md) | [Architecture](docs/architecture.md) | [Examples](examples/) | [Contributing](CONTRIBUTING.md)

</h3>

</div>

---

Tysor is a self-contained C++17 deep-learning compiler and runtime for `.ty` programs:

- **Python-like language** with indentation blocks, `struct`, `enum`, `layer`, `fn`, and `config`
- **Multi-stage IR & compiler** (`lexer -> parser -> semantic -> frontend IR -> graph IR -> plan`)
- **Dual host runtime** (pooled tensor Graph executor + control-flow `FrontendInterpreter`) with reverse-mode autodiff (`--backward`) and SGD / Adam / AdamW training (`--train`)
- **Native Apple Metal backend** (`--backend metal`) compiling embedded MSL shaders

It takes inspiration from PyTorch (readable model definitions and autograd), JAX (functional transforms and IR-based graphs), and tinygrad (staying small enough to read every pass end-to-end in C++17).

---

## How Tysor compares

**PyTorch**

- ✅ Familiar layers (`linear`, `Embedding`, `RMSNorm`, `SiLU`, `Softmax`), `cross_entropy`, and optimizers (`sgd`, `adam`, `adamw`).
- ✅ Automatic gradients (`--backward`) and declarative training loops (`--train` via `config model`).
- 🔁 No Python runtime dependency: the entire lexer, type checker, IR pipeline, and executor run natively in C++17.

**tinygrad**

- ✅ Inspectable compilation stages and explicit execution scheduling over small tensor primitives.
- ✅ Operator fusion (`matmul` + `relu` → `MatmulRelu`) and workspace buffer pooling on host.
- 🔁 Combines a statically typed `.ty` frontend language (`struct`, `enum`, `->` pipelines) with CPU and Metal execution rather than a Python EDSL.

---

### Pipeline inspection & fusion

See every compiler stage—from tokens and AST up to lowered IR, tensor graph, and scheduled host/device steps—from the CLI:

```sh
./build/tysor examples/02_tensors_and_ops.ty --graph --plan --verbose
```

Swap `--tokens`, `--ast`, `--semantics`, `--ir`, or `--print-pipeline` to inspect any pass, or run host tensor inference with `matmul` + `relu` fusion automatically enabled under `--run`.

### Neural networks

Define layers with `layer`, chain transforms with `->`, declare hyperparameters in `config`, and train directly with `--train`:

```tysor
layer model(): tensor[float32]:
  x = tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
  target = tensor([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0], [1.0, 0.0]])
  fc1 = linear(2, 8, true)
  fc2 = linear(8, 2, true)
  hidden = fc1(x) -> Tanh()
  logits = fc2(hidden)
  loss = cross_entropy(logits, target)
  return loss

config model:
  optimizer = "sgd"
  lr = 0.2
  iteration = 50
  objective = loss
```

```sh
./build/tysor examples/04_xor_mlp_training.ty --train
```

See [examples/01..16](examples/) (including `examples/06_transformer_ops.ty` for RoPE, GQA, and RMSNorm, and `examples/15_struct_enum_ml_state.ty` / `examples/16_tysor_lexer.ty` for host control-flow programs).

---

## Backends

Tysor currently supports:

- [x] [Host CPU](backend/cpu/) (scheduled Graph executor, `FrontendInterpreter`, reverse-mode autodiff, and SGD/Adam/AdamW `--train`)
- [x] [Apple Metal](backend/metal/) (embedded MSL compute shaders for `--run --backend metal` on macOS)
- [ ] PyTorch / CUDA / ROCm (reserved in `BackendKind`; `--emit-*` flags not implemented yet)

Probe native Apple Metal device availability with:

```sh
./build/tysor --metal-device
```

---

## Installation & Build

Requirements: **Meson**, **Ninja**, and a **C++17** compiler (on macOS, `meson.build` links Apple `Foundation`/`Metal` and resolves `metal_bridge.mm`).

```sh
git clone https://github.com/TheRamarc/tysor.git
cd tysor
meson setup build --buildtype=release
meson compile -C build
meson test -C build
```

For debug builds and ASan/UBSan checks, see [CONTRIBUTING.md](CONTRIBUTING.md).

---

## Documentation

- **[Language Reference](docs/language.md)** — `.ty` syntax, types, `->` pipelines, structs, enums, control flow, and built-in ops
- **[Architecture Guide](docs/architecture.md)** — end-to-end compilation pipeline, dual host execution model, and how to add new ops
- **Folder Internals (`docs/`):**
  - [`core/`](docs/core.md) — `SourceSpan`, bump `Arena`, `DiagnosticCode` & error macros
  - [`frontend/`](docs/frontend.md) — `Lexer`, `OpRegistry`, recursive-descent `Parser`, 7-pass `SemanticAnalyzer`
  - [`ir/`](docs/ir.md) — `FrontendLowerer`, constant folding, `GraphBuilder`, parameter & shape inference, `scheduleGraphModule`
  - [`runtime/`](docs/runtime.md) — 64-byte aligned CoW `TensorData`, `RuntimeTensorWorkspace` pool, `train_executor`
  - [`backend/`](docs/backend.md) — CPU Graph forward, `FrontendInterpreter`, CPU kernels, reverse-mode autograd, Metal GPU & MSL shaders
  - [`cli/`](docs/cli.md) — `parse_cli` / `--shape`, `compile_source`, and `run_entry_function` routing
- **Editor Syntax Extension:** link [editors/vscode-tysor](editors/vscode-tysor) into `~/.vscode/extensions/tysor` (or Cursor / Antigravity) for `.ty` highlighting.

---

### Quick example comparing Tysor to PyTorch

```tysor
# Tysor: run `./build/tysor model.ty --backward --shape x=2x3`
layer model(x: tensor[float32]): tensor[float32]:
  y = rms_norm(x, 3)
  loss = sum(y * x)
  return loss

config model:
  objective = loss
```

The equivalent in PyTorch:

```python
import torch

x = torch.randn(2, 3, requires_grad=True)
y = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-5)
loss = (y * x).sum()
loss.backward()

print(x.grad)
```

---

## Contributing

Bug fixes (with regression tests), bounds/safety hardening, kernel speedups, and new op/backend implementations are welcome. See **[CONTRIBUTING.md](CONTRIBUTING.md)** and **[CODESTYLE.md](CODESTYLE.md)** for full conventions.

Key rules:

- Keep everything **C++17** cleanly with zero new warnings under `warning_level=3`.
- Propagate compiler/runtime failures through `Diagnostic` (`std::variant<T, Diagnostic>`) rather than throwing exceptions across module boundaries.
- Validate shapes and indices with `checked_num_elements(ShapeView)` before buffer allocation or kernel dispatch.
- Every bug fix or new feature should include tests across the relevant suites (`tests/`).

### Running tests

Run all 13 unit, smoke, and end-to-end CLI test suites:

```sh
meson test -C build
```

Run a single suite or the runtime microbenchmarks:

```sh
meson test -C build graph_executor_smoke -v
./build/cpptysor_runtime_bench
```
