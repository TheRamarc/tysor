# Contributing to cpptysor

Thanks for contributing to `cpptysor`. Before starting larger changes, read **[docs/architecture.md](docs/architecture.md)** for the compiler/runtime design and **[docs/language.md](docs/language.md)** for language semantics.

---

## Development Setup

### Requirements
- **C++17** compiler (Clang, GCC, or MSVC)
- **Meson** and **Ninja**
- **macOS (Apple Metal):** Apple `Foundation` and `Metal` frameworks plus `metal_bridge.mm` (resolved by [meson.build](meson.build) from `backend/metal/`, `../native/`, or `../tysor/native/`)

### Debug & Release Builds

```bash
# Debug build
meson setup build --buildtype=debug
meson compile -C build
meson test -C build

# Release build
meson setup build_release --buildtype=release
meson compile -C build_release
meson test -C build_release
```

### Sanitizer Build (Recommended for Memory/UB Checks)

```bash
meson setup build_asan --buildtype=debug -Db_sanitize=address,undefined
meson compile -C build_asan
meson test -C build_asan
```

### Running Individual Test Suites & Benchmarks

Meson registers 13 test suites in [meson.build](meson.build):
- `lexer_smoke`, `cli_smoke`, `parser_smoke`, `semantic_smoke`
- `frontend_ir_smoke`, `graph_ir_smoke`, `ops_smoke`, `execution_plan_smoke`
- `graph_executor_smoke`, `backward_smoke`, `train_smoke`, `metal_executor_smoke`
- `e2e_cli_examples`

Run a single suite or inspect verbose output:

```bash
meson test -C build graph_executor_smoke -v
```

Run runtime benchmarks:

```bash
./build_release/cpptysor_runtime_bench
```

---

## Code & Documentation Conventions

- **C++17 only:** Keep headers and sources portable within `cpp_std=c++17` (`warning_level=3`, clean build with zero new warnings).
- **Coding style:** Follow [CODESTYLE.md](CODESTYLE.md) for naming, headers, and structure. Match surrounding local conventions when touching existing subsystems.
- **Diagnostics over exceptions:** Propagate user/runtime errors via `std::variant<T, Diagnostic>` / `std::optional<Diagnostic>` (`core/diagnostic.h`) rather than throwing exceptions across module boundaries.
- **Bounds & overflow checks:** Always validate tensor dimensions and element counts with `checked_num_elements(ShapeView)` (`runtime/runtime_tensor.h`) before allocating buffers or dispatching CPU/Metal kernels.
- **Where to document what:**
  - **Public APIs & invariants** (ownership, preconditions, nullability, error returns): put Doxygen-style comments directly in `.h` files.
  - **Non-obvious implementation logic** (math formulas, ordering requirements, tricky edge cases): put brief "why" comments in `.cpp` files.
  - **Architecture, pipeline changes & new ops:** update [docs/architecture.md](docs/architecture.md) and [docs/language.md](docs/language.md) when adding language features or pipeline stages.

---

## Pull Request Checklist

1. Compile cleanly under debug/release (`meson compile -C build`).
2. Add or update unit/regression tests in `tests/` (and runnable examples in `examples/` + `tests/e2e_cli_examples.cpp` for user-facing language features).
3. Verify all 13 Meson test suites pass (`meson test -C build`).
4. On macOS with Metal hardware, verify `./build/cpptysor_metal_executor_smoke` passes if Metal dispatch or shaders changed.
5. Update [README.md](README.md), [docs/language.md](docs/language.md), or [docs/architecture.md](docs/architecture.md) if CLI flags, syntax, or compiler architecture changed.
