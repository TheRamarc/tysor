# `core/` — Source Locations, Arena Allocation & Diagnostics

`core/` provides foundational utilities shared across every stage of `cpptysor` (`tysor_frontend` in [meson.build](../meson.build)).

## Files

| File | Purpose |
| :--- | :--- |
| [source.h](../core/source.h) | 1-indexed `SourceSpan` (`line`, `column`) and `BackendKind` (`Host`, `Metal`, `PyTorch`, `Cuda`, `Rocm`) |
| [arena.h](../core/arena.h), [arena.cpp](../core/arena.cpp) | Fixed-block bump `Arena` allocator used for AST and printed IR expression nodes |
| [diagnostic.h](../core/diagnostic.h), [diagnostic.cpp](../core/diagnostic.cpp) | `Diagnostic`, `DiagnosticCode`, source-line caret formatting, and `TYSOR_*` error macros |

---

## How `Arena` Works (`arena.h`, `arena.cpp`)

`Arena` is a non-copyable, non-movable bump-pointer allocator backed by a `std::vector<Block>` of `std::unique_ptr<char[]>` buffers (default `blockSize = 64 * 1024` bytes):

1. `Arena(blockSize)` allocates one initial block immediately.
2. `allocate<T>(args...)` calls `allocateBytes(sizeof(T), alignof(T))` and placement-news `T` into the aligned slot.
3. `allocateBytes(size, alignment)` computes alignment padding for the current block tail. If `used + padding + size > currentBlock.size`, it allocates a new block of `std::max(blockSize_, size + alignment)` bytes, aligns from the start of the new block, and returns the slot.
4. **Destructor contract:** `Arena::~Arena() = default;` frees the backing `char[]` blocks when the `Arena` goes out of scope without running `~T()` on individual nodes. Keep `Arena` instances scoped to the compilation or formatting pass that owns them.

---

## How `Diagnostic` Works (`diagnostic.h`, `diagnostic.cpp`)

Instead of throwing exceptions across subsystem boundaries, compiler and runtime functions return `std::variant<T, Diagnostic>` or `std::optional<Diagnostic>`.

### Diagnostic Codes

| `DiagnosticCode` | Code | Stage (`getDiagnosticStageString`) | Label (`stageLabel`) |
| :--- | :--- | :--- | :--- |
| `LexerError` | `L0001` | `lexer` | `Lexer` |
| `ParserError` | `P0001` | `parser` | `Parser` |
| `SemanticError` | `S0001` | `semantic` | `Semantic` |
| `FrontendIrError` | `F0001` | `frontend_ir` | `Frontend IR` |
| `GraphIrError` | `G0001` | `graph_ir` | `Graph IR` |
| `BackendError` | `B0001` | `backend` | `Backend` |
| `RuntimeError` | `R0001` | `runtime` | `Runtime` |
| `RuntimeExecutionError` | `R0002` | `runtime` | `Runtime` |
| `RuntimeBackwardError` | `R0003` | `runtime` | `Runtime` |
| `RuntimeTrainError` | `R0004` | `runtime` | `Runtime` |
| `CliError` | `C0001` | `cli` | `CLI` |
| `CliFileError` | `C0002` | `cli` | `CLI` |
| `CliArgsError` | `C0003` | `cli` | `CLI` |
| `TestError` | `T0001` | `test` | `Test` |

### Builders, Formatting & Macros
- **Factories:** `Diagnostic::error`, `Diagnostic::warning`, `Diagnostic::note` (tagged `[[nodiscard]]`), plus fluent copy helpers `withSpan(line, column)`, `withSourceSpan(SourceSpan)`, and `withHelp(helpText)`.
- **Source rendering:** `formatWithSource(path, source)` extracts the 1-indexed source line, strips any trailing `\r`, renders a caret (`^`) preserving leading tabs, and prints any optional `help` line.
- **Propagation macros:** `TYSOR_RETURN_IF_ERROR(expr)` returns early from functions returning `std::optional<Diagnostic>`; `TYSOR_ASSIGN_OR_RETURN(lhs, expr)` unwraps a `std::variant<T, Diagnostic>` or propagates its `Diagnostic`.
