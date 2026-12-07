# `cli/` — Command-Line Parsing, Pipeline Driver & Entry Dispatch

`cli/` implements the `tysor` executable: parsing flags, running the 6 compiler stages, printing debug dumps, and routing `--run`, `--backward`, and `--train` to the right backend.

## Files

| File | Purpose |
| :--- | :--- |
| [main.cpp](../cli/main.cpp) | Process entrypoint converting `argv[1..argc-1]` into `std::vector<std::string>` and calling `run_cli` |
| [cli_args.h](../cli/cli_args.h), [cli_args.cpp](../cli/cli_args.cpp) | `CliOptions`, `usage()`, `--backend` & repeatable `--shape` parsing |
| [cli_pipeline.h](../cli/cli_pipeline.h), [cli_pipeline.cpp](../cli/cli_pipeline.cpp) | `CompiledProgram`, 6-stage `compile_source`, bootstrap/compile summaries, `--tokens`..`--plan` dump formatting |
| [cli_driver.h](../cli/cli_driver.h), [cli_driver.cpp](../cli/cli_driver.cpp) | `run_cli`, standalone flags (`--help`, `--version`, `--metal-device`), file loading, `run_entry_function`, action dispatch |

---

## 1. CLI Argument Parsing (`cli_args.h`, `cli_args.cpp`)

`parse_cli(raw_args)` populates `CliOptions`:

- **Input:** Expects a single positional `<file.ty>` (`input_path`).
- **Actions & defaults:** `--run`, `--backward`, `--train`, plus unimplemented codegen flags `--emit-metal`, `--emit-pytorch`, `--emit-cuda`. If no action or inspect flag (`--tokens`, `--ast`, `--semantics`, `--ir`, `--graph`, `--plan`, `--emit-*`) is given, `options.run` defaults to `true`.
- **Inspect flags:** `--tokens`, `--ast`, `--semantics`, `--ir`, `--graph`, `--plan`, `--print-pipeline`, `-v`/`--verbose`.
- **Configuration flags:**
  - `--entry <name>` (default `"model"`).
  - `--backend <host|metal|pytorch|cuda|rocm>` (`host`/`Host`/`cpu` map to `BackendKind::Host`; sets `backend_overridden = true`).
  - `--shape <name=dim1xdim2...>` (`parse_shape_spec`): repeatable; enforces `errno != ERANGE`, `value > 0`, and cumulative element count within `SIZE_MAX / sizeof(float)`.

---

## 2. Compilation Pipeline (`cli_pipeline.h`, `cli_pipeline.cpp`)

`compile_source(source, options)` drives compilation and fills `CompiledProgram`:

1. **Lexing:** `tokenizeWithDiagnostic(source)` (fills `token_dump` if `--tokens`).
2. **Parsing:** `Parser(compiled.tokens).parseProgram()` (fills `ast_dump` if `--ast`).
3. **Semantic Analysis:** `SemanticAnalyzer().analyzeWithInfo(compiled.program)` (fills `semantics_dump` if `--semantics`).
4. **Frontend Lowering:** `FrontendLowerer(compiled.program, compiled.semantic_info).lower()` (fills `ir_dump` if `--ir`).
5. **Graph IR:** Built when `options.graph || options.plan || options.run || options.backward || options.train` via `buildGraphModule(compiled.lowered)` (fills `graph_dump` if `--graph`).
6. **Scheduling:** Scheduled in-place when `options.plan || options.run || options.backward || options.train` via `scheduleGraphModule(std::move(*compiled.graph), options.backend)` (fills `plan_dump` if `--plan`).

---

## 3. Driver Flow & Entry Dispatch (`cli_driver.cpp`)

`run_cli(raw_args)` runs in three phases:

1. **Built-in standalone commands (`handle_builtin_command`):** Empty args or `-h`/`--help` print `usage()` (exit `0`), `-V`/`--version` prints `"cpptysor 0.1.0"` (exit `0`), `--metal-device` calls `probe_native_metal_device()`.
2. **Option parsing (`parse_or_report`):** Prints usage and returns exit code `2` on invalid flags.
3. **Program execution (`run_program`):**
   - Reads source from disk (`read_source_file`, `CliFileError` on failure -> exit `1`).
   - Prints bootstrap summary (when `-v` or inspect flags are active), compiles via `compile_source` (rendering source-span carets on errors via `fail_with_diagnostic`), prints compile summary/dumps, and rejects `--emit-*` flags (`unsupported_requested_actions`).
   - **`--run` (`run_entry_function`):**
     - Looks up `options.entry` in `compiled.graph` (`find_graph`).
     - **Dual-runtime routing:** If `entry_graph == nullptr && options.backend == BackendKind::Host` and `options.entry` exists in `compiled.lowered.layers` or `compiled.lowered.functions`, routes execution to `execute_frontend_module` (`FrontendInterpreter`); if `options.backend == BackendKind::Metal`, calls `execute_metal_graph_module`; otherwise calls `execute_graph_module`.
     - Prints single returned runtime value (or succeeds silently if the entry returns `None`).
   - **`--backward`:** Calls `run_backward_graph_module`.
   - **`--train`:** Calls `run_train_graph_module`.
   - **`--print-pipeline`:** Prints `pipeline=lexer->parser->semantic->frontend_ir->graph_ir->runtime`.
