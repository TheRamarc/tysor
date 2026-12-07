# `frontend/` — Lexing, Ops Registry, Parsing & Semantic Analysis

`frontend/` turns raw `.ty` source text into a type-checked AST (`Program`) plus resolved symbol/expression tables (`SemanticInfo`). All files compile into `tysor_frontend`.

## Files

| File | Purpose |
| :--- | :--- |
| [lexer.h](../frontend/lexer.h), [lexer.cpp](../frontend/lexer.cpp) | Indentation-sensitive tokenizer producing `Token` (`TokenType` + `TokenValue`) |
| [ops.h](../frontend/ops.h), [ops.cpp](../frontend/ops.cpp) | Central `OpRegistry` (`OpId`, builtin signatures, type inference, backend plan flags) |
| [parser.h](../frontend/parser.h), [parser_internal.h](../frontend/parser_internal.h), [parser.cpp](../frontend/parser.cpp), [parser_ast.cpp](../frontend/parser_ast.cpp), [parser_expr.cpp](../frontend/parser_expr.cpp) | Recursive-descent AST builder (`Program`, `ExprKind`, `StmtKind`, `Type`) and AST printers |
| [semantic_analyzer.h](../frontend/semantic_analyzer.h), [semantic_internal.h](../frontend/semantic_internal.h), [semantic_analyzer.cpp](../frontend/semantic_analyzer.cpp), [semantic_config.cpp](../frontend/semantic_config.cpp), [semantic_expr.cpp](../frontend/semantic_expr.cpp) | Multi-pass type checker, cycle/shadowing checks, train config validator, `SemanticInfo` output |

---

## 1. Lexer (`lexer.h`, `lexer.cpp`)

`tokenizeWithDiagnostic(source)` produces `std::variant<std::vector<Token>, Diagnostic>`:

- **Token categories:**
  - **Keywords (22):** `return`, `int`, `float`, `str`, `bool`, `tensor`, `tuple`, `list`, `true`, `false`, `callable`, `layer`, `fn`, `config`, `struct`, `enum`, `if`, `elif`, `else`, `loop`, `to`, `break` (note: `None` lexes as `TokenType::Ident` with string `"None"`).
  - **Literals & Identifiers:** `IntLit` (`std::stoll`), `FloatLit` (`std::stod`), `StringLit`, `Ident`.
  - **Operators & Punctuation:** `+`, `-`, `*`, `/`, `//`, `==`, `!=`, `<`, `>`, `<=`, `>=`, `&`, `&&`, `||`, `!`, `=`, `#`, `_`, `(`, `)`, `[`, `]`, `;`, `:`, `,`, `.`, `..`, `|`, `->`, `*=`.
  - **Layout tokens:** `Indent`, `Dedent`, `Newline`, `Eof`.
- **Indentation & continuation rules:**
  - Maintains `indent_stack = {0}` and `paren_level`.
  - Spaces add `+1`; tabs snap to the next 8-space stop (`(indent / 8 + 1) * 8`).
  - Empty lines, `#` comments, lines inside `(...)`/`[...]` (`paren_level > 0`), and lines starting with `->` skip indentation changes; `\n` followed by optional whitespace and `->` suppresses `TokenType::Newline` so multi-line `->` pipelines stay joined.
  - Increasing indent pushes and emits `Indent`; decreasing indent pops and emits `Dedent`s (failing with `LexerError` if it misses a previous stack stop); EOF emits remaining `Dedent`s before `Eof`.
- **Strings & numbers:** Double-quoted strings support `\n`, `\t`, `\r`, `\\`, `\"` (unescaped newlines or EOF fail). Numbers with `.` or `e`/`E` parse as `FloatLit`; plain digits parse as `IntLit`.

---

## 2. Op Registry (`ops.h`, `ops.cpp`)

`OpRegistry::instance()` is the single source of truth for built-in ops across semantic analysis, IR lowering, and graph scheduling:

- **37 `OpId` entries grouped by `OpCategory`:**
  - **`LayerCtor` (`isCallableLibraryOp = true`):** `Linear` (`linear`, 1–3 args), `Embedding` (`Embedding`, 2 args).
  - **`Activation` (`isCallableLibraryOp = true`):** `Silu` (`SiLU`), `Gelu` (`GELU`), `Tanh` (`Tanh`), `Sigmoid` (`Sigmoid`), `Softmax` (`Softmax`), `RmsNorm` (`RMSNorm`, `planSupported = false`), `Dropout` (`Dropout`, 1 `float` arg).
  - **`Primitive` (`isPrimitiveTensorOp = true`):** `Matmul` (`matmul`), `Relu` (`relu`), `Scale` (`scale`), plus `MatmulRelu` (`OpId` used by host graph fusion).
  - **`LibraryOp`:** `Tensor`, `Zeros`, `Ones`, `Randn`, `RmsNormCall` (`rms_norm`), `CrossEntropy` (`cross_entropy`), `Rope` (`rope`), `Reshape` (`reshape`), `Transpose` (`transpose`), `Sum` (`sum`), `Mean` (`mean`), `Sqrt` (`sqrt`), `Rsqrt` (`rsqrt`), `CausalMask` (`causal_mask`), `FlattenHeads` (`flatten_heads`), `RepeatKv` (`repeat_kv`).
  - **`Utility` (`planSupported = false`, except `Print`):** `Print`, `Len`, `CharAt`, `Substr`, `IntToStr`, `ListGet`, `ListAppend`, `ListPop`.
- **`inferResultType`:** Propagates tensor dtype/rank onto `callableReturn` or tensor outputs, derives rank `argTypes.size()` for `zeros`/`ones`/`randn`, rank `1` for `sum`/`mean`, preserves element types for list utilities, and clears stale shape metadata for `reshape`.

---

## 3. Parser & AST (`parser.h`, `parser.cpp`, `parser_ast.cpp`, `parser_expr.cpp`)

`Parser` consumes tokens and allocates expression nodes (`ExprPtr = Expr*`) inside `Arena` (moved into `Program::arena` at completion) while assigning sequential `nodeId`s for semantic lookup maps.

- **Top-level parsing (`parseProgram`):** Dispatches `layer`, `fn`, `config`, `struct`, `enum`, and top-level `globals` (`VarDecl` / `AssignStmt`).
- **Statements (`StmtKind`, 9 variants):** `ReturnStmt` (bare `return` yields `IdentifierExpr{"None"}`), `ExprStmt`, `VarDecl`, `AssignStmt`, `FieldAssignStmt`, `ScopeStmt`, `IfStmt` (`if`/`elif`/`else`), `LoopStmt` (`loop:`, `loop cond:`, `loop a to b:`, `loop i = a to b:`), `BreakStmt`.
- **Expressions (`ExprKind`, 13 variants) & precedence (`parser_expr.cpp`):**
  1. Tuple (`a, b`)
  2. Ternary conditional (`a if cond else b`, right-associative)
  3. Pipeline (`lhs -> stage1 -> stage2` as `ArrowExpr`, checking `count_stage_sites(*rhs) == 1`)
  4. Logical OR (`||`) -> Logical AND (`&&`) -> Comparisons (`==`, `!=`, `<`, `>`, `<=`, `>=`)
  5. Additive (`+`, `-`) -> Multiplicative (`*`, `/`, `//`) -> Unary (`!`, `-`) -> Member access (`.`)
  6. Primary (literals, calls with positional/named `name: expr` args, identifiers, parenthesized exprs, list literals) + postfix `[n]` (`RepeatExpr` directly after `CallExpr`).
- **Type annotations (`parseType`):** Requires explicit integer/float widths (`int16`/`int32`/`int64`, `float16`/`float32`/`float64`), supports `bool`, `str`, `callable`, `None`, struct/enum names, `[T]` / `list[T]`, `(T1, ...)` / `tuple[T1, ...]`, and `tensor[dtype]` / `tensor[dtype, shape]`. `derive_rank_from_shape_expr` infers rank from slice notation such as `[0:3]`.

---

## 4. Semantic Analyzer (`semantic_analyzer.*`, `semantic_config.cpp`, `semantic_expr.cpp`)

`SemanticAnalyzer::analyzeWithInfo(program)` runs 7 ordered stages and produces `SemanticInfo`:

1. **`registerBuiltins`:** Seeds `functions_` and `BuiltinFunction` symbols from `allBuiltinSignatures()`.
2. **`collectConfigs`:** Validates config field types and duplicates; if untyped training keys (`optimizer`, `lr`, `learningRate`, `objective`, `iteration`, `backend`, `target`, `device`, `subtrain`) are present, runs `validateTrainConfig` (checking equal tuple variant lengths and resolving `objective` identifiers against `model` symbols).
3. **`collectEnums`:** Registers enum declarations and checks variant uniqueness / name conflicts.
4. **`collectStructs`:** 4 mini-passes — register names, validate field types (resolving `Struct` vs `Enum`), type-check field default expressions, and run DFS cycle detection across `Struct`/`Tuple`/`List` fields to reject recursive structs.
5. **`collectLayers` & `collectFunctions`:** Registers signatures and computes `[minArity, maxArity]` from default parameters.
6. **Body & statement analysis:** Analyzes `globals`, `layers`, and `functions` under a lexical scope stack (`scopes_`, inner shadows outer).

### Key Semantic Rules & Output
- **Call context restriction:** `fn` callables cannot invoke `layer`s or `Callable`-producing layer constructors (`ensureCallAllowed`, `analyzeArrowCall`).
- **Numeric inference:** Untyped literals constrained in declarations resolve default unconstrained widths via `default_unconstrained_numeric_type` (`int` -> `int32`, `float` -> `float64`); binary ops merge tensor/scalar types consistently.
- **Control flow & returns:** Conditions require `Bool` (or `Unknown`), range bounds require `Int`, `break` requires `loopDepth_ > 0`, and missing return statements infer `None` only if the declared return type is `Unknown` or `None`.
- **`. ` Member Resolution:** Checks `Config.field` accesses, `Enum.Variant` ordinals (skipped if a local variable shadows the enum name via `findVar`), and `Struct.field` reads/writes (`FieldAssignStmt` forbids assigning to `config` fields).
- **`SemanticInfo`:** Stores resolved metadata (`symbols`, `exprs`, `identifiers`, `assignments`, `configFieldAccesses`, `enumAccesses`, `declarations`, `calls`) indexed by AST `nodeId` (with source-span fallback) so `FrontendLowerer` can lower without re-running name/type resolution.
