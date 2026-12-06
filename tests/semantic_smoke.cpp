#include "lexer.h"
#include "parser.h"
#include "semantic_analyzer.h"

#include <algorithm>
#include <iostream>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace {

std::variant<Program, Diagnostic> parseProgram(const std::string& source) {
    TokenizeResult tokenized = tokenizeWithDiagnostic(source);
    if (const auto* diagnostic = std::get_if<Diagnostic>(&tokenized)) {
        return *diagnostic;
    }

    Parser parser(std::get<std::vector<Token>>(std::move(tokenized)));
    ParseResult parsed = parser.parseProgram();
    if (const auto* diagnostic = std::get_if<Diagnostic>(&parsed)) {
        return *diagnostic;
    }
    return std::get<Program>(std::move(parsed));
}

bool analyze_ok(const std::string& name, const std::string& source, std::size_t min_calls) {
    auto parsed = parseProgram(source);
    if (const auto* diagnostic = std::get_if<Diagnostic>(&parsed)) {
        std::cerr << name << ": parse failed: " << diagnostic->toString() << '\n';
        return false;
    }

    SemanticAnalyzer analyzer;
    SemanticResult result = analyzer.analyzeWithInfo(std::get<Program>(parsed));
    if (const auto* diagnostic = std::get_if<Diagnostic>(&result)) {
        std::cerr << name << ": semantic analysis failed: " << diagnostic->toString() << '\n';
        return false;
    }

    const SemanticInfo& info = std::get<SemanticInfo>(result);
    if (info.calls.size() < min_calls) {
        std::cerr << name << ": expected at least " << min_calls << " call(s), saw "
                  << info.calls.size() << '\n';
        return false;
    }
    return true;
}

bool analyze_fails(const std::string& name, const std::string& source, const std::string& expected) {
    auto parsed = parseProgram(source);
    if (const auto* diagnostic = std::get_if<Diagnostic>(&parsed)) {
        std::cerr << name << ": parse failed before semantic check: " << diagnostic->toString()
                  << '\n';
        return false;
    }

    SemanticAnalyzer analyzer;
    SemanticResult result = analyzer.analyzeWithInfo(std::get<Program>(parsed));
    const auto* diagnostic = std::get_if<Diagnostic>(&result);
    if (diagnostic == nullptr) {
        std::cerr << name << ": semantic analysis unexpectedly succeeded\n";
        return false;
    }
    if (diagnostic->message.find(expected) == std::string::npos) {
        std::cerr << name << ": wrong semantic diagnostic\n";
        std::cerr << "expected: " << expected << '\n';
        std::cerr << diagnostic->toString() << '\n';
        return false;
    }
    return true;
}

bool semantic_info_records_core_facts() {
    auto parsed = parseProgram(
        "config settings:\n"
        "  depth: int32 = 2\n"
        "\n"
        "global_step = 0\n"
        "\n"
        "layer model(x: tensor[float16], w: tensor[float16]): tensor[float16]:\n"
        "  y = matmul(x, w)\n"
        "  y = relu(y)\n"
        "  z = settings.depth\n"
        "  return y\n"
    );
    if (const auto* diagnostic = std::get_if<Diagnostic>(&parsed)) {
        std::cerr << "semantic-info-core: parse failed: " << diagnostic->toString() << '\n';
        return false;
    }

    SemanticAnalyzer analyzer;
    SemanticResult result = analyzer.analyzeWithInfo(std::get<Program>(parsed));
    if (const auto* diagnostic = std::get_if<Diagnostic>(&result)) {
        std::cerr << "semantic-info-core: analysis failed: " << diagnostic->toString() << '\n';
        return false;
    }

    const SemanticInfo& info = std::get<SemanticInfo>(result);
    const auto has_symbol = [&](const std::string& name, SemanticSymbolKind kind) {
        return std::any_of(info.symbols.begin(), info.symbols.end(), [&](const SemanticSymbol& symbol) {
            return symbol.name == name && symbol.kind == kind;
        });
    };
    const auto has_call = [&](const std::string& callee, SemanticCallTargetKind target) {
        return std::any_of(info.calls.begin(), info.calls.end(), [&](const SemanticCallInfo& call) {
            return call.callee == callee && call.target == target;
        });
    };
    const auto has_config_access = std::any_of(
        info.configFieldAccesses.begin(),
        info.configFieldAccesses.end(),
        [](const SemanticConfigFieldAccessInfo& access) {
            return access.configName == "settings" && access.fieldName == "depth" &&
                   access.fieldType.base == TypeBase::Int;
        }
    );
    const auto has_assignment = std::any_of(
        info.assignments.begin(),
        info.assignments.end(),
        [](const SemanticAssignmentInfo& assignment) {
            return assignment.targetName == "y" && assignment.targetType.base == TypeBase::Tensor;
        }
    );

    if (!has_symbol("matmul", SemanticSymbolKind::BuiltinFunction) ||
        !has_symbol("settings", SemanticSymbolKind::Config) ||
        !has_symbol("global_step", SemanticSymbolKind::Global) ||
        !has_symbol("x", SemanticSymbolKind::Parameter) ||
        !has_symbol("y", SemanticSymbolKind::Local) ||
        !has_call("matmul", SemanticCallTargetKind::BuiltinFunction) ||
        !has_call("relu", SemanticCallTargetKind::BuiltinFunction) ||
        !has_config_access || !has_assignment) {
        std::cerr << "semantic-info-core: semantic info missed an expected fact\n";
        return false;
    }
    return true;
}

} // namespace

int main() {
    const std::vector<bool> checks = {
        semantic_info_records_core_facts(),
        analyze_ok(
            "matmul-relu",
            "layer model(x: tensor[float16], w: tensor[float16]): tensor[float16]:\n"
            "  y = matmul(x, w)\n"
            "  return relu(y)\n",
            2
        ),
        analyze_ok(
            "arrow-repeat",
            "layer model(x: tensor[float16]): tensor[float16]:\n"
            "  return x -> relu()[2] * 2\n",
            1
        ),

        analyze_ok(
            "explicit-none-return",
            "layer model(): None:\n"
            "  print(\"hi\")\n",
            1
        ),
        analyze_ok(
            "implicit-none-return",
            "fn log_msg():\n"
            "  print(\"hi\")\n"
            "\n"
            "layer model():\n"
            "  log_msg()\n",
            2
        ),
        analyze_ok(
            "bare-return-in-none",
            "fn log_msg(): None:\n"
            "  print(\"hi\")\n"
            "  return\n",
            1
        ),
        analyze_ok(
            "loop-forms-valid",
            "layer model(): int32:\n"
            "  sum = 0\n"
            "  loop i = 1 to 5:\n"
            "    sum = sum + i\n"
            "  loop 0 to 3:\n"
            "    sum = sum + 1\n"
            "  flag = true\n"
            "  loop flag:\n"
            "    flag = false\n"
            "    break\n"
            "  loop:\n"
            "    break\n"
            "  return sum\n",
            0
        ),
        analyze_fails(
            "break-outside-loop",
            "layer model():\n"
            "  break\n",
            "'break' is only valid inside a loop"
        ),
        analyze_fails(
            "loop-non-bool-condition",
            "layer model():\n"
            "  loop 1:\n"
            "    break\n",
            "Loop condition must have type bool"
        ),
        analyze_fails(
            "loop-non-int-range",
            "layer model():\n"
            "  loop i = 1.5 to 10:\n"
            "    print(i)\n",
            "Loop range start must have type int"
        ),
        analyze_fails(
            "non-none-missing-return",
            "layer model(): int32:\n"
            "  print(\"hi\")\n",
            "is missing a return statement"
        ),
        analyze_fails(
            "none-return-value-mismatch",
            "layer model(): None:\n"
            "  return 1\n",
            "Return type mismatch"
        ),
        analyze_fails(
            "unknown-symbol",
            "layer model(x: tensor[float16]): tensor[float16]:\n"
            "  return missing\n",
            "Undefined variable 'missing'"
        ),
        analyze_fails(
            "fn-arrow-callable-local",
            "fn helper(x: tensor[float16]): tensor[float16]:\n"
            "  proj = linear(8)\n"
            "  return x -> proj()\n",
            "cannot be used inside fn"
        ),
        analyze_fails(
            "train-objective-string",
            "layer model(x):\n"
            "  return x\n"
            "\n"
            "config model:\n"
            "  optimizer = \"adam\"\n"
            "  objective = \"loss\"\n",
            "Field 'objective' must reference a named tensor root"
        ),
        analyze_fails(
            "train-tuple-mismatch",
            "layer model(loss: tensor[float16]): tensor[float16]:\n"
            "  return loss\n"
            "\n"
            "config model:\n"
            "  optimizer = (adam, sgd)\n"
            "  lr = (1e-4, 5e-4, 1e-3)\n"
            "  objective = loss\n",
            "Tuple-valued training config fields must have the same length"
        ),
        analyze_ok(
            "struct-valid-usage",
            "struct Point:\n"
            "  x: float64\n"
            "  y: float64 = 0.0\n"
            "\n"
            "struct Rect:\n"
            "  origin: Point\n"
            "  label: str = \"box\"\n"
            "\n"
            "fn shift(p: Point, dx: float64): Point:\n"
            "  p.x = p.x + dx\n"
            "  return p\n"
            "\n"
            "layer model(): Point:\n"
            "  p = Point(1.0, 2.0)\n"
            "  p2 = Point(y: 4.0, x: 3.0)\n"
            "  r = Rect(Point(x: 0.0))\n"
            "  r.origin.x = p2.y\n"
            "  return shift(p, r.origin.x)\n",
            5
        ),
        analyze_fails(
            "struct-recursive-cycle",
            "struct Node:\n"
            "  val: int32\n"
            "  next: Node\n",
            "Recursive struct definition"
        ),
        analyze_fails(
            "struct-missing-required-field",
            "struct Point:\n"
            "  x: float64\n"
            "  y: float64\n"
            "\n"
            "layer model(): Point:\n"
            "  return Point(1.0)\n",
            "Missing required field 'y'"
        ),
        analyze_fails(
            "struct-unknown-field-access",
            "struct Point:\n"
            "  x: float64\n"
            "\n"
            "layer model(): float64:\n"
            "  p = Point(1.0)\n"
            "  return p.z\n",
            "Unknown field 'z' on struct 'Point'"
        ),
        analyze_fails(
            "struct-field-assign-type-mismatch",
            "struct Point:\n"
            "  x: float64\n"
            "\n"
            "layer model(): None:\n"
            "  p = Point(1.0)\n"
            "  p.x = \"bad\"\n",
            "Field assignment type mismatch"
        ),
        analyze_fails(
            "config-field-assign-rejected",
            "config c:\n"
            "  x: int32 = 1\n"
            "\n"
            "layer model(): None:\n"
            "  c.x = 2\n",
            "Cannot assign to config field"
        ),
        analyze_ok(
            "enum-valid-and-in-struct",
            "enum Color:\n"
            "  Red\n"
            "  Green\n"
            "  Blue\n"
            "\n"
            "struct Pixel:\n"
            "  color: Color = Color.Green\n"
            "\n"
            "fn is_red(c: Color): bool:\n"
            "  return c == Color.Red\n"
            "\n"
            "layer model(): Color:\n"
            "  p = Pixel()\n"
            "  if is_red(p.color):\n"
            "    return Color.Blue\n"
            "  return p.color\n",
            2
        ),
        analyze_fails(
            "enum-duplicate-variant",
            "enum Color:\n"
            "  Red\n"
            "  Red\n",
            "Duplicate variant 'Red' in enum 'Color'"
        ),
        analyze_fails(
            "enum-unknown-variant",
            "enum Color:\n"
            "  Red\n"
            "\n"
            "layer model(): Color:\n"
            "  return Color.Purple\n",
            "Unknown variant 'Purple' on enum 'Color'"
        ),
        analyze_fails(
            "enum-type-mismatch",
            "enum A:\n"
            "  One\n"
            "enum B:\n"
            "  One\n"
            "\n"
            "layer model(): A:\n"
            "  return B.One\n",
            "Return type mismatch"
        ),
        analyze_fails(
            "enum-bare-name-rejected",
            "enum Color:\n"
            "  Red\n"
            "\n"
            "layer model(): Color:\n"
            "  return Color\n",
            "requires a variant access"
        ),
        analyze_fails(
            "enum-call-rejected",
            "enum Color:\n"
            "  Red\n"
            "\n"
            "layer model(): Color:\n"
            "  return Color()\n",
            "cannot be called like a function"
        ),
        analyze_ok(
            "struct-forward-ref-in-default",
            "struct Wrapper:\n"
            "  leaf: Leaf = Leaf(7)\n"
            "\n"
            "struct Leaf:\n"
            "  val: int32\n"
            "\n"
            "layer model(): int32:\n"
            "  w = Wrapper()\n"
            "  return w.leaf.val\n",
            2
        ),
        analyze_fails(
            "struct-three-hop-cycle-rejected",
            "struct A:\n"
            "  b: B\n"
            "struct B:\n"
            "  c: C\n"
            "struct C:\n"
            "  a: A\n",
            "Recursive struct definition"
        ),
        analyze_fails(
            "struct-layer-name-conflict",
            "struct Foo:\n"
            "  x: int32\n"
            "\n"
            "layer Foo(): None:\n"
            "  return\n",
            "conflicts with an existing declaration"
        ),
        analyze_fails(
            "duplicate-local-var-decl",
            "layer model(): None:\n"
            "  x: int32 = 1\n"
            "  x: int32 = 2\n",
            "already declared in this scope"
        ),
        analyze_fails(
            "fn-calls-layer-rejected",
            "layer helper(): None:\n"
            "  return\n"
            "\n"
            "fn bad(): None:\n"
            "  helper()\n",
            "is a layer and cannot be called from fn"
        ),
        analyze_fails(
            "len-on-int-rejected",
            "layer model(): int32:\n"
            "  return len(42)\n",
            "must have type str or list"
        ),
        analyze_fails(
            "list-append-type-mismatch",
            "layer model(): None:\n"
            "  xs: [int32] = [1, 2]\n"
            "  xs = list_append(xs, \"bad\")\n",
            "Argument 2 to 'list_append' has incompatible type"
        ),
        analyze_fails(
            "str-int-comparison-rejected",
            "layer model(): bool:\n"
            "  return \"a\" < 1\n",
            "Ordered comparisons require int or float operands"
        ),
        analyze_fails(
            "undefined-root-field-assign-rejected",
            "layer model(): None:\n"
            "  missing.x = 2.0\n",
            "Undefined variable 'missing'"
        ),
    };

    for (bool check : checks) {
        if (!check) {
            return 1;
        }
    }
    return 0;
}
