#include "lexer.h"
#include "parser.h"

#include <iostream>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace {

bool parse_ok(const std::string& name, const std::string& source, const std::string& expected) {
    TokenizeResult tokenized = tokenizeWithDiagnostic(source);
    if (const auto* diagnostic = std::get_if<Diagnostic>(&tokenized)) {
        std::cerr << name << ": tokenization failed: " << diagnostic->toString() << '\n';
        return false;
    }

    Parser parser(std::get<std::vector<Token>>(std::move(tokenized)));
    ParseResult parsed = parser.parseProgram();
    if (const auto* diagnostic = std::get_if<Diagnostic>(&parsed)) {
        std::cerr << name << ": parse failed: " << diagnostic->toString() << '\n';
        return false;
    }

    const std::string ast = astToString(std::get<Program>(parsed));
    if (!expected.empty() && ast.find(expected) == std::string::npos) {
        std::cerr << name << ": AST did not contain expected text\n";
        std::cerr << "expected: " << expected << '\n';
        std::cerr << ast << '\n';
        return false;
    }
    return true;
}

bool parse_fails(const std::string& name, const std::string& source, const std::string& expected) {
    TokenizeResult tokenized = tokenizeWithDiagnostic(source);
    if (const auto* diagnostic = std::get_if<Diagnostic>(&tokenized)) {
        std::cerr << name << ": tokenization failed before parser: " << diagnostic->toString()
                  << '\n';
        return false;
    }

    Parser parser(std::get<std::vector<Token>>(std::move(tokenized)));
    ParseResult parsed = parser.parseProgram();
    const auto* diagnostic = std::get_if<Diagnostic>(&parsed);
    if (diagnostic == nullptr) {
        std::cerr << name << ": parse unexpectedly succeeded\n";
        return false;
    }
    if (diagnostic->message.find(expected) == std::string::npos) {
        std::cerr << name << ": wrong parser error\n";
        std::cerr << "expected: " << expected << '\n';
        std::cerr << diagnostic->toString() << '\n';
        return false;
    }
    return true;
}

bool diagnostic_format_with_source() {
    const std::string source =
        "layer model(): tensor[float32]:\n"
        "  y = missing_fn(1)\n"
        "  return y\n";
    const Diagnostic diag = Diagnostic::error(DiagnosticCode::SemanticError, "Unknown symbol 'missing_fn'")
        .withSpan(2, 7)
        .withHelp("Declare 'missing_fn' before calling it.");
    const std::string formatted = diag.formatWithSource("test.ty", source);
    if (formatted.find("test.ty:2:7: Semantic Error [S0001]: Unknown symbol 'missing_fn'") == std::string::npos ||
        formatted.find(" 2 |   y = missing_fn(1)") == std::string::npos ||
        formatted.find("   |       ^") == std::string::npos ||
        formatted.find("help: Declare 'missing_fn' before calling it.") == std::string::npos) {
        std::cerr << "diagnostic_format_with_source: unexpected formatted output:\n" << formatted << '\n';
        return false;
    }
    return true;
}

} // namespace

int main() {
    const std::vector<bool> checks = {
        parse_ok(
            "nested-call",
            "layer Model(x: tensor[float16]): tensor[float16]:\n"
            "  return rsqrt(sqrt(x))\n",
            "return rsqrt(sqrt(x))"
        ),
        parse_ok(
            "arrow-stage-with-call-argument",
            "layer Model(x):\n"
            "  return x -> reshape(heads: heads())\n",
            "return x -> reshape(heads: heads())"
        ),
        parse_ok(
            "control-flow",
            "layer Model(x):\n"
            "  if ready(x):\n"
            "    return x\n"
            "  else:\n"
            "    return fallback(x)\n",
            "else\n"
        ),
        parse_fails(
            "invalid-top-level",
            "123 = 45\n",
            "Unexpected token at top level"
        ),
        parse_ok(
            "none-return-and-bare-return",
            "layer model(): None:\n"
            "  print(\"hi\")\n"
            "  return\n",
            "-> None"
        ),
        parse_ok(
            "loop-forms-and-break",
            "layer model():\n"
            "  loop:\n"
            "    break\n"
            "  loop true:\n"
            "    break\n"
            "  loop 1 to 20:\n"
            "    print(1)\n"
            "  loop i = 1 to 20:\n"
            "    print(i)\n",
            "loop i = 1 to 20"
        ),
        parse_ok(
            "struct-decl-construct-and-field-assign",
            "struct Point:\n"
            "  x: float64\n"
            "  y: float64 = 0.0\n"
            "\n"
            "fn move(p: Point): Point:\n"
            "  p.x = 3.0\n"
            "  return p\n"
            "\n"
            "layer model():\n"
            "  q = Point(1.0, 2.0)\n"
            "  print(q.x)\n",
            "struct Point"
        ),
        parse_ok(
            "enum-decl-and-variant-access",
            "enum Color:\n"
            "  Red\n"
            "  Green\n"
            "  Blue\n"
            "\n"
            "layer model(c: Color): Color:\n"
            "  return Color.Red\n",
            "enum Color variants=3"
        ),
        parse_fails(
            "enum-empty-rejected",
            "enum Empty:\n"
            "  \n"
            "layer model(): None:\n"
            "  return\n",
            "Expected indented variants block for enum 'Empty'"
        ),
        parse_ok(
            "nested-field-assign-and-globals",
            "limit: int32 = 10\n"
            "struct Inner:\n"
            "  v: int32\n"
            "struct Outer:\n"
            "  inner: Inner\n"
            "\n"
            "layer model(): None:\n"
            "  o = Outer(Inner(1))\n"
            "  o.inner.v = limit\n",
            "field_assign ((o . inner) . v) = limit"
        ),
        parse_ok(
            "ternary-and-logical-precedence",
            "layer model(a: bool, b: bool): int32:\n"
            "  return 1 if a && !b else 2\n",
            "return (1 if (a && !b) else 2)"
        ),
        parse_fails(
            "missing-colon-after-struct",
            "struct Point\n"
            "  x: float64\n",
            "Expected ':' after struct name"
        ),
        parse_fails(
            "unclosed-list-literal",
            "layer model(): None:\n"
            "  xs = [1, 2\n",
            "Expected ']' after list literal"
        ),
        parse_fails(
            "rvalue-call-field-assign-rejected",
            "struct Point:\n"
            "  x: float64\n"
            "\n"
            "layer model(): None:\n"
            "  Point(1.0).x = 2.0\n",
            "Expected ';' or newline"
        ),
        parse_fails(
            "deep-nesting-rejected",
            "layer model(): int32:\n"
            "  return " + std::string(300, '(') + "1" + std::string(300, ')') + "\n",
            "Maximum parser nesting depth exceeded"
        ),
        diagnostic_format_with_source(),
    };

    for (bool check : checks) {
        if (!check) {
            return 1;
        }
    }
    return 0;
}
