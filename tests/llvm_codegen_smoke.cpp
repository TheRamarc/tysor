#include "cli_args.h"
#include "cli_pipeline.h"
#include "llvm_codegen.h"

#include <iostream>
#include <string>
#include <variant>

namespace {

bool test_ir_generation_and_exec() {
  const std::string source =
      "enum Mode:\n"
      "  Fast\n"
      "  Safe\n"
      "struct Vec2:\n"
      "  x: int64 = 0\n"
      "  y: int64 = 0\n"
      "struct Box:\n"
      "  mode: Mode = Mode.Fast\n"
      "  pos: Vec2\n"
      "fn step_box(b: Box, dx: int64): Box:\n"
      "  b.pos.x = b.pos.x + dx\n"
      "  return b\n"
      "layer model(): int64:\n"
      "  b1 = Box(pos: Vec2(x: 10, y: 20))\n"
      "  b2 = b1\n"
      "  b2 = step_box(b2, 5)\n"
      "  f = -7 // 2\n"
      "  lst = [1, 2]\n"
      "  alias = lst\n"
      "  lst = list_append(lst, 3)\n"
      "  t1 = ones(2, 2)\n"
      "  t2 = matmul(t1, t1)\n"
      "  print(\"b1.x=\", b1.pos.x, \"b2.x=\", b2.pos.x, \"f=\", f)\n"
      "  print(\"len=\", len(alias), len(lst), \"t2=\", t2)\n"
      "  if b1.pos.x != 10 || b2.pos.x != 15 || f != -4 || len(alias) != 2 || len(lst) != 3:\n"
      "    return 1\n"
      "  return 0\n";

  CliOptions opts;
  opts.backend = BackendKind::Llvm;
  CompileResult comp = compile_source(source, opts);
  if (const auto* diag = std::get_if<Diagnostic>(&comp)) {
    std::cerr << "llvm_codegen_smoke: compile_source failed: "
              << diag->toString() << '\n';
    return false;
  }
  const auto& lowered = std::get<CompiledProgram>(comp).lowered;

  auto ir_res = generate_llvm_ir(lowered, "model", {});
  if (const auto* diag = std::get_if<Diagnostic>(&ir_res)) {
    std::cerr << "llvm_codegen_smoke: generate_llvm_ir failed: "
              << diag->toString() << '\n';
    return false;
  }
  const std::string& ir = std::get<std::string>(ir_res);
  if (ir.find("%struct.Vec2 = type") == std::string::npos ||
      ir.find("%struct.Box = type") == std::string::npos ||
      ir.find("define internal %struct.Box @tysor_fn_step_box") ==
          std::string::npos ||
      ir.find("@tysor_rt_tensor_matmul") == std::string::npos ||
      ir.find("define i32 @main()") == std::string::npos) {
    std::cerr << "llvm_codegen_smoke: emitted LLVM IR missing expected symbols\n";
    return false;
  }

  auto exec_res = execute_llvm_module(lowered, "model", {});
  if (const auto* diag = std::get_if<Diagnostic>(&exec_res)) {
    std::cerr << "llvm_codegen_smoke: execute_llvm_module failed: "
              << diag->toString() << '\n';
    return false;
  }
  if (std::get<int>(exec_res) != 0) {
    std::cerr << "llvm_codegen_smoke: native binary returned non-zero exit "
              << std::get<int>(exec_res) << '\n';
    return false;
  }
  return true;
}

bool test_arc_and_struct_list_printing() {
  const std::string source =
      "struct Item:\n"
      "  tag: str\n"
      "  count: int32 = 0\n"
      "layer model(): int32:\n"
      "  items: [Item] = []\n"
      "  s: str = \"\"\n"
      "  loop i = 0 to 2000:\n"
      "    tmp = \"v\" + int_to_str(i)\n"
      "    s = tmp\n"
      "    if i < 3:\n"
      "      items = list_append(items, Item(tag: tmp, count: i))\n"
      "    t = ones(4, 4)\n"
      "    u = matmul(t, t)\n"
      "    if len(tmp) < 0:\n"
      "      print(u)\n"
      "  alias = items\n"
      "  items = list_append(items, Item(tag: \"last\", count: 99))\n"
      "  print(\"s=\", s, \"alias=\", alias, \"items=\", items)\n"
      "  if len(alias) != 3 || len(items) != 4:\n"
      "    return 1\n"
      "  return 0\n";

  CliOptions opts;
  opts.backend = BackendKind::Llvm;
  CompileResult comp = compile_source(source, opts);
  if (const auto* diag = std::get_if<Diagnostic>(&comp)) {
    std::cerr << "llvm_codegen_smoke(arc): compile_source failed: "
              << diag->toString() << '\n';
    return false;
  }
  const auto& lowered = std::get<CompiledProgram>(comp).lowered;

  auto ir_res = generate_llvm_ir(lowered, "model", {});
  if (const auto* diag = std::get_if<Diagnostic>(&ir_res)) {
    std::cerr << "llvm_codegen_smoke(arc): generate_llvm_ir failed: "
              << diag->toString() << '\n';
    return false;
  }
  const std::string& ir = std::get<std::string>(ir_res);
  if (ir.find("@tysor_rt_release") == std::string::npos ||
      ir.find("@__tysor_print_Item") == std::string::npos ||
      ir.find("@__tysor_box_dtor_Item") == std::string::npos) {
    std::cerr << "llvm_codegen_smoke(arc): missing ARC or struct-print IR symbols\n";
    return false;
  }

  auto exec_res = execute_llvm_module(lowered, "model", {});
  if (const auto* diag = std::get_if<Diagnostic>(&exec_res)) {
    std::cerr << "llvm_codegen_smoke(arc): execute_llvm_module failed: "
              << diag->toString() << '\n';
    return false;
  }
  if (std::get<int>(exec_res) != 0) {
    std::cerr << "llvm_codegen_smoke(arc): expected exit 0, got "
              << std::get<int>(exec_res) << '\n';
    return false;
  }
  return true;
}

} // namespace

int main() {
  if (!test_ir_generation_and_exec() || !test_arc_and_struct_list_printing()) {
    return 1;
  }
  return 0;
}
