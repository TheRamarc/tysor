#include "cli_args.h"
#include "cli_pipeline.h"

#include <iostream>
#include <string>
#include <variant>
#include <vector>

namespace {

bool parse_ok(const std::string &name, const std::vector<std::string> &args,
              CliOptions &out) {
  CliParseResult parsed = parse_cli(args);
  if (const auto *diag = std::get_if<Diagnostic>(&parsed)) {
    std::cerr << name << ": unexpected CLI diagnostic: " << diag->toString()
              << '\n';
    return false;
  }
  out = std::get<CliOptions>(std::move(parsed));
  return true;
}

bool parse_fails(const std::string &name, const std::vector<std::string> &args,
                 const std::string &expected_substr) {
  CliParseResult parsed = parse_cli(args);
  if (std::holds_alternative<CliOptions>(parsed)) {
    std::cerr << name << ": expected CLI parse error\n";
    return false;
  }
  const std::string msg = std::get<Diagnostic>(parsed).toString();
  if (msg.find(expected_substr) == std::string::npos) {
    std::cerr << name << ": expected '" << expected_substr << "', got '" << msg
              << "'\n";
    return false;
  }
  return true;
}

bool default_run_and_verbose() {
  CliOptions opts;
  if (!parse_ok("default-run", {"main.ty"}, opts)) {
    return false;
  }
  if (!opts.run || opts.verbose || opts.backend != BackendKind::Host ||
      opts.entry != "model" || opts.input_path != "main.ty") {
    std::cerr << "default-run: unexpected option defaults\n";
    return false;
  }

  CliOptions verbose_opts;
  if (!parse_ok("default-run-verbose", {"main.ty", "-v"}, verbose_opts)) {
    return false;
  }
  if (!verbose_opts.run || !verbose_opts.verbose) {
    std::cerr << "default-run-verbose: expected run=true and verbose=true\n";
    return false;
  }

  CliOptions inspect_opts;
  if (!parse_ok("inspect-only", {"main.ty", "--ast", "--ir"}, inspect_opts)) {
    return false;
  }
  if (inspect_opts.run || !inspect_opts.ast || !inspect_opts.ir) {
    std::cerr << "inspect-only: expected inspect flags without run\n";
    return false;
  }
  return true;
}

bool backend_and_shape_flags() {
  CliOptions opts;
  if (!parse_ok("backend-host-and-shapes",
                {"model.ty", "--backend", "host", "--entry", "forward",
                 "--shape", "x=2x3", "--shape", "y=4"},
                opts)) {
    return false;
  }
  if (opts.backend != BackendKind::Host || !opts.backend_overridden ||
      opts.entry != "forward" ||
      opts.tensor_shapes["x"] != std::vector<std::int64_t>{2, 3} ||
      opts.tensor_shapes["y"] != std::vector<std::int64_t>{4}) {
    std::cerr << "backend-host-and-shapes: parsed fields mismatch\n";
    return false;
  }

  CliOptions cpu_alias;
  if (!parse_ok("backend-cpu-alias", {"model.ty", "--backend", "cpu"},
                cpu_alias) ||
      cpu_alias.backend != BackendKind::Host) {
    std::cerr << "backend-cpu-alias: expected Host\n";
    return false;
  }

  CliOptions metal_opts;
  if (!parse_ok("backend-metal", {"model.ty", "--backend", "metal"},
                metal_opts) ||
      metal_opts.backend != BackendKind::Metal) {
    std::cerr << "backend-metal: expected Metal\n";
    return false;
  }

  CliOptions llvm_opts;
  if (!parse_ok("backend-llvm", {"model.ty", "--backend", "llvm"}, llvm_opts) ||
      llvm_opts.backend != BackendKind::Llvm || !llvm_opts.run) {
    std::cerr << "backend-llvm: expected Llvm with default run\n";
    return false;
  }

  CliOptions emit_llvm_opts;
  if (!parse_ok("emit-llvm", {"model.ty", "--emit-llvm"}, emit_llvm_opts) ||
      !emit_llvm_opts.emit_llvm || emit_llvm_opts.run) {
    std::cerr << "emit-llvm: expected emit_llvm=true and run=false\n";
    return false;
  }

  CliOptions llvm_out_opts;
  if (!parse_ok("llvm-output-bin", {"model.ty", "--backend", "llvm", "-o", "app"},
                llvm_out_opts) ||
      llvm_out_opts.backend != BackendKind::Llvm ||
      !llvm_out_opts.output_path || *llvm_out_opts.output_path != "app" ||
      llvm_out_opts.run) {
    std::cerr << "llvm-output-bin: expected output_path='app' and run=false\n";
    return false;
  }

  if (std::string(backend_name(BackendKind::Host)) != "host" ||
      std::string(backend_name(BackendKind::Llvm)) != "llvm" ||
      usage().find("--backend <host|") == std::string::npos ||
      usage().find("--emit-llvm") == std::string::npos ||
      usage().find("-o, --output") == std::string::npos) {
    std::cerr << "usage/backend_name: expected 'host', 'llvm', and '-o'\n";
    return false;
  }
  return true;
}

bool cli_error_cases() {
  return parse_fails("missing-input", {}, "missing input path") &&
         parse_fails("multiple-inputs", {"a.ty", "b.ty"},
                     "multiple input paths") &&
         parse_fails("unknown-flag", {"a.ty", "--does-not-exist"},
                     "unknown option") &&
         parse_fails("missing-entry", {"a.ty", "--entry"},
                     "missing value for --entry") &&
         parse_fails("missing-backend", {"a.ty", "--backend"},
                     "missing value for --backend") &&
         parse_fails("unknown-backend-local", {"a.ty", "--backend", "local"},
                     "unknown backend: local") &&
         parse_fails("missing-shape", {"a.ty", "--shape"},
                     "missing value for --shape") &&
         parse_fails("missing-output", {"a.ty", "-o"},
                     "missing value for -o") &&
         parse_fails("bad-shape-empty", {"a.ty", "--shape", "x="},
                     "expected --shape name=dimxdim") &&
         parse_fails("bad-shape-zero", {"a.ty", "--shape", "x=0x3"},
                     "invalid dimension") &&
         parse_fails("bad-shape-trailing-x", {"a.ty", "--shape", "x=2x"},
                     "invalid dimension") &&
         parse_fails("bad-shape-erange",
                     {"a.ty", "--shape", "x=99999999999999999999999999"},
                     "invalid dimension") &&
         parse_fails("bad-shape-overflow",
                     {"a.ty", "--shape", "x=10000000000x10000000000"},
                     "exceeds maximum tensor size");
}

bool compile_pipeline_smoke() {
  CliOptions opts;
  if (!parse_ok("pipeline-flags",
                {"in.ty", "--tokens", "--ast", "--semantics", "--ir", "--graph",
                 "--plan"},
                opts)) {
    return false;
  }
  const std::string src =
      "enum Mode:\n"
      "  Eval\n"
      "struct Cfg:\n"
      "  mode: Mode = Mode.Eval\n"
      "layer model(): Mode:\n"
      "  c = Cfg()\n"
      "  return c.mode\n";
  CompileResult res = compile_source(src, opts);
  if (const auto *diag = std::get_if<Diagnostic>(&res)) {
    std::cerr << "compile_pipeline_smoke: failed: " << diag->toString() << '\n';
    return false;
  }
  const auto &compiled = std::get<CompiledProgram>(res);
  if (!compiled.token_dump || !compiled.ast_dump ||
      !compiled.semantics_dump || !compiled.ir_dump || !compiled.graph_dump ||
      !compiled.plan_dump || compiled.token_count == 0) {
    std::cerr << "compile_pipeline_smoke: expected all compiler dumps\n";
    return false;
  }
  return true;
}

} // namespace

int main() {
  const std::vector<bool> checks = {
      default_run_and_verbose(),
      backend_and_shape_flags(),
      cli_error_cases(),
      compile_pipeline_smoke(),
  };
  for (bool ok : checks) {
    if (!ok) {
      return 1;
    }
  }
  return 0;
}
