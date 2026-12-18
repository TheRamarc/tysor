#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <iostream>
#include <sstream>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

namespace {

struct CmdResult {
  int exit_code = -1;
  std::string stdout_text;
  std::string stderr_text;
};

std::string read_fd_all(int fd) {
  std::string out;
  char buf[4096];
  while (true) {
    const ssize_t n = ::read(fd, buf, sizeof(buf));
    if (n <= 0) {
      break;
    }
    out.append(buf, static_cast<std::size_t>(n));
  }
  ::close(fd);
  return out;
}

CmdResult run_cli(const std::string &bin,
                  const std::vector<std::string> &args) {
  int out_pipe[2];
  int err_pipe[2];
  if (::pipe(out_pipe) != 0 || ::pipe(err_pipe) != 0) {
    return CmdResult{-1, "", "pipe() failed"};
  }

  const pid_t pid = ::fork();
  if (pid < 0) {
    ::close(out_pipe[0]);
    ::close(out_pipe[1]);
    ::close(err_pipe[0]);
    ::close(err_pipe[1]);
    return CmdResult{-1, "", "fork() failed"};
  }

  if (pid == 0) {
    ::close(out_pipe[0]);
    ::close(err_pipe[0]);
    ::dup2(out_pipe[1], STDOUT_FILENO);
    ::dup2(err_pipe[1], STDERR_FILENO);
    ::close(out_pipe[1]);
    ::close(err_pipe[1]);

    std::vector<char *> argv;
    argv.reserve(args.size() + 2);
    argv.push_back(const_cast<char *>(bin.c_str()));
    for (const auto &a : args) {
      argv.push_back(const_cast<char *>(a.c_str()));
    }
    argv.push_back(nullptr);
    ::execv(bin.c_str(), argv.data());
    ::_exit(127);
  }

  ::close(out_pipe[1]);
  ::close(err_pipe[1]);
  std::string out = read_fd_all(out_pipe[0]);
  std::string err = read_fd_all(err_pipe[0]);
  int status = 0;
  ::waitpid(pid, &status, 0);
  const int code = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
  return CmdResult{code, std::move(out), std::move(err)};
}

bool assert_ok(const std::string &name, const std::string &bin,
               const std::vector<std::string> &args,
               const std::vector<std::string> &must_contain,
               const std::vector<std::string> &must_not_contain = {}) {
  const CmdResult res = run_cli(bin, args);
  if (res.exit_code != 0) {
    std::cerr << name << ": expected exit code 0, got " << res.exit_code
              << "\nstdout:\n"
              << res.stdout_text << "\nstderr:\n"
              << res.stderr_text << '\n';
    return false;
  }
  for (const auto &needle : must_contain) {
    if (res.stdout_text.find(needle) == std::string::npos) {
      std::cerr << name << ": stdout missing '" << needle << "'\nstdout:\n"
                << res.stdout_text << '\n';
      return false;
    }
  }
  const std::string combined = res.stdout_text + '\n' + res.stderr_text;
  for (const auto &forbidden : must_not_contain) {
    if (combined.find(forbidden) != std::string::npos) {
      std::cerr << name << ": output unexpectedly contained '" << forbidden
                << "'\n"
                << combined << '\n';
      return false;
    }
  }
  return true;
}

bool assert_fails(const std::string &name, const std::string &bin,
                  const std::vector<std::string> &args,
                  const std::vector<std::string> &must_contain = {}) {
  const CmdResult res = run_cli(bin, args);
  if (res.exit_code == 0) {
    std::cerr << name << ": expected non-zero exit code, got 0\nstdout:\n"
              << res.stdout_text << '\n';
    return false;
  }
  const std::string combined = res.stdout_text + '\n' + res.stderr_text;
  for (const auto &needle : must_contain) {
    if (combined.find(needle) == std::string::npos) {
      std::cerr << name << ": error output missing '" << needle << "'\n"
                << combined << '\n';
      return false;
    }
  }
  return true;
}

} // namespace

int main(int argc, char **argv) {
  if (argc != 3) {
    std::cerr << "Usage: e2e_cli_examples <tysor_bin> <examples_dir>\n";
    return 2;
  }
  const std::string bin = argv[1];
  const std::string examples = argv[2];
  auto ex = [&](const std::string &name) { return examples + "/" + name; };

  std::vector<bool> checks;

  // 1. CLI help, version, default-run vs verbose, and error exit codes
  checks.push_back(assert_ok("cli-no-args", bin, {},
                             {"Usage: tysor <file.ty>"}));
  checks.push_back(assert_ok("cli-help", bin, {"--help"},
                             {"Usage: tysor <file.ty>", "--backend <host|"}));
  checks.push_back(assert_ok("cli-short-help", bin, {"-h"},
                             {"Usage: tysor <file.ty>"}));
  checks.push_back(assert_ok("cli-version", bin, {"--version"}, {"tysor"}));
  checks.push_back(assert_ok("cli-short-version", bin, {"-V"}, {"tysor"}));

  checks.push_back(assert_ok("cli-clean-default", bin,
                             {ex("08_printing_statement.ty")},
                             {"Hello from Tysor!"},
                             {"tysor c++17 port bootstrap", "tokens="}));
  checks.push_back(assert_ok("cli-verbose-telemetry", bin,
                             {ex("08_printing_statement.ty"), "-v"},
                             {"Hello from Tysor!", "tysor c++17 port bootstrap",
                              "backend=host"}));

  checks.push_back(assert_fails("cli-missing-file", bin,
                                {ex("does_not_exist_999.ty")}));
  checks.push_back(assert_fails("cli-unknown-flag", bin,
                                {ex("08_printing_statement.ty"), "--no-flag"},
                                {"unknown option"}));
  checks.push_back(assert_fails("cli-removed-local-backend", bin,
                                {ex("08_printing_statement.ty"), "--backend",
                                 "local"},
                                {"unknown backend: local"}));

  // Semantic error via temp file
  {
    const std::string tmp_path = "/tmp/tysor_e2e_bad_struct.ty";
    FILE *f = std::fopen(tmp_path.c_str(), "w");
    if (f == nullptr) {
      std::cerr << "Failed to open temp file\n";
      return 1;
    }
    std::fputs("struct Node:\n  next: Node\n", f);
    std::fclose(f);
    checks.push_back(assert_fails("cli-semantic-error", bin, {tmp_path},
                                  {"Recursive struct definition"}));
    std::remove(tmp_path.c_str());
  }

  // 2. All 16 runnable example programs
  checks.push_back(assert_ok("ex01", bin, {ex("01_hello_print.ty")},
                             {"hello from tysor", "updated x = 42",
                              "value=0"}));
  checks.push_back(assert_ok("ex02", bin, {ex("02_tensors_and_ops.ty")},
                             {"relu(a @ w) =", "values=["}));
  checks.push_back(assert_ok("ex03-run", bin, {ex("03_linear_training.ty")},
                             {"--- Execution Output ---"}));
  checks.push_back(assert_ok("ex03-train", bin,
                             {ex("03_linear_training.ty"), "--train"},
                             {"--- Training Output ---", "backend=host",
                              "step=20 loss="}));
  checks.push_back(assert_ok("ex04-train", bin,
                             {ex("04_xor_mlp_training.ty"), "--train"},
                             {"--- Training Output ---", "step=50 loss="}));
  checks.push_back(assert_ok("ex05-run", bin,
                             {ex("05_dynamic_shapes.ty"), "--shape", "x=2x3",
                              "--shape", "target=2x2"},
                             {"--- Execution Output ---"}));
  checks.push_back(assert_ok("ex05-train", bin,
                             {ex("05_dynamic_shapes.ty"), "--train", "--shape",
                              "x=2x3", "--shape", "target=2x2"},
                             {"--- Training Output ---", "step=10 loss="}));
  checks.push_back(assert_ok("ex06-train", bin,
                             {ex("06_transformer_ops.ty"), "--train"},
                             {"--- Training Output ---", "step=10 loss="}));
  checks.push_back(assert_ok("ex07-run", bin,
                             {ex("07_adamw_rms_norm_training.ty")},
                             {"--- Execution Output ---"}));
  checks.push_back(assert_ok("ex07-backward", bin,
                             {ex("07_adamw_rms_norm_training.ty"),
                              "--backward"},
                             {"--- Gradient Output ---", "linear_5_weight_grad:"}));
  checks.push_back(assert_ok("ex07-train", bin,
                             {ex("07_adamw_rms_norm_training.ty"), "--train"},
                             {"--- Training Output ---", "step=40 loss="}));
  checks.push_back(assert_ok("ex08", bin, {ex("08_printing_statement.ty")},
                             {"Hello from Tysor!"}));
  checks.push_back(assert_ok("ex09", bin, {ex("09_looping_statement.ty")},
                             {"infinite loop exited with break",
                              "range iteration: 3"}));
  checks.push_back(assert_ok("ex10", bin, {ex("10_loops_and_break.ty")},
                             {"sum 1..5 = 15", "ticks = 3",
                              "breaking at step 3"}));
  checks.push_back(assert_ok("ex11", bin,
                             {ex("11_loop_tensor_accumulation.ty")},
                             {"after 3 steps:", "values=[8.0000]"}));
  checks.push_back(assert_ok("ex12", bin, {ex("12_xor_manual_backprop.ty")},
                             {"epoch 1 loss =", "epoch 300 loss ="}));
  checks.push_back(assert_ok(
      "ex13", bin, {ex("13_structs.ty")},
      {"p1: Point(x: 1, y: 2)", "p2: Point(x: 3, y: 0)",
       "p3: Point(x: 99, y: 2)", "moved: Point(x: 5, y: 7)",
       "r1: Rect(origin: Point(x: 0, y: 0), w: 5, h: 3) area = 15",
       "r2: Rect(origin: Point(x: 42, y: 0), w: 5, h: 3)"}));
  checks.push_back(assert_ok(
      "ex14", bin, {ex("14_enums.ty")},
      {"train_cfg: BlockConfig(mode: Mode.Train, act: Activation.Gelu, hidden: 256) act_name = gelu",
       "eval_cfg : BlockConfig(mode: Mode.Eval, act: Activation.Silu, hidden: 256) act_name = silu",
       "same mode? false"}));
  checks.push_back(assert_ok(
      "ex15", bin, {ex("15_struct_enum_ml_state.ty")},
      {"step 1 split = Split.Train", "step 40 split = Split.Train",
       "final train split = Split.Train eval split = Split.Eval"}));
  checks.push_back(assert_ok(
      "ex16", bin, {ex("16_tysor_lexer.ty")},
      {"Tokenized sample into 78 tokens:",
       "bad_str ok? false msg: Unterminated string literal at 1 18",
       "bad_indent ok? false msg: Indentation error at 3 3",
       "bad_char ok? false msg: Unknown character '@' at 1 5"}));

  // 3. Stage inspection dumps end-to-end
  checks.push_back(assert_ok(
      "cli-inspect-stages", bin,
      {ex("14_enums.ty"), "--tokens", "--ast", "--semantics", "--ir",
       "--graph", "--plan"},
      {"--- Tokenization Step ---", "--- Parsing Step ---",
       "--- Semantic Analysis Step ---", "--- Lowered Frontend IR ---",
       "--- Lowered Graph IR ---", "--- Execution Plan ---"}));

  // 4. LLVM backend IR emission & native execution
  checks.push_back(assert_ok(
      "cli-emit-llvm", bin, {ex("10_loops_and_break.ty"), "--emit-llvm"},
      {"define i32 @main()", "@tysor_fn_"}));
  checks.push_back(assert_ok(
      "ex01-llvm", bin,
      {ex("01_hello_print.ty"), "--backend", "llvm"},
      {"hello from tysor", "updated x = 42", "value=0"}));
  checks.push_back(assert_ok(
      "ex02-llvm", bin,
      {ex("02_tensors_and_ops.ty"), "--backend", "llvm"},
      {"relu(a @ w) =", "values=["}));
  checks.push_back(assert_ok(
      "ex03-llvm", bin,
      {ex("03_linear_training.ty"), "--backend", "llvm"},
      {"--- Execution Output ---", "shape=[2, 1] dtype=float32"}));
  checks.push_back(assert_ok(
      "ex04-llvm", bin,
      {ex("04_xor_mlp_training.ty"), "--backend", "llvm"},
      {"--- Execution Output ---", "shape=[4, 1] dtype=float32"}));
  checks.push_back(assert_ok(
      "ex05-llvm", bin,
      {ex("05_dynamic_shapes.ty"), "--backend", "llvm", "--shape", "x=2x3",
       "--shape", "target=2x2"},
      {"--- Execution Output ---", "shape=[2, 1] dtype=float32"}));
  checks.push_back(assert_ok(
      "ex06-llvm", bin,
      {ex("06_transformer_ops.ty"), "--backend", "llvm"},
      {"--- Execution Output ---", "shape=[3, 1] dtype=float32"}));
  checks.push_back(assert_ok(
      "ex07-llvm", bin,
      {ex("07_adamw_rms_norm_training.ty"), "--backend", "llvm"},
      {"--- Execution Output ---", "shape=[4, 1] dtype=float32"}));
  checks.push_back(assert_ok(
      "ex08-llvm", bin,
      {ex("08_printing_statement.ty"), "--backend", "llvm"},
      {"Hello from Tysor!"}));
  checks.push_back(assert_ok(
      "ex09-llvm", bin,
      {ex("09_looping_statement.ty"), "--backend", "llvm"},
      {"infinite loop exited with break", "range iteration: 3"}));
  checks.push_back(assert_ok(
      "ex10-llvm", bin,
      {ex("10_loops_and_break.ty"), "--backend", "llvm"},
      {"sum 1..5 = 15", "ticks = 3", "breaking at step 3"}));
  checks.push_back(assert_ok(
      "ex11-llvm", bin,
      {ex("11_loop_tensor_accumulation.ty"), "--backend", "llvm"},
      {"after 3 steps:", "values=[8.0000]"}));
  checks.push_back(assert_ok(
      "ex12-llvm", bin,
      {ex("12_xor_manual_backprop.ty"), "--backend", "llvm"},
      {"epoch 1 loss =", "epoch 300 loss ="}));
  checks.push_back(assert_ok(
      "ex15-llvm", bin,
      {ex("15_struct_enum_ml_state.ty"), "--backend", "llvm"},
      {"step 1 split = Split.Train", "step 40 split = Split.Train",
       "final train split = Split.Train eval split = Split.Eval"}));
  checks.push_back(assert_ok(
      "ex16-llvm", bin,
      {ex("16_tysor_lexer.ty"), "--backend", "llvm"},
      {"Tokenized sample into 78 tokens:",
       "bad_str ok? false msg: Unterminated string literal at 1 18"}));
  checks.push_back(assert_ok(
      "ex17-llvm", bin,
      {ex("17_fibonacci_and_gcd.ty"), "--backend", "llvm"},
      {"fib_iter(35) = 9227465", "gcd(1071, 462) = 21",
       "primes < 200 = 46 largest = 199"}));
  checks.push_back(assert_ok(
      "ex18-llvm", bin,
      {ex("18_sorting_and_binary_search.ty"), "--backend", "llvm"},
      {"raw len = 12 sorted? = true", "first = -12 last = 99",
       "cow lengths: sorted = 12 extended = 13"}));
  checks.push_back(assert_ok(
      "ex19-llvm", bin,
      {ex("19_fixed_point_physics.ty"), "--backend", "llvm"},
      {"mid step=100 x_mm = 4999 y_mm = 4786 bounces = 1",
       "end step=250 x_mm = 11250 y_mm = 3938 bounces = 2"}));
  checks.push_back(assert_ok(
      "ex20-llvm", bin,
      {ex("20_bytecode_stack_vm.ty"), "--backend", "llvm"},
      {"stack vm result = 150", "value=150"}));
  checks.push_back(assert_ok(
      "ex21-llvm", bin,
      {ex("21_expr_evaluator.ty"), "--backend", "llvm"},
      {"expr1: (12 + 34) * 2 - 10 / 3 = 89",
       "expr2: 100 - 20 * 3 + (15 - 8) * -2 = 26"}));
  checks.push_back(assert_ok(
      "ex22-llvm", bin,
      {ex("22_grid_pathfinder_bfs.ty"), "--backend", "llvm"},
      {"shortest path (0,0)->(5,5) = 12", "value=12"}));
  checks.push_back(assert_ok(
      "ex23-llvm", bin,
      {ex("23_numeric_algorithms.ty"), "--backend", "llvm"},
      {"max collatz 1..300: n = 231 steps = 127",
       "pi * 10000 est (50000 samples) = 31367",
       "matmul 3x3 diag = 30 69 90"}));
  checks.push_back(assert_ok(
      "ex24-llvm", bin,
      {ex("24_structs_globals_and_logic.ty"), "--backend", "llvm"},
      {"p1.hp = 80 p2.hp = 105 role = Role.Guardian",
       "eq before = true eq after = false ne after = true",
       "short-circuit hits = 103", "nested break sum = 140"}));
  checks.push_back(assert_ok(
      "ex25-llvm", bin,
      {ex("25_arrow_transformer_pipeline.ty"), "--backend", "llvm"},
      {"--- Execution Output ---", "shape=[1] dtype=float32"}));
  checks.push_back(assert_ok(
      "ex25-train", bin,
      {ex("25_arrow_transformer_pipeline.ty"), "--train"},
      {"--- Training Output ---", "step=10 loss="}));
  checks.push_back(assert_ok(
      "ex13-llvm", bin,
      {ex("13_structs.ty"), "--backend", "llvm"},
      {"p1: Point(x: 1, y: 2)", "p2: Point(x: 3, y: 0)",
       "r1: Rect(origin: Point(x: 0, y: 0), w: 5, h: 3) area = 15",
       "r2: Rect(origin: Point(x: 42, y: 0), w: 5, h: 3)"}));
  checks.push_back(assert_ok(
      "ex14-llvm", bin,
      {ex("14_enums.ty"), "--backend", "llvm"},
      {"train_cfg: BlockConfig(mode: Mode.Train, act: Activation.Gelu, hidden: 256) act_name = gelu",
       "eval_cfg : BlockConfig(mode: Mode.Eval, act: Activation.Silu, hidden: 256) act_name = silu",
       "same mode? false"}));
  checks.push_back(assert_ok(
      "ex26-llvm", bin,
      {ex("26_arrow_cpu_pipelines.ty"), "--backend", "llvm"},
      {"num = 42", "vec x = -6 y = 5 steps = 5",
       "label = ok(ans(42)) list len = 5 last = 4"}));
  checks.push_back(assert_fails(
      "cli-output-requires-llvm", bin,
      {ex("08_printing_statement.ty"), "--backend", "host", "-o",
       "/tmp/tysor_e2e_unused.out"},
      {"-o / --output is only supported with --backend llvm or --emit-llvm"}));
  {
    const std::string out_bin = "/tmp/tysor_e2e_compiled_out";
    std::remove(out_bin.c_str());
    checks.push_back(assert_ok(
        "cli-llvm-compile-o", bin,
        {ex("10_loops_and_break.ty"), "--backend", "llvm", "-o", out_bin},
        {}));
    checks.push_back(assert_ok(
        "cli-llvm-run-compiled-o", out_bin, {},
        {"sum 1..5 = 15", "ticks = 3", "breaking at step 3"}));
    std::remove(out_bin.c_str());
  }

  for (bool ok : checks) {
    if (!ok) {
      return 1;
    }
  }
  return 0;
}
