project(
  'tysor',
  'cpp',
  default_options: [
    'cpp_std=c++17',
    'warning_level=3',
  ],
)

fs = import('fs')

cpp = meson.get_compiler('cpp')
cpp_args = []
if cpp.get_id() == 'msvc'
  cpp_args += ['/permissive-']
endif

include_dirs = include_directories(
  'backend/cpu',
  'backend/llvm',
  'backend/metal',
  'cli',
  'core',
  'frontend',
  'ir',
  'runtime',
)

frontend_sources = files(
  'core/arena.cpp',
  'core/diagnostic.cpp',
  'frontend/lexer.cpp',
  'frontend/ops.cpp',
  'frontend/parser.cpp',
  'frontend/parser_ast.cpp',
  'frontend/parser_expr.cpp',
  'frontend/semantic_analyzer.cpp',
  'frontend/semantic_config.cpp',
  'frontend/semantic_expr.cpp',
  'ir/frontend_const_eval.cpp',
  'ir/frontend_ir.cpp',
  'ir/frontend_ir_print.cpp',
  'ir/graph_builder.cpp',
  'ir/graph_ir.cpp',
  'ir/graph_params.cpp',
  'ir/graph_scheduler.cpp',
  'ir/graph_shape.cpp',
)

frontend_lib = static_library(
  'tysor_frontend',
  frontend_sources,
  include_directories: include_dirs,
  cpp_args: cpp_args,
)

cli_common_lib = static_library(
  'tysor_cli_common',
  files(
    'cli/cli_args.cpp',
    'cli/cli_pipeline.cpp',
  ),
  include_directories: include_dirs,
  cpp_args: cpp_args,
)

accelerate_deps = []
cpu_cpp_args = cpp_args

if host_machine.system() == 'darwin'
  accelerate_deps += dependency('appleframeworks', modules: ['Accelerate'])
  cpu_cpp_args += ['-DTYSOR_HAS_ACCELERATE=1', '-DACCELERATE_NEW_LAPACK']
endif

cpu_forward_lib = static_library(
  'tysor_cpu_forward',
  files(
    'backend/cpu/cpu_forward.cpp',
    'backend/cpu/cpu_forward_ops.cpp',
    'backend/cpu/cpu_frontend_eval.cpp',
    'backend/cpu/cpu_kernels.cpp',
    'runtime/runtime_tensor.cpp',
    'runtime/tysor_c_abi.cpp',
  ),
  include_directories: include_dirs,
  cpp_args: cpu_cpp_args,
  dependencies: accelerate_deps,
)

cpu_backward_lib = static_library(
  'tysor_cpu_backward',
  files(
    'backend/cpu/cpu_backward.cpp',
    'backend/cpu/cpu_backward_ops.cpp',
  ),
  include_directories: include_dirs,
  cpp_args: cpp_args,
)

metal_bridge = []
metal_deps = []
objcpp_args = []

if host_machine.system() == 'darwin'
  add_languages('objcpp', native: false, required: true)

  foreach candidate : [
    'backend/metal/metal_bridge.mm',
    '../native/metal_bridge.mm',
    '../tysor/native/metal_bridge.mm',
  ]
    if metal_bridge.length() == 0 and fs.exists(candidate)
      metal_bridge = files(candidate)
    endif
  endforeach

  if metal_bridge.length() == 0
    error('Could not find metal_bridge.mm')
  endif

  metal_deps += dependency('appleframeworks', modules: ['Foundation', 'Metal'])
  objcpp_args += ['-fobjc-arc']
endif

metal_lib = static_library(
  'tysor_metal',
  files(
    'backend/metal/metal_dispatch.cpp',
    'backend/metal/metal_executor.cpp',
  ) + metal_bridge,
  include_directories: include_dirs,
  cpp_args: cpp_args,
  objcpp_args: objcpp_args,
  dependencies: metal_deps,
)

llvm_lib = static_library(
  'tysor_llvm',
  files('backend/llvm/llvm_codegen.cpp'),
  include_directories: include_dirs,
  cpp_args: cpp_args,
)

train_lib = static_library(
  'tysor_train',
  files(
    'runtime/optimizer.cpp',
    'runtime/train_executor.cpp',
  ),
  include_directories: include_dirs,
  cpp_args: cpp_args,
)

tysor = executable(
  'tysor',
  files(
    'cli/main.cpp',
    'cli/cli_driver.cpp',
  ),
  include_directories: include_dirs,
  cpp_args: cpp_args,
  link_with: [
    cli_common_lib,
    train_lib,
    llvm_lib,
    metal_lib,
    cpu_backward_lib,
    cpu_forward_lib,
    frontend_lib,
  ],
)

lexer_smoke = executable(
  'tysor_lexer_smoke',
  files('tests/lexer_smoke.cpp'),
  include_directories: include_dirs,
  cpp_args: cpp_args,
  link_with: frontend_lib,
)

cli_smoke = executable(
  'tysor_cli_smoke',
  files('tests/cli_smoke.cpp'),
  include_directories: include_dirs,
  cpp_args: cpp_args,
  link_with: [cli_common_lib, frontend_lib],
)

parser_smoke = executable(
  'tysor_parser_smoke',
  files('tests/parser_smoke.cpp'),
  include_directories: include_dirs,
  cpp_args: cpp_args,
  link_with: frontend_lib,
)

semantic_smoke = executable(
  'tysor_semantic_smoke',
  files('tests/semantic_smoke.cpp'),
  include_directories: include_dirs,
  cpp_args: cpp_args,
  link_with: frontend_lib,
)

frontend_ir_smoke = executable(
  'tysor_frontend_ir_smoke',
  files('tests/frontend_ir_smoke.cpp'),
  include_directories: include_dirs,
  cpp_args: cpp_args,
  link_with: frontend_lib,
)

graph_ir_smoke = executable(
  'tysor_graph_ir_smoke',
  files('tests/graph_ir_smoke.cpp'),
  include_directories: include_dirs,
  cpp_args: cpp_args,
  link_with: frontend_lib,
)

ops_smoke = executable(
  'tysor_ops_smoke',
  files('tests/ops_smoke.cpp'),
  include_directories: include_dirs,
  cpp_args: cpp_args,
  link_with: frontend_lib,
)

execution_plan_smoke = executable(
  'tysor_execution_plan_smoke',
  files('tests/execution_plan_smoke.cpp'),
  include_directories: include_dirs,
  cpp_args: cpp_args,
  link_with: frontend_lib,
)

graph_executor_smoke = executable(
  'tysor_graph_executor_smoke',
  files('tests/graph_executor_smoke.cpp'),
  include_directories: include_dirs,
  cpp_args: cpp_args,
  link_with: [cpu_forward_lib, frontend_lib],
)

runtime_bench = executable(
  'tysor_runtime_bench',
  files('bench/runtime_bench.cpp'),
  include_directories: include_dirs,
  cpp_args: cpp_args,
  link_with: [cli_common_lib, cpu_forward_lib, frontend_lib],
)

backward_smoke = executable(
  'tysor_backward_smoke',
  files('tests/backward_smoke.cpp'),
  include_directories: include_dirs,
  cpp_args: cpp_args,
  link_with: [
    cli_common_lib,
    cpu_backward_lib,
    cpu_forward_lib,
    frontend_lib,
  ],
)

train_smoke = executable(
  'tysor_train_smoke',
  files('tests/train_smoke.cpp'),
  include_directories: include_dirs,
  cpp_args: cpp_args,
  link_with: [
    cli_common_lib,
    train_lib,
    cpu_backward_lib,
    cpu_forward_lib,
    frontend_lib,
  ],
)

metal_executor_smoke = executable(
  'tysor_metal_executor_smoke',
  files('tests/metal_executor_smoke.cpp'),
  include_directories: include_dirs,
  cpp_args: cpp_args,
  link_with: [metal_lib, cpu_forward_lib, frontend_lib],
)

llvm_codegen_smoke = executable(
  'tysor_llvm_codegen_smoke',
  files('tests/llvm_codegen_smoke.cpp'),
  include_directories: include_dirs,
  cpp_args: cpp_args,
  link_with: [llvm_lib, cli_common_lib, cpu_forward_lib, frontend_lib],
)

e2e_cli_examples = executable(
  'tysor_e2e_cli_examples',
  files('tests/e2e_cli_examples.cpp'),
  cpp_args: cpp_args,
)

test('lexer_smoke', lexer_smoke)
test('cli_smoke', cli_smoke)
test('parser_smoke', parser_smoke)
test('semantic_smoke', semantic_smoke)
test('frontend_ir_smoke', frontend_ir_smoke)
test('graph_ir_smoke', graph_ir_smoke)
test('ops_smoke', ops_smoke)
test('execution_plan_smoke', execution_plan_smoke)
test('graph_executor_smoke', graph_executor_smoke)
test('backward_smoke', backward_smoke)
test('train_smoke', train_smoke)
test('metal_executor_smoke', metal_executor_smoke)
test('llvm_codegen_smoke', llvm_codegen_smoke)
test(
  'e2e_cli_examples',
  e2e_cli_examples,
  args: [
    tysor.full_path(),
    meson.current_source_dir() / 'examples',
  ],
  depends: tysor,
)
