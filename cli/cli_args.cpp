#include "cli_args.h"
#include "diagnostic.h"

#include <cerrno>
#include <cstdlib>
#include <limits>
#include <utility>

namespace {

// Helper function to create standard CLI diagnostic errors
Diagnostic cli_error(std::string message) {
  return Diagnostic::error(DiagnosticCode::CliError, std::move(message));
}

// Parses a string backend identifier into the corresponding BackendKind enum.
std::variant<BackendKind, Diagnostic> parse_backend(const std::string &value) {
  if (value == "host" || value == "Host" || value == "cpu") {
    return BackendKind::Host;
  }
  if (value == "llvm") {
    return BackendKind::Llvm;
  }
  if (value == "metal") {
    return BackendKind::Metal;
  }
  if (value == "pytorch") {
    return BackendKind::PyTorch;
  }
  if (value == "cuda") {
    return BackendKind::Cuda;
  }
  if (value == "rocm") {
    return BackendKind::Rocm;
  }
  return cli_error("unknown backend: " + value);
}

// Parses a shape specification string in the format "name=dim1xdim2x..."
std::variant<std::pair<std::string, std::vector<std::int64_t>>, Diagnostic>
parse_shape_spec(const std::string &spec) {
  // Find the separator between the tensor name and its dimensions
  const std::size_t equals = spec.find('=');
  if (equals == std::string::npos || equals == 0 || equals + 1 >= spec.size()) {
    return cli_error("expected --shape name=dimxdim, got '" + spec + "'");
  }

  std::string name = spec.substr(0, equals);
  std::vector<std::int64_t> dims;
  std::size_t start = equals + 1;
  std::size_t total_elements = 1;
  constexpr std::size_t max_floats = std::numeric_limits<std::size_t>::max() / sizeof(float);

  // Parse dimensions separated by 'x'
  while (start <= spec.size()) {
    const std::size_t end = spec.find('x', start);
    const std::string part = spec.substr(
        start, end == std::string::npos ? std::string::npos : end - start);
    if (part.empty()) {
      return cli_error("invalid dimension '' in shape '" + spec + "'");
    }

    // Convert the dimension string to an integer
    char *parsed_end = nullptr;
    errno = 0;
    const long long value = std::strtoll(part.c_str(), &parsed_end, 10);
    if (errno == ERANGE || parsed_end == part.c_str() || *parsed_end != '\0' ||
        value <= 0) {
      return cli_error("invalid dimension '" + part + "' in shape '" + spec +
                       "'");
    }
    const auto uval = static_cast<std::size_t>(value);
    if (uval > max_floats / total_elements) {
      return cli_error("shape '" + spec + "' exceeds maximum tensor size");
    }
    total_elements *= uval;
    dims.push_back(static_cast<std::int64_t>(value));

    if (end == std::string::npos) {
      break;
    }
    start = end + 1;
  }

  if (dims.empty()) {
    return cli_error("shape '" + spec +
                     "' must contain at least one dimension");
  }
  return std::make_pair(std::move(name), std::move(dims));
}

} // namespace

const char *backend_name(BackendKind backend) {
  switch (backend) {
  case BackendKind::Host:
    return "host";
  case BackendKind::Llvm:
    return "llvm";
  case BackendKind::Metal:
    return "metal";
  case BackendKind::PyTorch:
    return "pytorch";
  case BackendKind::Cuda:
    return "cuda";
  case BackendKind::Rocm:
    return "rocm";
  }
  return "host";
}

std::string usage() {
  return "Usage: tysor <file.ty> [options]\n"
         "\n"
         "Run & Train:\n"
         "  --run                         Run the program (default when no "
         "action/inspect flag is given)\n"
         "  --train                       Run the training loop (requires "
         "config model)\n"
         "  --backward                    Compute and print gradients\n"
         "  --entry <name>                Entry layer/fn name (default: "
         "model)\n"
         "  --shape <name=dimxdim>        Supply input tensor shape, "
         "repeatable\n"
         "  --backend <host|llvm|metal|pytorch|cuda|rocm>\n"
         "                                Execution backend (default: host)\n"
         "  -o, --output <path>           Write compiled binary (--backend llvm) or IR (--emit-llvm) to path\n"
         "\n"
         "Inspect & Debug:\n"
         "  --emit-llvm                   Emit textual LLVM IR (.ll) to stdout\n"
         "  --tokens                      Print lexer tokens\n"
         "  --ast                         Print parsed AST\n"
         "  --semantics                   Print semantic analysis summary\n"
         "  --ir                          Print lowered frontend IR\n"
         "  --graph                       Print graph IR\n"
         "  --plan                        Print backend execution plan\n"
         "  --print-pipeline              Print active compiler pipeline\n"
         "  -v, --verbose                 Print compilation summary\n"
         "\n"
         "Info:\n"
         "  --metal-device                Probe native Metal GPU "
         "availability\n"
         "  -h, --help                    Show this help\n"
         "  -V, --version                 Show version\n";
}

CliParseResult parse_cli(const std::vector<std::string> &raw_args) {
  CliOptions options;

  // Loop through arguments, updating options structure and parsing required
  // values
  for (std::size_t index = 0; index < raw_args.size(); ++index) {
    const std::string &arg = raw_args[index];

    if (arg == "--emit-metal") {
      options.emit_metal = true;
    } else if (arg == "--emit-pytorch") {
      options.emit_pytorch = true;
    } else if (arg == "--emit-cuda") {
      options.emit_cuda = true;
    } else if (arg == "--emit-llvm") {
      options.emit_llvm = true;
    } else if (arg == "--run") {
      options.run = true;
    } else if (arg == "--backward") {
      options.backward = true;
    } else if (arg == "--train") {
      options.train = true;
    } else if (arg == "--tokens") {
      options.tokens = true;
    } else if (arg == "--ast") {
      options.ast = true;
    } else if (arg == "--semantics") {
      options.semantics = true;
    } else if (arg == "--ir") {
      options.ir = true;
    } else if (arg == "--graph") {
      options.graph = true;
    } else if (arg == "--plan") {
      options.plan = true;
    } else if (arg == "--print-pipeline") {
      options.print_pipeline = true;
    } else if (arg == "-v" || arg == "--verbose") {
      options.verbose = true;
    } else if (arg == "--entry") {
      if (index + 1 >= raw_args.size()) {
        return cli_error("missing value for --entry");
      }
      options.entry = raw_args[++index];
    } else if (arg == "--backend") {
      if (index + 1 >= raw_args.size()) {
        return cli_error("missing value for --backend");
      }
      auto parsed = parse_backend(raw_args[++index]);
      if (const auto *diagnostic = std::get_if<Diagnostic>(&parsed)) {
        return *diagnostic;
      }
      options.backend = std::get<BackendKind>(parsed);
      options.backend_overridden = true;
    } else if (arg == "--shape") {
      if (index + 1 >= raw_args.size()) {
        return cli_error("missing value for --shape");
      }
      auto parsed = parse_shape_spec(raw_args[++index]);
      if (const auto *diagnostic = std::get_if<Diagnostic>(&parsed)) {
        return *diagnostic;
      }
      auto shape = std::get<std::pair<std::string, std::vector<std::int64_t>>>(
          std::move(parsed));
      options.tensor_shapes.emplace(std::move(shape.first),
                                    std::move(shape.second));
    } else if (arg == "-o" || arg == "--output") {
      if (index + 1 >= raw_args.size()) {
        return cli_error("missing value for " + arg);
      }
      options.output_path = raw_args[++index];
    } else if (!arg.empty() && arg.rfind("--", 0) == 0) {
      // Unrecognized double-dash flag
      return cli_error("unknown option: " + arg);
    } else {
      // Treat anything not matching a flag as the input path
      if (options.input_path.has_value()) {
        return cli_error("multiple input paths provided");
      }
      options.input_path = arg;
    }
  }

  if (!options.input_path.has_value()) {
    return cli_error("missing input path");
  }

  const bool has_explicit_action =
      options.run || options.backward || options.train || options.tokens ||
      options.ast || options.semantics || options.ir || options.graph ||
      options.plan || options.emit_metal || options.emit_pytorch ||
      options.emit_cuda || options.emit_llvm || options.output_path.has_value();
  if (!has_explicit_action) {
    options.run = true;
  }

  return options;
}
