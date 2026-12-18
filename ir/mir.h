#pragma once

#include "arena.h"
#include "diagnostic.h"
#include "lexer.h"
#include "parser.h"
#include "semantic_analyzer.h"

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <variant>
#include <vector>

// MIR is the checked, compiler-friendly form of the program.
//
// Parser AST answers: "what syntax did the user write?"
// MIR answers: "what did that syntax mean after semantic analysis?"
//
// This layer keeps resolved types, resolved call shapes, evaluated config
// constants, and desugared expressions before Graph IR turns them into runtime
// operations.

// Type categories used by lowered expressions, declarations, functions,
// configs, and execution metadata.
// --- MIR Types ---

enum class MirTypeKind {
  Unknown,
  Int,
  Float,
  Bool,
  Tensor,
  Tuple,
  List,
  Callable,
  None,
  Str,
  Struct,
  Enum,
};

// Lowered type. This is similar to parser Type, but belongs to MIR so
// later compiler stages do not need to keep consulting AST nodes. It captures
// the exact evaluated type for variables, expressions, and functions.
struct MirType {
  MirTypeKind kind = MirTypeKind::None;
  std::vector<MirType> elements;
  std::shared_ptr<MirType> callableReturn;
  std::optional<std::string> scalarDtype;
  std::optional<std::string> tensorDtype;
  std::optional<std::string> tensorShapeExpr;
  std::optional<std::size_t> tensorRank;
  std::optional<std::string> structName;
  std::optional<std::string> enumName;

  // Factory methods for creating common MirType instances.
  static MirType unknown();
  static MirType intType();
  static MirType int16();
  static MirType int32();
  static MirType int64();
  static MirType floatType();
  static MirType float16();
  static MirType float32();
  static MirType float64();
  static MirType boolType();
  static MirType strType();
  static MirType tensor(std::optional<std::string> dtype,
                       std::optional<std::string> shape_expr,
                       std::optional<std::size_t> rank);
  static MirType tuple(std::vector<MirType> elements);
  static MirType list(std::vector<MirType> elements);
  static MirType callable(MirType returnType);
  static MirType voidType();
  static MirType none();
  static MirType str();
  static MirType structType(std::string name);
  static MirType enumType(std::string name);
};

// Compile-time value used for constants and evaluated config fields.
// Example: a config field `hidden = 128` becomes MirValue::intValue(128).
// --- Compile-Time Values ---

struct MirValue;
struct MirTupleValue {
  std::vector<MirValue> values;
};
struct MirListValue {
  std::vector<MirValue> values;
};
struct MirEnumValue {
  std::string enumName;
  std::string variantName;
  std::int64_t ordinal = 0;
};

struct MirValue {
  using Storage =
      std::variant<std::monostate, std::int64_t, double, bool, std::string,
                   MirTupleValue, MirListValue, MirEnumValue>;
  Storage value;

  // Factory methods to create values of different types.
  static MirValue none();
  static MirValue intValue(std::int64_t value);
  static MirValue floatValue(double value);
  static MirValue boolValue(bool value);
  static MirValue stringValue(std::string value);
  static MirValue tupleValue(std::vector<MirValue> values);
  static MirValue listValue(std::vector<MirValue> values);
  static MirValue enumValue(std::string enumName, std::string variantName,
                           std::int64_t ordinal);
};

// Compiler-level binary operators. These replace raw parser TokenType operators
// like Plus, Minus, EqualEqual, etc.
// this is used by graph node, why this enum also include lt, gt.
// --- MIR Expressions ---

enum class MirBinaryOp {
  Add,
  Sub,
  Mul,
  Div,
  FloorDiv,
  Eq,
  NotEq,
  Lt,
  Gt,
  LtEq,
  GtEq,
  And,
  Or,
  Not,
};

struct MirExpr;
using MirExprPtr = MirExpr *;

// Lowered call argument. `name` preserves keyword arguments; `value` is already
// lowered and typed.
struct MirCallArg {
  std::optional<std::string> name;
  MirExprPtr value;
};

struct MirConstantExpr {
  MirValue value;
};

// Resolved variable reference. The expression wrapper carries the MirType, so
// the variable node only needs the symbol name.
struct MirVarExpr {
  std::string symbol;
};

// Normal call that produces a value immediately, like relu(x) or sqrt(x).
struct MirCallExpr {
  std::string callee;
  std::vector<MirCallArg> args;
};

// Applying a callable value to arguments. Example: if dense is a linear layer,
// dense(x) lowers to MirApplyExpr.
struct MirApplyExpr {
  MirExprPtr callee;
  std::vector<MirCallArg> args;
};

struct MirTupleExpr {
  std::vector<MirExprPtr> elements;
};

struct MirListExpr {
  std::vector<MirExprPtr> elements;
};

struct MirBinaryExpr {
  MirBinaryOp op = MirBinaryOp::Add;
  MirExprPtr lhs;
  MirExprPtr rhs;
};

struct MirIfThenElseExpr {
  MirExprPtr condition;
  MirExprPtr thenExpr;
  MirExprPtr elseExpr;
};

struct MirConstructExpr {
  std::string structName;
  std::vector<std::pair<std::string, MirExprPtr>> fields;
};

struct MirFieldAccessExpr {
  MirExprPtr object;
  std::string fieldName;
};

using MirExprKind =
    std::variant<MirConstantExpr, MirVarExpr, MirCallExpr, MirApplyExpr,
                 MirTupleExpr, MirListExpr, MirBinaryExpr, MirIfThenElseExpr,
                 MirConstructExpr, MirFieldAccessExpr>;

// A lowered expression. Compared with AST Expr, this adds the resolved type and
// uses meaning-level expression nodes instead of syntax-only nodes. This
// structure holds the evaluated result type alongside the expression variant.
struct MirExpr {
  MirType type;
  MirExprKind kind;

  // Factory methods for creating specific MirExpr nodes.
  static MirExprPtr constant(Arena &arena, MirValue value, MirType type);
  static MirExprPtr var(Arena &arena, std::string symbol, MirType type);
  static MirExprPtr call(Arena &arena, std::string callee,
                        std::vector<MirCallArg> args, MirType type);
  static MirExprPtr layerCtor(Arena &arena, std::string callee,
                             std::vector<MirCallArg> args, MirType type);
  static MirExprPtr apply(Arena &arena, MirExprPtr callee,
                         std::vector<MirCallArg> args, MirType type);
  static MirExprPtr tuple(Arena &arena, std::vector<MirExprPtr> elements,
                         MirType type);
  static MirExprPtr list(Arena &arena, std::vector<MirExprPtr> elements,
                        MirType type);
  static MirExprPtr binary(Arena &arena, MirBinaryOp op, MirExprPtr lhs,
                          MirExprPtr rhs, MirType type);
  static MirExprPtr ifThenElse(Arena &arena, MirExprPtr condition,
                              MirExprPtr thenExpr, MirExprPtr elseExpr,
                              MirType type);
  static MirExprPtr
  construct(Arena &arena, std::string structName,
            std::vector<std::pair<std::string, MirExprPtr>> fields, MirType type);
  static MirExprPtr fieldAccess(Arena &arena, MirExprPtr object,
                               std::string fieldName, MirType type);
};

// --- MIR Statements ---

struct MirStmt;

// Lowered variable declaration. If hasValue is false, value may be null.
// Graph-local declarations usually need a value because graph lowering is
// expression-driven.
struct MirVarDeclStmt {
  std::string name;
  MirType type;
  MirExprPtr value;
  bool hasValue = false;
};

struct MirAssignStmt {
  std::string name;
  MirExprPtr value;
};

struct MirReturnStmt {
  MirExprPtr value;
};

struct MirExprStmt {
  MirExprPtr value;
};

struct MirElifBody {
  MirExprPtr condition;
  std::vector<MirStmt> body;
};

struct MirIfStmt {
  MirExprPtr condition;
  std::vector<MirStmt> thenBody;
  std::vector<MirElifBody> elifBodies;
  std::vector<MirStmt> elseBody;
};

struct MirLoopStmt {
  bool isRange = false;
  std::optional<std::string> iterVar;
  MirType iterType;
  MirExprPtr condition = nullptr;
  MirExprPtr rangeStart = nullptr;
  MirExprPtr rangeEnd = nullptr;
  std::vector<MirStmt> body;
};

struct MirBreakStmt {};

struct MirFieldAssignStmt {
  std::string rootVar;
  std::vector<std::string> fieldPath;
  MirExprPtr value;
};

using MirStmtKind =
    std::variant<MirVarDeclStmt, MirAssignStmt, MirFieldAssignStmt, MirReturnStmt,
                 MirExprStmt, MirIfStmt, MirLoopStmt, MirBreakStmt>;

// Lowered statement. AST ScopeStmt has already been expanded into vectors of
// MirStmt inside functions, layers, and branches.
struct MirStmt {
  MirStmtKind kind;
};

// --- Functions, Layers, Configs & User Types ---

// Lowered function.// Lowered function. Represents a pure, stateless callable.
struct MirFunction {
  std::string name;
  MirType returnType;
  std::vector<std::pair<std::string, MirType>> params;
  std::vector<std::pair<std::string, MirType>> namedOutputs;
  std::vector<MirStmt> body;
};

// Lowered layer. Represents a stateful neural network module.
struct MirLayer {
  std::string name;
  MirType returnType;
  std::vector<std::pair<std::string, MirType>> params;
  std::vector<std::pair<std::string, MirType>> namedOutputs;
  std::vector<MirStmt> body;
};

// Lowered config. Field initializer expressions have already been evaluated
// into MirValue constants.
struct MirConfig {
  std::string name;
  std::map<std::string, MirValue> fields;
};

struct MirStructField {
  std::string name;
  MirType type;
  MirExprPtr defaultValue = nullptr;
};

struct MirStructDecl {
  std::string name;
  std::vector<MirStructField> fields;
};

struct MirEnumDecl {
  std::string name;
  std::vector<std::string> variants;
};

// Lowered training config. These vectors are the MIR normalized view of
// train options before execution-plan expansion.
// --- Training Config & Execution Plan ---

struct MirTrain {
  std::string name;
  std::vector<MirValue> backends;
  std::vector<MirValue> optimizers;
  std::vector<MirValue> learningRates;
  std::vector<std::string> objectiveSymbols;
  std::vector<MirValue> iterations;
  std::size_t variantCount = 1;
  std::map<std::string, MirValue> extraProperties;
};

// Where a train objective symbol came from after resolving it against model
// params, outputs, or locals.
enum class ObjectiveSource {
  Param,
  Output,
  Local,
  Unknown,
};

// One concrete run derived from a model + train config combination.
struct MirExecutionRun {
  std::string runName;
  std::string modelName;
  std::string trainName;
  std::optional<MirValue> backend;
  std::optional<MirValue> optimizer;
  std::optional<MirValue> learningRate;
  std::optional<std::string> objectiveSymbol;
  ObjectiveSource objectiveSource = ObjectiveSource::Unknown;
  MirType objectiveType;
  std::optional<MirValue> iteration;
};

// MIR-level execution plan. Later planning stages translate this into
// backend/runtime-specific work.
struct MirExecutionPlan {
  std::string modelEntry;
  std::vector<MirExecutionRun> runs;
};

// Full lowered module produced by MirLowerer.
// --- MIR Module & Lowerer ---

struct MirModule {
  // Arena containing all MIR nodes
  std::unique_ptr<Arena> arena;
  std::vector<MirConfig> configs;
  std::vector<MirEnumDecl> enums;
  std::vector<MirStructDecl> structs;
  std::vector<MirTrain> trains;
  std::vector<MirFunction> functions;
  std::vector<MirLayer> layers;
  std::vector<MirStmt> globals;
  std::optional<MirExecutionPlan> executionPlan;
};

using MirResult = std::variant<MirModule, Diagnostic>;

// Converts parser AST + SemanticInfo into MIR.
// This class drives the lowering process, expanding config values, verifying
// types, and resolving call targets into unambiguous MIR nodes.
class MirLowerer {
public:
  MirLowerer(const Program &program, const SemanticInfo &semantic_info);

  // Performs the lowering pass and returns the resulting module or a
  // diagnostic.
  MirResult lower();

  // Retrieves and clears the most recent diagnostic error encountered.
  [[nodiscard]] std::optional<Diagnostic> takeLastDiagnostic();

private:
  struct EvaluatedConfigField {
    bool inProgress = false;
    bool computed = false;
    MirValue value = MirValue::none();
  };

  const Program &program_;
  const SemanticInfo &semanticInfo_;
  std::map<std::string, const Config *> configDefs_;
  std::map<std::string, const EnumDecl *> enumDefs_;
  std::map<std::string, const StructDecl *> structDefs_;
  // Arena for all allocated MirExprs during lowering
  std::unique_ptr<Arena> arena_;
  std::map<std::string, std::map<std::string, EvaluatedConfigField>>
      configFieldCache_;
  std::map<std::string, MirType> globalSymbols_;
  std::map<std::string, MirType> currentSymbols_;
  std::optional<std::string> currentOwner_;
  std::optional<Diagnostic> lastDiagnostic_;

  std::variant<MirExprPtr, Diagnostic> lowerExpr(const Expr &expr);
  std::variant<MirExprPtr, Diagnostic> lowerLiteralExpr(const Expr &expr);
  std::variant<MirExprPtr, Diagnostic>
  lowerIdentifierExpr(const Expr &expr, const IdentifierExpr &ident);
  std::variant<MirExprPtr, Diagnostic> lowerCallExpr(const Expr &expr,
                                                    const CallExpr &call);
  std::variant<MirExprPtr, Diagnostic> lowerBinaryExpr(const Expr &expr,
                                                      const BinaryExpr &binary);
  std::variant<MirExprPtr, Diagnostic> lowerUnaryExpr(const Expr &expr,
                                                     const UnaryExpr &unary);

  std::variant<MirExprPtr, Diagnostic> lowerArrowExpr(const Expr &expr);
  std::variant<MirExprPtr, Diagnostic> lowerArrowStageExpr(const Expr &expr,
                                                          MirExprPtr current);
  std::variant<MirExprPtr, Diagnostic>
  lowerArrowCallStage(const std::string &callee,
                      const std::vector<CallArgument> &args,
                      const SourceSpan &span, MirExprPtr current);
  std::variant<MirExprPtr, Diagnostic> lowerSemanticArrowCallStage(
      const SemanticCallInfo &call, const std::string &callee,
      const std::vector<CallArgument> &args, MirExprPtr current);
  std::variant<std::vector<MirStmt>, Diagnostic> lowerScope(const Stmt &stmt);
  std::variant<MirStmt, Diagnostic> lowerStmt(const Stmt &stmt);
  std::variant<MirStmt, Diagnostic> lowerReturnStmt(const ReturnStmt &stmt);
  std::variant<MirStmt, Diagnostic> lowerExprStmt(const ExprStmt &stmt);
  std::variant<MirStmt, Diagnostic> lowerVarDeclStmt(const Stmt &parent,
                                                    const VarDecl &stmt);
  std::variant<MirStmt, Diagnostic> lowerAssignStmt(const Stmt &parent,
                                                   const AssignStmt &stmt);
  std::variant<MirStmt, Diagnostic>
  lowerFieldAssignStmt(const Stmt &parent, const FieldAssignStmt &stmt);
  std::variant<MirStmt, Diagnostic> lowerIfStmt(const Stmt &parent,
                                               const IfStmt &stmt);
  std::variant<MirStmt, Diagnostic> lowerLoopStmt(const Stmt &parent,
                                                 const LoopStmt &stmt);
  std::variant<MirStructDecl, Diagnostic> lowerStructDecl(const StructDecl &s);
  std::variant<MirFunction, Diagnostic> lowerFunction(const Function &function);
  std::variant<MirLayer, Diagnostic> lowerLayer(const Layer &layer);
  std::variant<MirConfig, Diagnostic> lowerConfig(const Config &config);
  std::variant<MirTrain, Diagnostic> lowerTrainConfig(const Config &config);
  std::variant<MirExecutionPlan, Diagnostic>
  buildExecutionPlan(const MirModule &module);
  bool resolveObjectiveStmt(const MirStmt &stmt,
                            const std::string &objectiveSymbol,
                            MirExecutionRun &run) const;
  std::variant<MirValue, Diagnostic> evalConstantExpr(const Expr &expr);
  std::variant<std::vector<MirValue>, Diagnostic>
  evalConstantFieldValues(const Expr &expr);
  std::variant<MirValue, Diagnostic>
  evalConfigField(const std::string &configName, const std::string &fieldName,
                  const SourceSpan &span);
  std::variant<MirValue, Diagnostic> evalBinary(TokenType op, const MirValue &lhs,
                                               const MirValue &rhs,
                                               const SourceSpan &span);
  std::variant<MirValue, Diagnostic>
  evalUnary(TokenType op, const MirValue &operand, const SourceSpan &span);
  std::optional<SemanticCallInfo>
  semanticCallForExpr(const Expr &expr, const std::string &callee) const;
  std::optional<SemanticCallInfo>
  semanticCallForArrowStage(const std::string &callee,
                            const SourceSpan &span) const;
  std::optional<SemanticIdentifierInfo>
  semanticIdentifierForExpr(const Expr &expr, const std::string &name) const;
  std::optional<SemanticAssignmentInfo>
  semanticAssignmentForStmt(const Stmt &stmt, const std::string &name) const;
  std::optional<SemanticConfigFieldAccessInfo>
  semanticConfigFieldAccessForExpr(const Expr &expr) const;
  std::optional<SemanticEnumAccessInfo>
  semanticEnumAccessForExpr(const Expr &expr) const;
  std::optional<SemanticDeclarationInfo>
  semanticDeclarationForStmt(const Stmt &stmt, const std::string &name) const;
  std::optional<MirType> semanticTypeForExpr(const Expr &expr) const;
  std::variant<MirType, Diagnostic>
  requiredSemanticTypeForExpr(const Expr &expr, const std::string &context);
  void bindSymbol(const std::string &name, MirType type);
  std::optional<MirType> findSymbol(const std::string &name) const;
  MirType lowerAstType(const Type &type) const;
  Diagnostic error(const std::string &message);
  Diagnostic errorSpan(const SourceSpan &span, const std::string &message);
};


// --- MIR Helpers & Printing ---
MirType lowerType(const Type &type);
std::variant<MirBinaryOp, Diagnostic> lowerBinaryOp(TokenType token,
                                                   const SourceSpan &span);
std::string mirModuleSummary(const MirModule &module);
std::string mirToString(const MirModule &module);
