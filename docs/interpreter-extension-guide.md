# VisionPipe Interpreter Extension Guide

> Step-by-step guide for adding new language features (expressions, statements, keywords, declarations) to the VisionPipe Script (.vsp) interpreter.

---

## Table of Contents

1. [Architecture Overview](#architecture-overview)
2. [The 6-Layer Pattern](#the-6-layer-pattern)
3. [Step-by-Step: Adding `@cli` Hook (Real Example)](#step-by-step-adding-cli-hook-real-example)
4. [Checklist for Any New Feature](#checklist-for-any-new-feature)
5. [Common Patterns](#common-patterns)
6. [File Index](#file-index)

---

## Architecture Overview

The VisionPipe interpreter follows a classic **Lexer → Parser → AST → Interpreter → CLI** pipeline:

```
┌──────────┐     ┌──────────┐     ┌──────────┐     ┌──────────────┐     ┌──────────┐
│  .vsp    │────▶│  Lexer   │────▶│  Parser  │────▶│  Interpreter │────▶│   CLI    │
│  source  │     │  Tokens  │     │   AST    │     │  Execution   │     │  main()  │
└──────────┘     └──────────┘     └──────────┘     └──────────────┘     └──────────┘
                      │                 │                  │                  │
                 lexer.h/cpp      parser.h/cpp      interpreter.h/cpp    main.cpp
                                   ast.h/cpp
```

| Layer | Purpose | Key Files |
|-------|---------|-----------|
| **Lexer** | Tokenizes source text into `Token` stream | `include/interpreter/lexer.h`, `src/interpreter/lexer.cpp` |
| **Parser** | Recursive-descent parser: Tokens → AST | `include/interpreter/parser.h`, `src/interpreter/parser.cpp` |
| **AST** | Tree data structures representing the program | `include/interpreter/ast.h`, `src/interpreter/ast.cpp` |
| **Interpreter** | Walks AST and executes it | `include/interpreter/interpreter.h`, `src/interpreter/interpreter.cpp` |
| **Items** | Built-in functions (`video_cap`, `cvt_color`, etc.) | `include/interpreter/items/*.h`, `src/interpreter/items/*.cpp` |
| **CLI** | Command-line entry point | `src/cli/main.cpp` |

---

## The 6-Layer Pattern

Every new language feature touches these layers in order:

```
1. LEXER    — Add TokenType + keyword mapping + scan logic
2. AST      — Add ASTNodeType + node struct + toString() + visitor method
3. PARSER   — Add parsing method + wire into program()/statement()/expression()
4. INTERP   — Add storage + accessors + execution logic
5. CLI      — Add command dispatch + argument handling
6. BUILD    — Build with build.sh, fix warnings/errors
```

---

## Step-by-Step: Adding `@cli` Hook (Real Example)

This is the exact implementation of the `@cli` feature that was added to the codebase. Use it as a template.

### Feature Specification

```vsp
@cli capture [camera: string = "/dev/video0", filename: string = "image.png"]
pipeline capture_image(let camera, let filename)
    video_cap(camera)
    imwrite(filename)
end
```

- `@cli <command>` declares a CLI-callable pipeline hook
- Optional `[params]` with type annotations (`int`, `float`, `string`, `bool`)
- All params are optional with defaults
- `visionpipe capture --camera /dev/video2` executes the pipeline with converted args
- `visionpipe capture --help` auto-generates help text

---

### Layer 1: Lexer

#### 1a. Add `TokenType` enum entry

**File:** `include/interpreter/lexer.h`

```cpp
enum class TokenType {
    // ... existing keywords ...
    KW_PARAMS,          // params (runtime parameter declaration)
    KW_ON_PARAMS,       // on_params (runtime parameter change handler)
    KW_CLI,             // @cli (callable pipeline hook to cli declaration)  ← ADD

    // Operators
    OP_ARROW,           // -> (cache output)
    // ...
};
```

**Rule:** New keyword tokens go in the keyword section (between `KW_*` entries), **before** the `// Operators` comment. Always add a trailing comma.

#### 1b. Add keyword mapping

**File:** `src/interpreter/lexer.cpp`

```cpp
const std::unordered_map<std::string, TokenType> Lexer::_keywords = {
    // ... existing entries ...
    {"@cli", TokenType::KW_CLI}  // ← ADD (note: starts with @)
};
```

**Rule:** If the keyword starts with a special character like `@`, it won't be caught by `scanIdentifierOrKeyword()` (which only matches `[a-zA-Z_]`). You must handle it in `scanToken()`.

#### 1c. Handle special-character keywords in `scanToken()`

**File:** `src/interpreter/lexer.cpp` — inside the `@` handling block:

```cpp
// Parameter reference @name
if (c == '@') {
    advance();
    if (!isAtEnd() && (std::isalpha(current()) || current() == '_')) {
        SourceLocation atLoc = startLoc;
        std::string name;
        while (!isAtEnd() && (std::isalnum(current()) || current() == '_')) {
            name += advance();
        }
        // NEW: Check for @cli keyword before treating as generic @param
        if (name == "cli") {
            return Token(TokenType::KW_CLI, atLoc, "@" + name);
        }
        Token token(TokenType::OP_AT, atLoc, "@" + name);
        token.value = name;
        return token;
    }
    return Token(TokenType::OP_AT, startLoc, "@");
}
```

**Rule:** Special-character keywords must be intercepted **before** the generic handler for that character.

#### 1d. Update `typeToString()` switch

**File:** `src/interpreter/lexer.cpp`

```cpp
case TokenType::KW_ON_PARAMS: return "ON_PARAMS";
case TokenType::KW_CLI:      return "CLI";        // ← ADD
case TokenType::OP_AT:        return "AT";
```

#### 1e. Update `isKeyword()` range check

**File:** `src/interpreter/lexer.cpp`

```cpp
bool Token::isKeyword() const {
    return type >= TokenType::KW_PIPELINE && type <= TokenType::KW_CLI;  // ← UPDATE upper bound
}
```

**Rule:** The `isKeyword()` range check must span from the first to the last `KW_*` enum value.

---

### Layer 2: AST

#### 2a. Add `ASTNodeType` enum entry

**File:** `include/interpreter/ast.h`

```cpp
enum class ASTNodeType {
    // ... existing entries ...
    // Declarations
    PIPELINE_DECL,
    CONFIG_DECL,
    CLI_HOOK_DECL,      // ← ADD: @cli hook declaration

    // Root
    PROGRAM
};
```

**Rule:** New declaration types go in the `// Declarations` section. New statement types go in `// Statements`. New expression types go in `// Expressions`.

#### 2b. Define the AST node struct

**File:** `include/interpreter/ast.h` — place near other declaration structs:

```cpp
/**
 * @brief CLI parameter definition
 */
struct CliParam {
    std::string name;
    ValueType type;          // int, float, string, bool
    std::optional<std::shared_ptr<Expression>> defaultValue;
    SourceLocation location;
};

/**
 * @brief CLI hook declaration (@cli command [params])
 *
 * @cli capture [camera: string = "/dev/video0", filename: string = "image.png"]
 */
struct CliHookDecl : ASTNode {
    std::string commandName;                          // e.g., "capture"
    std::vector<CliParam> params;                     // CLI parameters
    std::string pipelineName;                         // The pipeline this hooks to
    std::vector<std::string> pipelineParamNames;      // Which pipeline params to bind

    CliHookDecl() : ASTNode(ASTNodeType::CLI_HOOK_DECL) {}
    std::string toString(int ind = 0) const override;
};
```

**Rule:** Every AST node struct must:
- Inherit from `ASTNode` (declarations), `Statement`, or `Expression`
- Call the parent constructor with the correct `ASTNodeType`
- Declare `toString(int ind = 0) const override`

#### 2c. Add to `Program` root node

**File:** `include/interpreter/ast.h`

```cpp
struct Program : ASTNode {
    // ... existing fields ...
    std::vector<std::shared_ptr<CliHookDecl>> cliHooks;  // ← ADD: @cli declarations
    // ...
};
```

#### 2d. Add `toString()` implementation

**File:** `src/interpreter/ast.cpp`

```cpp
std::string CliHookDecl::toString(int ind) const {
    std::ostringstream oss;
    oss << indent(ind) << "@cli " << commandName;
    if (!params.empty()) {
        oss << " [";
        for (size_t i = 0; i < params.size(); ++i) {
            if (i > 0) oss << ", ";
            oss << params[i].name << ": " << valueTypeToString(params[i].type);
            if (params[i].defaultValue.has_value()) {
                oss << " = " << (*params[i].defaultValue)->toString(0);
            }
        }
        oss << "]";
    }
    oss << "\n" << indent(ind) << "pipeline " << pipelineName << " ... end";
    return oss.str();
}
```

#### 2e. Add visitor method

**File:** `include/interpreter/ast.h` — in `ASTVisitor` class:

```cpp
class ASTVisitor {
public:
    // ... existing visit methods ...
    virtual void visit(CliHookDecl& node) = 0;  // ← ADD
    virtual void visit(Program& node) = 0;
};
```

---

### Layer 3: Parser

#### 3a. Declare parsing method in header

**File:** `include/interpreter/parser.h` — in the private section:

```cpp
    std::shared_ptr<Statement> paramDeclStatement();
    std::shared_ptr<Statement> onParamsStatement();
    std::shared_ptr<CliHookDecl> cliHookDeclaration();  // ← ADD
```

#### 3b. Wire into `program()` top-level dispatch

**File:** `src/interpreter/parser.cpp` — in `Parser::program()`:

```cpp
            } else if (check(TokenType::KW_CLI)) {
                prog->cliHooks.push_back(cliHookDeclaration());  // ← ADD
            } else if (check(TokenType::KW_PIPELINE)) {
```

**Rule:** The order of checks in `program()` matters. `@cli` must be checked **before** `pipeline` since `@cli` is followed by a pipeline declaration.

#### 3c. Implement the parsing method

**File:** `src/interpreter/parser.cpp`

```cpp
std::shared_ptr<CliHookDecl> Parser::cliHookDeclaration() {
    auto hook = std::make_shared<CliHookDecl>();
    hook->location = current().location;

    consume(TokenType::KW_CLI, "Expected '@cli'");
    Token cmdToken = consume(TokenType::IDENTIFIER, "Expected command name after @cli");
    hook->commandName = cmdToken.asString();

    // Optional parameters: [name: type = default, ...]
    if (match(TokenType::LBRACKET)) {
        while (!check(TokenType::RBRACKET) && !isAtEnd()) {
            CliParam param;
            param.location = current().location;

            Token nameTok = consume(TokenType::IDENTIFIER, "Expected parameter name");
            param.name = nameTok.asString();

            // Optional :type
            if (match(TokenType::OP_COLON)) {
                Token typeTok = consume(TokenType::IDENTIFIER,
                    "Expected type (int, float, string, bool)");
                std::string tn = typeTok.asString();
                if (tn == "int") param.type = ValueType::INTEGER;
                else if (tn == "float") param.type = ValueType::FLOAT;
                else if (tn == "string") param.type = ValueType::STRING;
                else if (tn == "bool") param.type = ValueType::BOOLEAN;
                else throw error("Unsupported CLI param type: " + tn);
            } else {
                param.type = ValueType::STRING;
            }

            // Optional = default value
            if (match(TokenType::OP_ASSIGN)) {
                param.defaultValue = expression();
            }

            hook->params.push_back(std::move(param));
            if (!match(TokenType::OP_COMMA)) break;
        }
        consume(TokenType::RBRACKET, "Expected ']' after @cli params");
    }

    // Next must be a pipeline declaration
    consume(TokenType::KW_PIPELINE, "Expected 'pipeline' after @cli");
    Token pipeNameToken = consume(TokenType::IDENTIFIER, "Expected pipeline name");
    hook->pipelineName = pipeNameToken.asString();

    // Read pipeline parameters to know binding names
    if (match(TokenType::LPAREN)) {
        if (!check(TokenType::RPAREN)) {
            do {
                if (match(TokenType::KW_LET)) { /* skip */ }
                if (match(TokenType::KW_GLOBAL)) { /* skip */ }
                if (check(TokenType::IDENTIFIER)) {
                    Token pName = advance();
                    hook->pipelineParamNames.push_back(pName.asString());
                }
                if (match(TokenType::OP_COLON)) {
                    if (check(TokenType::IDENTIFIER)) advance();
                }
                if (match(TokenType::OP_ASSIGN)) {
                    expression();  // parse and discard
                }
            } while (match(TokenType::OP_COMMA));
        }
        consume(TokenType::RPAREN, "Expected ')'");
    }

    // Skip cache output arrow if present
    if (match(TokenType::OP_ARROW)) {
        if (match(TokenType::KW_GLOBAL)) { /* skip */ }
        if (check(TokenType::STRING_LITERAL) || check(TokenType::IDENTIFIER)) {
            advance();
        }
    }

    // Skip pipeline body until 'end'
    while (!check(TokenType::KW_END) && !isAtEnd()) {
        advance();
    }
    consume(TokenType::KW_END, "Expected 'end' after pipeline body");

    return hook;
}
```

**Key parsing patterns used:**
- `consume(type, msg)` — require a token, throw if missing
- `match(type)` — try to consume, return bool
- `check(type)` — look ahead without consuming
- `expression()` — parse a full expression
- `advance()` — consume current token unconditionally

---

### Layer 4: Interpreter

#### 4a. Add storage to interpreter header

**File:** `include/interpreter/interpreter.h` — in the private section:

```cpp
    // Loaded programs and pipelines
    std::vector<std::shared_ptr<Program>> _loadedPrograms;
    std::unordered_map<std::string, std::shared_ptr<PipelineDecl>> _pipelines;

    // CLI hooks (registered from @cli declarations)
    std::unordered_map<std::string, std::shared_ptr<CliHookDecl>> _cliHooks;  // ← ADD
```

#### 4b. Add public accessor methods

**File:** `include/interpreter/interpreter.h` — in the public section:

```cpp
    // =========================================================================
    // CLI hook management
    // =========================================================================

    std::shared_ptr<CliHookDecl> getCliHook(const std::string& name) const;
    bool hasCliHook(const std::string& name) const;
    std::vector<std::string> getCliHookNames() const;
```

#### 4c. Register hooks in `registerPipelines()`

**File:** `src/interpreter/interpreter.cpp`

```cpp
void Interpreter::registerPipelines(std::shared_ptr<Program> program) {
    for (const auto& pipeline : program->pipelines) {
        _pipelines[pipeline->name] = pipeline;
    }

    // Register CLI hooks
    for (const auto& hook : program->cliHooks) {
        _cliHooks[hook->commandName] = hook;  // ← ADD
    }

    // ... rest of existing code ...
}
```

#### 4d. Implement accessor methods

**File:** `src/interpreter/interpreter.cpp`

```cpp
std::shared_ptr<CliHookDecl> Interpreter::getCliHook(const std::string& name) const {
    auto it = _cliHooks.find(name);
    if (it != _cliHooks.end()) return it->second;
    return nullptr;
}

bool Interpreter::hasCliHook(const std::string& name) const {
    return _cliHooks.count(name) > 0;
}

std::vector<std::string> Interpreter::getCliHookNames() const {
    std::vector<std::string> names;
    names.reserve(_cliHooks.size());
    for (const auto& [name, _] : _cliHooks) names.push_back(name);
    return names;
}
```

---

### Layer 5: CLI (Interactive Shell Dispatch)

`@cli` hooks are exposed in the **interactive CLI shell** started with `visionpipe run <script.vsp> --cli`. They add custom callable commands available at the `visionpipe>` prompt.

#### 5a. Add `convertCliArg` helper (before `cmdRun`)

**File:** `src/cli/main.cpp` — placed before `cmdRun()` so it's in scope:

```cpp
static RuntimeValue convertCliArg(const std::string& s, ValueType type) {
    try {
        switch (type) {
            case ValueType::INTEGER: return RuntimeValue(static_cast<int64_t>(std::stoll(s)));
            case ValueType::FLOAT:   return RuntimeValue(std::stod(s));
            case ValueType::BOOLEAN: {
                std::string lower = s;
                std::transform(lower.begin(), lower.end(), lower.begin(), ::tolower);
                return RuntimeValue(lower == "true" || lower == "1" || lower == "yes");
            }
            case ValueType::STRING:
            default: return RuntimeValue(s);
        }
    } catch (...) {
        return RuntimeValue(s);
    }
}
```

#### 5b. List hooks in `help` output

**File:** `src/cli/main.cpp` — inside the `--cli` interactive loop, in the `cmd == "help"` branch:

```cpp
// List @cli hooks registered in this script
auto hookNames = runtime.interpreter().getCliHookNames();
if (!hookNames.empty()) {
    std::cout << "\nRegistered CLI hooks (@cli):" << std::endl;
    for (const auto& name : hookNames) {
        auto h = runtime.interpreter().getCliHook(name);
        std::cout << "  " << name;
        if (h && !h->params.empty()) {
            std::cout << " [";
            for (size_t i = 0; i < h->params.size(); ++i) {
                if (i > 0) std::cout << ", ";
                std::cout << h->params[i].name << ": " << valueTypeToString(h->params[i].type);
                if (h->params[i].defaultValue.has_value()) {
                    std::cout << " = " << (*h->params[i].defaultValue)->toString();
                }
            }
            std::cout << "]";
        }
        std::cout << std::endl;
    }
    std::cout << "  help <hook>                - Show help for a specific @cli hook" << std::endl;
}
```

#### 5c. Add `@cli` hook dispatch in the `else` fallback

**File:** `src/cli/main.cpp` — replace the generic `"Unknown command"` else with:

```cpp
} else {
    // Try to match against @cli hooks registered in the script
    auto hook = runtime.interpreter().getCliHook(cmd);
    if (hook) {
        // Read remaining arguments: --key=value or --key value
        std::map<std::string, std::string> hookArgs;
        std::string arg;
        while (iss >> arg) {
            if (arg.size() > 2 && arg[0] == '-' && arg[1] == '-') {
                std::string key = arg.substr(2);
                size_t eq = key.find('=');
                if (eq != std::string::npos) {
                    hookArgs[key.substr(0, eq)] = key.substr(eq + 1);
                } else if (iss >> arg) {
                    hookArgs[key] = arg;
                }
            }
        }

        // Build pipeline arguments from hook params
        std::vector<RuntimeValue> args;
        for (const auto& cliParam : hook->params) {
            auto it = hookArgs.find(cliParam.name);
            if (it != hookArgs.end()) {
                args.push_back(convertCliArg(it->second, cliParam.type));
            } else if (cliParam.defaultValue.has_value()) {
                args.push_back(runtime.interpreter().evaluate(*cliParam.defaultValue));
            } else {
                args.push_back(RuntimeValue());
            }
        }

        std::cout << "[VisionPipe] Running hook: " << hook->commandName
                  << " -> pipeline: " << hook->pipelineName << std::endl;
        cv::Mat result = runtime.executePipeline(hook->pipelineName, args);
        (void)result;
    } else if (cmd == "help") {
        // help <hook-name>?
        std::string hookName;
        iss >> hookName;
        auto helpHook = runtime.interpreter().getCliHook(hookName);
        if (helpHook) {
            // Print hook-specific help with params/types/defaults
            std::cout << "Command: " << helpHook->commandName << std::endl;
            std::cout << "Pipeline: " << helpHook->pipelineName << std::endl;
            if (!helpHook->params.empty()) {
                std::cout << "\nParameters (all optional):" << std::endl;
                for (const auto& p : helpHook->params) {
                    std::cout << "  " << p.name << " <" << valueTypeToString(p.type) << ">";
                    if (p.defaultValue.has_value()) {
                        std::cout << "  (default: " << (*p.defaultValue)->toString() << ")";
                    }
                    std::cout << std::endl;
                }
            }
            std::cout << "\nUsage: " << helpHook->commandName;
            for (const auto& p : helpHook->params) {
                std::cout << " --" << p.name << " <" << valueTypeToString(p.type) << ">";
            }
            std::cout << std::endl;
        } else {
            std::cout << "Unknown command: " << cmd << ". Type 'help' for available commands." << std::endl;
        }
    } else {
        std::cout << "Unknown command: " << cmd << ". Type 'help' for available commands." << std::endl;
    }
}
```

---

### Layer 6: Build

```bash
cd /home/tlamn/Software/vision-pipe
bash build.sh
```

**Common build issues:**
- Missing comma in enum → `error: expected '=' before 'OP_ARROW'`
- Missing `toString()` implementation → linker error
- Missing visitor method → error in any file that implements `ASTVisitor`
- `isKeyword()` range too narrow → `-Wswitch` warning

---

## Checklist for Any New Feature

Use this checklist when adding **any** new language construct:

### If adding a new keyword/statement (e.g., `exec_foo`):

- [ ] **lexer.h**: Add `KW_EXEC_FOO` to `TokenType` enum (keyword section)
- [ ] **lexer.cpp**: Add `{"exec_foo", TokenType::KW_EXEC_FOO}` to `_keywords`
- [ ] **lexer.cpp**: Add `case TokenType::KW_EXEC_FOO: return "EXEC_FOO";` to `typeToString()`
- [ ] **lexer.cpp**: Update `isKeyword()` range if needed
- [ ] **ast.h**: Add `EXEC_FOO_STMT` to `ASTNodeType` enum (statements section)
- [ ] **ast.h**: Define `ExecFooStmt : Statement` struct with `toString()` declaration
- [ ] **ast.h**: Add `virtual void visit(ExecFooStmt& node) = 0;` to `ASTVisitor`
- [ ] **ast.cpp**: Implement `ExecFooStmt::toString()`
- [ ] **parser.h**: Declare `std::shared_ptr<Statement> execFooStatement();`
- [ ] **parser.cpp**: Add `if (check(TokenType::KW_EXEC_FOO)) return execFooStatement();` to `statement()`
- [ ] **parser.cpp**: Implement `Parser::execFooStatement()`
- [ ] **interpreter.h**: Declare `void execExecFoo(ExecFooStmt* stmt);`
- [ ] **interpreter.cpp**: Add `case ASTNodeType::EXEC_FOO_STMT:` to `executeStatement()` switch
- [ ] **interpreter.cpp**: Implement `Interpreter::execExecFoo()`
- [ ] **Build**: `bash build.sh`

### If adding a new expression (e.g., `@foo` reference):

- [ ] **lexer.h**: Add token type if needed
- [ ] **lexer.cpp**: Handle in `scanToken()` or `_keywords`
- [ ] **ast.h**: Add `FOO_EXPR` to `ASTNodeType` (expressions section)
- [ ] **ast.h**: Define `FooExpr : Expression` struct
- [ ] **ast.h**: Add visitor method
- [ ] **ast.cpp**: Implement `toString()`
- [ ] **parser.cpp**: Add to `primary()` or appropriate precedence level
- [ ] **interpreter.cpp**: Add to `evalExpression()` switch
- [ ] **interpreter.cpp**: Implement `evalFoo()`
- [ ] **Build**: `bash build.sh`

### If adding a new top-level declaration (e.g., `@cli`):

- [ ] **lexer**: Token type + keyword mapping + scan logic
- [ ] **ast**: Node type + struct + `toString()` + visitor
- [ ] **ast**: Add field to `Program` struct
- [ ] **parser**: Declaration method + wire into `program()`
- [ ] **interpreter**: Storage + accessors + registration in `registerPipelines()`
- [ ] **cli**: Command handler + dispatch in `main()`
- [ ] **Build**: `bash build.sh`

---

## Common Patterns

### Pattern: Consuming a bracketed list

```cpp
consume(TokenType::LBRACKET, "Expected '['");
if (!check(TokenType::RBRACKET)) {
    do {
        // parse one element
        elements.push_back(parseElement());
    } while (match(TokenType::OP_COMMA));
}
consume(TokenType::RBRACKET, "Expected ']'");
```

### Pattern: Optional type annotation

```cpp
if (match(TokenType::OP_COLON)) {
    Token typeTok = consume(TokenType::IDENTIFIER, "Expected type name");
    std::string tn = typeTok.asString();
    if (tn == "int") type = ValueType::INTEGER;
    else if (tn == "float") type = ValueType::FLOAT;
    // ...
}
```

### Pattern: Optional default value

```cpp
if (match(TokenType::OP_ASSIGN)) {
    defaultValue = expression();
}
```

### Pattern: Statement dispatch switch

```cpp
void Interpreter::executeStatement(std::shared_ptr<Statement> stmt) {
    switch (stmt->nodeType) {
        case ASTNodeType::EXEC_SEQ_STMT:
            execExecSeq(static_cast<ExecSeqStmt*>(stmt.get()));
            break;
        // ... add new cases here ...
        default:
            throw std::runtime_error("Unknown statement type");
    }
}
```

### Pattern: Expression evaluation switch

```cpp
RuntimeValue Interpreter::evalExpression(Expression* expr) {
    switch (expr->nodeType) {
        case ASTNodeType::LITERAL_EXPR:
            return evalLiteral(static_cast<LiteralExpr*>(expr));
        // ... add new cases here ...
        default:
            throw std::runtime_error("Unknown expression type");
    }
}
```

---

## File Index

| File | Role |
|------|------|
| `include/interpreter/lexer.h` | `TokenType` enum, `Token` struct, `Lexer` class |
| `src/interpreter/lexer.cpp` | Keyword map, `scanToken()`, `typeToString()` |
| `include/interpreter/ast.h` | `ASTNodeType` enum, all AST node structs, `Program`, `ASTVisitor` |
| `src/interpreter/ast.cpp` | All `toString()` implementations, `Program::findPipeline()` |
| `include/interpreter/parser.h` | `Parser` class with all parsing method declarations |
| `src/interpreter/parser.cpp` | `program()`, `statement()`, `expression()`, all parse methods |
| `include/interpreter/interpreter.h` | `Interpreter` class, `InterpreterConfig` |
| `src/interpreter/interpreter.cpp` | `executeProgram()`, `registerPipelines()`, all `exec*()` methods |
| `include/interpreter/item_registry.h` | `RuntimeValue`, `InterpreterItem`, `ItemRegistry` |
| `src/cli/main.cpp` | CLI entry point, `cmdRun()`, `cmdValidate()`, etc. |
| `build.sh` | Build script |

---

## Usage Example

After implementing `@cli`, create a hook script:

```vsp
# File: hooks.vsp

@cli capture [camera: string = "/dev/video0", filename: string = "image.png"]
pipeline capture_image(let camera, let filename)
    video_cap(camera)
    imwrite(filename)
end

@cli inspect [device: string = "/dev/video0"]
pipeline inspect_device(let device)
    video_cap(device)
    imshow("Inspect")
    wait_key(0)
end
```

Run it:

```bash
# Start the pipeline in interactive CLI mode
visionpipe run hooks.vsp --cli

# At the visionpipe> prompt:
visionpipe> help                          # Lists all built-in commands + @cli hooks
visionpipe> capture                       # Run with defaults
visionpipe> capture --camera /dev/video2 --filename out.png
visionpipe> help capture                  # Show hook-specific help
visionpipe> inspect --device /dev/video0
visionpipe> quit
```