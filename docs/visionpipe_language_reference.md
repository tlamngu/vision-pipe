# VisionPipe Script Language Reference

**Language:** VisionPipe Script (VSP)  
**File Extension:** `.vsp`  
**Runtime:** VisionPipe interpreter (`visionpipe run <file.vsp>`)

---

## Table of Contents

1. [Overview](#1-overview)
2. [Lexical Structure](#2-lexical-structure)
3. [Types and Values](#3-types-and-values)
4. [The Mat: the Central Data Value](#4-the-mat-the-central-data-value)
5. [Pipelines](#5-pipelines)
6. [Variables and Scope](#6-variables-and-scope)
7. [Expressions](#7-expressions)
8. [Operators](#8-operators)
9. [Control Flow](#9-control-flow)
10. [The Cache System](#10-the-cache-system)
11. [Execution Directives](#11-execution-directives)
12. [Runtime Parameters](#12-runtime-parameters)
13. [YAML / Configuration Files](#13-yaml--configuration-files)
14. [Dict and Array Values](#14-dict-and-array-values)
15. [Imports and Modules](#15-imports-and-modules)
16. [Config Blocks](#16-config-blocks)
17. [Debugging](#17-debugging)
18. [Program Structure](#18-program-structure)
18. [Delay, Timing, and Pausing](#18-delay-timing-and-pausing)
19. [Program Structure](#19-program-structure)
20. [Common Patterns and Idioms](#20-common-patterns-and-idioms)
21. [Common Mistakes and Pitfalls](#21-common-mistakes-and-pitfalls)

---

## 1. Overview

VisionPipe Script (VSP) is a domain-specific language for building real-time computer vision pipelines. It is designed around a single central concept: a **Mat** (an OpenCV matrix / image frame) flows through a sequence of processing **items** (built-in functions). Each pipeline is a named processing unit that receives a Mat, transforms it through a series of items, and produces an output Mat.

VSP is intentionally terse for pipeline steps while offering full control structures (if/while/break/continue), arithmetic, string manipulation, and multi-process/multi-thread execution. It is not a general-purpose scripting language; its primary job is to wire image-processing stages together efficiently.

```
# The simplest complete VisionPipe program
pipeline main
    video_cap(0)
    imshow("Hello VisionPipe")
    wait_key(30)
end

exec_loop main
```

Running this opens camera 0, displays every frame in a window titled "Hello VisionPipe", and loops forever at 30 ms per frame.

---

## 2. Lexical Structure

### 2.1 Source Files

VisionPipe source files use the `.vsp` extension. Files are UTF-8 encoded. Unicode is supported in string literals and optionally in identifiers.

### 2.2 Comments

Single-line comments begin with `#`. Documentation comments (used for doc-string extraction) begin with `##`. Neither form has a block-comment equivalent; each commented line requires its own `#`.

```
# This is a regular comment
## This is a documentation comment for the next pipeline
pipeline my_pipeline
    video_cap(0)   # camera 0
end
```

There is no multi-line comment syntax in VSP. To comment out a large block, prefix every line with `#`.

```
# BAD: /* ... */ does not exist in VSP
# GOOD: prefix every line individually
# video_cap(0)
# imshow("debug")
```

### 2.3 Identifiers

Identifiers are sequences of Unicode letters, digits, and underscores, and must not start with a digit. Pipeline names, variable names, and cache names are all identifiers.

```
# Good identifiers
frame_l
cap_id_0
brightness_value_scaled

# Bad identifiers (will fail to parse)
# 0capture    -- starts with digit
# frame-left  -- hyphen is not allowed
```

### 2.4 Keywords

The following words are reserved by the language and cannot be used as identifiers:

| Keyword | Purpose |
|---|---|
| `pipeline` | Begin a pipeline declaration |
| `end` | Close a pipeline, if, while, or on_params block |
| `let` | Declare a pipeline parameter as local |
| `global` | Declare a global variable or pipeline parameter |
| `cache` | Explicitly cache a value |
| `use` | Load a frame from cache |
| `import` | Import another .vsp file |
| `config` | Begin a configuration block |
| `params` | Declare runtime parameters |
| `on_params` | Register a runtime parameter change handler |
| `if` | Conditional branch |
| `else` | Alternate branch in an if statement |
| `while` | Looping construct |
| `break` | Exit the enclosing loop |
| `continue` | Skip to next iteration of the enclosing loop |
| `return` | Return from a pipeline |
| `exec_seq` | Execute a pipeline once, sequentially |
| `exec_loop` | Execute a pipeline in a continuous loop |
| `exec_multi` | Execute multiple pipelines in parallel threads |
| `exec_sync` | Execute multiple pipelines in parallel with synchronized timestamps |
| `exec_interval` | Execute a pipeline repeatedly on a timer |
| `exec_interval_multi` | Execute multiple pipelines in parallel on a timer |
| `no_interval` | Stop a recurring timer pipeline |
| `exec_rt_seq` | Real-time sequential execution with deadline |
| `exec_rt_multi` | Real-time parallel execution with shared deadline |
| `exec_nasync` | Fire-and-forget async execution |
| `exec_fork` | Fork a child process running a pipeline in a loop |
| `debug_start` | Begin verbose debug logging |
| `debug_end` | End verbose debug logging |
| `true` / `false` | Boolean literals |
| `and` / `or` / `not` | Logical operators (word form) |

### 2.5 String Literals

Strings may be enclosed in either double quotes `"..."` or single quotes `'...'`.

```
named_window("Camera Feed", "autosize")
named_window('Camera Feed', 'autosize')   # equivalent
```

There is no escape-sequence syntax beyond what the underlying C++ string scanning provides. Use plain ASCII for portability.

### 2.6 Numeric Literals

Numbers are stored internally as `double`. Integers and floats share the same token type.

```
create_trackbar("Blur", "Controls", 25, 5)     # integer literals
gaussian_blur(3.5)                             # float literal
libcam_prop(0, "AnalogueGain", 1.5)            # float literal
```

Negative number literals must be written as a unary minus applied to a positive literal:

```
offset = -50
comp_val = -1.0
```

### 2.7 Boolean Literals

```
show_edges = true
ae_enable  = false
```

---

## 3. Types and Values

The VisionPipe runtime supports the following value types:

| Type | Description |
|---|---|
| `INTEGER` | Whole numbers, stored as 64-bit integer internally |
| `FLOAT` | 64-bit floating-point numbers |
| `STRING` | UTF-8 text strings |
| `BOOLEAN` | `true` or `false` |
| `MAT` | An OpenCV `cv::Mat` image matrix |
| `ARRAY` | An ordered list of values; supports subscript `arr[i]` and member methods |
| `DICT` | An ordered string-keyed map; supports subscript `d["key"]`, dot-access `d.key`, and member methods |
| `CACHE_REF` | An internal reference to a named cache slot |
| `VOID` | Absence of a value (uninitialized variable) |

VSP is dynamically typed: variables take the type of the value assigned to them and can be reassigned to a different type.

```vsp
x = 5          # x is now an integer
x = "hello"    # x is now a string (reassignment is allowed)
x = true       # x is now a boolean
arr = [1, 2, 3]   # x is now an array
d   = {a: 1}      # x is now a dict (from parse_yaml_str or parse_yaml)
```

### 3.1 Type Coercion

The interpreter performs implicit coercions in several contexts:

- In arithmetic, numbers and booleans coerce freely (`true` becomes `1`, `false` becomes `0`).
- In logical contexts, any non-zero number or non-empty string is truthy.
- In string concatenation with `+`, both sides are converted to strings automatically.

```vsp
# String concatenation with non-strings (coercion)
label = "Brightness: " + br_val     # br_val is a number, coerced to string
put_text(label, 10, 50, "simplex", 0.5, "white", 1)
```

### 3.2 Array Literals and Access

Arrays are created with bracket syntax or returned by built-in functions like `parse_yaml`.

```vsp
lut = [0, 64, 128, 192, 255]

log(lut.size())     # 5
log(lut[2])         # 128

lut[0] = 10         # in-place element write

# Iteration
i = 0
while i < lut.size()
    log("lut[" + str(i) + "] =", lut[i])
    i = i + 1
end

# Nested arrays
matrix = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
log(matrix[1][2])   # 0 (row 1, column 2)
```

### 3.3 Dict Literals, Access, and Methods

Dicts are created by `parse_yaml` / `parse_yaml_str` / `dict_new()`. They are ordered (insertion order is preserved).

```vsp
# Via YAML parse
config = parse_yaml("config.yaml")
threshold = config["threshold"]
label     = config.label         # dot-access is equivalent to subscript

# Write
config["threshold"] = 200
config.label = "updated"

# Check existence
if config.available("gain")
    g = config["gain"]
end

# Iterate keys
keys = dict_keys(config)
i = 0
while i < keys.size()
    k = keys[i]
    log(k, "=", config[k])
    i = i + 1
end
```

**Dict member methods:**

| Method | Returns | Description |
|---|---|---|
| `d.available("key")` | bool | `true` if the key exists |
| `d.size()` | int | Number of entries |
| `d.get("key")` | value | Read value (same as subscript) |
| `dict_keys(d)` | array | All key names in insertion order |
| `dict_remove(d, "key")` | — | Remove an entry |
| `dict_merge(a, b)` | dict | Merge `b` into `a`, returns `a` |
| `dict_new()` | dict | Create a new empty dict |

---


## 4. The Mat: the Central Data Value

A **Mat** is an OpenCV matrix, most commonly a 2-D image with 1 to 4 channels. Every pipeline has a single implicit "current Mat" that flows from item to item automatically. Most built-in items read the current Mat, transform it, and write the result back as the new current Mat without any explicit assignment.

```
pipeline main
    video_cap(0)          # replaces current Mat with a new camera frame
    cvt_color("bgr2gray") # reads the color Mat, produces a gray Mat
    gaussian_blur(5)      # reads the gray Mat, produces a blurred Mat
    imshow("Output")      # reads the blurred Mat and displays it
end
```

No variable is needed to hold the Mat between steps; the pipeline carries it implicitly.

### 4.1 When Items Do Not Produce a Mat

Some items return a scalar value (e.g., `wait_key()` returns the key code, `trackbar_value()` returns the slider position). In these cases the current Mat is left unchanged.

```
key = wait_key(1)         # returns an int, Mat is not changed
if key == 113
    break
end
```

### 4.2 The Mat and Multiple Branches

When a pipeline uses `use()` to load a Mat from cache, the current Mat is replaced. This is how you juggle multiple frames within one pipeline:

```
pipeline composite
    use(global "frame_a")   # current Mat = frame_a
    resize(640, 480)
    cache("small_a")        # save it

    use(global "frame_b")   # current Mat = frame_b
    resize(640, 480)
    hstack("small_a")       # hstack reads small_a and stacks it
    imshow("Both")
end
```

---

## 5. Pipelines

### 5.1 Declaration

Pipelines are declared at the top level of a file using the `pipeline` keyword and closed with `end`. A pipeline body consists of zero or more statements.

```
pipeline name
    statement
    statement
    ...
end
```

### 5.2 Parameters

A pipeline may declare zero or more parameters in parentheses after its name. Each parameter may be prefixed with `let` (local scope) or `global` (global scope). Without a prefix the behaviour is the same as `let`.

```
pipeline filter_blur(let blur_size)
    use(global "original_frame")
    gaussian_blur(blur_size)
    global_cache("processed_frame")
end
```

Parameters can have default values:

```
pipeline capture(let device_id = 0)
    video_cap(device_id)
    global_cache("latest_frame")
end
```

A pipeline with no parameters is valid and common:

```
pipeline setup
    named_window("Output", "autosize")
    create_trackbar("Blur", "Controls", 25, 5)
end
```

### 5.3 Pipeline-Level Cache Output

A pipeline may optionally declare a cache output target using `->` after the parameter list. The final Mat produced by the pipeline is written to the named cache slot automatically:

```
pipeline read_cap(let cap_id) -> "frame"
    video_cap(cap_id)
    flip("horizontal")
end
```

To write to the global cache:

```
pipeline read_cap(let cap_id) -> global "original_frame"
    video_cap(cap_id)
    flip("horizontal")
end
```

### 5.4 Calling Pipelines

Pipelines are invoked with `exec_seq`, `exec_loop`, `exec_multi`, or through direct call syntax inside another pipeline body:

```
# Calling with exec_seq, with arguments
exec_seq filter_blur(blur_size)

# Calling inside a pipeline body
pipeline main
    exec_seq read_cap(0)
    exec_seq filter_gray
end
```

Pipelines can also be called with named (keyword) arguments, in any order:

```
# Positional call
filter_blur(9)

# Named (keyword) call
filter_blur(blur_size=9)

# Mixed (positional arguments must come first)
adaptive_auto_brightness(@device_path,
    exposure_prop="exposure",  min_exposure=10, max_exposure=5000,
    target=@target_brightness,
    kp=0.8, ki=0.01, kd=0.05
)
```

### 5.5 Recursion

Pipelines can call themselves recursively. The interpreter enforces a maximum recursion depth. Exceeding it raises a runtime error. Use `exec_loop` at the top level for infinite iteration instead of recursion.

```
# BAD: naive recursion without a base case will hit the recursion limit
pipeline run_forever
    video_cap(0)
    imshow("Window")
    exec_seq run_forever    # crashes after hitting the depth limit
end

# GOOD: use exec_loop at the top level for infinite iteration
pipeline main
    video_cap(0)
    imshow("Window")
end
exec_loop main

### 5.6 Explicit Mat passing (Mat-as-parameter)

In addition to the implicit pipeline Mat flow, you can pass OpenCV Mats (and empty Mats) explicitly as arguments to pipeline declarations and built-in functions. 

When you pass a Mat explicitly to a pipeline call:
- The parameter is bound to the Mat as a local variable.
- The pipeline's implicit current Mat (`ctx.currentMat`) is initialized to the pipeline's input frame (typically `ctx.currentMat` at the call site).

```vsp
pipeline process_overlay(frame, config)
    # frame holds the Mat passed in. We can process it or draw on it.
    draw_text("Overlay Text", 10, 30)
end

pipeline main
    video_cap(0)
    # Pass the current implicit Mat (ctx.currentMat) explicitly as a parameter
    process_overlay(ctx.currentMat, config)
end
```

### 5.7 Documentation Comments

A `##` comment immediately before a pipeline declaration is captured as its doc comment and may be used by tooling.

```
## Captures a frame from the specified device, applies a horizontal flip,
## and stores the result in the global cache under "original_frame".
pipeline read_cap(let cap_id) -> global "original_frame"
    video_cap(cap_id)
    flip("horizontal")
end
```

---

## 6. Variables and Scope

### 6.1 Variable Assignment

Variables are assigned with `=`. There is no declaration keyword for local variables; the first assignment creates the variable.

```
key = wait_key(1)
blur_size = blur_val * 2 + 1
label = "Filter mode: " + filter_mode
```

### 6.2 Scope Rules

Every pipeline call pushes a new local scope. Variables assigned without `global` or `let` inside a pipeline are local to that pipeline call and are destroyed when the pipeline returns.

```
pipeline process
    temp = 42          # local to this pipeline call
    imshow("Output")
end
# After exec_seq process, 'temp' does not exist in the caller's scope
```

### 6.3 Global Variables

The `global` keyword declares a variable in the interpreter's global (front) scope, making it visible to all pipelines:

```
global movement_matrix          # declare with no initial value (void)
global counter = 0              # declare with an initial value
```

Inside a pipeline, assigning to a name that was declared globally will write to the global scope:

```
pipeline update
    global movement_matrix = matrix_avg(ml, mr)
end
```

### 6.4 let Parameters

Pipeline parameters declared with `let` are bound in the local scope for the duration of that pipeline call. They behave exactly like local variables:

```
pipeline greet(let name)
    log "Hello, {name}"
end
```

### 6.5 Variables in Worker Threads

When `exec_multi` or `exec_sync` spawns worker threads, each worker starts with a copy of the parent's global scope. After all workers finish, non-void values written to their global scope are merged back into the parent. Local variables are not shared between threads.

### 6.6 Common Scoping Mistake

```
# BAD: trying to read a Mat set inside a worker thread via a variable
pipeline main
    exec_multi [cap_l, cap_r]
    # frame_l is in the global cache, not a local variable.
    imshow("Frame L")   # will display whatever the prior current Mat is

# GOOD: use the global cache for cross-pipeline Mat sharing
pipeline main
    exec_multi [cap_l, cap_r]
    use(global "frame_l")    # correct
    imshow("Frame L")
end
```

---

## 7. Expressions

### 7.1 Literals

```
42          # integer
3.14        # float
"hello"     # string
'world'     # also a string
true        # boolean
false       # boolean
```

### 7.2 Array Literals

Arrays are constructed with `[...]` and used to pass vector arguments to built-in items:

```
in_range([0, 48, 80], [20, 255, 255])
normalize_mean_std([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
```

### 7.3 Identifier References

Any name that resolves to a variable can appear in an expression:

```
blur_size = blur_val * 2 + 1
exec_seq filter_blur(blur_size)
```

### 7.4 Function Call Expressions

A built-in item or pipeline call can appear as an expression when its return value is needed:

```
key = wait_key(1)
filter_mode = trackbar_value("Filter", "Controls")
sinks = discover_sinks()
```

### 7.5 Runtime Parameter References (@name)

The `@name` syntax reads the current value of a declared runtime parameter from the shared parameter store. This is a live read: every evaluation fetches the latest value set by the external controller.

```
params [
    brightness:int=50,
    device_id:int=0
]

pipeline capture
    video_cap source=@device_id
end

pipeline process
    let offset = @brightness - 50
    add_weighted alpha=1.0 beta={offset}
end
```

A `@name` reference used without a corresponding `params [...]` declaration is a runtime error.

### 7.6 Cache Load Expressions

The `"cacheId" -> item(args)` syntax loads a cached Mat and passes it as the input to the item:

```
video_cap(@device_path) -> "raw_bayer"
use("raw_bayer")
gpu_debayer(@bayer_pattern, @debayer_algo, "bgr") -> "color_frame"
```

### 7.7 Subscript Expressions (`obj[idx]`)

Subscript expressions access elements of a dictionary or an array.
- For dictionaries (`DICT`), the index must evaluate to a string representing the key.
- For arrays (`ARRAY`), the index must evaluate to an integer representing the 0-based offset.

```vsp
# Dict lookup
val = config["threshold"]

# Array lookup
first_filter = config["filters"][0]
```

### 7.8 Member Call & Property Access Expressions

- **Property access (`obj.field`)**: Syntactic sugar for subscripting with a string key. `config.camera` is equivalent to `config["camera"]`.
- **Member methods (`obj.method(args)`)**: Calls helper items acting on dictionaries or arrays. The object itself is implicitly passed as the first argument to the underlying VSP item.
  - **Dict methods**: `.has(key)` / `.available(key)` (check presence), `.get(key, default)`, `.set(key, value)`, `.keys()`, `.remove(key)`, `.size()`, `.to_array()`.
  - **Array methods**: `.size()` / `.length()`, `.get(index)`, `.push(value)` / `.add(value)`.

```vsp
# Property dot-access
win_name = config.processing.window_name

# Dict method call
if config.processing.has("enable_greyscale")
    config.processing.set("enable_greyscale", true)
end

# Array method call
config.filters.push(new_filter)
```

---

## 8. Operators

### 8.1 Arithmetic

| Operator | Description | Example |
|---|---|---|
| `+` | Addition or string concatenation | `a + b`, `"val=" + x` |
| `-` | Subtraction or unary negation | `a - b`, `-x` |
| `*` | Multiplication | `a * b` |
| `/` | Division (produces float; division by zero is a runtime error) | `a / b` |
| `%` | Integer modulo | `a % b` |

```
blur_size = blur_val * 2 + 1
gain_val  = gain_raw / 10.0
remainder = frame_count % 10
offset    = @brightness - 50
label     = "AE: " + ae_en
```

### 8.2 Comparison

| Operator | Description |
|---|---|
| `==` | Equal |
| `!=` | Not equal |
| `<` | Less than |
| `<=` | Less than or equal |
| `>` | Greater than |
| `>=` | Greater than or equal |

Comparisons between numbers, strings, or booleans are supported. Cross-type comparisons are a runtime error.

```
if key == 113
    break
end

if meter_val > 3
    meter_val = 3
end
```

### 8.3 Logical

| Operator | Description |
|---|---|
| `&&` or `and` | Logical AND |
| `\|\|` or `or` | Logical OR |
| `!` or `not` | Logical NOT (unary) |

```
if key == 27 or key == 113
    break
end

if ae_en == 1 and gain_raw > 10
    libcam_prop(0, "AnalogueGain", gain_raw)
end

if not @show_edges
    log "Edges disabled"
end
```

### 8.4 Assignment

The assignment operator `=` stores a value in a variable, a dictionary key, or an array element. The left side must be a simple identifier, a subscript expression (`obj[key]`), or a property dot-access expression (`obj.prop`).

```vsp
key        = wait_key(1)
blur_size  = blur_val * 2 + 1
comp_val   = (comp_raw - 20) / 10.0

# Subscript and Dot-Access Assignment
config["threshold"] = 120
config.processing.scale_factor = 1.2
```

### 8.5 Operator Precedence

From highest to lowest:

1. Postfix / Access: Subscript `[]`, Property dot `.`
2. Unary: `!`, `-` (negation), `not`
3. Multiplicative: `*`, `/`, `%`
4. Additive: `+`, `-`
5. Comparison: `<`, `<=`, `>`, `>=`
6. Equality: `==`, `!=`
7. Logical AND: `&&`, `and`
8. Logical OR: `||`, `or`
9. Assignment: `=`

Use parentheses to override precedence:

```vsp
comp_val = (comp_raw - 20) / 10.0
result   = (a + b) * (c - d)
```

### 8.6 The Cache Output Operator (->)

The arrow `->` is a special postfix operator used in two contexts:

**1. Item cache output:** Stores the output Mat of an item into a named cache slot.

```
video_cap(0)       -> "raw_frame"       # local cache
video_cap(0)       -> global "frame"    # global cache
flip("horizontal") -> global "original_frame"
eye(3, "32fc1")    -> "CCM"
```

**2. Pipeline-level cache output:** Declared in the pipeline header to auto-save the final Mat.

```
pipeline read_cap(let cap_id) -> "frame"
    video_cap(cap_id)
    flip("horizontal")
end
```

---

## 9. Control Flow

### 9.1 if / else

```
if condition
    statements
end

if condition
    statements
else
    statements
end
```

There is no `elif` or `else if` keyword. To handle multiple branches, use a series of `if` statements or nest `if`/`else` blocks:

```
# Multiple discrete branches (recommended idiom)
if filter_mode == 0
    exec_seq filter_none
end
if filter_mode == 1
    exec_seq filter_gray
end
if filter_mode == 2
    blur_size = blur_val * 2 + 1
    exec_seq filter_blur(blur_size)
end

# if/else for two-way branching
if ae_en == 0
    exp_us = exp_ms * 1000
    libcam_prop(0, "ExposureTime", exp_us)
else
    exp_us = "Auto"
end
```

Conditions can be any expression. Zero, empty string, and `false` are falsy; everything else is truthy.

```
if @show_edges          # truthy if show_edges is non-zero / non-false
    canny_edge low=50 high=150
end

if not @show_edges
    log "Edge overlay: OFF"
end
```

### 9.2 while

```
while condition
    statements
end
```

```
i = 0
while i < 10
    log "iteration {i}"
    i = i + 1
end
```

### 9.3 break

`break` exits the nearest enclosing `while` loop or `exec_loop`. It is the standard way to stop the main processing loop:

```
pipeline main
    video_cap(0)
    imshow("Camera")
    key = wait_key(1)
    if key == 27   # ESC
        break
    end
    if key == 113  # 'q'
        break
    end
end

exec_loop main   # break inside main will exit this loop
```

`break` inside a `while` loop only exits that `while`; it does not exit an enclosing `exec_loop`.

### 9.4 continue

`continue` skips the rest of the current iteration and proceeds to the next. It is valid in both `while` and `exec_loop` contexts.

```
i = 0
while i < 100
    i = i + 1
    if i % 2 == 0
        continue    # skip even iterations
    end
    log "odd: {i}"
end
```

### 9.5 return

`return` exits the current pipeline immediately, optionally with a value:

```
pipeline check_and_capture(let device_id)
    if device_id < 0
        return         # return with no value (void)
    end
    video_cap(device_id)
    global_cache("latest_frame")
end
```

---

## 10. The Cache System

The cache is a key-value store that maps string names to Mat objects. There are two cache scopes:

- **Local cache:** scoped to the current pipeline execution. Destroyed when the pipeline returns.
- **Global cache:** shared across all pipeline calls and all threads. Persists for the lifetime of the interpreter.

The global cache is thread-safe. When fork children are active, global cache reads/writes are transparently routed through a POSIX shared-memory arena.

### 10.1 Writing to Cache

**Arrow operator (inline cache output):** Attaches to any item or pipeline call.

```
video_cap(0) -> "my_frame"                    # local cache
flip("horizontal") -> global "original_frame" # global cache
eye(3, "32fc1") -> "CCM"
```

**`cache` statement:** Caches the current Mat locally.

```
cache("frame_left")         # cache the current Mat locally
```

**`global_cache` item:** Caches the current Mat globally.

```
global_cache("processed_frame")
```

**`global` statement (inside a pipeline):** Promotes a local cache entry to the global cache.

```
pipeline promote_example
    video_cap(0)
    cache("temp")
    global "temp"        # promote 'temp' to global cache
end
```

### 10.2 Reading from Cache

**`use` statement:** Sets the current Mat to the contents of a cache slot.

```
use("my_frame")               # read from local cache
use(global "original_frame")  # read from global cache
```

If the cache slot is empty and fork children are active, `use(global ...)` gracefully skips the current pipeline iteration instead of passing an empty Mat downstream.

### 10.3 Cache Naming Conventions

Cache names are arbitrary strings. By convention:
- Use `snake_case` for readability.
- Use descriptive names that reflect the frame's stage of processing (`"raw_bayer"`, `"color_frame"`, `"processed_frame"`).
- Global caches shared across pipelines or threads should have stable, well-known names.

### 10.4 Cache Lifetime

Local cache entries are created when first written and destroyed when the pipeline scope exits. Global cache entries persist until the interpreter is destroyed.

### 10.5 Cross-Thread Cache Access

Worker threads spawned by `exec_multi`, `exec_sync`, and `exec_interval` all share the same global cache object. Do not attempt to share local cache entries between threads; use the global cache instead.

```
# BAD: cap_l writes to a local cache; main cannot read it
pipeline cap_l
    video_cap(0)
    cache("frame_l")        # local; invisible outside cap_l
end
pipeline main
    exec_multi [cap_l, cap_r]
    use("frame_l")          # WRONG: empty; frame_l is local to cap_l
end

# GOOD: global cache for cross-pipeline sharing
pipeline cap_l
    video_cap(0)
    global_cache("frame_l") # global; visible everywhere
end
pipeline main
    exec_multi [cap_l, cap_r]
    use(global "frame_l")   # correct
end
```

---

## 11. Execution Directives

Execution directives are top-level or pipeline-level statements that control how and when pipelines run.

### 11.1 exec_seq

Executes a pipeline once on the current thread and waits for it to complete.

```
exec_seq setup
exec_seq read_cap(0)
exec_seq filter_canny(low, high)
```

`exec_seq` is the safe default. It provides predictable, sequential execution and is appropriate for one-shot initialization, cleanup, and anywhere you need the result before proceeding.

### 11.2 exec_loop

Executes a pipeline in a continuous loop on the current thread until the pipeline calls `break` or a stop signal is received.

```
exec_loop main
```

At the start of each iteration, per-frame debug flags are reset. `on_params` handlers queued from the background TCP server are drained once per frame, after the pipeline body executes. Only one `exec_loop` should be active at a time.

```
exec_seq setup
exec_fork capture_left
exec_fork capture_right
exec_interval brightness_adjustment 100
exec_loop main              # blocks here until break or stop
exec_seq shutdown
```

### 11.3 exec_multi

Executes a list of pipelines in parallel threads, then waits for all to complete.

```
exec_multi [
    cap_l,
    cap_r
]
```

Worker threads are reused across frames (persistent threads). Each worker gets its own shallow copy of the current Mat. The global cache is shared and thread-safe. After all workers finish, non-void global scope variables written by workers are merged back into the parent.

```
pipeline main
    exec_multi [cap_l, cap_r]       # parallel capture
    exec_seq calculate_stabilization # sequential: needs both frames
    exec_seq display                 # sequential: must be on GUI thread
end
```

### 11.4 exec_sync

Like `exec_multi`, but all worker pipelines are given a shared wall-clock timestamp for temporal alignment. Synchronization skew statistics are recorded in the throughput table.

```
exec_sync [
    left_capture,
    right_capture
]
```

### 11.5 exec_interval

Executes a pipeline repeatedly in a background thread at the specified interval (in milliseconds). The calling thread continues immediately.

```
exec_interval auto_exposure_loop 50     # every 50 ms (20 Hz)
exec_interval brightness_adjustment 100 # every 100 ms (10 Hz)
```

The interval pipeline runs in a private child interpreter that shares the pipeline registry and global cache. If called again for the same pipeline name, the old interval is stopped and a new one is started.

### 11.6 no_interval

Stops a previously started `exec_interval` for the named pipeline.

```
exec_interval auto_ae 50
# ... later ...
no_interval auto_ae
```

### 11.7 exec_interval_multi

Like `exec_interval` but runs multiple pipelines in parallel on each tick.

```
exec_interval_multi [ae_pipeline, wb_pipeline] 100
```

### 11.8 exec_rt_seq

Executes a pipeline asynchronously with a deadline in milliseconds. If the pipeline takes longer than the timeout, a warning is printed. The pipeline continues in the background until it finishes naturally (it cannot be forcibly killed).

```
exec_rt_seq heavy_inference 16
```

### 11.9 exec_rt_multi

Like `exec_rt_seq` but for multiple pipelines running in parallel, with a shared deadline.

```
exec_rt_multi [inference_a, inference_b] 20
```

### 11.10 exec_nasync

Fire-and-forget execution. The calling thread continues immediately with the unchanged current Mat.

**Named pipeline form (persistent worker thread):**

```
exec_nasync send_telemetry
```

If the worker is still busy from the previous frame, the new invocation is silently skipped.

**Inline block form (new detached thread each time):**

```
exec_nasync start
    compress(85)
    save_to_disk("/tmp/frame.jpg")
end
```

### 11.11 exec_fork

Forks a child process that runs the named pipeline in an infinite loop. The parent process continues immediately. Communication between parent and child is via the global cache, transparently backed by a POSIX shared-memory arena.

```
exec_seq setup              # camera config must happen BEFORE fork
exec_fork capture_left
exec_fork capture_right
exec_loop main              # parent reads via use(global ...)
```

`exec_fork` must be called before `exec_loop` to avoid forking in a multithreaded context. Child processes are terminated automatically on parent shutdown.

```
# BAD: exec_fork after exec_loop has started iterating
exec_loop main
exec_fork capture   # NEVER REACHED

# GOOD: fork before loop
exec_fork capture
exec_loop main
```

---

## 12. Runtime Parameters

Runtime parameters allow external programs to modify pipeline values while the pipeline is running, without restarting the script. They are thread-safe: writers and readers synchronize through the shared `ParameterStore`.

### 12.1 Declaring Parameters

Use the `params [...]` block at the top level of the file. Each entry has a name, an optional type annotation, and an optional default value:

```vsp
params [
    brightness:  int    = 50,
    contrast:    float  = 1.0,
    blur_size:   int    = 5,
    show_edges:  bool   = false,
    device_path: string = "/dev/video0"
]
```

**Supported scalar types:** `int` (`integer`), `float` (`double`), `string` (`str`), `bool` (`boolean`).

**Extended types — new in this release:**

| Type keyword | Aliases | VSP Value | Wire Example |
|---|---|---|---|
| `array` | `vector` | `ARRAY` (parsed) | `[0, 64, 128, 255]` |
| `dict` | `mapping` | `DICT` (parsed) | `{fx: 800, fy: 800}` |
| `mat` | `matrix` | `MAT` (loaded from path) | `/path/to/image.jpg` |

```vsp
params [
    lut:         array = [0, 64, 128, 192, 255],
    calib:       dict  = {fx: 800.0, fy: 800.0, cx: 320.0, cy: 240.0},
    input_image: mat,
    gain:        float = 1.0,
    mode:        string = "passthrough"
]
```

If no type is given, VSP defaults to `string`. If an `UNKNOWN`-typed parameter receives a value that looks like a JSON array or object, it is auto-detected:

- Wire value starts with `[` → parsed as `ARRAY`
- Wire value starts with `{` → parsed as `DICT`
- Otherwise → detected as `int`, `float`, `bool`, or `string`

### 12.2 Reading Parameters

Use `@name` in any expression to read the current value of a declared parameter. For extended types, the value is fully materialized:

```vsp
pipeline process
    # Scalar params
    gaussian_blur(ksize=@blur_size)
    if @show_edges
        canny_edge(50, 150)
    end

    # Array param: subscript and .size() work directly
    n = @lut.size()
    first_entry = @lut[0]

    # Dict param: subscript and dot-access work directly
    fx = @calib["fx"]
    fy = @calib.fy

    # Mat param: loaded from file path, ready to use
    overlay = @input_image
    if mat_width(overlay) > 0
        blend(overlay, 0.3)
    end
end
```

The `@name` expression is a live read from the shared parameter store; it is not cached between expressions. For `array` and `dict` types, the value is parsed from the stored JSON/YAML string each time it is read.

### 12.3 Reacting to Parameter Changes

Use `on_params` to register a handler that runs whenever a specific parameter changes. The wildcard `*` fires for any parameter change:

```vsp
# React to scalar change
on_params @brightness
    log("Brightness changed to", @brightness)
end

# React to array change — iterate the new value
on_params @lut
    log("LUT updated, size =", @lut.size())
    i = 0
    while i < @lut.size()
        log("  lut[" + str(i) + "] =", @lut[i])
        i = i + 1
    end
end

# React to dict change — read individual keys
on_params @calib
    log("Calibration updated:")
    log("  fx =", @calib["fx"])
    log("  fy =", @calib["fy"])
    log("  cx =", @calib["cx"])
    log("  cy =", @calib["cy"])
end

# React to mat change — loaded automatically from path
on_params @input_image
    w = mat_width(@input_image)
    h = mat_height(@input_image)
    log("New image loaded:", w, "x", h)
end

# React to any parameter change
on_params *
    log("A parameter changed")
end
```

Handlers run on the pipeline loop thread, after each frame completes.

### 12.4 Setting Parameters Externally

**From the CLI:**

```bash
# Scalar
visionpipe params <pid> list
visionpipe params <pid> set brightness=80
visionpipe params <pid> set blur_size=9
visionpipe params <pid> set show_edges=true

# Array (JSON syntax, wrap in quotes for shell)
visionpipe params <pid> set lut="[0,64,128,192,255]"

# Dict
visionpipe params <pid> set calib="{fx: 850, fy: 850, cx: 640, cy: 400}"

# Mat (file path — auto-loaded with cv::imread)
visionpipe params <pid> set input_image=/path/to/image.jpg
```

**Via TCP param server directly:**

```bash
port=$(cat /tmp/visionpipe-params-<pid>.port)
echo "SET lut [0,64,128,192,255]" | nc 127.0.0.1 $port
echo "SET calib {fx: 850, fy: 850}" | nc 127.0.0.1 $port
echo "GET brightness" | nc 127.0.0.1 $port
echo "LIST" | nc 127.0.0.1 $port
```

**From Python:**

```python
import pyvisionpipe as vp

session = vp.VisionPipe().run("my_pipeline.vsp")

# Scalar
session.set_param("brightness", "80")

# Array
session.set_param("lut", "[0,64,128,192,255]")

# Dict
session.set_param("calib", "{fx: 850, fy: 850, cx: 640, cy: 400}")

# Mat (path)
session.set_param("input_image", "/path/to/image.jpg")

# Read back (always returns string)
print(session.get_param("brightness"))
print(session.list_params())
```

**From the Rust client:**

```rust
session.set_param("brightness", &ParamValue::Int(80))?;
session.set_param_str("lut", "[0,64,128,192,255]")?;
session.set_param_str("calib", "{fx: 850}")?;
session.set_param_str("input_image", "/path/to/image.jpg")?;

let v: Option<ParamValue> = session.get_param("brightness")?;
```

### 12.5 Watching Parameter Changes (Python / Rust)

```python
def on_change(name, value):
    print(f"  {name} changed to {value}")

sub_id = session.watch_param("brightness", on_change)
sub_id_all = session.watch_param("*", on_change)

# Later:
session.unwatch_param(sub_id)
```

### 12.6 Common Mistakes with Parameters

```vsp
# BAD: @name without a params declaration is a runtime error
pipeline process
    gaussian_blur(ksize=@blur_size)   # ERROR: no params block declared
end

# GOOD: declare before use
params [blur_size: int = 5]
pipeline process
    gaussian_blur(ksize=@blur_size)
end
```

```vsp
# BAD: treating an array param as a scalar
params [lut: array = [0, 128, 255]]
pipeline process
    # @lut is an ARRAY — you cannot pass it to a function expecting int
    val = @lut + 10   # type error
end

# GOOD: subscript into it
pipeline process
    val = @lut[1] + 10   # 138
end
```

```vsp
# BAD: mat param with an invalid path
params [mask: mat]
on_params @mask
    # If the path does not exist, @mask returns an empty Mat (0x0)
    # Always check before using it
    overlay(mask, @mask, 0.5)   # may crash if @mask is empty
end

# GOOD: check dimensions first
on_params @mask
    if mat_width(@mask) > 0
        overlay(mask, @mask, 0.5)
    end
end
```

---

## 13. YAML / JSON — Configuration Files

VisionPipe can load YAML and JSON configuration files at runtime. Both formats are parsed into first-class VSP values: `DICT` for objects/mappings, `ARRAY` for sequences/arrays, and scalars (`INTEGER`, `FLOAT`, `STRING`, `BOOLEAN`, `VOID`) for leaf values.

### 13.1 YAML — Loading a File

```vsp
config = parse_yaml("config.yaml")

threshold = config["threshold"]
label     = config["label"]
fps       = config["camera"]["fps"]     # nested dict access
```

**Sample `config.yaml`:**

```yaml
threshold: 128
label: "main"
camera:
  id: 0
  fps: 30
  resolution: [1280, 720]
lut: [0, 64, 128, 192, 255]
K_l:
  - [800, 0, 320]
  - [0, 800, 240]
  - [0, 0, 1]
```

### 13.2 YAML — Parsing a Multi-line String

`parse_yaml_str` accepts a full multi-line YAML string. Indentation, block sequences, and block mappings all work correctly:

```vsp
yaml_text = "
threshold: 128
camera:
  id: 0
  fps: 30
lut: [0, 64, 128, 192, 255]
K_l:
  - [800, 0, 320]
  - [0, 800, 240]
  - [0, 0, 1]
"

config = parse_yaml_str(yaml_text)
log(config["threshold"])            # 128
log(config["camera"]["fps"])        # 30
log(config["lut"].size())           # 5
log(config["K_l"][0][0])            # 800  (nested array of arrays)
```

> **Note:** Previous versions only handled single-line values inside `parse_yaml_str`. The rewritten parser fully handles multi-line block mappings, block sequences, block scalars (`|` and `>`), flow sequences (`[...]`), flow mappings (`{...}`), quoted strings, comments, and nested structures to arbitrary depth.

### 13.3 YAML — Flow-Style Sequences and Nested Structures

Both block-style and flow-style YAML sequences are parsed into native `ARRAY` values. Flow values can also span multiple lines:

```vsp
config = parse_yaml("config.yaml")

# Flow sequence → ARRAY (not a raw string)
log(config["lut"].size())           # 5
log(config["lut"][2])               # 128

# Block sequence of arrays → nested ARRAY
row0 = config["K_l"][0]
log(row0[0], row0[1], row0[2])      # 800  0  320

# Nested DICT
log(config["camera"]["fps"])        # 30
```

### 13.4 YAML — Using YAML Data to Build a Mat

```vsp
config = parse_yaml("calib.yaml")

rows = config["K_l"].size()         # 3
cols = config["K_l"][0].size()      # 3

K = mat_create(rows, cols, "float64", config["K_l"])
log("K matrix:", mat_width(K), "x", mat_height(K))
```

### 13.5 YAML — Dump to String

```vsp
d = dict_new()
d["gain"] = 1.5
d["mode"] = "auto"

yaml_text = yaml_dump(d)
log(yaml_text)
# gain: 1.5
# mode: auto
```

### 13.6 YAML — Common Mistakes

```vsp
# BAD: key whose YAML value is a quoted plain string (not a sequence)
config = parse_yaml_str("lut: \"0, 1, 2\"")  # lut is a STRING
log(config["lut"].size())   # runtime error — STRING has no .size()

# GOOD: use unquoted bracket notation for sequences
config = parse_yaml_str("lut: [0, 1, 2]")    # lut is an ARRAY
log(config["lut"].size())   # 3
```

```vsp
# BAD: wrong file path
config = parse_yaml("nonexistent.yaml")   # runtime error: file not found

# GOOD:
config = parse_yaml("configs/camera.yaml")
```

---

## 13.7 JSON — Full Parser

VisionPipe includes a full RFC 8259 compliant JSON parser. It supports:

- **Strings** with all escape sequences (`\"`, `\\`, `\/`, `\n`, `\r`, `\t`, `\b`, `\f`, `\uXXXX`)
- **Numbers** — integers and floats including exponential notation
- **Booleans** — `true`, `false`
- **Null** → VSP `VOID`
- **Arrays** `[...]` → VSP `ARRAY`
- **Objects** `{...}` → VSP `DICT`
- Arbitrary nesting depth
- Trailing whitespace allowed; trailing garbage raises a parse error

### 13.8 JSON — Loading a File

```vsp
data = parse_json("data.json")

name    = data["name"]
version = data["version"]
cam0_fx = data["cameras"][0]["fx"]
```

**Sample `data.json`:**

```json
{
  "name": "stereo_calib",
  "version": 2,
  "cameras": [
    { "id": 0, "fx": 800.0, "fy": 800.0 },
    { "id": 1, "fx": 802.5, "fy": 802.5 }
  ],
  "enabled": true,
  "tags": ["left", "right"],
  "offset": null
}
```

### 13.9 JSON — Parsing a String

```vsp
json_str = "{\"threshold\": 128, \"lut\": [0, 64, 128, 192, 255], \"mode\": \"auto\"}"

data = parse_json_str(json_str)
log(data["threshold"])          # 128
log(data["lut"][3])             # 192
log(data["mode"])               # auto
```

### 13.10 JSON — Dump to String

```vsp
d = dict_new()
d["gain"]    = 1.5
d["enabled"] = true
d["lut"]     = [0, 128, 255]

compact = json_dump(d)
log(compact)
# {"gain":1.5,"enabled":true,"lut":[0,128,255]}
```

### 13.11 JSON vs YAML — Quick Comparison

| Feature | `parse_yaml` / `parse_yaml_str` | `parse_json` / `parse_json_str` |
|---|---|---|
| File format | YAML 1.1 (subset) | JSON (RFC 8259) |
| Comments | `#` supported | Not supported |
| Multi-line strings | `|` block scalars | `\n` escape in strings |
| Flow sequences | `[1, 2, 3]` | `[1, 2, 3]` |
| Flow mappings | `{a: 1, b: 2}` | `{"a": 1, "b": 2}` |
| Boolean literals | `true/false/yes/no/on/off` | `true/false` only |
| Null | `null/~/Null` | `null` |
| String quoting | Optional (single or double) | Required (double only) |
| Key quoting | Optional | Required |
| Use when | Config files, calibration | API responses, structured data |

---

## 14. Dict and Array Values

This section covers working with `DICT` and `ARRAY` values in depth, including creation, mutation, iteration, and passing them as arguments.

### 14.1 Creating Dicts

```vsp
# From YAML
config = parse_yaml("config.yaml")

# From YAML string
d = parse_yaml_str("x: 10\ny: 20\n")

# Empty dict, populated manually
stats = dict_new()
stats["frames"]   = 0
stats["errors"]   = 0
stats["avg_ms"]   = 0.0
```

### 14.2 Creating Arrays

```vsp
# Literal
lut = [0, 64, 128, 192, 255]

# Nested / matrix form
K = [[800, 0, 320], [0, 800, 240], [0, 0, 1]]

# Dynamic build
arr = []
i = 0
while i < 10
    arr.push(i * i)
    i = i + 1
end
# arr is now [0, 1, 4, 9, 16, 25, 36, 49, 64, 81]
```

### 14.3 Subscript Read and Write

Both `DICT` and `ARRAY` support `[]` subscript for reading and writing:

```vsp
# Dict
config["threshold"] = 200
val = config["threshold"]

# Array
lut[0] = 10
val = lut[2]

# Nested
config["camera"]["fps"] = 60    # writes into nested dict
row = K[1]                       # returns the array [0, 800, 240]
elem = K[1][0]                   # 0
```

### 14.4 Dot Access on Dicts

Dot notation `obj.field` is sugar for `obj["field"]`. It works for both reads and writes:

```vsp
config.gain = 2.0          # same as config["gain"] = 2.0
g = config.gain            # same as config["gain"]
ok = config.available("gain")
```

### 14.5 Passing Dicts and Arrays as Arguments

Dicts and arrays can be passed as pipeline parameters and to built-in functions:

```vsp
pipeline apply_lut(src, lut_arr)
    # lut_arr is an ARRAY; src is a MAT
    apply_lookup_table(src, lut_arr)
end

pipeline main
    video_cap(0)
    config = parse_yaml("config.yaml")
    apply_lut(current_mat(), config["lut"])
end
```

### 14.6 Array Member Methods Reference

| Method | Description |
|---|---|
| `arr.size()` | Number of elements |
| `arr.push(val)` | Append a value |
| `arr[i]` | Read element at index `i` (0-based) |
| `arr[i] = val` | Write element at index `i` |

### 14.7 Dict Member Methods Reference

| Method | Returns | Description |
|---|---|---|
| `d.available("key")` | bool | Key exists check |
| `d.size()` | int | Number of entries |
| `d.get("key")` | value | Read value (same as `d["key"]`) |
| `d["key"] = val` | — | Write or create key |
| `dict_new()` | dict | Create empty dict |
| `dict_keys(d)` | array | All key names |
| `dict_remove(d, "key")` | — | Delete a key |
| `dict_merge(a, b)` | dict | Merge `b` into `a` |
| `yaml_dump(d)` | string | Serialize to YAML string |

---


## 15. Imports and Modules

The `import` statement loads another `.vsp` file, making all its pipeline definitions available:

```
import "filters.vsp"
import "capture.vsp"

pipeline main
    exec_seq capture   # defined in capture.vsp
    exec_seq filter    # defined in filters.vsp
    imshow("Output")
end

exec_loop main
```

Paths are resolved relative to the file's working directory. Absolute paths are also supported. Circular imports are handled: each file's pipelines are registered once.

```
# BAD: importing a file that does not exist raises a runtime error
import "nonexistent.vsp"

# GOOD: ensure the file exists relative to the working directory
import "common/utils.vsp"
```

---

## 16. Config Blocks

Config blocks are named key-value settings blocks. They are parsed into the program's AST and can be read by the runtime or tooling.

```
config camera_settings
    width  = 1280
    height = 720
    fps    = 30
end
```

Config blocks are a mechanism for storing named constants and settings in a structured way within the script.

---

## 17. Debugging

### 17.1 debug_start / debug_end

Wrap any section of pipeline code between `debug_start` and `debug_end` to enable verbose logging for that section only. Items will print their inputs, outputs, and timing to stderr.

```
pipeline tricky_pipeline
    video_cap(0)
    debug_start
    cvt_color("bgr2gray")      # verbose: logs input/output Mat stats
    gaussian_blur(5)           # verbose
    debug_end
    imshow("Output")           # normal (non-verbose)
end
```

Debug flags reset at the start of each `exec_loop` iteration, so `debug_start` in frame N does not bleed into frame N+1.

### 17.2 print and log

Use `print()` or `log` to output text to stdout:

```
print("Setup complete")
log "Frame received: {frame_counter}"
```

### 17.3 Throughput Monitoring

When launched with `--throughput` or `--latency` flags, a background thread periodically prints a table of pipeline execution statistics: calls, calls/sec, avg/min/max duration in milliseconds. For `exec_sync` groups, synchronization skew is also reported.

---

## 18. Delay, Timing, and Pausing

VisionPipe provides several built-in items for introducing delays, measuring elapsed time, and synchronizing pipeline execution.

### 18.1 `delay_ms(ms)` — Millisecond Sleep

Sleeps the **current execution thread** for a specified number of milliseconds. The current Mat is unchanged.

```vsp
delay_ms(100)      # Sleep for 100 milliseconds
delay_ms(500.5)    # Fractional milliseconds supported (takes FLOAT)
```

**Parameters:**

| Param | Type | Required | Description |
|---|---|---|---|
| `ms` | `FLOAT` | Yes | Delay duration in milliseconds |

**Category:** `control`  
**Tags:** `control`, `delay`, `sleep`, `realtime`

**Use cases:**
- Let a camera settle after configuration before capturing
- Throttle a pipeline that runs faster than needed
- Insert a brief pause between camera property changes

```vsp
pipeline init_camera(let device_id)
    libcam_setup(device_id, 1920, 1080, "SRGGB8", 30, "Viewfinder")
    delay_ms(200)          # Let camera pipeline stabilize
    video_cap(device_id)
    global_cache("first_frame")
end
```

> **Important:** `delay_ms` blocks only the thread it runs on. In `exec_multi`, other worker pipelines continue unaffected. In the main `exec_loop` thread, the entire processing loop pauses for the duration.

### 18.2 `delay_us(us)` — Microsecond Sleep

Sleeps the **current execution thread** for a specified number of microseconds. Useful for fine-grained timing control.

```vsp
delay_us(800)      # Sleep for 800 microseconds
delay_us(50)       # Sleep for 50 microseconds
delay_us(16666)    # ~1 frame at 60 FPS
```

**Parameters:**

| Param | Type | Required | Description |
|---|---|---|---|
| `us` | `FLOAT` | Yes | Delay duration in microseconds |

**Category:** `control`  
**Tags:** `control`, `delay`, `sleep`, `realtime`

```vsp
pipeline trigger_capture
    libcam_prop(0, "ExposureTime", 5000)
    delay_us(500)          # Microsecond-precision wait for exposure to apply
    video_cap(0)
    global_cache("exposed_frame")
end
```

### 18.3 `wait_key([delay])` — Wait for Keypress with Timeout

Waits for a key press on any OpenCV window for up to `delay` milliseconds. Returns the **key code** as an integer. The current Mat is unchanged.

```vsp
key = wait_key(30)    # Wait up to 30ms, return key or -1 if timeout
key = wait_key(0)     # Wait indefinitely for a key
key = wait_key()      # Same as wait_key(0)
```

**Parameters:**

| Param | Type | Required | Default | Description |
|---|---|---|---|---|
| `delay` | `INT` | No | `0` | Maximum wait in milliseconds. `0` = wait forever |

**Returns:** `INT` — ASCII/Unicode key code, or `-1` if timeout elapsed.

**Category:** `display`  
**Tags:** `display`, `keyboard`, `input`

**Common key codes:**

| Key | Code |
|---|---|
| ESC | `27` |
| Space | `32` |
| Enter | `13` |
| `q` | `113` |
| `Q` | `81` |

**Note:** `wait_key` requires an OpenCV window to be open (created via `named_window()` or `imshow()`). Without a window, it returns immediately with no effect.

```vsp
pipeline interactive_viewer
    video_cap(0)
    imshow("Camera")
    key = wait_key(30)
    if key == 27         # ESC
        break
    end
    if key == 113        # 'q'
        break
    end
    if key == 32         # Space
        imwrite("snapshot.jpg")
        log "Snapshot saved"
    end
end
exec_loop interactive_viewer
```

### 18.4 Combining Delays with `@cli` Hooks

`delay_ms` and `wait_key` are especially useful in interactive `@cli` hook pipelines:

```vsp
@cli snapshot [device: string = "/dev/video0", filename: string = "snapshot.jpg"]
pipeline take_snapshot(let device, let filename)
    video_cap(device)
    delay_ms(100)          # Let camera settle
    imwrite(filename)
end

@cli preview [device: string = "/dev/video0"]
pipeline live_preview(let device)
    exec_loop preview_loop
end

pipeline preview_loop
    video_cap(0)
    imshow("Live Preview")
    key = wait_key(30)     # ~33 FPS, exit on keypress
    if key == 27
        break
    end
end
```

### 18.5 Time Utilities

VisionPipe also provides several time-query items:

| Function | Returns | Description |
|---|---|---|
| `get_time_ns()` | `FLOAT` (int64) | Current system time in nanoseconds since epoch |
| `get_time_ms()` | `FLOAT` (int64) | Current system time in milliseconds since epoch |
| `get_sync_time()` | `FLOAT` (int64) | FrameSync block start timestamp in ns (0 if not in a sync block) |
| `get_fps()` | `FLOAT` | Estimated current frames-per-second of the camera source |

```vsp
# Measure pipeline execution time
t0 = get_time_ns()
exec_seq heavy_processing
t1 = get_time_ns()
elapsed_us = (t1 - t0) / 1000.0
log "Processing took {elapsed_us} us"
```

### 18.6 When to Use Which

| Scenario | Use |
|---|---|
| Pause between frames in a loop | `wait_key(ms)` (also handles input) |
| Camera settle time | `delay_ms(ms)` |
| Precise inter-step timing | `delay_us(us)` |
| Interactive exit on keypress | `wait_key()` + `if key == 27 ... break` |
| Performance profiling | `get_time_ns()` / `get_time_ms()` |
| Frame-rate throttling | `exec_interval` (for background loops) or `wait_key(ms)` in main loop |

---

## 19. Program Structure

A VisionPipe program file consists of (conventional order shown):

1. `import` statements
2. `global` declarations
3. `params [...]` blocks
4. `config` blocks
5. `pipeline` declarations
6. `on_params` handlers
7. Top-level execution statements (`exec_seq`, `exec_loop`, `exec_fork`, `exec_interval`, etc.)

### 19.1 Execution Order

Top-level execution statements run in the order they appear, after all pipelines are registered. Pipelines are registered in a first pass, so you can call a pipeline from `exec_seq` even if it is declared after the `exec_seq` statement in the file.

```
exec_seq setup       # 1. runs setup
exec_loop main       # 2. runs main in a loop
exec_seq shutdown    # 3. runs shutdown after loop exits

pipeline shutdown    # declared after exec_seq shutdown, but still found
    print("Done")
    video_close()
end

pipeline setup
    named_window("Output", "autosize")
end

pipeline main
    video_cap(0)
    imshow("Output")
    wait_key(30)
end
```

### 19.2 Entry Point Convention

There is no mandatory entry point name. However, naming the main processing pipeline `main`, the initialization pipeline `setup`, and the teardown pipeline `shutdown` is a strong community convention.

```
exec_seq setup
exec_loop main
exec_seq shutdown
```

---

## 20. Common Patterns and Idioms

### 20.1 Single-Camera Loop

```
pipeline main
    video_cap(0)
    cvt_color("bgr2gray")
    imshow("Grayscale Camera")
    key = wait_key(1)
    if key == 27
        break
    end
end

exec_loop main
```

### 20.2 Setup, Loop, Shutdown

```
pipeline setup
    named_window("Camera", "autosize")
    libcam_setup(0, 1280, 720, "SRGGB8", 4, "Viewfinder")
end

pipeline main
    video_cap(0, "libcamera", "SRGGB8")
    cvt_color("bayerrg2bgr")
    imshow("Camera")
    key = wait_key(1)
    if key == 27
        break
    end
end

pipeline shutdown
    video_close()
    destroy_all_windows()
end

exec_seq setup
exec_loop main
exec_seq shutdown
```

### 20.3 Global Cache for Cross-Pipeline Frame Sharing

```
pipeline capture
    video_cap(0)
    flip("horizontal") -> global "original_frame"
end

pipeline process
    use(global "original_frame")
    gaussian_blur(9)
    global_cache("processed_frame")
end

pipeline display
    use(global "original_frame")
    imshow("Original")
    use(global "processed_frame")
    imshow("Processed")
end

pipeline main
    exec_seq capture
    exec_seq process
    exec_seq display
    key = wait_key(1)
    if key == 27
        break
    end
end

exec_loop main
```

### 20.4 Dual-Camera Parallel Capture with exec_multi

```
pipeline cap_l
    video_cap("/dev/video0", "v4l2_native")
    debayer("GRBG")
    global_cache("frame_l")
end

pipeline cap_r
    video_cap("/dev/video1", "v4l2_native")
    debayer("GRBG")
    global_cache("frame_r")
end

pipeline display
    use(global "frame_l")
    resize(640, 480)
    cache("frame_left")
    use(global "frame_r")
    resize(640, 480)
    hstack("frame_left")
    imshow("Stereo")
end

pipeline main
    exec_multi [cap_l, cap_r]
    exec_seq display
    key = wait_key(1)
    if key == 113
        break
    end
end

exec_loop main
```

### 20.5 Background AE Loop with exec_interval

```
pipeline auto_exposure
    use(global "raw_color_frame")
    resize(480, 270)
    adaptive_auto_brightness("/dev/video0",
        exposure_prop="exposure", min_exposure=10, max_exposure=5000,
        analog_gain_prop="analogue_gain", min_analog_gain=0, max_analog_gain=255,
        target=120.0, brightness_mode="median",
        kp=0.8, ki=0.01, kd=0.05
    )
end

pipeline main
    video_cap("/dev/video0") -> global "raw_color_frame"
    use(global "raw_color_frame")
    imshow("Camera")
    key = wait_key(1)
    if key == 27
        break
    end
end

exec_interval auto_exposure 50
exec_loop main
```

### 20.6 Parameterized Pipelines for Reusable Filters

```
pipeline filter_blur(let blur_size)
    use(global "original_frame")
    gaussian_blur(blur_size)
    global_cache("processed_frame")
end

pipeline filter_canny(let low_thresh, let high_thresh)
    use(global "original_frame")
    cvt_color("bgr2gray")
    canny(low_thresh, high_thresh)
    cvt_color("gray2bgr")
    global_cache("processed_frame")
end

pipeline main
    exec_seq read_cap(0)
    trackbar_value("Filter", "Controls", "filter_mode")
    trackbar_value("Blur Size", "Controls", "blur_val")
    trackbar_value("Canny Low", "Controls", "canny_low")
    trackbar_value("Canny High", "Controls", "canny_high")

    if filter_mode == 2
        blur_size = blur_val * 2 + 1
        exec_seq filter_blur(blur_size)
    end
    if filter_mode == 3
        exec_seq filter_canny(canny_low, canny_high)
    end

    key = wait_key(1)
    if key == 27
        break
    end
end
```

### 20.7 Process-Based Dual Camera with exec_fork

```
pipeline setup
    v4l2_setup("/dev/video9", 1640, 1232, "SRGGB8", 60, 4)
    v4l2_setup("/dev/video3", 1640, 1232, "SRGGB8", 60, 4)
end

pipeline capture_left
    video_cap("/dev/video9", "v4l2_native")
    debayer("GRBG")
    cvt_color("bgr2gray")
    global_cache("frame_l")
end

pipeline capture_right
    video_cap("/dev/video3", "v4l2_native")
    debayer("GRBG")
    cvt_color("bgr2gray")
    global_cache("frame_r")
end

pipeline display
    use(global "frame_l")
    resize(640, 480)
    cache("frame_left")
    use(global "frame_r")
    resize(640, 480)
    hstack("frame_left")
    imshow("Stereo")
    key = wait_key(1)
    if key == 113
        break
    end
end

pipeline main
    exec_seq display
end

exec_seq setup
exec_fork capture_left
exec_fork capture_right
exec_loop main
```

### 20.8 Runtime Parameters with Event Handlers

```
params [
    brightness:int=50,
    show_edges:bool=false,
    device_id:int=0
]

on_params @brightness
    log "Brightness changed to {@brightness}"
end

on_params @show_edges
    if @show_edges
        log "Edge overlay: ON"
    else
        log "Edge overlay: OFF"
    end
end

pipeline process
    video_cap source=@device_id
    let offset = @brightness - 50
    add_weighted alpha=1.0 beta={offset}
    if @show_edges
        canny_edge low=50 high=150
    end
    imshow("Camera Feed")
end

exec_loop process
```

---

## 21. Common Mistakes and Pitfalls

### 21.1 Forgetting end

Every `pipeline`, `if`, `while`, and `on_params` block must be closed with `end`. Missing `end` causes a parse error.

```
# BAD: missing end for the pipeline block
pipeline main
    video_cap(0)
    imshow("Camera")
# Error: unexpected end-of-file, expected 'end'

# GOOD
pipeline main
    video_cap(0)
    imshow("Camera")
end
```

### 21.2 Using exec_fork After exec_loop

Forking after threads have been created (e.g., by `exec_multi` inside `exec_loop`) is unsafe.

```
# BAD
exec_loop main     # main calls exec_multi, spawning threads
exec_fork worker   # DANGEROUS: threads from exec_multi already exist

# GOOD: all exec_fork calls before exec_loop
exec_seq setup
exec_fork capture_left
exec_fork capture_right
exec_loop main
```

### 21.3 Missing params Declaration for @name

Using `@name` without a `params [...]` declaration is a runtime error.

```
# BAD
pipeline process
    gaussian_blur ksize=@blur_size   # runtime error: no params block
end

# GOOD
params [blur_size:int=5]

pipeline process
    gaussian_blur ksize=@blur_size
end
```

### 21.4 Reading Local Cache Across Pipelines

Local cache entries are destroyed when the pipeline returns. They cannot be read by other pipelines.

```
# BAD
pipeline produce
    video_cap(0)
    cache("frame")           # local; destroyed on return
end
pipeline consume
    exec_seq produce
    use("frame")             # WRONG: local cache is gone
end

# GOOD
pipeline produce
    video_cap(0)
    global_cache("frame")    # global; persists
end
pipeline consume
    exec_seq produce
    use(global "frame")      # correct
end
```

### 21.5 Tight Spinning Without wait_key or sleep

An `exec_loop` without any delay saturates one CPU core.

```
# BAD: busy-loop
pipeline main
    video_cap(0)
    imshow("Camera")
    # no wait_key — CPU runs at 100%
end
exec_loop main

# GOOD: yield the thread
pipeline main
    video_cap(0)
    imshow("Camera")
    wait_key(1)
end
exec_loop main
```

### 21.6 Data Race When Two Workers Write the Same Global Cache Key

If two worker pipelines in `exec_multi` both write to the same global cache slot, there is a data race on that slot.

```
# BAD: both workers write to "processed" simultaneously
pipeline worker_a
    use(global "frame_a")
    gaussian_blur(5)
    global_cache("processed")     # race with worker_b
end
pipeline worker_b
    use(global "frame_b")
    gaussian_blur(5)
    global_cache("processed")     # race with worker_a
end

# GOOD: each pipeline writes to its own output slot
pipeline worker_a
    use(global "frame_a")
    gaussian_blur(5)
    global_cache("processed_a")   # no race
end
pipeline worker_b
    use(global "frame_b")
    gaussian_blur(5)
    global_cache("processed_b")
end
```

### 21.7 Calling exec_loop Inside a Pipeline (Infinite Nesting)

`exec_loop` inside a pipeline body runs until `break`. If it never breaks, the outer pipeline never returns.

```
# BAD: inner exec_loop blocks forever; outer never proceeds
pipeline main
    exec_seq setup
    exec_loop capture     # blocks here forever
end
exec_loop main

# GOOD: exec_loop at the top level
exec_seq setup
exec_loop capture
```

### 21.8 Division Without Checking for Zero

Division by zero is a runtime error.

```
# BAD
result = numerator / denominator   # crashes if denominator is 0

# GOOD
if denominator != 0
    result = numerator / denominator
else
    result = 0
end
```

### 21.9 Pipeline Name Collision With Built-in Items

If you name a pipeline the same as a built-in item, the pipeline takes precedence. Built-in calls with that name will call your pipeline instead.

```
# BAD: shadowing the built-in 'resize'
pipeline resize
    log "My custom resize"
end
pipeline main
    video_cap(0)
    resize(640, 480)    # calls your pipeline, not the built-in!
end

# GOOD: use a distinct name
pipeline my_resize
    log "custom resize logic"
end
```

### 21.10 Missing exec_loop / exec_seq at the End of File

If you define pipelines but forget to add an entry point, the script produces no output.

```
# BAD: pipeline defined but never executed
pipeline main
    video_cap(0)
    imshow("Camera")
    wait_key(30)
end
# File ends here; nothing runs

# GOOD: always add the entry point at the bottom
pipeline main
    video_cap(0)
    imshow("Camera")
    wait_key(30)
end

exec_loop main
```

---

*Documentation generated from source scan of: [lexer.h](file:///home/tlamn/Software/vision-pipe/include/interpreter/lexer.h), [ast.h](file:///home/tlamn/Software/vision-pipe/include/interpreter/ast.h), [parser.h](file:///home/tlamn/Software/vision-pipe/include/interpreter/parser.h), [interpreter.cpp](file:///home/tlamn/Software/vision-pipe/src/interpreter/interpreter.cpp), and all `.vsp` files in [examples/](file:///home/tlamn/Software/vision-pipe/examples/).*
