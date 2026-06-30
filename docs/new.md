# VisionPipe — What's New

This document describes the features and language improvements added to VisionPipe in the most recent release cycle. These changes are reflected in the full [VisionPipe Script Language Reference](visionpipe_language_reference.md).

---

## YAML / Configuration File Support

VisionPipe scripts can now load YAML (and JSON) files at runtime and work with their contents as first-class VSP values.

### `parse_yaml(path)` — load a YAML file

```vsp
config = parse_yaml("config.yaml")

threshold = config["threshold"]
label     = config["label"]
```

### `parse_yaml_str(text)` — parse YAML from a string literal

```vsp
data = parse_yaml_str("
  width: 640
  height: 480
  fps: 30
")
log(data["fps"])
```

### Flow-style sequences and nested structures

Both block-style and flow-style YAML sequences are fully supported. Values are parsed into native VSP arrays and dicts rather than raw strings:

```yaml
# config.yaml
threshold: 128
lut: [0, 64, 128, 192, 255]
camera:
  id: 0
  fps: 30
K_l: [[800, 0, 320], [0, 800, 240], [0, 0, 1]]
```

```vsp
config = parse_yaml("config.yaml")

lut_size = config["lut"].size()           # 5  (array, not a raw string)
fx       = config["camera"]["fps"]        # 30
row0     = config["K_l"][0]               # [800, 0, 320]  (nested array)
```

Before this fix, `lut` and `K_l` were returned as raw strings like `"[0,64,128,192,255]"`, causing `.size()` and `mat_create()` calls to fail with a type mismatch error.

---

## Dict Type and Subscript / Dot Access

VSP now has a first-class **Dict** (`DICT`) value type — an ordered, string-keyed map.

### Creating dicts

```vsp
# From YAML
config = parse_yaml("config.yaml")

# With dict_new()
d = dict_new()
d["x"] = 10
d["y"] = 20
```

### Reading and writing

```vsp
val = config["key"]           # subscript read
config["key"] = "new_value"  # subscript write (modifies in-place)

# Dot access is equivalent to string subscript
fps = config.fps              # same as config["fps"]
```

### Member methods

| Method | Description |
|---|---|
| `config.available("key")` | Returns `true` if the key exists |
| `config.size()` | Number of keys in the dict |
| `config.get("key")` | Retrieve value (same as subscript) |
| `dict_keys(config)` | Returns an array of all key names |
| `dict_remove(config, "key")` | Remove a key from the dict |
| `dict_merge(a, b)` | Merge dict `b` into dict `a` |

```vsp
config = parse_yaml("calib.yaml")

if config.available("K_l")
  K = config["K_l"]
  log("Loaded left camera matrix, rows =", K.size())
end
```

---

## Array Type Enhancements

The `ARRAY` type now supports:

- Subscript read/write: `arr[i]`, `arr[i] = val`
- Member methods: `.size()`, `.push(val)`
- Nesting: arrays of arrays, arrays of dicts

```vsp
lut = [0, 64, 128, 192, 255]
log(lut.size())       # 5
log(lut[2])           # 128
lut[0] = 10

# Arrays returned from YAML are fully parsed
config = parse_yaml("config.yaml")
row = config["K_l"][1]   # second row of the matrix
log(row[0], row[1], row[2])
```

---

## Mat-as-Parameter Support

Built-in items and pipeline calls now accept `Mat`, `Array`, and other value types passed directly as arguments, bypassing the previous restriction that limited arguments to scalars and strings.

```vsp
pipeline apply_lut(src_mat, lut_array)
    # src_mat is a Mat, lut_array is an array
    apply_lookup_table(src_mat, lut_array)
end

pipeline main
    video_cap(0)
    lut = [0, 64, 128, 192, 255]
    apply_lut(current_mat(), lut)
end
```

This is particularly useful for passing calibration matrices, lookup tables, and pre-loaded frames between pipelines.

---

## Extended Runtime Parameter Types

The `params [...]` block now supports three additional types beyond the original `int`, `float`, `string`, `bool`:

| New Type | Keyword(s) | Description |
|---|---|---|
| Array | `array`, `vector` | Parsed from a JSON/YAML sequence like `[1, 2, 3]` |
| Dict | `dict`, `mapping` | Parsed from a JSON/YAML mapping like `{fx: 800}` |
| Mat | `mat`, `matrix` | File path auto-loaded with `cv::imread` |

### Declaring extended params

```vsp
params [
  lut:         array = [0, 64, 128, 192, 255],
  calib:       dict  = {fx: 800.0, fy: 800.0, cx: 320.0, cy: 240.0},
  input_image: mat,
  gain:        float = 1.0
]
```

### Using them in the pipeline

```vsp
on_params @lut
  log("LUT updated, size =", @lut.size())
end

on_params @calib
  log("fx =", @calib["fx"])
end

on_params @input_image
  log("Image loaded:", mat_width(@input_image), "x", mat_height(@input_image))
end
```

### Setting from the CLI

```bash
# Array
visionpipe params <pid> set lut=[0,64,128,192,255]

# Dict
visionpipe params <pid> set calib="{fx: 850, fy: 850, cx: 640, cy: 400}"

# Mat (file path auto-loaded)
visionpipe params <pid> set input_image=/path/to/image.jpg
```

### Setting from Python

```python
session.set_param("lut", "[0,64,128,192,255]")
session.set_param("calib", "{fx: 850, fy: 850}")
session.set_param("input_image", "/path/to/image.jpg")
```

### Auto-detection

If a parameter type is not declared (or is `UNKNOWN`), the wire value is auto-detected:

- Starts with `[` and ends with `]` → parsed as `ARRAY`
- Starts with `{` and ends with `}` → parsed as `DICT`
- Otherwise → detected as `int`, `float`, `bool`, or `string`

---

## Multiline Code Support

VisionPipe now supports expressions and function calls that span multiple lines. An open parenthesis or bracket on one line can be closed on a later line:

```vsp
result = some_function(
    arg1,
    arg2,
    arg3
)

config = parse_yaml(
    "path/to/long/config/filename.yaml"
)
```

This removes the previous restriction that each statement had to fit on a single line.

---

## Example Files

The following new examples are available in the `examples/` directory:

| File | Demonstrates |
|---|---|
| `examples/yaml_and_dict_demo.vsp` | `parse_yaml`, dict access, array indexing, `mat_create` from YAML data |
| `examples/config.yaml` | Sample YAML config file with nested structures and flow-style lists |
| `examples/runtime_params_extended_demo.vsp` | `array`, `dict`, and `mat` param types with `on_params` handlers |

---

## Bug Fixes

- **YAML flow-style sequences** (`lut: [0, 1, 2]`) were previously stored as raw strings; they are now correctly parsed into `ARRAY` values. Calling `.size()` or passing to `mat_create()` now works as expected.
- **Nested YAML matrices** (`K: [[1,0,0],[0,1,0],[0,0,1]]`) are now parsed into nested arrays.
- **`validateArgs`** no longer rejects `Mat` values passed to parameters typed as `ANY` or `VOID`.

---

*Changes are effective as of build version 1.15.x and require a full cross-compilation rebuild via `./build.sh`.*
