#ifndef VISIONPIPE_YAML_ITEMS_H
#define VISIONPIPE_YAML_ITEMS_H

#include "interpreter/item_registry.h"

namespace visionpipe {

// ===== Public parser helpers =================================================
void registerYamlItems(ItemRegistry& registry);

/// Parse a YAML (or JSON) string into a RuntimeValue (dict/array/scalar).
RuntimeValue parseYamlString(const std::string& content);

/// Parse a JSON string into a RuntimeValue (dict/array/scalar).
RuntimeValue parseJsonString(const std::string& content);

// ===== YAML items ============================================================
class ParseYamlItem : public InterpreterItem {
public:
    ParseYamlItem();
    ExecutionResult execute(const std::vector<RuntimeValue>& args, ExecutionContext& ctx) override;
};

class ParseYamlStrItem : public InterpreterItem {
public:
    ParseYamlStrItem();
    ExecutionResult execute(const std::vector<RuntimeValue>& args, ExecutionContext& ctx) override;
};

// ===== JSON items ============================================================
class ParseJsonItem : public InterpreterItem {
public:
    ParseJsonItem();
    ExecutionResult execute(const std::vector<RuntimeValue>& args, ExecutionContext& ctx) override;
};

class ParseJsonStrItem : public InterpreterItem {
public:
    ParseJsonStrItem();
    ExecutionResult execute(const std::vector<RuntimeValue>& args, ExecutionContext& ctx) override;
};

class JsonDumpItem : public InterpreterItem {
public:
    JsonDumpItem();
    ExecutionResult execute(const std::vector<RuntimeValue>& args, ExecutionContext& ctx) override;
};

// ===== Dict items ============================================================
class DictGetItem : public InterpreterItem {
public:
    DictGetItem();
    ExecutionResult execute(const std::vector<RuntimeValue>& args, ExecutionContext& ctx) override;
};

class DictSetItem : public InterpreterItem {
public:
    DictSetItem();
    ExecutionResult execute(const std::vector<RuntimeValue>& args, ExecutionContext& ctx) override;
};

class DictHasItem : public InterpreterItem {
public:
    DictHasItem();
    ExecutionResult execute(const std::vector<RuntimeValue>& args, ExecutionContext& ctx) override;
};

class DictKeysItem : public InterpreterItem {
public:
    DictKeysItem();
    ExecutionResult execute(const std::vector<RuntimeValue>& args, ExecutionContext& ctx) override;
};

class DictRemoveItem : public InterpreterItem {
public:
    DictRemoveItem();
    ExecutionResult execute(const std::vector<RuntimeValue>& args, ExecutionContext& ctx) override;
};

class DictSizeItem : public InterpreterItem {
public:
    DictSizeItem();
    ExecutionResult execute(const std::vector<RuntimeValue>& args, ExecutionContext& ctx) override;
};

class DictNewItem : public InterpreterItem {
public:
    DictNewItem();
    ExecutionResult execute(const std::vector<RuntimeValue>& args, ExecutionContext& ctx) override;
};

class DictMergeItem : public InterpreterItem {
public:
    DictMergeItem();
    ExecutionResult execute(const std::vector<RuntimeValue>& args, ExecutionContext& ctx) override;
};

class YamlDumpItem : public InterpreterItem {
public:
    YamlDumpItem();
    ExecutionResult execute(const std::vector<RuntimeValue>& args, ExecutionContext& ctx) override;
};

class DictToArrayItem : public InterpreterItem {
public:
    DictToArrayItem();
    ExecutionResult execute(const std::vector<RuntimeValue>& args, ExecutionContext& ctx) override;
};

class MatToDictItem : public InterpreterItem {
public:
    MatToDictItem();
    ExecutionResult execute(const std::vector<RuntimeValue>& args, ExecutionContext& ctx) override;
};

class ArrayToMatItem : public InterpreterItem {
public:
    ArrayToMatItem();
    ExecutionResult execute(const std::vector<RuntimeValue>& args, ExecutionContext& ctx) override;
};

// ===== Array items ===========================================================
class ArrayPushItem : public InterpreterItem {
public:
    ArrayPushItem();
    ExecutionResult execute(const std::vector<RuntimeValue>& args, ExecutionContext& ctx) override;
};

class ArrayGetItem : public InterpreterItem {
public:
    ArrayGetItem();
    ExecutionResult execute(const std::vector<RuntimeValue>& args, ExecutionContext& ctx) override;
};

class ArraySizeItem : public InterpreterItem {
public:
    ArraySizeItem();
    ExecutionResult execute(const std::vector<RuntimeValue>& args, ExecutionContext& ctx) override;
};

class ArrayNewItem : public InterpreterItem {
public:
    ArrayNewItem();
    ExecutionResult execute(const std::vector<RuntimeValue>& args, ExecutionContext& ctx) override;
};

} // namespace visionpipe

#endif // VISIONPIPE_YAML_ITEMS_H
