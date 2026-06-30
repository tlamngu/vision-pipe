#ifndef VISIONPIPE_DICT_VALUE_H
#define VISIONPIPE_DICT_VALUE_H

#include <string>
#include <vector>
#include <memory>
#include <stdexcept>

namespace visionpipe {

struct RuntimeValue;  // forward decl - defined in item_registry.h

/**
 * @brief An ordered string-keyed mapping of RuntimeValues.
 *
 * Key ordering is preserved (insertion order).
 * Values may be any RuntimeValue type including nested DictValue,
 * arrays, scalars, or Mats.
 */
struct DictValue {
    // Ordered key->value pairs
    std::vector<std::pair<std::string, std::shared_ptr<RuntimeValue>>> entries;

    // Query
    bool has(const std::string& key) const;
    RuntimeValue* find(const std::string& key);
    const RuntimeValue* find(const std::string& key) const;

    // Access - throws std::out_of_range if key missing
    RuntimeValue& get(const std::string& key);
    const RuntimeValue& get(const std::string& key) const;

    // Access with default
    RuntimeValue getOr(const std::string& key, const RuntimeValue& def) const;

    // Mutation
    void set(const std::string& key, const RuntimeValue& value);
    bool remove(const std::string& key);

    // Iteration
    std::vector<std::string> keys() const;
    size_t size() const { return entries.size(); }
    bool empty() const { return entries.empty(); }

    // Deep clone
    std::shared_ptr<DictValue> clone() const;

    // Human-readable output
    std::string debugString(int indent = 0) const;
};

} // namespace visionpipe
#endif // VISIONPIPE_DICT_VALUE_H
