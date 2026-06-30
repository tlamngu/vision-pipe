#include "interpreter/dict_value.h"
#include "interpreter/item_registry.h"
#include <sstream>

namespace visionpipe {

bool DictValue::has(const std::string& key) const {
    return find(key) != nullptr;
}

RuntimeValue* DictValue::find(const std::string& key) {
    for (auto& entry : entries) {
        if (entry.first == key) {
            return entry.second.get();
        }
    }
    return nullptr;
}

const RuntimeValue* DictValue::find(const std::string& key) const {
    for (const auto& entry : entries) {
        if (entry.first == key) {
            return entry.second.get();
        }
    }
    return nullptr;
}

RuntimeValue& DictValue::get(const std::string& key) {
    RuntimeValue* v = find(key);
    if (!v) {
        throw std::out_of_range("Key not found in dict: " + key);
    }
    return *v;
}

const RuntimeValue& DictValue::get(const std::string& key) const {
    const RuntimeValue* v = find(key);
    if (!v) {
        throw std::out_of_range("Key not found in dict: " + key);
    }
    return *v;
}

RuntimeValue DictValue::getOr(const std::string& key, const RuntimeValue& def) const {
    const RuntimeValue* v = find(key);
    if (!v) {
        return def;
    }
    return *v;
}

void DictValue::set(const std::string& key, const RuntimeValue& value) {
    RuntimeValue* existing = find(key);
    if (existing) {
        *existing = value;
    } else {
        entries.push_back({key, std::make_shared<RuntimeValue>(value)});
    }
}

bool DictValue::remove(const std::string& key) {
    for (auto it = entries.begin(); it != entries.end(); ++it) {
        if (it->first == key) {
            entries.erase(it);
            return true;
        }
    }
    return false;
}

std::vector<std::string> DictValue::keys() const {
    std::vector<std::string> result;
    result.reserve(entries.size());
    for (const auto& entry : entries) {
        result.push_back(entry.first);
    }
    return result;
}

std::shared_ptr<DictValue> DictValue::clone() const {
    auto result = std::make_shared<DictValue>();
    result->entries.reserve(entries.size());
    for (const auto& entry : entries) {
        if (entry.second->isDict()) {
            auto nestedDict = entry.second->asDict();
            if (nestedDict) {
                result->entries.push_back({entry.first, std::make_shared<RuntimeValue>(RuntimeValue::fromDict(nestedDict->clone()))});
            } else {
                result->entries.push_back({entry.first, std::make_shared<RuntimeValue>(*entry.second)});
            }
        } else {
            result->entries.push_back({entry.first, std::make_shared<RuntimeValue>(*entry.second)});
        }
    }
    return result;
}

std::string DictValue::debugString(int indent) const {
    std::ostringstream oss;
    std::string spaces(indent, ' ');
    oss << "{\n";
    for (size_t i = 0; i < entries.size(); ++i) {
        const auto& entry = entries[i];
        oss << spaces << "  \"" << entry.first << "\": ";
        if (entry.second->isDict()) {
            auto nestedDict = entry.second->asDict();
            if (nestedDict) {
                oss << nestedDict->debugString(indent + 2);
            } else {
                oss << "null";
            }
        } else {
            oss << entry.second->debugString();
        }
        if (i + 1 < entries.size()) {
            oss << ",";
        }
        oss << "\n";
    }
    oss << spaces << "}";
    return oss.str();
}

} // namespace visionpipe
