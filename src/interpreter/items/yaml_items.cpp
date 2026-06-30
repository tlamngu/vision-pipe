#include "interpreter/items/yaml_items.h"
#include "interpreter/dict_value.h"
#include "interpreter/item_registry.h"
#include <fstream>
#include <sstream>
#include <iostream>
#include <cctype>
#include <cstdlib>
#include <cstring>

namespace visionpipe {

// ============================================================================
// Full JSON Parser — RFC 8259 compliant recursive descent
// ============================================================================

class JsonParser {
    const char* p;
    const char* end;

    void skipWs() {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r'))
            ++p;
    }

    void expect(char c) {
        skipWs();
        if (p >= end || *p != c) {
            throw std::runtime_error(std::string("JSON: expected '") + c + "', got '"
                                     + (p < end ? *p : '?') + "'");
        }
        ++p;
    }

    // Parse a JSON string (including surrounding quotes and escape sequences)
    std::string parseString() {
        expect('"');
        std::string result;
        while (p < end && *p != '"') {
            if (*p == '\\') {
                ++p;
                if (p >= end) throw std::runtime_error("JSON: unexpected end in string escape");
                switch (*p) {
                    case '"':  result += '"';  break;
                    case '\\': result += '\\'; break;
                    case '/':  result += '/';  break;
                    case 'b':  result += '\b'; break;
                    case 'f':  result += '\f'; break;
                    case 'n':  result += '\n'; break;
                    case 'r':  result += '\r'; break;
                    case 't':  result += '\t'; break;
                    case 'u': {
                        // \uXXXX — decode as UTF-8
                        if (p + 4 >= end) throw std::runtime_error("JSON: short \\u escape");
                        unsigned int codepoint = 0;
                        for (int k = 1; k <= 4; ++k) {
                            char h = p[k];
                            codepoint <<= 4;
                            if (h >= '0' && h <= '9') codepoint |= h - '0';
                            else if (h >= 'a' && h <= 'f') codepoint |= h - 'a' + 10;
                            else if (h >= 'A' && h <= 'F') codepoint |= h - 'A' + 10;
                            else throw std::runtime_error("JSON: invalid \\u hex digit");
                        }
                        p += 4;
                        // Encode codepoint as UTF-8
                        if (codepoint < 0x80) {
                            result += static_cast<char>(codepoint);
                        } else if (codepoint < 0x800) {
                            result += static_cast<char>(0xC0 | (codepoint >> 6));
                            result += static_cast<char>(0x80 | (codepoint & 0x3F));
                        } else {
                            result += static_cast<char>(0xE0 | (codepoint >> 12));
                            result += static_cast<char>(0x80 | ((codepoint >> 6) & 0x3F));
                            result += static_cast<char>(0x80 | (codepoint & 0x3F));
                        }
                        break;
                    }
                    default:
                        result += *p;
                        break;
                }
            } else {
                result += *p;
            }
            ++p;
        }
        if (p >= end) throw std::runtime_error("JSON: unterminated string");
        ++p; // closing '"'
        return result;
    }

    RuntimeValue parseNumber() {
        const char* start = p;
        bool isFloat = false;
        if (p < end && *p == '-') ++p;
        while (p < end && std::isdigit(static_cast<unsigned char>(*p))) ++p;
        if (p < end && *p == '.') { isFloat = true; ++p; }
        while (p < end && std::isdigit(static_cast<unsigned char>(*p))) ++p;
        if (p < end && (*p == 'e' || *p == 'E')) {
            isFloat = true; ++p;
            if (p < end && (*p == '+' || *p == '-')) ++p;
            while (p < end && std::isdigit(static_cast<unsigned char>(*p))) ++p;
        }
        std::string numStr(start, p - start);
        if (isFloat) {
            return RuntimeValue(std::stod(numStr));
        } else {
            return RuntimeValue(static_cast<int64_t>(std::stoll(numStr)));
        }
    }

    RuntimeValue parseArray() {
        expect('[');
        skipWs();
        std::vector<RuntimeValue> elements;
        if (p < end && *p == ']') { ++p; return RuntimeValue(elements); }
        while (true) {
            skipWs();
            elements.push_back(parseValue());
            skipWs();
            if (p < end && *p == ']') { ++p; break; }
            expect(',');
        }
        return RuntimeValue(elements);
    }

    RuntimeValue parseObject() {
        expect('{');
        skipWs();
        auto dict = std::make_shared<DictValue>();
        if (p < end && *p == '}') { ++p; return RuntimeValue::fromDict(dict); }
        while (true) {
            skipWs();
            if (p >= end || *p != '"') {
                throw std::runtime_error("JSON: expected string key in object");
            }
            std::string key = parseString();
            skipWs();
            expect(':');
            skipWs();
            dict->set(key, parseValue());
            skipWs();
            if (p < end && *p == '}') { ++p; break; }
            expect(',');
        }
        return RuntimeValue::fromDict(dict);
    }

    RuntimeValue parseValue() {
        skipWs();
        if (p >= end) throw std::runtime_error("JSON: unexpected end of input");
        char c = *p;
        if (c == '"') {
            return RuntimeValue(parseString());
        } else if (c == '[') {
            return parseArray();
        } else if (c == '{') {
            return parseObject();
        } else if (c == 't') {
            if (end - p >= 4 && std::strncmp(p, "true", 4) == 0) {
                p += 4; return RuntimeValue(true);
            }
            throw std::runtime_error("JSON: invalid literal 'true'");
        } else if (c == 'f') {
            if (end - p >= 5 && std::strncmp(p, "false", 5) == 0) {
                p += 5; return RuntimeValue(false);
            }
            throw std::runtime_error("JSON: invalid literal 'false'");
        } else if (c == 'n') {
            if (end - p >= 4 && std::strncmp(p, "null", 4) == 0) {
                p += 4; return RuntimeValue();
            }
            throw std::runtime_error("JSON: invalid literal 'null'");
        } else if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) {
            return parseNumber();
        }
        throw std::runtime_error(std::string("JSON: unexpected character '") + c + "'");
    }

public:
    RuntimeValue parse(const std::string& input) {
        p = input.c_str();
        end = p + input.size();
        RuntimeValue val = parseValue();
        skipWs();
        if (p < end) {
            throw std::runtime_error(std::string("JSON: trailing garbage at offset ")
                                     + std::to_string(p - input.c_str()));
        }
        return val;
    }
};

RuntimeValue parseJsonString(const std::string& content) {
    JsonParser parser;
    return parser.parse(content);
}

// ============================================================================
// Fully rewritten YAML parser
//
// Design:
//   1. preprocess()  — split input into (indent, raw_content) lines,
//      strip comments, strip trailing whitespace, handle \r\n
//   2. The parser works on a line cursor (pos).
//   3. Flow values (starting with [ or {) are fully re-assembled across lines
//      before being handed to the JSON parser (JSON is a subset of YAML flow).
//   4. Block mappings and block sequences use indentation.
//   5. Multi-line flow: if a flow value is not complete on one logical line,
//      gather continuation lines until brackets balance.
//   6. Block scalars (| and >) are supported.
//   7. Anchors & aliases, tags, and directives are silently ignored.
// ============================================================================

class YamlParser {
    // Preprocessed lines: (indent_level, stripped_content)
    struct Line {
        int    indent;
        std::string content;
    };
    std::vector<Line> lines_;
    size_t pos_ = 0;

    // -------------------------------------------------------------------------
    // Preprocessing
    // -------------------------------------------------------------------------
    void preprocess(const std::string& input) {
        std::istringstream iss(input);
        std::string raw;
        while (std::getline(iss, raw)) {
            // Strip \r
            if (!raw.empty() && raw.back() == '\r') raw.pop_back();

            // Compute indent (tabs = 1 space for comparison purposes)
            int indent = 0;
            size_t i = 0;
            while (i < raw.size() && (raw[i] == ' ' || raw[i] == '\t')) {
                indent += (raw[i] == '\t') ? 4 : 1;
                ++i;
            }
            std::string content = raw.substr(i);

            // Skip YAML directives (---, ..., %)
            if (content == "---" || content == "..." || (!content.empty() && content[0] == '%')) {
                continue;
            }

            // Strip comments that are outside quoted regions
            content = stripComment(content);

            // Strip trailing whitespace
            while (!content.empty() && std::isspace(static_cast<unsigned char>(content.back())))
                content.pop_back();

            if (!content.empty()) {
                lines_.push_back({indent, content});
            }
        }
    }

    static std::string stripComment(const std::string& s) {
        char quote = 0;
        for (size_t i = 0; i < s.size(); ++i) {
            char c = s[i];
            if (quote) {
                if (c == '\\') { ++i; continue; }
                if (c == quote) quote = 0;
            } else {
                if (c == '"' || c == '\'') { quote = c; }
                else if (c == '#') {
                    // '#' must be preceded by whitespace to be a comment
                    if (i == 0 || std::isspace(static_cast<unsigned char>(s[i-1])))
                        return s.substr(0, i);
                }
            }
        }
        return s;
    }

    bool atEnd() const { return pos_ >= lines_.size(); }

    const Line& cur() const { return lines_[pos_]; }

    // -------------------------------------------------------------------------
    // Flow value assembler
    //
    // A flow value may span multiple lines (e.g. when the user writes a
    // multi-line JSON or YAML flow string as a `parse_yaml_str` argument).
    // We read continuation lines until the bracket nesting returns to 0.
    // -------------------------------------------------------------------------
    std::string assembleFlow(const std::string& first) {
        std::string acc = first;
        int depth = 0;
        char quote = 0;
        for (char c : acc) {
            if (quote) {
                if (c == '\\') continue; // simplistic; we'll handle it properly in JSON parser
                if (c == quote) quote = 0;
            } else {
                if (c == '"' || c == '\'') quote = c;
                else if (c == '[' || c == '{') ++depth;
                else if (c == ']' || c == '}') --depth;
            }
        }
        // If depth == 0 after the first string, it's already complete
        while (depth != 0 && !atEnd()) {
            const std::string& next = cur().content;
            acc += ' ';
            acc += next;
            ++pos_;
            for (char c : next) {
                if (quote) {
                    if (c == '\\') continue;
                    if (c == quote) quote = 0;
                } else {
                    if (c == '"' || c == '\'') quote = c;
                    else if (c == '[' || c == '{') ++depth;
                    else if (c == ']' || c == '}') --depth;
                }
            }
        }
        return acc;
    }

    // -------------------------------------------------------------------------
    // Scalar parsing
    // -------------------------------------------------------------------------
    RuntimeValue parseScalar(const std::string& raw) {
        std::string s = trim(raw);
        if (s.empty()) return RuntimeValue();

        // Flow sequences / mappings — delegate to our JSON-compatible parser
        if ((s.front() == '[') || (s.front() == '{')) {
            // These might be multi-line; assembleFlow already ran before we get here
            // If we're calling parseScalar from inside parseMapping we re-assemble:
            return parseFlowValue(s);
        }

        // Double-quoted string with full escape handling
        if (s.front() == '"') {
            return RuntimeValue(parseDoubleQuoted(s));
        }

        // Single-quoted string (only '' escape)
        if (s.front() == '\'') {
            return RuntimeValue(parseSingleQuoted(s));
        }

        // YAML null
        if (s == "null" || s == "Null" || s == "NULL" || s == "~") {
            return RuntimeValue();
        }

        // YAML booleans
        if (s == "true"  || s == "True"  || s == "TRUE"  ||
            s == "yes"   || s == "Yes"   || s == "YES"   ||
            s == "on"    || s == "On"    || s == "ON") {
            return RuntimeValue(true);
        }
        if (s == "false" || s == "False" || s == "FALSE" ||
            s == "no"    || s == "No"    || s == "NO"    ||
            s == "off"   || s == "Off"   || s == "OFF") {
            return RuntimeValue(false);
        }

        // Numbers
        char* endptr = nullptr;
        double d = std::strtod(s.c_str(), &endptr);
        if (endptr == s.c_str() + s.size()) {
            // integer if no decimal point or exponent
            if (s.find('.') == std::string::npos &&
                s.find('e') == std::string::npos &&
                s.find('E') == std::string::npos) {
                return RuntimeValue(static_cast<int64_t>(d));
            }
            return RuntimeValue(d);
        }

        // Hex integer (0x...)
        if (s.size() > 2 && s[0] == '0' && (s[1] == 'x' || s[1] == 'X')) {
            try {
                return RuntimeValue(static_cast<int64_t>(std::stoll(s, nullptr, 16)));
            } catch (...) {}
        }

        // Plain string
        return RuntimeValue(s);
    }

    static std::string parseDoubleQuoted(const std::string& s) {
        // Expect surrounding quotes
        size_t start = 0, last = s.size();
        if (start < last && s[start] == '"') ++start;
        if (last > start && s[last-1] == '"') --last;
        std::string result;
        for (size_t i = start; i < last; ++i) {
            if (s[i] == '\\' && i + 1 < last) {
                ++i;
                switch (s[i]) {
                    case '"':  result += '"';  break;
                    case '\\': result += '\\'; break;
                    case '/':  result += '/';  break;
                    case 'n':  result += '\n'; break;
                    case 't':  result += '\t'; break;
                    case 'r':  result += '\r'; break;
                    case 'b':  result += '\b'; break;
                    case 'f':  result += '\f'; break;
                    default:   result += s[i]; break;
                }
            } else {
                result += s[i];
            }
        }
        return result;
    }

    static std::string parseSingleQuoted(const std::string& s) {
        size_t start = 0, last = s.size();
        if (start < last && s[start] == '\'') ++start;
        if (last > start && s[last-1] == '\'') --last;
        std::string result;
        for (size_t i = start; i < last; ++i) {
            if (s[i] == '\'' && i + 1 < last && s[i+1] == '\'') {
                result += '\''; ++i;
            } else {
                result += s[i];
            }
        }
        return result;
    }

    // -------------------------------------------------------------------------
    // Flow value parser — uses JSON parser for [ and {
    // -------------------------------------------------------------------------
    RuntimeValue parseFlowValue(const std::string& s) {
        // Trim
        std::string t = trim(s);
        if (t.empty()) return RuntimeValue();

        // If valid JSON array/object, use the proper JSON parser
        if ((t.front() == '[' && t.back() == ']') ||
            (t.front() == '{' && t.back() == '}')) {
            try {
                JsonParser jp;
                return jp.parse(t);
            } catch (const std::exception& e) {
                // Fall back to string if JSON parse fails
                return RuntimeValue(t);
            }
        }

        return parseScalar(t);
    }

    // -------------------------------------------------------------------------
    // Block scalar (| and >)
    // -------------------------------------------------------------------------
    RuntimeValue parseBlockScalar(char style, int baseIndent) {
        // Chomp indicator: - (strip), + (keep), default (clip)
        // We'll default to "clip" (remove trailing newlines except one)
        std::string result;
        int blockIndent = -1;

        while (!atEnd()) {
            if (cur().indent < baseIndent && !cur().content.empty()) break;
            if (blockIndent == -1) blockIndent = cur().indent;
            if (cur().indent < blockIndent) break;
            if (style == '|') {
                result += std::string(cur().indent - blockIndent, ' ');
                result += cur().content;
                result += '\n';
            } else { // '>' folded
                if (cur().content.empty()) {
                    result += '\n';
                } else {
                    if (!result.empty() && result.back() != '\n') result += ' ';
                    result += cur().content;
                }
            }
            ++pos_;
        }

        // clip: remove trailing newlines except one
        while (result.size() >= 2 && result[result.size()-1] == '\n' && result[result.size()-2] == '\n')
            result.pop_back();

        return RuntimeValue(result);
    }

    // -------------------------------------------------------------------------
    // Key parsing — find the colon that separates key from value, respecting
    // quoted strings and flow collections
    // -------------------------------------------------------------------------
    // Returns npos if no valid colon found
    static size_t findKeyColon(const std::string& s) {
        char quote = 0;
        int depth = 0;
        for (size_t i = 0; i < s.size(); ++i) {
            char c = s[i];
            if (quote) {
                if (c == '\\') { ++i; continue; }
                if (c == quote) quote = 0;
            } else {
                if (c == '"' || c == '\'') { quote = c; }
                else if (c == '[' || c == '{') ++depth;
                else if (c == ']' || c == '}') --depth;
                else if (c == ':' && depth == 0) {
                    // Must be followed by whitespace, end-of-string, or a newline
                    if (i + 1 >= s.size() || s[i+1] == ' ' || s[i+1] == '\t' || s[i+1] == '\n') {
                        return i;
                    }
                }
            }
        }
        return std::string::npos;
    }

    static std::string trimKey(const std::string& s) {
        std::string t = trim(s);
        if (t.size() >= 2 &&
            ((t.front() == '"' && t.back() == '"') ||
             (t.front() == '\'' && t.back() == '\''))) {
            return t.substr(1, t.size() - 2);
        }
        return t;
    }

    // -------------------------------------------------------------------------
    // Parse a block mapping at or beyond baseIndent
    // -------------------------------------------------------------------------
    RuntimeValue parseMapping(int baseIndent) {
        auto dict = std::make_shared<DictValue>();

        while (!atEnd()) {
            // Stop if this line is less indented (belongs to a parent context)
            if (cur().indent < baseIndent) break;

            const std::string& content = cur().content;

            // A line starting with '-' at this indent is a sequence entry —
            // shouldn't happen in a mapping context but protect against it
            if (!content.empty() && content[0] == '-' && content.size() > 1 && content[1] == ' ')
                break;

            size_t colonPos = findKeyColon(content);
            if (colonPos == std::string::npos) {
                // Not a mapping entry — skip
                ++pos_;
                continue;
            }

            std::string key    = trimKey(content.substr(0, colonPos));
            std::string valRaw = (colonPos + 1 < content.size()) ? content.substr(colonPos + 1) : "";
            std::string valTrimmed = trim(valRaw);
            int lineIndent = cur().indent;
            ++pos_;

            RuntimeValue val;

            if (valTrimmed == "|" || valTrimmed == ">") {
                // Block scalar
                val = parseBlockScalar(valTrimmed[0], lineIndent + 1);
            } else if (valTrimmed.empty()) {
                // Value is on the next line(s)
                if (!atEnd() && cur().indent > lineIndent) {
                    val = parseValue(cur().indent);
                } else {
                    val = RuntimeValue(); // null
                }
            } else if (!valTrimmed.empty() &&
                       ((valTrimmed.front() == '[') || (valTrimmed.front() == '{'))) {
                // Flow value — may span lines
                std::string assembled = assembleFlow(valTrimmed);
                val = parseFlowValue(assembled);
            } else {
                val = parseScalar(valTrimmed);
            }

            dict->set(key, val);
        }

        return RuntimeValue::fromDict(dict);
    }

    // -------------------------------------------------------------------------
    // Parse a block sequence at or beyond baseIndent
    // -------------------------------------------------------------------------
    RuntimeValue parseSequence(int baseIndent) {
        std::vector<RuntimeValue> elements;

        while (!atEnd()) {
            if (cur().indent < baseIndent) break;

            const std::string& content = cur().content;
            if (content.empty() || content[0] != '-') break;

            // Extract item after '-'
            std::string afterDash = (content.size() > 1) ? content.substr(1) : "";
            std::string itemTrimmed = trim(afterDash);
            int lineIndent = cur().indent;
            ++pos_;

            RuntimeValue elem;

            if (itemTrimmed.empty()) {
                // Item is entirely on the next lines
                if (!atEnd() && cur().indent > lineIndent) {
                    elem = parseValue(cur().indent);
                } else {
                    elem = RuntimeValue(); // null entry
                }
            } else if (!itemTrimmed.empty() &&
                       ((itemTrimmed.front() == '[') || (itemTrimmed.front() == '{'))) {
                // Flow sequence/mapping element
                std::string assembled = assembleFlow(itemTrimmed);
                elem = parseFlowValue(assembled);
            } else {
                // Could be a compact mapping entry: "key: val"
                size_t colonPos = findKeyColon(itemTrimmed);
                if (colonPos != std::string::npos) {
                    std::string key    = trimKey(itemTrimmed.substr(0, colonPos));
                    std::string valStr = trim(itemTrimmed.substr(colonPos + 1));
                    auto dict = std::make_shared<DictValue>();
                    if (!valStr.empty()) {
                        dict->set(key, parseScalar(valStr));
                    }
                    // Additional lines at deeper indent are more mapping entries
                    if (!atEnd() && cur().indent > lineIndent) {
                        RuntimeValue extra = parseMapping(cur().indent);
                        if (extra.isDict()) {
                            for (const auto& k : extra.asDict()->keys()) {
                                dict->set(k, extra.asDict()->get(k));
                            }
                        }
                    }
                    elem = RuntimeValue::fromDict(dict);
                } else {
                    elem = parseScalar(itemTrimmed);
                }
            }

            elements.push_back(elem);
        }

        return RuntimeValue(elements);
    }

    // -------------------------------------------------------------------------
    // Dispatch based on what the current line looks like
    // -------------------------------------------------------------------------
    RuntimeValue parseValue(int baseIndent) {
        if (atEnd()) return RuntimeValue();

        const std::string& content = cur().content;

        // Flow value at the top level (e.g. the user passed "[1,2,3]" directly)
        if (!content.empty() && (content.front() == '[' || content.front() == '{')) {
            std::string assembled = assembleFlow(content);
            ++pos_;
            return parseFlowValue(assembled);
        }

        if (!content.empty() && content[0] == '-' && content.size() > 1 && content[1] == ' ') {
            return parseSequence(baseIndent);
        }

        // Check if looks like a mapping (has a key: colon)
        if (findKeyColon(content) != std::string::npos) {
            return parseMapping(baseIndent);
        }

        // Single plain scalar
        std::string val = content;
        ++pos_;
        return parseScalar(val);
    }

    // -------------------------------------------------------------------------
    // Helpers
    // -------------------------------------------------------------------------
    static std::string trim(const std::string& s) {
        size_t start = s.find_first_not_of(" \t\r\n");
        if (start == std::string::npos) return "";
        size_t end = s.find_last_not_of(" \t\r\n");
        return s.substr(start, end - start + 1);
    }

public:
    RuntimeValue parse(const std::string& input) {
        lines_.clear();
        pos_ = 0;
        preprocess(input);

        if (lines_.empty()) {
            return RuntimeValue::fromDict(std::make_shared<DictValue>());
        }

        // If the first non-empty content looks like a bare JSON value, use JSON parser
        const std::string& first = lines_[0].content;
        if (!first.empty() && (first.front() == '[' || first.front() == '{')) {
            // Assemble across all lines and pass to JSON
            std::string full;
            for (const auto& l : lines_) {
                full += l.content;
                full += '\n';
            }
            std::string trimmed = trim(full);
            try {
                JsonParser jp;
                return jp.parse(trimmed);
            } catch (...) {}
        }

        return parseValue(lines_[0].indent);
    }
};

// ============================================================================
// Public helpers
// ============================================================================

RuntimeValue parseYamlString(const std::string& content) {
    YamlParser parser;
    return parser.parse(content);
}

// ============================================================================
// YAML Dump (unchanged)
// ============================================================================

static std::string dumpYamlValue(const RuntimeValue& val, int indent) {
    std::ostringstream oss;
    std::string spaces(indent, ' ');
    if (val.isVoid()) {
        oss << "null";
    } else if (val.isInt()) {
        oss << val.asInt();
    } else if (val.isFloat()) {
        oss << val.asFloat();
    } else if (val.isBool()) {
        oss << (val.asBool() ? "true" : "false");
    } else if (val.isString()) {
        std::string s = val.asString();
        if (s.find('\n') != std::string::npos) {
            oss << "|\n";
            std::istringstream iss(s);
            std::string line;
            while (std::getline(iss, line)) {
                oss << spaces << "  " << line << "\n";
            }
            std::string result = oss.str();
            if (!result.empty() && result.back() == '\n') result.pop_back();
            return result;
        } else {
            bool needsQuotes = s.empty() || s.find(':') != std::string::npos
                            || s.find('#') != std::string::npos
                            || s == "true" || s == "false" || s == "null";
            if (needsQuotes) oss << "\"" << s << "\"";
            else             oss << s;
        }
    } else if (val.isDict()) {
        auto d = val.asDict();
        if (!d || d->empty()) {
            oss << "{}";
        } else {
            oss << "\n";
            const auto& keys = d->keys();
            for (size_t idx = 0; idx < keys.size(); ++idx) {
                const std::string& key = keys[idx];
                oss << spaces << "  " << key << ": ";
                oss << dumpYamlValue(d->get(key), indent + 2);
                if (idx + 1 < keys.size()) oss << "\n";
            }
            return oss.str();
        }
    } else if (val.isArray()) {
        const auto& arr = val.asArray();
        if (arr.empty()) {
            oss << "[]";
        } else {
            oss << "\n";
            for (size_t idx = 0; idx < arr.size(); ++idx) {
                oss << spaces << "  - ";
                oss << dumpYamlValue(arr[idx], indent + 4);
                if (idx + 1 < arr.size()) oss << "\n";
            }
            return oss.str();
        }
    } else if (val.isMat()) {
        auto mat = val.asMat();
        oss << "Mat(" << mat.cols << "x" << mat.rows << ", type=" << mat.type() << ")";
    } else {
        oss << "null";
    }
    return oss.str();
}

// ============================================================================
// Registration function
// ============================================================================

void registerYamlItems(ItemRegistry& registry) {
    registry.add<ParseYamlItem>();
    registry.add<ParseYamlStrItem>();
    registry.add<ParseJsonItem>();
    registry.add<ParseJsonStrItem>();
    registry.add<DictGetItem>();
    registry.add<DictSetItem>();
    registry.add<DictHasItem>();
    registry.add<DictKeysItem>();
    registry.add<DictRemoveItem>();
    registry.add<DictSizeItem>();
    registry.add<DictNewItem>();
    registry.add<DictMergeItem>();
    registry.add<YamlDumpItem>();
    registry.add<JsonDumpItem>();
    registry.add<DictToArrayItem>();
    registry.add<MatToDictItem>();
    registry.add<ArrayToMatItem>();
    registry.add<ArrayPushItem>();
    registry.add<ArrayGetItem>();
    registry.add<ArraySizeItem>();
    registry.add<ArrayNewItem>();
}

// ============================================================================
// Item Class Implementations
// ============================================================================

ParseYamlItem::ParseYamlItem() {
    _functionName = "parse_yaml";
    _description = "Reads a YAML file from disk, parses it and returns a dict or array.";
    _category = "data";
    _params = {ParamDef::required("file_path", BaseType::STRING, "Path to the YAML file")};
    _example = "config = parse_yaml(\"settings.yaml\")";
    _returnType = "dict";
}

ExecutionResult ParseYamlItem::execute(const std::vector<RuntimeValue>& args, ExecutionContext& ctx) {
    std::string path = args[0].asString();
    std::ifstream file(path);
    if (!file.is_open()) {
        return ExecutionResult::fail("Could not open YAML file: " + path);
    }
    std::stringstream ss;
    ss << file.rdbuf();
    try {
        YamlParser parser;
        return ExecutionResult::ok(parser.parse(ss.str()));
    } catch (const std::exception& e) {
        return ExecutionResult::fail("YAML Parse Error: " + std::string(e.what()));
    }
}

ParseYamlStrItem::ParseYamlStrItem() {
    _functionName = "parse_yaml_str";
    _description = "Parses a YAML-formatted multi-line string and returns a dict or array.";
    _category = "data";
    _params = {ParamDef::required("yaml_string", BaseType::STRING, "YAML-formatted string")};
    _example = "config = parse_yaml_str(\"key: value\\nother: 123\")";
    _returnType = "dict";
}

ExecutionResult ParseYamlStrItem::execute(const std::vector<RuntimeValue>& args, ExecutionContext& ctx) {
    std::string yamlStr = args[0].asString();
    try {
        YamlParser parser;
        return ExecutionResult::ok(parser.parse(yamlStr));
    } catch (const std::exception& e) {
        return ExecutionResult::fail("YAML Parse Error: " + std::string(e.what()));
    }
}

ParseJsonItem::ParseJsonItem() {
    _functionName = "parse_json";
    _description = "Reads a JSON file from disk and parses it into a dict or array.";
    _category = "data";
    _params = {ParamDef::required("file_path", BaseType::STRING, "Path to the JSON file")};
    _example = "data = parse_json(\"data.json\")";
    _returnType = "dict";
}

ExecutionResult ParseJsonItem::execute(const std::vector<RuntimeValue>& args, ExecutionContext& ctx) {
    std::string path = args[0].asString();
    std::ifstream file(path);
    if (!file.is_open()) {
        return ExecutionResult::fail("Could not open JSON file: " + path);
    }
    std::stringstream ss;
    ss << file.rdbuf();
    try {
        JsonParser parser;
        return ExecutionResult::ok(parser.parse(ss.str()));
    } catch (const std::exception& e) {
        return ExecutionResult::fail("JSON Parse Error: " + std::string(e.what()));
    }
}

ParseJsonStrItem::ParseJsonStrItem() {
    _functionName = "parse_json_str";
    _description = "Parses a JSON-formatted string into a dict or array.";
    _category = "data";
    _params = {ParamDef::required("json_string", BaseType::STRING, "JSON-formatted string")};
    _example = "data = parse_json_str(\"{\\\"key\\\": 42}\")";
    _returnType = "dict";
}

ExecutionResult ParseJsonStrItem::execute(const std::vector<RuntimeValue>& args, ExecutionContext& ctx) {
    std::string jsonStr = args[0].asString();
    try {
        JsonParser parser;
        return ExecutionResult::ok(parser.parse(jsonStr));
    } catch (const std::exception& e) {
        return ExecutionResult::fail("JSON Parse Error: " + std::string(e.what()));
    }
}

DictGetItem::DictGetItem() {
    _functionName = "dict_get";
    _description = "Gets value at key in the dict. Returns default or void if missing.";
    _category = "data";
    _params = {
        ParamDef::required("dict",    BaseType::DICT,   "The target dict"),
        ParamDef::required("key",     BaseType::STRING, "Key to look up"),
        ParamDef::optional("default", BaseType::ANY,    "Optional default value", RuntimeValue())
    };
    _example = "val = dict_get(config, \"brightness\", 50)";
    _returnType = "any";
}

ExecutionResult DictGetItem::execute(const std::vector<RuntimeValue>& args, ExecutionContext& ctx) {
    auto dict = args[0].asDict();
    if (!dict) return ExecutionResult::fail("Invalid dict");
    std::string key = args[1].asString();
    RuntimeValue def = args.size() > 2 ? args[2] : RuntimeValue();
    return ExecutionResult::ok(dict->getOr(key, def));
}

DictSetItem::DictSetItem() {
    _functionName = "dict_set";
    _description = "Sets key to value in-place and returns the dict.";
    _category = "data";
    _params = {
        ParamDef::required("dict",  BaseType::DICT,   "The target dict"),
        ParamDef::required("key",   BaseType::STRING, "Key to set"),
        ParamDef::required("value", BaseType::ANY,    "Value to assign")
    };
    _example = "dict_set(config, \"brightness\", 80)";
    _returnType = "dict";
}

ExecutionResult DictSetItem::execute(const std::vector<RuntimeValue>& args, ExecutionContext& ctx) {
    auto dict = args[0].asDict();
    if (!dict) return ExecutionResult::fail("Invalid dict");
    dict->set(args[1].asString(), args[2]);
    return ExecutionResult::ok(args[0]);
}

DictHasItem::DictHasItem() {
    _functionName = "dict_has";
    _description = "Returns true if the dict contains the specified key.";
    _category = "data";
    _params = {
        ParamDef::required("dict", BaseType::DICT,   "The target dict"),
        ParamDef::required("key",  BaseType::STRING, "Key to check")
    };
    _example = "if dict_has(config, \"gain\")";
    _returnType = "bool";
}

ExecutionResult DictHasItem::execute(const std::vector<RuntimeValue>& args, ExecutionContext& ctx) {
    auto dict = args[0].asDict();
    if (!dict) return ExecutionResult::fail("Invalid dict");
    return ExecutionResult::ok(dict->has(args[1].asString()));
}

DictKeysItem::DictKeysItem() {
    _functionName = "dict_keys";
    _description = "Returns an array of keys in the dict.";
    _category = "data";
    _params = {ParamDef::required("dict", BaseType::DICT, "The target dict")};
    _example = "keys = dict_keys(config)";
    _returnType = "array";
}

ExecutionResult DictKeysItem::execute(const std::vector<RuntimeValue>& args, ExecutionContext& ctx) {
    auto dict = args[0].asDict();
    if (!dict) return ExecutionResult::fail("Invalid dict");
    std::vector<RuntimeValue> keys;
    for (const auto& k : dict->keys()) {
        keys.push_back(RuntimeValue(k));
    }
    return ExecutionResult::ok(RuntimeValue(keys));
}

DictRemoveItem::DictRemoveItem() {
    _functionName = "dict_remove";
    _description = "Removes key from the dict and returns the dict.";
    _category = "data";
    _params = {
        ParamDef::required("dict", BaseType::DICT,   "The target dict"),
        ParamDef::required("key",  BaseType::STRING, "Key to remove")
    };
    _example = "dict_remove(config, \"temp_key\")";
    _returnType = "dict";
}

ExecutionResult DictRemoveItem::execute(const std::vector<RuntimeValue>& args, ExecutionContext& ctx) {
    auto dict = args[0].asDict();
    if (!dict) return ExecutionResult::fail("Invalid dict");
    dict->remove(args[1].asString());
    return ExecutionResult::ok(args[0]);
}

DictSizeItem::DictSizeItem() {
    _functionName = "dict_size";
    _description = "Returns the number of elements in the dict.";
    _category = "data";
    _params = {ParamDef::required("dict", BaseType::DICT, "The target dict")};
    _example = "n = dict_size(config)";
    _returnType = "int";
}

ExecutionResult DictSizeItem::execute(const std::vector<RuntimeValue>& args, ExecutionContext& ctx) {
    auto dict = args[0].asDict();
    if (!dict) return ExecutionResult::fail("Invalid dict");
    return ExecutionResult::ok(static_cast<int64_t>(dict->size()));
}

DictNewItem::DictNewItem() {
    _functionName = "dict_new";
    _description = "Creates an empty dict.";
    _category = "data";
    _params = {};
    _example = "d = dict_new()";
    _returnType = "dict";
}

ExecutionResult DictNewItem::execute(const std::vector<RuntimeValue>& args, ExecutionContext& ctx) {
    return ExecutionResult::ok(RuntimeValue::fromDict(std::make_shared<DictValue>()));
}

DictMergeItem::DictMergeItem() {
    _functionName = "dict_merge";
    _description = "Merges two dicts into a new dict. Overlay values overwrite base values.";
    _category = "data";
    _params = {
        ParamDef::required("base",    BaseType::DICT, "Base dict"),
        ParamDef::required("overlay", BaseType::DICT, "Overlay dict")
    };
    _example = "merged = dict_merge(config1, config2)";
    _returnType = "dict";
}

ExecutionResult DictMergeItem::execute(const std::vector<RuntimeValue>& args, ExecutionContext& ctx) {
    auto base    = args[0].asDict();
    auto overlay = args[1].asDict();
    if (!base || !overlay) return ExecutionResult::fail("Invalid base or overlay dict");
    auto result = base->clone();
    for (const auto& key : overlay->keys()) {
        result->set(key, overlay->get(key));
    }
    return ExecutionResult::ok(RuntimeValue::fromDict(result));
}

YamlDumpItem::YamlDumpItem() {
    _functionName = "yaml_dump";
    _description = "Serializes a dict or array to a YAML-formatted string.";
    _category = "data";
    _params = {ParamDef::required("value", BaseType::ANY, "Value to serialize")};
    _example = "yamlStr = yaml_dump(config)";
    _returnType = "string";
}

ExecutionResult YamlDumpItem::execute(const std::vector<RuntimeValue>& args, ExecutionContext& ctx) {
    return ExecutionResult::ok(RuntimeValue(dumpYamlValue(args[0], 0)));
}

// JSON dump helper (compact)
static std::string dumpJsonValue(const RuntimeValue& val) {
    std::ostringstream oss;
    if (val.isVoid()) {
        oss << "null";
    } else if (val.isInt()) {
        oss << val.asInt();
    } else if (val.isFloat()) {
        oss << val.asFloat();
    } else if (val.isBool()) {
        oss << (val.asBool() ? "true" : "false");
    } else if (val.isString()) {
        const std::string& s = val.asString();
        oss << '"';
        for (char c : s) {
            switch (c) {
                case '"':  oss << "\\\""; break;
                case '\\': oss << "\\\\"; break;
                case '\n': oss << "\\n";  break;
                case '\r': oss << "\\r";  break;
                case '\t': oss << "\\t";  break;
                default:   oss << c;      break;
            }
        }
        oss << '"';
    } else if (val.isDict()) {
        auto d = val.asDict();
        oss << '{';
        bool first = true;
        if (d) {
            for (const auto& k : d->keys()) {
                if (!first) oss << ',';
                first = false;
                oss << '"' << k << '"' << ':' << dumpJsonValue(d->get(k));
            }
        }
        oss << '}';
    } else if (val.isArray()) {
        const auto& arr = val.asArray();
        oss << '[';
        for (size_t i = 0; i < arr.size(); ++i) {
            if (i) oss << ',';
            oss << dumpJsonValue(arr[i]);
        }
        oss << ']';
    } else if (val.isMat()) {
        auto mat = val.asMat();
        oss << "\"Mat(" << mat.cols << 'x' << mat.rows << ")\"";
    } else {
        oss << "null";
    }
    return oss.str();
}

JsonDumpItem::JsonDumpItem() {
    _functionName = "json_dump";
    _description = "Serializes a dict, array, or scalar to a compact JSON string.";
    _category = "data";
    _params = {ParamDef::required("value", BaseType::ANY, "Value to serialize")};
    _example = "jsonStr = json_dump(config)";
    _returnType = "string";
}

ExecutionResult JsonDumpItem::execute(const std::vector<RuntimeValue>& args, ExecutionContext& ctx) {
    return ExecutionResult::ok(RuntimeValue(dumpJsonValue(args[0])));
}

DictToArrayItem::DictToArrayItem() {
    _functionName = "dict_to_array";
    _description = "Converts a dict into an array of key-value pair arrays [[key, val], ...].";
    _category = "data";
    _params = {ParamDef::required("dict", BaseType::DICT, "The target dict")};
    _example = "pairs = dict_to_array(config)";
    _returnType = "array";
}

ExecutionResult DictToArrayItem::execute(const std::vector<RuntimeValue>& args, ExecutionContext& ctx) {
    auto dict = args[0].asDict();
    if (!dict) return ExecutionResult::fail("Invalid dict");
    std::vector<RuntimeValue> outer;
    for (const auto& key : dict->keys()) {
        std::vector<RuntimeValue> inner = {RuntimeValue(key), dict->get(key)};
        outer.push_back(RuntimeValue(inner));
    }
    return ExecutionResult::ok(RuntimeValue(outer));
}

MatToDictItem::MatToDictItem() {
    _functionName = "mat_to_dict";
    _description = "Extracts metadata of a Mat into a dict (keys: rows, cols, channels, type, depth).";
    _category = "data";
    _params = {ParamDef::required("mat", BaseType::MAT, "The input image Mat")};
    _example = "meta = mat_to_dict(ctx.currentMat)";
    _returnType = "dict";
}

ExecutionResult MatToDictItem::execute(const std::vector<RuntimeValue>& args, ExecutionContext& ctx) {
    cv::Mat mat = args[0].asMat();
    auto dict = std::make_shared<DictValue>();
    dict->set("rows",     RuntimeValue(static_cast<int64_t>(mat.rows)));
    dict->set("cols",     RuntimeValue(static_cast<int64_t>(mat.cols)));
    dict->set("channels", RuntimeValue(static_cast<int64_t>(mat.channels())));
    dict->set("type",     RuntimeValue(static_cast<int64_t>(mat.type())));
    dict->set("depth",    RuntimeValue(static_cast<int64_t>(mat.depth())));
    return ExecutionResult::ok(RuntimeValue::fromDict(dict));
}

ArrayToMatItem::ArrayToMatItem() {
    _functionName = "to_mat";
    _description = "Converts an array (or nested array representing a 2D matrix) to a cv::Mat.";
    _category = "data";
    _params = {ParamDef::required("array", BaseType::ARRAY, "The source array")};
    _example = "mat = to_mat(my_arr)";
    _returnType = "mat";
    _tags = {"array", "mat", "convert"};
}

ExecutionResult ArrayToMatItem::execute(const std::vector<RuntimeValue>& args, ExecutionContext& ctx) {
    if (args.empty() || !args[0].isArray()) {
        return ExecutionResult::fail("to_mat: first argument must be an array");
    }
    
    const auto& arr = args[0].asArray();
    if (arr.empty()) {
        return ExecutionResult::ok(cv::Mat());
    }
    
    // Check if it's a 2D array (list of lists)
    bool is2D = arr[0].isArray();
    if (is2D) {
        int rows = arr.size();
        int cols = arr[0].asArray().size();
        cv::Mat mat(rows, cols, CV_64F);
        for (int r = 0; r < rows; ++r) {
            if (!arr[r].isArray() || (int)arr[r].asArray().size() != cols) {
                return ExecutionResult::fail("to_mat: 2D array must have uniform column dimensions");
            }
            const auto& rowArr = arr[r].asArray();
            for (int c = 0; c < cols; ++c) {
                mat.at<double>(r, c) = rowArr[c].asNumber();
            }
        }
        return ExecutionResult::ok(mat);
    } else {
        // 1D array (vector) -> 1 x N matrix
        int cols = arr.size();
        cv::Mat mat(1, cols, CV_64F);
        for (int c = 0; c < cols; ++c) {
            mat.at<double>(0, c) = arr[c].asNumber();
        }
        return ExecutionResult::ok(mat);
    }
}

ArrayPushItem::ArrayPushItem() {
    _functionName = "array_push";
    _description = "Appends a value to an array in-place and returns the array.";
    _category = "data";
    _params = {
        ParamDef::required("array", BaseType::ARRAY, "The target array"),
        ParamDef::required("value", BaseType::ANY,   "Value to append")
    };
    _example = "array_push(my_arr, 123)";
    _returnType = "array";
}

ExecutionResult ArrayPushItem::execute(const std::vector<RuntimeValue>& args, ExecutionContext& ctx) {
    const auto& constArr = args[0].asArray();
    auto& arr = const_cast<std::vector<RuntimeValue>&>(constArr);
    arr.push_back(args[1]);
    return ExecutionResult::ok(args[0]);
}

ArrayGetItem::ArrayGetItem() {
    _functionName = "array_get";
    _description = "Gets value at the specified index. Returns void if out of bounds.";
    _category = "data";
    _params = {
        ParamDef::required("array", BaseType::ARRAY, "The target array"),
        ParamDef::required("index", BaseType::INT,   "0-based index")
    };
    _example = "val = array_get(my_arr, 0)";
    _returnType = "any";
}

ExecutionResult ArrayGetItem::execute(const std::vector<RuntimeValue>& args, ExecutionContext& ctx) {
    const auto& arr = args[0].asArray();
    int64_t idx = args[1].asInt();
    if (idx < 0 || static_cast<size_t>(idx) >= arr.size()) {
        return ExecutionResult::ok(RuntimeValue());
    }
    return ExecutionResult::ok(arr[static_cast<size_t>(idx)]);
}

ArraySizeItem::ArraySizeItem() {
    _functionName = "array_size";
    _description = "Returns the size of the array.";
    _category = "data";
    _params = {ParamDef::required("array", BaseType::ARRAY, "The target array")};
    _example = "size = array_size(my_arr)";
    _returnType = "int";
}

ExecutionResult ArraySizeItem::execute(const std::vector<RuntimeValue>& args, ExecutionContext& ctx) {
    return ExecutionResult::ok(static_cast<int64_t>(args[0].asArray().size()));
}

ArrayNewItem::ArrayNewItem() {
    _functionName = "array_new";
    _description = "Creates a new empty array.";
    _category = "data";
    _params = {};
    _example = "arr = array_new()";
    _returnType = "array";
}

ExecutionResult ArrayNewItem::execute(const std::vector<RuntimeValue>& args, ExecutionContext& ctx) {
    return ExecutionResult::ok(RuntimeValue(std::vector<RuntimeValue>{}));
}

} // namespace visionpipe
