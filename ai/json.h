#ifndef SHM_AI_JSON_H
#define SHM_AI_JSON_H

/* ai/json.h — CORE phase C7: small strict JSON parser (RFC 8259 subset,
 * whole-document). Used for model manifests and config objects; no
 * dependencies, no exceptions needed by callers. */

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace shm_ai
{
struct Json
{
    enum class Type
    {
        Null,
        Bool,
        Number,
        String,
        Array,
        Object
    };

    Type type = Type::Null;
    bool boolean = false;
    double number = 0.0;
    bool is_integer = false; /* number token has no fraction/exponent and fits int64 */
    int64_t integer = 0;
    std::string string;
    std::vector<Json> array;
    std::vector<std::pair<std::string, Json>> object;

    bool is_object() const { return type == Type::Object; }
    bool is_array() const { return type == Type::Array; }
    bool is_string() const { return type == Type::String; }
    bool is_number() const { return type == Type::Number; }
    bool is_bool() const { return type == Type::Bool; }
    bool is_null() const { return type == Type::Null; }

    /* Object member lookup; NULL if not present or not an object. */
    const Json *find(const char *key) const;
    const Json *find(const std::string &key) const;
};

/* Parses one complete JSON document. Returns false and fills *err
 * (with line:column) on any syntax error. Rejects duplicate object keys and
 * nesting deeper than 64 levels. */
bool parse_json(const std::string &text, Json &out, std::string *err);
} // namespace shm_ai

#endif
