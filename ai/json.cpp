/* ai/json.cpp — CORE phase C7: strict JSON parser */
#include "json.h"

#include <charconv>
#include <cmath>
#include <cstring>

namespace shm_ai
{
const Json *Json::find(const char *key) const
{
    if (type != Type::Object || !key)
        return nullptr;
    for (const auto &kv : object)
        if (kv.first == key)
            return &kv.second;
    return nullptr;
}

const Json *Json::find(const std::string &key) const
{
    return find(key.c_str());
}

namespace
{
const int MAX_DEPTH = 64;

class Parser
{
public:
    explicit Parser(const std::string &text) : text_(text), pos_(0) {}

    bool parse(Json &out, std::string *err)
    {
        /* Tolerate a UTF-8 BOM at the very start. */
        if (text_.size() >= 3 && static_cast<unsigned char>(text_[0]) == 0xEF &&
            static_cast<unsigned char>(text_[1]) == 0xBB &&
            static_cast<unsigned char>(text_[2]) == 0xBF)
            pos_ = 3;
        skip_ws();
        if (!parse_value(out, 0))
        {
            fail_to(err);
            return false;
        }
        skip_ws();
        if (pos_ != text_.size())
        {
            fail("unexpected trailing characters");
            fail_to(err);
            return false;
        }
        return true;
    }

private:
    bool fail(const char *msg)
    {
        if (error_.empty())
            error_ = msg;
        return false;
    }

    void fail_to(std::string *err)
    {
        if (!err)
            return;
        /* Compute 1-based line:column for the current error position. */
        size_t line = 1, col = 1;
        const size_t upto = pos_ < text_.size() ? pos_ : text_.size();
        for (size_t i = 0; i < upto; ++i)
        {
            if (text_[i] == '\n')
            {
                ++line;
                col = 1;
            }
            else
            {
                ++col;
            }
        }
        *err = error_.empty() ? "parse error" : error_;
        *err += " at line " + std::to_string(line) + ", column " + std::to_string(col);
    }

    void skip_ws()
    {
        while (pos_ < text_.size())
        {
            const char c = text_[pos_];
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r')
                ++pos_;
            else
                break;
        }
    }

    bool parse_value(Json &out, int depth)
    {
        if (depth > MAX_DEPTH)
            return fail("nesting too deep");
        if (pos_ >= text_.size())
            return fail("unexpected end of input");
        const char c = text_[pos_];
        switch (c)
        {
        case '{':
            return parse_object(out, depth);
        case '[':
            return parse_array(out, depth);
        case '"':
            out.type = Json::Type::String;
            return parse_string(out.string);
        case 't':
            return parse_literal("true", out, Json::Type::Bool, true);
        case 'f':
            return parse_literal("false", out, Json::Type::Bool, false);
        case 'n':
            return parse_literal("null", out, Json::Type::Null, false);
        default:
            if (c == '-' || (c >= '0' && c <= '9'))
                return parse_number(out);
            return fail("unexpected character");
        }
    }

    bool parse_literal(const char *lit, Json &out, Json::Type type, bool bval)
    {
        const size_t n = std::strlen(lit);
        if (text_.compare(pos_, n, lit) != 0)
            return fail("invalid literal");
        pos_ += n;
        out.type = type;
        if (type == Json::Type::Bool)
            out.boolean = bval;
        return true;
    }

    static int hex_val(char c)
    {
        if (c >= '0' && c <= '9')
            return c - '0';
        if (c >= 'a' && c <= 'f')
            return c - 'a' + 10;
        if (c >= 'A' && c <= 'F')
            return c - 'A' + 10;
        return -1;
    }

    bool parse_hex4(uint32_t &out)
    {
        if (pos_ + 4 > text_.size())
            return fail("truncated \\u escape");
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i)
        {
            const int h = hex_val(text_[pos_ + size_t(i)]);
            if (h < 0)
                return fail("invalid \\u escape");
            v = (v << 4) | uint32_t(h);
        }
        pos_ += 4;
        out = v;
        return true;
    }

    static void append_utf8(std::string &s, uint32_t cp)
    {
        if (cp < 0x80)
        {
            s.push_back(char(cp));
        }
        else if (cp < 0x800)
        {
            s.push_back(char(0xC0 | (cp >> 6)));
            s.push_back(char(0x80 | (cp & 0x3F)));
        }
        else if (cp < 0x10000)
        {
            s.push_back(char(0xE0 | (cp >> 12)));
            s.push_back(char(0x80 | ((cp >> 6) & 0x3F)));
            s.push_back(char(0x80 | (cp & 0x3F)));
        }
        else
        {
            s.push_back(char(0xF0 | (cp >> 18)));
            s.push_back(char(0x80 | ((cp >> 12) & 0x3F)));
            s.push_back(char(0x80 | ((cp >> 6) & 0x3F)));
            s.push_back(char(0x80 | (cp & 0x3F)));
        }
    }

    bool parse_string(std::string &out)
    {
        if (pos_ >= text_.size() || text_[pos_] != '"')
            return fail("expected string");
        ++pos_;
        out.clear();
        while (true)
        {
            if (pos_ >= text_.size())
                return fail("unterminated string");
            const unsigned char c = static_cast<unsigned char>(text_[pos_++]);
            if (c == '"')
                return true;
            if (c < 0x20)
                return fail("unescaped control character in string");
            if (c != '\\')
            {
                out.push_back(char(c));
                continue;
            }
            if (pos_ >= text_.size())
                return fail("unterminated escape");
            const char e = text_[pos_++];
            switch (e)
            {
            case '"': out.push_back('"'); break;
            case '\\': out.push_back('\\'); break;
            case '/': out.push_back('/'); break;
            case 'b': out.push_back('\b'); break;
            case 'f': out.push_back('\f'); break;
            case 'n': out.push_back('\n'); break;
            case 'r': out.push_back('\r'); break;
            case 't': out.push_back('\t'); break;
            case 'u':
            {
                uint32_t cp = 0;
                if (!parse_hex4(cp))
                    return false;
                if (cp >= 0xD800 && cp <= 0xDBFF)
                {
                    if (pos_ + 2 > text_.size() || text_[pos_] != '\\' ||
                        text_[pos_ + 1] != 'u')
                        return fail("unpaired high surrogate");
                    pos_ += 2;
                    uint32_t lo = 0;
                    if (!parse_hex4(lo))
                        return false;
                    if (lo < 0xDC00 || lo > 0xDFFF)
                        return fail("invalid low surrogate");
                    cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                }
                else if (cp >= 0xDC00 && cp <= 0xDFFF)
                {
                    return fail("unpaired low surrogate");
                }
                append_utf8(out, cp);
                break;
            }
            default:
                return fail("invalid escape character");
            }
        }
    }

    bool parse_number(Json &out)
    {
        const size_t start = pos_;
        if (text_[pos_] == '-')
            ++pos_;
        if (pos_ >= text_.size())
            return fail("invalid number");
        if (text_[pos_] == '0')
        {
            ++pos_;
            if (pos_ < text_.size() && text_[pos_] >= '0' && text_[pos_] <= '9')
                return fail("leading zeros are not allowed");
        }
        else if (text_[pos_] >= '1' && text_[pos_] <= '9')
        {
            while (pos_ < text_.size() && text_[pos_] >= '0' && text_[pos_] <= '9')
                ++pos_;
        }
        else
        {
            return fail("invalid number");
        }
        bool is_float_token = false;
        if (pos_ < text_.size() && text_[pos_] == '.')
        {
            is_float_token = true;
            ++pos_;
            if (pos_ >= text_.size() || text_[pos_] < '0' || text_[pos_] > '9')
                return fail("invalid fraction in number");
            while (pos_ < text_.size() && text_[pos_] >= '0' && text_[pos_] <= '9')
                ++pos_;
        }
        if (pos_ < text_.size() && (text_[pos_] == 'e' || text_[pos_] == 'E'))
        {
            is_float_token = true;
            ++pos_;
            if (pos_ < text_.size() && (text_[pos_] == '+' || text_[pos_] == '-'))
                ++pos_;
            if (pos_ >= text_.size() || text_[pos_] < '0' || text_[pos_] > '9')
                return fail("invalid exponent in number");
            while (pos_ < text_.size() && text_[pos_] >= '0' && text_[pos_] <= '9')
                ++pos_;
        }

        const char *first = text_.data() + start;
        const char *last = text_.data() + pos_;
        out.type = Json::Type::Number;
        out.is_integer = false;
        out.integer = 0;
        out.number = 0.0;

        if (!is_float_token)
        {
            int64_t iv = 0;
            const auto r = std::from_chars(first, last, iv);
            if (r.ec == std::errc() && r.ptr == last)
            {
                out.is_integer = true;
                out.integer = iv;
                out.number = double(iv);
                return true;
            }
        }
        double dv = 0.0;
        const auto r = std::from_chars(first, last, dv);
        if (r.ec != std::errc() || r.ptr != last || !std::isfinite(dv))
            return fail("number out of range");
        out.number = dv;
        return true;
    }

    bool parse_array(Json &out, int depth)
    {
        ++pos_; /* '[' */
        out.type = Json::Type::Array;
        out.array.clear();
        skip_ws();
        if (pos_ < text_.size() && text_[pos_] == ']')
        {
            ++pos_;
            return true;
        }
        while (true)
        {
            Json item;
            skip_ws();
            if (!parse_value(item, depth + 1))
                return false;
            out.array.push_back(std::move(item));
            skip_ws();
            if (pos_ >= text_.size())
                return fail("unterminated array");
            const char c = text_[pos_];
            if (c == ',')
            {
                ++pos_;
                continue;
            }
            if (c == ']')
            {
                ++pos_;
                return true;
            }
            return fail("expected ',' or ']' in array");
        }
    }

    bool parse_object(Json &out, int depth)
    {
        ++pos_; /* '{' */
        out.type = Json::Type::Object;
        out.object.clear();
        skip_ws();
        if (pos_ < text_.size() && text_[pos_] == '}')
        {
            ++pos_;
            return true;
        }
        while (true)
        {
            skip_ws();
            if (pos_ >= text_.size() || text_[pos_] != '"')
                return fail("expected string key in object");
            std::string key;
            if (!parse_string(key))
                return false;
            skip_ws();
            if (pos_ >= text_.size() || text_[pos_] != ':')
                return fail("expected ':' after object key");
            ++pos_;
            skip_ws();
            Json val;
            if (!parse_value(val, depth + 1))
                return false;
            for (const auto &kv : out.object)
                if (kv.first == key)
                    return fail("duplicate object key");
            out.object.emplace_back(std::move(key), std::move(val));
            skip_ws();
            if (pos_ >= text_.size())
                return fail("unterminated object");
            const char c = text_[pos_];
            if (c == ',')
            {
                ++pos_;
                continue;
            }
            if (c == '}')
            {
                ++pos_;
                return true;
            }
            return fail("expected ',' or '}' in object");
        }
    }

    const std::string &text_;
    size_t pos_;
    std::string error_;
};
} // namespace

bool parse_json(const std::string &text, Json &out, std::string *err)
{
    if (err)
        err->clear();
    out = Json();
    Parser p(text);
    return p.parse(out, err);
}
} // namespace shm_ai
