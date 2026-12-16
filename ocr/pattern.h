#ifndef SHM_OCR_PATTERN_H
#define SHM_OCR_PATTERN_H
/* ocr/pattern.h — Track B phase B11: OCV expected-string pattern engine.

 * Spec language (one element per expected character position):
 *   A..Z 0..9 - . / # space   literal character (must be in the model charset)
 *   ?                         any single charset character
 *   [A-Z0-9]                  character class: literals and A-Z/0-9 ranges
 *   *                         wildcard: zero or more characters
 *
 * Policies (VerifyOptions / flags):
 *   case        the charset is uppercase; specs are upper-cased before parse
 *   confusable  when enabled, each literal/class character also accepts its
 *               confusable partner: 0<->O, 1<->I, 5<->S, 8<->B
 *
 * Patterns compile to per-position bitmasks over the model charset (any
 * length) plus star flags; pattern_match() does wildcard matching (DP).
 * No exceptions.
 */

#include <cstdint>
#include <string>
#include <vector>

namespace shm_ocr
{
/* Confusable pairs per roadmap B11: 0/O, 1/I, 5/S, 8/B. */
bool confusable_pair(char a, char b);

/* Bitmask over charset indices (bit i = charset[i]); length tracks charset. */
struct CharMask
{
    std::vector<uint64_t> w;
    void set(size_t i) { if (w.size() <= i / 64) w.resize(i / 64 + 1, 0); w[i / 64] |= 1ull << (i % 64); }
    bool test(size_t i) const
    {
        return i / 64 < w.size() && (w[i / 64] >> (i % 64)) & 1ull;
    }
    void or_with(const CharMask &o)
    {
        if (o.w.size() > w.size())
            w.resize(o.w.size(), 0);
        for (size_t i = 0; i < o.w.size(); i++)
            w[i] |= o.w[i];
    }
    void set_all(size_t n)
    {
        w.assign((n + 63) / 64, ~0ull);
        if (n % 64)
            w.back() = (1ull << (n % 64)) - 1;
    }
};

struct PatternElem
{
    CharMask mask;   /* allowed charset indices */
    bool star = false; /* '*' element: zero or more of ANY character */
};

struct Pattern
{
    std::vector<PatternElem> elems;
    std::string source;      /* original spec text */
    std::string charset;     /* compiled against (index = mask bit) */
    bool has_star = false;
    bool fixed_length() const { return !has_star; }
};

/* Compile spec against charset (index = bit position).
 * Returns false + *err on syntax error or characters outside the charset.
 * confusable expands literal/class masks with confusable partners. */
bool parse_pattern(const std::string &spec, const std::string &charset, bool confusable_policy,
                   Pattern &out, std::string *err);

/* True when text matches the pattern (wildcards resolved). */
bool pattern_match(const Pattern &p, const std::string &text);

/* Positional diff of text vs a FIXED-length pattern: fills count + first
 * (0-based) mismatch position, first=-1 when count==0. Length difference
 * counts as one mismatch at the first extra/missing position. */
void pattern_diff(const Pattern &p, const std::string &text, int *count, int *first);
} // namespace shm_ocr

#endif
