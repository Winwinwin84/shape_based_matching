/* ocr/pattern.cpp — B11 pattern engine implementation. */
#include "pattern.h"

#include <algorithm>
#include <cctype>

namespace shm_ocr
{
bool confusable_pair(char a, char b)
{
    if (a == b)
        return false;
    static const char *pairs[] = {"0O", "1I", "5S", "8B"};
    for (const char *p : pairs)
        if ((p[0] == a && p[1] == b) || (p[1] == a && p[0] == b))
            return true;
    return false;
}

namespace
{
int charset_index(const std::string &charset, char c)
{
    size_t i = charset.find(c);
    return i == std::string::npos ? -1 : (int) i;
}

void expand_confusable(const std::string &charset, CharMask &mask)
{
    std::vector<size_t> extra;
    for (size_t i = 0; i < charset.size(); i++)
        if (mask.test(i))
            for (size_t j = 0; j < charset.size(); j++)
                if (confusable_pair(charset[i], charset[j]))
                    extra.push_back(j);
    for (size_t j : extra)
        mask.set(j);
}

/* charset index per text character (-1 = outside charset) */
std::vector<int> text_indices(const Pattern &p, const std::string &text)
{
    std::vector<int> ti(text.size(), -1);
    for (size_t i = 0; i < text.size(); i++)
        ti[i] = charset_index(p.charset, text[i]);
    return ti;
}
} // namespace

bool parse_pattern(const std::string &spec_in, const std::string &charset, bool confusable_policy,
                   Pattern &out, std::string *err)
{
    auto fail = [&](const std::string &m) -> bool {
        if (err)
            *err = m;
        out = Pattern();
        return false;
    };
    if (charset.empty())
        return fail("pattern: empty charset");

    std::string spec = spec_in;
    std::transform(spec.begin(), spec.end(), spec.begin(),
                   [](unsigned char c) { return (char) std::toupper(c); });

    out = Pattern();
    out.source = spec;
    out.charset = charset;

    size_t i = 0;
    while (i < spec.size())
    {
        char c = spec[i];
        PatternElem e;
        if (c == '*')
        {
            e.star = true;
            e.mask.set_all(charset.size());
            out.has_star = true;
            out.elems.push_back(std::move(e));
            i++;
        }
        else if (c == '?')
        {
            e.mask.set_all(charset.size());
            out.elems.push_back(std::move(e));
            i++;
        }
        else if (c == '[')
        {
            size_t j = i + 1;
            if (j >= spec.size() || spec[j] == ']')
                return fail("pattern: empty or unterminated character class");
            while (j < spec.size() && spec[j] != ']')
            {
                char lo = spec[j];
                int li = charset_index(charset, lo);
                if (li < 0)
                    return fail("pattern: class character outside charset");
                if (j + 2 < spec.size() && spec[j + 1] == '-' && spec[j + 2] != ']')
                {
                    char hi = spec[j + 2];
                    int hi_i = charset_index(charset, hi);
                    if (hi_i < 0)
                        return fail("pattern: class range bound outside charset");
                    if (hi_i < li)
                        return fail("pattern: reversed class range");
                    for (int k = li; k <= hi_i; k++)
                        e.mask.set((size_t) k);
                    j += 3;
                }
                else
                {
                    e.mask.set((size_t) li);
                    j++;
                }
            }
            if (j >= spec.size())
                return fail("pattern: unterminated character class");
            if (confusable_policy)
                expand_confusable(charset, e.mask);
            out.elems.push_back(std::move(e));
            i = j + 1; /* skip ']' */
        }
        else
        {
            int ci = charset_index(charset, c);
            if (ci < 0)
                return fail("pattern: literal outside charset");
            e.mask.set((size_t) ci);
            if (confusable_policy)
                expand_confusable(charset, e.mask);
            out.elems.push_back(std::move(e));
            i++;
        }
    }
    return true;
}

bool pattern_match(const Pattern &p, const std::string &text)
{
    const std::vector<int> ti = text_indices(p, text);
    const size_t L = p.elems.size(), N = text.size();
    /* dp[j]: pattern prefix [0..i) matches text[0..j) */
    std::vector<char> dp(N + 1, 0), nd(N + 1, 0);
    dp[0] = 1;
    for (size_t i = 0; i < L; i++)
    {
        std::fill(nd.begin(), nd.end(), 0);
        const PatternElem &e = p.elems[i];
        if (e.star)
        {
            nd[0] = dp[0];
            for (size_t j = 1; j <= N; j++)
                nd[j] = dp[j] || nd[j - 1]; /* consume nothing, or one more char */
        }
        else
        {
            for (size_t j = 1; j <= N; j++)
                if (dp[j - 1] && ti[j - 1] >= 0 && e.mask.test((size_t) ti[j - 1]))
                    nd[j] = 1;
        }
        dp.swap(nd);
    }
    return dp[N] != 0;
}

void pattern_diff(const Pattern &p, const std::string &text, int *count, int *first)
{
    const std::vector<int> ti = text_indices(p, text);
    const size_t L = p.elems.size(), N = text.size();
    const size_t common = std::min(L, N);
    int cnt = 0, fst = -1;
    for (size_t i = 0; i < common; i++)
    {
        if (p.elems[i].star)
            continue; /* positional diff is defined for fixed-length patterns */
        const bool ok = ti[i] >= 0 && p.elems[i].mask.test((size_t) ti[i]);
        if (!ok)
        {
            cnt++;
            if (fst < 0)
                fst = (int) i;
        }
    }
    if (L != N)
    {
        cnt += (int) (L > N ? L - N : N - L);
        if (fst < 0)
            fst = (int) common;
    }
    *count = cnt;
    *first = fst;
}
} // namespace shm_ocr
