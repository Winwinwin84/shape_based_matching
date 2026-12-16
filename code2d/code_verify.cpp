/*
 * code2d/code_verify.cpp — Track A phase A7: shm_code_verify.
 *
 * Decode + content verification in one call, reported through the unified
 * ShmVerifyResult (Pass / Fail / Reject).  The decoder is the same
 * exception-isolated zxing-cpp wrapper used by shm_code_decode, so the flag,
 * ROI and multi-symbol semantics are identical.
 *
 * The pattern language is byte-oriented and case-sensitive:
 *   literal byte  must equal the same byte
 *   '?'           matches exactly one byte
 *   '*'           matches any sequence of bytes (including empty)
 *
 * For FAIL reporting the pattern is aligned against the decoded payload with a
 * dynamic-programming wildcard alignment that minimises the number of
 * positional differences; the alignment yields the compared string that
 * mismatch_count / first_mismatch / length are computed from.
 */
#define SHM_BUILDING_DLL
#include "shm_api.h"
#include "shm_internal.h"
#include "code_api_internal.h"
#include "code_decode.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <string>
#include <vector>

namespace
{

void copy_fixed(char *dst, size_t cap, const std::string &src) noexcept
{
    if (!dst || cap == 0)
        return;
    const size_t n = std::min(src.size(), cap - 1);
    if (n > 0)
        std::memcpy(dst, src.data(), n);
    dst[n] = '\0';
}

int fail(const char *msg, int code) noexcept
{
    try
    {
        shm_internal::set_last_error(msg);
    }
    catch (...)
    {
    }
    return code;
}

/* One compared position produced by the wildcard alignment.  A side may be
 * absent (pattern longer than payload, payload longer than pattern); an absent
 * side never equals a present one. */
struct CmpPos
{
    uint8_t pat = 0;
    uint8_t val = 0;
    /* POS_LITERAL compares pat with val; POS_ANY ('?') and POS_STAR ('*'
     * consuming a byte) always agree; POS_PAT_ONLY / POS_VAL_ONLY have one
     * side missing and always disagree. */
    int kind = 0;
};

enum CmpKind
{
    POS_LITERAL = 0,
    POS_ANY = 1,
    POS_STAR = 2,
    POS_PAT_ONLY = 3,
    POS_VAL_ONLY = 4
};

struct Alignment
{
    std::vector<CmpPos> positions;
    int32_t mismatch_count = 0;
    int32_t first_mismatch = -1;
    int32_t length = 0;
};

/* DP choices for the alignment backtrack. */
enum Choice : uint8_t
{
    CHOICE_MATCH = 0,   /* literal/'?' consumes one pattern byte + one value byte */
    CHOICE_STAR_EMPTY,  /* '*' matches the empty sequence */
    CHOICE_STAR_TAKE,   /* '*' consumes one value byte */
    CHOICE_PAT_LEFT,    /* literal/'?' with no value byte left */
    CHOICE_VAL_LEFT     /* pattern exhausted, value byte left over */
};

/*
 * Aligns `pat` (may contain '*' and '?') against `val` and returns the
 * comparison positions.  mismatch_count == 0 exactly when the glob matches.
 * Sizes are bounded by SHM_TEXT_STRIDE, so the (m+1)x(n+1) table is <= 1 MiB.
 */
Alignment align_pattern(const std::string &pat, const std::string &val)
{
    Alignment out;
    const int m = static_cast<int>(pat.size());
    const int n = static_cast<int>(val.size());
    const int stride = n + 1;

    /* cost[i][j] = fewest mismatching positions to match pat[i..m) to val[j..n) */
    std::vector<int32_t> cost(static_cast<size_t>(m + 1) * static_cast<size_t>(stride), 0);
    std::vector<uint8_t> choice(static_cast<size_t>(m + 1) * static_cast<size_t>(stride),
                                CHOICE_VAL_LEFT);
    auto C = [&](int i, int j) -> int32_t & { return cost[static_cast<size_t>(i) * stride + j]; };
    auto K = [&](int i, int j) -> uint8_t & { return choice[static_cast<size_t>(i) * stride + j]; };

    for (int j = 0; j <= n; ++j)
    {
        C(m, j) = n - j; /* leftover value bytes cost one mismatch each */
        K(m, j) = CHOICE_VAL_LEFT;
    }
    for (int i = m - 1; i >= 0; --i)
    {
        const uint8_t p = static_cast<uint8_t>(pat[static_cast<size_t>(i)]);
        if (p == '*')
        {
            C(i, n) = C(i + 1, n);
            K(i, n) = CHOICE_STAR_EMPTY;
        }
        else
        {
            C(i, n) = 1 + C(i + 1, n);
            K(i, n) = CHOICE_PAT_LEFT;
        }
        for (int j = n - 1; j >= 0; --j)
        {
            const uint8_t v = static_cast<uint8_t>(val[static_cast<size_t>(j)]);
            if (p == '*')
            {
                const int32_t empty = C(i + 1, j);
                const int32_t take = C(i, j + 1);
                if (empty <= take)
                {
                    C(i, j) = empty;
                    K(i, j) = CHOICE_STAR_EMPTY;
                }
                else
                {
                    C(i, j) = take;
                    K(i, j) = CHOICE_STAR_TAKE;
                }
            }
            else if (p == '?')
            {
                C(i, j) = C(i + 1, j + 1);
                K(i, j) = CHOICE_MATCH;
            }
            else
            {
                C(i, j) = (p == v ? 0 : 1) + C(i + 1, j + 1);
                K(i, j) = CHOICE_MATCH;
            }
        }
    }

    /* Backtrack the cheapest alignment, preferring '*' matching empty on ties. */
    int i = 0;
    int j = 0;
    while (i < m || j < n)
    {
        if (i >= m)
        {
            CmpPos pos;
            pos.kind = POS_VAL_ONLY;
            pos.val = static_cast<uint8_t>(val[static_cast<size_t>(j)]);
            out.positions.push_back(pos);
            ++j;
            continue;
        }
        const uint8_t p = static_cast<uint8_t>(pat[static_cast<size_t>(i)]);
        if (p == '*')
        {
            if (j >= n || K(i, j) == CHOICE_STAR_EMPTY)
            {
                ++i;
                continue;
            }
            CmpPos pos; /* '*' consumes one byte: always agrees */
            pos.kind = POS_STAR;
            pos.val = static_cast<uint8_t>(val[static_cast<size_t>(j)]);
            out.positions.push_back(pos);
            ++j;
            continue;
        }
        if (j >= n)
        {
            CmpPos pos; /* pattern byte with nothing to compare against */
            pos.kind = POS_PAT_ONLY;
            pos.pat = p;
            out.positions.push_back(pos);
            ++i;
            continue;
        }
        CmpPos pos;
        pos.kind = (p == '?') ? POS_ANY : POS_LITERAL;
        pos.pat = p;
        pos.val = static_cast<uint8_t>(val[static_cast<size_t>(j)]);
        out.positions.push_back(pos);
        ++i;
        ++j;
    }

    out.length = static_cast<int32_t>(out.positions.size());
    for (size_t k = 0; k < out.positions.size(); ++k)
    {
        const CmpPos &pos = out.positions[k];
        bool same = false;
        switch (pos.kind)
        {
        case POS_LITERAL:
            same = (pos.pat == pos.val);
            break;
        case POS_ANY:
        case POS_STAR:
            same = true;
            break;
        default:
            same = false;
            break;
        }
        if (same)
            continue;
        if (out.first_mismatch < 0)
            out.first_mismatch = static_cast<int32_t>(k);
        ++out.mismatch_count;
    }
    return out;
}

float score_of(int32_t length, int32_t mismatch)
{
    if (length <= 0)
        return 0.0f;
    const float s = 100.0f * static_cast<float>(length - mismatch) / static_cast<float>(length);
    if (s < 0.0f)
        return 0.0f;
    if (s > 100.0f)
        return 100.0f;
    return s;
}

} // namespace

extern "C"
{

SHM_EXPORT int SHM_CALL shm_code_verify(ShmHandle handle,
                                        const uint8_t *gray, int32_t width, int32_t height, int32_t step,
                                        int32_t flags,
                                        int32_t roi_x, int32_t roi_y, int32_t roi_width, int32_t roi_height,
                                        int32_t max_results,
                                        const char *expected,
                                        ShmVerifyResult *out)
{
    if (out)
        std::memset(out, 0, sizeof(*out));

    try
    {
        if (!out)
            return fail("shm_code_verify: out pointer is null", SHM_ERR_INVALID_ARG);
        if (!shm_internal::is_valid_handle(handle))
            return fail("shm_code_verify: invalid handle", SHM_ERR_INVALID_HANDLE);
        if (!gray)
            return fail("shm_code_verify: grayscale image pointer is null", SHM_ERR_INVALID_ARG);
        if (!expected)
            return fail("shm_code_verify: expected pattern is null", SHM_ERR_INVALID_ARG);
        const size_t pat_len = std::strlen(expected);
        if (pat_len + 1 > static_cast<size_t>(SHM_TEXT_STRIDE))
            return fail("shm_code_verify: expected pattern exceeds SHM_TEXT_STRIDE bytes",
                        SHM_ERR_INVALID_ARG);

        shm_code2d::DecodeOptions opts;
        const char *ferr = nullptr;
        if (!shm_code2d::parse_decode_flags(flags, max_results, &opts, &ferr))
        {
            const std::string msg = std::string("shm_code_verify: ") +
                                    (ferr ? ferr : "invalid flags/max_results");
            return fail(msg.c_str(), SHM_ERR_INVALID_ARG);
        }
        opts.roi_x = roi_x;
        opts.roi_y = roi_y;
        opts.roi_width = roi_width;
        opts.roi_height = roi_height;

        out->first_mismatch = -1;

        std::vector<shm_code2d::DecodeResult> results;
        std::string err;
        const int rc = shm_code2d::decode_gray(gray, width, height, step, opts, &results, &err);
        if (rc != SHM_OK)
        {
            const std::string msg = "shm_code_verify: " +
                                    (err.empty() ? std::string("decode failed") : err);
            return fail(msg.c_str(), rc);
        }

        const size_t n = std::min(results.size(), static_cast<size_t>(max_results));

        /* Same text-slot contract as shm_code_decode: validate every payload
         * before reporting anything. */
        for (size_t i = 0; i < n; ++i)
        {
            if (results[i].text.size() + 1 > static_cast<size_t>(SHM_TEXT_STRIDE))
                return fail("shm_code_verify: decoded text exceeds SHM_TEXT_STRIDE bytes",
                            SHM_ERR_BUFFER_TOO_SMALL);
        }

        copy_fixed(out->expected, sizeof(out->expected), std::string(expected, pat_len));

        if (n == 0)
        {
            out->state = SHM_VERIFY_REJECT;
            out->score = 0.0f;
            out->length = 0;
            out->mismatch_count = 0;
            out->first_mismatch = -1;
            out->actual[0] = '\0';
            return SHM_OK;
        }

        const std::string pat(expected, pat_len);
        int best = -1;
        Alignment best_align;
        for (size_t i = 0; i < n; ++i)
        {
            const Alignment a = align_pattern(pat, results[i].text);
            if (a.mismatch_count == 0)
            {
                out->state = SHM_VERIFY_PASS;
                out->score = 100.0f;
                out->length = a.length;
                out->mismatch_count = 0;
                out->first_mismatch = -1;
                copy_fixed(out->actual, sizeof(out->actual), results[i].text);
                return SHM_OK;
            }
            if (best < 0 || a.mismatch_count < best_align.mismatch_count ||
                (a.mismatch_count == best_align.mismatch_count &&
                 score_of(a.length, a.mismatch_count) > score_of(best_align.length,
                                                                best_align.mismatch_count)))
            {
                best = static_cast<int>(i);
                best_align = a;
            }
        }

        out->state = SHM_VERIFY_FAIL;
        out->length = best_align.length;
        out->mismatch_count = best_align.mismatch_count;
        out->first_mismatch = best_align.first_mismatch;
        out->score = score_of(best_align.length, best_align.mismatch_count);
        copy_fixed(out->actual, sizeof(out->actual), results[static_cast<size_t>(best)].text);
        return SHM_OK;
    }
    catch (const std::exception &e)
    {
        if (out)
            std::memset(out, 0, sizeof(*out));
        const std::string msg = std::string("shm_code_verify: ") +
                                (e.what() ? e.what() : "internal error");
        return fail(msg.c_str(), SHM_ERR_INTERNAL);
    }
    catch (...)
    {
        if (out)
            std::memset(out, 0, sizeof(*out));
        return fail("shm_code_verify: unknown internal error", SHM_ERR_INTERNAL);
    }
}

} // extern "C"
