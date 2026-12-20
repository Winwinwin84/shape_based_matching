/* ocr/ocr_verify.cpp — B12 constrained verification implementation. */
#include "ocr_verify.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace shm_ocr
{
namespace
{
struct State
{
    double score = 0.0;
    int k = 0;                    /* pattern positions emitted */
    int last = -1;                /* class emitted at previous timestep (0=blank) */
    std::vector<int> chars;       /* class indices emitted per position */
    std::vector<float> pos_prob;  /* softmax prob of that emission per position */
};

void softmax_row(const float *row, int nc, std::vector<float> &out, bool already_probs = false)
{
    out.resize((size_t) nc);
    if (already_probs)
    {
        double sum = 0.0;
        for (int c = 0; c < nc; c++)
            sum += std::max(0.0, (double) row[c]);
        if (sum < 1e-9)
            sum = 1.0;
        for (int c = 0; c < nc; c++)
            out[(size_t) c] = (float) (std::max(0.0, (double) row[c]) / sum);
        return;
    }
    float mx = row[0];
    for (int c = 1; c < nc; c++)
        mx = std::max(mx, row[c]);
    double sum = 0.0;
    for (int c = 0; c < nc; c++)
    {
        double e = std::exp(row[c] - mx);
        out[(size_t) c] = (float) e;
        sum += e;
    }
    for (int c = 0; c < nc; c++)
        out[(size_t) c] /= (float) sum;
}

/* Constrained CTC beam: force emission of exactly the pattern characters.
 * Operates on precomputed rec logits (row-major T x NC) so the caller can
 * reuse the recognition run from read(). Returns true and fills text + mean
 * per-position similarity when a full path exists (k == L). text is empty
 * (true) when no path fits in T steps. */
bool constrained_decode(const Engine &eng, const std::vector<float> &lg, int T, int NC,
                        const Pattern &pat, const std::string &charset, int beam_width,
                        std::string &text, float &mean_pos)
{
    const int L = (int) pat.elems.size();
    text.clear();
    mean_pos = 0.0f;
    if (L == 0 || 2 * L > T) /* need >= 1 frame per char + blanks: rough bound */
        return true;

    std::vector<State> beam(1);
    std::vector<float> probs;
    for (int t = 0; t < T; t++)
    {
        softmax_row(lg.data() + (size_t) t * NC, NC, probs, eng.config().rec_probs);
        std::vector<State> nxt;
        nxt.reserve(beam.size() * 4);
        for (const State &s : beam)
        {
            { /* blank branch */
                State n;
                n.score = s.score + std::log((double) probs[0] + 1e-12);
                n.k = s.k;
                n.last = 0;
                n.chars = s.chars;
                n.pos_prob = s.pos_prob;
                nxt.push_back(std::move(n));
            }
            if (s.k < L)
            {
                const PatternElem &el = pat.elems[(size_t) s.k];
                for (size_t ci = 0; ci < pat.charset.size(); ci++)
                {
                    if (!el.mask.test(ci))
                        continue;
                    const int c = (int) ci + 1; /* class = charset index + 1 */
                    if (c >= NC || c == s.last)
                        continue;
                    const float p = probs[(size_t) c];
                    if (p < 1e-7f)
                        continue;
                    State n;
                    n.score = s.score + std::log((double) p);
                    n.k = s.k + 1;
                    n.last = c;
                    n.chars = s.chars;
                    n.chars.push_back(c);
                    n.pos_prob = s.pos_prob;
                    n.pos_prob.push_back(p);
                    nxt.push_back(std::move(n));
                }
            }
        }
        std::sort(nxt.begin(), nxt.end(), [](const State &a, const State &b) {
            return a.score > b.score;
        });
        /* dedupe by (k,last), keep best, cap width */
        std::vector<State> keep;
        keep.reserve((size_t) beam_width);
        for (State &s : nxt)
        {
            bool dup = false;
            for (const State &q : keep)
                if (q.k == s.k && q.last == s.last)
                {
                    dup = true;
                    break;
                }
            if (!dup)
                keep.push_back(std::move(s));
            if ((int) keep.size() >= beam_width)
                break;
        }
        beam = std::move(keep);
    }

    const State *best = nullptr;
    for (const State &s : beam)
        if (s.k == L && (!best || s.score > best->score))
            best = &s;
    if (!best)
        return true; /* no full path: image does not support the pattern */
    for (int c : best->chars)
        text.push_back(charset[(size_t) c - 1]);
    double sum = 0.0;
    for (float p : best->pos_prob)
        sum += p;
    mean_pos = (float) (sum / best->pos_prob.size());
    return true;
}

/* ---- P0.2: CTC posterior margin (manifest key rec_verify_margin) ----
 *
 * mean_pos above is the mean emission prob along the BEST forced path: one
 * confidently-wrong glyph is diluted by correct neighbours, and the forced
 * path can blank-skip a disagreeing glyph, so a near-miss expected string
 * (one edit from what the image really says) can score >0.9. Measured:
 * 663/6889 false PASS at 0.72 (real_results.md sec 14).
 *
 * The principled quantity is the CTC posterior log P(labels | emissions),
 * summed over ALL alignments by the forward algorithm. The competitor is the
 * strip's own free (greedy) reading: if the image really reads X, any mutated
 * Y has log P(Y) < log P(X), so requiring
 *     log P(expected) - log P(greedy) >= -delta
 * rejects every near-miss while leaving true positives untouched: expected ==
 * greedy gives margin 0, and on a noisy strip whose truth is expected,
 * blanking a low-prob glyph beats emitting it, so P(expected) >= P(noise).
 */
double lae(double a, double b) /* log-add-exp with -1e300 = -inf sentinel */
{
    if (a < -1e299)
        return b;
    if (b < -1e299)
        return a;
    const double m = std::max(a, b);
    return m + std::log(std::exp(a - m) + std::exp(b - m));
}

double lse_sub(double tot, double x) /* log(exp(tot)-exp(x)), x <= tot */
{
    if (x < -1e299)
        return tot;
    const double d = x - tot; /* <= 0 */
    if (d > -1e-12)
        return -1e300;
    return tot + std::log(-std::expm1(d));
}

/* log P(label sequence | emissions) under CTC, summed over all alignments.
 * Position k of the sequence accepts the classes allowed[k] (class ids >= 1);
 * DP states are (k, last) with last = class emitted at the previous timestep
 * (0 = blank). Returns -1e300 when no alignment exists. */
double ctc_forward_logprob(const Engine &eng, const std::vector<float> &lg, int T, int NC,
                           const std::vector<std::vector<int>> &allowed)
{
    const int L = (int)allowed.size();
    std::vector<float> probs;
    std::vector<double> alpha((size_t)(L + 1) * NC, -1e300), nxt((size_t)(L + 1) * NC);
    alpha[0] = 0.0; /* state (k=0, last=blank) */
    for (int t = 0; t < T; t++)
    {
        softmax_row(lg.data() + (size_t)t * NC, NC, probs, eng.config().rec_probs);
        std::fill(nxt.begin(), nxt.end(), -1e300);
        const double lp0 = std::log((double)probs[0] + 1e-12);
        for (int k = 0; k <= L; k++)
        {
            const double *a = alpha.data() + (size_t)k * NC;
            double tot = -1e300;
            for (int c = 0; c < NC; c++)
                tot = lae(tot, a[c]);
            if (tot < -1e299)
                continue;
            nxt[(size_t)k * NC] = lae(nxt[(size_t)k * NC], tot + lp0); /* blank */
            if (k == L)
                continue;
            for (int c : allowed[(size_t)k])
            {
                const double v = lse_sub(tot, a[c]); /* sum over last != c */
                if (v < -1e299)
                    continue;
                double &dst = nxt[(size_t)(k + 1) * NC + c];
                dst = lae(dst, v + std::log((double)probs[c] + 1e-12));
            }
        }
        alpha.swap(nxt);
    }
    double tot = -1e300;
    for (int c = 0; c < NC; c++)
        tot = lae(tot, alpha[(size_t)L * NC + c]);
    return tot;
}

/* raw CTC greedy reading of the logits (class ids, no tail trim): the
 * competitor the expected string must not be less likely than. */
std::vector<int> greedy_classes(const Engine &eng, const std::vector<float> &lg, int T, int NC)
{
    std::vector<float> probs;
    std::vector<int> out;
    int prev = 0;
    for (int t = 0; t < T; t++)
    {
        softmax_row(lg.data() + (size_t)t * NC, NC, probs, eng.config().rec_probs);
        int best = 0;
        float bp = probs[0];
        for (int c = 1; c < NC; c++)
            if (probs[c] > bp)
                bp = probs[c], best = c;
        if (best != 0 && best != prev)
            out.push_back(best);
        prev = best;
    }
    return out;
}

/* per-position allowed classes (charset index + 1) for a fixed-length pattern */
std::vector<std::vector<int>> pattern_allowed(const Pattern &pat, int NC)
{
    std::vector<std::vector<int>> allowed;
    for (const PatternElem &el : pat.elems)
    {
        allowed.emplace_back();
        for (size_t ci = 0; ci < pat.charset.size(); ci++)
            if (el.mask.test(ci) && (int)ci + 1 < NC)
                allowed.back().push_back((int)ci + 1);
    }
    return allowed;
}

void set_str(char *dst, size_t cap, const std::string &s)
{
    size_t n = s.size() < cap - 1 ? s.size() : cap - 1;
    std::memcpy(dst, s.data(), n);
    dst[n] = '\0';
}
} // namespace

bool verify(const Engine &eng, const cv::Mat &bgr, const Pattern &pat, const VerifyOptions &opt,
            ShmVerifyResult &out, std::string *err)
{
    std::memset(&out, 0, sizeof(out));
    set_str(out.expected, sizeof(out.expected), pat.source);

    std::vector<Line> lines;
    std::vector<std::vector<float>> lg_all;
    std::vector<std::array<int, 2>> dims_all;
    if (!eng.read(bgr, lines, err, &lg_all, &dims_all))
        return false;

    /* Evidence is always measured AGAINST THE EXPECTED PATTERN, on the line that
     * supports it best. The previous code selected one line by raw confidence
     * before comparing, so on a multi-line marking a FAIL reported an unrelated
     * line's text and score, and the constrained decode could run on the wrong
     * strip. Per line, support = max(own confidence when its text already
     * satisfies the pattern, constrained similarity of the pattern to its
     * logits); a line that neither matches nor can be forced to the pattern
     * contributes nothing. */
    const bool use_c = opt.constrained && pat.fixed_length() && !pat.elems.empty();
    const float margin_delta = eng.config().rec_verify_margin; /* 0 = legacy */
    int best = -1;
    float best_ev = -1.0f, best_c = 0.0f;
    bool best_um = false, best_hc = false;
    double best_mg = 0.0;

    /* fast path: a line that already satisfies the pattern confidently decides
     * the verdict, so no constrained decode is needed at all */
    for (size_t i = 0; i < lines.size(); i++)
        if (pattern_match(pat, lines[i].text) && lines[i].conf >= opt.pass_thresh)
        {
            best = (int) i;
            best_ev = lines[i].conf;
            best_um = true;
            break;
        }

    for (int i = best >= 0 ? best + 1 : 0; i < (int) lines.size(); i++)
    {
        const bool um = pattern_match(pat, lines[(size_t) i].text);
        float cs = 0.0f;
        bool hc = false;
        double mg = 0.0;
        if (use_c)
        {
            std::string ct;
            float mp = 0.0f;
            if (constrained_decode(eng, lg_all[(size_t) i], dims_all[(size_t) i][0],
                                   dims_all[(size_t) i][1], pat, eng.config().charset,
                                   opt.beam_width, ct, mp) &&
                !ct.empty())
            {
                cs = mp;
                hc = true;
                if (margin_delta > 0.0f)
                {
                    const int T = dims_all[(size_t) i][0];
                    const int NC = dims_all[(size_t) i][1];
                    const double lp_exp = ctc_forward_logprob(
                        eng, lg_all[(size_t) i], T, NC, pattern_allowed(pat, NC));
                    std::vector<std::vector<int>> g_allowed;
                    for (int c : greedy_classes(eng, lg_all[(size_t) i], T, NC))
                        g_allowed.push_back(std::vector<int>(1, c));
                    const double lp_g = ctc_forward_logprob(eng, lg_all[(size_t) i], T, NC, g_allowed);
                    mg = lp_exp - lp_g;
                }
            }
        }
        const float ev = std::max(um ? lines[(size_t) i].conf : 0.0f, cs);
        if (ev > best_ev)
        {
            best_ev = ev;
            best = i;
            best_c = cs;
            best_um = um;
            best_hc = hc;
            best_mg = mg;
        }
    }

    if (best < 0)
    {
        out.state = SHM_VERIFY_REJECT; /* nothing readable */
        out.score = 0.0f;
        out.length = 0;
        out.mismatch_count = 0;
        out.first_mismatch = -1;
        return true;
    }

    const std::string u_text = lines[(size_t) best].text;
    const float evidence = best_ev;
    set_str(out.actual, sizeof(out.actual), u_text);
    out.length = (int32_t) (pat.fixed_length() ? pat.elems.size() : u_text.size());
    out.score = evidence * 100.0f;

    /* Three distinct outcomes, kept apart on purpose:
     *   REJECT - nothing legible enough to judge, OR the characters read as the
     *            expected code but confidence is below pass_thresh (poor print)
     *   FAIL   - something is legible and it is a DIFFERENT code
     *   PASS   - legible AND supported as the expected code
     * read_conf is the best raw recognition confidence of any line: it decides
     * legibility only, never matching. */
    float read_conf = 0.0f;
    for (const Line &ln : lines)
        read_conf = std::max(read_conf, ln.conf);
    /* rec_verify_margin: the constrained evidence only certifies the expected
     * text if it is at least as CTC-plausible as the strip's own free reading;
     * a near-miss expected string loses to what the image actually says and
     * lands in FAIL (legible, different code). The um path needs no gate: its
     * free reading IS the expected text (margin 0 by construction). */
    const bool margin_ok = margin_delta <= 0.0f || best_mg >= -(double)margin_delta;
    const bool supported = (best_um && evidence >= opt.pass_thresh) ||
                           (best_hc && best_c >= opt.pass_thresh && margin_ok);

    if (read_conf < opt.reject_thresh)
        out.state = SHM_VERIFY_REJECT; /* nothing legible enough to judge */
    else if (supported)
        out.state = SHM_VERIFY_PASS;
    else if (best_um)
        out.state = SHM_VERIFY_REJECT; /* right characters, too faint to certify */
    else
        out.state = SHM_VERIFY_FAIL; /* legible, different code */

    if (pat.fixed_length())
    {
        int cnt = 0, fst = -1;
        pattern_diff(pat, u_text, &cnt, &fst);
        if (out.state == SHM_VERIFY_PASS)
            cnt = 0, fst = -1; /* PASS means consistent under policy */
        out.mismatch_count = cnt;
        out.first_mismatch = fst;
    }
    else
    {
        out.mismatch_count = best_um ? 0 : 1;
        out.first_mismatch = best_um ? -1 : 0;
    }
    return true;
}

/* ---- B13 embedding store ---- */
namespace
{
std::mutex g_embed_mu;
std::map<std::string, std::vector<float>> g_embed_store; /* TEXT -> normalized vector */

std::string upcase(const std::string &s)
{
    std::string r = s;
    for (char &c : r)
        c = (char) std::toupper((unsigned char) c);
    return r;
}

size_t edit_dist(const std::string &a, const std::string &b)
{
    std::vector<size_t> prev(b.size() + 1), cur(b.size() + 1);
    for (size_t j = 0; j <= b.size(); j++)
        prev[j] = j;
    for (size_t i = 1; i <= a.size(); i++)
    {
        cur[0] = i;
        for (size_t j = 1; j <= b.size(); j++)
            cur[j] = std::min({prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] != b[j - 1])});
        prev = cur;
    }
    return prev[b.size()];
}

/* embed the detected line whose decoded text is closest to `text` */
bool embed_best_line(const Engine &eng, const cv::Mat &bgr, const std::string &text,
                     std::vector<float> &vec, float &line_conf, std::string *err)
{
    std::vector<Line> lines;
    if (!eng.read(bgr, lines, err))
        return false;
    if (lines.empty())
    {
        if (err)
            *err = "embed: no text line found";
        return false;
    }
    const Line *best = nullptr;
    size_t best_d = (size_t) -1;
    for (const Line &ln : lines)
    {
        const size_t d = edit_dist(upcase(text), upcase(ln.text));
        if (d < best_d)
            best_d = d, best = &ln;
    }
    if (!eng.embed(bgr, best->quad, vec, err))
        return false;
    line_conf = best->conf;
    return true;
}
} // namespace

bool embed_enroll(const Engine &eng, const cv::Mat &bgr, const std::string &text, std::string *err)
{
    if (text.empty())
    {
        if (err)
            *err = "embed: empty text";
        return false;
    }
    std::vector<float> vec;
    float conf = 0.0f;
    if (!embed_best_line(eng, bgr, text, vec, conf, err))
        return false;
    std::lock_guard<std::mutex> lock(g_embed_mu);
    g_embed_store[upcase(text)] = std::move(vec);
    return true;
}

bool embed_verify(const Engine &eng, const cv::Mat &bgr, const std::string &text, float pass_thresh,
                  float reject_thresh, ShmVerifyResult &out, std::string *err)
{
    std::memset(&out, 0, sizeof(out));
    set_str(out.expected, sizeof(out.expected), text);
    std::vector<float> ref;
    {
        std::lock_guard<std::mutex> lock(g_embed_mu);
        auto it = g_embed_store.find(upcase(text));
        if (it == g_embed_store.end())
        {
            if (err)
                *err = "embed: text not enrolled";
            return false;
        }
        ref = it->second;
    }
    std::vector<float> vec;
    float conf = 0.0f;
    if (!embed_best_line(eng, bgr, text, vec, conf, err))
    {
        if (err && err->find("no text line") != std::string::npos)
        {
            err->clear();
            out.state = SHM_VERIFY_REJECT; /* nothing to compare -> reject */
            return true;
        }
        return false;
    }
    double dot = 0.0;
    for (size_t i = 0; i < vec.size() && i < ref.size(); i++)
        dot += (double) vec[i] * ref[i];
    const float sim = (float) std::max(0.0, std::min(1.0, dot));
    out.score = sim * 100.0f;
    out.length = (int32_t) text.size();
    set_str(out.actual, sizeof(out.actual), std::to_string(sim).substr(0, 6));
    if (sim >= pass_thresh)
        out.state = SHM_VERIFY_PASS;
    else if (sim < reject_thresh)
        out.state = SHM_VERIFY_REJECT;
    else
        out.state = SHM_VERIFY_FAIL;
    out.mismatch_count = out.state == SHM_VERIFY_PASS ? 0 : 1;
    out.first_mismatch = out.state == SHM_VERIFY_PASS ? -1 : 0;
    return true;
}

bool embed_save(const std::string &path, std::string *err)
{
    std::lock_guard<std::mutex> lock(g_embed_mu);
    std::FILE *f = std::fopen(path.c_str(), "wb");
    if (!f)
    {
        if (err)
            *err = "embed_save: cannot open " + path;
        return false;
    }
    const char magic[8] = {'S', 'H', 'M', 'O', 'C', 'V', '1', '\0'};
    std::fwrite(magic, 1, 8, f);
    int32_t count = (int32_t) g_embed_store.size();
    std::fwrite(&count, 4, 1, f);
    for (const auto &kv : g_embed_store)
    {
        int32_t tl = (int32_t) kv.first.size();
        std::fwrite(&tl, 4, 1, f);
        std::fwrite(kv.first.data(), 1, (size_t) tl, f);
        int32_t dim = (int32_t) kv.second.size();
        std::fwrite(&dim, 4, 1, f);
        std::fwrite(kv.second.data(), 4, (size_t) dim, f);
    }
    std::fclose(f);
    return true;
}

bool embed_load(const std::string &path, std::string *err)
{
    std::FILE *f = std::fopen(path.c_str(), "rb");
    if (!f)
    {
        if (err)
            *err = "embed_load: cannot open " + path;
        return false;
    }
    char magic[8];
    int32_t count = 0;
    bool bad = std::fread(magic, 1, 8, f) != 8 || std::memcmp(magic, "SHMOCV1\0", 8) != 0 ||
               std::fread(&count, 4, 1, f) != 1 || count < 0 || count > 100000;
    std::map<std::string, std::vector<float>> store;
    for (int32_t i = 0; i < count && !bad; i++)
    {
        int32_t tl = 0;
        std::string text;
        std::vector<float> vec;
        int32_t dim = 0;
        bad |= std::fread(&tl, 4, 1, f) != 1 || tl <= 0 || tl > 4096;
        if (bad)
            break;
        text.resize((size_t) tl);
        bad |= std::fread(&text[0], 1, (size_t) tl, f) != (size_t) tl;
        bad |= std::fread(&dim, 4, 1, f) != 1 || dim <= 0 || dim > 4096;
        if (bad)
            break;
        vec.resize((size_t) dim);
        bad |= std::fread(vec.data(), 4, (size_t) dim, f) != (size_t) dim;
        store[upcase(text)] = std::move(vec);
    }
    std::fclose(f);
    if (bad)
    {
        if (err)
            *err = "embed_load: corrupt file";
        return false;
    }
    std::lock_guard<std::mutex> lock(g_embed_mu);
    for (auto &kv : store)
        g_embed_store[kv.first] = std::move(kv.second);
    return true;
}
} // namespace shm_ocr
