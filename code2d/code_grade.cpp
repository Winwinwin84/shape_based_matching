/*
 * code2d/code_grade.cpp — Track A phases A16–A21: grading engine implementation.
 * See code_grade.h for the design and the process-control disclaimer that must
 * accompany every user-facing use of these numbers.
 *
 * All functions here are exception-safe by construction (no allocation beyond
 * std::vector/std::string growth); the public wrapper (code_grade_api.cpp)
 * adds the catch-all boundary.
 */
#include "code_grade.h"
#include "code_grade_tables.h"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace shm_code2d_grade
{

namespace
{

float clampf(float v, float lo, float hi) { return v < lo ? lo : (v > hi ? hi : v); }

void set_letter(char *dst, int32_t grade)
{
    std::snprintf(dst, 4, "%s", grade_letter(grade));
}

/* Bilinear sample of a CV_8U image at sub-pixel (x, y), clamped at borders. */
float bilinear(const cv::Mat &g, float x, float y)
{
    const int w = g.cols, h = g.rows;
    const float fx = x - std::floor(x), fy = y - std::floor(y);
    const int x0 = std::max(0, std::min((int)std::floor(x), w - 1));
    const int y0 = std::max(0, std::min((int)std::floor(y), h - 1));
    const int x1 = std::min(x0 + 1, w - 1), y1 = std::min(y0 + 1, h - 1);
    const float v00 = g.at<uint8_t>(y0, x0), v10 = g.at<uint8_t>(y0, x1);
    const float v01 = g.at<uint8_t>(y1, x0), v11 = g.at<uint8_t>(y1, x1);
    return (v00 * (1.0f - fx) + v10 * fx) * (1.0f - fy) +
           (v01 * (1.0f - fx) + v11 * fx) * fy;
}

int ecl_index(const std::string &ec)
{
    if (ec.empty())
        return -1;
    switch (ec[0])
    {
    case 'L': return 0;
    case 'M': return 1;
    case 'Q': return 2;
    case 'H': return 3;
    default: return -1;
    }
}

} // namespace

uint8_t decoded_at(const std::vector<uint8_t> &modules, int n, int rot, int mirror, int r,
                   int c)
{
    if (mirror)
        c = n - 1 - c;
    switch (rot)
    {
    case 1: return modules[(size_t)(n - 1 - c) * n + r];
    case 2: return modules[(size_t)(n - 1 - r) * n + (n - 1 - c)];
    case 3: return modules[(size_t)c * n + (n - 1 - r)];
    default: return modules[(size_t)r * n + c];
    }
}

/* ---------------- A16: module grid sampling ---------------- */

bool sample_grid(const cv::Mat &gray, const shm_code2d::DecodeResult &dec, GridSample *out)
{
    if (!out)
        return false;
    *out = GridSample();
    const int n = dec.modules_x;
    if (gray.empty() || gray.type() != CV_8UC1)
        return false;
    /* v1 grades square symbols only (QR / MicroQR / square DataMatrix); rMQR
     * and non-square grids are reported as not-samplable. */
    if (n < 5 || dec.modules_y != n || dec.modules.size() != (size_t)n * n)
        return false;

    cv::Point2f src[4];
    for (int k = 0; k < 4; ++k)
    {
        if (!std::isfinite(dec.quad[k].x) || !std::isfinite(dec.quad[k].y))
            return false;
        src[k] = cv::Point2f((float)dec.quad[k].x, (float)dec.quad[k].y);
    }
    double area = 0.0; /* shoelace */
    for (int k = 0; k < 4; ++k)
    {
        const double ux = src[k].x, uy = src[k].y;
        const double vx = src[(k + 1) % 4].x, vy = src[(k + 1) % 4].y;
        area += ux * vy - vx * uy;
    }
    if (std::fabs(area) * 0.5 < 16.0)
        return false;

    /* Rectify the quad to an axis-aligned grid: n*s px symbol + quiet margin. */
    int s = (int)std::lround(512.0 / n);
    s = std::max(4, std::min(16, s));
    const int margin = 2 * s;
    const int W = n * s + 2 * margin;
    const cv::Point2f dst[4] = {{(float)margin, (float)margin},
                                {(float)(W - margin), (float)margin},
                                {(float)(W - margin), (float)(W - margin)},
                                {(float)margin, (float)(W - margin)}};
    cv::Mat grid;
    cv::warpPerspective(gray, grid, cv::getPerspectiveTransform(src, dst), cv::Size(W, W),
                        cv::INTER_LINEAR, cv::BORDER_REPLICATE);

    /* Sub-pixel module sampling: 3x3 bilinear aperture over the centre 50%. */
    std::vector<float> raw((size_t)n * n);
    out->rmin = 1e30f;
    out->rmax = -1e30f;
    const float off = 0.25f * s;
    for (int r = 0; r < n; ++r)
        for (int c = 0; c < n; ++c)
        {
            const float cx = margin + (c + 0.5f) * s, cy = margin + (r + 0.5f) * s;
            float sum = 0.0f;
            for (int dy = -1; dy <= 1; ++dy)
                for (int dx = -1; dx <= 1; ++dx)
                    sum += bilinear(grid, cx + dx * off, cy + dy * off);
            float &v = raw[(size_t)r * n + c];
            v = sum / 9.0f;
            out->rmin = std::min(out->rmin, v);
            out->rmax = std::max(out->rmax, v);
        }

    /* Background ring (quiet zone band) statistics. */
    {
        double bsum = 0.0, bsum2 = 0.0;
        int bcnt = 0;
        for (int y = 1; y < W - 1; y += 3)
            for (int x = 1; x < W - 1; x += 3)
            {
                if (x >= margin && x < W - margin && y >= margin && y < W - margin)
                    continue;
                const double v = bilinear(grid, (float)x, (float)y);
                bsum += v;
                bsum2 += v * v;
                ++bcnt;
            }
        if (bcnt > 0)
        {
            out->bg_mean = (float)(bsum / bcnt);
            const double var = bsum2 / bcnt - (bsum / bcnt) * (bsum / bcnt);
            out->bg_std = (float)std::sqrt(var > 0 ? var : 0.0);
            out->bg_samples = bcnt;
        }
    }

    /* Choose the dihedral transform (4 rotations x optional mirror) between
     * the decoded module matrix and the sampled grid that minimises module
     * mismatches; the decoder quad does not pin the matrix orientation. */
    int best_rot = 0, best_mir = 0, best_mm = INT32_MAX;
    for (int rot = 0; rot < 4; ++rot)
        for (int mir = 0; mir < 2; ++mir)
        {
            double sd = 0.0, sl = 0.0;
            int nd = 0, nl = 0;
            for (size_t i = 0; i < raw.size(); ++i)
            {
                const int r = (int)(i / n), c = (int)(i % n);
                if (decoded_at(dec.modules, n, rot, mir, r, c))
                {
                    sd += raw[i];
                    ++nd;
                }
                else
                {
                    sl += raw[i];
                    ++nl;
                }
            }
            if (!nd || !nl)
                continue;
            const float thr = (float)((sd / nd + sl / nl) * 0.5);
            int mm = 0;
            for (size_t i = 0; i < raw.size(); ++i)
            {
                const int r = (int)(i / n), c = (int)(i % n);
                const bool sampled_dark = raw[i] < thr;
                const bool decoded_dark =
                    decoded_at(dec.modules, n, rot, mir, r, c) != 0;
                if (sampled_dark != decoded_dark)
                    ++mm;
            }
            if (mm < best_mm)
            {
                best_mm = mm;
                best_rot = rot;
                best_mir = mir;
            }
        }
    if (best_mm == INT32_MAX)
        return false;

    out->reflectance = std::move(raw);
    out->grid = grid;
    out->s_px = s;
    out->margin_px = margin;
    out->rotation = 90 * best_rot;
    out->mirror = best_mir;
    out->mismatches = best_mm;
    return true;
}

/* ---------------- A17 / A18 / A20: metrics ---------------- */

void compute_metrics(const cv::Mat &gray, const shm_code2d::DecodeResult &dec,
                     const GridSample &sample, const GradeOptions &opt, GradeResult *res)
{
    (void)gray; /* metrics work on the rectified grid carried by `sample` */
    const int n = dec.modules_x;
    res->standard = opt.standard;
    res->modules_x = dec.modules_x;
    res->modules_y = dec.modules_y;
    res->format = dec.format;
    std::snprintf(res->version, sizeof(res->version), "%s", dec.version.c_str());
    std::snprintf(res->ec_level, sizeof(res->ec_level), "%s", dec.ec_level.c_str());
    res->param_value[PARAM_DEC] = 1.0f;
    res->reflectance_min = sample.rmin;
    res->reflectance_max = sample.rmax;
    res->module_mismatches = sample.mismatches;

    /* Class means from the decoded matrix (ground truth for light/dark). */
    double sd = 0.0, sl = 0.0;
    int nd = 0, nl = 0;
    for (int r = 0; r < n; ++r)
        for (int c = 0; c < n; ++c)
        {
            const float v = sample.reflectance[(size_t)r * n + c];
            if (decoded_at(dec.modules, n, sample.rotation / 90, sample.mirror, r, c))
            {
                sd += v;
                ++nd;
            }
            else
            {
                sl += v;
                ++nl;
            }
        }
    if (!nd || !nl)
    {
        res->note = "degenerate module classification: only DEC measured";
        assign_grades(res);
        return;
    }
    const float Rd = (float)(sd / nd), Rl = (float)(sl / nl);
    const float thr = 0.5f * (Rd + Rl);
    const float sc = clampf((Rl - Rd) / 255.0f, 0.0f, 1.0f);
    const float denom = std::max(sc * 255.0f, 1.0f);

    /* A17 SC */
    res->param_value[PARAM_SC] = sc;

    /* A17 MOD: smallest light-dark difference over adjacent opposite-polarity
     * module pairs, normalised by the symbol contrast. */
    {
        float mod_min = 1e30f;
        bool have_pair = false;
        for (int r = 0; r < n; ++r)
            for (int c = 0; c < n; ++c)
            {
                const uint8_t d =
                    decoded_at(dec.modules, n, sample.rotation / 90, sample.mirror, r, c);
                const float v = sample.reflectance[(size_t)r * n + c];
                if (c + 1 < n)
                {
                    const uint8_t d2 =
                        decoded_at(dec.modules, n, sample.rotation / 90, sample.mirror, r, c + 1);
                    if (d2 != d)
                    {
                        mod_min = std::min(mod_min,
                                           std::fabs(sample.reflectance[(size_t)r * n + c + 1] - v));
                        have_pair = true;
                    }
                }
                if (r + 1 < n)
                {
                    const uint8_t d2 =
                        decoded_at(dec.modules, n, sample.rotation / 90, sample.mirror, r + 1, c);
                    if (d2 != d)
                    {
                        mod_min = std::min(mod_min,
                                           std::fabs(sample.reflectance[(size_t)(r + 1) * n + c] - v));
                        have_pair = true;
                    }
                }
            }
        res->param_value[PARAM_MOD] = have_pair ? clampf(mod_min / denom, 0.0f, 1.0f) : -1.0f;
    }

    /* A17 FPD + A20 DMG + A20 NUI in one pass over the modules.
     * e_i = class mean of the module's decoded polarity; deviation from it is
     * the per-module damage signal.  NUI uses the signed deviation averaged
     * per quadrant (illumination tilt shows up as quadrant offsets). */
    int dmg_count = 0;
    {
        float maxdev = 0.0f;
        double qsum[4] = {0, 0, 0, 0};
        int qcnt[4] = {0, 0, 0, 0};
        for (int r = 0; r < n; ++r)
            for (int c = 0; c < n; ++c)
            {
                const uint8_t d =
                    decoded_at(dec.modules, n, sample.rotation / 90, sample.mirror, r, c);
                const float v = sample.reflectance[(size_t)r * n + c];
                const float dev = std::fabs(v - (d ? Rd : Rl));
                maxdev = std::max(maxdev, dev);
                if (dev > 0.5f * denom)
                    ++dmg_count;
                const int q = (r >= n / 2 ? 2 : 0) + (c >= n / 2 ? 1 : 0);
                qsum[q] += v - (d ? Rd : Rl);
                ++qcnt[q];
            }
        res->param_value[PARAM_FPD] = clampf(1.0f - maxdev / denom, 0.0f, 1.0f);
        res->param_value[PARAM_DMG] = (float)dmg_count / (float)(n * n);
        float qmin = 1e30f, qmax = -1e30f;
        for (int q = 0; q < 4; ++q)
            if (qcnt[q])
            {
                const float m = (float)(qsum[q] / qcnt[q]);
                qmin = std::min(qmin, m);
                qmax = std::max(qmax, m);
            }
        res->param_value[PARAM_NUI] =
            (qmax > qmin && qmax < 1e29f) ? clampf((qmax - qmin) / denom, 0.0f, 1.0f) : 0.0f;
    }

    /* A20 PG (print growth): measured edge position at every internal
     * light/dark boundary vs the ideal module boundary, worst deviation in
     * module units. */
    {
        float pg = -1.0f;
        if (!sample.grid.empty())
        {
            const int s = sample.s_px, mg = sample.margin_px;
            const int rot = sample.rotation / 90, mir = sample.mirror;
            float worst = 0.0f;
            bool found = false;
            /* Vertical boundaries: horizontal profile through row r. */
            for (int r = 0; r < n; ++r)
                for (int c = 0; c + 1 < n; ++c)
                {
                    if (decoded_at(dec.modules, n, rot, mir, r, c) ==
                        decoded_at(dec.modules, n, rot, mir, r, c + 1))
                        continue;
                    const float y = mg + (r + 0.5f) * s;
                    const float ideal = mg + (c + 1) * (float)s;
                    const float lo = ideal - 0.4f * s;
                    float prev = bilinear(sample.grid, lo, y);
                    for (int k = 1; k <= 8; ++k)
                    {
                        const float x = lo + 0.1f * s * k;
                        const float v = bilinear(sample.grid, x, y);
                        if ((prev > thr) != (v > thr))
                        {
                            const float t = (thr - prev) / (v - prev + 1e-6f);
                            const float xc = (x - 0.1f * s) + t * 0.1f * s;
                            worst = std::max(worst, std::fabs(xc - ideal));
                            found = true;
                            break;
                        }
                        prev = v;
                    }
                }
            /* Horizontal boundaries: vertical profile through column c. */
            for (int c = 0; c < n; ++c)
                for (int r = 0; r + 1 < n; ++r)
                {
                    if (decoded_at(dec.modules, n, rot, mir, r, c) ==
                        decoded_at(dec.modules, n, rot, mir, r + 1, c))
                        continue;
                    const float x = mg + (c + 0.5f) * s;
                    const float ideal = mg + (r + 1) * (float)s;
                    const float lo = ideal - 0.4f * s;
                    float prev = bilinear(sample.grid, x, lo);
                    for (int k = 1; k <= 8; ++k)
                    {
                        const float y = lo + 0.1f * s * k;
                        const float v = bilinear(sample.grid, x, y);
                        if ((prev > thr) != (v > thr))
                        {
                            const float t = (thr - prev) / (v - prev + 1e-6f);
                            const float yc = (y - 0.1f * s) + t * 0.1f * s;
                            worst = std::max(worst, std::fabs(yc - ideal));
                            found = true;
                            break;
                        }
                        prev = v;
                    }
                }
            if (found)
                pg = worst / (float)s;
        }
        res->param_value[PARAM_PG] = pg;
    }

    /* A20 DIS: discolouration needs colour channels; grayscale input cannot
     * measure it (reported as not measured, grade "--"). */
    res->param_value[PARAM_DIS] = -1.0f;

    /* A18: UDC estimate + error margin from the RS capacity tables.
     * zxing's symbol() carries the DETECTED (binarised) matrix, not the
     * ECC-corrected one, so corrected-codeword counts are not observable.
     * The estimate instead counts optically anomalous modules (the DMG
     * signal: sampled reflectance far from the class mean) and converts
     * 8 modules -> 1 codeword. Documented estimate, not a certified UDC. */
    {
        int total_cw = -1, ec = -1;
        if (dec.format == shm_code2d::CODE_FMT_QR || dec.format == shm_code2d::CODE_FMT_MICRO_QR)
        {
            const int v = std::atoi(dec.version.c_str());
            const int e = ecl_index(dec.ec_level);
            if (v >= 1 && v <= 40 && e >= 0 && dec.format == shm_code2d::CODE_FMT_QR)
            {
                total_cw = kQrEc[v - 1][e].total_codewords;
                ec = kQrEc[v - 1][e].ec_codewords;
            }
        }
        else if (dec.format == shm_code2d::CODE_FMT_DATAMATRIX)
        {
            for (const DmEc &row : kDmEc)
                if (row.size == n)
                {
                    total_cw = row.data_codewords + row.ec_codewords;
                    ec = row.ec_codewords;
                    break;
                }
        }
        if (total_cw > 0 && ec > 0)
        {
            const int est = (dmg_count + 7) / 8; /* 8 modules per codeword */
            res->param_value[PARAM_UDC] = std::min(1.0f, (float)est / (float)total_cw);
            const int t = ec / 2;
            res->rs_capacity = t;
            res->error_margin =
                t > 0 ? clampf((float)(t - est) / (float)t, 0.0f, 1.0f) : (est == 0 ? 1.0f : 0.0f);
        }
        else
        {
            res->param_value[PARAM_UDC] = -1.0f;
        }
    }

    if (res->note.empty())
        res->note = "DIS (discolouration) not measured: grayscale input";

    assign_grades(res);
}

/* ---------------- A19: threshold tables + aggregation ---------------- */

namespace
{

struct Thresh
{
    float g4, g3, g2, g1;
    bool higher_better;
};

/* Published grade thresholds, ISO/IEC 15415:2011 (print) and ISO/IEC 29158
 * (DPM).  DEC and DIS are special-cased in grade_one(); the UDC row encodes
 * the documented estimate bands from code_grade.h (UDC is an estimate here —
 * the decoder does not expose corrected-codeword counts). */
const Thresh k15415[PARAM_COUNT] = {
    /* SC  */ {0.5f, 0.3f, 0.2f, 0.1f, true},
    /* MOD */ {0.45f, 0.3f, 0.2f, 0.15f, true},
    /* FPD */ {0.9f, 0.8f, 0.7f, 0.6f, true},
    /* DEC */ {1, 1, 1, 1, true},
    /* PG  */ {0.25f, 0.375f, 0.5f, 0.625f, false},
    /* UDC */ {0.0f, 0.1f, 0.2f, 0.3f, false},
    /* NUI */ {0.1f, 0.2f, 0.3f, 0.4f, false},
    /* DIS */ {0, 0, 0, 0, true},
    /* DMG */ {0.05f, 0.1f, 0.15f, 0.2f, false},
};
const Thresh k29158[PARAM_COUNT] = {
    /* SC  */ {0.3f, 0.2f, 0.1f, 0.05f, true},
    /* MOD */ {0.4f, 0.3f, 0.2f, 0.1f, true},
    /* FPD */ {0.9f, 0.7f, 0.5f, 0.3f, true},
    /* DEC */ {1, 1, 1, 1, true},
    /* PG  */ {0.33f, 0.5f, 0.66f, 1.0f, false},
    /* UDC */ {0.0f, 0.1f, 0.2f, 0.3f, false},
    /* NUI */ {0.2f, 0.3f, 0.4f, 0.5f, false},
    /* DIS */ {0, 0, 0, 0, true},
    /* DMG */ {0.15f, 0.2f, 0.25f, 0.3f, false},
};

int grade_one(int param, float v, const Thresh &t)
{
    if (v < 0.0f)
        return -1; /* not measured */
    if (param == PARAM_DEC)
        return v >= 0.5f ? 4 : 0;
    if (param == PARAM_DIS)
        return -1; /* never measurable from grayscale */
    if (t.higher_better)
        return v >= t.g4 ? 4 : v >= t.g3 ? 3 : v >= t.g2 ? 2 : v >= t.g1 ? 1 : 0;
    return v <= t.g4 ? 4 : v <= t.g3 ? 3 : v <= t.g2 ? 2 : v <= t.g1 ? 1 : 0;
}

} // namespace

const char *grade_letter(int32_t grade)
{
    switch (grade)
    {
    case 4: return "A";
    case 3: return "B";
    case 2: return "C";
    case 1: return "D";
    case 0: return "F";
    default: return "--";
    }
}

void assign_grades(GradeResult *res)
{
    const Thresh *tab = res->standard == 1 ? k29158 : k15415;
    for (int p = 0; p < PARAM_COUNT; ++p)
    {
        res->param_grade[p] = grade_one(p, res->param_value[p], tab[p]);
        set_letter(res->param_letter[p], res->param_grade[p]);
    }

    /* Error margin is a derived diagnostic (not an ISO parameter): grade the
     * remaining fraction of the RS correctable capacity. */
    int emg = -1;
    if (res->error_margin >= 0.0f)
        emg = res->error_margin >= 1.0f ? 4
            : res->error_margin >= 0.5f ? 3
            : res->error_margin >= 0.25f ? 2
            : res->error_margin > 0.0f   ? 1
                                         : 0;
    set_letter(res->error_margin_letter, emg);

    /* Overall = worst measured parameter; a failed decode is always F. */
    int overall = -1;
    for (int p = 0; p < PARAM_COUNT; ++p)
    {
        const int g = res->param_grade[p];
        if (g < 0)
            continue;
        if (overall < 0 || g < overall)
            overall = g;
    }
    if (res->param_grade[PARAM_DEC] == 0)
        overall = 0;
    res->overall = overall;
    set_letter(res->overall_letter, overall);
}

/* ---------------- one-shot entry points ---------------- */

void grade_decoded(const cv::Mat &gray, const shm_code2d::DecodeResult &dec,
                   const GradeOptions &opt, GradeResult *res)
{
    *res = GradeResult();
    res->standard = opt.standard;
    res->format = dec.format;
    res->param_value[PARAM_DEC] = 1.0f; /* grading requires an ECC-valid read */
    GridSample sample;
    if (!sample_grid(gray, dec, &sample))
    {
        res->note =
            "module grid not samplable (non-square symbol or degenerate quad): DEC only";
        assign_grades(res);
        return;
    }
    compute_metrics(gray, dec, sample, opt, res);
}

void grade_undecoded(const GradeOptions &opt, GradeResult *res)
{
    *res = GradeResult();
    res->standard = opt.standard;
    res->param_value[PARAM_DEC] = 0.0f;
    res->note = "no symbol decoded: DEC = 0 (grade F); all other parameters not measured";
    assign_grades(res);
}

} // namespace shm_code2d_grade
