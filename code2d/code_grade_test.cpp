/*
 * code2d/code_grade_test.cpp — Track A phases A16–A22: grading engine tests.
 *
 * Validation layers:
 *   1. A19 threshold tables: synthetic parameter sets -> exact grades/letters
 *      for both ISO 15415 and ISO 29158 selectors (A21).
 *   2. A16 grid reconstruction: sampled module grid vs decoded matrix on the
 *      clean synthetic set must reconstruct >= 99% of modules (0 mismatches
 *      expected), including frames rotated 90/180/270 (rotation search).
 *   3. Known-defect validation: synthetic degradations move the right
 *      parameters (low contrast -> SC, defocus -> MOD, glare -> NUI, gray
 *      smudge -> DMG/UDC/error margin) and the overall grade.
 *   4. Public API shm_code_grade: clean symbol -> A, unreadable frame -> F
 *      with DEC = 0 (not an error), argument validation, AI-flag policy,
 *      bit-identical repeatability.
 *   5. Validation matrix report (--report PATH): per-condition grade table.
 *
 * Exit code: 0 when every check passes, 1 otherwise.
 */
#include "shm_api.h"
#include "code_decode.h"
#include "code_grade.h"
#include "code_synth.h"

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace
{

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const std::string &what)
{
    if (cond)
    {
        ++g_pass;
        std::printf("  PASS %s\n", what.c_str());
    }
    else
    {
        ++g_fail;
        std::printf("  FAIL %s\n", what.c_str());
    }
}

using namespace shm_code2d_grade;

/* ---------------- 1. threshold tables (A19/A21) ---------------- */

void test_thresholds()
{
    std::printf("threshold tables (A19/A21):\n");
    {
        GradeResult r;
        r.standard = 0; /* ISO 15415 */
        r.param_value[PARAM_SC] = 0.50f;  /* >= .5  -> 4 */
        r.param_value[PARAM_MOD] = 0.29f; /* < .3   -> 2 */
        r.param_value[PARAM_FPD] = 0.75f; /* >= .7  -> 2 */
        r.param_value[PARAM_DEC] = 1.0f;  /* pass   -> 4 */
        r.param_value[PARAM_PG] = 0.25f;  /* <= .25 -> 4 */
        r.param_value[PARAM_UDC] = 0.0f;  /* 0      -> 4 */
        r.param_value[PARAM_NUI] = 0.25f; /* <= .3  -> 2 */
        r.param_value[PARAM_DIS] = -1.0f; /* nm     -> -1 */
        r.param_value[PARAM_DMG] = 0.06f; /* > .05  -> 3 */
        r.error_margin = 0.6f;            /* -> 3 */
        assign_grades(&r);
        check(r.param_grade[PARAM_SC] == 4 && r.param_grade[PARAM_MOD] == 2 &&
                  r.param_grade[PARAM_FPD] == 2 && r.param_grade[PARAM_DEC] == 4 &&
                  r.param_grade[PARAM_PG] == 4 && r.param_grade[PARAM_UDC] == 4 &&
                  r.param_grade[PARAM_NUI] == 2 && r.param_grade[PARAM_DIS] == -1 &&
                  r.param_grade[PARAM_DMG] == 3,
              "ISO 15415 boundary grades map exactly (SC/MOD/FPD/DEC/PG/UDC/NUI/DIS/DMG)");
        check(r.overall == 2 && std::strcmp(r.overall_letter, "C") == 0,
              "overall = worst measured parameter (2 = C)");
        check(std::strcmp(r.param_letter[PARAM_DIS], "--") == 0 &&
                  std::strcmp(r.param_letter[PARAM_SC], "A") == 0,
              "letters: not-measured '--', grade 4 'A'");
        check(std::strcmp(r.error_margin_letter, "B") == 0, "error margin 0.6 -> B");
    }
    {
        GradeResult r;
        r.standard = 1; /* ISO 29158 (DPM): relaxed SC/MOD/PG, same engine */
        r.param_value[PARAM_SC] = 0.25f;  /* >= .2 -> 3 (15415 would give 2) */
        r.param_value[PARAM_MOD] = 0.35f; /* >= .3 -> 3 */
        r.param_value[PARAM_FPD] = 0.60f; /* >= .5 -> 2 */
        r.param_value[PARAM_DEC] = 1.0f;
        r.param_value[PARAM_PG] = 0.9f;   /* <= 1.0 -> 1 (15415: 0) */
        r.param_value[PARAM_UDC] = 0.15f; /* <= .2 -> 2 */
        r.param_value[PARAM_NUI] = 0.25f; /* <= .3 -> 3 (15415: 2) */
        r.param_value[PARAM_DIS] = -1.0f;
        r.param_value[PARAM_DMG] = 0.18f; /* <= .2 -> 3 */
        assign_grades(&r);
        check(r.param_grade[PARAM_SC] == 3 && r.param_grade[PARAM_MOD] == 3 &&
                  r.param_grade[PARAM_FPD] == 2 && r.param_grade[PARAM_PG] == 1 &&
                  r.param_grade[PARAM_UDC] == 2 && r.param_grade[PARAM_NUI] == 3 &&
                  r.param_grade[PARAM_DMG] == 3,
              "ISO 29158 thresholds differ from 15415 on the same values");
    }
    {
        GradeResult r;
        r.standard = 0;
        r.param_value[PARAM_DEC] = 0.0f; /* failed decode forces F */
        assign_grades(&r);
        check(r.param_grade[PARAM_DEC] == 0 && r.overall == 0 &&
                  std::strcmp(r.overall_letter, "F") == 0,
              "DEC = 0 forces overall F regardless of other parameters");
    }
    /* dihedral transform sanity: D[0][0]=1 is the only set module; a clockwise
     * rotation moves it top-left -> top-right -> bottom-right -> bottom-left. */
    {
        std::vector<uint8_t> D = {1, 0, 0, 0};
        check(decoded_at(D, 2, 0, 0, 0, 0) == 1 && decoded_at(D, 2, 1, 0, 0, 1) == 1 &&
                  decoded_at(D, 2, 2, 0, 1, 1) == 1 && decoded_at(D, 2, 3, 0, 1, 0) == 1 &&
                  decoded_at(D, 2, 0, 1, 0, 1) == 1,
              "decoded_at rotations/mirror map the asymmetric matrix correctly");
    }
}

/* ---------------- helpers over synthetic frames ---------------- */

struct Graded
{
    bool decoded = false;
    bool sampled = false;
    shm_code2d::DecodeResult dec;
    GridSample sample;
    GradeResult grade;
};

Graded grade_frame(const cv::Mat &img, int standard)
{
    Graded g;
    std::vector<shm_code2d::DecodeResult> rs;
    shm_code2d::DecodeOptions d;
    d.max_symbols = 1;
    if (shm_code2d::decode_gray(img.data, img.cols, img.rows, static_cast<int32_t>(img.step), d,
                                &rs, nullptr) != SHM_OK ||
        rs.empty())
        return g;
    g.decoded = true;
    g.dec = rs[0];
    g.sampled = sample_grid(img, rs[0], &g.sample);
    GradeOptions opt;
    opt.standard = standard;
    grade_decoded(img, rs[0], opt, &g.grade);
    return g;
}

/* ---------------- 2. grid reconstruction (A16) ---------------- */

void test_grid_reconstruction()
{
    std::printf("grid reconstruction (A16):\n");
    const auto variants = shm_code2d_synth::build_variants();
    const auto &clean = shm_code2d_synth::kConditions[0];
    int total = 0, perfect = 0;
    for (size_t vi = 0; vi < variants.size(); ++vi)
    {
        const auto frame = shm_code2d_synth::render_frame(variants[vi], clean, (int)vi, 0);
        Graded g = grade_frame(frame.img, 0);
        ++total;
        if (g.sampled && g.sample.mismatches == 0)
            ++perfect;
        else
            std::printf("    variant %s: decoded=%d sampled=%d mismatches=%d\n",
                        variants[vi].name.c_str(), g.decoded ? 1 : 0, g.sampled ? 1 : 0,
                        g.sample.mismatches);
    }
    char buf[160];
    std::snprintf(buf, sizeof(buf), "clean set: %d/%d frames reconstruct the module grid exactly",
                  perfect, total);
    check(perfect * 100 >= total * 99, buf);

    /* Rotated frames exercise the matrix rotation search. */
    int rot_perfect = 0, rot_total = 0;
    for (int rot = 1; rot <= 3; ++rot)
    {
        const auto frame = shm_code2d_synth::render_frame(variants[2], clean, 2, 0);
        cv::Mat img;
        cv::rotate(frame.img, img, rot); /* ROTATE_90CW * rot */
        Graded g = grade_frame(img, 0);
        ++rot_total;
        if (g.sampled && g.sample.mismatches == 0)
            ++rot_perfect;
        else
            std::printf("    debug rot=%d: decoded=%d sampled=%d mismatches=%d\n", rot,
                        g.decoded ? 1 : 0, g.sampled ? 1 : 0, g.sample.mismatches);
    }
    std::snprintf(buf, sizeof(buf), "90/180/270-rotated frames: %d/%d exact (rotation search)",
                  rot_perfect, rot_total);
    check(rot_perfect == rot_total, buf);
}

/* ---------------- 3. known-defect validation ---------------- */

void test_known_defects()
{
    std::printf("known-defect validation (A17/A18/A20):\n");
    const auto variants = shm_code2d_synth::build_variants();
    const auto &clean = shm_code2d_synth::kConditions[0];
    const auto base = shm_code2d_synth::render_frame(variants[3], clean, 3, 0); /* QR v3-M */

    const Graded ref = grade_frame(base.img, 0);
    check(ref.decoded && ref.sampled, "clean QR v3-M decodes and samples");
    if (!ref.sampled)
        return;
    check(ref.grade.overall == 4 && std::strcmp(ref.grade.overall_letter, "A") == 0,
          "clean symbol grades overall A (4)");
    check(ref.grade.param_grade[PARAM_SC] == 4 && ref.grade.param_value[PARAM_SC] > 0.9f,
          "clean symbol SC grade 4");
    check(ref.grade.param_value[PARAM_UDC] == 0.0f && ref.grade.error_margin == 1.0f &&
              ref.grade.rs_capacity > 0,
          "clean symbol: UDC 0, error margin 1.0, RS capacity from tables");
    check(ref.grade.param_grade[PARAM_DIS] == -1, "DIS not measured from grayscale");

    /* Low contrast: compress to 30% amplitude around mid gray -> SC ~0.3. */
    {
        cv::Mat img;
        base.img.convertTo(img, CV_8U, 0.3, 128.0);
        const Graded g = grade_frame(img, 0);
        char buf[160];
        std::snprintf(buf, sizeof(buf), "low-contrast frame: SC %.3f < clean %.3f, SC grade %d < 4",
                      g.grade.param_value[PARAM_SC], ref.grade.param_value[PARAM_SC],
                      g.grade.param_grade[PARAM_SC]);
        check(g.decoded && g.sampled && g.grade.param_value[PARAM_SC] <
                                             ref.grade.param_value[PARAM_SC] &&
                  g.grade.param_grade[PARAM_SC] < 4,
              buf);
        check(g.grade.overall < ref.grade.overall, "low contrast lowers the overall grade");
    }

    /* Defocus blur lowers modulation. */
    {
        cv::Mat img;
        cv::GaussianBlur(base.img, img, cv::Size(7, 7), 2.2);
        const Graded g = grade_frame(img, 0);
        char buf[160];
        std::snprintf(buf, sizeof(buf), "blurred frame: MOD %.3f < clean %.3f",
                      g.grade.param_value[PARAM_MOD], ref.grade.param_value[PARAM_MOD]);
        check(g.decoded && g.sampled &&
                  g.grade.param_value[PARAM_MOD] < ref.grade.param_value[PARAM_MOD],
              buf);
    }

    /* Glare raises non-uniform illumination. */
    {
        const auto glare = shm_code2d_synth::render_frame(variants[3],
                                                          shm_code2d_synth::kA10Conditions[2], 3, 2);
        const Graded g = grade_frame(glare.img, 0);
        char buf[160];
        std::snprintf(buf, sizeof(buf), "glare frame: NUI %.3f > clean %.3f",
                      g.grade.param_value[PARAM_NUI], ref.grade.param_value[PARAM_NUI]);
        check(g.decoded && g.sampled && g.grade.param_value[PARAM_NUI] >
                                             ref.grade.param_value[PARAM_NUI],
              buf);
    }

    /* Physical damage: mid-gray smudge over ~4% of the symbol centre (clear
     * of the finder patterns so the decoder still locates the symbol). ECC
     * still corrects it (DEC ok); modules under the smudge deviate far from
     * their class means -> DMG up, UDC estimate > 0, margin < 1.
     * NOTE (documented limitation): damage that binarises cleanly (solid
     * black ink) is absorbed into zxing's detected matrix and is invisible
     * at module level — UDC here is an optical estimate, not the ISO
     * corrected-codeword count (which needs decoder instrumentation). */
    {
        cv::Mat img = base.img.clone();
        const cv::Point2f tl((float)base.quad.x[0], (float)base.quad.y[0]);
        const cv::Point2f tr((float)base.quad.x[1], (float)base.quad.y[1]);
        const cv::Point2f br((float)base.quad.x[2], (float)base.quad.y[2]);
        const cv::Point2f bl((float)base.quad.x[3], (float)base.quad.y[3]);
        auto bil = [&](float u, float v) {
            return tl * (1 - u) * (1 - v) + tr * u * (1 - v) + br * u * v + bl * (1 - u) * v;
        };
        const cv::Point2f p0 = bil(0.36f, 0.36f), p1 = bil(0.56f, 0.36f);
        const cv::Point2f p2 = bil(0.56f, 0.56f), p3 = bil(0.36f, 0.56f);
        const cv::Point pts[4] = {cv::Point((int)p0.x, (int)p0.y), cv::Point((int)p1.x, (int)p1.y),
                                  cv::Point((int)p2.x, (int)p2.y), cv::Point((int)p3.x, (int)p3.y)};
        const cv::Point *pp = pts;
        int npts = 4;
        cv::fillPoly(img, &pp, &npts, 1, cv::Scalar(110));
        const Graded g = grade_frame(img, 0);
        char buf[200];
        std::snprintf(buf, sizeof(buf),
                      "gray smudge: still decoded, DMG %.4f > clean %.4f, UDC %.3f > 0, margin %.2f < 1",
                      g.grade.param_value[PARAM_DMG], ref.grade.param_value[PARAM_DMG],
                      g.grade.param_value[PARAM_UDC], g.grade.error_margin);
        check(g.decoded && g.sampled &&
                  g.grade.param_value[PARAM_DMG] > ref.grade.param_value[PARAM_DMG] &&
                  g.grade.param_value[PARAM_UDC] > 0.0f && g.grade.error_margin < 1.0f,
              buf);
        check(g.grade.param_grade[PARAM_UDC] < 4, "gray smudge lowers the UDC grade");
    }
}

/* ---------------- 4. public API ---------------- */

void test_public_api()
{
    std::printf("public API shm_code_grade (A22):\n");
    ShmHandle h = shm_create();
    if (!h)
    {
        check(false, "shm_create");
        return;
    }
    const auto variants = shm_code2d_synth::build_variants();
    const auto clean = shm_code2d_synth::render_frame(variants[0], shm_code2d_synth::kConditions[0],
                                                      0, 0);

    ShmCodeGrade g{};
    int rc = shm_code_grade(h, clean.img.data, clean.img.cols, clean.img.rows,
                            static_cast<int32_t>(clean.img.step), 0, 0, 0, 0, 0,
                            SHM_GRADE_STANDARD_15415, &g);
    char buf[160];
    std::snprintf(buf, sizeof(buf), "clean QR: SHM_OK, overall %d (%s), format %d, grid %dx%d",
                  g.overall, g.overall_letter, g.format, g.modules_x, g.modules_y);
    check(rc == SHM_OK && g.overall == 4 && std::strcmp(g.overall_letter, "A") == 0 &&
              g.format == SHM_CODE_FORMAT_QR && g.modules_x == 21 && g.modules_y == 21,
              buf);
    check(std::strcmp(g.version, "1") == 0 && std::strcmp(g.ec_level, "L") == 0,
          "version/ec_level carried (QR v1-L)");

    /* DPM selector on the same frame. */
    ShmCodeGrade gd{};
    rc = shm_code_grade(h, clean.img.data, clean.img.cols, clean.img.rows,
                        static_cast<int32_t>(clean.img.step), 0, 0, 0, 0, 0,
                        SHM_GRADE_STANDARD_29158, &gd);
    check(rc == SHM_OK && gd.standard == 1 && gd.overall == 4,
          "ISO 29158 selector works on the same frame (A21)");

    /* Unreadable frame: not an error, DEC = 0, overall F. */
    cv::Mat noise(160, 160, CV_8UC1);
    for (int y = 0; y < 160; ++y)
        for (int x = 0; x < 160; ++x)
            noise.at<uint8_t>(y, x) = static_cast<uint8_t>((x * 37 + y * 91) & 0xFF);
    ShmCodeGrade gn{};
    rc = shm_code_grade(h, noise.data, noise.cols, noise.rows, static_cast<int32_t>(noise.step),
                        0, 0, 0, 0, 0, SHM_GRADE_STANDARD_15415, &gn);
    check(rc == SHM_OK && gn.param_grade[SHM_GRADE_PARAM_DEC] == 0 && gn.overall == 0 &&
              std::strcmp(gn.overall_letter, "F") == 0,
          "unreadable frame: SHM_OK with DEC grade 0 / overall F (not an error)");

    /* Repeatability: identical struct bytes. */
    ShmCodeGrade g1{}, g2{};
    shm_code_grade(h, clean.img.data, clean.img.cols, clean.img.rows,
                   static_cast<int32_t>(clean.img.step), 0, 0, 0, 0, 0, 0, &g1);
    shm_code_grade(h, clean.img.data, clean.img.cols, clean.img.rows,
                   static_cast<int32_t>(clean.img.step), 0, 0, 0, 0, 0, 0, &g2);
    check(std::memcmp(&g1, &g2, sizeof(g1)) == 0, "grading is bit-identical across repeats");

    /* Argument validation. */
    ShmCodeGrade gb{};
    rc = shm_code_grade(reinterpret_cast<ShmHandle>(static_cast<uintptr_t>(0xDEAD)),
                        clean.img.data, clean.img.cols, clean.img.rows,
                        static_cast<int32_t>(clean.img.step), 0, 0, 0, 0, 0, 0, &gb);
    check(rc == SHM_ERR_INVALID_HANDLE, "invalid handle -> SHM_ERR_INVALID_HANDLE");
    rc = shm_code_grade(h, clean.img.data, clean.img.cols, clean.img.rows,
                        static_cast<int32_t>(clean.img.step), 0, 0, 0, 0, 0, 2, &gb);
    check(rc == SHM_ERR_INVALID_ARG, "standard=2 -> SHM_ERR_INVALID_ARG");
    rc = shm_code_grade(h, clean.img.data, clean.img.cols, clean.img.rows,
                        static_cast<int32_t>(clean.img.step), 0, 0, 0, 0, 0, 0, nullptr);
    check(rc == SHM_ERR_INVALID_ARG, "null out_grade -> SHM_ERR_INVALID_ARG");
    rc = shm_code_grade(h, nullptr, clean.img.cols, clean.img.rows,
                        static_cast<int32_t>(clean.img.step), 0, 0, 0, 0, 0, 0, &gb);
    check(rc == SHM_ERR_INVALID_ARG, "null image -> SHM_ERR_INVALID_ARG");
    rc = shm_code_grade(h, clean.img.data, clean.img.cols, clean.img.rows,
                        static_cast<int32_t>(clean.img.step), SHM_CODE_FLAG_AI, 0, 0, 0, 0, 0, &gb);
    check(rc == SHM_ERR_MODEL, "AI flag without a model package -> SHM_ERR_MODEL (no fallback)");

    shm_destroy(h);
}

/* ---------------- 5. validation matrix report ---------------- */

int write_matrix(const std::string &path)
{
    const auto variants = shm_code2d_synth::build_variants();
    std::ofstream f(path, std::ios::binary);
    if (!f)
    {
        std::printf("cannot write report: %s\n", path.c_str());
        return 1;
    }
    f << "# A16-A21 grading validation matrix (deterministic synthetic set, ISO 15415)\n";
    f << "# grades: 4=A 3=B 2=C 1=D 0=F -1=not measured; values are means over frames\n";
    for (int ci = 0; ci < shm_code2d_synth::kA10ConditionCount; ++ci)
    {
        const auto &cond = shm_code2d_synth::kA10Conditions[ci];
        int decoded = 0, sampled = 0;
        int hist[5] = {0, 0, 0, 0, 0};
        double sc = 0, mod = 0, fpd = 0, pg = 0, nui = 0, dmg = 0, udc = 0, em = 0;
        int meas = 0;
        for (size_t vi = 0; vi < variants.size(); ++vi)
        {
            const auto frame =
                shm_code2d_synth::render_frame(variants[vi], cond, (int)vi, ci);
            const Graded g = grade_frame(frame.img, 0);
            if (!g.decoded)
                continue;
            ++decoded;
            if (g.grade.overall >= 0 && g.grade.overall <= 4)
                ++hist[g.grade.overall];
            if (!g.sampled)
                continue;
            ++sampled;
            ++meas;
            sc += g.grade.param_value[PARAM_SC];
            mod += g.grade.param_value[PARAM_MOD];
            fpd += g.grade.param_value[PARAM_FPD];
            pg += g.grade.param_value[PARAM_PG];
            nui += g.grade.param_value[PARAM_NUI];
            dmg += g.grade.param_value[PARAM_DMG];
            udc += g.grade.param_value[PARAM_UDC];
            em += g.grade.error_margin;
        }
        char buf[512];
        std::snprintf(buf, sizeof(buf),
                      "condition=%-18s frames=%zu decoded=%2d sampled=%2d overall[A,B,C,D,F]=%d,%d,%d,%d,%d "
                      "SC=%.3f MOD=%.3f FPD=%.3f PG=%.3f NUI=%.3f DMG=%.3f UDC=%.3f margin=%.2f\n",
                      cond.name, variants.size(), decoded, sampled, hist[4], hist[3], hist[2],
                      hist[1], hist[0], meas ? sc / meas : -1, meas ? mod / meas : -1,
                      meas ? fpd / meas : -1, meas ? pg / meas : -1, meas ? nui / meas : -1,
                      meas ? dmg / meas : -1, meas ? udc / meas : -1, meas ? em / meas : -1);
        f << buf;
        std::printf("%s", buf);
    }
    std::printf("matrix report written: %s\n", path.c_str());
    return 0;
}

} // namespace

int main(int argc, char **argv)
{
    std::string report;
    for (int i = 1; i < argc; ++i)
    {
        const std::string a = argv[i];
        if (a == "--report" && i + 1 < argc)
            report = argv[++i];
        else
        {
            std::printf("usage: shm_code_grade_test [--report PATH]\n");
            return 2;
        }
    }

    std::printf("shm_code_grade_test (A16-A22)\n");
    test_thresholds();
    test_grid_reconstruction();
    test_known_defects();
    test_public_api();
    if (!report.empty())
        write_matrix(report);

    std::printf("shm_code_grade_test: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
