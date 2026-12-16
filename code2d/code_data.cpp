/*
 * code2d/code_data.cpp — Track A phase A10: quad annotation + synthetic
 * degraded dataset tooling.
 *
 * Modes:
 *   --gen OUTDIR [--set a5|a10|all] [--negatives N]
 *        Deterministically renders the synthetic symbol set under the A5 and/or
 *        A10 degradation conditions into OUTDIR/images/*.png plus
 *        OUTDIR/annotations.tsv (quad ground truth + whether the classical
 *        decoder reads the frame) and OUTDIR/dataset.json.
 *
 *   --export OUTDIR --format yolo|coco
 *        Converts OUTDIR/annotations.tsv into detector training label files
 *        (YOLO labels/ + data.yaml, or a COCO instances JSON).
 *
 *   --overlay ANNOTATIONS [--images DIR] --out OUTDIR [--max N]
 *        Draws every annotated quad onto a copy of its image, for visual review
 *        of machine-generated or hand-made annotations.
 *
 *   --validate ANNOTATIONS [--images DIR]
 *        Schema + geometry checks (file loads, quad inside bounds, convex,
 *        non-zero area, known class, no duplicates). Exit 1 on any error.
 *
 *   --template OUT.tsv
 *        Writes the annotation manifest header + example rows for labelling
 *        real camera images by hand.
 *
 *   --selftest
 *        Verifies the generator's quad ground truth (geometry invariants + that
 *        clean frames decode to their payload) and the manifest round trip.
 *
 * Exit code: 0 on success, 1 on any error, 2 on bad arguments.
 */
#include "shm_api.h"
#include "code_synth.h"

#include <opencv2/core.hpp>
#include <opencv2/core/utils/logger.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <string>
#include <system_error>
#include <vector>

namespace
{
using shm_code2d_synth::build_variants;
using shm_code2d_synth::Condition;
using shm_code2d_synth::Frame;
using shm_code2d_synth::kA10ConditionCount;
using shm_code2d_synth::kA10Conditions;
using shm_code2d_synth::kConditionCount;
using shm_code2d_synth::kConditions;
using shm_code2d_synth::render_frame;
using shm_code2d_synth::Variant;

const char *kHeader =
    "image\tpayload\tclass\tcondition\tvariant\tq0x\tq0y\tq1x\tq1y\tq2x\tq2y\t"
    "q3x\tq3y\tclassical_read";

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

struct Row
{
    std::string image;   /* path as written (may be relative to the manifest) */
    std::string payload; /* expected symbol payload ("" for negative frames) */
    std::string cls;     /* qr | dm | none */
    std::string condition;
    std::string variant;
    float q[8] = {0, 0, 0, 0, 0, 0, 0, 0}; /* x0 y0 x1 y1 x2 y2 x3 y3 */
    int classical_read = -1;               /* 1 / 0 / -1 unknown */
    int line_no = 0;
};

std::string trim_cr(const std::string &s)
{
    if (!s.empty() && s.back() == '\r')
        return s.substr(0, s.size() - 1);
    return s;
}

std::vector<std::string> split_tab(const std::string &line)
{
    std::vector<std::string> out;
    size_t start = 0;
    while (true)
    {
        const size_t tab = line.find('\t', start);
        if (tab == std::string::npos)
        {
            out.push_back(line.substr(start));
            break;
        }
        out.push_back(line.substr(start, tab - start));
        start = tab + 1;
    }
    return out;
}

std::string join_path(const std::string &dir, const std::string &rel)
{
    if (dir.empty())
        return rel;
    if (!rel.empty() && (rel[0] == '/' || (rel.size() > 1 && rel[1] == ':')))
        return rel;
    std::string out = dir;
    if (!out.empty() && out.back() != '\\' && out.back() != '/')
        out += '/';
    out += rel;
    return out;
}

std::string parent_dir(const std::string &path)
{
    const std::filesystem::path p(path);
    return p.has_parent_path() ? p.parent_path().string() : std::string(".");
}

std::string json_escape(const std::string &s)
{
    std::string out;
    for (char c : s)
    {
        if (c == '"' || c == '\\')
        {
            out += '\\';
            out += c;
        }
        else if (c == '\n')
            out += "\\n";
        else if (static_cast<unsigned char>(c) < 0x20)
        {
            char buf[8];
            std::snprintf(buf, sizeof(buf), "\\u%04x", c);
            out += buf;
        }
        else
            out += c;
    }
    return out;
}

std::string utc_timestamp()
{
    const std::time_t t = std::time(nullptr);
    std::tm tm{};
    gmtime_s(&tm, &t);
    char buf[40];
    std::snprintf(buf, sizeof(buf), "%04d-%02d-%02dT%02d:%02d:%02dZ", tm.tm_year + 1900,
                  tm.tm_mon + 1, tm.tm_mday, tm.tm_hour, tm.tm_min, tm.tm_sec);
    return buf;
}

double quad_area(const float q[8])
{
    double a = 0.0;
    for (int i = 0; i < 4; ++i)
    {
        const int j = (i + 1) & 3;
        a += static_cast<double>(q[i * 2]) * q[j * 2 + 1] -
             static_cast<double>(q[j * 2]) * q[i * 2 + 1];
    }
    return std::fabs(a) * 0.5;
}

/* True when the four points form a convex, non-self-intersecting polygon. */
bool quad_convex(const float q[8])
{
    int pos = 0, neg = 0;
    for (int i = 0; i < 4; ++i)
    {
        const int a = i, b = (i + 1) & 3, c = (i + 2) & 3;
        const double ax = q[a * 2], ay = q[a * 2 + 1];
        const double bx = q[b * 2], by = q[b * 2 + 1];
        const double cx = q[c * 2], cy = q[c * 2 + 1];
        const double z = (bx - ax) * (cy - by) - (by - ay) * (cx - bx);
        if (z > 1e-6)
            ++pos;
        else if (z < -1e-6)
            ++neg;
    }
    return !(pos && neg);
}

void quad_bbox(const float q[8], double *x0, double *y0, double *x1, double *y1)
{
    *x0 = *x1 = q[0];
    *y0 = *y1 = q[1];
    for (int i = 1; i < 4; ++i)
    {
        *x0 = std::min(*x0, static_cast<double>(q[i * 2]));
        *x1 = std::max(*x1, static_cast<double>(q[i * 2]));
        *y0 = std::min(*y0, static_cast<double>(q[i * 2 + 1]));
        *y1 = std::max(*y1, static_cast<double>(q[i * 2 + 1]));
    }
}

bool write_manifest(const std::string &path, const std::vector<Row> &rows, std::string *err)
{
    std::ofstream f(path, std::ios::binary);
    if (!f)
    {
        *err = "cannot write " + path;
        return false;
    }
    f << "# shm_code_data annotation manifest (A10)\n";
    f << "# quad order TL,TR,BR,BL in pixel coordinates; classical_read: 1 read, 0 missed, -1 "
         "unknown\n";
    f << kHeader << "\n";
    char buf[1024];
    for (const Row &r : rows)
    {
        std::snprintf(buf, sizeof(buf),
                      "%s\t%s\t%s\t%s\t%s\t%.2f\t%.2f\t%.2f\t%.2f\t%.2f\t%.2f\t%.2f\t%.2f\t%d",
                      r.image.c_str(), r.payload.c_str(), r.cls.c_str(), r.condition.c_str(),
                      r.variant.c_str(), r.q[0], r.q[1], r.q[2], r.q[3], r.q[4], r.q[5], r.q[6],
                      r.q[7], r.classical_read);
        f << buf << "\n";
    }
    return static_cast<bool>(f);
}

bool load_manifest(const std::string &path, std::vector<Row> *rows, std::string *err)
{
    std::ifstream in(path);
    if (!in)
    {
        *err = "cannot open " + path;
        return false;
    }
    std::string line;
    int line_no = 0;
    while (std::getline(in, line))
    {
        ++line_no;
        line = trim_cr(line);
        if (line.empty() || line[0] == '#')
            continue;
        const std::vector<std::string> f = split_tab(line);
        if (!f.empty() && f[0] == "image")
            continue; /* header row */
        if (f.size() < 14)
        {
            *err = "line " + std::to_string(line_no) + ": expected 14 tab-separated columns";
            return false;
        }
        Row r;
        r.image = f[0];
        r.payload = f[1];
        r.cls = f[2];
        r.condition = f[3];
        r.variant = f[4];
        for (int k = 0; k < 8; ++k)
            r.q[k] = static_cast<float>(std::atof(f[5 + k].c_str()));
        r.classical_read = std::atoi(f[13].c_str());
        r.line_no = line_no;
        rows->push_back(r);
    }
    return true;
}

/* Runs the classical decoder once and reports whether it returns `payload`. */
int classical_reads(ShmHandle h, const cv::Mat &img, const std::string &payload)
{
    if (payload.empty())
        return -1;
    char text[SHM_TEXT_STRIDE];
    double qx[4] = {}, qy[4] = {};
    ShmCodeInfo info{};
    int32_t count = 0;
    const int rc = shm_code_decode(h, img.data, img.cols, img.rows, static_cast<int32_t>(img.step),
                                   0, 0, 0, 0, 0, 1, text, qx, qy, &info, &count);
    if (rc != SHM_OK)
        return 0;
    return (count >= 1 && std::strcmp(text, payload.c_str()) == 0) ? 1 : 0;
}

const char *class_of(const std::string &variant_name)
{
    return variant_name.rfind("DM ", 0) == 0 ? "dm" : "qr";
}

void draw_quad(cv::Mat &canvas, const Row &r)
{
    cv::Point pts[4];
    for (int i = 0; i < 4; ++i)
    {
        pts[i] = cv::Point(static_cast<int>(std::lround(r.q[i * 2])),
                           static_cast<int>(std::lround(r.q[i * 2 + 1])));
    }
    const bool negative = (r.cls == "none" || r.payload.empty());
    const cv::Scalar color = negative ? cv::Scalar(0, 0, 255) : cv::Scalar(0, 200, 0);
    for (int i = 0; i < 4; ++i)
        cv::line(canvas, pts[i], pts[(i + 1) & 3], color, 2);
    for (int i = 0; i < 4; ++i)
        cv::circle(canvas, pts[i], 3, color, cv::FILLED);
    const std::string tag = r.cls + " " + r.condition + " " + r.payload;
    cv::putText(canvas, tag, cv::Point(pts[0].x, std::max(12, pts[0].y - 6)),
                cv::FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv::LINE_AA);
}

int validate_rows(const std::vector<Row> &rows, const std::string &images_dir)
{
    int errors = 0;
    std::set<std::string> seen;
    std::map<std::string, int> per_condition;
    for (const Row &r : rows)
    {
        auto bad = [&](const std::string &why) {
            ++errors;
            std::printf("error line %d: %s\n", r.line_no, why.c_str());
        };
        if (r.image.empty())
            bad("empty image path");
        if (!seen.insert(r.image).second)
            bad("duplicate image path " + r.image);
        if (r.cls != "qr" && r.cls != "dm" && r.cls != "none")
            bad("class must be qr|dm|none, got '" + r.cls + "'");
        if (r.cls != "none" && r.payload.empty())
            bad("non-negative row needs a payload");
        if (r.classical_read < -1 || r.classical_read > 1)
            bad("classical_read must be 0, 1 or -1");
        ++per_condition[r.condition];

        const std::string path = join_path(images_dir, r.image);
        const cv::Mat img = cv::imread(path, cv::IMREAD_GRAYSCALE);
        if (img.empty())
        {
            if (r.cls != "none")
                bad("cannot read image " + path);
        }
        else
        {
            double x0, y0, x1, y1;
            quad_bbox(r.q, &x0, &y0, &x1, &y1);
            if (x0 < -0.5 || y0 < -0.5 || x1 > img.cols - 0.5 || y1 > img.rows - 0.5)
            {
                char buf[192];
                std::snprintf(buf, sizeof(buf),
                              "quad bbox (%.1f,%.1f)-(%.1f,%.1f) outside image %dx%d", x0, y0, x1,
                              y1, img.cols, img.rows);
                bad(buf);
            }
            if (r.cls != "none")
            {
                if (quad_area(r.q) < 16.0)
                    bad("quad area too small (is it a real quadrilateral?)");
                if (!quad_convex(r.q))
                    bad("quad is not convex / self-intersecting (order must be TL,TR,BR,BL)");
            }
        }
    }
    std::printf("validate rows=%d errors=%d conditions=%d\n", static_cast<int>(rows.size()), errors,
                static_cast<int>(per_condition.size()));
    for (const auto &kv : per_condition)
        std::printf("  condition=%s rows=%d\n", kv.first.c_str(), kv.second);
    return errors;
}

/* ---------------- --gen ---------------- */

struct GenOptions
{
    std::string out;
    std::string set = "all";
    int negatives = 8;
    std::string report; /* optional: also write the printed report here */
};

int do_gen(const GenOptions &o)
{
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::create_directories(fs::path(o.out) / "images", ec);
    if (ec)
    {
        std::printf("error: cannot create %s: %s\n", o.out.c_str(), ec.message().c_str());
        return 1;
    }
    const std::vector<Variant> variants = build_variants();
    if (variants.empty())
    {
        std::printf("error: no synthetic variants\n");
        return 1;
    }
    for (const Variant &v : variants)
    {
        if (v.symbol.width <= 0 || v.modules <= 0 || v.symbol.width % v.modules != 0)
        {
            std::printf("error: variant '%s' has an inconsistent symbol rect (%dx%d, modules %d)\n",
                        v.name.c_str(), v.symbol.width, v.symbol.height, v.modules);
            return 1;
        }
    }

    std::vector<const Condition *> conds;
    if (o.set == "a5" || o.set == "all")
        for (int i = 0; i < kConditionCount; ++i)
            conds.push_back(&kConditions[i]);
    if (o.set == "a10" || o.set == "all")
        for (int i = 0; i < kA10ConditionCount; ++i)
            conds.push_back(&kA10Conditions[i]);
    if (conds.empty())
    {
        std::printf("error: --set must be a5, a10 or all\n");
        return 2;
    }

    ShmHandle h = shm_create();
    if (!h)
    {
        std::printf("error: shm_create failed\n");
        return 1;
    }

    std::vector<Row> rows;
    int index = 0;
    int readable = 0;
    std::map<std::string, int> per_condition;
    std::map<std::string, int> per_condition_read;

    for (size_t vi = 0; vi < variants.size(); ++vi)
    {
        const Variant &var = variants[vi];
        for (size_t ci = 0; ci < conds.size(); ++ci)
        {
            const Condition *c = conds[ci];
            const Frame fr = render_frame(var, *c, static_cast<int>(vi), static_cast<int>(ci));
            char name[64];
            std::snprintf(name, sizeof(name), "images/%05d.png", ++index);
            const std::string rel = name;
            if (!cv::imwrite(join_path(o.out, rel), fr.img))
            {
                std::printf("error: cannot write %s\n", join_path(o.out, rel).c_str());
                shm_destroy(h);
                return 1;
            }
            Row r;
            r.image = rel;
            r.payload = var.payload;
            r.cls = class_of(var.name);
            r.condition = c->name;
            r.variant = var.name;
            for (int k = 0; k < 4; ++k)
            {
                r.q[k * 2] = fr.quad.x[k];
                r.q[k * 2 + 1] = fr.quad.y[k];
            }
            r.classical_read = classical_reads(h, fr.img, var.payload);
            if (r.classical_read == 1)
                ++readable;
            ++per_condition[c->name];
            per_condition_read[c->name] += (r.classical_read == 1) ? 1 : 0;
            rows.push_back(r);
        }
    }

    /* Negative frames: cluttered background with no symbol, so a trained
     * detector learns to reject code-like clutter. */
    cv::RNG rng(0x5EED1234ull);
    for (int i = 0; i < o.negatives; ++i)
    {
        cv::Mat img(256, 256, CV_8UC1);
        rng.fill(img, cv::RNG::UNIFORM, 40, 216);
        cv::GaussianBlur(img, img, cv::Size(5, 5), 0.0);
        for (int k = 0; k < 12; ++k)
        {
            const cv::Point p(rng.uniform(10, 240), rng.uniform(10, 240));
            cv::rectangle(img, p, cv::Point(p.x + rng.uniform(4, 40), p.y + rng.uniform(4, 40)),
                          cv::Scalar(rng.uniform(0, 90)), cv::FILLED);
        }
        char name[64];
        std::snprintf(name, sizeof(name), "images/%05d.png", ++index);
        const std::string rel = name;
        if (!cv::imwrite(join_path(o.out, rel), img))
        {
            shm_destroy(h);
            return 1;
        }
        Row r;
        r.image = rel;
        r.payload = "";
        r.cls = "none";
        r.condition = "negative";
        r.variant = "none";
        r.classical_read = 0;
        ++per_condition["negative"];
        rows.push_back(r);
    }
    shm_destroy(h);

    std::string err;
    const std::string manifest = join_path(o.out, "annotations.tsv");
    if (!write_manifest(manifest, rows, &err))
    {
        std::printf("error: %s\n", err.c_str());
        return 1;
    }

    std::ofstream dj(join_path(o.out, "dataset.json"), std::ios::binary);
    dj << "{\n  \"tool\": \"shm_code_data\",\n  \"schema\": 1,\n";
    dj << "  \"generated\": \"" << utc_timestamp() << "\",\n";
    dj << "  \"set\": \"" << json_escape(o.set) << "\",\n";
    dj << "  \"frames\": " << index << ",\n";
    dj << "  \"classical_readable\": " << readable << ",\n";
    dj << "  \"classes\": [\"qr\", \"dm\", \"none\"],\n  \"conditions\": {";
    bool first = true;
    for (const auto &kv : per_condition)
    {
        if (!first)
            dj << ",\n";
        first = false;
        dj << "    \"" << json_escape(kv.first) << "\": {\"frames\": " << kv.second
           << ", \"classical_read\": " << per_condition_read[kv.first] << "}";
    }
    dj << "\n  }\n}\n";
    dj.close();

    std::vector<std::string> report_lines;
    auto emit = [&](const std::string &s) {
        report_lines.push_back(s);
        std::printf("%s\n", s.c_str());
    };
    char head[256];
    std::snprintf(head, sizeof(head), "gen frames=%d classical_readable=%d (%.1f%%) manifest=%s",
                  index, readable, index > 0 ? 100.0 * readable / index : 0.0,
                  "annotations.tsv");
    emit(head);
    for (const auto &kv : per_condition)
    {
        const int rd = per_condition_read[kv.first];
        char buf[256];
        std::snprintf(buf, sizeof(buf), "  condition=%-20s frames=%d classical_read=%d (%.0f%%)",
                      kv.first.c_str(), kv.second, rd, kv.second > 0 ? 100.0 * rd / kv.second : 0.0);
        emit(buf);
    }
    if (!o.report.empty())
    {
        std::ofstream rf(o.report, std::ios::binary);
        rf << "# shm_code_data A10 dataset report\n";
        rf << "generated=" << utc_timestamp() << "\n";
        rf << "command=shm_code_data --gen <outdir> --set " << o.set
           << " --negatives " << o.negatives << " --report <this file>\n";
        rf << "generator=code_synth deterministic seeds (A5 set frozen, A10 hard set added)\n";
        for (const std::string &l : report_lines)
            rf << l << "\n";
        rf << "selftest=shm_code_data --selftest (15 checks)\n";
    }
    return 0;
}

/* ---------------- --export ---------------- */

int do_export(const std::string &dir, const std::string &format)
{
    namespace fs = std::filesystem;
    std::vector<Row> rows;
    std::string err;
    const std::string manifest = join_path(dir, "annotations.tsv");
    if (!load_manifest(manifest, &rows, &err))
    {
        std::printf("error: %s\n", err.c_str());
        return 1;
    }
    std::vector<Row> pos;
    for (const Row &r : rows)
        if (r.cls != "none" && !r.payload.empty())
            pos.push_back(r);

    std::error_code ec;
    if (format == "yolo")
    {
        fs::create_directories(fs::path(dir) / "labels", ec);
        int written = 0;
        for (const Row &r : pos)
        {
            const cv::Mat img = cv::imread(join_path(dir, r.image), cv::IMREAD_GRAYSCALE);
            if (img.empty())
                continue;
            double x0, y0, x1, y1;
            quad_bbox(r.q, &x0, &y0, &x1, &y1);
            const double cx = (x0 + x1) / 2.0 / img.cols;
            const double cy = (y0 + y1) / 2.0 / img.rows;
            const double w = (x1 - x0) / img.cols;
            const double h = (y1 - y0) / img.rows;
            const int cls = (r.cls == "qr") ? 0 : 1;
            const fs::path stem = fs::path(r.image).stem();
            std::ofstream lf(fs::path(dir) / "labels" / (stem.string() + ".txt"));
            lf << cls << " " << cx << " " << cy << " " << w << " " << h << "\n";
            ++written;
        }
        std::ofstream yaml(fs::path(dir) / "data.yaml");
        yaml << "path: " << fs::absolute(dir).string() << "\ntrain: images\nval: images\n"
             << "names:\n  0: qr\n  1: dm\n";
        std::printf("export yolo labels=%d data.yaml written\n", written);
        return 0;
    }
    if (format == "coco")
    {
        std::vector<cv::Mat> imgs(pos.size());
        std::vector<int> ids(pos.size(), 0);
        int img_id = 0;
        for (size_t i = 0; i < pos.size(); ++i)
        {
            imgs[i] = cv::imread(join_path(dir, pos[i].image), cv::IMREAD_GRAYSCALE);
            if (!imgs[i].empty())
                ids[i] = ++img_id;
        }
        std::ofstream cf(fs::path(dir) / "coco.json");
        cf << "{\n  \"info\": {\"description\": \"shm_code_data A10 dataset\", \"version\": 1},\n";
        cf << "  \"licenses\": [],\n";
        cf << "  \"categories\": [{\"id\": 1, \"name\": \"qr\", \"supercategory\": \"code\"}, "
              "{\"id\": 2, \"name\": \"dm\", \"supercategory\": \"code\"}],\n";
        cf << "  \"images\": [";
        bool first = true;
        for (size_t i = 0; i < pos.size(); ++i)
        {
            if (!ids[i])
                continue;
            cf << (first ? " " : ", ");
            first = false;
            cf << "{\"id\": " << ids[i] << ", \"file_name\": \"" << json_escape(pos[i].image)
               << "\", \"width\": " << imgs[i].cols << ", \"height\": " << imgs[i].rows << "}";
        }
        cf << "],\n  \"annotations\": [";
        first = true;
        int ann_id = 0;
        for (size_t i = 0; i < pos.size(); ++i)
        {
            if (!ids[i])
                continue;
            ++ann_id;
            double x0, y0, x1, y1;
            quad_bbox(pos[i].q, &x0, &y0, &x1, &y1);
            cf << (first ? " " : ", ");
            first = false;
            cf << "{\"id\": " << ann_id << ", \"image_id\": " << ids[i] << ", \"category_id\": "
               << (pos[i].cls == "qr" ? 1 : 2) << ", \"iscrowd\": 0, \"area\": "
               << quad_area(pos[i].q) << ", \"bbox\": [" << x0 << ", " << y0 << ", " << (x1 - x0)
               << ", " << (y1 - y0) << "], \"segmentation\": [[";
            for (int k = 0; k < 4; ++k)
                cf << (k ? ", " : "") << pos[i].q[k * 2] << ", " << pos[i].q[k * 2 + 1];
            cf << "]], \"payload\": \"" << json_escape(pos[i].payload) << "\"}";
        }
        cf << "]\n}\n";
        std::printf("export coco images=%d annotations=%d written\n", img_id, ann_id);
        return 0;
    }
    std::printf("error: --format must be yolo or coco\n");
    return 2;
}

/* ---------------- --overlay ---------------- */

int do_overlay(const std::string &manifest, std::string images_dir, const std::string &out_dir,
               int max_rows)
{
    namespace fs = std::filesystem;
    if (images_dir.empty())
        images_dir = parent_dir(manifest);
    std::vector<Row> rows;
    std::string err;
    if (!load_manifest(manifest, &rows, &err))
    {
        std::printf("error: %s\n", err.c_str());
        return 1;
    }
    std::error_code ec;
    fs::create_directories(fs::path(out_dir), ec);
    int n = 0;
    for (const Row &r : rows)
    {
        if (max_rows > 0 && n >= max_rows)
            break;
        const std::string src = join_path(images_dir, r.image);
        const cv::Mat img = cv::imread(src, cv::IMREAD_GRAYSCALE);
        if (img.empty())
        {
            std::printf("skip (unreadable): %s\n", src.c_str());
            continue;
        }
        cv::Mat bgr;
        cv::cvtColor(img, bgr, cv::COLOR_GRAY2BGR);
        draw_quad(bgr, r);
        const std::string dst =
            join_path(out_dir, fs::path(r.image).stem().string() + "_overlay.png");
        if (cv::imwrite(dst, bgr))
            ++n;
    }
    std::printf("overlay wrote %d review images to %s\n", n, out_dir.c_str());
    return 0;
}

/* ---------------- --selftest ---------------- */

int do_selftest()
{
    const std::vector<Variant> variants = build_variants();
    check(!variants.empty(), "variants built");

    bool rects_ok = !variants.empty();
    for (const Variant &v : variants)
    {
        if (v.modules <= 0 || v.symbol.width <= 0 || v.symbol.width != v.symbol.height ||
            v.symbol.width % v.modules != 0 || v.symbol.x < 0 || v.symbol.y < 0 ||
            v.symbol.x + v.symbol.width > v.base.cols || v.symbol.y + v.symbol.height > v.base.rows)
        {
            rects_ok = false;
            std::printf("    bad rect for %s: %dx%d+%d+%d modules=%d base=%dx%d\n", v.name.c_str(),
                        v.symbol.width, v.symbol.height, v.symbol.x, v.symbol.y, v.modules,
                        v.base.cols, v.base.rows);
        }
    }
    check(rects_ok, "every variant has a module-aligned symbol rect inside its base image");

    ShmHandle h = shm_create();
    check(h != nullptr, "shm_create");

    bool clean_decodes = true;
    bool clean_quad_exact = true;
    for (size_t vi = 0; vi < variants.size(); ++vi)
    {
        const Variant &v = variants[vi];
        const Frame f = render_frame(v, kConditions[0], static_cast<int>(vi), 0);
        const double expect_area = static_cast<double>(v.symbol.width) * v.symbol.height;
        const float q[8] = {f.quad.x[0], f.quad.y[0], f.quad.x[1], f.quad.y[1],
                            f.quad.x[2], f.quad.y[2], f.quad.x[3], f.quad.y[3]};
        if (std::fabs(quad_area(q) - expect_area) > 1.0)
            clean_quad_exact = false;
        if (classical_reads(h, f.img, v.payload) != 1)
            clean_decodes = false;
    }
    check(clean_quad_exact, "clean frames keep the exact symbol quad area");
    check(clean_decodes, "all clean synthetic frames decode to their payload");

    /* Rotation preserves area and keeps the quad inside the frame. */
    bool rot_ok = true;
    for (size_t vi = 0; vi < variants.size(); ++vi)
    {
        const Variant &v = variants[vi];
        const Frame f = render_frame(v, kConditions[2], static_cast<int>(vi), 2);
        const float q[8] = {f.quad.x[0], f.quad.y[0], f.quad.x[1], f.quad.y[1],
                            f.quad.x[2], f.quad.y[2], f.quad.x[3], f.quad.y[3]};
        const double expect = static_cast<double>(v.symbol.width) * v.symbol.height;
        const double got = quad_area(q);
        if (std::fabs(got - expect) / expect > 0.01)
            rot_ok = false;
        for (int k = 0; k < 4; ++k)
        {
            if (f.quad.x[k] < -0.5f || f.quad.y[k] < -0.5f || f.quad.x[k] > f.img.cols + 0.5f ||
                f.quad.y[k] > f.img.rows + 0.5f)
                rot_ok = false;
        }
    }
    check(rot_ok, "rotate_45 quad keeps its area and stays inside the frame");

    {
        const Frame f = render_frame(variants[0], kConditions[3], 0, 3);
        const float q[8] = {f.quad.x[0], f.quad.y[0], f.quad.x[1], f.quad.y[1],
                            f.quad.x[2], f.quad.y[2], f.quad.x[3], f.quad.y[3]};
        const double sym = static_cast<double>(variants[0].symbol.width) * variants[0].symbol.height;
        check(quad_area(q) < sym, "perspective quad area shrinks as expected");
        bool inside = true;
        for (int k = 0; k < 4; ++k)
            if (f.quad.x[k] < -0.5f || f.quad.y[k] < -0.5f || f.quad.x[k] > f.img.cols + 0.5f ||
                f.quad.y[k] > f.img.rows + 0.5f)
                inside = false;
        check(inside, "perspective quad stays inside the frame");
    }

    {
        const Frame f = render_frame(variants[0], kA10Conditions[3], 0, 0); /* dot_matrix */
        const float q[8] = {f.quad.x[0], f.quad.y[0], f.quad.x[1], f.quad.y[1],
                            f.quad.x[2], f.quad.y[2], f.quad.x[3], f.quad.y[3]};
        const double sym = static_cast<double>(variants[0].symbol.width) * variants[0].symbol.height;
        check(std::fabs(quad_area(q) - sym) < 1.0, "dot_matrix leaves the quad untouched");
        check(f.img.cols == variants[0].base.cols + 64, "dot_matrix keeps the frame size");
    }

    {
        const Frame f = render_frame(variants[0], kA10Conditions[2], 0, 0); /* glare */
        double mn = 255.0, mx = 0.0;
        cv::minMaxLoc(f.img, &mn, &mx);
        check(mx >= 254.0, "glare frame contains a saturated specular highlight");
    }

    shm_destroy(h);

    /* Manifest round trip. */
    const std::string tmp = "shm_code_data_selftest.tsv";
    std::vector<Row> rows;
    Row r;
    r.image = "images/x.png";
    r.payload = "ABC";
    r.cls = "qr";
    r.condition = "clean";
    r.variant = "QR v1-L";
    const float q[8] = {10, 10, 50, 10, 50, 50, 10, 50};
    std::memcpy(r.q, q, sizeof(q));
    r.classical_read = 1;
    rows.push_back(r);
    std::string err;
    bool ok = write_manifest(tmp, rows, &err);
    std::vector<Row> back;
    ok = ok && load_manifest(tmp, &back, &err) && back.size() == 1 && back[0].payload == "ABC" &&
         back[0].q[4] == 50.0f && back[0].classical_read == 1;
    check(ok, "annotation manifest round-trips");
    std::remove(tmp.c_str());

    check(std::fabs(quad_area(q) - 1600.0) < 1e-9, "quad area (shoelace) correct");
    check(quad_convex(q), "axis-aligned square is convex");
    const float bowtie[8] = {0, 0, 50, 0, 0, 50, 50, 50};
    check(!quad_convex(bowtie), "self-intersecting quad is rejected");

    std::printf("shm_code_data selftest: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}

} // namespace

int main(int argc, char **argv)
{
    /* This is a console tool: keep OpenCV's own warnings out of the report. */
    cv::utils::logging::setLogLevel(cv::utils::logging::LOG_LEVEL_SILENT);
    std::string mode, out, images, format = "yolo", manifest, set = "all", report;
    int negatives = 8;
    int max_rows = 0;
    for (int i = 1; i < argc; ++i)
    {
        const std::string a = argv[i];
        std::string bad_arg;
        auto next = [&](const char *name, bool *ok) -> std::string {
            if (i + 1 >= argc)
            {
                bad_arg = name;
                *ok = false;
                return std::string();
            }
            *ok = true;
            return argv[++i];
        };
        bool ok = true;
        if (a == "--gen")
        {
            mode = "gen";
            out = next("--gen", &ok);
        }
        else if (a == "--export")
        {
            mode = "export";
            out = next("--export", &ok);
        }
        else if (a == "--overlay")
        {
            mode = "overlay";
            manifest = next("--overlay", &ok);
        }
        else if (a == "--validate")
        {
            mode = "validate";
            manifest = next("--validate", &ok);
        }
        else if (a == "--template")
        {
            mode = "template";
            out = next("--template", &ok);
        }
        else if (a == "--selftest")
            mode = "selftest";
        else if (a == "--images")
            images = next("--images", &ok);
        else if (a == "--out")
            out = next("--out", &ok);
        else if (a == "--format")
            format = next("--format", &ok);
        else if (a == "--set")
            set = next("--set", &ok);
        else if (a == "--negatives")
            negatives = std::atoi(next("--negatives", &ok).c_str());
        else if (a == "--report")
            report = next("--report", &ok);
        else if (a == "--max")
            max_rows = std::atoi(next("--max", &ok).c_str());
        else if (a == "--help" || a == "-h")
        {
            std::printf(
                "usage: shm_code_data --gen OUTDIR [--set a5|a10|all] [--negatives N] "
                "[--report PATH]\n"
                "       shm_code_data --export OUTDIR --format yolo|coco\n"
                "       shm_code_data --overlay ANNOTATIONS [--images DIR] --out OUTDIR [--max N]\n"
                "       shm_code_data --validate ANNOTATIONS [--images DIR]\n"
                "       shm_code_data --template OUT.tsv\n"
                "       shm_code_data --selftest\n");
            return 0;
        }
        else
        {
            std::printf("error: unknown argument: %s\n", a.c_str());
            return 2;
        }
        if (!ok)
        {
            std::printf("error: %s requires a value\n", bad_arg.c_str());
            return 2;
        }
    }

    if (mode == "gen")
    {
        if (out.empty())
        {
            std::printf("error: --gen requires OUTDIR\n");
            return 2;
        }
        GenOptions o;
        o.out = out;
        o.set = set;
        o.negatives = negatives;
        o.report = report;
        return do_gen(o);
    }
    if (mode == "export")
    {
        if (out.empty())
        {
            std::printf("error: --export requires OUTDIR\n");
            return 2;
        }
        return do_export(out, format);
    }
    if (mode == "overlay")
    {
        if (manifest.empty() || out.empty())
        {
            std::printf("error: --overlay and --out are required\n");
            return 2;
        }
        return do_overlay(manifest, images, out, max_rows);
    }
    if (mode == "validate")
    {
        if (manifest.empty())
        {
            std::printf("error: --validate requires a manifest\n");
            return 2;
        }
        std::vector<Row> rows;
        std::string err;
        if (!load_manifest(manifest, &rows, &err))
        {
            std::printf("error: %s\n", err.c_str());
            return 1;
        }
        const std::string dir = images.empty() ? parent_dir(manifest) : images;
        return validate_rows(rows, dir) == 0 ? 0 : 1;
    }
    if (mode == "template")
    {
        if (out.empty())
        {
            std::printf("error: --template requires a path\n");
            return 2;
        }
        std::ofstream f(out, std::ios::binary);
        if (!f)
        {
            std::printf("error: cannot write %s\n", out.c_str());
            return 1;
        }
        f << "# Hand annotation manifest for real camera images (A10).\n";
        f << "# One row per symbol. Quad order is TL,TR,BR,BL in pixel coordinates (0-based),\n";
        f << "# as tight as possible around the symbol modules (quiet zone excluded), matching\n";
        f << "# what shm_code_decode reports. class: qr | dm | none (none = negative frame).\n";
        f << "# classical_read: leave -1 (unknown); shm_code_data --gen fills it for synthetic\n";
        f << "# frames. condition is free text (glare, dot_matrix, laser, ...).\n";
        f << kHeader << "\n";
        f << "images/000001.png\tSN-12345\tqr\tglare\tcamera1\t40.0\t38.0\t188.0\t41.0\t186.0\t190."
           "0\t39.0\t187.0\t-1\n";
        f << "images/000002.png\tDM-99\tdm\tdot_matrix\tcamera1\t52.0\t50.0\t150.0\t52.0\t149.0\t15"
           "1.0\t51.0\t149.0\t-1\n";
        f << "images/000003.png\t\tnone\tnegative\tcamera1\t0\t0\t0\t0\t0\t0\t0\t0\t-1\n";
        std::printf("template written: %s\n", out.c_str());
        return 0;
    }
    if (mode == "selftest")
        return do_selftest();

    std::printf(
        "usage: shm_code_data --gen|--export|--overlay|--validate|--template|--selftest (see "
        "--help)\n");
    return 2;
}
