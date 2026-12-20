#include "line2Dup.h"
#include "shm_prof.h" // no-op unless SHM_PROFILE is defined
#include <iostream>
#include <algorithm>
#include <climits>
#include <cmath>
#include <cfloat>
#include <utility>

using namespace std;
using namespace cv;

// (upstream Timer class removed: it printed timings to stdout from inside the
// library, which a production DLL must never do)

#include <atomic>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <memory>
#include <vector>
#include <immintrin.h>   // spread() uses AVX2 byte-OR when the build sets /arch:AVX2

static std::atomic<int> g_parallelism{4};

namespace line2Dup
{
void setParallelism(int n)
{
    int hw = static_cast<int>(std::thread::hardware_concurrency());
    if (hw < 1) hw = 1;
    if (n < 1) n = 1;
    if (n > hw) n = hw;
    g_parallelism.store(n);
}
int getParallelism() { return g_parallelism.load(); }
} // namespace line2Dup

// Persistent worker pool, one per calling (LabVIEW worker) thread.
//
// parallel_for_items() used to spawn and join up to getParallelism()-1 fresh
// OS threads on every call; a single find() makes many such calls, so thread
// creation was a measurable part of the runtime and of the latency tail. The
// pool lives in a thread_local object: concurrent finds on different caller
// threads never share or queue on each other's workers, and the workers are
// reused across calls. The caller executes chunk 0 itself and helps drain the
// job; the job descriptor lives on the caller's stack and is reclaimed only
// after every worker chunk has finished and every participating worker has
// released it, so no per-call heap allocation happens.
//
// Chunk ranges (and therefore which worker writes which rows) are identical
// to the old spawn-per-call implementation, and all writes are to disjoint
// data, so results remain bit-identical and deterministic.
//
// Teardown must NOT join the workers: on Windows/MSVC a DLL's thread_local
// destructors run inside DLL_THREAD_DETACH, where the loader lock is held.
// Joining a worker there deadlocks as soon as that worker finishes and needs
// the loader lock for its own thread-exit processing. Instead the pool owner
// sets stop, wakes the workers, detaches them and drops its reference to the
// heap-allocated shared state; every worker owns a reference as well and the
// state (mutex, condvars) is freed by the last worker on its way out.
namespace
{
struct WorkerPoolState
{
    struct Job
    {
        void (*run)(void *, int);
        void *ctx;
        int items;
        int chunk;
        int chunks;
        std::atomic<int> next;
        int left;
    };

    std::mutex m;
    std::condition_variable cv_start, cv_done;
    Job *job = nullptr;
    unsigned gen = 0;
    int active = 0;
    bool stop = false;
    std::vector<std::thread> workers; // owned by the pool owner thread only
};

static void workerLoop(std::shared_ptr<WorkerPoolState> s)
{
    unsigned seen = 0;
    std::unique_lock<std::mutex> lk(s->m);
    for (;;)
    {
        s->cv_start.wait(lk, [&] { return s->stop || s->gen != seen; });
        if (s->stop)
            return;
        seen = s->gen;
        WorkerPoolState::Job *j = s->job;
        if (!j)
            continue;
        ++s->active;
        void (*runFn)(void *, int) = j->run;
        void *ctx = j->ctx;
        const int chunks = j->chunks;
        lk.unlock();
        int done = 0;
        for (;;)
        {
            const int ci = j->next.fetch_add(1, std::memory_order_relaxed);
            if (ci >= chunks)
                break;
            runFn(ctx, ci);
            ++done;
        }
        lk.lock();
        j->left -= done;
        if (--s->active == 0)
            s->cv_done.notify_all();
    }
}

class WorkerPool
{
public:
    WorkerPool() = default;
    ~WorkerPool()
    {
        if (!st_)
            return;
        {
            std::lock_guard<std::mutex> lk(st_->m);
            st_->stop = true;
            ++st_->gen;
        }
        st_->cv_start.notify_all();
        for (auto &t : st_->workers)
            if (t.joinable())
                t.detach();
        st_->workers.clear();
        st_.reset();
    }
    WorkerPool(const WorkerPool &) = delete;
    WorkerPool &operator=(const WorkerPool &) = delete;

    void run(int threads, void (*runFn)(void *, int), void *ctx, WorkerPoolState::Job &j)
    {
        if (!st_)
            st_ = std::make_shared<WorkerPoolState>();
        WorkerPoolState &s = *st_;
        const int need = threads - 1;
        if (static_cast<int>(s.workers.size()) < need)
        {
            std::lock_guard<std::mutex> lk(s.m);
            while (static_cast<int>(s.workers.size()) < need)
            {
                std::shared_ptr<WorkerPoolState> ref = st_;
                s.workers.emplace_back([ref] { workerLoop(ref); });
            }
        }
        {
            std::lock_guard<std::mutex> lk(s.m);
            s.job = &j;
            ++s.gen;
        }
        s.cv_start.notify_all();
        runFn(ctx, 0);
        std::unique_lock<std::mutex> lk(s.m);
        s.cv_done.wait(lk, [&] { return j.left == 0 && s.active == 0; });
        s.job = nullptr;
    }

private:
    std::shared_ptr<WorkerPoolState> st_;
};

thread_local WorkerPool g_worker_pool;

template <class Fn>
struct ParallelCtx
{
    const Fn *fn;
    int items;
    int chunk;
};

template <class Fn>
static void parallelTrampoline(void *ctx, int ci)
{
    const ParallelCtx<Fn> *c = static_cast<const ParallelCtx<Fn> *>(ctx);
    const int a = ci * c->chunk;
    const int b = std::min(c->items, a + c->chunk);
    (*c->fn)(a, b);
}
} // namespace

// Run fn([begin,end)) over `items` split into at most getParallelism() chunks.
// Chunks write disjoint data, so results are independent of thread interleaving.
template <class Fn>
static void parallel_for_items(int items, Fn &&fn)
{
    const int n = g_parallelism.load();
    if (n <= 1 || items <= 1)
    {
        fn(0, items);
        return;
    }
    const int chunk = (items + n - 1) / n;
    const int chunks = (items + chunk - 1) / chunk;
    if (chunks <= 1)
    {
        fn(0, items);
        return;
    }
    ParallelCtx<Fn> ctx{&fn, items, chunk};
    WorkerPoolState::Job j;
    j.run = &parallelTrampoline<Fn>;
    j.ctx = &ctx;
    j.items = items;
    j.chunk = chunk;
    j.chunks = chunks;
    j.next.store(1, std::memory_order_relaxed);
    j.left = chunks - 1;
    g_worker_pool.run(n, &parallelTrampoline<Fn>, &ctx, j);
}

namespace line2Dup
{
namespace
{
// Per-thread, per-pyramid-level scratch buffers for the match path (Task D).
// One find() fills these once and reads them afterwards; the memory is kept
// for the next find on the same thread instead of being churned through the
// heap every frame. pyramid_levels <= 3 (setPyramidDepth enforces 2 or 3).
thread_local LevelScratch g_level_scratch[3];
} // namespace

/**
 * \brief Get the label [0,8) of the single bit set in quantized.
 */
static inline int getLabel(int quantized)
{
    switch (quantized)
    {
    case 1:
        return 0;
    case 2:
        return 1;
    case 4:
        return 2;
    case 8:
        return 3;
    case 16:
        return 4;
    case 32:
        return 5;
    case 64:
        return 6;
    case 128:
        return 7;
    default:
        CV_Error(Error::StsBadArg, "Invalid value of quantized parameter");
        return -1; //avoid warning
    }
}

void Feature::read(const FileNode &fn)
{
    FileNodeIterator fni = fn.begin();
    fni >> x >> y >> label;
    // theta (continuous gradient orientation, needed by ICP refine) is the
    // 4th element; model files written before ICP lack it -> theta stays 0
    // and ICP simply rejects (parabolic fallback) for those old models.
    theta = 0.f;
    if (fni != fn.end())
        fni >> theta;
}

void Feature::write(FileStorage &fs) const
{
    fs << "[:" << x << y << label << theta << "]";
}

void Template::read(const FileNode &fn)
{
    width = fn["width"];
    height = fn["height"];
    tl_x = fn["tl_x"];
    tl_y = fn["tl_y"];
    pyramid_level = fn["pyramid_level"];

    FileNode features_fn = fn["features"];
    features.resize(features_fn.size());
    FileNodeIterator it = features_fn.begin(), it_end = features_fn.end();
    for (int i = 0; it != it_end; ++it, ++i)
    {
        features[i].read(*it);
    }

    // Exact float level-0 points (rotated variants, P3.1). Absent in older
    // files and in zero-angle templates -> empty -> ICP uses the int points.
    FileNode ffn = fn["features_f"];
    if (!ffn.empty() && ffn.size() == features.size() * 2)
    {
        feats_f.resize(features.size());
        FileNodeIterator fit = ffn.begin();
        for (size_t i = 0; i < feats_f.size(); ++i)
            fit >> feats_f[i].x >> feats_f[i].y;
    }
}

void Template::write(FileStorage &fs) const
{
    fs << "width" << width;
    fs << "height" << height;
    fs << "tl_x" << tl_x;
    fs << "tl_y" << tl_y;
    fs << "pyramid_level" << pyramid_level;

    fs << "features"
       << "[";
    for (int i = 0; i < (int)features.size(); ++i)
    {
        features[i].write(fs);
    }
    fs << "]"; // features

    if (!feats_f.empty())
    {
        fs << "features_f"
           << "[";
        for (size_t i = 0; i < feats_f.size(); ++i)
            fs << feats_f[i].x << feats_f[i].y;
        fs << "]"; // features_f
    }
}

static Rect cropTemplates(std::vector<Template> &templates)
{
    int min_x = std::numeric_limits<int>::max();
    int min_y = std::numeric_limits<int>::max();
    int max_x = std::numeric_limits<int>::min();
    int max_y = std::numeric_limits<int>::min();

    // First pass: find min/max feature x,y over all pyramid levels and modalities
    for (int i = 0; i < (int)templates.size(); ++i)
    {
        Template &templ = templates[i];

        for (int j = 0; j < (int)templ.features.size(); ++j)
        {
            int x = templ.features[j].x << templ.pyramid_level;
            int y = templ.features[j].y << templ.pyramid_level;
            min_x = std::min(min_x, x);
            min_y = std::min(min_y, y);
            max_x = std::max(max_x, x);
            max_y = std::max(max_y, y);
        }
    }

    /// @todo Why require even min_x, min_y?
    if (min_x % 2 == 1)
        --min_x;
    if (min_y % 2 == 1)
        --min_y;

    // Second pass: set width/height and shift all feature positions
    for (int i = 0; i < (int)templates.size(); ++i)
    {
        Template &templ = templates[i];
        templ.width = (max_x - min_x) >> templ.pyramid_level;
        templ.height = (max_y - min_y) >> templ.pyramid_level;
        templ.tl_x = min_x >> templ.pyramid_level;
        templ.tl_y = min_y  >> templ.pyramid_level;

        for (int j = 0; j < (int)templ.features.size(); ++j)
        {
            templ.features[j].x -= templ.tl_x;
            templ.features[j].y -= templ.tl_y;
        }
        for (size_t j = 0; j < templ.feats_f.size(); ++j)
        {
            templ.feats_f[j].x -= static_cast<float>(templ.tl_x);
            templ.feats_f[j].y -= static_cast<float>(templ.tl_y);
        }
    }

    return Rect(min_x, min_y, max_x - min_x, max_y - min_y);
}

bool ColorGradientPyramid::selectScatteredFeatures(const std::vector<Candidate> &candidates,
                                                   std::vector<Feature> &features,
                                                   size_t num_features, float distance)
{
    features.clear();
    float distance_sq = distance * distance;
    int i = 0;

    bool first_select = true;

    while(true)
    {
        Candidate c = candidates[i];

        // Add if sufficient distance away from any previously chosen feature
        bool keep = true;
        for (int j = 0; (j < (int)features.size()) && keep; ++j)
        {
            Feature f = features[j];
            keep = (c.f.x - f.x) * (c.f.x - f.x) + (c.f.y - f.y) * (c.f.y - f.y) >= distance_sq;
        }
        if (keep)
            features.push_back(c.f);

        if (++i == (int)candidates.size()){
            bool num_ok = features.size() >= num_features;

            if(first_select){
                if(num_ok){
                    features.clear(); // we don't want too many first time
                    i = 0;
                    distance += 1.0f;
                    distance_sq = distance * distance;
                    continue;
                }else{
                    first_select = false;
                }
            }

            // Start back at beginning, and relax required distance
            i = 0;
            distance -= 1.0f;
            distance_sq = distance * distance;
             if (num_ok || distance < 3){
                 break;
             }
        }
    }
    return true;
}

/****************************************************************************************\
*                                                         Color gradient ColorGradient                                                                        *
\****************************************************************************************/

#ifdef __AVX2__
// angle (degrees, float) -> quantized bin 0..7. The reference expression is
// uchar(cvRound(angle * (16.0 / 360.0))) & 7 with cvRound in double round-to-
// nearest-even, so widen to double, multiply by the same double constant and
// round with the same mode before packing (bit-identical).
static void quantizeAnglesToBins(const Mat &angle, Mat &q)
{
    const int rows = angle.rows;
    const int cols = angle.cols;
    const __m256d kScale = _mm256_set1_pd(16.0 / 360.0);
    const __m128i kMask = _mm_set1_epi8(7);
    parallel_for_items(rows, [&](int a, int b)
    {
        for (int r = a; r < b; ++r)
        {
            const float *src = angle.ptr<float>(r);
            uchar *dst = q.ptr<uchar>(r);
            int c = 0;
            for (; c + 8 <= cols; c += 8)
            {
                const __m256 f = _mm256_loadu_ps(src + c);
                const __m256d d0 = _mm256_cvtps_pd(_mm256_castps256_ps128(f));
                const __m256d d1 = _mm256_cvtps_pd(_mm256_extractf128_ps(f, 1));
                const __m128i i0 = _mm256_cvttpd_epi32(_mm256_round_pd(
                    _mm256_mul_pd(d0, kScale), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
                const __m128i i1 = _mm256_cvttpd_epi32(_mm256_round_pd(
                    _mm256_mul_pd(d1, kScale), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
                __m128i p = _mm_packus_epi16(_mm_packs_epi32(i0, i1), _mm_setzero_si128());
                p = _mm_and_si128(p, kMask);
                _mm_storel_epi64(reinterpret_cast<__m128i *>(dst + c), p);
            }
            for (; c < cols; ++c)
                dst[c] = uchar(cvRound(src[c] * (16.0 / 360.0))) & 7;
        }
    });
}
#endif

void hysteresisGradient(Mat &magnitude, Mat &quantized_angle,
                        Mat &angle, float threshold, GradScratch *gs = nullptr)
{
    // Quantize 360 degree range of orientations into 16 buckets, then mask into 8.
    // Fully overwritten by the pass below, so a pooled (unzeroed) buffer is safe.
    Mat quantized_unfiltered = scratchMat(gs ? &gs->qu : nullptr, angle.size(), CV_8U);
#ifdef __AVX2__
    quantizeAnglesToBins(angle, quantized_unfiltered);
#else
    for (int r = 0; r < angle.rows; ++r)
    {
        const float *ang_r = angle.ptr<float>(r);
        uchar *q_r = quantized_unfiltered.ptr<uchar>(r);
        for (int c = 0; c < angle.cols; ++c)
            q_r[c] = uchar(cvRound(ang_r[c] * (16.0 / 360.0))) & 7;
    }
#endif

    // Zero out the outer ring (as the original convertTo + explicit zeroing did)
    /// @todo is this necessary, or even correct?
    memset(quantized_unfiltered.ptr(), 0, quantized_unfiltered.cols);
    memset(quantized_unfiltered.ptr(quantized_unfiltered.rows - 1), 0, quantized_unfiltered.cols);
    for (int r = 0; r < quantized_unfiltered.rows; ++r)
    {
        uchar *q_r = quantized_unfiltered.ptr<uchar>(r);
        q_r[0] = 0;
        q_r[quantized_unfiltered.cols - 1] = 0;
    }

    // Filter the raw quantized image. Only accept pixels where the magnitude is above some
    // threshold, and there is local agreement on the quantization.
    //
    // Nibble histogram: the 8 bin counts of the 3x3 window live in the eight
    // 4-bit nibbles of one uint32 (max count 9 < 16, so no nibble carries).
    // Adding 0x33333333 sets bit 3 of a nibble iff its count >= 5; with only 9
    // votes at most one bin can reach 5, so that bit directly identifies the
    // unique majority label (ties below 5 are rejected, as before).
    quantized_angle.create(angle.size(), CV_8U);
    const int rows = angle.rows;
    const int cols = angle.cols;
    if (rows <= 0 || cols <= 0)
        return;
    // Fully write the outer ring too: with a pooled destination the buffer may
    // hold stale bytes, and the original setTo(0) zeroed them.
    memset(quantized_angle.ptr(), 0, cols);
    memset(quantized_angle.ptr(rows - 1), 0, cols);
    if (rows <= 2 || cols <= 2)
        return;
    static const unsigned kNibbleBit[8] = {
        1u, 1u << 4, 1u << 8, 1u << 12, 1u << 16, 1u << 20, 1u << 24, 1u << 28
    };
    parallel_for_items(rows - 2, [&](int a, int b)
    {
        for (int r = a + 1; r <= b; ++r)
        {
            const float *mag_r = magnitude.ptr<float>(r);
            const uchar *qu_up = quantized_unfiltered.ptr<uchar>(r - 1);
            const uchar *qu_mid = quantized_unfiltered.ptr<uchar>(r);
            const uchar *qu_dn = quantized_unfiltered.ptr<uchar>(r + 1);
            uchar *qa_r = quantized_angle.ptr<uchar>(r);

            qa_r[0] = 0;
            qa_r[cols - 1] = 0;
            for (int c = 1; c < cols - 1; ++c)
            {
                uchar out = 0;
                if (mag_r[c] > threshold)
                {
                    const unsigned acc =
                        kNibbleBit[qu_up[c - 1]] + kNibbleBit[qu_up[c]] + kNibbleBit[qu_up[c + 1]] +
                        kNibbleBit[qu_mid[c - 1]] + kNibbleBit[qu_mid[c]] + kNibbleBit[qu_mid[c + 1]] +
                        kNibbleBit[qu_dn[c - 1]] + kNibbleBit[qu_dn[c]] + kNibbleBit[qu_dn[c + 1]];
                    const unsigned hit = (acc + 0x33333333u) & 0x88888888u;
                    if (hit)
                    {
                        unsigned long bit;
                        _BitScanForward(&bit, hit);
                        out = uchar(1u << (bit >> 2));
                    }
                }
                qa_r[c] = out;
            }
        }
    });
}

#ifdef __AVX2__
// Exact quantized orientation bin for integer 3x3 Sobel gradients gx, gy in
// [-1020, 1020]. Replaces the OpenCV phase (fastAtan32f) -> double scale ->
// cvRound -> &7 chain for the match path with an exact integer classifier.
// The first-quadrant bin depends only on d/m = min(|gx|,|gy|)/max(|gx|,|gy|):
//   q = [d/m > P1/Q] + [d/m > P2/Q], base = (|gy|>|gx|) ? 4-q : q,
// with Q = 2^21, P1 = 417141, P2 = 1401638. Reflections follow from the
// symmetry of atan2 and round-half-even (round(8-x) = 8-round(x)).
// d*Q and m*P fit in signed 32-bit for every reachable Sobel pair.
// Exhaustively verified over all 2041^2 pairs against cv::phase + cvRound.
static inline uchar shmFastBinFromSobel(int gx, int gy)
{
    const int a = gx < 0 ? -gx : gx;
    const int b = gy < 0 ? -gy : gy;
    const int d = a < b ? a : b;
    const int m = a > b ? a : b;
    const int dq = d << 21;
    const int q = (dq > m * 417141 ? 1 : 0) + (dq > m * 1401638 ? 1 : 0);
    const int b0 = (b > a) ? (4 - q) : q;
    if ((gx < 0) != (gy < 0))
        return uchar((8 - b0) & 7);
    return uchar(b0);
}

// Compute one row of the fused match-path gradient stage: 3x3 Sobel (identical
// integer sums to cv::Sobel on BORDER_REPLICATE), magnitude threshold and the
// quantized orientation bin. Output byte = bin(0..7) | (mag > thr ? 8 : 0).
// Outer rows are all zero, matching hysteresisGradient's zeroed outer ring.
static void computeGradientQuRow(const Mat &smoothed, int r, int rows, int cols,
                                 uchar *dst, float thr)
{
    if (r <= 0 || r >= rows - 1)
    {
        memset(dst, 0, cols);
        return;
    }
    const uchar *up = smoothed.ptr<uchar>(r - 1);
    const uchar *md = smoothed.ptr<uchar>(r);
    const uchar *dn = smoothed.ptr<uchar>(r + 1);
    dst[0] = 0;
    dst[cols - 1] = 0;
    if (cols <= 2)
        return;
    const __m256 thrv = _mm256_set1_ps(thr);
    const __m256i kOne = _mm256_set1_epi32(1);
    const __m256i kFour = _mm256_set1_epi32(4);
    const __m256i kEight = _mm256_set1_epi32(8);
    const __m256i kSeven = _mm256_set1_epi32(7);
    const __m256i kP1 = _mm256_set1_epi32(417141);
    const __m256i kP2 = _mm256_set1_epi32(1401638);
    const __m128i kValidBit = _mm_set1_epi8(8);
    const __m128i zero = _mm_setzero_si128();
    int c = 1;
    for (; c + 8 <= cols - 1; c += 8)
    {
        const __m256i upl = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(up + c - 1)));
        const __m256i upc = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(up + c)));
        const __m256i upr = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(up + c + 1)));
        const __m256i mdl = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(md + c - 1)));
        const __m256i mdr = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(md + c + 1)));
        const __m256i dnl = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(dn + c - 1)));
        const __m256i dnc = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(dn + c)));
        const __m256i dnr = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(dn + c + 1)));

        const __m256i gxv = _mm256_add_epi32(
            _mm256_add_epi32(_mm256_sub_epi32(upr, upl),
                             _mm256_slli_epi32(_mm256_sub_epi32(mdr, mdl), 1)),
            _mm256_sub_epi32(dnr, dnl));
        const __m256i gyv = _mm256_add_epi32(
            _mm256_add_epi32(_mm256_sub_epi32(dnl, upl),
                             _mm256_slli_epi32(_mm256_sub_epi32(dnc, upc), 1)),
            _mm256_sub_epi32(dnr, upr));
        const __m256 gx = _mm256_cvtepi32_ps(gxv);
        const __m256 gy = _mm256_cvtepi32_ps(gyv);
        const __m256 mag = _mm256_add_ps(_mm256_mul_ps(gx, gx), _mm256_mul_ps(gy, gy));
        const __m256i cmp32 = _mm256_castps_si256(_mm256_cmp_ps(mag, thrv, _CMP_GT_OQ));
        const __m128i c16 = _mm_packs_epi32(_mm256_castsi256_si128(cmp32),
                                            _mm256_extracti128_si256(cmp32, 1));
        const __m128i c8 = _mm_packs_epi16(c16, zero);
        const __m128i valid = _mm_and_si128(c8, kValidBit);

        // Exact integer orientation-bin classification (see shmFastBinFromSobel).
        const __m256i abx = _mm256_abs_epi32(gxv);
        const __m256i aby = _mm256_abs_epi32(gyv);
        const __m256i d = _mm256_min_epi32(abx, aby);
        const __m256i m = _mm256_max_epi32(abx, aby);
        const __m256i dq = _mm256_slli_epi32(d, 21);
        const __m256i hit1 = _mm256_cmpgt_epi32(dq, _mm256_mullo_epi32(m, kP1));
        const __m256i hit2 = _mm256_cmpgt_epi32(dq, _mm256_mullo_epi32(m, kP2));
        const __m256i q = _mm256_add_epi32(_mm256_and_si256(hit1, kOne),
                                           _mm256_and_si256(hit2, kOne));
        const __m256i cmpBA = _mm256_cmpgt_epi32(aby, abx);
        const __m256i b0 = _mm256_blendv_epi8(q, _mm256_sub_epi32(kFour, q), cmpBA);
        const __m256i signDiff = _mm256_srai_epi32(_mm256_xor_si256(gxv, gyv), 31);
        const __m256i alt = _mm256_and_si256(_mm256_sub_epi32(kEight, b0), kSeven);
        const __m256i binv = _mm256_blendv_epi8(b0, alt, signDiff);
        const __m128i b16 = _mm_packs_epi32(_mm256_castsi256_si128(binv),
                                            _mm256_extracti128_si256(binv, 1));
        const __m128i bins = _mm_packs_epi16(b16, zero);
        const __m128i out = _mm_or_si128(bins, valid);
        _mm_storel_epi64(reinterpret_cast<__m128i *>(dst + c), out);
    }
    for (; c < cols - 1; ++c)
    {
        const int cl = c - 1, cr = c + 1;
        const int gx = (int(up[cr]) - int(up[cl])) +
                       2 * (int(md[cr]) - int(md[cl])) +
                       (int(dn[cr]) - int(dn[cl]));
        const int gy = (int(dn[cl]) - int(up[cl])) +
                       2 * (int(dn[c]) - int(up[c])) +
                       (int(dn[cr]) - int(up[cr]));
        const float gxf = float(gx), gyf = float(gy);
        const float mag = gxf * gxf + gyf * gyf;
        const uchar bin = shmFastBinFromSobel(gx, gy);
        dst[c] = uchar(bin | (mag > thr ? 8 : 0));
    }
}

// Fused match-path gradient + hysteresis: one Sobel/phase/bin pass per row
// streamed through rolling row buffers (no dx/dy/magnitude/phase arrays), plus
// the packed-nibble majority vote. Bit-identical to the reference chain when
// gs != nullptr (match path only; training keeps the original path because it
// reads magnitude and the continuous orientation angle_ori).
static void fusedGradientForMatch(const Mat &src, Mat &quantized_angle,
                                  float thr, GradScratch *gs)
{
    Mat smoothed = scratchMat(&gs->smoothed, src.size(), CV_8U);
    GaussianBlur(src, smoothed, Size(7, 7), 0, 0, BORDER_REPLICATE);
    quantized_angle.create(src.size(), CV_8U);
    const int rows = src.rows, cols = src.cols;
    if (rows <= 0 || cols <= 0)
        return;
    if (rows <= 2 || cols <= 2)
    {
        for (int r = 0; r < rows; ++r)
            memset(quantized_angle.ptr<uchar>(r), 0, cols);
        return;
    }
    memset(quantized_angle.ptr<uchar>(0), 0, cols);
    memset(quantized_angle.ptr<uchar>(rows - 1), 0, cols);

    static const unsigned kNibbleBit16[16] = {
        1u, 1u << 4, 1u << 8, 1u << 12, 1u << 16, 1u << 20, 1u << 24, 1u << 28,
        1u, 1u << 4, 1u << 8, 1u << 12, 1u << 16, 1u << 20, 1u << 24, 1u << 28
    };
    parallel_for_items(rows - 2, [&](int a, int b)
    {
        std::vector<uchar> q0(cols), q1(cols), q2(cols);
        computeGradientQuRow(smoothed, a, rows, cols, q0.data(), thr);
        computeGradientQuRow(smoothed, a + 1, rows, cols, q1.data(), thr);

        // AVX2 majority vote, 8 pixels per iteration. Each of the 9 neighbors
        // contributes a one-hot nibble value (bin&7 -> 1 << 4*(bin&7)) so the
        // 8 bin counts accumulate in the 8 nibbles of a 32-bit lane, exactly
        // like the scalar packed-nibble code below (whose table ignores the
        // valid bit, entries 8..15 duplicate 0..7). The center's valid bit
        // (byte & 8) gates the output.
        const __m256i lut = _mm256_setr_epi32(1, 1 << 4, 1 << 8, 1 << 12,
                                              1 << 16, 1 << 20, 1 << 24, 1 << 28);
        const __m256i mask7 = _mm256_set1_epi32(7);
        const __m256i maskValid = _mm256_set1_epi32(8);
        const __m256i c333 = _mm256_set1_epi32(0x33333333);
        const __m256i c888 = _mm256_set1_epi32((int)0x88888888u);
        const __m256i c127 = _mm256_set1_epi32(127);
        const __m256i vone = _mm256_set1_epi32(1);
        const __m256i vzero = _mm256_setzero_si256();
        auto oneHot3 = [&](const uchar *row, int c) -> __m256i
        {
            __m256i s = vzero;
            for (int k = -1; k <= 1; ++k)
            {
                const __m256i v = _mm256_cvtepu8_epi32(
                    _mm_loadl_epi64(reinterpret_cast<const __m128i *>(row + c + k)));
                s = _mm256_add_epi32(s, _mm256_permutevar8x32_epi32(
                    lut, _mm256_and_si256(v, mask7)));
            }
            return s;
        };

        for (int r = a + 1; r <= b; ++r)
        {
            computeGradientQuRow(smoothed, r + 1, rows, cols, q2.data(), thr);
            uchar *out = quantized_angle.ptr<uchar>(r);
            out[0] = 0;
            out[cols - 1] = 0;
            const uchar *qup = q0.data(), *qmd = q1.data(), *qdn = q2.data();
            int c = 1;
            for (; c + 8 <= cols - 1; c += 8)
            {
                const __m256i cbytes = _mm256_cvtepu8_epi32(
                    _mm_loadl_epi64(reinterpret_cast<const __m128i *>(qmd + c)));
                const __m256i vbits = _mm256_and_si256(cbytes, maskValid);
                const __m256i vcmp = _mm256_cmpeq_epi32(vbits, maskValid);
                if (_mm256_movemask_ps(_mm256_castsi256_ps(vcmp)) == 0)
                {
                    _mm_storel_epi64(reinterpret_cast<__m128i *>(out + c),
                                     _mm_setzero_si128());
                    continue;
                }
                __m256i acc = _mm256_add_epi32(oneHot3(qup, c),
                                               _mm256_add_epi32(oneHot3(qmd, c), oneHot3(qdn, c)));
                const __m256i hit = _mm256_and_si256(_mm256_add_epi32(acc, c333), c888);
                // Unique majority hit: one bit at position 3+4*bin. Convert
                // that to bin via 2^(4*bin) in float and its exponent field.
                const __m256i h3 = _mm256_srli_epi32(hit, 3);
                const __m256 f = _mm256_cvtepi32_ps(h3);
                const __m256i e = _mm256_srli_epi32(_mm256_castps_si256(f), 23);
                const __m256i bin = _mm256_srli_epi32(_mm256_sub_epi32(e, c127), 2);
                __m256i oh = _mm256_sllv_epi32(vone, bin);
                oh = _mm256_andnot_si256(_mm256_cmpeq_epi32(hit, vzero), oh);
                oh = _mm256_and_si256(oh, vcmp);
                const __m128i lo = _mm256_castsi256_si128(oh);
                const __m128i hi = _mm256_extracti128_si256(oh, 1);
                const __m128i p16 = _mm_packus_epi32(lo, hi);
                const __m128i p8 = _mm_packus_epi16(p16, p16);
                _mm_storel_epi64(reinterpret_cast<__m128i *>(out + c), p8);
            }
            for (; c < cols - 1; ++c)
            {
                uchar o = 0;
                if (qmd[c] & 8)
                {
                    const unsigned acc =
                        kNibbleBit16[qup[c - 1]] + kNibbleBit16[qup[c]] + kNibbleBit16[qup[c + 1]] +
                        kNibbleBit16[qmd[c - 1]] + kNibbleBit16[qmd[c]] + kNibbleBit16[qmd[c + 1]] +
                        kNibbleBit16[qdn[c - 1]] + kNibbleBit16[qdn[c]] + kNibbleBit16[qdn[c + 1]];
                    const unsigned hit = (acc + 0x33333333u) & 0x88888888u;
                    if (hit)
                    {
                        unsigned long bit;
                        _BitScanForward(&bit, hit);
                        o = uchar(1u << (bit >> 2));
                    }
                }
                out[c] = o;
            }
            std::swap(q0, q1);
            std::swap(q1, q2);
        }
    });
}
#endif

static void quantizedOrientations(const Mat &src, Mat &magnitude,
                                  Mat &angle, Mat& angle_ori, float threshold,
                                  GradScratch *gs = nullptr)
{
#ifdef __AVX2__
    if (gs && src.channels() == 1)
    {
        // Match path: neither magnitude nor angle_ori is read afterwards.
        fusedGradientForMatch(src, angle, threshold * threshold, gs);
        return;
    }
#endif
    // GaussianBlur fully overwrites smoothed, so a pooled buffer is safe.
    Mat smoothed = scratchMat(gs ? &gs->smoothed : nullptr, src.size(), CV_8U);
    // Compute horizontal and vertical image derivatives on all color channels separately
    static const int KERNEL_SIZE = 7;
    // For some reason cvSmooth/cv::GaussianBlur, cvSobel/cv::Sobel have different defaults for border handling...
    GaussianBlur(src, smoothed, Size(KERNEL_SIZE, KERNEL_SIZE), 0, 0, BORDER_REPLICATE);

    if(src.channels() == 1){
        // Sobel / cv::phase fully overwrite their outputs: pool them.
        Mat sobel_dx = scratchMat(gs ? &gs->dx : nullptr, src.size(), CV_32F),
            sobel_dy = scratchMat(gs ? &gs->dy : nullptr, src.size(), CV_32F),
            sobel_ag = scratchMat(gs ? &gs->ag : nullptr, src.size(), CV_32F);
        Sobel(smoothed, sobel_dx, CV_32F, 1, 0, 3, 1.0, 0.0, BORDER_REPLICATE);
        Sobel(smoothed, sobel_dy, CV_32F, 0, 1, 3, 1.0, 0.0, BORDER_REPLICATE);
        // magnitude = dx^2 + dy^2 in a single pass (same float ops as mul+add)
        magnitude.create(sobel_dx.size(), CV_32F);
        parallel_for_items(magnitude.rows, [&](int a, int b)
        {
            for (int r = a; r < b; ++r)
            {
                const float *dx_r = sobel_dx.ptr<float>(r);
                const float *dy_r = sobel_dy.ptr<float>(r);
                float *mg_r = magnitude.ptr<float>(r);
                for (int c = 0; c < magnitude.cols; ++c)
                    mg_r[c] = dx_r[c] * dx_r[c] + dy_r[c] * dy_r[c];
            }
        });
        phase(sobel_dx, sobel_dy, sobel_ag, true);
        hysteresisGradient(magnitude, angle, sobel_ag, threshold * threshold, gs);
        angle_ori = sobel_ag;

    }else{

        magnitude.create(src.size(), CV_32F);

        // Allocate temporary buffers
        Size size = src.size();
        Mat sobel_3dx;              // per-channel horizontal derivative
        Mat sobel_3dy;              // per-channel vertical derivative
        Mat sobel_dx(size, CV_32F); // maximum horizontal derivative
        Mat sobel_dy(size, CV_32F); // maximum vertical derivative
        Mat sobel_ag;               // final gradient orientation (unquantized)

        Sobel(smoothed, sobel_3dx, CV_16S, 1, 0, 3, 1.0, 0.0, BORDER_REPLICATE);
        Sobel(smoothed, sobel_3dy, CV_16S, 0, 1, 3, 1.0, 0.0, BORDER_REPLICATE);

        short *ptrx = (short *)sobel_3dx.data;
        short *ptry = (short *)sobel_3dy.data;
        float *ptr0x = (float *)sobel_dx.data;
        float *ptr0y = (float *)sobel_dy.data;
        float *ptrmg = (float *)magnitude.data;

        const int length1 = static_cast<const int>(sobel_3dx.step1());
        const int length2 = static_cast<const int>(sobel_3dy.step1());
        const int length3 = static_cast<const int>(sobel_dx.step1());
        const int length4 = static_cast<const int>(sobel_dy.step1());
        const int length5 = static_cast<const int>(magnitude.step1());
        const int length0 = sobel_3dy.cols * 3;

        for (int r = 0; r < sobel_3dy.rows; ++r)
        {
            int ind = 0;

            for (int i = 0; i < length0; i += 3)
            {
                // Use the gradient orientation of the channel whose magnitude is largest
                int mag1 = ptrx[i + 0] * ptrx[i + 0] + ptry[i + 0] * ptry[i + 0];
                int mag2 = ptrx[i + 1] * ptrx[i + 1] + ptry[i + 1] * ptry[i + 1];
                int mag3 = ptrx[i + 2] * ptrx[i + 2] + ptry[i + 2] * ptry[i + 2];

                if (mag1 >= mag2 && mag1 >= mag3)
                {
                    ptr0x[ind] = ptrx[i];
                    ptr0y[ind] = ptry[i];
                    ptrmg[ind] = (float)mag1;
                }
                else if (mag2 >= mag1 && mag2 >= mag3)
                {
                    ptr0x[ind] = ptrx[i + 1];
                    ptr0y[ind] = ptry[i + 1];
                    ptrmg[ind] = (float)mag2;
                }
                else
                {
                    ptr0x[ind] = ptrx[i + 2];
                    ptr0y[ind] = ptry[i + 2];
                    ptrmg[ind] = (float)mag3;
                }
                ++ind;
            }
            ptrx += length1;
            ptry += length2;
            ptr0x += length3;
            ptr0y += length4;
            ptrmg += length5;
        }

        // Calculate the final gradient orientations
        phase(sobel_dx, sobel_dy, sobel_ag, true);
        hysteresisGradient(magnitude, angle, sobel_ag, threshold * threshold);
        angle_ori = sobel_ag;
    }


}

ColorGradientPyramid::ColorGradientPyramid(const Mat &_src, const Mat &_mask,
                                           float _weak_threshold, size_t _num_features,
                                           float _strong_threshold, int _nms_kernel_size,
                                           GradScratch *_gs)
    : src(_src),
      mask(_mask),
      pyramid_level(0),
      weak_threshold(_weak_threshold),
      num_features(_num_features),
      strong_threshold(_strong_threshold),
      nms_kernel_size(_nms_kernel_size),
      gs_(_gs)
{
    update();
}

void ColorGradientPyramid::update()
{
    if (gs_)
    {
        // Pre-assign the pooled buffers; the create() calls inside
        // quantizedOrientations/hysteresisGradient then no-op and every write
        // lands in pooled memory. Values are identical to the fresh path.
        magnitude = gs_->magnitude.get(src.size(), CV_32F);
        angle = gs_->angle.get(src.size(), CV_8U);
    }
    quantizedOrientations(src, magnitude, angle, angle_ori, weak_threshold, gs_);
}

void ColorGradientPyramid::pyrDown()
{
    // Some parameters need to be adjusted
    num_features /= 2; /// @todo Why not 4?
    ++pyramid_level;

    // Downsample the current inputs
    Size size(src.cols / 2, src.rows / 2);
    Mat next_src;
    cv::pyrDown(src, next_src, size);
    src = next_src;

    if (!mask.empty())
    {
        Mat next_mask;
        resize(mask, next_mask, size, 0.0, 0.0, INTER_NEAREST);
        mask = next_mask;
    }

    update();
}

void ColorGradientPyramid::quantize(Mat &dst) const
{
    if (mask.empty())
        angle.copyTo(dst);
    else
    {
        // create + setTo(0) == Mat::zeros, but create no-ops on a pooled dst
        dst.create(angle.size(), CV_8U);
        dst.setTo(0);
        angle.copyTo(dst, mask);
    }
}

bool ColorGradientPyramid::extractTemplate(Template &templ) const
{
    // Want features on the border to distinguish from background
    Mat local_mask;
    if (!mask.empty())
    {
        erode(mask, local_mask, Mat(), Point(-1, -1), 1, BORDER_REPLICATE);
//        subtract(mask, local_mask, local_mask);
    }

    std::vector<Candidate> candidates;
    bool no_mask = local_mask.empty();
    float threshold_sq = strong_threshold * strong_threshold;

    const int nms_kernel_size = this->nms_kernel_size > 0 ? this->nms_kernel_size : 5;
    cv::Mat magnitude_valid = cv::Mat(magnitude.size(), CV_8UC1, cv::Scalar(255));

    for (int r = 0+nms_kernel_size/2; r < magnitude.rows-nms_kernel_size/2; ++r)
    {
        const uchar *mask_r = no_mask ? NULL : local_mask.ptr<uchar>(r);

        for (int c = 0+nms_kernel_size/2; c < magnitude.cols-nms_kernel_size/2; ++c)
        {
            if (no_mask || mask_r[c])
            {
                float score = 0;
                if(magnitude_valid.at<uchar>(r, c)>0){
                    score = magnitude.at<float>(r, c);
                    bool is_max = true;
                    for(int r_offset = -nms_kernel_size/2; r_offset <= nms_kernel_size/2; r_offset++){
                        for(int c_offset = -nms_kernel_size/2; c_offset <= nms_kernel_size/2; c_offset++){
                            if(r_offset == 0 && c_offset == 0) continue;

                            if(score < magnitude.at<float>(r+r_offset, c+c_offset)){
                                score = 0;
                                is_max = false;
                                break;
                            }
                        }
                        if(!is_max) break;
                    }

                    if(is_max){
                        for(int r_offset = -nms_kernel_size/2; r_offset <= nms_kernel_size/2; r_offset++){
                            for(int c_offset = -nms_kernel_size/2; c_offset <= nms_kernel_size/2; c_offset++){
                                if(r_offset == 0 && c_offset == 0) continue;
                                magnitude_valid.at<uchar>(r+r_offset, c+c_offset) = 0;
                            }
                        }
                    }
                }

                if (score > threshold_sq && angle.at<uchar>(r, c) > 0)
                {
                    candidates.push_back(Candidate(c, r, getLabel(angle.at<uchar>(r, c)), score));
                    candidates.back().f.theta = angle_ori.at<float>(r, c);
                }
            }
        }
    }
    // We require a certain number of features
    if (candidates.size() < num_features){
        if(candidates.size() <= 4) {
            // Too little gradient structure to train on. The caller gets the
            // failure through the return value (shm_add_template maps it to an
            // error code); a DLL must not write to the host's stdout.
            return false;
        }
        // else: fall through to exhaustive mode with the features we have
    }

    // NOTE: Stable sort to agree with old code, which used std::list::sort()
    std::stable_sort(candidates.begin(), candidates.end());

    // Use heuristic based on surplus of candidates in narrow outline for initial distance threshold
    float distance = static_cast<float>(candidates.size() / num_features + 1);

    // selectScatteredFeatures always return true
    if (!selectScatteredFeatures(candidates, templ.features, num_features, distance))
    {
        return false;
    }

    // Size determined externally, needs to match templates for other modalities
    templ.width = -1;
    templ.height = -1;
    templ.pyramid_level = pyramid_level;

    return true;
}

ColorGradient::ColorGradient()
    : weak_threshold(30.0f),
      num_features(63),
      strong_threshold(60.0f),
      nms_kernel_size(5)
{
}

ColorGradient::ColorGradient(float _weak_threshold, size_t _num_features, float _strong_threshold,
                             int _nms_kernel_size)
    : weak_threshold(_weak_threshold),
      num_features(_num_features),
      strong_threshold(_strong_threshold),
      nms_kernel_size(_nms_kernel_size)
{
}

static const char CG_NAME[] = "ColorGradient";

std::string ColorGradient::name() const
{
    return CG_NAME;
}

void ColorGradient::read(const FileNode &fn)
{
    String type = fn["type"];
    CV_Assert(type == CG_NAME);

    weak_threshold = fn["weak_threshold"];
    num_features = int(fn["num_features"]);
    strong_threshold = fn["strong_threshold"];
    // nms_kernel_size was added later; older model files omit it (default 5).
    const cv::FileNode nk = fn["nms_kernel_size"];
    nms_kernel_size = nk.empty() ? 5 : int(nk);
}

void ColorGradient::write(FileStorage &fs) const
{
    fs << "type" << CG_NAME;
    fs << "weak_threshold" << weak_threshold;
    fs << "num_features" << int(num_features);
    fs << "strong_threshold" << strong_threshold;
    fs << "nms_kernel_size" << nms_kernel_size;
}
/****************************************************************************************\
*                                                                 Response maps                                                                                    *
\****************************************************************************************/

// (orUnaligned8u removed: spread() no longer does one shifted OR per block offset)

static void spread(const Mat &src, Mat &dst, int T)
{
    // dst(y,x) = bitwise OR of the T x T block of src that STARTS at (y,x); terms that
    // fall outside the image contribute 0 (that is what the T*T shifted ORs did).
    //
    // The straightforward form is one shifted OR per block offset: T*T full-image passes
    // (16 + 64 + 256 = 336 passes per find at T = 4/8/16). OR is associative and T is
    // always a power of two here (T_at_level = 4<<l), so the same result comes from
    // log2(T) doubling steps per axis: A_k(x) = A_{k-1}(x) | A_{k-1}(x + 2^(k-1)),
    // which ORs 2^k consecutive terms. That is 2*log2(T) passes (4/6/8 instead of
    // 16/64/256) and the output is byte-identical, not merely close.
    //
    // In-place is safe: each step writes index x and reads x+s (s>0), so with ascending
    // traversal a written byte is never read again by this step - within a vector block
    // both loads happen before the store, and the next block starts beyond what was
    // written. Same argument per row for the vertical pass (row y reads row y+s).
    dst.create(src.size(), CV_8U);
    src.copyTo(dst);

    const int rows = src.rows;
    const int cols = src.cols;

    for (int s = 1; s < T; s <<= 1) // horizontal doubling
    {
        for (int r = 0; r < rows; ++r)
        {
            uchar *p = dst.ptr<uchar>(r);
            int x = 0;
#ifdef __AVX2__
            for (; x + s + 32 <= cols; x += 32)
            {
                const __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p + x));
                const __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p + x + s));
                _mm256_storeu_si256(reinterpret_cast<__m256i *>(p + x), _mm256_or_si256(a, b));
            }
#endif
            for (; x + s < cols; ++x)
                p[x] |= p[x + s];
        }
    }

    for (int s = 1; s < T; s <<= 1) // vertical doubling
    {
        for (int y = 0; y + s < rows; ++y)
        {
            uchar *p = dst.ptr<uchar>(y);
            const uchar *q = dst.ptr<uchar>(y + s);
            int x = 0;
#ifdef __AVX2__
            for (; x + 32 <= cols; x += 32)
            {
                const __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p + x));
                const __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q + x));
                _mm256_storeu_si256(reinterpret_cast<__m256i *>(p + x), _mm256_or_si256(a, b));
            }
#endif
            for (; x < cols; ++x)
                p[x] |= q[x];
        }
    }
}

static const unsigned char LUT3 = 3;
// 1,2-->0 3-->LUT3
CV_DECL_ALIGNED(16)
static const unsigned char SIMILARITY_LUT[256] = {0, 4, LUT3, 4, 0, 4, LUT3, 4, 0, 4, LUT3, 4, 0, 4, LUT3, 4, 0, 0, 0, 0, 0, 0, 0, 0, LUT3, LUT3, LUT3, LUT3, LUT3, LUT3, LUT3, LUT3, 0, LUT3, 4, 4, LUT3, LUT3, 4, 4, 0, LUT3, 4, 4, LUT3, LUT3, 4, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, LUT3, LUT3, 4, 4, 4, 4, LUT3, LUT3, LUT3, LUT3, 4, 4, 4, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, LUT3, LUT3, LUT3, LUT3, 4, 4, 4, 4, 4, 4, 4, 4, 0, LUT3, 0, LUT3, 0, LUT3, 0, LUT3, 0, LUT3, 0, LUT3, 0, LUT3, 0, LUT3, 0, 0, 0, 0, 0, 0, 0, 0, LUT3, LUT3, LUT3, LUT3, LUT3, LUT3, LUT3, LUT3, 0, 4, LUT3, 4, 0, 4, LUT3, 4, 0, 4, LUT3, 4, 0, 4, LUT3, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, LUT3, 4, 4, LUT3, LUT3, 4, 4, 0, LUT3, 4, 4, LUT3, LUT3, 4, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, LUT3, LUT3, 4, 4, 4, 4, LUT3, LUT3, LUT3, LUT3, 4, 4, 4, 4, 0, LUT3, 0, LUT3, 0, LUT3, 0, LUT3, 0, LUT3, 0, LUT3, 0, LUT3, 0, LUT3, 0, 0, 0, 0, LUT3, LUT3, LUT3, LUT3, 4, 4, 4, 4, 4, 4, 4, 4};

/****************************************************************************************\
*                                                             Linearized similarities                                                                    *
\****************************************************************************************/

static const unsigned char *accessLinearMemory(const std::vector<Mat> &linear_memories,
                                               const Feature &f, int T, int W)
{
    // Retrieve the TxT grid of linear memories associated with the feature label
    const Mat &memory_grid = linear_memories[f.label];
    CV_DbgAssert(memory_grid.rows == T * T);
    CV_DbgAssert(f.x >= 0);
    CV_DbgAssert(f.y >= 0);
    // The LM we want is at (x%T, y%T) in the TxT grid (stored as the rows of memory_grid)
    int grid_x = f.x % T;
    int grid_y = f.y % T;
    int grid_index = grid_y * T + grid_x;
    CV_DbgAssert(grid_index >= 0);
    CV_DbgAssert(grid_index < memory_grid.rows);
    const unsigned char *memory = memory_grid.ptr(grid_index);
    // Within the LM, the feature is at (x/T, y/T). W is the "width" of the LM, the
    // input image width decimated by T.
    int lm_x = f.x / T;
    int lm_y = f.y / T;
    int lm_index = lm_y * W + lm_x;
    CV_DbgAssert(lm_index >= 0);
    CV_DbgAssert(lm_index < memory_grid.cols);
    return memory + lm_index;
}

static void similarity(const std::vector<Mat> &linear_memories, const Template &templ,
                       Mat &dst, Size size, int T)
{
    // we only have one modality, so 8192*2, due to mipp, back to 8192
    CV_Assert(templ.features.size() < 8192);

    // Decimate input image size by factor of T
    int W = size.width / T;
    int H = size.height / T;

    // Feature dimensions, decimated by factor T and rounded up
    int wf = (templ.width - 1) / T + 1;
    int hf = (templ.height - 1) / T + 1;

    // Span is the range over which we can shift the template around the input image
    int span_x = W - wf;
    int span_y = H - hf;

    int template_positions = span_y * W + span_x + 1; // why add 1?

    dst = Mat::zeros(H, W, CV_16U);
    short *dst_ptr = dst.ptr<short>();
    mipp::Reg<uint8_t> zero_v(uint8_t(0));

    for (int i = 0; i < (int)templ.features.size(); ++i)
    {

        Feature f = templ.features[i];

        if (f.x < 0 || f.x >= size.width || f.y < 0 || f.y >= size.height)
            continue;
        const uchar *lm_ptr = accessLinearMemory(linear_memories, f, T, W);

        int j = 0;

        // *2 to avoid int8 read out of range
        for(; j <= template_positions -mipp::N<int16_t>()*2; j+=mipp::N<int16_t>()){
            mipp::Reg<uint8_t> src8_v((uint8_t*)lm_ptr + j);

            // uchar to short, once for N bytes
            mipp::Reg<int16_t> src16_v(mipp::interleavelo(src8_v, zero_v).r);

            mipp::Reg<int16_t> dst_v((int16_t*)dst_ptr + j);

            mipp::Reg<int16_t> res_v = src16_v + dst_v;
            res_v.store((int16_t*)dst_ptr + j);
        }

        for(; j<template_positions; j++)
            dst_ptr[j] += short(lm_ptr[j]);
    }
}

static void similarityLocal(const std::vector<Mat> &linear_memories, const Template &templ,
                            Mat &dst, Size size, int T, Point center)
{
    CV_Assert(templ.features.size() < 8192);

    int W = size.width / T;
    dst = Mat::zeros(16, 16, CV_16U);

    int offset_x = (center.x / T - 8) * T;
    int offset_y = (center.y / T - 8) * T;
    mipp::Reg<uint8_t> zero_v = uint8_t(0);

    for (int i = 0; i < (int)templ.features.size(); ++i)
    {
        Feature f = templ.features[i];
        f.x += offset_x;
        f.y += offset_y;
        // Discard feature if out of bounds, possibly due to applying the offset
        if (f.x < 0 || f.y < 0 || f.x >= size.width || f.y >= size.height)
            continue;

        const uchar *lm_ptr = accessLinearMemory(linear_memories, f, T, W);
        {
            short *dst_ptr = dst.ptr<short>();

            if(mipp::N<uint8_t>() > 32){ //512 bits SIMD
                for (int row = 0; row < 16; row += mipp::N<int16_t>()/16){
                    mipp::Reg<int16_t> dst_v((int16_t*)dst_ptr + row*16);

                    // load lm_ptr, 16 bytes once, for half
                    uint8_t local_v[mipp::N<uint8_t>()] = {0};
                    for(int slice=0; slice<mipp::N<uint8_t>()/16/2; slice++){
                        std::copy_n(lm_ptr, 16, &local_v[16*slice]);
                        lm_ptr += W;
                    }
                    mipp::Reg<uint8_t> src8_v(local_v);
                    // uchar to short, once for N bytes
                    mipp::Reg<int16_t> src16_v(mipp::interleavelo(src8_v, zero_v).r);

                    mipp::Reg<int16_t> res_v = src16_v + dst_v;
                    res_v.store((int16_t*)dst_ptr);

                    dst_ptr += mipp::N<int16_t>();
                }
            }else{ // 256 128 or no SIMD
                for (int row = 0; row < 16; ++row){
                    for(int col=0; col<16; col+=mipp::N<int16_t>()){
                        mipp::Reg<uint8_t> src8_v((uint8_t*)lm_ptr + col);

                        // uchar to short, once for N bytes
                        mipp::Reg<int16_t> src16_v(mipp::interleavelo(src8_v, zero_v).r);

                        mipp::Reg<int16_t> dst_v((int16_t*)dst_ptr + col);
                        mipp::Reg<int16_t> res_v = src16_v + dst_v;
                        res_v.store((int16_t*)dst_ptr + col);
                    }
                    dst_ptr += 16;
                    lm_ptr += W;
                }
            }
        }
    }
}

static void similarity_64(const std::vector<Mat> &linear_memories, const Template &templ,
                          Mat &dst, Size size, int T)
{
    // 63 features or less is a special case because the max similarity per-feature is 4.
    // 255/4 = 63, so up to that many we can add up similarities in 8 bits without worrying
    // about overflow. Therefore here we use _mm_add_epi8 as the workhorse, whereas a more
    // general function would use _mm_add_epi16.
    CV_Assert(templ.features.size() < 64);
    /// @todo Handle more than 255/MAX_RESPONSE features!!

    // Decimate input image size by factor of T
    int W = size.width / T;
    int H = size.height / T;

    // Feature dimensions, decimated by factor T and rounded up
    int wf = (templ.width - 1) / T + 1;
    int hf = (templ.height - 1) / T + 1;

    // Span is the range over which we can shift the template around the input image
    int span_x = W - wf;
    int span_y = H - hf;

    // Compute number of contiguous (in memory) pixels to check when sliding feature over
    // image. This allows template to wrap around left/right border incorrectly, so any
    // wrapped template matches must be filtered out!
    int template_positions = span_y * W + span_x + 1; // why add 1?
    //int template_positions = (span_y - 1) * W + span_x; // More correct?

    /// @todo In old code, dst is buffer of size m_U. Could make it something like
    /// (span_x)x(span_y) instead?
    dst = Mat::zeros(H, W, CV_8U);
    uchar *dst_ptr = dst.ptr<uchar>();

    // Compute the similarity measure for this template by accumulating the contribution of
    // each feature
    for (int i = 0; i < (int)templ.features.size(); ++i)
    {
        // Add the linear memory at the appropriate offset computed from the location of
        // the feature in the template
        Feature f = templ.features[i];
        // Discard feature if out of bounds
        /// @todo Shouldn't actually see x or y < 0 here?
        if (f.x < 0 || f.x >= size.width || f.y < 0 || f.y >= size.height)
            continue;
        const uchar *lm_ptr = accessLinearMemory(linear_memories, f, T, W);

        // Now we do an aligned/unaligned add of dst_ptr and lm_ptr with template_positions elements
        int j = 0;

        for(; j <= template_positions -mipp::N<uint8_t>(); j+=mipp::N<uint8_t>()){
            mipp::Reg<uint8_t> src_v((uint8_t*)lm_ptr + j);
            mipp::Reg<uint8_t> dst_v((uint8_t*)dst_ptr + j);

            mipp::Reg<uint8_t> res_v = src_v + dst_v;
            res_v.store((uint8_t*)dst_ptr + j);
        }

        for(; j<template_positions; j++)
            dst_ptr[j] += lm_ptr[j];
    }
}

static void similarityLocal_64(const std::vector<Mat> &linear_memories, const Template &templ,
                               Mat &dst, Size size, int T, Point center)
{
    // Similar to whole-image similarity() above. This version takes a position 'center'
    // and computes the energy in the 16x16 patch centered on it.
    CV_Assert(templ.features.size() < 64);

    // Compute the similarity map in a 16x16 patch around center
    int W = size.width / T;
    dst = Mat::zeros(16, 16, CV_8U);

    // Offset each feature point by the requested center. Further adjust to (-8,-8) from the
    // center to get the top-left corner of the 16x16 patch.
    // NOTE: We make the offsets multiples of T to agree with results of the original code.
    int offset_x = (center.x / T - 8) * T;
    int offset_y = (center.y / T - 8) * T;

    for (int i = 0; i < (int)templ.features.size(); ++i)
    {
        Feature f = templ.features[i];
        f.x += offset_x;
        f.y += offset_y;
        // Discard feature if out of bounds, possibly due to applying the offset
        if (f.x < 0 || f.y < 0 || f.x >= size.width || f.y >= size.height)
            continue;

        const uchar *lm_ptr = accessLinearMemory(linear_memories, f, T, W);

        {
            uchar *dst_ptr = dst.ptr<uchar>();

            if(mipp::N<uint8_t>() > 16){ // 256 or 512 bits SIMD
                for (int row = 0; row < 16; row += mipp::N<uint8_t>()/16){
                    mipp::Reg<uint8_t> dst_v((uint8_t*)dst_ptr);

                    // load lm_ptr, 16 bytes once
                    uint8_t local_v[mipp::N<uint8_t>()];
                    for(int slice=0; slice<mipp::N<uint8_t>()/16; slice++){
                        std::copy_n(lm_ptr, 16, &local_v[16*slice]);
                        lm_ptr += W;
                    }
                    mipp::Reg<uint8_t> src_v(local_v);

                    mipp::Reg<uint8_t> res_v = src_v + dst_v;
                    res_v.store((uint8_t*)dst_ptr);

                    dst_ptr += mipp::N<uint8_t>();
                }
            }else{ // 128 or no SIMD
                for (int row = 0; row < 16; ++row){
                    for(int col=0; col<16; col+=mipp::N<uint8_t>()){
                        mipp::Reg<uint8_t> src_v((uint8_t*)lm_ptr + col);
                        mipp::Reg<uint8_t> dst_v((uint8_t*)dst_ptr + col);
                        mipp::Reg<uint8_t> res_v = src_v + dst_v;
                        res_v.store((uint8_t*)dst_ptr + col);
                    }
                    dst_ptr += 16;
                    lm_ptr += W;
                }
            }
        }
    }
}

// Accumulate the 16x16 local similarity map centered at `center` into
// acc[256] (row-major, 32-byte aligned). Bit-identical to the previous
// similarityLocal()/similarityLocal_64() + convertTo(CV_16U): the <64-feature
// 8-bit path could never overflow (max 4*63 = 252 responses per pixel), so
// 16-bit accumulation produces the same values for both paths. The map lives
// in a stack buffer, eliminating the per-candidate Mat allocation.
static inline void localSimilarity16(const std::vector<Mat> &linear_memories,
                                     const Template &templ, Size size, int T,
                                     Point center, ushort *acc)
{
    const int W = size.width / T;
    const int offset_x = (center.x / T - 8) * T;
    const int offset_y = (center.y / T - 8) * T;
    const int nfeat = static_cast<int>(templ.features.size());
#ifdef __AVX2__
    const __m256i vz = _mm256_setzero_si256();
    for (int k = 0; k < 16; ++k)
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(acc + 16 * k), vz);
    for (int i = 0; i < nfeat; ++i)
    {
        const Feature &f = templ.features[i];
        const int fx = f.x + offset_x;
        const int fy = f.y + offset_y;
        if (fx < 0 || fy < 0 || fx >= size.width || fy >= size.height)
            continue;
        const Mat &mg = linear_memories[f.label];
        const uchar *base = mg.ptr<uchar>((fy % T) * T + (fx % T)) + (fy / T) * W + (fx / T);
        for (int r = 0; r < 16; ++r)
        {
            const __m256i v = _mm256_cvtepu8_epi16(
                _mm_loadu_si128(reinterpret_cast<const __m128i *>(base + r * W)));
            __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(acc + 16 * r));
            _mm256_storeu_si256(reinterpret_cast<__m256i *>(acc + 16 * r), _mm256_add_epi16(a, v));
        }
    }
#else
    memset(acc, 0, 256 * sizeof(ushort));
    for (int i = 0; i < nfeat; ++i)
    {
        const Feature &f = templ.features[i];
        const int fx = f.x + offset_x;
        const int fy = f.y + offset_y;
        if (fx < 0 || fy < 0 || fx >= size.width || fy >= size.height)
            continue;
        const Mat &mg = linear_memories[f.label];
        const uchar *base = mg.ptr<uchar>((fy % T) * T + (fx % T)) + (fy / T) * W + (fx / T);
        for (int r = 0; r < 16; ++r)
            for (int c = 0; c < 16; ++c)
                acc[16 * r + c] = ushort(acc[16 * r + c] + base[r * W + c]);
    }
#endif
}

/****************************************************************************************\
*                                                             High-level Detector API                                                                    *
\****************************************************************************************/

Detector::Detector()
{
    this->modality = makePtr<ColorGradient>();
    pyramid_levels = 2;
    T_at_level.push_back(4);
    T_at_level.push_back(8);
}

Detector::Detector(std::vector<int> T)
{
    this->modality = makePtr<ColorGradient>();
    pyramid_levels = T.size();
    T_at_level = T;
}

Detector::Detector(int num_features, std::vector<int> T, float weak_thresh, float strong_threash)
{
    this->modality = makePtr<ColorGradient>(weak_thresh, num_features, strong_threash);
    pyramid_levels = T.size();
    T_at_level = T;
}

void Detector::setPyramidDepth(int depth)
{
    CV_Assert(numTemplates() == 0);
    CV_Assert(depth == 2 || depth == 3);
    pyramid_levels = depth;
    T_at_level.clear();
    for (int l = 0; l < depth; ++l)
        T_at_level.push_back(4 << l); // {4, 8} or {4, 8, 16}
}

int Detector::inspectPyramidDepth(const cv::Mat &source, const cv::Mat &mask,
                                  int num_features, int min_points) const
{
    // Mirror addTemplate's per-level feature extraction (process + pyrDown +
    // extractTemplate) and count how many model points survive at each level.
    // depth d searches at level d-1, so depth 3 is only safe when level 2 still
    // yields >= min_points features; otherwise fall back to depth 2 (the floor).
    Ptr<ColorGradientPyramid> qp = modality->process(source, mask);
    if (num_features > 0)
        qp->num_features = num_features;

    int features_at_level2 = 0;
    for (int l = 0; l < 3; ++l)
    {
        if (l > 0)
            qp->pyrDown();
        Template tmp;
        const bool ok = qp->extractTemplate(tmp);
        if (l == 2)
            features_at_level2 = ok ? static_cast<int>(tmp.features.size()) : 0;
    }
    return features_at_level2 >= min_points ? 3 : 2;
}

#ifdef __AVX2__
static inline void store_u16(uchar *p, unsigned v) { std::memcpy(p, &v, 2); }
static inline void store_u32(uchar *p, unsigned v) { std::memcpy(p, &v, 4); }
static inline void store_u64(uchar *p, unsigned long long v) { std::memcpy(p, &v, 8); }

// 32 pixels of one orientation -> the T destination rows of the linear memory
// (each gets 32/T consecutive bytes). Short SIMD transposes replace the
// per-pixel scalar scatter (8 stores/px -> 0.5-1 wide stores/px).
template <int T>
static inline void scatter32(uchar *dst[16], int col, const __m256i r)
{
    if constexpr (T == 4)
    {
        // 8 blocks of 4: rows c=0..3 get bytes c, c+4, ..., c+28 (8 bytes each)
        const __m256i shuf = _mm256_setr_epi8(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15,
                                              0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
        const __m256i p = _mm256_permutevar8x32_epi32(
            _mm256_shuffle_epi8(r, shuf), _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
        store_u64(dst[0] + col, (unsigned long long)_mm256_extract_epi64(p, 0));
        store_u64(dst[1] + col, (unsigned long long)_mm256_extract_epi64(p, 1));
        store_u64(dst[2] + col, (unsigned long long)_mm256_extract_epi64(p, 2));
        store_u64(dst[3] + col, (unsigned long long)_mm256_extract_epi64(p, 3));
    }
    else if constexpr (T == 8)
    {
        // 4 blocks of 8: rows c=0..7 get bytes c, c+8, c+16, c+24 (4 bytes each)
        const __m256i shuf = _mm256_setr_epi8(0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15,
                                              0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15);
        const __m256i sh = _mm256_shuffle_epi8(r, shuf);
        const __m128i lo = _mm256_castsi256_si128(sh);
        const __m128i hi = _mm256_extracti128_si256(sh, 1);
        const __m128i v03 = _mm_unpacklo_epi16(lo, hi);
        const __m128i v47 = _mm_unpackhi_epi16(lo, hi);
        store_u32(dst[0] + col, (unsigned)_mm_cvtsi128_si32(v03));
        store_u32(dst[1] + col, (unsigned)_mm_extract_epi32(v03, 1));
        store_u32(dst[2] + col, (unsigned)_mm_extract_epi32(v03, 2));
        store_u32(dst[3] + col, (unsigned)_mm_extract_epi32(v03, 3));
        store_u32(dst[4] + col, (unsigned)_mm_cvtsi128_si32(v47));
        store_u32(dst[5] + col, (unsigned)_mm_extract_epi32(v47, 1));
        store_u32(dst[6] + col, (unsigned)_mm_extract_epi32(v47, 2));
        store_u32(dst[7] + col, (unsigned)_mm_extract_epi32(v47, 3));
    }
    else // T == 16: 2 blocks of 16 -> 16 rows, 2 bytes each
    {
        alignas(32) uchar o[32];
        _mm256_store_si256(reinterpret_cast<__m256i *>(o), r);
        for (int c = 0; c < 16; ++c)
            store_u16(dst[c] + col, (unsigned)(o[c] | (o[c + 16] << 8)));
    }
}
#endif

// Build the 8 linear memories from a quantized orientation map.
// P1: fused response map + linearize. For each pixel of the spread quantized
// image, compute the 8 SIMILARITY_LUT responses (AVX2 vpshufb resolves 32
// pixels per orientation at once) and scatter them straight into the 8
// linear-memory buffers. Replaces the old nibble buffers + 8 response maps
// + 8 separate linearize gathers with a single pass over the spread image.
// With sc, every buffer comes from the per-level scratch pool: the lm[j]
// headers are pre-sized on the caller thread (so the chunk threads below
// only write disjoint pixel data into already-allocated memory).
template <int T>
static void fusedScatterT(const Mat &spread_quantized, std::vector<Mat> &lm)
{
    const int rows = spread_quantized.rows;
    const int cols = spread_quantized.cols;
    const int mem_w = cols / T;
    parallel_for_items(rows, [&](int a, int b)
    {
#ifdef __AVX2__
        // Each 16-byte LUT half is broadcast to both 128-bit lanes, so one
        // vpshufb resolves 32 pixels at once (indices are nibbles, 0..15).
        __m256i lut_lo[8], lut_hi[8];
        for (int j = 0; j < 8; ++j)
        {
            const uchar *l = SIMILARITY_LUT + 32 * j;
            lut_lo[j] = _mm256_broadcastsi128_si256(
                _mm_loadu_si128(reinterpret_cast<const __m128i *>(l)));
            lut_hi[j] = _mm256_broadcastsi128_si256(
                _mm_loadu_si128(reinterpret_cast<const __m128i *>(l + 16)));
        }
        const __m256i mask0f = _mm256_set1_epi8(0x0F);
#endif
        for (int y = a; y < b; ++y)
        {
            const uchar *sp = spread_quantized.ptr<uchar>(y);
            // Pixel (y,x) goes to lm[j] row (y%T)*T + (x%T), column
            // (y/T)*mem_w + (x/T). Rows of the image are disjoint in lm.
            uchar *dst[8][16];
            const int gy = (y % T) * T;
            const int col_base = (y / T) * mem_w;
            for (int j = 0; j < 8; ++j)
                for (int c = 0; c < T; ++c)
                    dst[j][c] = lm[j].ptr<uchar>(gy + c) + col_base;

            int x = 0;
            int col = 0;
#ifdef __AVX2__
            for (; x + 32 <= cols; x += 32, col += 32 / T)
            {
                const __m256i s = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(sp + x));
                const __m256i lo = _mm256_and_si256(s, mask0f);
                const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(s, 4), mask0f);
                for (int j = 0; j < 8; ++j)
                {
                    const __m256i r = _mm256_max_epu8(_mm256_shuffle_epi8(lut_lo[j], lo),
                                                      _mm256_shuffle_epi8(lut_hi[j], hi));
                    scatter32<T>(dst[j], col, r);
                }
            }
#endif
            for (; x < cols; x += T, ++col)
            {
                for (int c = 0; c < T; ++c)
                {
                    const unsigned s = sp[x + c];
                    const unsigned lo = s & 15u;
                    const unsigned hi = s >> 4;
                    for (int j = 0; j < 8; ++j)
                    {
                        const uchar *l = SIMILARITY_LUT + 32 * j;
                        dst[j][c][col] = std::max(l[lo], l[16 + hi]);
                    }
                }
            }
        }
    });
}

// Generic scalar fallback for a T other than 4/8/16 (not used by any current
// pyramid, kept so the format contract stays valid for arbitrary power-of-2 T).
static void fusedScatterGeneric(const Mat &spread_quantized, std::vector<Mat> &lm, int T)
{
    const int rows = spread_quantized.rows;
    const int cols = spread_quantized.cols;
    const int mem_w = cols / T;
    parallel_for_items(rows, [&](int a, int b)
    {
        for (int y = a; y < b; ++y)
        {
            const uchar *sp = spread_quantized.ptr<uchar>(y);
            const int gy = (y % T) * T;
            const int col_base = (y / T) * mem_w;
            for (int x = 0; x < cols; ++x)
            {
                const unsigned s = sp[x];
                const unsigned lo = s & 15u;
                const unsigned hi = s >> 4;
                const int grid = gy + x % T;
                const int col = col_base + x / T;
                for (int j = 0; j < 8; ++j)
                {
                    const uchar *l = SIMILARITY_LUT + 32 * j;
                    lm[j].ptr<uchar>(grid)[col] = std::max(l[lo], l[16 + hi]);
                }
            }
        }
    });
}

static void quantizedToLinearMemories(const Mat &quantized, int T, std::vector<Mat> &lm,
                                      LevelScratch *sc = nullptr)
{
    const int rows = quantized.rows;
    const int cols = quantized.cols;
    CV_Assert(rows % T == 0 && cols % T == 0);
    const int mem_cells = (cols / T) * (rows / T);

    Mat spread_quantized = scratchMat(sc ? &sc->spread : nullptr, quantized.size(), CV_8U);
    spread(quantized, spread_quantized, T);
    for (int j = 0; j < 8; ++j)
        lm[j] = scratchMat(sc ? &sc->lm[j] : nullptr, Size(mem_cells, T * T), CV_8U);

    if (T == 4)
        fusedScatterT<4>(spread_quantized, lm);
    else if (T == 8)
        fusedScatterT<8>(spread_quantized, lm);
    else if (T == 16)
        fusedScatterT<16>(spread_quantized, lm);
    else
        fusedScatterGeneric(spread_quantized, lm, T);
}

// Number of template features whose scene position at pose origin (template
// bbox top-left in scene coordinates) falls inside the valid rectangle.
// Used for the occlusion frame guard (see OcclInfo).
static int visibleFeatures(const Template &templ, Point origin, const Rect &valid)
{
    int vis = 0;
    for (size_t i = 0; i < templ.features.size(); ++i)
    {
        const int sx = origin.x + templ.features[i].x;
        const int sy = origin.y + templ.features[i].y;
        if (sx >= valid.x && sx < valid.x + valid.width &&
            sy >= valid.y && sy < valid.y + valid.height)
            ++vis;
    }
    return vis;
}

// Zero the gradient codes outside the true frame (OcclInfo::valid, full-resolution
// coordinates). The quantized map covers [origin, origin + size*2^l) in full
// coordinates; pixels outside valid are set to code 0 ("no edge"), so features
// landing in the occlusion padding earn exactly zero LUT credit instead of
// harvesting border/seam content. Boundary-straddling pixels round inward
// (conservative: a few real edge pixels at the frame rim are dropped, matching
// the existing hysteresis outer-ring zeroing).
static void zeroOutsideValid(Mat &quantized, Point origin, int l, const Rect &valid)
{
    const int s = 1 << l;
    int x0 = (valid.x - origin.x + s - 1) / s;
    int y0 = (valid.y - origin.y + s - 1) / s;
    int x1 = (valid.x + valid.width - origin.x) / s;
    int y1 = (valid.y + valid.height - origin.y) / s;
    const int R = quantized.rows, C = quantized.cols;
    x0 = std::max(0, std::min(x0, C));
    x1 = std::max(0, std::min(x1, C));
    y0 = std::max(0, std::min(y0, R));
    y1 = std::max(0, std::min(y1, R));
    if (x0 > 0) quantized(Rect(0, 0, x0, R)).setTo(0);
    if (x1 < C) quantized(Rect(x1, 0, C - x1, R)).setTo(0);
    if (y0 > 0) quantized(Rect(0, 0, C, y0)).setTo(0);
    if (y1 < R) quantized(Rect(0, y1, C, R - y1)).setTo(0);
}

std::vector<Match> Detector::match(Mat source, float threshold,
                                   const std::vector<std::string> &class_ids, const Mat mask,
                                   const OcclInfo *occl) const
{
    PROF(t_match, match_total);
    PROF_COUNT(finds);
    std::vector<Match> matches;

    CV_Assert(mask.empty() || mask.size() == source.size());
    const int lowest = pyramid_levels - 1;
    const int T0 = T_at_level[0];
    // Optional relaxation of the coarse-level gate only (default 1.0 = bit-exact
    // upstream behaviour). Intermediate levels and the final MatchPredicate keep
    // the full threshold.
    const float coarse_threshold = threshold * coarse_score_factor_;

    // Classes to match, in the same order as before
    std::vector<std::string> ids;
    if (class_ids.empty())
    {
        TemplatesMap::const_iterator it = class_templates.begin(), itend = class_templates.end();
        for (; it != itend; ++it)
            ids.push_back(it->first);
    }
    else
    {
        for (size_t i = 0; i < class_ids.size(); ++i)
            if (class_templates.find(class_ids[i]) != class_templates.end())
                ids.push_back(class_ids[i]);
    }

    // ---- Coarse pyramid levels (1..lowest) get global linear memories.
    // Level 0 (full resolution) is only queried in small windows around candidates,
    // so it is built lazily below instead of over the whole image (coarse-to-fine).
    LinearMemoryPyramid lm_pyramid(pyramid_levels,
                                   std::vector<LinearMemories>(1, LinearMemories(8)));
    std::vector<Size> sizes(pyramid_levels);
    sizes[0] = source.size();
    {
        Mat lvl_src = source, lvl_mask = mask;
        for (int l = 1; l < pyramid_levels; ++l)
        {
            LevelScratch &sc = g_level_scratch[l];
            Size sz(lvl_src.cols / 2, lvl_src.rows / 2);
            // pyrDown fully overwrites its output: pooled.
            Mat &down = sc.pyr.get(sz, CV_8U);
            { PROF(t1, pyrdown); cv::pyrDown(lvl_src, down, sz); }
            lvl_src = down;
            if (!mask.empty())
                cv::resize(lvl_mask, lvl_mask, sz, 0.0, 0.0, INTER_NEAREST);
            Ptr<ColorGradientPyramid> q;
            { PROF(t2, grad); q = modality->process(lvl_src, lvl_mask, &sc.grad); }
            Mat &quantized = sc.quantized.get(sz, CV_8U);
            { PROF(t3, quant); q->quantize(quantized); }
            if (occl) zeroOutsideValid(quantized, Point(0, 0), l, occl->valid);
            { PROF(t4, lm); quantizedToLinearMemories(quantized, T_at_level[l], lm_pyramid[l][0], &sc); }
            sizes[l] = quantized.size();
        }
    }
    // ---- Phase 1: coarse search at the lowest level, one group per template
    struct Group
    {
        const std::vector<TemplatePyramid> *tps;
        int template_id;
        const std::string *class_id; // stable class_templates key (see Match::class_id)
        std::vector<Match> cands;
    };
    std::vector<Group> groups;
    for (size_t ci = 0; ci < ids.size(); ++ci)
    {
        const std::string &cid = ids[ci];
        auto it = class_templates.find(cid);
        for (size_t tid = 0; tid < it->second.size(); ++tid)
        {
            Group g;
            g.tps = &it->second;
            g.template_id = static_cast<int>(tid);
            g.class_id = &it->first; // map key: stable, unique per class
            groups.push_back(std::move(g));
        }
    }
    // Templates are independent: search them in parallel into their own
    // groups. Candidate order inside each group (raster scan) and group order
    // are unchanged, so the result is bit-identical to the serial loop.
    {
        PROF(t_coarse, coarse);
        parallel_for_items(static_cast<int>(groups.size()), [&](int a, int b)
        {
            for (int gi = a; gi < b; ++gi)
            {
                Group &g = groups[gi];
                coarseSearchTemplate(lm_pyramid[lowest][0], sizes[lowest], T_at_level[lowest],
                                     coarse_threshold, (*g.tps)[g.template_id], g.class_id,
                                     g.template_id, g.cands);
            }
        });
    }
    for (size_t gi = 0; gi < groups.size(); ++gi)
        for (size_t k = 0; k < groups[gi].cands.size(); ++k)
        {
            const Match &c = groups[gi].cands[k]; (void)c;
            PROF_COUNT(cnt_coarse_hits);
            PROF_DUMP(1, c.x * 2 + 1, c.y * 2 + 1, c.template_id, c.similarity,
                      (*groups[gi].tps)[c.template_id][0].tl_x,
                      (*groups[gi].tps)[c.template_id][0].tl_y);
        }

    // Funnel narrowing (opt-in, see setMaxCandidatesPerTemplate): keep only the
    // top-K scoring candidates per template. Match::operator< orders by score
    // descending with template_id as the tie-break, and the input order is the
    // deterministic raster scan of coarseSearchTemplate, so the kept set is
    // deterministic. 0 (default) leaves every candidate in place.
    // Sort light-weight indices with the same comparator instead of moving
    // Match objects, and run the independent per-group caps through the
    // parallel pool. All candidates in a
    // group share one template_id, so the tie-break never fires and the sort
    // keys reduce to the similarity floats; sorting the same initial index
    // sequence with the same comparator outcomes yields the same permutation as
    // sorting cands directly. The scratch buffers are thread_local and reused
    // across groups (and finds), so a capped find does no per-group allocation.
    const int cap = max_cands_per_template_;
    auto cap_group = [cap](std::vector<Match> &cands)
    {
        if (cap > 0 && static_cast<int>(cands.size()) > cap)
        {
            thread_local std::vector<unsigned int> idx;
            thread_local std::vector<float> keys;
            thread_local std::vector<Match> kept;
            const size_t n = cands.size();
            idx.resize(n);
            keys.resize(n);
            for (size_t i = 0; i < n; ++i)
            {
                idx[i] = static_cast<unsigned int>(i);
                keys[i] = cands[i].similarity;
            }
            float *const kp = keys.data();
            std::sort(idx.begin(), idx.end(),
                      [kp](unsigned int a, unsigned int b)
                      { return kp[a] > kp[b]; });
            kept.clear();
            if (kept.capacity() < static_cast<size_t>(cap))
                kept.reserve(static_cast<size_t>(cap));
            for (int k = 0; k < cap; ++k)
                kept.push_back(std::move(cands[idx[k]]));
            cands.swap(kept);
        }
    };
    if (cap > 0)
    {
        PROF(t_cap, cap);
        parallel_for_items(static_cast<int>(groups.size()), [&](int a, int b)
        {
            for (int gi = a; gi < b; ++gi)
                cap_group(groups[gi].cands);
        });
    }

    // ---- Global candidate budget (opt-in, see setMaxCandidatesGlobal): keep
    // only the K highest-scoring coarse candidates across ALL templates. The
    // per-template caps bound each variant's flood but not the total; under
    // occlusion the reduced denominator lets millions through in aggregate
    // and level-0 refine (62% of find time) pays for all of them.
    // Determinism: strict total order (score desc, group, raster index) makes
    // the kept set independent of the selection algorithm and of thread
    // scheduling; survivors keep their per-group raster order downstream.
    if (max_cands_global_ > 0)
    {
        PROF(t_gcap, gcap);
        size_t off_acc = 0;
        std::vector<size_t> off(groups.size() + 1, 0);
        for (size_t gi = 0; gi < groups.size(); ++gi)
        {
            off_acc += groups[gi].cands.size();
            off[gi + 1] = off_acc;
        }
        if (off_acc > static_cast<size_t>(max_cands_global_))
        {
            struct Glob { float score; int gi; int ci; };
            std::vector<Glob> all;
            all.reserve(off_acc);
            for (size_t gi = 0; gi < groups.size(); ++gi)
            {
                const std::vector<Match> &cands = groups[gi].cands;
                for (size_t ci = 0; ci < cands.size(); ++ci)
                    all.push_back(Glob{cands[ci].similarity, static_cast<int>(gi),
                                       static_cast<int>(ci)});
            }
            const size_t K = static_cast<size_t>(max_cands_global_);
            const auto cmp = [](const Glob &a, const Glob &b)
            {
                if (a.score != b.score) return a.score > b.score;
                if (a.gi != b.gi) return a.gi < b.gi;
                return a.ci < b.ci;
            };
            // nth_element + sort of the top-K: same result set as a full sort
            // under the strict total order, at O(n) + O(K log K).
            std::nth_element(all.begin(), all.begin() + K, all.end(), cmp);
            std::sort(all.begin(), all.begin() + K, cmp);
            std::vector<unsigned char> keep(off_acc, 0);
            for (size_t k = 0; k < K; ++k)
                keep[off[all[k].gi] + all[k].ci] = 1;
            for (size_t gi = 0; gi < groups.size(); ++gi)
            {
                std::vector<Match> &cands = groups[gi].cands;
                const unsigned char *kp = keep.data() + off[gi];
                size_t w = 0;
                for (size_t ci = 0; ci < cands.size(); ++ci)
                    if (kp[ci])
                        cands[w++] = std::move(cands[ci]);
                cands.resize(w);
            }
        }
    }

    // ---- Phase 2: intermediate pyramid refinement (global linear memories)
    // (refineIntermediate only updates and filters candidates, so a group that
    // was capped above can never exceed the cap again - no second cap needed.)
    if (pyramid_levels > 2)
    {
        PROF(t_inter, inter);
        parallel_for_items(static_cast<int>(groups.size()), [&](int a, int b)
        {
            for (int gi = a; gi < b; ++gi)
                refineIntermediate(lm_pyramid, sizes, threshold,
                                   (*groups[gi].tps)[groups[gi].template_id], groups[gi].cands, occl);
        });
    }

    // ---- Phase 3: level 0. Build full-resolution linear memories only over the union
    // of the local search windows of the surviving candidates. One patch is used when
    // the bounding box of all windows is much smaller than the image; when stray
    // candidates inflate that box, the windows are clustered into spatially connected
    // groups and each cluster gets its own patch. The whole image is built only when
    // even the clustered patches would not be much smaller than the image itself.
    LinearMemoryPyramid::value_type lm0 = lm_pyramid[0];
    Point tl0(0, 0);
    Size psize0 = source.size();

    bool any = false;
    for (size_t gi = 0; gi < groups.size(); ++gi)
        if (!groups[gi].cands.empty()) { any = true; break; }

    bool multi_refined = false;
    if (any)
    {
        PROF(t_l0b, l0build);
        for (size_t gi = 0; gi < groups.size(); ++gi)
            for (size_t k = 0; k < groups[gi].cands.size(); ++k)
            {
                const Match &c = groups[gi].cands[k]; (void)c;
                PROF_COUNT(cnt_l0_cands);
                PROF_DUMP(2, c.x * 2 + 1, c.y * 2 + 1, c.template_id, c.similarity,
                          (*groups[gi].tps)[c.template_id][0].tl_x,
                          (*groups[gi].tps)[c.template_id][0].tl_y);
            }
        const int border = 8 * T0;
        const int margin = 6; // quantization support radius (blur+sobel+vote) + 1
        int rx0 = INT_MAX, ry0 = INT_MAX, rx1 = INT_MIN, ry1 = INT_MIN;
        // Per-candidate level-0 search window (clamped candidate position plus the
        // refinement border and the quantization support margin). The clamping
        // matches refineLevel0() exactly, so a candidate whose window lies fully
        // inside a patch refines bit-identically there compared to the global build.
        struct CandWin { int gi; size_t ci; int x0, y0, x1, y1; };
        std::vector<CandWin> wins;
        for (size_t gi = 0; gi < groups.size(); ++gi)
        {
            const Group &g = groups[gi];
            const Template &tp0 = (*g.tps)[g.template_id][0];
            for (size_t ci = 0; ci < g.cands.size(); ++ci)
            {
                int x = g.cands[ci].x * 2 + 1;
                int y = g.cands[ci].y * 2 + 1;
                x = std::max(x, border);
                y = std::max(y, border);
                x = std::min(x, source.cols - tp0.width - border);
                y = std::min(y, source.rows - tp0.height - border);
                rx0 = std::min(rx0, x - border - margin);
                ry0 = std::min(ry0, y - border - margin);
                rx1 = std::max(rx1, x + border + tp0.width + T0 + margin);
                ry1 = std::max(ry1, y + border + tp0.height + T0 + margin);
                CandWin w;
                w.gi = static_cast<int>(gi);
                w.ci = ci;
                w.x0 = std::max(x - border - margin, 0);
                w.y0 = std::max(y - border - margin, 0);
                w.x1 = std::min(x + border + tp0.width + T0 + margin, source.cols);
                w.y1 = std::min(y + border + tp0.height + T0 + margin, source.rows);
                wins.push_back(w);
            }
        }
        rx0 = std::max(rx0, 0);
        ry0 = std::max(ry0, 0);
        rx1 = std::min(rx1, source.cols);
        ry1 = std::min(ry1, source.rows);

        const bool aligned_ok = (source.cols % 16 == 0) && (source.rows % 16 == 0);
        const long long region_area = long long(rx1 - rx0) * long long(ry1 - ry0);
        const long long full_area = long long(source.cols) * long long(source.rows);

        if (aligned_ok && region_area * 2 <= full_area)
        {
            // Patch origin/extent aligned to 16 keeps the T-phase and the SIMD
            // divisibility requirements satisfied.
            tl0.x = rx0 & ~15;
            tl0.y = ry0 & ~15;
            psize0.width = std::min((rx1 - tl0.x + 15) & ~15, source.cols - tl0.x);
            psize0.height = std::min((ry1 - tl0.y + 15) & ~15, source.rows - tl0.y);

            Mat patch = source(Rect(tl0, psize0));
            Mat patch_mask;
            if (!mask.empty())
                patch_mask = mask(Rect(tl0, psize0));
            LevelScratch &sc0 = g_level_scratch[0];
            Ptr<ColorGradientPyramid> q0;
            { PROF(tg0, l0_grad); q0 = modality->process(patch, patch_mask, &sc0.grad); }
            Mat &quantized = sc0.quantized.get(psize0, CV_8U);
            { PROF(tq0, l0_quant); q0->quantize(quantized); }
            // hysteresisGradient() zeroes the outer ring of the full image; reproduce
            // that wherever the real image border falls inside this patch.
            if (tl0.x == 0) quantized.col(0) = 0;
            if (tl0.y == 0) quantized.row(0) = 0;
            if (tl0.x + psize0.width == source.cols) quantized.col(psize0.width - 1) = 0;
            if (tl0.y + psize0.height == source.rows) quantized.row(psize0.height - 1) = 0;
            if (occl) zeroOutsideValid(quantized, tl0, 0, occl->valid);
            { PROF(tl0m, l0_lm); quantizedToLinearMemories(quantized, T0, lm0[0], &sc0); }
        }
        else
        {
            // Multi-patch attempt: cluster the candidate windows into spatially
            // connected groups on a coarse occupancy grid (a window marks every cell
            // it touches; a window belongs to the component containing its centre).
            // Marking and flood fill run in raster order, so the clustering is
            // deterministic.
            bool degenerate = false;
            for (size_t k = 0; k < wins.size(); ++k)
                if (wins[k].x1 <= wins[k].x0 || wins[k].y1 <= wins[k].y0)
                    degenerate = true;
            if (aligned_ok && !degenerate && !wins.empty())
            {
                const int CELL = 128;
                const int gw = (source.cols + CELL - 1) / CELL;
                const int gh = (source.rows + CELL - 1) / CELL;
                std::vector<unsigned char> marked(size_t(gw) * gh, 0);
                for (size_t k = 0; k < wins.size(); ++k)
                    for (int cy = wins[k].y0 / CELL; cy <= (wins[k].y1 - 1) / CELL; ++cy)
                        for (int cx = wins[k].x0 / CELL; cx <= (wins[k].x1 - 1) / CELL; ++cx)
                            marked[size_t(cy) * gw + cx] = 1;
                std::vector<int> comp(marked.size(), -1);
                int ncomp = 0;
                std::vector<int> todo;
                for (size_t i = 0; i < marked.size(); ++i)
                {
                    if (!marked[i] || comp[i] >= 0)
                        continue;
                    comp[i] = ncomp;
                    todo.push_back(static_cast<int>(i));
                    while (!todo.empty())
                    {
                        const int c = todo.back();
                        todo.pop_back();
                        const int cx = c % gw;
                        const int nb[4] = { c - gw, c + gw,
                                            cx > 0 ? c - 1 : -1,
                                            cx + 1 < gw ? c + 1 : -1 };
                        for (int k = 0; k < 4; ++k)
                            if (nb[k] >= 0 && nb[k] < static_cast<int>(comp.size()) &&
                                marked[nb[k]] && comp[nb[k]] < 0)
                            {
                                comp[nb[k]] = ncomp;
                                todo.push_back(nb[k]);
                            }
                    }
                    ++ncomp;
                }
                struct Job { int x0 = INT_MAX, y0 = INT_MAX, x1 = 0, y1 = 0;
                             std::vector<size_t> members; };
                std::vector<Job> jobs(ncomp);
                for (size_t k = 0; k < wins.size(); ++k)
                {
                    const CandWin &w = wins[k];
                    const int cid = comp[size_t((w.y0 + w.y1) / 2 / CELL) * gw +
                                         (w.x0 + w.x1) / 2 / CELL]; // >= 0: centre cell is marked
                    Job &j = jobs[cid];
                    j.x0 = std::min(j.x0, w.x0);
                    j.y0 = std::min(j.y0, w.y0);
                    j.x1 = std::max(j.x1, w.x1);
                    j.y1 = std::max(j.y1, w.y1);
                    j.members.push_back(k);
                }
                long long patch_area = 0;
                for (int c = 0; c < ncomp; ++c)
                {
                    Job &j = jobs[c];
                    j.x0 &= ~15;
                    j.y0 &= ~15;
                    j.x1 = std::min((j.x1 + 15) & ~15, source.cols);
                    j.y1 = std::min((j.y1 + 15) & ~15, source.rows);
                    patch_area += long long(j.x1 - j.x0) * long long(j.y1 - j.y0);
                }
                if (patch_area * 2 <= full_area)
                {
                    // Build and refine patch by patch. wins were enumerated group-major,
                    // so each job's members are contiguous per group; refineLevel0() is
                    // order-preserving (remove_if) and every survivor carries its
                    // original candidate index in origin_idx, so each group's candidates
                    // are rebuilt in the original order and the final sort/NMS order
                    // matches the single-patch path exactly.
                    std::vector<std::vector<std::pair<size_t, Match> > > surv(groups.size());
                    LevelScratch &sc0 = g_level_scratch[0];
                    for (int c = 0; c < ncomp; ++c)
                    {
                        const Job &j = jobs[c];
                        const Point tl(j.x0, j.y0);
                        const Size psz(j.x1 - j.x0, j.y1 - j.y0);
                        Mat patch = source(Rect(tl, psz));
                        Mat patch_mask;
                        if (!mask.empty())
                            patch_mask = mask(Rect(tl, psz));
                        Ptr<ColorGradientPyramid> q0;
                        { PROF(tmg, l0_grad); q0 = modality->process(patch, patch_mask, &sc0.grad); }
                        Mat &quantized = sc0.quantized.get(psz, CV_8U);
                        { PROF(tmq, l0_quant); q0->quantize(quantized); }
                        if (tl.x == 0) quantized.col(0) = 0;
                        if (tl.y == 0) quantized.row(0) = 0;
                        if (tl.x + psz.width == source.cols) quantized.col(psz.width - 1) = 0;
                        if (tl.y + psz.height == source.rows) quantized.row(psz.height - 1) = 0;
                        if (occl) zeroOutsideValid(quantized, tl, 0, occl->valid);
                        LinearMemories lmj(8); // quantizedToLinearMemories fills lm[0..7]
                        { PROF(tml, l0_lm); quantizedToLinearMemories(quantized, T0, lmj, &sc0); }
                        size_t mi = 0;
                        while (mi < j.members.size())
                        {
                            const int gi = wins[j.members[mi]].gi;
                            Group &g = groups[gi];
                            std::vector<Match> sub;
                            while (mi < j.members.size() && wins[j.members[mi]].gi == gi)
                            {
                                const CandWin &w = wins[j.members[mi]];
                                sub.push_back(g.cands[w.ci]);
                                sub.back().origin_idx = static_cast<int>(w.ci);
                                ++mi;
                            }
                            refineLevel0(lmj, sizes[0], psz, tl, threshold,
                                         (*g.tps)[g.template_id][0], sub, occl);
                            for (size_t s = 0; s < sub.size(); ++s)
                                surv[gi].push_back(std::make_pair(size_t(sub[s].origin_idx), sub[s]));
                        }
                    }
                    for (size_t gi = 0; gi < groups.size(); ++gi)
                    {
                        std::vector<std::pair<size_t, Match> > &v = surv[gi];
                        std::stable_sort(v.begin(), v.end(),
                                         [](const std::pair<size_t, Match> &a,
                                            const std::pair<size_t, Match> &b)
                                         { return a.first < b.first; });
                        std::vector<Match> &cands = groups[gi].cands;
                        cands.clear();
                        cands.reserve(v.size());
                        for (size_t s = 0; s < v.size(); ++s)
                            cands.push_back(std::move(v[s].second));
                    }
                    multi_refined = true;
                }
            }
            if (!multi_refined)
            {
                LevelScratch &sc0 = g_level_scratch[0];
                Ptr<ColorGradientPyramid> q0;
                { PROF(tfg, l0_grad); q0 = modality->process(source, mask, &sc0.grad); }
                Mat &quantized = sc0.quantized.get(source.size(), CV_8U);
                { PROF(tfq, l0_quant); q0->quantize(quantized); }
                if (occl) zeroOutsideValid(quantized, Point(0, 0), 0, occl->valid);
                { PROF(tfl, l0_lm); quantizedToLinearMemories(quantized, T0, lm0[0], &sc0); }
            }
        }
    }

    // ---- Phase 4: level-0 refinement (skipped when the multi-patch path already
    // refined every surviving candidate), then collect in the original order.
    // Groups are independent; each refineLevel0() call keeps its candidate order.
    if (!multi_refined)
    {
        PROF(t_l0r, l0ref);
        parallel_for_items(static_cast<int>(groups.size()), [&](int a, int b)
        {
            for (int gi = a; gi < b; ++gi)
            {
                Group &g = groups[gi];
                if (!g.cands.empty())
                    refineLevel0(lm0[0], sizes[0], psize0, tl0, threshold,
                                 (*g.tps)[g.template_id][0], g.cands, occl);
            }
        });
    }
    for (size_t gi = 0; gi < groups.size(); ++gi)
    {
        Group &g = groups[gi];
        matches.insert(matches.end(), g.cands.begin(), g.cands.end());
    }

    // Sort matches by similarity, and prune any duplicates introduced by pyramid refinement
    {
        PROF(t_sort, sortfin);
        std::sort(matches.begin(), matches.end());
        std::vector<Match>::iterator new_end = std::unique(matches.begin(), matches.end());
        matches.erase(new_end, matches.end());
    }

    // ICP SE(2) refinement (refine mode 2) is deliberately NOT done here:
    // match() returns every above-threshold match, before shm_find()'s NMS
    // merges the many neighbouring-angle candidates that hit one object, and
    // refining all of them costs tens of ms per find. shm_find() refines
    // only the matches it actually returns (see shm_api.cpp).
    return matches;
}

// Used to filter out weak matches
struct MatchPredicate
{
    MatchPredicate(float _threshold) : threshold(_threshold) {}
    bool operator()(const Match &m) { return m.similarity < threshold; }
    float threshold;
};

// Coarse full-image search for one template at the lowest pyramid level.
void Detector::coarseSearchTemplate(const LinearMemories &lowest_lm, Size lowest_size, int lowest_T,
                                    float threshold, const TemplatePyramid &tp,
                                    const std::string *class_id, int template_id,
                                    std::vector<Match> &candidates) const
{
    Mat similarities;
    int lowest_start = static_cast<int>(tp.size() - 1);
    int num_features = 0;

    {
        PROF(t_sim, coarse_sim);
        const Template &templ = tp[lowest_start];
        num_features += static_cast<int>(templ.features.size());

        if (templ.features.size() < 64){
            similarity_64(lowest_lm, templ, similarities, lowest_size, lowest_T);
            similarities.convertTo(similarities, CV_16U);
        }else if (templ.features.size() < 8192){
            similarity(lowest_lm, templ, similarities, lowest_size, lowest_T);
        }else{
            CV_Error(Error::StsBadArg, "feature size too large");
        }
    }

    // Find initial matches. Count first and reserve exactly: the coarse map is
    // tiny compared to the number of hits it can produce, and growing the
    // candidate vector geometrically would move Match objects
    // repeatedly for every template.
    PROF(t_scan, coarse_scan);
    // Gate as an integer compare: score(raw) = (raw*100.f)/(4*denom) is
    // non-decreasing in the raw sum (each feature contributes at most 4, so
    // raw is in [0, 4*num_features]), hence "score > threshold" is a threshold
    // on raw itself. raw_thr is found by binary search evaluating the original
    // float expression O(log) times; the per-pixel test then needs no float
    // arithmetic at all. Bit-identical: same predicate, same score expression
    // (denom == num_features unless occlusion tolerance is enabled).
    const int max_raw = 4 * num_features;
    const int denom = score_denom(num_features);
    const auto score_of = [denom](int v) { return (v * 100.f) / (4 * denom); };
    int raw_thr = max_raw + 1; // nothing passes unless some raw clears the gate
    {
        int lo = 0, hi = max_raw;
        while (lo <= hi)
        {
            const int mid = (lo + hi) / 2;
            if (score_of(mid) > threshold) { raw_thr = mid; hi = mid - 1; }
            else lo = mid + 1;
        }
    }
    int n_hits = 0;
    for (int r = 0; r < similarities.rows; ++r)
    {
        const ushort *row = similarities.ptr<ushort>(r);
        for (int c = 0; c < similarities.cols; ++c)
            if (row[c] >= raw_thr)
                ++n_hits;
    }
    if (n_hits > 0)
        candidates.reserve(candidates.size() + static_cast<size_t>(n_hits));

    for (int r = 0; r < similarities.rows; ++r)
    {
        ushort *row = similarities.ptr<ushort>(r);
        for (int c = 0; c < similarities.cols; ++c)
        {
            int raw_score = row[c];
            if (raw_score >= raw_thr)
            {
                float score = score_of(raw_score);
                int offset = lowest_T / 2 + (lowest_T % 2 - 1);
                int x = c * lowest_T + offset;
                int y = r * lowest_T + offset;
                candidates.push_back(Match(x, y, score, class_id, template_id));
            }
        }
    }
}

// March candidates up the pyramid from level lowest-1 down to level 1 (both have
// global linear memories). Level 0 is handled by refineLevel0().
void Detector::refineIntermediate(const LinearMemoryPyramid &lm_pyramid, const std::vector<Size> &sizes,
                                  float threshold, const TemplatePyramid &tp,
                                  std::vector<Match> &candidates, const OcclInfo *occl) const
{
    for (int l = pyramid_levels - 2; l >= 1; --l)
    {
        const std::vector<LinearMemories> &lms = lm_pyramid[l];
        int T = T_at_level[l];
        int start = static_cast<int>(l);
        Size size = sizes[l];
        int border = 8 * T;
        int offset = T / 2 + (T % 2 - 1);
        int max_x = size.width - tp[start].width - border;
        int max_y = size.height - tp[start].height - border;

        // True frame at this pyramid level (reduction factor 2 per level).
        Rect valid_l;
        if (occl)
            valid_l = Rect(occl->valid.x >> l, occl->valid.y >> l,
                           occl->valid.width >> l, occl->valid.height >> l);

        const Template &templ = tp[start];
        const int numFeatures = static_cast<int>(templ.features.size());
        if (numFeatures >= 8192)
            CV_Error(Error::StsBadArg, "feature size too large");
        alignas(32) ushort acc[256];
        for (int m = 0; m < (int)candidates.size(); ++m)
        {
            Match &match2 = candidates[m];
            int x = match2.x * 2 + 1; /// @todo Support other pyramid distance
            int y = match2.y * 2 + 1;

            // Require 8 (reduced) row/cols to the up/left
            x = std::max(x, border);
            y = std::max(y, border);

            // Require 8 (reduced) row/cols to the down/left, plus the template size
            x = std::min(x, max_x);
            y = std::min(y, max_y);

            // Compute local similarity map (stack buffer, no allocation)
            localSimilarity16(lms[0], templ, size, T, Point(x, y), acc);

            // Find best local adjustment (raw score order is identical to the
            // float similarity order, and strict > keeps the first on ties)
            int best_raw = 0, best_idx = -1;
            for (int q = 0; q < 256; ++q)
                if (acc[q] > best_raw) { best_raw = acc[q]; best_idx = q; }
            int best_r = -1, best_c = -1;
            float best_score = 0.f;
            if (best_idx >= 0)
            {
                best_r = best_idx >> 4;
                best_c = best_idx & 15;
                int denom = score_denom(numFeatures);
                if (occl)
                {
                    // Budget semantics: the denominator stays numFeatures -
                    // allowed (clipping beyond the budget lowers the score, it
                    // does not renormalize it away); poses with < 25% of the
                    // model inside the true frame are rejected outright.
                    const int vis = visibleFeatures(templ,
                        Point((x / T - 8 + best_c) * T, (y / T - 8 + best_r) * T), valid_l);
                    if (vis * 4 < numFeatures)
                        denom = 0;
                }
                best_score = denom > 0 ? (best_raw * 100.f) / (4 * denom) : 0.f;
            }
            // Update current match
            match2.similarity = best_score;
            match2.x = (x / T - 8 + best_c) * T + offset;
            match2.y = (y / T - 8 + best_r) * T + offset;
        }

        // Filter out any matches that drop below the similarity threshold
        std::vector<Match>::iterator new_end = std::remove_if(candidates.begin(), candidates.end(),
                                                              MatchPredicate(threshold));
        candidates.erase(new_end, candidates.end());
    }
}

// Full-resolution refinement of level-0 candidates. lm0 may cover the whole image
// (tl == (0,0), psize == gsize) or only a patch of it; in the patch case the template
// features and candidate centers are translated into patch coordinates. The patch
// origin is a multiple of T, so the linear-memory T-phase is preserved and the
// refinement result is bit-identical to the global computation.
void Detector::refineLevel0(const LinearMemories &lm0, Size gsize, Size psize, Point tl,
                            float threshold, const Template &tp0,
                            std::vector<Match> &candidates, const OcclInfo *occl) const
{
    const int T = T_at_level[0];

    // Feature coordinates are template-local (0..template size), and the candidate
    // center below is translated into patch coordinates, so localSimilarity16()
    // already lands every feature in patch coordinates. Translating the features by
    // -tl as well would double-subtract the patch origin and score every patch
    // candidate at a shifted position (this was the multi-patch recall bug).
    const Template &templ = tp0;

    int border = 8 * T;
    int offset = T / 2 + (T % 2 - 1);
    int max_x = gsize.width - templ.width - border;
    int max_y = gsize.height - templ.height - border;

    const int numFeatures = static_cast<int>(templ.features.size());
    if (numFeatures >= 8192)
        CV_Error(Error::StsBadArg, "feature size too large");
    alignas(32) ushort acc[256];
    for (size_t m = 0; m < candidates.size(); ++m)
    {
        Match &match2 = candidates[m];
        int x = match2.x * 2 + 1; /// @todo Support other pyramid distance
        int y = match2.y * 2 + 1;

        // Require 8 (reduced) row/cols to the up/left
        x = std::max(x, border);
        y = std::max(y, border);

        // Require 8 (reduced) row/cols to the down/left, plus the template size
        x = std::min(x, max_x);
        y = std::min(y, max_y);

        int xl = x - tl.x;
        int yl = y - tl.y;

        localSimilarity16(lm0, templ, psize, T, Point(xl, yl), acc);

        // Find best local adjustment
        int best_raw = 0, best_idx = -1;
        for (int q = 0; q < 256; ++q)
            if (acc[q] > best_raw) { best_raw = acc[q]; best_idx = q; }
        int best_r = -1, best_c = -1;
        float best_score = 0.f;
        if (best_idx >= 0)
        {
            best_r = best_idx >> 4;
            best_c = best_idx & 15;
            int denom = score_denom(numFeatures);
            if (occl)
            {
                // Budget semantics (see refineIntermediate): the pose origin
                // in full scene coordinates is (xl/T - 8 + best_c)*T + tl.
                const Point org((xl / T - 8 + best_c) * T + tl.x, (yl / T - 8 + best_r) * T + tl.y);
                const int vis = visibleFeatures(templ, org, occl->valid);
                if (vis * 4 < numFeatures)
                    denom = 0;
            }
            best_score = denom > 0 ? (best_raw * 100.f) / (4 * denom) : 0.f;
        }
        // Update current match (translate back to image coordinates)
        match2.similarity = best_score;
        match2.x = (xl / T - 8 + best_c) * T + offset + tl.x;
        match2.y = (yl / T - 8 + best_r) * T + offset + tl.y;

        // Sub-pixel centre: fit a parabola to the response surface around the
        // integer peak along each axis and take the vertex. The similarity grid
        // is sampled on a T-pixel lattice, so the vertex lies within +/-T/2 px.
        // Guarded to genuine concave peaks; flat/edge cases keep the integer pos.
        match2.dx = 0.f;
        match2.dy = 0.f;
        if (refine_mode_ >= 1 && subpixel_estimator_ == 1 &&
            best_r >= 2 && best_r <= 13 && best_c >= 2 && best_c <= 13)
        {
            // Pedestal-subtracted centroid of the 5x5 window around the peak
            // (see setSubpixelEstimator). Integer sums -> exact and
            // deterministic; the pedestal estimate is the window mean, so a
            // symmetric response yields an unbiased centre regardless of
            // spread (the 3-point parabola is spread-biased).
            long long sw = 0, sx = 0, sy = 0;
            long long sum = 0;
            for (int r = best_r - 2; r <= best_r + 2; ++r)
                for (int c = best_c - 2; c <= best_c + 2; ++c)
                    sum += acc[r * 16 + c];
            const long long ped = (sum + 12) / 25; // window mean = pedestal estimate
            for (int r = best_r - 2; r <= best_r + 2; ++r)
                for (int c = best_c - 2; c <= best_c + 2; ++c)
                {
                    const long long w = static_cast<long long>(acc[r * 16 + c]) - ped;
                    if (w <= 0)
                        continue;
                    sw += w;
                    sx += w * (c - best_c);
                    sy += w * (r - best_r);
                }
            if (sw > 0)
            {
                const float half = 0.5f * T;
                const float ddx = (static_cast<float>(sx) / static_cast<float>(sw)) * static_cast<float>(T);
                const float ddy = (static_cast<float>(sy) / static_cast<float>(sw)) * static_cast<float>(T);
                match2.dx = std::max(-half, std::min(half, ddx));
                match2.dy = std::max(-half, std::min(half, ddy));
            }
        }
        else if (refine_mode_ >= 1 && best_r > 0 && best_r < 15 &&
            best_c > 0 && best_c < 15)
        {
            const ushort *pc = acc + best_r * 16;
            float ym = float(pc[best_c - 1]), y0 = float(pc[best_c]), yp = float(pc[best_c + 1]);
            float denom_x = ym - 2.f * y0 + yp;
            if (denom_x < -1e-3f)
            {
                float d = 0.5f * (ym - yp) / denom_x;
                match2.dx = std::max(-0.5f, std::min(0.5f, d)) * T;
            }
            const ushort *rm_up = acc + (best_r - 1) * 16;
            const ushort *rm_dn = acc + (best_r + 1) * 16;
            float z0 = float(rm_up[best_c]), z1 = y0, z2 = float(rm_dn[best_c]);
            float denom_y = z0 - 2.f * z1 + z2;
            if (denom_y < -1e-3f)
            {
                float d = 0.5f * (z0 - z2) / denom_y;
                match2.dy = std::max(-0.5f, std::min(0.5f, d)) * T;
            }
        }
    }

    // Filter out any matches that drop below the similarity threshold
    std::vector<Match>::iterator new_end = std::remove_if(candidates.begin(), candidates.end(),
                                                          MatchPredicate(threshold));
    candidates.erase(new_end, candidates.end());
}

int Detector::addTemplate(const Mat source, const std::string &class_id,
                          const Mat &object_mask, int num_features)
{
    std::vector<TemplatePyramid> &template_pyramids = class_templates[class_id];
    int template_id = static_cast<int>(template_pyramids.size());

    TemplatePyramid tp;
    tp.resize(pyramid_levels);

    {
        // Extract a template at each pyramid level
        Ptr<ColorGradientPyramid> qp = modality->process(source, object_mask);

        if(num_features > 0)
        qp->num_features = num_features;

        for (int l = 0; l < pyramid_levels; ++l)
        {
            /// @todo Could do mask subsampling here instead of in pyrDown()
            if (l > 0)
                qp->pyrDown();

            bool success = qp->extractTemplate(tp[l]);
            if (!success)
                return -1;
        }
    }

    //    Rect bb =
    cropTemplates(tp);

    /// @todo Can probably avoid a copy of tp here with swap
    template_pyramids.push_back(tp);
    return template_id;
}

// Multi-sample training with cross-sample feature voting (Task E: automatic contour
// pruning). `sources`/`masks` are N aligned crops of the same object in a common frame
// (same size, object at the same pose). A feature is kept only if it appears (within a
// small spatial cell) in at least `min_support` of the N samples: features driven by
// reflections, shadows or noise land on different pixels in different samples and are
// dropped, while stable object-boundary features survive. Fully deterministic — fixed
// sort order, integer counts, no RNG — so training the same samples twice yields
// byte-identical templates.
int Detector::addTemplateMulti(const std::vector<cv::Mat> &sources,
                               const std::string &class_id,
                               const std::vector<cv::Mat> &masks,
                               int num_features, int min_support)
{
    const int N = static_cast<int>(sources.size());
    CV_Assert(N > 0);
    CV_Assert(masks.empty() || static_cast<int>(masks.size()) == N);
    const int K = std::max(1, std::min(N, min_support));

    std::vector<TemplatePyramid> &template_pyramids = class_templates[class_id];
    int template_id = static_cast<int>(template_pyramids.size());

    TemplatePyramid tp;
    tp.resize(pyramid_levels);

    for (int l = 0; l < pyramid_levels; ++l)
    {
        // 1. Extract the scattered feature set each sample contributes at this level.
        struct VF { int x, y, sample, label; float theta; };
        std::vector<VF> all;
        for (int s = 0; s < N; ++s)
        {
            cv::Mat m = masks.empty() ? cv::Mat() : masks[s];
            Ptr<ColorGradientPyramid> qp = modality->process(sources[s], m);
            for (int k = 0; k < l; ++k)
                qp->pyrDown();
            Template tmp;
            if (!qp->extractTemplate(tmp))
                continue; // this sample has no usable gradient here; contributes no votes
            for (const Feature &f : tmp.features)
                all.push_back(VF{ f.x, f.y, s, f.label, f.theta });
        }

        // 2. Fixed order so clustering and tie-breaks are deterministic.
        std::sort(all.begin(), all.end(), [](const VF &a, const VF &b) {
            if (a.y != b.y) return a.y < b.y;
            if (a.x != b.x) return a.x < b.x;
            return a.sample < b.sample;
        });

        // 3. Leader clustering within a d-pixel cell (Chebyshev). d grows with the
        //    pyramid level so coarser levels tolerate coarser positional disagreement.
        const int d = (1 << l);
        struct Cluster {
            int seed_x, seed_y, n;
            long sx, sy;
            std::vector<int> samples, labels;
            std::vector<float> thetas;
        };
        std::vector<Cluster> clusters;
        for (const VF &f : all)
        {
            bool joined = false;
            for (Cluster &c : clusters)
            {
                if (std::abs(f.x - c.seed_x) <= d && std::abs(f.y - c.seed_y) <= d)
                {
                    c.n++; c.sx += f.x; c.sy += f.y;
                    c.samples.push_back(f.sample);
                    c.labels.push_back(f.label);
                    c.thetas.push_back(f.theta);
                    joined = true;
                    break;
                }
            }
            if (!joined)
            {
                Cluster c;
                c.seed_x = f.x; c.seed_y = f.y; c.n = 1; c.sx = f.x; c.sy = f.y;
                c.samples.push_back(f.sample);
                c.labels.push_back(f.label);
                c.thetas.push_back(f.theta);
                clusters.push_back(c);
            }
        }

        // 4. Keep clusters supported by >= K distinct samples; build the representative.
        struct Kept { int x, y, label, support; float theta; };
        std::vector<Kept> kept;
        for (const Cluster &c : clusters)
        {
            std::vector<int> sm = c.samples;
            std::sort(sm.begin(), sm.end());
            sm.erase(std::unique(sm.begin(), sm.end()), sm.end());
            const int support = static_cast<int>(sm.size());
            if (support < K)
                continue;

            int hist[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            for (int lab : c.labels)
                hist[lab & 7]++;
            int best_lab = 0;
            for (int b = 1; b < 8; ++b)
                if (hist[b] > hist[best_lab]) best_lab = b;

            // Circular mean orientation over the members carrying the majority label.
            double cs = 0.0, sn = 0.0;
            int cnt = 0;
            for (size_t i = 0; i < c.labels.size(); ++i)
            {
                if ((c.labels[i] & 7) == best_lab)
                {
                    const double rad = c.thetas[i] * CV_PI / 180.0;
                    cs += std::cos(rad);
                    sn += std::sin(rad);
                    ++cnt;
                }
            }
            float theta = 0.f;
            if (cnt > 0)
            {
                theta = static_cast<float>(std::atan2(sn, cs) * 180.0 / CV_PI);
                if (theta < 0.f) theta += 360.f;
            }

            Kept kf;
            kf.x = static_cast<int>(c.sx / c.n + 0.5);
            kf.y = static_cast<int>(c.sy / c.n + 0.5);
            kf.label = best_lab;
            kf.support = support;
            kf.theta = theta;
            kept.push_back(kf);
        }

        // 5. Prefer high-support features; cap at num_features.
        std::sort(kept.begin(), kept.end(), [](const Kept &a, const Kept &b) {
            if (a.support != b.support) return a.support > b.support;
            if (a.y != b.y) return a.y < b.y;
            return a.x < b.x;
        });
        Template &templ = tp[l];
        const int take = num_features > 0
                             ? std::min<int>(num_features, static_cast<int>(kept.size()))
                             : static_cast<int>(kept.size());
        for (int i = 0; i < take; ++i)
        {
            Feature f;
            f.x = kept[i].x;
            f.y = kept[i].y;
            f.label = kept[i].label;
            f.theta = kept[i].theta;
            templ.features.push_back(f);
        }
        templ.width = templ.height = -1; // match extractTemplate's convention
        templ.pyramid_level = l;
    }

    if (tp[0].features.empty())
        return -1; // nothing stable at full resolution

    cropTemplates(tp);
    template_pyramids.push_back(tp);
    return template_id;
}

static cv::Point2f rotate2d(const cv::Point2f inPoint, const double angRad)
{
    cv::Point2f outPoint;
    //CW rotation
    outPoint.x = std::cos(angRad)*inPoint.x - std::sin(angRad)*inPoint.y;
    outPoint.y = std::sin(angRad)*inPoint.x + std::cos(angRad)*inPoint.y;
    return outPoint;
}

static cv::Point2f rotatePoint(const cv::Point2f inPoint, const cv::Point2f center, const double angRad)
{
    return rotate2d(inPoint - center, angRad) + center;
}

int Detector::addTemplate_rotate(const string &class_id, int zero_id,
                                 float theta, cv::Point2f center)
{
    std::vector<TemplatePyramid> &template_pyramids = class_templates[class_id];
    int template_id = static_cast<int>(template_pyramids.size());

    const auto& to_rotate_tp = template_pyramids[zero_id];

    TemplatePyramid tp;
    tp.resize(pyramid_levels);

    for (int l = 0; l < pyramid_levels; ++l)
    {
        if(l>0) center /= 2;

        for(auto& f: to_rotate_tp[l].features){
            Point2f p;
            p.x = f.x + to_rotate_tp[l].tl_x;
            p.y = f.y + to_rotate_tp[l].tl_y;
            Point2f p_rot = rotatePoint(p, center, -theta/180*CV_PI);

            Feature f_new;
            f_new.x = int(p_rot.x + 0.5f);
            f_new.y = int(p_rot.y + 0.5f);

            f_new.theta = f.theta - theta;
            while(f_new.theta > 360) f_new.theta -= 360;
            while(f_new.theta < 0) f_new.theta += 360;

            f_new.label = int(f_new.theta * 16 / 360 + 0.5f);
            f_new.label &= 7;


            tp[l].features.push_back(f_new);
            if (l == 0)
                tp[0].feats_f.push_back(Point2f(p_rot.x, p_rot.y)); // pre-rounding exact point
        }
        tp[l].pyramid_level = l;
    }

    cropTemplates(tp);

    template_pyramids.push_back(tp);
    return template_id;
}
const std::vector<Template> &Detector::getTemplates(const std::string &class_id, int template_id) const
{
    TemplatesMap::const_iterator i = class_templates.find(class_id);
    CV_Assert(i != class_templates.end());
    CV_Assert(i->second.size() > size_t(template_id));
    return i->second[template_id];
}

int Detector::numTemplates() const
{
    int ret = 0;
    TemplatesMap::const_iterator i = class_templates.begin(), iend = class_templates.end();
    for (; i != iend; ++i)
        ret += static_cast<int>(i->second.size());
    return ret;
}

int Detector::numTemplates(const std::string &class_id) const
{
    TemplatesMap::const_iterator i = class_templates.find(class_id);
    if (i == class_templates.end())
        return 0;
    return static_cast<int>(i->second.size());
}

std::vector<std::string> Detector::classIds() const
{
    std::vector<std::string> ids;
    TemplatesMap::const_iterator i = class_templates.begin(), iend = class_templates.end();
    for (; i != iend; ++i)
    {
        ids.push_back(i->first);
    }

    return ids;
}

void Detector::read(const FileNode &fn)
{
    class_templates.clear();
    pyramid_levels = fn["pyramid_levels"];
    fn["T"] >> T_at_level;

    modality = makePtr<ColorGradient>();
}

void Detector::write(FileStorage &fs) const
{
    fs << "pyramid_levels" << pyramid_levels;
    fs << "T" << T_at_level;

    modality->write(fs);
}

std::string Detector::readClass(const FileNode &fn, const std::string &class_id_override)
{
    // Detector should not already have this class
    String class_id;
    if (class_id_override.empty())
    {
        String class_id_tmp = fn["class_id"];
        CV_Assert(class_templates.find(class_id_tmp) == class_templates.end());
        class_id = class_id_tmp;
    }
    else
    {
        class_id = class_id_override;
    }

    TemplatesMap::value_type v(class_id, std::vector<TemplatePyramid>());
    std::vector<TemplatePyramid> &tps = v.second;
    int expected_id = 0;

    FileNode tps_fn = fn["template_pyramids"];
    tps.resize(tps_fn.size());
    FileNodeIterator tps_it = tps_fn.begin(), tps_it_end = tps_fn.end();
    for (; tps_it != tps_it_end; ++tps_it, ++expected_id)
    {
        int template_id = (*tps_it)["template_id"];
        CV_Assert(template_id == expected_id);
        FileNode templates_fn = (*tps_it)["templates"];
        tps[template_id].resize(templates_fn.size());

        FileNodeIterator templ_it = templates_fn.begin(), templ_it_end = templates_fn.end();
        int idx = 0;
        for (; templ_it != templ_it_end; ++templ_it)
        {
            tps[template_id][idx++].read(*templ_it);
        }
    }

    class_templates.insert(v);
    return class_id;
}

void Detector::writeClass(const std::string &class_id, FileStorage &fs) const
{
    TemplatesMap::const_iterator it = class_templates.find(class_id);
    CV_Assert(it != class_templates.end());
    const std::vector<TemplatePyramid> &tps = it->second;

    fs << "class_id" << it->first;
    fs << "pyramid_levels" << pyramid_levels;
    fs << "template_pyramids"
       << "[";
    for (size_t i = 0; i < tps.size(); ++i)
    {
        const TemplatePyramid &tp = tps[i];
        fs << "{";
        fs << "template_id" << int(i); //TODO is this cast correct? won't be good if rolls over...
        fs << "templates"
           << "[";
        for (size_t j = 0; j < tp.size(); ++j)
        {
            fs << "{";
            tp[j].write(fs);
            fs << "}"; // current template
        }
        fs << "]"; // templates
        fs << "}"; // current pyramid
    }
    fs << "]"; // pyramids
}

void Detector::readClasses(const std::vector<std::string> &class_ids,
                           const std::string &format)
{
    for (size_t i = 0; i < class_ids.size(); ++i)
    {
        const String &class_id = class_ids[i];
        String filename = cv::format(format.c_str(), class_id.c_str());
        FileStorage fs(filename, FileStorage::READ);
        readClass(fs.root());
    }
}

void Detector::writeClasses(const std::string &format) const
{
    TemplatesMap::const_iterator it = class_templates.begin(), it_end = class_templates.end();
    for (; it != it_end; ++it)
    {
        const String &class_id = it->first;
        String filename = cv::format(format.c_str(), class_id.c_str());
        FileStorage fs(filename, FileStorage::WRITE);
        writeClass(class_id, fs);
    }
}

} // namespace line2Dup
