#ifndef CXXLINEMOD_H
#define CXXLINEMOD_H
#include <opencv2/core/core.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/highgui/highgui.hpp>
#include <map>

#include "mipp.h"  // for SIMD in different platforms
#include "scratch_pool.h"  // per-thread reusable buffers (match path)

namespace line2Dup
{

struct Feature
{
    int x;
    int y;
    int label;
    float theta;

    void read(const cv::FileNode &fn);
    void write(cv::FileStorage &fs) const;

    Feature() : x(0), y(0), label(0), theta(0.f) {}
    Feature(int x, int y, int label);
};
inline Feature::Feature(int _x, int _y, int _label) : x(_x), y(_y), label(_label) {}

struct Template
{
    int width;
    int height;
    int tl_x;
    int tl_y;
    int pyramid_level;
    std::vector<Feature> features;
    // Exact (float) level-0 feature positions for ROTATED variants
    // (addTemplate_rotate): the int features carry up to 0.5 px of per-point
    // rounding from rotating, and ICP fits against those. feats_f keeps the
    // pre-rounding positions so an opt-in ICP can fit the exact model.
    // Empty = use the int features (zero-angle variants: extraction is
    // integer, so the int points ARE the exact points). Same order as
    // features; serialized in the model file when present.
    std::vector<cv::Point2f> feats_f;

    void read(const cv::FileNode &fn);
    void write(cv::FileStorage &fs) const;
};

class ColorGradientPyramid
{
public:
    ColorGradientPyramid(const cv::Mat &src, const cv::Mat &mask,
                                             float weak_threshold, size_t num_features,
                                             float strong_threshold,
                                             int nms_kernel_size = 5,
                                             GradScratch *gs = nullptr);

    void quantize(cv::Mat &dst) const;

    bool extractTemplate(Template &templ) const;

    void pyrDown();

public:
    void update();
    /// Candidate feature with a score
    struct Candidate
    {
        Candidate(int x, int y, int label, float score);

        /// Sort candidates with high score to the front
        bool operator<(const Candidate &rhs) const
        {
            return score > rhs.score;
        }

        Feature f;
        float score;
    };

    cv::Mat src;
    cv::Mat mask;

    int pyramid_level;
    cv::Mat angle;
    cv::Mat magnitude;
    cv::Mat angle_ori;

    float weak_threshold;
    size_t num_features;
    float strong_threshold;
    int nms_kernel_size; // non-maximum-suppression kernel for candidate spacing (odd, default 5)
    GradScratch *gs_; // pooled buffers for update(); null = fresh allocations (training)
    static bool selectScatteredFeatures(const std::vector<Candidate> &candidates,
                                                                            std::vector<Feature> &features,
                                                                            size_t num_features, float distance);
};
inline ColorGradientPyramid::Candidate::Candidate(int x, int y, int label, float _score) : f(x, y, label), score(_score) {}

class ColorGradient
{
public:
    ColorGradient();
    ColorGradient(float weak_threshold, size_t num_features, float strong_threshold,
                  int nms_kernel_size = 5);

    std::string name() const;

    float weak_threshold;
    size_t num_features;
    float strong_threshold;
    int nms_kernel_size; // see ColorGradientPyramid::nms_kernel_size
    void read(const cv::FileNode &fn);
    void write(cv::FileStorage &fs) const;

    cv::Ptr<ColorGradientPyramid> process(const cv::Mat src, const cv::Mat &mask = cv::Mat(),
                                          GradScratch *gs = nullptr) const
    {
        return cv::makePtr<ColorGradientPyramid>(src, mask, weak_threshold, num_features, strong_threshold,
                                                 nms_kernel_size, gs);
    }
};

struct Match
{
    Match()
    {
    }

    Match(int x, int y, float similarity, const std::string *class_id, int template_id);

    /// Sort matches with high similarity to the front
    bool operator<(const Match &rhs) const
    {
        // Secondarily sort on template_id for the sake of duplicate removal
        if (similarity != rhs.similarity)
            return similarity > rhs.similarity;
        else
            return template_id < rhs.template_id;
    }

    // Pointer equality is string equality here: every Match of a class points at
    // the same class_templates map key (see the class_id member), and map keys
    // are unique, so two matches of the same class always compare equal.
    bool operator==(const Match &rhs) const
    {
        return x == rhs.x && y == rhs.y && similarity == rhs.similarity && class_id == rhs.class_id;
    }

    int x;
    int y;
    // Sub-pixel offset (in pixels) from the integer (x,y) peak, filled in by
    // Detector::match() only when sub-pixel refinement is enabled; otherwise 0.
    // The refined centre is (x + dx, y + dy).
    float dx = 0.f;
    float dy = 0.f;
    // Angle correction (degrees) applied by ICP in template frame; 0 unless
    // refine mode 2 accepted. Not part of operator== (dedup runs before ICP).
    float dangle = 0.f;
    float similarity;
    // Pointer to the class-name KEY inside Detector::class_templates (a
    // std::map: keys are stable for the model's lifetime). Deliberately not a
    // std::string: hot candidate vectors hold millions of Match objects and
    // each string copy/dtor was pure memory traffic; the pointer keeps Match
    // trivially copyable (40 B). Valid for any Match produced by match(); the
    // pointee outlives the find() call that produced it (the class stays in
    // the detector while shm_find consumes the results).
    const std::string *class_id = nullptr;
    int template_id;
    // Internal bookkeeping for multi-patch level-0 refinement: the candidate's index
    // in its group's list before refinement, so survivors can be merged back in the
    // original order. Never serialized, not part of operator==/operator<.
    int origin_idx = -1;
};

inline Match::Match(int _x, int _y, float _similarity, const std::string *_class_id, int _template_id)
        : x(_x), y(_y), similarity(_similarity), class_id(_class_id), template_id(_template_id)
{
}

/**
 * \brief Occlusion-tolerance context for one match() call (see Detector::setOcclusion).
 *
 * `valid` is the TRUE scene rectangle inside the (padded) image passed to
 * match(): the caller pads the scene so out-of-frame poses can be evaluated,
 * and `valid` marks where real image data actually is. At each refined pose
 * the score denominator stays 4*(numFeatures - allowed) with allowed =
 * numFeatures * percent / 100 (a fixed budget: features clipped by the frame
 * beyond the budget lower the score, they do not renormalize it), but poses
 * with less than 25% of the model features inside `valid` score 0 - too
 * little of the part is present to trust. Null = no frame guard (bit-identical
 * when occlusion is 0).
 */
struct OcclInfo
{
    cv::Rect valid; // true frame inside the padded scene, full-resolution coords
};

/**
 * \brief Set the number of threads used internally by match() for per-image work
 * (gradient quantization, response maps). Clamped to [1, hardware_concurrency].
 * Process-wide setting; thread-safe to call, but call it before starting finds.
 */
void setParallelism(int n);
int getParallelism();

class Detector
{
public:
    /**
         * \brief Empty constructor, initialize with read().
         */
    Detector();

    Detector(std::vector<int> T);
    Detector(int num_features, std::vector<int> T, float weak_thresh = 30.0f, float strong_thresh = 60.0f);

    std::vector<Match> match(cv::Mat sources, float threshold,
                                                     const std::vector<std::string> &class_ids = std::vector<std::string>(),
                                                     const cv::Mat masks = cv::Mat(),
                                                     const OcclInfo *occl = nullptr) const;

    int addTemplate(const cv::Mat sources, const std::string &class_id,
                                    const cv::Mat &object_mask, int num_features = 0);

    /**
     * \brief Train one template from N aligned samples of the same object by voting
     * the per-sample feature sets across samples (automatic contour pruning). A
     * feature survives only if it appears in at least \p min_support of the N
     * samples, so reflection/shadow/noise-driven features (which land on different
     * pixels per sample) are dropped. Deterministic. \p sources are pre-aligned to a
     * common frame; \p masks may be empty (whole object) or one mask per source.
     */
    int addTemplateMulti(const std::vector<cv::Mat> &sources, const std::string &class_id,
                         const std::vector<cv::Mat> &masks, int num_features, int min_support);

    int addTemplate_rotate(const std::string &class_id, int zero_id, float theta, cv::Point2f center);

    const cv::Ptr<ColorGradient> &getModalities() const { return modality; }

    int getT(int pyramid_level) const { return T_at_level[pyramid_level]; }

    int pyramidLevels() const { return pyramid_levels; }

    /**
     * \brief Configure the pyramid before training. depth 2 (default, T={4,8})
     * or 3 (T={4,8,16}). Only valid while no templates are trained (templates
     * embed the pyramid depth). Depth 3 only pays off when the template is
     * small relative to the scene; for large templates the extra coarse level
     * scores too noisily to help.
     */
    void setPyramidDepth(int depth);

    /**
     * \brief HALCON-style automatic pyramid depth: inspect how many features the
     * template still yields at each pyramid level and return the deepest searched
     * level that keeps at least \p min_points model points. depth 3 searches at
     * level 2 (1/4 res); if level 2 has < min_points features, return 2. Never
     * returns below 2. \p source is the (already padded/warped) base template.
     */
    int inspectPyramidDepth(const cv::Mat &source, const cv::Mat &mask,
                            int num_features, int min_points) const;

    /**
     * \brief Enable sub-pixel refinement of the reported centre. After the
     * integer peak is found at full resolution, a parabola is fitted to the
     * response surface around it to estimate a continuous position offset
     * (Match::dx/dy). Position-only: angle/scale remain at the trained template
     * resolution. Off by default (results stay integer, bit-identical).
     *
     * Compatibility shim for setRefineMode(): true == mode 1, false == mode 0.
     */
    void setSubpixel(bool enable) { refine_mode_ = enable ? 1 : 0; }
    bool subpixel() const { return refine_mode_ >= 1; }

    /**
     * \brief Select the final-pose refinement mode for every match.
     * 0 = off (integer peak only, default; bit-identical to the original
     * detector). 1 = parabolic sub-pixel position fit (Match::dx/dy).
     * 2 = parabolic fit plus point-to-line ICP SE(2) refinement of position
     * and angle (Match::dx/dy/dangle); angle stays bounded to +/-3 degrees
     * and rejected refinements fall back to the mode-1 result.
     * Per-instance, not serialized; does not affect scores.
     */
    void setRefineMode(int mode) { refine_mode_ = mode; }
    int refineMode() const { return refine_mode_; }

    /**
     * \brief Sub-pixel position estimator for the level-0 peak (opt-in,
     * default 0 = parabola = bit-identical behaviour).
     *
     * mode 0: parabola through the 3 response samples at stride T around the
     * peak. On a response wider than the lattice (blurred or rounded parts)
     * the 3-point vertex is biased: measured per-angle systematic bias of
     * 1.38 px on the DS6 self-rotation set (exact GT).
     * mode 1: pedestal-subtracted centroid of the 5x5 response window around
     * the peak. For any symmetric response the centroid is unbiased regardless
     * of spread, and it costs only integer adds on the already-computed
     * similarity map (no extra similarity evaluations, unlike a fine rescan).
     * Falls back to the parabola estimate when the 5x5 window is not strictly
     * interior to the response map.
     *
     * Affects refine modes 1 and 2 (the ICP seed); never the score.
     */
    void setSubpixelEstimator(int mode) { subpixel_estimator_ = mode == 1 ? 1 : 0; }

    /**
     * \brief Relax the score gate of the coarse search at the lowest pyramid
     * level only (opt-in, default 1.0 = full threshold everywhere). The
     * relaxation can only ADD candidates early; every returned match still
     * passes the full threshold at level 0.
     */
    void setCoarseScoreFactor(float f) { coarse_score_factor_ = f; }

    /**
     * \brief Keep at most this many highest-scoring candidates per template after
     * the coarse search and after intermediate refinement (HALCON-style funnel
     * narrowing; opt-in, default 0 = unlimited = unchanged behavior). Bounds the
     * per-candidate cost of intermediate and level-0 refinement on wide-angle
     * models, and shrinks the level-0 patch region. Risk: a true match whose
     * coarse score is not in the top-K of its own template is dropped before
     * refinement; K >= 16 is safe in practice because the true match dominates
     * its own angle template.
     */
    void setMaxCandidatesPerTemplate(int k) { max_cands_per_template_ = k < 0 ? 0 : k; }

    /**
     * \brief Global candidate budget (opt-in, default 0 = unlimited = bit-identical).
     *
     * After the per-template caps, keep only the K highest-scoring coarse
     * candidates across ALL templates (all angle/scale variants together) and
     * refine only those. The per-template cap bounds each variant's flood but
     * not the total: under occlusion the reduced score denominator lets
     * millions of positions through the coarse gate in aggregate (measured
     * 1.57 M level-0 candidates at Pattern03 50%/thr 30), and level-0 refine
     * is 62% of the find time. This is the lever that bounds that total.
     *
     * Determinism: the kept set is defined by a strict total order
     * (score descending, then group index, then raster index), so it is
     * independent of the selection algorithm and of thread scheduling; the
     * survivors keep their per-group raster order for every later phase.
     *
     * Risk: a true match whose coarse score is outside the global top-K is
     * dropped before refinement. Measured recall-vs-K on Pattern03 (all 8
     * scenes, 50% occlusion, thr 30): the ground-truth pose's coarse rank is
     * 0-1 in 7 scenes and 138 in the hardest (72.8% occluded), so K = 512
     * carries a 3.7x margin over the worst observed rank. See
     * docs/review/experiments/002_candidate_flood_profile.md.
     */
    void setMaxCandidatesGlobal(int k) { max_cands_global_ = k < 0 ? 0 : k; }

    /**
     * \brief Occlusion tolerance (opt-in, default 0 = bit-identical behavior).
     *
     * Up to this percent of the model's features may be missing (hidden by
     * another object, or outside the scene) while the pose is still scored as
     * if only the remaining features existed: the score denominator becomes
     * 4*(numFeatures - allowed) instead of 4*numFeatures, so a pose where the
     * visible features match perfectly scores 100 even when heavily occluded.
     * Raw scores above 100 are NOT capped inside the detector (ordering is
     * preserved); the API layer clamps reported scores to 100.
     *
     * The caller (shm_api) must pad the scene so poses whose template bounding
     * box extends beyond the frame are evaluated at all; features landing in
     * the padding contribute little credit (the padding replicates the border
     * content, see shm_find). When match() is given an OcclInfo (see there),
     * poses with < 25% of the model inside the true frame score 0.
     *
     * Cost: renormalization lowers the bar for EVERY pose, so false-positive
     * pressure rises with the percent; pair it with a higher score threshold.
     */
    void setOcclusion(int percent) { occlusion_ = percent < 0 ? 0 : (percent > 75 ? 75 : percent); }
    int occlusion() const { return occlusion_; }

    /**
     * \brief Override the gradient-magnitude thresholds used at training time
     * (squared-gradient units: a feature survives when magnitude = dx^2+dy^2 >
     * strong^2, and the orientation quantization uses weak^2). Used by the
     * automatic contrast estimator; the default 30/60 is otherwise unchanged.
     */
    void setThresholds(float weak, float strong)
    {
        modality->weak_threshold = weak;
        modality->strong_threshold = strong;
    }

    /**
      * \brief Override the strong-gradient threshold and the candidate non-maximum
      * suppression kernel used when extracting template features (training time
      * only; does not affect matching or already-trained templates). Lowering
      * strong (default 60) admits weaker features from low-contrast parts; a
      * smaller odd nms kernel (default 5) spaces them more densely, raising the
      * feature count and the achievable score. 0 keeps the current value.
      */
    void setFeatureSensitivity(float strong, int nms_kernel)
    {
        if (strong > 0.f)
            modality->strong_threshold = strong;
        if (nms_kernel > 0)
            modality->nms_kernel_size = nms_kernel;
    }

    const std::vector<Template> &getTemplates(const std::string &class_id, int template_id) const;

    int numTemplates() const;
    int numTemplates(const std::string &class_id) const;
    int numClasses() const { return static_cast<int>(class_templates.size()); }

    std::vector<std::string> classIds() const;

    void read(const cv::FileNode &fn);
    void write(cv::FileStorage &fs) const;

    std::string readClass(const cv::FileNode &fn, const std::string &class_id_override = "");
    void writeClass(const std::string &class_id, cv::FileStorage &fs) const;

    void readClasses(const std::vector<std::string> &class_ids,
                                     const std::string &format = "templates_%s.yml.gz");
    void writeClasses(const std::string &format = "templates_%s.yml.gz") const;

protected:
    cv::Ptr<ColorGradient> modality;
    int pyramid_levels;
    std::vector<int> T_at_level;
    int refine_mode_ = 0; // 0 off, 1 parabolic position, 2 ICP SE(2)
    int subpixel_estimator_ = 0; // 0 parabola, 1 centroid (see setSubpixelEstimator)
    float coarse_score_factor_ = 1.0f;
    int max_cands_per_template_ = 0; // 0 = unlimited (see setMaxCandidatesPerTemplate)
    int max_cands_global_ = 0;       // 0 = unlimited (see setMaxCandidatesGlobal)
    int occlusion_ = 0; // occlusion tolerance percent (see setOcclusion)

    // Score denominator with occlusion tolerance: the raw sum is divided by
    // 4*score_denom(numFeatures) instead of 4*numFeatures. With occlusion_ == 0
    // this returns numFeatures, so the score expression is bit-identical.
    int score_denom(int numFeatures) const
    {
        const int d = numFeatures - (numFeatures * occlusion_) / 100;
        return d < 1 ? 1 : d;
    }

    typedef std::vector<Template> TemplatePyramid;
    typedef std::map<std::string, std::vector<TemplatePyramid>> TemplatesMap;
    TemplatesMap class_templates;

    typedef std::vector<cv::Mat> LinearMemories;
    // Indexed as [pyramid level][ColorGradient][quantized label]
    typedef std::vector<std::vector<LinearMemories>> LinearMemoryPyramid;

    void coarseSearchTemplate(const LinearMemories &lowest_lm, cv::Size lowest_size, int lowest_T,
                              float threshold, const TemplatePyramid &tp,
                              const std::string *class_id, int template_id,
                              std::vector<Match> &candidates) const;

    void refineIntermediate(const LinearMemoryPyramid &lm_pyramid,
                            const std::vector<cv::Size> &sizes,
                            float threshold, const TemplatePyramid &tp,
                            std::vector<Match> &candidates,
                            const OcclInfo *occl) const;

    void refineLevel0(const LinearMemories &lm0, cv::Size gsize, cv::Size psize, cv::Point tl,
                      float threshold, const Template &tp0,
                      std::vector<Match> &candidates, const OcclInfo *occl) const;
};

} // namespace line2Dup

namespace shape_based_matching {
class shapeInfo_producer{
public:
    cv::Mat src;
    cv::Mat mask;

    std::vector<float> angle_range;
    std::vector<float> scale_range;

    float angle_step = 15;
    float scale_step = 0.5;
    float eps = 0.00001f;

    class Info{
    public:
        float angle;
        float scale;

        Info(float angle_, float scale_){
            angle = angle_;
            scale = scale_;
        }
    };
    std::vector<Info> infos;

    shapeInfo_producer(cv::Mat src, cv::Mat mask = cv::Mat()){
        this->src = src;
        if(mask.empty()){
            // make sure we have masks
            this->mask = cv::Mat(src.size(), CV_8UC1, {255});
        }else{
            this->mask = mask;
        }
    }

    static cv::Mat transform(cv::Mat src, float angle, float scale){
        cv::Mat dst;

        cv::Point2f center(src.cols/2.0f, src.rows/2.0f);
        cv::Mat rot_mat = cv::getRotationMatrix2D(center, angle, scale);
        cv::warpAffine(src, dst, rot_mat, src.size());

        return dst;
    }
    static void save_infos(std::vector<shapeInfo_producer::Info>& infos, std::string path = "infos.yaml"){
        cv::FileStorage fs(path, cv::FileStorage::WRITE);

        fs << "infos"
           << "[";
        for (int i = 0; i < infos.size(); i++)
        {
            fs << "{";
            fs << "angle" << infos[i].angle;
            fs << "scale" << infos[i].scale;
            fs << "}";
        }
        fs << "]";
    }
    static std::vector<Info> load_infos(std::string path = "info.yaml"){
        cv::FileStorage fs(path, cv::FileStorage::READ);

        std::vector<Info> infos;

        cv::FileNode infos_fn = fs["infos"];
        cv::FileNodeIterator it = infos_fn.begin(), it_end = infos_fn.end();
        for (int i = 0; it != it_end; ++it, i++)
        {
            infos.emplace_back(float((*it)["angle"]), float((*it)["scale"]));
        }
        return infos;
    }

    void produce_infos(){
        infos.clear();

        assert(angle_range.size() <= 2);
        assert(scale_range.size() <= 2);
        assert(angle_step > eps*10);
        assert(scale_step > eps*10);

        // make sure range not empty
        if(angle_range.size() == 0){
            angle_range.push_back(0);
        }
        if(scale_range.size() == 0){
            scale_range.push_back(1);
        }

        if(angle_range.size() == 1 && scale_range.size() == 1){
            float angle = angle_range[0];
            float scale = scale_range[0];
            infos.emplace_back(angle, scale);

        }else if(angle_range.size() == 1 && scale_range.size() == 2){
            assert(scale_range[1] > scale_range[0]);
            float angle = angle_range[0];
            for(float scale = scale_range[0]; scale <= scale_range[1]+eps; scale += scale_step){
                infos.emplace_back(angle, scale);
            }
        }else if(angle_range.size() == 2 && scale_range.size() == 1){
            assert(angle_range[1] > angle_range[0]);
            float scale = scale_range[0];
            for(float angle = angle_range[0]; angle <= angle_range[1]+eps; angle += angle_step){
                infos.emplace_back(angle, scale);
            }
        }else if(angle_range.size() == 2 && scale_range.size() == 2){
            assert(scale_range[1] > scale_range[0]);
            assert(angle_range[1] > angle_range[0]);
            for(float scale = scale_range[0]; scale <= scale_range[1]+eps; scale += scale_step){
                for(float angle = angle_range[0]; angle <= angle_range[1]+eps; angle += angle_step){
                    infos.emplace_back(angle, scale);
                }
            }
        }
    }

    cv::Mat src_of(const Info& info){
        return transform(src, info.angle, info.scale);
    }

    cv::Mat mask_of(const Info& info){
        return (transform(mask, info.angle, info.scale) > 0);
    }
};

}

#endif
