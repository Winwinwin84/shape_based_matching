#define SHM_BUILDING_DLL
#include "shm_api.h"
#include "line2Dup.h"
#include "icp_refine.h"
#include "nms.h"

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <map>
#include <memory>
#include <shared_mutex>
#include <string>
#include <vector>

namespace
{
/* Per-template metadata recorded at training time, indexed by template_id.
 * line2Dup::Detector only knows (x, y, template_id); we map template_id back
 * to the (angle, scale) it was trained with, plus the anchor point (the center
 * of the template image the user passed in, in padded-template coordinates). */
struct TemplateInfo
{
    float angle = 0.f;
    float scale = 1.f;
    float anchor_x = 0.f;
    float anchor_y = 0.f;
};

struct ClassData
{
    std::vector<TemplateInfo> infos;
};

struct Instance
{
    line2Dup::Detector det; // default: 2 pyramid levels, T = {4, 8}
    std::map<std::string, ClassData> classes;
    int pyramid_depth = 2;
    int refine_mode = 0; // 0 off, 1 parabolic position, 2 ICP SE(2)
    float score_relax = 1.0f;
    float max_deformation = 3.0f; // ICP correspondence cap, px (see shm_set_max_deformation)
    std::shared_mutex mtx; // exclusive: train/load/clear; shared: find
};

/* Normalize an angle in degrees to [0, 360). */
static double wrap_angle_deg(double a)
{
    a = std::fmod(a, 360.0);
    if (a < 0.0)
        a += 360.0;
    return a;
}

std::shared_mutex g_handles_mtx;
std::map<uintptr_t, std::shared_ptr<Instance>> g_handles;
uintptr_t g_next_handle = 1;

thread_local std::string g_last_error;

void set_error(const std::string &msg) { g_last_error = msg; }

std::shared_ptr<Instance> lookup(ShmHandle handle)
{
    if (!handle)
        return nullptr;
    std::shared_lock<std::shared_mutex> lk(g_handles_mtx);
    auto it = g_handles.find(reinterpret_cast<uintptr_t>(handle));
    return it == g_handles.end() ? std::shared_ptr<Instance>() : it->second;
}

cv::Mat wrap(const uint8_t *data, int width, int height, int step)
{
    return cv::Mat(height, width, CV_8UC1, const_cast<uint8_t *>(data),
                   step > 0 ? static_cast<size_t>(step) : static_cast<size_t>(width));
}

/* angle_start .. angle_start+angle_extent, endpoints inclusive, signed extent */
std::vector<float> make_angles(float start, float extent, float step)
{
    std::vector<float> out;
    if (extent == 0.f)
    {
        out.push_back(start);
        return out;
    }
    if (step <= 0.f)
        step = 15.f;
    const float sign = extent > 0.f ? 1.f : -1.f;
    const float eps = 1e-4f;
    const float end = start + extent;
    for (float a = start; (sign > 0.f) ? (a <= end + eps) : (a >= end - eps); a += sign * step)
        out.push_back(a);
    return out;
}

std::vector<float> make_scales(float scale_min, float scale_max, float scale_step)
{
    std::vector<float> out;
    if (scale_min <= 0.f)
    {
        out.push_back(1.f);
        return out;
    }
    if (scale_max < scale_min)
        scale_max = scale_min;
    if (scale_step <= 0.f)
        scale_step = 0.5f;
    const float eps = 1e-5f;
    for (float s = scale_min; s <= scale_max + eps; s += scale_step)
        out.push_back(s);
    return out;
}

cv::Mat warp(const cv::Mat &src, cv::Point2f center, float angle, float scale)
{
    cv::Mat rot = cv::getRotationMatrix2D(center, angle, scale);
    cv::Mat dst;
    cv::warpAffine(src, dst, rot, src.size());
    return dst;
}
} // namespace

extern "C" {

SHM_EXPORT ShmHandle SHM_CALL shm_create(void)
{
    try
    {
        auto inst = std::make_shared<Instance>();
        std::unique_lock<std::shared_mutex> lk(g_handles_mtx);
        uintptr_t id = g_next_handle++;
        g_handles[id] = inst;
        return reinterpret_cast<ShmHandle>(id);
    }
    catch (...)
    {
        set_error("shm_create: allocation failure");
        return nullptr;
    }
}

SHM_EXPORT int SHM_CALL shm_set_config(ShmHandle handle, int32_t pyramid_depth)
{
    try
    {
        auto sp = lookup(handle);
        if (!sp)
        {
            set_error("shm_set_config: invalid handle");
            return SHM_ERR_INVALID_HANDLE;
        }
        if (pyramid_depth != 0 && pyramid_depth != 2 && pyramid_depth != 3)
        {
            set_error("shm_set_config: pyramid_depth must be 0 (auto), 2 or 3");
            return SHM_ERR_INVALID_ARG;
        }
        Instance *inst = sp.get();
        std::unique_lock<std::shared_mutex> lk(inst->mtx);
        if (inst->det.numTemplates() > 0)
        {
            set_error("shm_set_config: call before shm_add_template/shm_load");
            return SHM_ERR_INVALID_ARG;
        }
        inst->pyramid_depth = pyramid_depth;
        if (pyramid_depth != 0)
            inst->det.setPyramidDepth(pyramid_depth);
        // 0 = auto: resolved from the first shm_add_template's template size
        // (the detector keeps its default depth until then).
        return SHM_OK;
    }
    catch (const cv::Exception &e)
    {
        set_error(std::string("shm_set_config: OpenCV: ") + e.what());
        return SHM_ERR_INTERNAL;
    }
    catch (...)
    {
        set_error("shm_set_config: unknown error");
        return SHM_ERR_INTERNAL;
    }
}

SHM_EXPORT int SHM_CALL shm_set_subpixel(ShmHandle handle, int32_t enable)
{
    try
    {
        auto sp = lookup(handle);
        if (!sp)
        {
            set_error("shm_set_subpixel: invalid handle");
            return SHM_ERR_INVALID_HANDLE;
        }
        Instance *inst = sp.get();
        std::unique_lock<std::shared_mutex> lk(inst->mtx);
        inst->refine_mode = (enable != 0) ? 1 : 0;
        inst->det.setRefineMode(inst->refine_mode);
        return SHM_OK;
    }
    catch (...)
    {
        set_error("shm_set_subpixel: unknown error");
        return SHM_ERR_INTERNAL;
    }
}

SHM_EXPORT int SHM_CALL shm_set_refine(ShmHandle handle, int32_t mode)
{
    try
    {
        auto sp = lookup(handle);
        if (!sp)
        {
            set_error("shm_set_refine: invalid handle");
            return SHM_ERR_INVALID_HANDLE;
        }
        if (mode != 0 && mode != 1 && mode != 2)
        {
            set_error("shm_set_refine: mode must be 0, 1 or 2");
            return SHM_ERR_INVALID_ARG;
        }
        Instance *inst = sp.get();
        std::unique_lock<std::shared_mutex> lk(inst->mtx);
        inst->refine_mode = mode;
        inst->det.setRefineMode(mode);
        return SHM_OK;
    }
    catch (...)
    {
        set_error("shm_set_refine: unknown error");
        return SHM_ERR_INTERNAL;
    }
}

SHM_EXPORT int SHM_CALL shm_set_max_deformation(ShmHandle handle, float px)
{
    try
    {
        auto sp = lookup(handle);
        if (!sp)
        {
            set_error("shm_set_max_deformation: invalid handle");
            return SHM_ERR_INVALID_HANDLE;
        }
        // negated form also rejects NaN
        if (!(px >= 0.5f && px <= 8.0f))
        {
            set_error("shm_set_max_deformation: px must be in [0.5, 8.0]");
            return SHM_ERR_INVALID_ARG;
        }
        Instance *inst = sp.get();
        std::unique_lock<std::shared_mutex> lk(inst->mtx);
        inst->max_deformation = px;
        return SHM_OK;
    }
    catch (...)
    {
        set_error("shm_set_max_deformation: unknown error");
        return SHM_ERR_INTERNAL;
    }
}

SHM_EXPORT int SHM_CALL shm_set_score_relax(ShmHandle handle, float factor)
{
    try
    {
        auto sp = lookup(handle);
        if (!sp)
        {
            set_error("shm_set_score_relax: invalid handle");
            return SHM_ERR_INVALID_HANDLE;
        }
        if (!(factor >= 0.3f && factor <= 1.0f))
        {
            set_error("shm_set_score_relax: factor must be in [0.3, 1.0]");
            return SHM_ERR_INVALID_ARG;
        }
        Instance *inst = sp.get();
        std::unique_lock<std::shared_mutex> lk(inst->mtx);
        inst->score_relax = factor;
        inst->det.setCoarseScoreFactor(inst->score_relax);
        return SHM_OK;
    }
    catch (...)
    {
        set_error("shm_set_score_relax: unknown error");
        return SHM_ERR_INTERNAL;
    }
}

SHM_EXPORT void SHM_CALL shm_destroy(ShmHandle handle)
{
    if (!handle)
        return;
    std::unique_lock<std::shared_mutex> lk(g_handles_mtx);
    g_handles.erase(reinterpret_cast<uintptr_t>(handle));
    // Any in-flight shm_find() still holds a shared_ptr copy; the instance
    // dies when the last one returns.
}

SHM_EXPORT int SHM_CALL shm_add_template(ShmHandle handle,
                                         const uint8_t *gray, int32_t width, int32_t height, int32_t step,
                                         const uint8_t *mask,
                                         float angle_start, float angle_extent, float angle_step,
                                         float scale_min, float scale_max, float scale_step,
                                         int32_t num_features, const char *class_id)
{
    Instance *inst = nullptr;
    try
    {
        auto sp = lookup(handle);
        if (!sp)
        {
            set_error("shm_add_template: invalid handle");
            return SHM_ERR_INVALID_HANDLE;
        }
        inst = sp.get();

        if (width < 4 || height < 4)
        {
            set_error("shm_add_template: image too small");
            return SHM_ERR_INVALID_ARG;
        }
        if (!gray || !class_id || !class_id[0])
        {
            set_error("shm_add_template: null image/class");
            return SHM_ERR_INVALID_ARG;
        }

        std::unique_lock<std::shared_mutex> lk(inst->mtx);

        if (inst->classes.count(class_id))
        {
            set_error(std::string("shm_add_template: class '") + class_id + "' already trained");
            return SHM_ERR_INVALID_ARG;
        }

        // Auto pyramid depth (shm_set_config 0): resolve once from the first
        // template's size. A small template is down-sampled a lot before the
        // coarse search, so the extra 1/16 level pays off; a large one already
        // has enough coarse signal and the extra level only costs time. The
        // resolved value is stored so shm_save / shm_clear see a concrete depth.
        if (inst->pyramid_depth == 0)
        {
            inst->pyramid_depth = (width < 96 || height < 96) ? 3 : 2;
            inst->det.setPyramidDepth(inst->pyramid_depth);
        }

        cv::Mat img = wrap(gray, width, height, step);

        // Pad so rotated variants never clip the object (mirror of the manual
        // padding in test.cpp). The padded image center is the anchor that
        // shm_find() reports as (x, y).
        const int pad = static_cast<int>(std::ceil(
            (std::sqrt(double(width) * width + double(height) * height) - std::min(width, height)) / 2.0)) + 1;
        const int W = width + 2 * pad;
        const int H = height + 2 * pad;

        cv::Mat padded_img = cv::Mat::zeros(H, W, CV_8UC1);
        img.copyTo(padded_img(cv::Rect(pad, pad, width, height)));

        cv::Mat padded_mask = cv::Mat::ones(H, W, CV_8UC1) * 255;
        if (mask)
        {
            padded_mask.setTo(0);
            wrap(mask, width, height, step).copyTo(padded_mask(cv::Rect(pad, pad, width, height)));
        }

        const std::vector<float> angles = make_angles(angle_start, angle_extent, angle_step);
        const std::vector<float> scales = make_scales(scale_min, scale_max, scale_step);
        const cv::Point2f center(W / 2.0f, H / 2.0f);
        ClassData &cd = inst->classes[class_id];

        int trained = 0;
        for (float scale : scales)
        {
            int base_id = -1;
            float base_angle = 0.f;
            for (float angle : angles)
            {
                int tid;
                if (base_id < 0)
                {
                    // Re-extract features from the warped image for the first
                    // angle of this scale group (scale changes feature content).
                    cv::Mat ws = warp(padded_img, center, angle, scale);
                    cv::Mat wm = warp(padded_mask, center, angle, scale) > 0;
                    tid = inst->det.addTemplate(ws, class_id, wm, num_features);
                    if (tid < 0)
                        break; // no features at this scale, try next scale
                    base_id = tid;
                    base_angle = angle;
                }
                else
                {
                    // Cheap variant: rotate the extracted feature points.
                    tid = inst->det.addTemplate_rotate(class_id, base_id, angle - base_angle, center);
                }

                if (tid >= 0)
                {
                    // Keep infos aligned with template ids even if an earlier
                    // addTemplate failed and left a gap.
                    cd.infos.resize(size_t(inst->det.numTemplates(class_id)));
                    TemplateInfo ti;
                    ti.angle = angle;
                    ti.scale = scale;
                    ti.anchor_x = center.x;
                    ti.anchor_y = center.y;
                    cd.infos[size_t(tid)] = ti;
                    ++trained;
                }
            }
        }

        if (trained == 0)
        {
            inst->classes.erase(class_id);
            set_error("shm_add_template: no features extracted (template too small or too flat?)");
            return SHM_ERR_TRAIN_FAILED;
        }
        return SHM_OK;
    }
    catch (const cv::Exception &e)
    {
        set_error(std::string("shm_add_template: OpenCV: ") + e.what());
        return SHM_ERR_INTERNAL;
    }
    catch (const std::exception &e)
    {
        set_error(std::string("shm_add_template: ") + e.what());
        return SHM_ERR_INTERNAL;
    }
    catch (...)
    {
        set_error("shm_add_template: unknown error");
        return SHM_ERR_INTERNAL;
    }
}

SHM_EXPORT int SHM_CALL shm_train_from_samples(ShmHandle handle, int32_t num_samples,
                                               const uint8_t *gray_stack, int32_t width, int32_t height, int32_t step,
                                               const uint8_t *mask_stack,
                                               float angle_start, float angle_extent, float angle_step,
                                               float scale_min, float scale_max, float scale_step,
                                               int32_t num_features, float min_support, const char *class_id)
{
    Instance *inst = nullptr;
    try
    {
        auto sp = lookup(handle);
        if (!sp)
        {
            set_error("shm_train_from_samples: invalid handle");
            return SHM_ERR_INVALID_HANDLE;
        }
        inst = sp.get();

        if (num_samples < 1)
        {
            set_error("shm_train_from_samples: num_samples must be >= 1");
            return SHM_ERR_INVALID_ARG;
        }
        if (width < 4 || height < 4)
        {
            set_error("shm_train_from_samples: image too small");
            return SHM_ERR_INVALID_ARG;
        }
        if (!gray_stack || !class_id || !class_id[0])
        {
            set_error("shm_train_from_samples: null image/class");
            return SHM_ERR_INVALID_ARG;
        }
        if (!(min_support > 0.f) || min_support > 1.f)
        {
            set_error("shm_train_from_samples: min_support must be in (0,1]");
            return SHM_ERR_INVALID_ARG;
        }

        std::unique_lock<std::shared_mutex> lk(inst->mtx);

        if (inst->classes.count(class_id))
        {
            set_error(std::string("shm_train_from_samples: class '") + class_id + "' already trained");
            return SHM_ERR_INVALID_ARG;
        }

        // Auto pyramid depth (mirrors shm_add_template).
        if (inst->pyramid_depth == 0)
        {
            inst->pyramid_depth = (width < 96 || height < 96) ? 3 : 2;
            inst->det.setPyramidDepth(inst->pyramid_depth);
        }

        const int N = static_cast<int>(num_samples);
        const int K = std::max(1, std::min(N, static_cast<int>(std::lround(min_support * N))));
        const size_t step_eff = step > 0 ? static_cast<size_t>(step) : static_cast<size_t>(width);
        const size_t img_stride = static_cast<size_t>(height) * step_eff;

        // Pad every sample with the same geometry (same size => same anchor), so the
        // vote compares features in a common frame and the reported (x,y) matches
        // shm_add_template's convention.
        const int pad = static_cast<int>(std::ceil(
            (std::sqrt(double(width) * width + double(height) * height) - std::min(width, height)) / 2.0)) + 1;
        const int W = width + 2 * pad;
        const int H = height + 2 * pad;
        const cv::Point2f center(W / 2.0f, H / 2.0f);

        std::vector<cv::Mat> padded_imgs(N), padded_masks(N);
        for (int s = 0; s < N; ++s)
        {
            const uint8_t *base = gray_stack + static_cast<size_t>(s) * img_stride;
            cv::Mat img = wrap(base, width, height, step);
            cv::Mat pi = cv::Mat::zeros(H, W, CV_8UC1);
            img.copyTo(pi(cv::Rect(pad, pad, width, height)));
            padded_imgs[s] = pi;

            cv::Mat pm = cv::Mat::ones(H, W, CV_8UC1) * 255;
            if (mask_stack)
            {
                const uint8_t *mbase = mask_stack + static_cast<size_t>(s) * img_stride;
                pm.setTo(0);
                wrap(mbase, width, height, step).copyTo(pm(cv::Rect(pad, pad, width, height)));
            }
            padded_masks[s] = pm;
        }

        const std::vector<float> angles = make_angles(angle_start, angle_extent, angle_step);
        const std::vector<float> scales = make_scales(scale_min, scale_max, scale_step);
        ClassData &cd = inst->classes[class_id];

        int trained = 0;
        for (float scale : scales)
        {
            int base_id = -1;
            float base_angle = 0.f;
            for (float angle : angles)
            {
                int tid;
                if (base_id < 0)
                {
                    // Warp every aligned sample to this (scale, angle) and vote.
                    std::vector<cv::Mat> ws_samples(N), wm_samples(N);
                    for (int s = 0; s < N; ++s)
                    {
                        ws_samples[s] = warp(padded_imgs[s], center, angle, scale);
                        wm_samples[s] = warp(padded_masks[s], center, angle, scale) > 0;
                    }
                    if (N == 1)
                        tid = inst->det.addTemplate(ws_samples[0], class_id, wm_samples[0], num_features);
                    else
                        tid = inst->det.addTemplateMulti(ws_samples, class_id, wm_samples, num_features, K);
                    if (tid < 0)
                        break; // no stable features at this scale, try next scale
                    base_id = tid;
                    base_angle = angle;
                }
                else
                {
                    tid = inst->det.addTemplate_rotate(class_id, base_id, angle - base_angle, center);
                }

                if (tid >= 0)
                {
                    cd.infos.resize(size_t(inst->det.numTemplates(class_id)));
                    TemplateInfo ti;
                    ti.angle = angle;
                    ti.scale = scale;
                    ti.anchor_x = center.x;
                    ti.anchor_y = center.y;
                    cd.infos[size_t(tid)] = ti;
                    ++trained;
                }
            }
        }

        if (trained == 0)
        {
            inst->classes.erase(class_id);
            set_error("shm_train_from_samples: no features survived the cross-sample vote");
            return SHM_ERR_TRAIN_FAILED;
        }
        return SHM_OK;
    }
    catch (const cv::Exception &e)
    {
        set_error(std::string("shm_train_from_samples: OpenCV: ") + e.what());
        return SHM_ERR_INTERNAL;
    }
    catch (const std::exception &e)
    {
        set_error(std::string("shm_train_from_samples: ") + e.what());
        return SHM_ERR_INTERNAL;
    }
    catch (...)
    {
        set_error("shm_train_from_samples: unknown error");
        return SHM_ERR_INTERNAL;
    }
}

SHM_EXPORT int SHM_CALL shm_save(ShmHandle handle, const char *path)
{
    try
    {
        auto sp = lookup(handle);
        if (!sp)
        {
            set_error("shm_save: invalid handle");
            return SHM_ERR_INVALID_HANDLE;
        }
        if (!path || !path[0])
        {
            set_error("shm_save: null path");
            return SHM_ERR_INVALID_ARG;
        }
        Instance *inst = sp.get();
        std::unique_lock<std::shared_mutex> lk(inst->mtx);

        cv::FileStorage fs(path, cv::FileStorage::WRITE);
        if (!fs.isOpened())
        {
            set_error(std::string("shm_save: cannot open '") + path + "'");
            return SHM_ERR_IO;
        }
        fs << "shm_model" << 1
           << "pyramid_depth" << (inst->pyramid_depth == 0 ? 2 : inst->pyramid_depth)
           << "classes" << "[";
        for (const auto &kv : inst->classes)
        {
            fs << "{";
            inst->det.writeClass(kv.first, fs);
            fs << "infos"
              << "[";
            for (const TemplateInfo &ti : kv.second.infos)
                fs << "{" << "angle" << ti.angle << "scale" << ti.scale
                   << "anchor_x" << ti.anchor_x << "anchor_y" << ti.anchor_y << "}";
            fs << "]";
            fs << "}";
        }
        fs << "]";
        return SHM_OK;
    }
    catch (const std::exception &e)
    {
        set_error(std::string("shm_save: ") + e.what());
        return SHM_ERR_INTERNAL;
    }
}

SHM_EXPORT int SHM_CALL shm_load(ShmHandle handle, const char *path)
{
    try
    {
        auto sp = lookup(handle);
        if (!sp)
        {
            set_error("shm_load: invalid handle");
            return SHM_ERR_INVALID_HANDLE;
        }
        if (!path || !path[0])
        {
            set_error("shm_load: null path");
            return SHM_ERR_INVALID_ARG;
        }
        Instance *inst = sp.get();
        std::unique_lock<std::shared_mutex> lk(inst->mtx);

        cv::FileStorage fs(path, cv::FileStorage::READ);
        if (!fs.isOpened())
        {
            set_error(std::string("shm_load: cannot open '") + path + "'");
            return SHM_ERR_IO;
        }

        inst->det = line2Dup::Detector();
        inst->classes.clear();

        // Restore search configuration (older files lack this field)
        cv::FileNode pd = fs["pyramid_depth"];
        inst->pyramid_depth = pd.empty() ? 2 : static_cast<int>(pd);
        if (inst->pyramid_depth != 2 && inst->pyramid_depth != 3)
            inst->pyramid_depth = 2;
        inst->det.setPyramidDepth(inst->pyramid_depth);
        inst->det.setRefineMode(inst->refine_mode);
        inst->det.setCoarseScoreFactor(inst->score_relax);

        cv::FileNode classes = fs["classes"];
        for (cv::FileNodeIterator it = classes.begin(); it != classes.end(); ++it)
        {
            std::string class_id = inst->det.readClass(*it);
            ClassData cd;
            cv::FileNode infos = (*it)["infos"];
            for (cv::FileNodeIterator iit = infos.begin(); iit != infos.end(); ++iit)
            {
                TemplateInfo ti;
                (*iit)["angle"] >> ti.angle;
                (*iit)["scale"] >> ti.scale;
                (*iit)["anchor_x"] >> ti.anchor_x;
                (*iit)["anchor_y"] >> ti.anchor_y;
                cd.infos.push_back(ti);
            }
            inst->classes[class_id] = cd;
        }
        return SHM_OK;
    }
    catch (const cv::Exception &e)
    {
        set_error(std::string("shm_load: OpenCV: ") + e.what());
        return SHM_ERR_INTERNAL;
    }
    catch (const std::exception &e)
    {
        set_error(std::string("shm_load: ") + e.what());
        return SHM_ERR_INTERNAL;
    }
}

SHM_EXPORT int SHM_CALL shm_clear(ShmHandle handle)
{
    try
    {
        auto sp = lookup(handle);
        if (!sp)
        {
            set_error("shm_clear: invalid handle");
            return SHM_ERR_INVALID_HANDLE;
        }
        Instance *inst = sp.get();
        std::unique_lock<std::shared_mutex> lk(inst->mtx);
        inst->det = line2Dup::Detector();
        // Re-apply instance-level config that the fresh detector lost
        // (same as shm_load does after replacing the detector). Depth 0 = auto
        // not yet resolved: leave the fresh detector's default; the next
        // shm_add_template resolves it.
        if (inst->pyramid_depth == 2 || inst->pyramid_depth == 3)
            inst->det.setPyramidDepth(inst->pyramid_depth);
        inst->det.setRefineMode(inst->refine_mode);
        inst->det.setCoarseScoreFactor(inst->score_relax);
        inst->classes.clear();
        return SHM_OK;
    }
    catch (...)
    {
        set_error("shm_clear: unknown error");
        return SHM_ERR_INTERNAL;
    }
}

SHM_EXPORT int SHM_CALL shm_num_templates(ShmHandle handle, const char *class_id)
{
    try
    {
        auto sp = lookup(handle);
        if (!sp)
        {
            set_error("shm_num_templates: invalid handle");
            return SHM_ERR_INVALID_HANDLE;
        }
        Instance *inst = sp.get();
        std::shared_lock<std::shared_mutex> lk(inst->mtx);
        if (!class_id || !class_id[0])
            return inst->det.numTemplates();
        return inst->det.numTemplates(class_id);
    }
    catch (...)
    {
        set_error("shm_num_templates: unknown error");
        return SHM_ERR_INTERNAL;
    }
}

SHM_EXPORT int SHM_CALL shm_find(ShmHandle handle,
                                 const uint8_t *gray, int32_t width, int32_t height, int32_t step,
                                 const char *class_id,
                                 float min_score, int32_t max_matches, float max_overlap,
                                 double *xs, double *ys, double *angles, double *scales, double *scores,
                                 int32_t *out_count)
{
    try
    {
        auto sp = lookup(handle);
        if (!sp)
        {
            set_error("shm_find: invalid handle");
            return SHM_ERR_INVALID_HANDLE;
        }
        if (!gray || width <= 0 || height <= 0 || max_matches <= 0 || !out_count ||
            !xs || !ys || !angles || !scales || !scores)
        {
            set_error("shm_find: null buffer or bad argument");
            return SHM_ERR_INVALID_ARG;
        }
        *out_count = 0;

        Instance *inst = sp.get();
        std::shared_lock<std::shared_mutex> lk(inst->mtx); // concurrent finds allowed

        if (inst->det.numTemplates() == 0)
        {
            set_error("shm_find: no templates trained/loaded");
            return SHM_ERR_NOT_TRAINED;
        }

        cv::Mat img = wrap(gray, width, height, step);

        // line2Dup requires (rows*cols) % 16 (SIMD: % mipp width) and each
        // pyramid level divisible by its T. Padding every dimension up to a
        // multiple of 16 satisfies all of it for the 2-level pyramid; the
        // 3-level pyramid (T=16 at 1/16 scale) needs multiples of 64.
        cv::Mat scene = img;
        const int align = inst->pyramid_depth >= 3 ? 64 : 16;
        const int W2 = (width + align - 1) & ~(align - 1);
        const int H2 = (height + align - 1) & ~(align - 1);
        if (W2 != width || H2 != height || !img.isContinuous())
        {
            scene = cv::Mat::zeros(H2, W2, CV_8UC1);
            img.copyTo(scene(cv::Rect(0, 0, width, height)));
        }

        std::vector<std::string> class_ids;
        if (class_id && class_id[0])
        {
            if (!inst->classes.count(class_id))
            {
                set_error(std::string("shm_find: unknown class '") + class_id + "'");
                return SHM_ERR_INVALID_ARG;
            }
            class_ids.push_back(class_id);
        }

        std::vector<line2Dup::Match> matches = inst->det.match(scene, min_score, class_ids);

        struct Result
        {
            double x, y, angle, scale, score;
            cv::RotatedRect rect;
            size_t match_idx = 0;              // index into matches (for ICP)
            const line2Dup::Template *tp0 = nullptr; // level-0 template (for ICP)
            const TemplateInfo *ti = nullptr;  // training-time metadata (for ICP)
        };
        std::vector<Result> results;
        results.reserve(matches.size());

        for (size_t mi = 0; mi < matches.size(); ++mi)
        {
            const line2Dup::Match &m = matches[mi];
            auto cd = inst->classes.find(m.class_id);
            if (cd == inst->classes.end() || m.template_id < 0 ||
                size_t(m.template_id) >= cd->second.infos.size())
                continue; // defensive: template without recorded info
            const TemplateInfo &ti = cd->second.infos[size_t(m.template_id)];
            const std::vector<line2Dup::Template> &tp = inst->det.getTemplates(m.class_id, m.template_id);

            Result r;
            r.x = double(m.x) + double(m.dx) - tp[0].tl_x + ti.anchor_x;
            r.y = double(m.y) + double(m.dy) - tp[0].tl_y + ti.anchor_y;
            // ICP (refine mode 2) may have corrected the template angle; the
            // score stays the template-match score and the scale is not refined.
            r.angle = wrap_angle_deg(double(ti.angle) + double(m.dangle));
            r.scale = ti.scale;
            r.score = m.similarity;
            r.rect = cv::RotatedRect(cv::Point2f(float(r.x), float(r.y)),
                                     cv::Size2f(float(tp[0].width) * ti.scale,
                                                float(tp[0].height) * ti.scale),
                                     -float(r.angle));
            r.match_idx = mi;
            r.tp0 = &tp[0];
            r.ti = &ti;
            results.push_back(r);
        }

        // match() returns best-first; NMS keeps the best of each cluster
        std::vector<float> scores_v(results.size());
        std::vector<cv::RotatedRect> rects_v(results.size());
        for (size_t i = 0; i < results.size(); ++i)
        {
            scores_v[i] = float(results[i].score);
            rects_v[i] = results[i].rect;
        }
        std::vector<int> keep;
        if (max_overlap > 0.f && !results.empty())
            keep = shm::nms_rotated(rects_v, scores_v, max_overlap);
        else
            keep.resize(results.size());
        if (max_overlap <= 0.f)
            std::iota(keep.begin(), keep.end(), 0);

        // NMS kept indices are in best-first order already (nms processes best-first)
        std::sort(keep.begin(), keep.end(),
                  [&](int a, int b) { return results[size_t(a)].score > results[size_t(b)].score; });

        const int32_t n = std::min<int32_t>(int32_t(keep.size()), max_matches);

        // Opt-in ICP SE(2) pose refinement (refine mode 2), applied only to
        // the matches that are actually returned, after NMS. Runs in the
        // template frame; scale and score are untouched. Sequential on
        // purpose: shm_find() is called concurrently from LabVIEW workers,
        // so the refinement must stay per-call local. Rejections fall back
        // to the un-refined (parabolic) result (dangle stays 0).
        if (inst->det.refineMode() == 2)
        {
            line2Dup::IcpParams ip; // defaults; only the cap is user-tunable
            ip.max_corr_dist = inst->max_deformation;
            for (int32_t i = 0; i < n; ++i)
            {
                Result &r = results[size_t(keep[size_t(i)])];
                if (!r.tp0 || !r.ti)
                    continue;
                line2Dup::Match &m = matches[r.match_idx];
                // ICP works in absolute scene coords: seed with the
                // parabolic result, write the refined absolute pose back
                // as offsets from the integer peak.
                float dX = static_cast<float>(m.x) + m.dx;
                float dY = static_cast<float>(m.y) + m.dy;
                float dA = 0.f;
                if (line2Dup::icpSe2Refine(scene, *r.tp0, dX, dY, dA, ip))
                {
                    m.dx = dX - static_cast<float>(m.x);
                    m.dy = dY - static_cast<float>(m.y);
                    m.dangle = dA;
                    r.x = double(m.x) + double(m.dx) - r.tp0->tl_x + r.ti->anchor_x;
                    r.y = double(m.y) + double(m.dy) - r.tp0->tl_y + r.ti->anchor_y;
                    r.angle = wrap_angle_deg(double(r.ti->angle) + double(m.dangle));
                }
            }
        }

        for (int32_t i = 0; i < n; ++i)
        {
            const Result &r = results[size_t(keep[size_t(i)])];
            xs[i] = r.x;
            ys[i] = r.y;
            angles[i] = r.angle;
            scales[i] = r.scale;
            scores[i] = r.score;
        }
        *out_count = n;
        return SHM_OK;
    }
    catch (const cv::Exception &e)
    {
        set_error(std::string("shm_find: OpenCV: ") + e.what());
        return SHM_ERR_INTERNAL;
    }
    catch (const std::exception &e)
    {
        set_error(std::string("shm_find: ") + e.what());
        return SHM_ERR_INTERNAL;
    }
    catch (...)
    {
        set_error("shm_find: unknown error");
        return SHM_ERR_INTERNAL;
    }
}

SHM_EXPORT const char *SHM_CALL shm_last_error(void)
{
    return g_last_error.c_str();
}

SHM_EXPORT int SHM_CALL shm_set_num_threads(int32_t n)
{
    line2Dup::setParallelism(n <= 0 ? 4 : n);
    return SHM_OK;
}

} // extern "C"
