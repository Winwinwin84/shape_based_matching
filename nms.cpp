#include "nms.h"
#include <opencv2/imgproc.hpp>
#include <algorithm>

namespace shm
{
static double intersection_area(const cv::RotatedRect &a, const cv::RotatedRect &b)
{
    std::vector<cv::Point2f> pts;
    auto bbox = [](const cv::RotatedRect &r) {
        cv::Point2f v[4];
        r.points(v);
        float minx = v[0].x, maxx = v[0].x, miny = v[0].y, maxy = v[0].y;
        for (int i = 1; i < 4; ++i)
        {
            minx = std::min(minx, v[i].x); maxx = std::max(maxx, v[i].x);
            miny = std::min(miny, v[i].y); maxy = std::max(maxy, v[i].y);
        }
        return cv::Rect2f(minx, miny, maxx - minx, maxy - miny);
    };
    cv::Rect2f ra = bbox(a), rb = bbox(b);
    // Fast reject on axis-aligned bounding boxes
    if ((ra & rb).area() <= 0.f)
        return 0.0;

    int inter = cv::rotatedRectangleIntersection(a, b, pts);
    if (inter == cv::INTERSECT_NONE || pts.size() < 3)
        return 0.0;

    std::vector<cv::Point2f> hull;
    cv::convexHull(pts, hull);
    return cv::contourArea(hull);
}

double rotated_overlap(const cv::RotatedRect &a, const cv::RotatedRect &b)
{
    double inter = intersection_area(a, b);
    if (inter <= 0.0)
        return 0.0;
    double smaller = std::min(static_cast<double>(a.size.area()),
                              static_cast<double>(b.size.area()));
    return smaller > 0.0 ? inter / smaller : 0.0;
}

std::vector<int> nms_rotated(const std::vector<cv::RotatedRect> &rects,
                             const std::vector<float> &scores,
                             float max_overlap)
{
    std::vector<int> keep;
    const size_t n = rects.size();
    if (n == 0)
        return keep;

    // Process best-first
    std::vector<int> order(static_cast<int>(n));
    for (size_t i = 0; i < n; ++i)
        order[i] = static_cast<int>(i);
    std::sort(order.begin(), order.end(),
              [&](int a, int b) { return scores[a] > scores[b]; });

    std::vector<double> areas(n);
    for (size_t i = 0; i < n; ++i)
        areas[i] = static_cast<double>(rects[i].size.area());

    for (size_t k = 0; k < n; ++k)
    {
        int i = order[k];
        bool suppressed = false;
        for (int j : keep)
        {
            double inter = intersection_area(rects[i], rects[j]);
            if (inter <= 0.0)
                continue;
            double smaller = std::min(areas[i], areas[static_cast<size_t>(j)]);
            if (smaller > 0.0 && inter / smaller > max_overlap)
            {
                suppressed = true;
                break;
            }
        }
        if (!suppressed)
            keep.push_back(i);
    }
    return keep;
}
} // namespace shm
