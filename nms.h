#ifndef SHM_NMS_H
#define SHM_NMS_H
/*
 * nms.h — HALCON-style non-maximum suppression for shape-based matching.
 * Matches whose rotated template rectangles overlap by more than
 * `max_overlap` (fraction of the smaller rectangle) are treated as
 * duplicates; the lower-scoring one is dropped.
 */
#include <opencv2/core.hpp>
#include <vector>

namespace shm
{
/* rects and scores have the same length and are expected sorted by score,
 * best first. Returns the indices of the surviving entries. */
std::vector<int> nms_rotated(const std::vector<cv::RotatedRect> &rects,
                             const std::vector<float> &scores,
                             float max_overlap);

/* Intersection area of two rotated rectangles as a fraction of the smaller
 * rectangle's area (0 when they do not intersect or either area is 0). This
 * is the exact overlap measure nms_rotated() compares against max_overlap,
 * exposed so opt-in gates can run the same suppression test lazily. */
double rotated_overlap(const cv::RotatedRect &a, const cv::RotatedRect &b);
} // namespace shm

#endif /* SHM_NMS_H */
