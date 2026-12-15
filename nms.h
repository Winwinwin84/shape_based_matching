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
} // namespace shm

#endif /* SHM_NMS_H */
