"""GT rank under the occlusion flood: calibrate occl_pad by the max-score
criterion (the true pose's coarse score is inflated by the reduced denominator
and dominates), then rank the GT-window best score globally.
Usage: p0_pad.py <dump> <gt_x> <gt_y> <gt_angle>"""
import sys
import numpy as np

DUMP, GX, GY, GA = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
raw = np.fromfile(DUMP, dtype=np.int32).reshape(-1, 7)
score = raw[:, 4].copy().view(np.float32)
ph, tid = raw[:, 0], raw[:, 3]
cx = raw[:, 1].astype(np.float64) - raw[:, 5] + 635.5
cy = raw[:, 2].astype(np.float64) - raw[:, 6] + 536.5
ang = ((tid % 181) * 2.0) % 360
da = np.abs(((ang - GA + 180) % 360) - 180)
for name, m in (('coarse', ph == 1), ('l0', ph == 2)):
    X, Y, S, A = cx[m], cy[m], score[m], da[m]
    best = (0, -1.0)
    for p in range(0, 960, 8):
        near = (np.hypot(X - (GX + p), Y - (GY + p)) <= 12) & (A <= 5)
        if near.any() and S[near].max() > best[1]:
            best = (p, float(S[near].max()))
    p = best[0]
    ng = (np.hypot(X - (GX + p), Y - (GY + p)) <= 10) & (A <= 5)
    s_gt = S[ng].max()
    rank = int((S > s_gt).sum())
    print(f'[{name}] pad={p} GT best {s_gt:.1f} (global max {S.max():.1f}) '
          f'window={int(ng.sum())} RANK={rank} of {int(m.sum())}')
    for K in (16, 64, 256, 1024, 4096, 16384):
        print(f'  recall@K={K:6d}: {"HIT" if rank < K else "MISS"}')
