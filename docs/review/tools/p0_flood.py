"""P0.2/P0.3 analysis of the shm_prof candidate dump (tests reviewer D1).

Dump records (28 B): {phase, x0, y0, tid, float score, tl_x, tl_y}; caller-frame
centre = x0 - tl_x + anchor - occl_pad (frame VERIFIED on the pct=0 dump: the
global-max angle-0/scale-1 cluster lands on GT within ~2 px with pad=0).
Training grid (shm_prof occl): angles 0..360 step 2 (181 values - 0 and 360
are SEPARATE, identical-pose variants), 14 scales trained (0.7..1.35; the
three largest failed feature extraction), scale-outer => tid = si*181 + ai.
GT: Pattern03 vdm.csv scene 1 = (681.0, 459.0, 0 deg).
"""
import sys
import numpy as np

DUMP = sys.argv[1] if len(sys.argv) > 1 else r'C:\Users\Winston\AppData\Local\Temp\opencode\lvprobe\p0_dump.bin'
PCT = int(sys.argv[2]) if len(sys.argv) > 2 else 50
GT = (681.0, 459.0, 0.0)
ANCHOR = (635.5, 536.5)
N_ANG = 181
POS_TOL, ANG_TOL = 10.0, 5.0

raw = np.fromfile(DUMP, dtype=np.int32).reshape(-1, 7)
score = raw[:, 4].copy().view(np.float32)
ph, tid = raw[:, 0], raw[:, 3]
cx = raw[:, 1].astype(np.float64) - raw[:, 5] + ANCHOR[0]
cy = raw[:, 2].astype(np.float64) - raw[:, 6] + ANCHOR[1]
ang = ((tid % N_ANG) * 2.0) % 360
scl = tid // N_ANG
m1, m2 = ph == 1, ph == 2
print(f'{DUMP}  pct={PCT}  records={len(raw)} coarse={m1.sum()} l0={m2.sum()}')

# --- calibrate occl_pad (single constant) -------------------------------------
a0 = (ang <= 4) | (ang >= 356)
sel = m2 & a0
pad = 0
if PCT > 0:
    best, padb = -1.0, 0
    for p in range(0, 704, 8):
        d = np.hypot(cx[sel] - (GT[0] + p), cy[sel] - (GT[1] + p))
        s = float(((d <= 40.0) & (score[sel] > 60)).sum())
        if s > best:
            best, padb = s, p
    pad = padb
    print(f'occl_pad calibrated: {pad} (high-score angle-0 cands within 40px of GT: {best:.0f})')
else:
    d = np.hypot(cx[sel] - GT[0], cy[sel] - GT[1])
    print(f'pct=0 frame check: angle-0 cands within 40px of GT: {int((d<=40).sum())}, '
          f'max score {score[sel][d<=40].max():.1f}')
cx = cx - pad
cy = cy - pad

def near_gt(x, y, a):
    dd = np.abs(((a - GT[2] + 180) % 360) - 180)
    return (np.hypot(x - GT[0], y - GT[1]) <= POS_TOL) & (dd <= ANG_TOL)

# --- D1: duplicates-per-pose (16 px / 4 deg wrapped / same scale) --------------
for name, m in (('coarse', m1), ('l0', m2)):
    qx = np.round(cx[m] / 16).astype(np.int64)
    qy = np.round(cy[m] / 16).astype(np.int64)
    qa = (np.round(ang[m] / 4.0).astype(np.int64)) % 90      # wrap 360->0
    k = (qx << 40) + (qy << 20) + (qa << 5) + np.minimum(scl[m], 31)
    u2, c2 = np.unique(k, return_counts=True)
    cs = np.sort(c2)[::-1]
    ng = near_gt(cx[m], cy[m], ang[m])
    print(f'\n[{name}] n={m.sum()}  distinct poses (16px/4deg/scale)={len(u2)}  '
          f'flood ratio={m.sum()/len(u2):.2f}x')
    print(f'  cluster size: median={np.median(c2):.0f} p90={np.percentile(c2,90):.0f} '
          f'max={cs[0]}  singletons={np.sum(c2==1)} ({100*np.mean(c2==1):.0f}%)')
    print(f'  top-10 cluster sizes: {cs[:10].tolist()}')
    print(f'  GT window (10px/5deg): {ng.sum()} candidates, '
          f'max score {score[m][ng].max() if ng.any() else "-"}')

# --- P0.3: GT rank + recall-vs-K -----------------------------------------------
for name, m in (('coarse', m1), ('l0', m2)):
    ng = near_gt(cx[m], cy[m], ang[m])
    if not ng.any():
        print(f'\n[{name}] GT window EMPTY - cannot rank')
        continue
    s_gt = score[m][ng].max()
    rank = int((score[m] > s_gt).sum())
    print(f'\nGT {name} rank: {rank} (GT-window best {s_gt:.1f}, global max {score[m].max():.1f})')
    for K in (16, 64, 256, 1024, 4096, 16384, 65536):
        print(f'  recall@K={K:6d}: {"HIT" if rank < K else "MISS"}')
