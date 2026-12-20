"""Full recall-vs-K curve over Pattern03 (reviewer Q2/P0.3).

occl_pad is scene-independent (template-driven): 800 px, calibrated on scenes
1 and 6. GT poses from Pattern03/vdm.csv (VDM reference poses).
"""
import csv
import numpy as np

DUMPS = {
    '1.png': (681.000, 459.000, 0.000, 'p0_dump.bin'),
    '2.png': (558.16, 499.75, 307.11, 'p0_dump_s2.bin'),
    '3.png': (812.28, 557.53, 4.01, 'p0_dump_s3.bin'),
    '4.png': (854.37, 565.31, 4.01, 'p0_dump_s4.bin'),
    '5.png': (714.53, 445.44, 0.92, 'p0_dump_s5.bin'),
    '6.png': (20.50, 585.50, 36.00, 'p0_dump_s6.bin'),
    '7.png': (842.75, 531.49, 2.05, 'p0_dump_s7.bin'),
    '8.png': (912.11, 648.88, 3.16, 'p0_dump_s8.bin'),
}
PAD = 800
BASE = r'C:\Users\Winston\AppData\Local\Temp\opencode\lvprobe'
N_ANG = 181
KS = (16, 32, 64, 128, 256, 512, 1024, 4096)

ranks, rows = [], []
for scene, (gx, gy, ga, fn) in DUMPS.items():
    raw = np.fromfile(f'{BASE}\\{fn}', dtype=np.int32).reshape(-1, 7)
    score = raw[:, 4].copy().view(np.float32)
    ph, tid = raw[:, 0], raw[:, 3]
    cx = raw[:, 1].astype(np.float64) - raw[:, 5] + 635.5 - PAD
    cy = raw[:, 2].astype(np.float64) - raw[:, 6] + 536.5 - PAD
    ang = ((tid % N_ANG) * 2.0) % 360
    da = np.abs(((ang - ga + 180) % 360) - 180)
    m = ph == 2
    near = (np.hypot(cx[m] - gx, cy[m] - gy) <= 10) & (da[m] <= 5)
    if not near.any():
        print(f'{scene}: GT window EMPTY (10px/5deg)')
        ranks.append(None)
        rows.append((scene, None, int(m.sum())))
        continue
    s_gt = score[m][near].max()
    rank = int((score[m] > s_gt).sum())
    ranks.append(rank)
    rows.append((scene, rank, int(m.sum())))
    print(f'{scene}: l0={m.sum():8d}  GT best {s_gt:6.1f} (global {score[m].max():6.1f})  rank={rank}')

print('\nrecall-vs-K (l0 candidates, 8 scenes):')
for K in KS:
    hits = sum(1 for r in ranks if r is not None and r < K)
    print(f'  K={K:6d}: {hits}/{len(DUMPS)} scenes recalled'
          + ('   <- knee' if hits == len(DUMPS) else ''))
