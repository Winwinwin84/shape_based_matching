"""P4.4 decisive test: does (score, clutter) separate TP from confusers better
than score alone, on HSSM (where exp 010 showed the raw score CANNOT separate)?

Per scene: pair every detection with (raw score, clutter at r=10 default).
Metrics:
  AUC(score), AUC(clutter) for confuser-vs-TP ranking.
  Best accept-rule "score >= s0 AND clutter <= c0" tuned to keep ALL TPs:
    s0 = min TP score, c0 = max TP clutter (only all-TP-preserving choice).
    Report % of confusers it removes; compare vs score-only (c0 = inf).
  Same at 90% TP retention (drop the worst TP).
"""
import ctypes, glob, os, math
import numpy as np, cv2
import sys
sys.path.insert(0, r'C:\Users\Winston\AppData\Local\Temp\opencode\hssm_work')
from eval_hssm import VDM

DLL = r'D:\OpenCode\Projects\Bitmap_Vision\build\Release\shm.dll'
shm = ctypes.WinDLL(DLL)
u8p = ctypes.POINTER(ctypes.c_uint8); i32 = ctypes.POINTER(ctypes.c_int32); f64 = ctypes.POINTER(ctypes.c_double)
shm.shm_create.restype = ctypes.c_void_p; shm.shm_create.argtypes = []
for fn, args in [('shm_set_config', [ctypes.c_void_p, ctypes.c_int32]),
                 ('shm_set_refine', [ctypes.c_void_p, ctypes.c_int32]),
                 ('shm_set_max_candidates', [ctypes.c_void_p, ctypes.c_int32]),
                 ('shm_set_score_relax', [ctypes.c_void_p, ctypes.c_float]),
                 ('shm_set_feature_sensitivity', [ctypes.c_void_p, ctypes.c_float, ctypes.c_int32]),
                 ('shm_add_template', [ctypes.c_void_p, u8p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
                                       u8p, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
                                       ctypes.c_float, ctypes.c_float, ctypes.c_int32, ctypes.c_char_p]),
                 ('shm_find', [ctypes.c_void_p, u8p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
                               ctypes.c_char_p, ctypes.c_float, ctypes.c_int32, ctypes.c_float,
                               f64, f64, f64, f64, f64, i32]),
                 ('shm_measure_clutter', [ctypes.c_void_p, u8p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
                                          ctypes.c_char_p, ctypes.c_int32,
                                          ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                                          ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                                          ctypes.c_void_p])]:
    getattr(shm, fn).argtypes = args
shm.shm_last_error.restype = ctypes.c_char_p
def arr(m): return m.ctypes.data_as(u8p)

M = 96
h = shm.shm_create(); shm.shm_set_config(h, 2); shm.shm_set_refine(h, 2); shm.shm_set_max_candidates(h, 96)
shm.shm_set_score_relax(h, 0.3); shm.shm_set_feature_sensitivity(h, 25, 3)
tpl = np.ascontiguousarray(cv2.imread(r'C:\Users\Winston\AppData\Local\Temp\opencode\hssm_work\tpl_nat_16.png', 0))
assert shm.shm_add_template(h, arr(tpl), tpl.shape[1], tpl.shape[0], tpl.strides[0], None,
                            0, 0, 1, 1, 1, 1, 128, b'T0') == 0

def auc(pos, neg):
    # P(neg > pos) with 0.5 ties: does the metric rank confusers above TPs?
    allv = np.array(pos + neg); order = allv.argsort()
    ranks = np.empty(len(allv)); ranks[order] = np.arange(1, len(allv) + 1)
    rp = ranks[:len(pos)].sum()
    return (rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))

print(f'{"scene":14s} {"nTP":>3s} {"nCF":>4s} {"AUC_sc":>6s} {"AUC_cl":>6s} '
      f'{"CFrem_sc%":>9s} {"CFrem_2D%":>9s} {"CFrem_sc90%":>11s} {"CFrem_2D90%":>11s}')
tot = {'ntp': 0, 'ncf': 0, 'sc': 0, '2d': 0, 'sc90': 0, '2d90': 0}
for p in sorted(glob.glob(r'D:\OpenCode\Projects\BitmapAI\Image\Bitmap_HSSM\*.png')):
    name = os.path.basename(p); gt = VDM[name]
    img = np.ascontiguousarray(cv2.imread(p, 0))
    xs = (ctypes.c_double * M)(); ys = (ctypes.c_double * M)(); an = (ctypes.c_double * M)()
    sc = (ctypes.c_double * M)(); sco = (ctypes.c_double * M)(); n = ctypes.c_int32(0)
    rc = shm.shm_find(h, arr(img), img.shape[1], img.shape[0], img.strides[0], b'T0',
                      10.0, M, 0.5, xs, ys, an, sc, sco, ctypes.byref(n))
    assert rc == 0, shm.shm_last_error().decode()
    det = [(xs[i], ys[i], an[i], sco[i]) for i in range(n.value)]  # sco = scores (4th array is scales!)
    pairs = sorted((math.hypot(d[0]-gx, d[1]-gy), i, j)
                   for i, (gx, gy) in enumerate(gt) for j, d in enumerate(det)
                   if math.hypot(d[0]-gx, d[1]-gy) <= 15)
    used_g, used_d = set(), set()
    for d_, i, j in pairs:
        if i in used_g or j in used_d: continue
        used_g.add(i); used_d.add(j)
    tp_idx, cf_idx = sorted(used_d), [j for j in range(n.value) if j not in used_d]
    # clutter for all detections in one batch call
    bx = (ctypes.c_double * n.value)(*[d[0] for d in det])
    by = (ctypes.c_double * n.value)(*[d[1] for d in det])
    ba = (ctypes.c_double * n.value)(*[d[2] for d in det])
    bs = (ctypes.c_double * n.value)(*([1.0] * n.value))
    cl = (ctypes.c_double * n.value)()
    rc = shm.shm_measure_clutter(h, arr(img), img.shape[1], img.shape[0], img.strides[0], b'T0',
                                 n.value, bx, by, ba, bs, 0, cl, None, None, None)
    assert rc == 0, shm.shm_last_error().decode()
    tp_s = [det[j][3] for j in tp_idx]; tp_c = [cl[j] for j in tp_idx]
    cf_s = [det[j][3] for j in cf_idx]; cf_c = [cl[j] for j in cf_idx]
    if not tp_s or not cf_s: continue
    a_sc, a_cl = auc(tp_s, cf_s), auc(tp_c, cf_c)
    # all-TP-preserving rules
    s0, c0 = min(tp_s), max(tp_c)
    rem_sc = sum(1 for s in cf_s if s < s0)
    rem_2d = sum(1 for s, c in zip(cf_s, cf_c) if s < s0 or c > c0)
    # 90% TP retention: keep the top-keep TPs by score (consistent subset),
    # s0/c0 from that subset; maximize confuser removal over keep counts.
    best_sc90 = best_2d90 = 0
    order = sorted(range(len(tp_s)), key=lambda i: -tp_s[i])
    for keep in range(max(1, math.ceil(0.9 * len(tp_s))), len(tp_s) + 1):
        sub = order[:keep]
        s0b = min(tp_s[i] for i in sub)
        best_sc90 = max(best_sc90, sum(1 for s in cf_s if s < s0b))
        c0b = max(tp_c[i] for i in sub)
        best_2d90 = max(best_2d90, sum(1 for s, c in zip(cf_s, cf_c) if s < s0b or c > c0b))
    print(f'{name:14s} {len(tp_s):3d} {len(cf_s):4d} {a_sc:6.3f} {a_cl:6.3f} '
          f'{100*rem_sc/len(cf_s):9.1f} {100*rem_2d/len(cf_s):9.1f} '
          f'{100*best_sc90/len(cf_s):11.1f} {100*best_2d90/len(cf_s):11.1f}')
    tot['ntp'] += len(tp_s); tot['ncf'] += len(cf_s)
    tot['sc'] += rem_sc; tot['2d'] += rem_2d; tot['sc90'] += best_sc90; tot['2d90'] += best_2d90
print(f'{"TOTAL":14s} {tot["ntp"]:3d} {tot["ncf"]:4d} {"":6s} {"":6s} '
      f'{100*tot["sc"]/tot["ncf"]:9.1f} {100*tot["2d"]/tot["ncf"]:9.1f} '
      f'{100*tot["sc90"]/tot["ncf"]:11.1f} {100*tot["2d90"]/tot["ncf"]:11.1f}')
shm.shm_destroy(h)
