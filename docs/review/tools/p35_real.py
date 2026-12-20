"""P3.5a real-data check: corr_mode 0 vs 1 on F435 + HSSM (refine 2 + float
points, no verify). DS6 showed the tail collapse; this checks no regression
on production parts: TP position error + detection counts."""
import ctypes, os, math, csv, glob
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
                 ('shm_set_icp_float_points', [ctypes.c_void_p, ctypes.c_int32]),
                 ('shm_set_icp_corr', [ctypes.c_void_p, ctypes.c_int32]),
                 ('shm_add_template', [ctypes.c_void_p, u8p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
                                       u8p, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
                                       ctypes.c_float, ctypes.c_float, ctypes.c_int32, ctypes.c_char_p]),
                 ('shm_find', [ctypes.c_void_p, u8p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
                               ctypes.c_char_p, ctypes.c_float, ctypes.c_int32, ctypes.c_float,
                               f64, f64, f64, f64, f64, i32])]:
    getattr(shm, fn).argtypes = args
shm.shm_last_error.restype = ctypes.c_char_p
def arr(m): return m.ctypes.data_as(u8p)

M = 96
def find(h, img, cls, thr):
    xs = (ctypes.c_double * M)(); ys = (ctypes.c_double * M)(); an = (ctypes.c_double * M)()
    sc = (ctypes.c_double * M)(); sco = (ctypes.c_double * M)(); n = ctypes.c_int32(0)
    rc = shm.shm_find(h, arr(img), img.shape[1], img.shape[0], img.strides[0], cls,
                      thr, M, 0.5, xs, ys, an, sc, sco, ctypes.byref(n))
    assert rc == 0, shm.shm_last_error().decode()
    return [(xs[i], ys[i]) for i in range(n.value)]

def greedy(det, gt, rad=15):
    pairs = sorted((math.hypot(d[0]-g[0], d[1]-g[1]), j, i)
                   for i, g in enumerate(gt) for j, d in enumerate(det)
                   if math.hypot(d[0]-g[0], d[1]-g[1]) <= rad)
    ug, ud = set(), set()
    match = {}
    for _, j, i in pairs:
        if i in ug or j in ud: continue
        ug.add(i); ud.add(j); match[j] = i
    errs = [math.hypot(det[j][0]-gt[i][0], det[j][1]-gt[i][1]) for j, i in match.items()]
    return len(ud), len(ug), errs

# ---- F435 ----
SRC = r'D:\OpenCode\Projects\BitmapAI\Image\F435'
truth = {r['scene']: r for r in csv.DictReader(open(os.path.join(SRC, 'truth.csv')))}
tpl = cv2.imread(os.path.join(SRC, 'Template', 'Template_F435.png'), cv2.IMREAD_GRAYSCALE)
h = shm.shm_create(); shm.shm_set_config(h, 2); shm.shm_set_refine(h, 2); shm.shm_set_max_candidates(h, 16)
shm.shm_set_icp_float_points(h, 1)
assert shm.shm_add_template(h, arr(tpl), tpl.shape[1], tpl.shape[0], tpl.strides[0], None,
                            0.0, 360.0, 1.0, 1.0, 1.0, 1.0, 128, b'F') == 0
print('F435 (refine2+float):')
for mode in (0, 1):
    shm.shm_set_icp_corr(h, mode)
    errs = []
    for name in sorted(truth):
        p = os.path.join(SRC, name)
        if not os.path.exists(p): continue
        img = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        t = truth[name]
        ud, ng, e = greedy(find(h, img, b'F', 60.0), [(float(t['x']), float(t['y']))])
        errs += e
    print(f'  corr={mode}: TP={len(errs)}/5 pos med={np.median(errs):.3f} max={max(errs):.3f}')
shm.shm_destroy(h)

# ---- HSSM (raw scores, no verify; production training config) ----
h2 = shm.shm_create(); shm.shm_set_config(h2, 2); shm.shm_set_refine(h2, 2); shm.shm_set_max_candidates(h2, 96)
shm.shm_set_score_relax(h2, 0.3); shm.shm_set_feature_sensitivity(h2, 25, 3)
shm.shm_set_icp_float_points(h2, 1)
tpl2 = np.ascontiguousarray(cv2.imread(r'C:\Users\Winston\AppData\Local\Temp\opencode\hssm_work\tpl_nat_16.png', 0))
assert shm.shm_add_template(h2, arr(tpl2), tpl2.shape[1], tpl2.shape[0], tpl2.strides[0], None,
                            0, 0, 1, 1, 1, 1, 128, b'T0') == 0
print('HSSM (refine2+float, thr 25, no verify):')
for mode in (0, 1):
    shm.shm_set_icp_corr(h2, mode)
    errs, ntot, nfp = [], 0, 0
    for p in sorted(glob.glob(r'D:\OpenCode\Projects\BitmapAI\Image\Bitmap_HSSM\*.png')):
        name = os.path.basename(p); gt = VDM[name]
        img = np.ascontiguousarray(cv2.imread(p, 0))
        det = find(h2, img, b'T0', 25.0)
        ud, ng, e = greedy(det, gt)
        errs += e; ntot += len(det); nfp += len(det) - ud
    print(f'  corr={mode}: TP={len(errs)}/90 pos med={np.median(errs):.3f} p95={np.percentile(errs,95):.3f} '
          f'max={max(errs):.3f}  dets={ntot} FP={nfp}')
shm.shm_destroy(h2)
