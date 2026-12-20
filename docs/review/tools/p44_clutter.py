"""P4.4 experiment: clutter + contrast on F435 and HSSM (Q8 validation).

Reviewer warning to test: "on grid parts true instances also have
neighbours; evaluate on F435 grid confusers before trusting it".
F435: clutter at TP poses vs null poses (masked scene).
HSSM: clutter at TP poses vs confuser poses (where the raw score FAILED to
separate in exp 010 - does the second axis separate?).
"""
import ctypes, glob, os, math, csv, sys
import numpy as np, cv2

DLL = r'D:\OpenCode\Projects\Bitmap_Vision\build\Release\shm.dll'
sys.path.insert(0, r'C:\Users\Winston\AppData\Local\Temp\opencode\hssm_work')
from eval_hssm import VDM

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
                                          ctypes.c_int32,
                                          ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p])]:
    getattr(shm, fn).argtypes = args
shm.shm_last_error.restype = ctypes.c_char_p
def arr(m): return m.ctypes.data_as(u8p)

M = 96
def find_raw(shm, h, img, cls, thr=10.0):
    xs = (ctypes.c_double * M)(); ys = (ctypes.c_double * M)(); an = (ctypes.c_double * M)()
    sc = (ctypes.c_double * M)(); sco = (ctypes.c_double * M)(); n = ctypes.c_int32(0)
    rc = shm.shm_find(h, arr(img), img.shape[1], img.shape[0], img.strides[0], cls,
                      thr, M, 0.5, xs, ys, an, sc, sco, ctypes.byref(n))
    assert rc == 0, shm.shm_last_error().decode()
    return [(xs[i], ys[i], an[i], sc[i], sco[i]) for i in range(n.value)]

def clutter(shm, h, img, cls, poses, radius=0):
    n = len(poses)
    xs = (ctypes.c_double * n)(*[p[0] for p in poses]); ys = (ctypes.c_double * n)(*[p[1] for p in poses])
    an = (ctypes.c_double * n)(*[p[2] for p in poses]); sc = (ctypes.c_double * n)(*[p[3] for p in poses])
    cl = (ctypes.c_double * n)(); co = (ctypes.c_double * n)()
    rc = shm.shm_measure_clutter(h, arr(img), img.shape[1], img.shape[0], img.strides[0], cls,
                                 n, xs, ys, an, sc, radius, cl, co, None, None)
    assert rc == 0, shm.shm_last_error().decode()
    return list(cl), list(co)

# ---------- F435: TP clutter vs masked-scene clutter ----------
SRC = r'D:\OpenCode\Projects\BitmapAI\Image\F435'
truth = {r['scene']: r for r in csv.DictReader(open(os.path.join(SRC, 'truth.csv')))}
tpl = cv2.imread(os.path.join(SRC, 'Template', 'Template_F435.png'), cv2.IMREAD_GRAYSCALE)
h = shm.shm_create(); shm.shm_set_config(h, 2); shm.shm_set_refine(h, 2); shm.shm_set_max_candidates(h, 16)
assert shm.shm_add_template(h, arr(tpl), tpl.shape[1], tpl.shape[0], tpl.strides[0], None,
                            0.0, 360.0, 1.0, 1.0, 1.0, 1.0, 128, b'F') == 0
print('--- F435 (TP pose vs masked background poses), radius sweep ---')
for RAD in (3, 6, 10, 16):
    print(f'  radius={RAD}')
    for name in sorted(truth):
        p = os.path.join(SRC, name)
        if not os.path.exists(p): continue
        img = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        t = truth[name]; gx, gy = float(t['x']), float(t['y'])
        det = find_raw(shm, h, img, b'F')
        tp = [d for d in det if math.hypot(d[0]-gx, d[1]-gy) <= 15]
        cl_tp, co_tp = clutter(shm, h, img, b'F', tp[:1], RAD) if tp else ([float('nan')], [float('nan')])
        msk = np.zeros(img.shape, np.uint8)
        r = int(math.hypot(tpl.shape[0], tpl.shape[1]) / 2) + 20
        cv2.circle(msk, (int(gx), int(gy)), r, 255, -1)
        masked = cv2.inpaint(img, msk, 8, cv2.INPAINT_TELEA)
        H, W = img.shape
        bg = [(float(x), float(y), 0.0, 1.0, 0.0) for y in range(60, H-60, 120) for x in range(60, W-60, 120)]
        cl_bg, _ = clutter(shm, h, masked, b'F', bg, RAD)
        print(f'    {name:16s} cl(TP)={cl_tp[0]:9.1f} co(TP)={co_tp[0]:5.0f} '
              f'cl(mask)med={np.median(cl_bg):9.1f} max={max(cl_bg):9.1f}')
shm.shm_destroy(h)

# ---------- HSSM: TP vs confuser clutter (where score failed to separate) ----------
h2 = shm.shm_create(); shm.shm_set_config(h2, 2); shm.shm_set_refine(h2, 2); shm.shm_set_max_candidates(h2, 96)
shm.shm_set_score_relax(h2, 0.3); shm.shm_set_feature_sensitivity(h2, 25, 3)
tpl2 = np.ascontiguousarray(cv2.imread(r'C:\Users\Winston\AppData\Local\Temp\opencode\hssm_work\tpl_nat_16.png', 0))
assert shm.shm_add_template(h2, arr(tpl2), tpl2.shape[1], tpl2.shape[0], tpl2.strides[0], None,
                            0, 0, 1, 1, 1, 1, 128, b'T0') == 0
print('--- HSSM (clutter at TP vs confuser poses; exp 010 showed scores overlap), radius sweep ---')
for RAD in (3, 6, 10, 16):
    print(f'  radius={RAD}')
    for p in sorted(glob.glob(r'D:\OpenCode\Projects\BitmapAI\Image\Bitmap_HSSM\*.png')):
        name = os.path.basename(p); gt = VDM[name]
        img = np.ascontiguousarray(cv2.imread(p, 0))
        det = find_raw(shm, h2, img, b'T0')
        pairs = sorted((math.hypot(d[0]-gx, d[1]-gy), i, j)
                       for i, (gx, gy) in enumerate(gt) for j, d in enumerate(det)
                       if math.hypot(d[0]-gx, d[1]-gy) <= 15)
        used_g, used_d = set(), set()
        for d_, i, j in pairs:
            if i in used_g or j in used_d: continue
            used_g.add(i); used_d.add(j)
        tp = [det[j] for j in sorted(used_d)]
        conf = [d for j, d in enumerate(det) if j not in used_d]
        cl_tp, co_tp = clutter(shm, h2, img, b'T0', tp, RAD) if tp else ([np.nan], [np.nan])
        cl_c, co_c = clutter(shm, h2, img, b'T0', conf, RAD) if conf else ([np.nan], [np.nan])
        print(f'    {name:14s} cl(TP) med={np.median(cl_tp):8.1f} max={np.max(cl_tp):8.1f} '
              f'cl(conf) med={np.median(cl_c):8.1f} max={np.max(cl_c) if cl_c else float("nan"):8.1f} '
              f'co(TP)={np.median(co_tp):5.0f} co(conf)={np.median(co_c) if co_c else float("nan"):5.0f}')
shm.shm_destroy(h2)
