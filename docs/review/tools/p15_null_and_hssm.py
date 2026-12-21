"""Experiment 015 probe B: null-score floor + HSSM template check, tight vs fixed.

(1) F435 null floor (note 010 method): TP min from shm_find at thr 10, null
    from shm_measure_null_score on the inpainted scene. Compare tight vs
    context+mask model: does the fixed recipe widen the TP-minus-null margin?
(2) HSSM: is tpl_nat_16.png a byte-exact crop of an HSSM scene (reviewer's
    "its template is also a crop")? If so, does guard/context training lift the
    coarse TP score (was 30-55 at thr 25)?
"""
import ctypes, csv, os, math, time, glob
import numpy as np, cv2

DLL = r'D:\OpenCode\Projects\Bitmap_Vision\build\Release\shm.dll'
F435 = r'D:\OpenCode\Projects\BitmapAI\Image\F435'
HSSM = r'D:\OpenCode\Projects\BitmapAI\Image\Bitmap_HSSM'
HW = r'C:\Users\Winston\AppData\Local\Temp\opencode\hssm_work'
PAD, GUARD = 12, 6

shm = ctypes.WinDLL(DLL)
u8p = ctypes.POINTER(ctypes.c_uint8); i32 = ctypes.POINTER(ctypes.c_int32); f64 = ctypes.POINTER(ctypes.c_double)
shm.shm_create.restype = ctypes.c_void_p; shm.shm_create.argtypes = []
for fn, args in [('shm_set_config', [ctypes.c_void_p, ctypes.c_int32]),
                 ('shm_set_refine', [ctypes.c_void_p, ctypes.c_int32]),
                 ('shm_set_max_candidates', [ctypes.c_void_p, ctypes.c_int32]),
                 ('shm_add_template', [ctypes.c_void_p, u8p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, u8p,
                     ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
                     ctypes.c_int32, ctypes.c_char_p]),
                 ('shm_find', [ctypes.c_void_p, u8p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_char_p,
                     ctypes.c_float, ctypes.c_int32, ctypes.c_float, f64, f64, f64, f64, f64, i32]),
                 ('shm_measure_null_score', [ctypes.c_void_p, u8p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
                     ctypes.c_char_p, ctypes.c_int32, ctypes.c_double, f64, f64, f64, i32])]:
    getattr(shm, fn).argtypes = args
shm.shm_last_error.restype = ctypes.c_char_p
def arr(m): return m.ctypes.data_as(u8p)

def mk(img, mask, angles=(0.0, 360.0)):
    h = shm.shm_create(); shm.shm_set_config(h, 2); shm.shm_set_refine(h, 2); shm.shm_set_max_candidates(h, 16)
    shm.shm_set_icp_float_points(h, 1); shm.shm_set_icp_corr(h, 1)
    rc = shm.shm_add_template(h, arr(img), img.shape[1], img.shape[0], img.strides[0],
                              arr(mask) if mask is not None else None,
                              angles[0], angles[1], 1.0, 1.0, 1.0, 1.0, 128, b'F')
    assert rc == 0, shm.shm_last_error().decode()
    return h

M = 16
def find_raw(img, h, thr):
    xs = (ctypes.c_double * M)(); ys = (ctypes.c_double * M)(); an = (ctypes.c_double * M)()
    sc = (ctypes.c_double * M)(); sco = (ctypes.c_double * M)(); n = ctypes.c_int32(0)
    assert shm.shm_find(h, arr(img), img.shape[1], img.shape[0], img.strides[0], b'F',
                        thr, M, 0.5, xs, ys, an, sc, sco, ctypes.byref(n)) == 0
    return [(xs[i], ys[i], sco[i]) for i in range(n.value)]

def null_max(img, h):
    mean = ctypes.c_double(); p99 = ctypes.c_double(); mx = ctypes.c_double(); poses = ctypes.c_int32()
    rc = shm.shm_measure_null_score(h, arr(img), img.shape[1], img.shape[0], img.strides[0], b'F',
                                    8, 10.0, ctypes.byref(mean), ctypes.byref(p99), ctypes.byref(mx), ctypes.byref(poses))
    assert rc == 0, shm.shm_last_error().decode()
    return mx.value

# ---- (1) F435 null floor: tight vs context+mask ------------------------------
truth = {r['scene']: r for r in csv.DictReader(open(os.path.join(F435, 'truth.csv')))}
tpl = cv2.imread(os.path.join(F435, 'Template', 'Template_F435.png'), cv2.IMREAD_GRAYSCALE)
sc0 = cv2.imread(os.path.join(F435, '112_46_P.png'), cv2.IMREAD_GRAYSCALE)
th, tw = tpl.shape
padded = np.ascontiguousarray(sc0[215-PAD:215+th+PAD, 256-PAD:256+tw+PAD])
m_ctx = np.zeros_like(padded); m_ctx[PAD:PAD+th, PAD:PAD+tw] = 255
models = [('tight', mk(tpl, None)), ('context+mask', mk(padded, m_ctx))]
print('== F435 null floor (note 010 method) ==')
for label, h in models:
    print(f'  [{label}]  {"scene":16s}{"TPmin":>7s}{"nullmax":>9s}{"margin":>8s}')
    for name in sorted(truth):
        img = cv2.imread(os.path.join(F435, name), cv2.IMREAD_GRAYSCALE)
        t = truth[name]; gx, gy = float(t['x']), float(t['y'])
        tp = [s for (dx, dy, s) in find_raw(img, h, 10.0) if math.hypot(dx-gx, dy-gy) <= 15]
        msk = np.zeros(img.shape, np.uint8)
        cv2.circle(msk, (int(gx), int(gy)), int(math.hypot(th, tw)/2)+20, 255, -1)
        nmx = null_max(cv2.inpaint(img, msk, 8, cv2.INPAINT_TELEA), h)
        tps = min(tp) if tp else float('nan')
        print(f'          {name:16s}{tps:7.1f}{nmx:9.1f}{tps-nmx:8.1f}')

# ---- (2) HSSM: is the template a byte-exact crop? ----------------------------
print('\n== HSSM template crop check ==')
htpl = cv2.imread(os.path.join(HW, 'tpl_nat_16.png'), cv2.IMREAD_GRAYSCALE)
scenes = sorted(glob.glob(os.path.join(HSSM, '*.png')))
best = None
for sp in scenes:
    im = cv2.imread(sp, cv2.IMREAD_GRAYSCALE)
    if im.shape[0] < htpl.shape[0] or im.shape[1] < htpl.shape[1]:
        continue
    res = cv2.matchTemplate(im, htpl, cv2.TM_SQDIFF); mn, _, loc, _ = cv2.minMaxLoc(res)
    sd = mn/(htpl.shape[0]*htpl.shape[1])
    if best is None or sd < best[0]:
        best = (sd, os.path.basename(sp), loc)
print(f'  best match: {best[1]} at {best[2]}, sq-diff/px = {best[0]:.4f} '
      f'({"byte-exact crop" if best[0] < 0.01 else "NOT byte-exact - HSSM tpl is a natural/averaged template, not a scene crop"})')
