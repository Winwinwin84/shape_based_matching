"""Timing aggregation probe: min/avg/max per find() for datasets without a
recorded per-image time (DS6, DS7, Pattern02), production configs, one session.
F435 comes from re-running f435_sanity.py (parses its own per-image output);
HSSM from the p50= fields in fast_final.txt; Pattern03 from p21_time.py occl.
NOTE: this machine shows cross-session timing drift; treat as same-session set.
"""
import ctypes, csv, os, statistics as st, time
import numpy as np, cv2

DLL = r'D:\OpenCode\Projects\Bitmap_Vision\build\Release\shm.dll'
shm = ctypes.WinDLL(DLL)
u8p = ctypes.POINTER(ctypes.c_uint8); i32 = ctypes.POINTER(ctypes.c_int32); f64 = ctypes.POINTER(ctypes.c_double)
shm.shm_create.restype = ctypes.c_void_p; shm.shm_create.argtypes = []
for fn, args in [('shm_set_config', [ctypes.c_void_p, ctypes.c_int32]),
                 ('shm_set_refine', [ctypes.c_void_p, ctypes.c_int32]),
                 ('shm_set_max_candidates', [ctypes.c_void_p, ctypes.c_int32]),
                 ('shm_set_icp_float_points', [ctypes.c_void_p, ctypes.c_int32]),
                 ('shm_set_icp_corr', [ctypes.c_void_p, ctypes.c_int32]),
                 ('shm_set_icp_scale', [ctypes.c_void_p, ctypes.c_int32]),
                 ('shm_add_template', [ctypes.c_void_p, u8p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, u8p,
                     ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
                     ctypes.c_int32, ctypes.c_char_p]),
                 ('shm_add_template_roi', [ctypes.c_void_p, u8p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
                     ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
                     ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
                     ctypes.c_int32, ctypes.c_char_p]),
                 ('shm_find', [ctypes.c_void_p, u8p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_char_p,
                     ctypes.c_float, ctypes.c_int32, ctypes.c_float, f64, f64, f64, f64, f64, i32])]:
    getattr(shm, fn).argtypes = args
shm.shm_last_error.restype = ctypes.c_char_p
def arr(m): return m.ctypes.data_as(u8p)

M = 16
def timed(h, img, thr, cls):
    xs = (ctypes.c_double * M)(); ys = (ctypes.c_double * M)(); an = (ctypes.c_double * M)()
    sc = (ctypes.c_double * M)(); sco = (ctypes.c_double * M)(); n = ctypes.c_int32(0)
    t0 = time.perf_counter()
    rc = shm.shm_find(h, arr(img), img.shape[1], img.shape[0], img.strides[0], cls,
                      thr, M, 0.5, xs, ys, an, sc, sco, ctypes.byref(n))
    dt = (time.perf_counter() - t0) * 1000
    assert rc == 0, shm.shm_last_error().decode()
    return dt

def report(tag, times):
    t = np.array(times)
    print(f'{tag:26s} n={len(t):4d} min={t.min():6.1f} avg={t.mean():6.1f} med={np.median(t):6.1f} max={t.max():7.1f} ms')

ROI = (256, 215, 287, 228); PAD = 12
F435 = r'D:\OpenCode\Projects\BitmapAI\Image\F435'
src = cv2.imread(os.path.join(F435, '112_46_P.png'), cv2.IMREAD_GRAYSCALE)

# ---- DS6: context recipe, refine 2 + float + corr, thr 60 (ds6_run config) --
h = shm.shm_create(); shm.shm_set_config(h, 2); shm.shm_set_refine(h, 2); shm.shm_set_max_candidates(h, 16)
shm.shm_set_icp_float_points(h, 1); shm.shm_set_icp_corr(h, 1)
assert shm.shm_add_template_roi(h, arr(src), src.shape[1], src.shape[0], src.strides[0],
                                *ROI, PAD, 0.0, 360.0, 1.0, 1.0, 1.0, 1.0, 128, b'F') == 0
D6 = r'D:\OpenCode\Projects\BitmapAI\Image\DS6'
ts = [timed(h, cv2.imread(os.path.join(D6, 'images', r['image']), cv2.IMREAD_GRAYSCALE), 60.0, b'F')
      for r in csv.DictReader(open(os.path.join(D6, 'manifest.csv')))]
report('DS6 (288, ctx, thr60)', ts)
shm.shm_destroy(h)

# ---- DS7: context recipe, scale ICP on, thr 50 (p32 production config) ------
h = shm.shm_create(); shm.shm_set_config(h, 2); shm.shm_set_refine(h, 2); shm.shm_set_max_candidates(h, 16)
shm.shm_set_icp_float_points(h, 1); shm.shm_set_icp_scale(h, 1)
assert shm.shm_add_template_roi(h, arr(src), src.shape[1], src.shape[0], src.strides[0],
                                *ROI, PAD, 0.0, 0.0, 1.0, 0.9, 1.1, 0.05, 128, b'S') == 0
D7 = r'D:\OpenCode\Projects\BitmapAI\Image\DS7'
ts = [timed(h, cv2.imread(os.path.join(D7, 'images', r['image']), cv2.IMREAD_GRAYSCALE), 50.0, b'S')
      for r in csv.DictReader(open(os.path.join(D7, 'manifest.csv')))]
report('DS7 (68, ctx scale, t50)', ts)
shm.shm_destroy(h)

# ---- Pattern02: single scene, context recipe (roi on its own source) --------
P2 = r'D:\OpenCode\Projects\BitmapAI\Image\Pattern02'
tpl2 = cv2.imread(os.path.join(P2, 'Template', 'Template.png'), cv2.IMREAD_GRAYSCALE)
sc2 = cv2.imread(os.path.join(P2, 'Pattern022.png'), cv2.IMREAD_GRAYSCALE)
h = shm.shm_create(); shm.shm_set_config(h, 2); shm.shm_set_refine(h, 2); shm.shm_set_max_candidates(h, 16)
shm.shm_set_auto_contrast(h, 1); shm.shm_set_occlusion(h, 50)
assert shm.shm_add_template_roi(h, arr(sc2), sc2.shape[1], sc2.shape[0], sc2.strides[0],
                                323, 5, tpl2.shape[1], tpl2.shape[0], PAD,
                                0.0, 360.0, 1.0, 0.0, 0.0, 0.0, 128, b'P') == 0
report('Pattern02 (1 scene x10)', [timed(h, sc2, 30.0, b'P') for _ in range(10)])
shm.shm_destroy(h)

# ---- HSSM: per-scene single-find times recorded in fast_final.txt -----------
vals = []
for line in open(r'C:\Users\Winston\AppData\Local\Temp\opencode\hssm_work\fast_final.txt'):
    if 'p50=' in line:
        vals.append(float(line.split('p50=')[1].split()[0]))
report(f'HSSM (10 scenes, thr25)*', vals)
