"""P2.x acceptance timing: median + p95 of shm_find, before vs after.

Usage: p21_time.py <shm.dll> <f435|occl|occl512>
  f435   - default-path operating point (acceptance config: depth 2, refine 2,
           cap 16, thr 70, mm 16, angles -5..+5/1): every scene x 5 reps.
  occl   - Pattern03 flood operating point (2534 variants, 50% occlusion,
           thr 30, mm 1, global budget OFF): scene 1 x 21 reps.
  occl512- same, with shm_set_max_candidates_global(512) (production point:
           coarse scan dominates): scene 1 x 21 reps.
"""
import ctypes, sys, glob, os, time
import numpy as np, cv2

DLL, MODE = sys.argv[1], sys.argv[2]
shm = ctypes.WinDLL(DLL)
u8p = ctypes.POINTER(ctypes.c_uint8); i32 = ctypes.POINTER(ctypes.c_int32); f64 = ctypes.POINTER(ctypes.c_double)
shm.shm_create.restype = ctypes.c_void_p; shm.shm_create.argtypes = []
for fn, args in [('shm_set_config', [ctypes.c_void_p, ctypes.c_int32]),
                 ('shm_set_refine', [ctypes.c_void_p, ctypes.c_int32]),
                 ('shm_set_max_candidates', [ctypes.c_void_p, ctypes.c_int32]),
                 ('shm_set_max_candidates_global', [ctypes.c_void_p, ctypes.c_int32]),
                 ('shm_set_auto_contrast', [ctypes.c_void_p, ctypes.c_int32]),
                 ('shm_set_occlusion', [ctypes.c_void_p, ctypes.c_int32]),
                 ('shm_add_template', [ctypes.c_void_p, u8p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
                                       u8p, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
                                       ctypes.c_float, ctypes.c_float, ctypes.c_int32, ctypes.c_char_p]),
                 ('shm_find', [ctypes.c_void_p, u8p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
                               ctypes.c_char_p, ctypes.c_float, ctypes.c_int32, ctypes.c_float,
                               f64, f64, f64, f64, f64, i32])]:
    getattr(shm, fn).argtypes = args
shm.shm_last_error.restype = ctypes.c_char_p
def arr(m): return m.ctypes.data_as(u8p)

def timed(h, img, thr, mm, cls):
    xs = (ctypes.c_double * mm)(); ys = (ctypes.c_double * mm)(); an = (ctypes.c_double * mm)()
    sc = (ctypes.c_double * mm)(); sco = (ctypes.c_double * mm)(); n = ctypes.c_int32(0)
    t0 = time.perf_counter()
    rc = shm.shm_find(h, arr(img), img.shape[1], img.shape[0], img.strides[0], cls,
                      thr, mm, 0.5, xs, ys, an, sc, sco, ctypes.byref(n))
    dt = (time.perf_counter() - t0) * 1000
    assert rc == 0, shm.shm_last_error().decode()
    return dt

def report(tag, times):
    t = np.array(times)
    print(f'{tag}: n={len(t)} avg={t.mean():.2f} ms  med={np.median(t):.2f} ms  p95={np.percentile(t, 95):.2f} ms  '
          f'min={t.min():.2f} max={t.max():.2f}')

if MODE == 'f435':
    root = r'D:\OpenCode\Projects\BitmapAI\Image\F435'
    tpl = cv2.imread(root + r'\Template\Template_F435.png', 0)
    h = shm.shm_create()
    shm.shm_set_config(h, 2); shm.shm_set_refine(h, 2); shm.shm_set_max_candidates(h, 16)
    assert shm.shm_add_template(h, arr(tpl), tpl.shape[1], tpl.shape[0], tpl.strides[0], None,
                                -5, 11, 1, 1, 1, 1, 128, b'F') == 0
    times = []
    for p in sorted(glob.glob(root + r'\*.png')):
        img = cv2.imread(p, 0)
        for rep in range(5):
            times.append(timed(h, img, 70.0, 16, None))
    report('f435 default path', times)
else:
    tpl = cv2.GaussianBlur(cv2.imread(r'C:\Users\Winston\AppData\Local\Temp\opencode\hssm_work\p03_tpl.png', 0), (0, 0), 4)
    h = shm.shm_create()
    shm.shm_set_config(h, 2); shm.shm_set_refine(h, 2); shm.shm_set_max_candidates(h, 512)
    shm.shm_set_auto_contrast(h, 1); shm.shm_set_occlusion(h, 50)
    if MODE == 'occl512':
        shm.shm_set_max_candidates_global(h, 512)
    assert shm.shm_add_template(h, arr(tpl), tpl.shape[1], tpl.shape[0], tpl.strides[0], None,
                                0.0, 360.0, 2.0, 0.7, 1.5, 0.05, 128, b'S') == 0
    img = cv2.imread(r'D:\OpenCode\Projects\BitmapAI\Image\Pattern03\1.png', 0)
    times = [timed(h, img, 30.0, 1, b'S') for _ in range(21)]
    report(f'{MODE} scene1', times)
