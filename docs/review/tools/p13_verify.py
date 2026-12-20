"""P1.3 acceptance: shm_set_max_candidates_global recall + timing on Pattern03.

Trains the production occlusion operating point (shm_prof config) and finds
every scene with the budget off vs K=512, comparing against the VDM reference
poses in vdm.csv.
"""
import ctypes, csv, os, math, time
import numpy as np, cv2

DLL = r'D:\OpenCode\Projects\Bitmap_Vision\build\Release\shm.dll'
P03 = r'D:\OpenCode\Projects\BitmapAI\Image\Pattern03'
TPL = r'C:\Users\Winston\AppData\Local\Temp\opencode\hssm_work\p03_tpl.png'
POS_TOL, ANG_TOL = 12.0, 8.0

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
def candiff(a):
    a = a % 360.0
    return min(a, 360.0 - a)

tpl = cv2.imread(TPL, cv2.IMREAD_GRAYSCALE)
tpl = cv2.GaussianBlur(tpl, (0, 0), 4)
truth = {r['scene']: r for r in csv.DictReader(open(os.path.join(P03, 'vdm.csv')))}

h = shm.shm_create()
shm.shm_set_config(h, 2); shm.shm_set_refine(h, 2); shm.shm_set_max_candidates(h, 512)
shm.shm_set_auto_contrast(h, 1); shm.shm_set_occlusion(h, 50)
assert shm.shm_add_template(h, arr(tpl), tpl.shape[1], tpl.shape[0], tpl.strides[0], None,
                            0.0, 360.0, 2.0, 0.7, 1.5, 0.05, 128, b'S') == 0

M = 16
def find(img):
    xs = (ctypes.c_double * M)(); ys = (ctypes.c_double * M)(); an = (ctypes.c_double * M)()
    sc = (ctypes.c_double * M)(); sco = (ctypes.c_double * M)(); n = ctypes.c_int32(0)
    t0 = time.perf_counter()
    rc = shm.shm_find(h, arr(img), img.shape[1], img.shape[0], img.strides[0], b'S',
                      30.0, 1, 0.5, xs, ys, an, sc, sco, ctypes.byref(n))
    dt = (time.perf_counter() - t0) * 1000
    assert rc == 0, shm.shm_last_error().decode()
    return (xs[0], ys[0], an[0], sco[0], n.value), dt

for K in (0, 512):
    shm.shm_set_max_candidates_global(h, K)
    hits, times = 0, []
    print(f'\n--- shm_set_max_candidates_global({K}) ---')
    for scene in sorted(truth):
        t = truth[scene]
        gx, gy, ga = float(t['x']), float(t['y']), float(t['angle'])
        img = cv2.imread(os.path.join(P03, scene), cv2.IMREAD_GRAYSCALE)
        d, dt = find(img); times.append(dt)
        err = math.hypot(d[0] - gx, d[1] - gy)
        aerr = candiff(d[2] - ga)
        ok = err <= POS_TOL and aerr <= ANG_TOL
        hits += ok
        print(f'  {scene}: ({d[0]:7.1f},{d[1]:7.1f}) a={d[2]:6.1f} sc={d[3]:5.1f} '
              f'gt=({gx:.1f},{gy:.1f},{ga:.1f}) err={err:5.1f}px/{aerr:4.1f}deg '
              f'{"HIT" if ok else "MISS"} {dt:.0f}ms')
    print(f'  recall {hits}/8   time med={np.median(times):.0f} ms max={max(times):.0f} ms')
