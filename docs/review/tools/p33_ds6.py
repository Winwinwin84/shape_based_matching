"""P3.3 A/B: sub-pixel estimator parabola vs centroid on DS6 (exact GT).

refine 1 (position only): the estimator IS the result.
refine 2 (ICP): the estimator only seeds the ICP.
Also reports per-angle systematic |bias| - the parabola's spread bias is
systematic and rotates with the pose; the centroid should flatten it.
"""
import ctypes, csv, os, math
import numpy as np, cv2

DLL = r'D:\OpenCode\Projects\Bitmap_Vision\build\Release\shm.dll'
DST = r'D:\OpenCode\Projects\BitmapAI\Image\DS6'

shm = ctypes.WinDLL(DLL)
u8p = ctypes.POINTER(ctypes.c_uint8); i32 = ctypes.POINTER(ctypes.c_int32); f64 = ctypes.POINTER(ctypes.c_double)
shm.shm_create.restype = ctypes.c_void_p; shm.shm_create.argtypes = []
for fn, args in [('shm_set_config', [ctypes.c_void_p, ctypes.c_int32]),
                 ('shm_set_refine', [ctypes.c_void_p, ctypes.c_int32]),
                 ('shm_set_max_candidates', [ctypes.c_void_p, ctypes.c_int32]),
                 ('shm_set_subpixel_estimator', [ctypes.c_void_p, ctypes.c_int32]),
                 ('shm_set_icp_float_points', [ctypes.c_void_p, ctypes.c_int32]),
                 ('shm_add_template', [ctypes.c_void_p, u8p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
                                       u8p, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
                                       ctypes.c_float, ctypes.c_float, ctypes.c_int32, ctypes.c_char_p]),
                 ('shm_find', [ctypes.c_void_p, u8p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
                               ctypes.c_char_p, ctypes.c_float, ctypes.c_int32, ctypes.c_float,
                               f64, f64, f64, f64, f64, i32])]:
    getattr(shm, fn).argtypes = args
shm.shm_last_error.restype = ctypes.c_char_p
def arr(m): return m.ctypes.data_as(u8p)

tpl = cv2.imread(os.path.join(DST, 'Template', 'Template_F435.png'), cv2.IMREAD_GRAYSCALE)
rows = list(csv.DictReader(open(os.path.join(DST, 'manifest.csv'))))
imgs = {r['image']: cv2.imread(os.path.join(DST, 'images', r['image']), cv2.IMREAD_GRAYSCALE) for r in rows}

h = shm.shm_create()
shm.shm_set_config(h, 2); shm.shm_set_max_candidates(h, 16)
assert shm.shm_add_template(h, arr(tpl), tpl.shape[1], tpl.shape[0], tpl.strides[0], None,
                            0.0, 360.0, 1.0, 1.0, 1.0, 1.0, 128, b'F') == 0
M = 16
def find(img):
    xs = (ctypes.c_double * M)(); ys = (ctypes.c_double * M)(); an = (ctypes.c_double * M)()
    sc = (ctypes.c_double * M)(); sco = (ctypes.c_double * M)(); n = ctypes.c_int32(0)
    rc = shm.shm_find(h, arr(img), img.shape[1], img.shape[0], img.strides[0], b'F',
                      60.0, M, 0.5, xs, ys, an, sc, sco, ctypes.byref(n))
    assert rc == 0, shm.shm_last_error().decode()
    return (xs[0], ys[0]) if n.value else None

def run(tag):
    res = []
    for r in rows:
        tx, ty = float(r['truth_x']), float(r['truth_y'])
        d = find(imgs[r['image']])
        if d:
            res.append((float(r['angle']), d[0] - tx, d[1] - ty, math.hypot(d[0] - tx, d[1] - ty)))
    pe = np.array([x[3] for x in res])
    d = {}
    for a, ex, ey, _ in res:
        d.setdefault(a, []).append((ex, ey))
    bias = np.array([math.hypot(np.mean([p[0] for p in v]), np.mean([p[1] for p in v])) for v in d.values()])
    print(f'{tag}: n={len(res)} pos med={np.median(pe):.3f} p95={np.percentile(pe,95):.3f} '
          f'max={pe.max():.3f} | per-angle |bias| med={np.median(bias):.3f} max={bias.max():.3f}')

for refine in (1, 2):
    shm.shm_set_refine(h, refine)
    if refine == 2:
        shm.shm_set_icp_float_points(h, 1)  # best-known ICP config
    for est in (0, 1):
        assert shm.shm_set_subpixel_estimator(h, est) == 0
        run(f'refine {refine} est {"parabola" if est == 0 else "centroid"}'
            + (' +floatpts' if refine == 2 else ''))
