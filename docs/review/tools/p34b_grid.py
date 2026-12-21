"""P3.4b: can the ICP-rejection tail be shrunk with existing knobs?

Grid over refine 2 + float points: max_deformation (correspondence window)
x subpixel estimator (seed quality). Reports acceptance rate (pose moved vs
refine 1) and the tail (p95/max) + per-angle bias.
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
                 ('shm_set_icp_float_points', [ctypes.c_void_p, ctypes.c_int32]),
                 ('shm_set_subpixel_estimator', [ctypes.c_void_p, ctypes.c_int32]),
                 ('shm_set_max_deformation', [ctypes.c_void_p, ctypes.c_float]),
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

# refine-1 baseline poses per estimator (the ICP seed)
seed = {}
for est in (0, 1):
    shm.shm_set_refine(h, 1)
    shm.shm_set_subpixel_estimator(h, est)
    seed[est] = {r['image']: find(imgs[r['image']]) for r in rows}

shm.shm_set_refine(h, 2)
shm.shm_set_icp_float_points(h, 1)
for est in (0, 1):
    for mdef in (3.0, 5.0, 8.0):
        shm.shm_set_subpixel_estimator(h, est)
        assert shm.shm_set_max_deformation(h, mdef) == 0, f'mdef {mdef} rejected'
        n_acc, errs = 0, []
        for r in rows:
            tx, ty = float(r['truth_x']), float(r['truth_y'])
            d, s = find(imgs[r['image']]), seed[est][r['image']]
            if not d or not s:
                continue
            moved = math.hypot(d[0] - s[0], d[1] - s[1]) > 1e-9
            n_acc += moved
            errs.append(math.hypot(d[0] - tx, d[1] - ty))
        e = np.array(errs)
        print(f'est={est} mdef={mdef:.1f}: accept={n_acc}/{len(errs)} med={np.median(e):.3f} '
              f'p95={np.percentile(e,95):.3f} max={e.max():.3f}')
