"""P3.2 A/B: similarity ICP (scale) on DS7 (exact-GT scale set) + DS6 no-regression.

1) DS7 production grid (0.9..1.1 step 0.05, like Pattern03): refine 2 + float
   points, scale ICP off vs on -> scale error (grid floor 0.0125) + pos error.
2) DS7 coarse grid (step 0.1, half the variants): can scale ICP recover the
   accuracy of the fine grid at half the training time? (train time measured)
3) DS6 (pure rotation, truth scale 1): scale ICP must not hurt.
"""
import ctypes, csv, os, math, time
import numpy as np, cv2

DLL = r'D:\OpenCode\Projects\Bitmap_Vision\build\Release\shm.dll'

shm = ctypes.WinDLL(DLL)
u8p = ctypes.POINTER(ctypes.c_uint8); i32 = ctypes.POINTER(ctypes.c_int32); f64 = ctypes.POINTER(ctypes.c_double)
shm.shm_create.restype = ctypes.c_void_p; shm.shm_create.argtypes = []
for fn, args in [('shm_set_config', [ctypes.c_void_p, ctypes.c_int32]),
                 ('shm_set_refine', [ctypes.c_void_p, ctypes.c_int32]),
                 ('shm_set_max_candidates', [ctypes.c_void_p, ctypes.c_int32]),
                 ('shm_set_icp_float_points', [ctypes.c_void_p, ctypes.c_int32]),
                 ('shm_set_icp_scale', [ctypes.c_void_p, ctypes.c_int32]),
                 ('shm_add_template', [ctypes.c_void_p, u8p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
                                       u8p, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
                                       ctypes.c_float, ctypes.c_float, ctypes.c_int32, ctypes.c_char_p]),
                 ('shm_find', [ctypes.c_void_p, u8p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
                               ctypes.c_char_p, ctypes.c_float, ctypes.c_int32, ctypes.c_float,
                               f64, f64, f64, f64, f64, i32])]:
    getattr(shm, fn).argtypes = args
shm.shm_last_error.restype = ctypes.c_char_p
def arr(m): return m.ctypes.data_as(u8p)

M = 16
def find(shm, h, img, cls, thr=50.0):
    xs = (ctypes.c_double * M)(); ys = (ctypes.c_double * M)(); an = (ctypes.c_double * M)()
    sc = (ctypes.c_double * M)(); sco = (ctypes.c_double * M)(); n = ctypes.c_int32(0)
    rc = shm.shm_find(h, arr(img), img.shape[1], img.shape[0], img.strides[0], cls,
                      thr, M, 0.5, xs, ys, an, sc, sco, ctypes.byref(n))
    assert rc == 0, shm.shm_last_error().decode()
    return (xs[0], ys[0], sc[0]) if n.value else None

# ---------------- DS7: scale set ----------------
DST = r'D:\OpenCode\Projects\BitmapAI\Image\DS7'
tpl = cv2.imread(os.path.join(DST, 'Template', 'Template_F435.png'), cv2.IMREAD_GRAYSCALE)
rows = list(csv.DictReader(open(os.path.join(DST, 'manifest.csv'))))
imgs = {r['image']: cv2.imread(os.path.join(DST, 'images', r['image']), cv2.IMREAD_GRAYSCALE) for r in rows}

def ds7(tag, h, cls):
    pe, se, miss = [], [], 0
    for r in rows:
        d = find(shm, h, imgs[r['image']], cls)
        ts = float(r['truth_scale'])
        if not d:
            miss += 1; continue
        pe.append(math.hypot(d[0] - float(r['truth_x']), d[1] - float(r['truth_y'])))
        se.append(abs(d[2] - ts))
    pe, se = np.array(pe), np.array(se)
    print(f'{tag}: miss={miss}/{len(rows)} pos med={np.median(pe):.3f} p95={np.percentile(pe,95):.3f} '
          f'max={pe.max():.3f} | scale err med={np.median(se):.4f} p95={np.percentile(se,95):.4f} max={se.max():.4f}')

for step, name in ((0.05, 'fine grid 0.05 (9 scales)'), (0.1, 'coarse grid 0.1 (5 scales)')):
    h = shm.shm_create()
    shm.shm_set_config(h, 2); shm.shm_set_max_candidates(h, 16)
    t0 = time.perf_counter()
    assert shm.shm_add_template(h, arr(tpl), tpl.shape[1], tpl.shape[0], tpl.strides[0], None,
                                0.0, 0.0, 1.0, 0.9, 1.1, step, 128, b'S') == 0
    tt = time.perf_counter() - t0
    shm.shm_set_refine(h, 2); shm.shm_set_icp_float_points(h, 1)
    print(f'--- DS7 {name}, train {tt:.2f} s ---')
    for sc_on in (0, 1):
        shm.shm_set_icp_scale(h, sc_on)
        ds7(f'  refine2+float scale={"on " if sc_on else "off"}', h, b'S')
    shm.shm_destroy(h)

# ---------------- DS6: rotation set, scale must stay 1 ----------------
D6 = r'D:\OpenCode\Projects\BitmapAI\Image\DS6'
tpl6 = cv2.imread(os.path.join(D6, 'Template', 'Template_F435.png'), cv2.IMREAD_GRAYSCALE)
rows6 = list(csv.DictReader(open(os.path.join(D6, 'manifest.csv'))))
imgs6 = {r['image']: cv2.imread(os.path.join(D6, 'images', r['image']), cv2.IMREAD_GRAYSCALE) for r in rows6}

h = shm.shm_create()
shm.shm_set_config(h, 2); shm.shm_set_max_candidates(h, 16)
assert shm.shm_add_template(h, arr(tpl6), tpl6.shape[1], tpl6.shape[0], tpl6.strides[0], None,
                            0.0, 360.0, 1.0, 1.0, 1.0, 1.0, 128, b'F') == 0
shm.shm_set_refine(h, 2); shm.shm_set_icp_float_points(h, 1)
print('--- DS6 (truth scale 1, 360 angle variants) ---')
for sc_on in (0, 1):
    shm.shm_set_icp_scale(h, sc_on)
    pe, se = [], []
    for r in rows6:
        d = find(shm, h, imgs6[r['image']], b'F', 60.0)
        if d:
            pe.append(math.hypot(d[0] - float(r['truth_x']), d[1] - float(r['truth_y'])))
            se.append(abs(d[2] - 1.0))
    pe, se = np.array(pe), np.array(se)
    print(f'  scale={"on " if sc_on else "off"}: pos med={np.median(pe):.3f} p95={np.percentile(pe,95):.3f} '
          f'max={pe.max():.3f} | scale err med={np.median(se):.5f} max={se.max():.5f}')
shm.shm_destroy(h)
