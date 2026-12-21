"""Experiment 018 probe: DS6/DS7 re-scored with the context recipe (note 015 follow-up).

DS6 (288 self-rotations, EXACT GT) and DS7 (scale set, EXACT GT) measure engine
accuracy, not recall - the question here is regression, not gain: does context
training (shm_add_template_roi, note 016) change sub-pixel accuracy or scores?
Same configs as ds6_run.py / p32_ds7.py production grids; A/B same-session,
same images, thr unchanged (60 / 50).
"""
import ctypes, csv, os, math, time
import numpy as np, cv2

DLL = r'D:\OpenCode\Projects\Bitmap_Vision\build\Release\shm.dll'
F435 = r'D:\OpenCode\Projects\BitmapAI\Image\F435'
D6 = r'D:\OpenCode\Projects\BitmapAI\Image\DS6'
D7 = r'D:\OpenCode\Projects\BitmapAI\Image\DS7'
ROI = (256, 215, 287, 228); PAD = 12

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
def candiff(a):
    a = a % 360.0
    return min(a, 360.0 - a)

src = cv2.imread(os.path.join(F435, '112_46_P.png'), cv2.IMREAD_GRAYSCALE)
tpl = cv2.imread(os.path.join(D6, 'Template', 'Template_F435.png'), cv2.IMREAD_GRAYSCALE)
th, tw = tpl.shape
assert np.array_equal(src[ROI[1]:ROI[1]+th, ROI[0]:ROI[0]+tw], tpl), 'ROI no longer byte-exact'

M = 16
def find(h, img, cls, thr):
    xs = (ctypes.c_double * M)(); ys = (ctypes.c_double * M)(); an = (ctypes.c_double * M)()
    sc = (ctypes.c_double * M)(); sco = (ctypes.c_double * M)(); n = ctypes.c_int32(0)
    rc = shm.shm_find(h, arr(img), img.shape[1], img.shape[0], img.strides[0], cls,
                      thr, M, 0.5, xs, ys, an, sc, sco, ctypes.byref(n))
    assert rc == 0, shm.shm_last_error().decode()
    return (xs[0], ys[0], an[0], sc[0], sco[0]) if n.value else None

def stats(a):
    a = np.array(a, dtype=float)
    return f'med={np.median(a):6.3f} p95={np.percentile(a,95):6.3f} max={a.max():6.3f}'

# ---------------- DS6: 288 self-rotations, refine 2 + float + corr, thr 60 ----
rows6 = list(csv.DictReader(open(os.path.join(D6, 'manifest.csv'))))
imgs6 = {r['image']: cv2.imread(os.path.join(D6, 'images', r['image']), cv2.IMREAD_GRAYSCALE) for r in rows6}
print(f'== DS6 ({len(rows6)} images, exact GT) ==')
for label in ('tight', 'context'):
    h = shm.shm_create(); shm.shm_set_config(h, 2); shm.shm_set_refine(h, 2); shm.shm_set_max_candidates(h, 16)
    shm.shm_set_icp_float_points(h, 1); shm.shm_set_icp_corr(h, 1)
    if label == 'tight':
        assert shm.shm_add_template(h, arr(tpl), tw, th, tpl.strides[0], None,
                                    0.0, 360.0, 1.0, 1.0, 1.0, 1.0, 128, b'F') == 0
    else:
        assert shm.shm_add_template_roi(h, arr(src), src.shape[1], src.shape[0], src.strides[0],
                                        *ROI, PAD, 0.0, 360.0, 1.0, 1.0, 1.0, 1.0, 128, b'F') == 0
    pe, ae, sc, miss = [], [], [], 0
    t0 = time.perf_counter()
    for r in rows6:
        d = find(h, imgs6[r['image']], b'F', 60.0)
        if not d: miss += 1; continue
        pe.append(math.hypot(d[0] - float(r['truth_x']), d[1] - float(r['truth_y'])))
        ae.append(candiff(d[2] - float(r['truth_angle'])))
        sc.append(d[4])
    dt = (time.perf_counter() - t0) * 1000 / len(rows6)
    print(f'  {label:8s} miss={miss}  pos px {stats(pe)}  ang deg {stats(ae)}  '
          f'score {min(sc):.1f}-{max(sc):.1f}  find {dt:.1f} ms')
    shm.shm_destroy(h)

# ---------------- DS7: scale set, single angle, scale ICP on, thr 50 ----------
rows7 = list(csv.DictReader(open(os.path.join(D7, 'manifest.csv'))))
imgs7 = {r['image']: cv2.imread(os.path.join(D7, 'images', r['image']), cv2.IMREAD_GRAYSCALE) for r in rows7}
print(f'== DS7 ({len(rows7)} images, scale 0.9..1.1 step 0.05 grid, exact GT) ==')
for label in ('tight', 'context'):
    h = shm.shm_create(); shm.shm_set_config(h, 2); shm.shm_set_refine(h, 2); shm.shm_set_max_candidates(h, 16)
    shm.shm_set_icp_float_points(h, 1); shm.shm_set_icp_scale(h, 1)
    if label == 'tight':
        assert shm.shm_add_template(h, arr(tpl), tw, th, tpl.strides[0], None,
                                    0.0, 0.0, 1.0, 0.9, 1.1, 0.05, 128, b'S') == 0
    else:
        assert shm.shm_add_template_roi(h, arr(src), src.shape[1], src.shape[0], src.strides[0],
                                        *ROI, PAD, 0.0, 0.0, 1.0, 0.9, 1.1, 0.05, 128, b'S') == 0
    pe, se, sc, miss = [], [], [], 0
    for r in rows7:
        d = find(h, imgs7[r['image']], b'S', 50.0)
        if not d: miss += 1; continue
        pe.append(math.hypot(d[0] - float(r['truth_x']), d[1] - float(r['truth_y'])))
        se.append(abs(d[3] - float(r['truth_scale'])))
        sc.append(d[4])
    print(f'  {label:8s} miss={miss}  pos px {stats(pe)}  scale err {stats(se)}  score {min(sc):.1f}-{max(sc):.1f}')
    shm.shm_destroy(h)
