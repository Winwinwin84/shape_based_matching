"""Experiment 015 probe A: confuser band re-measured with the fixed recipe.

Note 014 confirmed the ~70 ceiling was a training artifact. Before picking a
new gate we must re-measure BOTH sides of the margin with the fixed recipe:
true poses (done in p14: min 88.7) and the CONFUSER band (was <= 62 with the
tight model - measured with the handicapped ceiling).

For each F435 scene: find at thr 40 with three models (tight / guard6 /
context+mask, all 0..360 step 1, refine 2 + float points + corr), classify
each detection by distance to the truth pose (<= 15 px = TP, else confuser),
and report TP score vs max confuser score per scene. The gate must sit between
max(confuser) and min(TP) for every scene.
"""
import ctypes, csv, os
import numpy as np, cv2

DLL = r'D:\OpenCode\Projects\Bitmap_Vision\build\Release\shm.dll'
SRC = r'D:\OpenCode\Projects\BitmapAI\Image\F435'
DST = r'D:\OpenCode\Projects\BitmapAI\Image\DS5'
PAD, GUARD = 12, 6

shm = ctypes.WinDLL(DLL)
u8p = ctypes.POINTER(ctypes.c_uint8); i32 = ctypes.POINTER(ctypes.c_int32); f64 = ctypes.POINTER(ctypes.c_double)
shm.shm_create.restype = ctypes.c_void_p; shm.shm_create.argtypes = []
for fn, args in [('shm_set_config', [ctypes.c_void_p, ctypes.c_int32]),
                 ('shm_set_refine', [ctypes.c_void_p, ctypes.c_int32]),
                 ('shm_set_icp_float_points', [ctypes.c_void_p, ctypes.c_int32]),
                 ('shm_set_icp_corr', [ctypes.c_void_p, ctypes.c_int32]),
                 ('shm_add_template', [ctypes.c_void_p, u8p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, u8p,
                     ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
                     ctypes.c_int32, ctypes.c_char_p]),
                 ('shm_find', [ctypes.c_void_p, u8p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_char_p,
                     ctypes.c_float, ctypes.c_int32, ctypes.c_float, f64, f64, f64, f64, f64, i32])]:
    getattr(shm, fn).argtypes = args
shm.shm_last_error.restype = ctypes.c_char_p
def arr(m): return m.ctypes.data_as(u8p)

tpl = cv2.imread(os.path.join(DST, 'Template', 'Template_F435.png'), cv2.IMREAD_GRAYSCALE)
sc0 = cv2.imread(os.path.join(SRC, '112_46_P.png'), cv2.IMREAD_GRAYSCALE)
th, tw = tpl.shape
padded = np.ascontiguousarray(sc0[215-PAD:215+th+PAD, 256-PAD:256+tw+PAD])
m_ctx = np.zeros_like(padded); m_ctx[PAD:PAD+th, PAD:PAD+tw] = 255
m_g = np.zeros_like(tpl); m_g[GUARD:th-GUARD, GUARD:tw-GUARD] = 255

def model(img, mask):
    h = shm.shm_create()
    shm.shm_set_config(h, 2); shm.shm_set_refine(h, 2)
    shm.shm_set_icp_float_points(h, 1); shm.shm_set_icp_corr(h, 1)
    rc = shm.shm_add_template(h, arr(img), img.shape[1], img.shape[0], img.strides[0],
                              arr(mask) if mask is not None else None,
                              0.0, 360.0, 1.0, 1.0, 1.0, 1.0, 128, b'F')
    assert rc == 0, shm.shm_last_error().decode()
    return h

MODELS = [('tight', model(tpl, None)), ('guard6', model(tpl, m_g)), ('context+mask', model(padded, m_ctx))]
truth = {r['scene']: (float(r['x']), float(r['y'])) for r in csv.DictReader(open(os.path.join(SRC, 'truth.csv')))}
M = 32
for label, h in MODELS:
    print(f'== {label} ==')
    for scene, (tx, ty) in truth.items():
        img = cv2.imread(os.path.join(SRC, scene), cv2.IMREAD_GRAYSCALE)
        xs = (ctypes.c_double * M)(); ys = (ctypes.c_double * M)(); an = (ctypes.c_double * M)()
        sc = (ctypes.c_double * M)(); sco = (ctypes.c_double * M)(); n = ctypes.c_int32(0)
        rc = shm.shm_find(h, arr(img), img.shape[1], img.shape[0], img.strides[0], b'F',
                          40.0, M, 0.5, xs, ys, an, sc, sco, ctypes.byref(n))
        assert rc == 0
        tp, conf = [], []
        for i in range(n.value):
            d = np.hypot(xs[i] - tx, ys[i] - ty)
            (tp if d <= 15 else conf).append(sco[i])
        print(f'  {scene:16s} n={n.value:2d} TP={max(tp) if tp else "--":>5} '
              f'confusers n={len(conf)} max={max(conf) if conf else 0:.1f} '
              f'(top3: {sorted(conf, reverse=True)[:3]})')
