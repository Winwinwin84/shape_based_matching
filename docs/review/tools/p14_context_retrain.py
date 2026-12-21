"""Experiment 014 probe: re-measure DS5 v2 with context+mask training.

Note 014 confirmed the border-ceiling artifact on F435 (tight 70.3 vs guard/
context 100.0 self-match). This probe answers the consequence question:
if the ~70 ceiling was a training artifact, what do the REAL instances score
when the model is trained the right way, and does the B9 weak-instance tail
(7 misses of 19_142 at gate 65) disappear?

Training variants (same pixels, mask semantics per shm_api.h: nonzero = use):
  context+mask : template rect padded with 12 px of real 112_46 scene context,
                 mask = original rect (reviewer's recommended recipe)
  guard 6      : tight template + interior-only mask (6 px border excluded)
Both trained 0..360 step 1, refine 2 + float points + subpixel corr (same
engine config as ds5_run). All 150 DS5 images probed at thr 40 so nothing is
gated out; per-scene score distribution + the 7 former misses reported.

Pose convention: padding is symmetric, so the model centre == original rect
centre == truth point; scores are directly comparable to ds5_run's.
"""
import ctypes, csv, os
import numpy as np, cv2

DLL = r'D:\OpenCode\Projects\Bitmap_Vision\build\Release\shm.dll'
SRC = r'D:\OpenCode\Projects\BitmapAI\Image\F435'
DST = r'D:\OpenCode\Projects\BitmapAI\Image\DS5'
SCENES = ['19_142_P.png', '28_120_P.png', '81_163_P.png', '112_46_P.png', '209_150_P.png']
MISS = ['19_142_P_r04_73.13.png', '19_142_P_r09_323.95.png', '19_142_P_r10_70.63.png',
        '19_142_P_r15_34.67.png', '19_142_P_r20_168.58.png', '19_142_P_r22_93.29.png',
        '19_142_P_r25_79.76.png']
PAD = 12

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
scene0 = cv2.imread(os.path.join(SRC, '112_46_P.png'), cv2.IMREAD_GRAYSCALE)
th, tw = tpl.shape
x0, y0 = 256, 215  # audit-confirmed byte-exact crop location
assert np.array_equal(scene0[y0:y0+th, x0:x0+tw], tpl), 'crop location changed'

padded = np.ascontiguousarray(scene0[y0-PAD:y0+th+PAD, x0-PAD:x0+tw+PAD])
mask_ctx = np.zeros_like(padded); mask_ctx[PAD:PAD+th, PAD:PAD+tw] = 255
mask_g6 = np.zeros_like(tpl); mask_g6[6:th-6, 6:tw-6] = 255

M = 16
def best(img, h):
    xs = (ctypes.c_double * M)(); ys = (ctypes.c_double * M)(); an = (ctypes.c_double * M)()
    sc = (ctypes.c_double * M)(); sco = (ctypes.c_double * M)(); n = ctypes.c_int32(0)
    rc = shm.shm_find(h, arr(img), img.shape[1], img.shape[0], img.strides[0], b'F',
                      40.0, M, 0.5, xs, ys, an, sc, sco, ctypes.byref(n))
    assert rc == 0, shm.shm_last_error().decode()
    if n.value == 0: return float('nan')
    return max(sco[i] for i in range(n.value))

def model(img, mask):
    h = shm.shm_create()
    shm.shm_set_config(h, 2); shm.shm_set_refine(h, 2)
    shm.shm_set_icp_float_points(h, 1); shm.shm_set_icp_corr(h, 1)
    rc = shm.shm_add_template(h, arr(img), img.shape[1], img.shape[0], img.strides[0],
                              arr(mask) if mask is not None else None,
                              0.0, 360.0, 1.0, 1.0, 1.0, 1.0, 128, b'F')
    assert rc == 0, shm.shm_last_error().decode()
    return h

rows = list(csv.DictReader(open(os.path.join(DST, 'manifest.csv'))))
for label, img, mask in [('context+mask', padded, mask_ctx), ('guard 6', tpl, mask_g6)]:
    h = model(img, mask)
    print(f'== {label} ==')
    print('  unrotated originals: ' + '  '.join(
        f'{sc[:-4]}:{best(cv2.imread(os.path.join(SRC, sc), 0), h):.1f}' for sc in SCENES))
    per = {}
    scores = {}
    for r in rows:
        s = best(cv2.imread(os.path.join(DST, 'images', r['image']), 0), h)
        per.setdefault(r['base'], []).append(s); scores[r['image']] = s
    for sc in SCENES:
        a = np.array(per[sc])
        print(f'  {sc:16s} min={a.min():5.1f} med={np.median(a):5.1f} max={a.max():5.1f} '
              f'below65={(a<65).sum()} below80={(a<80).sum()}')
    print('  former 7 misses: ' + '  '.join(f'{scores[m]:.1f}' for m in MISS))
