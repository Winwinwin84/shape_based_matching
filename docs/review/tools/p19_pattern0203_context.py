"""Experiment 019 probe: Pattern02/03 re-scored with the fixed recipes (note 015 follow-up).

Pattern03 operating point (notes 001-003): blurred template (blur4 of p03_tpl),
angles 0..360 step 2, scales 0.7..1.5 step 0.05, K512, auto_contrast 1,
occlusion 50, refine 2, thr 30. GT = vdm.csv VDM reference poses (hit window
15 px / 10 deg). Question: does the border-ceiling fix (notes 014-016) change
recall at the operating point, and how do scores shift?

Three recipes:
  tight-blur   : current operating point (blurred tight crop, no mask)
  guard6-blur  : same blurred pixels + interior-only mask (isolates the recipe)
  context-raw  : Template.png via shm_add_template_roi on 1.png (byte-exact
                 crop at (257,134,849,651)), pad 12 - the USER_MANUAL 6.7 path
                 on the RAW template (no blur: context training is the fix)

Pattern02: single scene; Template.png is a byte-exact crop of Pattern022.png at
(323,5) (top edge gets zero-filled context: y=5 < pad 12). No GT file - report
top-score/position shift between recipes against the tight baseline.
NOTE: Pattern03 Template.png has a malformed PNG user-chunk (HALCON writer);
read via PIL from the clean copy at %TEMP%\\opencode\\p03_template_clean.png.
"""
import ctypes, csv, os, math
import numpy as np, cv2

DLL = r'D:\OpenCode\Projects\Bitmap_Vision\build\Release\shm.dll'
P3 = r'D:\OpenCode\Projects\BitmapAI\Image\Pattern03'
P2 = r'D:\OpenCode\Projects\BitmapAI\Image\Pattern02'
P03_TPL_RAW = r'C:\Users\Winston\AppData\Local\Temp\opencode\p03_template_clean.png'
P03_TPL_BLUR = r'C:\Users\Winston\AppData\Local\Temp\opencode\hssm_work\p03_tpl.png'
P03_ROI = (257, 134, 849, 651); PAD = 12
POS_TOL, ANG_TOL = 15.0, 10.0

shm = ctypes.WinDLL(DLL)
u8p = ctypes.POINTER(ctypes.c_uint8); i32 = ctypes.POINTER(ctypes.c_int32); f64 = ctypes.POINTER(ctypes.c_double)
shm.shm_create.restype = ctypes.c_void_p; shm.shm_create.argtypes = []
for fn, args in [('shm_set_config', [ctypes.c_void_p, ctypes.c_int32]),
                 ('shm_set_refine', [ctypes.c_void_p, ctypes.c_int32]),
                 ('shm_set_max_candidates', [ctypes.c_void_p, ctypes.c_int32]),
                 ('shm_set_auto_contrast', [ctypes.c_void_p, ctypes.c_int32]),
                 ('shm_set_occlusion', [ctypes.c_void_p, ctypes.c_int32]),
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

M = 8
def find_all(h, img, thr=30.0):
    xs = (ctypes.c_double * M)(); ys = (ctypes.c_double * M)(); an = (ctypes.c_double * M)()
    sc = (ctypes.c_double * M)(); sco = (ctypes.c_double * M)(); n = ctypes.c_int32(0)
    rc = shm.shm_find(h, arr(img), img.shape[1], img.shape[0], img.strides[0], b'S',
                      thr, M, 0.5, xs, ys, an, sc, sco, ctypes.byref(n))
    assert rc == 0, shm.shm_last_error().decode()
    return [(xs[i], ys[i], an[i], sco[i]) for i in range(n.value)]

def mk_model(tight_img, mask, roi_src):
    h = shm.shm_create()
    shm.shm_set_config(h, 2); shm.shm_set_refine(h, 2); shm.shm_set_max_candidates(h, 512)
    shm.shm_set_auto_contrast(h, 1); shm.shm_set_occlusion(h, 50)
    if roi_src is not None:
        rc = shm.shm_add_template_roi(h, arr(roi_src), roi_src.shape[1], roi_src.shape[0], roi_src.strides[0],
                                      *P03_ROI, PAD, 0.0, 360.0, 2.0, 0.7, 1.5, 0.05, 128, b'S')
    else:
        rc = shm.shm_add_template(h, arr(tight_img), tight_img.shape[1], tight_img.shape[0], tight_img.strides[0],
                                  arr(mask) if mask is not None else None,
                                  0.0, 360.0, 2.0, 0.7, 1.5, 0.05, 128, b'S')
    assert rc == 0, shm.shm_last_error().decode()
    return h

# ---------------- Pattern03 ----------------------------------------------------
gt = {r['scene']: r for r in csv.DictReader(open(os.path.join(P3, 'vdm.csv')))}
tpl_raw = cv2.imread(P03_TPL_RAW, cv2.IMREAD_GRAYSCALE)
tpl_blur = cv2.GaussianBlur(cv2.imread(P03_TPL_BLUR, cv2.IMREAD_GRAYSCALE), (0, 0), 4)
h_, w_ = tpl_raw.shape
guard = np.zeros_like(tpl_raw); guard[6:h_-6, 6:w_-6] = 255
src1 = cv2.imread(os.path.join(P3, '1.png'), cv2.IMREAD_GRAYSCALE)
assert np.array_equal(src1[P03_ROI[1]:P03_ROI[1]+h_, P03_ROI[0]:P03_ROI[0]+w_], tpl_raw), 'P03 ROI not byte-exact'

scenes = sorted(gt)
models = [('tight-blur ', mk_model(tpl_blur, None, None)),
          ('guard6-blur', mk_model(tpl_blur, guard, None)),
          ('context-raw', mk_model(None, None, src1))]
print(f'== Pattern03 ({len(scenes)} scenes, thr 30, hit 15px/10deg) ==')
for label, h in models:
    hits, lines = 0, []
    for s in scenes:
        img = cv2.imread(os.path.join(P3, s), cv2.IMREAD_GRAYSCALE)
        dets = find_all(h, img)
        gx, gy, ga = float(gt[s]['x']), float(gt[s]['y']), float(gt[s]['angle'])
        near = [d for d in dets if math.hypot(d[0]-gx, d[1]-gy) <= POS_TOL and candiff(d[2]-ga) <= ANG_TOL]
        hit = bool(near); hits += hit
        best = max((d[3] for d in near), default=float('nan'))
        conf = max((d[3] for d in dets if not (math.hypot(d[0]-gx, d[1]-gy) <= POS_TOL)), default=0.0)
        lines.append(f'  {label} {s}: {"HIT " if hit else "MISS"} gt_score={best:5.1f} confmax={conf:5.1f} n={len(dets)}')
    print('\n'.join(lines)); print(f'  {label} recall {hits}/{len(scenes)}')
    shm.shm_destroy(h)

# ---------------- Pattern02 ----------------------------------------------------
tpl2 = cv2.imread(os.path.join(P2, 'Template', 'Template.png'), cv2.IMREAD_GRAYSCALE)
sc2 = cv2.imread(os.path.join(P2, 'Pattern022.png'), cv2.IMREAD_GRAYSCALE)
r2x, r2y = 323, 5
assert np.array_equal(sc2[r2y:r2y+tpl2.shape[0], r2x:r2x+tpl2.shape[1]], tpl2), 'P02 ROI not byte-exact'
g2 = np.zeros_like(tpl2); g2[6:tpl2.shape[0]-6, 6:tpl2.shape[1]-6] = 255
img2 = sc2
print(f'== Pattern02 (1 scene, thr 30; no GT file - reference = tight top pose) ==')
ref = None
for label, mode in [('tight   ', 'tight'), ('guard6  ', 'guard'), ('context ', 'roi')]:
    h = shm.shm_create()
    shm.shm_set_config(h, 2); shm.shm_set_refine(h, 2); shm.shm_set_max_candidates(h, 16)
    shm.shm_set_auto_contrast(h, 1); shm.shm_set_occlusion(h, 50)
    if mode == 'roi':
        assert shm.shm_add_template_roi(h, arr(img2), img2.shape[1], img2.shape[0], img2.strides[0],
                                        r2x, r2y, tpl2.shape[1], tpl2.shape[0], PAD,
                                        0.0, 360.0, 2.0, 0.0, 0.0, 0.0, 128, b'S') == 0
    else:
        assert shm.shm_add_template(h, arr(tpl2), tpl2.shape[1], tpl2.shape[0], tpl2.strides[0],
                                    arr(g2) if mode == 'guard' else None,
                                    0.0, 360.0, 2.0, 0.0, 0.0, 0.0, 128, b'S') == 0
    dets = find_all(h, img2)
    top = dets[0] if dets else None
    if ref is None and top: ref = top
    d = math.hypot(top[0]-ref[0], top[1]-ref[1]) if top and ref else float('nan')
    print(f'  {label}: n={len(dets)} top score {top[3]:5.1f} at ({top[0]:.1f},{top[1]:.1f}) a={top[2]:.1f} '
          f'(dist to tight top {d:.2f} px)')
    shm.shm_destroy(h)
