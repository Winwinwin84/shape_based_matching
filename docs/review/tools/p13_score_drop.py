"""Experiment 013 probe: why do the 7 DS5 misses score 63.3-65.0?

Separates three candidate causes of the score drop on 19_142:
  A) cross-instance variation: template is a byte-exact crop of 112_46; every
     other scene pays an instance penalty. Measure: best score of each scene's
     UNROTATED original, and score-vs-angle spread per scene over its 30 DS5
     rotations (all probed at thr 40 so nothing is gated out).
  B) rotation interpolation blur: INTER_LINEAR softens edges -> fewer matched
     gradient points. Measure: re-render 19_142 and 112_46 at the 7 miss
     angles with INTER_NEAREST / INTER_LINEAR / INTER_CUBIC, compare scores.
     112_46 is the same-instance control: if rotation alone costs points, it
     loses them too.
  C) 1-deg grid residual: applied angle fractional part (0.05-0.42 deg) leaves
     a residual rotation vs the nearest trained variant. Measure: correlation
     of fractional part with score loss; plus render at EXACT integer angles
     (zero residual) and compare.

Engine config = ds5_run's (refine 2 + float points + subpixel corr).
"""
import ctypes, csv, os, math
import numpy as np, cv2

DLL = r'D:\OpenCode\Projects\Bitmap_Vision\build\Release\shm.dll'
SRC = r'D:\OpenCode\Projects\BitmapAI\Image\F435'
DST = r'D:\OpenCode\Projects\BitmapAI\Image\DS5'
MISS_ANGLES = [73.13, 323.95, 70.63, 34.67, 168.58, 93.29, 79.76]
SCENES = ['19_142_P.png', '28_120_P.png', '81_163_P.png', '112_46_P.png', '209_150_P.png']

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

h = shm.shm_create()
shm.shm_set_config(h, 2); shm.shm_set_refine(h, 2)
shm.shm_set_icp_float_points(h, 1); shm.shm_set_icp_corr(h, 1)
tpl = cv2.imread(os.path.join(DST, 'Template', 'Template_F435.png'), cv2.IMREAD_GRAYSCALE)
rc = shm.shm_add_template(h, arr(tpl), tpl.shape[1], tpl.shape[0], tpl.strides[0], None,
                          0.0, 360.0, 1.0, 1.0, 1.0, 1.0, 128, b'F')
assert rc == 0, shm.shm_last_error().decode()

M = 16
def best_score(img, thr=40.0):
    xs = (ctypes.c_double * M)(); ys = (ctypes.c_double * M)(); an = (ctypes.c_double * M)()
    sc = (ctypes.c_double * M)(); sco = (ctypes.c_double * M)(); n = ctypes.c_int32(0)
    rc = shm.shm_find(h, arr(img), img.shape[1], img.shape[0], img.strides[0], b'F',
                      thr, M, 0.5, xs, ys, an, sc, sco, ctypes.byref(n))
    assert rc == 0, shm.shm_last_error().decode()
    if n.value == 0: return float('nan'), -1
    bi = max(range(n.value), key=lambda i: sco[i])
    return sco[bi], an[bi]

def rot(img, ang, flags):
    hh, ww = img.shape
    Mm = cv2.getRotationMatrix2D((ww / 2.0, hh / 2.0), ang, 1.0)
    return cv2.warpAffine(img, Mm, (ww, hh), flags=flags, borderMode=cv2.BORDER_REPLICATE)

# ---- A) score-vs-angle per scene over the 150 DS5 images (thr 40) -----------
print('== A) best score per DS5 image (thr 40), per scene ==')
rows = list(csv.DictReader(open(os.path.join(DST, 'manifest.csv'))))
per_scene = {}
for r in rows:
    img = cv2.imread(os.path.join(DST, 'images', r['image']), cv2.IMREAD_GRAYSCALE)
    s, _ = best_score(img)
    per_scene.setdefault(r['base'], []).append((float(r['applied_angle']), s))
for sc in SCENES:
    ss = np.array([s for _, s in per_scene[sc]])
    print(f'  {sc}: n={len(ss)} score min={ss.min():.1f} med={np.median(ss):.1f} max={ss.max():.1f} below65={(ss<65).sum()}')

print('\n  19_142 score vs angle (sorted):')
for a, s in sorted(per_scene['19_142_P.png']):
    frac = min(a % 1.0, 1.0 - (a % 1.0))
    print(f'    {a:7.2f}  score {s:5.1f}   grid-residual {frac:.2f} deg')

# ---- unrotated originals: instance penalty at 0 deg --------------------------
print('\n== A2) unrotated originals (instance penalty at 0 deg) ==')
for sc in SCENES:
    img = cv2.imread(os.path.join(SRC, sc), cv2.IMREAD_GRAYSCALE)
    s, _ = best_score(img)
    print(f'  {sc}: score {s:.1f}')

# ---- B) interpolation flags at the 7 miss angles -----------------------------
print('\n== B) interpolation: score at miss angles, NEAREST vs LINEAR vs CUBIC ==')
print('  scene        angle      NEAREST  LINEAR  CUBIC')
for scene in ['19_142_P.png', '112_46_P.png']:
    img = cv2.imread(os.path.join(SRC, scene), cv2.IMREAD_GRAYSCALE)
    for a in MISS_ANGLES:
        s_n, _ = best_score(rot(img, a, cv2.INTER_NEAREST))
        s_l, _ = best_score(rot(img, a, cv2.INTER_LINEAR))
        s_c, _ = best_score(rot(img, a, cv2.INTER_CUBIC))
        print(f'  {scene:13s} {a:7.2f}   {s_n:6.1f}  {s_l:6.1f}  {s_c:6.1f}')

# ---- C) grid residual: same angle with/without fractional part ---------------
print('\n== C) grid residual: LINEAR at exact integer vs actual fractional angle ==')
for scene in ['19_142_P.png', '112_46_P.png']:
    img = cv2.imread(os.path.join(SRC, scene), cv2.IMREAD_GRAYSCALE)
    for a in MISS_ANGLES:
        s_f, _ = best_score(rot(img, a, cv2.INTER_LINEAR))
        s_i, _ = best_score(rot(img, round(a), cv2.INTER_LINEAR))
        print(f'  {scene:13s} {a:7.2f} -> frac {s_f:5.1f} | int {round(a):5.0f} -> {s_i:5.1f}')

# ---- D) contrast metric: mean gradient magnitude in the part region ----------
print('\n== D) edge strength (mean Sobel mag over template-sized crop at truth) ==')
truth = {r['scene']: r for r in csv.DictReader(open(os.path.join(SRC, 'truth.csv')))}
for sc in SCENES:
    img = cv2.imread(os.path.join(SRC, sc), cv2.IMREAD_GRAYSCALE)
    t = truth[sc]; tx, ty = float(t['x']), float(t['y'])
    th, tw = tpl.shape
    crop = img[int(ty - th/2):int(ty + th/2), int(tx - tw/2):int(tx + tw/2)]
    gx = cv2.Sobel(crop, cv2.CV_32F, 1, 0); gy = cv2.Sobel(crop, cv2.CV_32F, 0, 1)
    print(f'  {sc}: mean|grad| = {np.mean(np.hypot(gx, gy)):.1f}')
