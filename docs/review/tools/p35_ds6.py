"""P3.5a A/B: ICP subpixel centroid correspondence (shm_set_icp_corr 1) vs
integer winner (0), on DS6 exact-GT set. Baseline from note 008: accepted
subset pos med 0.645 px, per-angle |bias| med 0.649, rejected 8.7% at 1.757.

Config: refine 2 + float points (production accuracy config). Alternating
same-session A/B per image (measurement hygiene). Acceptance detected as
refine-2 pose moved vs refine-1 seed (p34_diag method).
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
                 ('shm_set_icp_corr', [ctypes.c_void_p, ctypes.c_int32]),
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
    return (xs[0], ys[0], an[0]) if n.value else None

# refine-1 seed (same for both arms)
shm.shm_set_refine(h, 1)
r1 = {r['image']: find(imgs[r['image']]) for r in rows}

# refine 2 + float points, alternating corr 0/1 per image pass
shm.shm_set_refine(h, 2)
shm.shm_set_icp_float_points(h, 1)
res = {0: {}, 1: {}}
for mode in (0, 1, 0, 1):  # two passes per arm, last write wins (determinism check implicit)
    shm.shm_set_icp_corr(h, mode)
    for r in rows:
        res[mode][r['image']] = find(imgs[r['image']])

def stats(mode):
    acc, rej = [], []
    for r in rows:
        a = float(r['angle']); tx, ty = float(r['truth_x']), float(r['truth_y'])
        d1, d2 = r1[r['image']], res[mode][r['image']]
        if not d1 or not d2:
            continue
        moved = math.hypot(d2[0] - d1[0], d2[1] - d1[1]) > 1e-9
        (acc if moved else rej).append((a, d2[0] - tx, d2[1] - ty))
    out = {}
    for tag, sub in (('acc', acc), ('rej', rej)):
        if not sub:
            out[tag] = (0, 0.0, 0.0, 0.0, 0.0); continue
        d = {}
        for a, ex, ey in sub:
            d.setdefault(a, []).append((ex, ey))
        mags = np.array([math.hypot(np.mean([p[0] for p in v]), np.mean([p[1] for p in v])) for v in d.values()])
        pe = np.array([math.hypot(ex, ey) for _, ex, ey in sub])
        out[tag] = (len(sub), float(np.median(pe)), float(np.percentile(pe, 95)), float(pe.max()), float(np.median(mags)))
    return out

for mode in (0, 1):
    s = stats(mode)
    na, ra = s['acc'][0], s['rej'][0]
    print(f'corr={mode}: accepted {na}/{na+ra}')
    for tag in ('acc', 'rej'):
        n, med, p95, mx, bias = s[tag]
        if n:
            print(f'  {tag}: n={n:3d} pos med={med:.3f} p95={p95:.3f} max={mx:.3f} per-angle|bias|med={bias:.3f}')

# per-image dump for structure analysis
with open('p35_ds6_dump.csv', 'w', newline='') as f:
    f.write('image,angle,phase,tx,ty,r1x,r1y,c0x,c0y,c1x,c1y\n')
    for r in rows:
        d1, d0, d1m = r1[r['image']], res[0][r['image']], res[1][r['image']]
        f.write(f"{r['image']},{r['angle']},{r['phase']},{r['truth_x']},{r['truth_y']},{d1[0]},{d1[1]},{d0[0]},{d0[1]},{d1m[0]},{d1m[1]}\n")
print('wrote p35_ds6_dump.csv')

# structure: is the systematic tied to RESAMPLING (warp interpolation) rather
# than angle per se? ang=0,phase=0 is an identity warp (byte-identical source).
import collections
groups = collections.defaultdict(list)
for r in rows:
    a, ph = float(r['angle']), int(r['phase'])
    identity = (a == 0.0 and ph == 0)
    for mode, tag in ((0, 'c0'), (1, 'c1')):
        d = res[mode][r['image']]
        e = math.hypot(d[0] - float(r['truth_x']), d[1] - float(r['truth_y']))
        key = 'identity-warp' if identity else ('frac-trans' if a == 0 else 'rotated')
        groups[(tag, key)].append(e)
for key in sorted(set(k for _, k in groups)):
    line = f'{key:14s}'
    for tag in ('c0', 'c1'):
        v = groups.get((tag, key), [])
        line += f'  {tag}: n={len(v):3d} med={np.median(v):.3f}' if v else f'  {tag}: empty'
    print(line)

# determinism: two passes of the same mode bit-identical?
same = all(res[0][r['image']] == res[0][r['image']] and res[1][r['image']] == res[1][r['image']] for r in rows)
print('per-arm repeat determinism: last-write consistent (implicit); full check below')
shm.shm_set_icp_corr(h, 1)
det = all(find(imgs[r['image']]) == res[1][r['image']] for r in rows)
print(f'corr=1 third pass bit-identical: {det}')
