"""P3.1 A/B: ICP int-rounded vs exact float model points on DS6 (exact GT).

Runs refine 2 over all 288 DS6 images twice on the same trained model:
shm_set_icp_float_points OFF (legacy) then ON. Reports overall error stats and
the per-angle systematic bias (mean signed error vector) - the int rotation
rounding predicts a pose-dependent sawtooth that the float points remove.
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

tpl = cv2.imread(os.path.join(DST, 'Template', 'Template_F435.png'), cv2.IMREAD_GRAYSCALE)
rows = list(csv.DictReader(open(os.path.join(DST, 'manifest.csv'))))
imgs = {r['image']: cv2.imread(os.path.join(DST, 'images', r['image']), cv2.IMREAD_GRAYSCALE) for r in rows}

h = shm.shm_create()
shm.shm_set_config(h, 2); shm.shm_set_max_candidates(h, 16); shm.shm_set_refine(h, 2)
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

def run(tag):
    res = []
    for r in rows:
        tx, ty, ta = float(r['truth_x']), float(r['truth_y']), float(r['truth_angle'])
        d = find(imgs[r['image']])
        if d:
            res.append((float(r['angle']), d[0] - tx, d[1] - ty, candiff(d[2] - ta),
                        math.hypot(d[0] - tx, d[1] - ty)))
    pe = np.array([x[4] for x in res]); ae = np.array([x[3] for x in res])
    print(f'{tag}: n={len(res)} pos med={np.median(pe):.3f} p95={np.percentile(pe,95):.3f} '
          f'max={pe.max():.3f} | ang med={np.median(ae):.4f} p95={np.percentile(ae,95):.4f}')
    return res

off = run('int points (legacy)')
assert shm.shm_set_icp_float_points(h, 1) == 0
on = run('float points      ')

print('\nper-45deg systematic bias (mean signed error, px) and |bias|:')
for lo in range(0, 360, 45):
    def bias(res):
        s = [(x[1], x[2]) for x in res if lo <= x[0] < lo + 45]
        bx, by = np.mean([p[0] for p in s]), np.mean([p[1] for p in s])
        return bx, by, math.hypot(bx, by)
    bo, bn = bias(off), bias(on)
    print(f'  {lo:3d}-{lo+45:3d}: off ({bo[0]:+.2f},{bo[1]:+.2f}) |b|={bo[2]:.2f}  '
          f'on ({bn[0]:+.2f},{bn[1]:+.2f}) |b|={bn[2]:.2f}')

# per-angle (72 distinct) mean bias magnitude: sawtooth visibility
def per_angle(res):
    d = {}
    for a, ex, ey, _, _ in res:
        d.setdefault(a, []).append((ex, ey))
    return {a: math.hypot(np.mean([p[0] for p in v]), np.mean([p[1] for p in v])) for a, v in d.items()}
po, pn = per_angle(off), per_angle(on)
common = sorted(set(po) & set(pn))
print(f'\nper-angle |bias| over {len(common)} angles: off med={np.median(list(po.values())):.3f} '
      f'max={max(po.values()):.3f}  on med={np.median(list(pn.values())):.3f} max={max(pn.values()):.3f}')
worse = sum(1 for a in common if pn[a] > po[a])
print(f'float worse on {worse}/{len(common)} angles')
