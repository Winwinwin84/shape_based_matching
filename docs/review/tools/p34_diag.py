"""P3.4 diagnostic: where does the refine-2 residual per-angle bias live?

Theory: rotated variants' int-rounded features bias the SEED pose by
-R*mean(eps) (rotating with angle). The float-points ICP should remove it.
If the residual (0.66 px) is NOT removed, candidates are:
  (a) ICP rejections falling back to the biased seed -> accepted/rejected split
  (b) ICP correspondence bias -> accepted subset still biased
Detection: refine-2 pose identical to refine-1 pose => ICP rejected/no-op.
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

shm.shm_set_refine(h, 1)
r1 = {r['image']: find(imgs[r['image']]) for r in rows}
shm.shm_set_refine(h, 2)
shm.shm_set_icp_float_points(h, 1)
r2 = {r['image']: find(imgs[r['image']]) for r in rows}

acc, rej = [], []   # (angle, ex, ey) at refine 2
for r in rows:
    a = float(r['angle']); tx, ty = float(r['truth_x']), float(r['truth_y'])
    d1, d2 = r1[r['image']], r2[r['image']]
    if not d1 or not d2:
        continue
    moved = math.hypot(d2[0] - d1[0], d2[1] - d1[1]) > 1e-9
    (acc if moved else rej).append((a, d2[0] - tx, d2[1] - ty))

def bias(sub, tag):
    if not sub:
        print(f'{tag}: empty'); return
    d = {}
    for a, ex, ey in sub:
        d.setdefault(a, []).append((ex, ey))
    mags = np.array([math.hypot(np.mean([p[0] for p in v]), np.mean([p[1] for p in v])) for v in d.values()])
    pe = np.array([math.hypot(ex, ey) for _, ex, ey in sub])
    print(f'{tag}: n={len(sub):3d} pos med={np.median(pe):.3f} | per-angle |bias| med={np.median(mags):.3f} max={mags.max():.3f}')

print(f'ICP accepted (pose moved): {len(acc)}/{len(acc)+len(rej)}')
bias(acc, 'accepted')
bias(rej, 'rejected')

# Is the accepted-subset bias a rotating template-frame vector (feature-rounding
# leak) or scene-frame (GT/render)? For rotating-source bias, b(a) rotated back
# by -a should cluster; for scene-frame bias, b(a) itself clusters.
d = {}
for a, ex, ey in acc:
    d.setdefault(a, []).append((ex, ey))
back, direct = [], []
for a, v in d.items():
    bx, by = np.mean([p[0] for p in v]), np.mean([p[1] for p in v])
    th = math.radians(a)
    back.append((bx * math.cos(th) + by * math.sin(th), -bx * math.sin(th) + by * math.cos(th)))
    direct.append((bx, by))
for tag, vec in (('template-frame (rotated back)', back), ('scene-frame', direct)):
    vx, vy = np.mean([p[0] for p in vec]), np.mean([p[1] for p in vec])
    spread = np.hypot(np.array([p[0] for p in vec]) - vx, np.array([p[1] for p in vec]) - vy)
    print(f'accepted bias mean in {tag}: ({vx:+.2f},{vy:+.2f}) spread={np.median(spread):.2f}')
