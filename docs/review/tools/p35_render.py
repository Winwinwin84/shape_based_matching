"""P3.5 render-fidelity test: is the 0.65 px per-angle systematic the ENGINE
or the DS6 INTER_LINEAR warp?

The model side is exact (rotated variants analytically rotate theta and keep
pre-rounding feats_f). Note 008 attributed the residual to "per-angle pixel
selection acting on the resampled DS6 renderings". Note 012 refuted the
integer-target theory but the rendering theory was only probed with one
identity-warp image (inconclusive).

Test: re-render the SAME 288 poses with a high-fidelity rotation (4x
supersample -> INTER_CUBIC rotate -> INTER_AREA downsample), which places
edges far closer to the ideal rotation than a single INTER_LINEAR warp. Run
the engine (refine2 + float + corr1) on both renderings; the GT is the same
affine of the truth point. If the per-angle systematic drops sharply on the
high-fidelity set, the floor is the DS6 warp, not the engine.
"""
import ctypes, csv, os, math
import numpy as np, cv2

DLL = r'D:\OpenCode\Projects\Bitmap_Vision\build\Release\shm.dll'
SRC = r'D:\OpenCode\Projects\BitmapAI\Image\F435'
DST = r'D:\OpenCode\Projects\BitmapAI\Image\DS6'
SCENE = '112_46_P.png'
PHASES = [(0.0, 0.0), (0.5, 0.0), (0.0, 0.5), (0.5, 0.5)]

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
truth = next(r for r in csv.DictReader(open(os.path.join(SRC, 'truth.csv'))) if r['scene'] == SCENE)
tx, ty, ta = float(truth['x']), float(truth['y']), float(truth['angle'])
img = cv2.imread(os.path.join(SRC, SCENE), cv2.IMREAD_GRAYSCALE)
h, w = img.shape
cx, cy = w / 2.0, h / 2.0

h_shm = shm.shm_create()
shm.shm_set_config(h_shm, 2); shm.shm_set_refine(h_shm, 2); shm.shm_set_max_candidates(h_shm, 16)
shm.shm_set_icp_float_points(h_shm, 1); shm.shm_set_icp_corr(h_shm, 1)
assert shm.shm_add_template(h_shm, arr(tpl), tpl.shape[1], tpl.shape[0], tpl.strides[0], None,
                            0.0, 360.0, 1.0, 1.0, 1.0, 1.0, 128, b'F') == 0
M = 16
def find(im):
    xs = (ctypes.c_double * M)(); ys = (ctypes.c_double * M)(); an = (ctypes.c_double * M)()
    sc = (ctypes.c_double * M)(); sco = (ctypes.c_double * M)(); n = ctypes.c_int32(0)
    rc = shm.shm_find(h_shm, arr(im), im.shape[1], im.shape[0], im.strides[0], b'F',
                      60.0, M, 0.5, xs, ys, an, sc, sco, ctypes.byref(n))
    assert rc == 0, shm.shm_last_error().decode()
    return (xs[0], ys[0]) if n.value else None

def render(ang, dx, dy, mode):
    Mrot = cv2.getRotationMatrix2D((cx, cy), float(ang), 1.0)
    Mrot[0, 2] += dx; Mrot[1, 2] += dy
    if mode == 'nearest':
        return cv2.warpAffine(img, Mrot, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)
    if mode == 'cubic':
        return cv2.warpAffine(img, Mrot, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    if mode == 'linear':
        return cv2.warpAffine(img, Mrot, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    if mode == 'supersample':
        S = 4
        up = cv2.resize(img, (w * S, h * S), interpolation=cv2.INTER_CUBIC)
        M4r = cv2.getRotationMatrix2D((cx * S, cy * S), float(ang), 1.0)
        M4r[0, 2] += dx * S; M4r[1, 2] += dy * S
        rot_up = cv2.warpAffine(up, M4r, (w * S, h * S), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        return cv2.resize(rot_up, (w, h), interpolation=cv2.INTER_AREA)
    raise ValueError(mode)

def systematic(mode):
    per = {}
    errs = []
    for ang in range(0, 360, 5):
        for (dx, dy) in PHASES:
            rot = render(ang, dx, dy, mode)
            p = cv2.transform(np.array([[[tx, ty]]], dtype=np.float64),
                              _mk(cx, cy, ang, dx, dy))[0][0]
            d = find(rot)
            if d is None: continue
            ex, ey = d[0] - p[0], d[1] - p[1]
            per.setdefault(ang, []).append((ex, ey))
            errs.append(math.hypot(ex, ey))
    mags = np.array([math.hypot(np.mean([q[0] for q in v]), np.mean([q[1] for q in v])) for v in per.values()])
    return np.median(errs), np.percentile(errs, 95), np.median(mags), np.max(mags)

def _mk(cx, cy, ang, dx, dy):
    M = cv2.getRotationMatrix2D((cx, cy), float(ang), 1.0); M[0, 2] += dx; M[1, 2] += dy
    return M

# Same engine (refine2+float+corr1), same GT (affine of truth point); ONLY the
# scene rendering changes. If the per-angle systematic moves, it is rendering-
# induced (scene-side), not an engine-internal per-angle bias.
for mode in ('nearest', 'linear', 'cubic', 'supersample'):
    med, p95, bias_med, bias_max = systematic(mode)
    print(f'{mode:12s}: pos med={med:.3f} p95={p95:.3f}  per-angle|bias| med={bias_med:.3f} max={bias_max:.3f}')
