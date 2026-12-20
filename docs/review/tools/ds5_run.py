"""Dataset 5 runner: rotation-search capability test for shm.dll.

Trains the F435 template over the FULL circle (0..360 step 1) and finds it in
every DS1_a image (5 originals + 150 random rotations). Ground truth: the
manifest's transformed truth point and truth_angle +/- applied_angle (the sign
of the rotation direction is calibrated from the first rotated image, then
fixed for the whole run). Outputs: results.csv + red detected box + angle
arrow (green = expected pose) in result/.
"""
import ctypes, csv, os, time, math
import numpy as np, cv2

DLL = r'D:\OpenCode\Projects\Bitmap_Vision\build\Release\shm.dll'
DST = r'D:\OpenCode\Projects\BitmapAI\Image\DS5'
POS_TOL, ANG_TOL = 15.0, 10.0

shm = ctypes.WinDLL(DLL)
u8p = ctypes.POINTER(ctypes.c_uint8); i32 = ctypes.POINTER(ctypes.c_int32); f64 = ctypes.POINTER(ctypes.c_double)
shm.shm_create.restype = ctypes.c_void_p; shm.shm_create.argtypes = []
for fn, args in [('shm_set_config',[ctypes.c_void_p,ctypes.c_int32]),
                 ('shm_set_refine',[ctypes.c_void_p,ctypes.c_int32]),
                 ('shm_set_max_candidates',[ctypes.c_void_p,ctypes.c_int32]),
                 ('shm_add_template',[ctypes.c_void_p,u8p,ctypes.c_int32,ctypes.c_int32,ctypes.c_int32,u8p,
                     ctypes.c_float,ctypes.c_float,ctypes.c_float,ctypes.c_float,ctypes.c_float,ctypes.c_float,
                     ctypes.c_int32,ctypes.c_char_p]),
                 ('shm_find',[ctypes.c_void_p,u8p,ctypes.c_int32,ctypes.c_int32,ctypes.c_int32,ctypes.c_char_p,
                     ctypes.c_float,ctypes.c_int32,ctypes.c_float,f64,f64,f64,f64,f64,i32])]:
    getattr(shm, fn).argtypes = args
shm.shm_last_error.restype = ctypes.c_char_p
def arr(m): return m.ctypes.data_as(u8p)

def candiff(a):
    a = a % 360.0
    return min(a, 360.0 - a)

def draw_pose(img, x, y, ang, tw, th, color, label, scale=1.0, arrow_back=False):
    """Rotated template box + angle arrow (arrow along the box's first edge).
    The expected box is drawn slightly larger with a reversed arrow so it stays
    visible when it coincides with the detected box."""
    ov = cv2.RotatedRect((float(x), float(y)), (float(tw) * scale, float(th) * scale), float(-ang))
    v = cv2.boxPoints(ov).astype(np.int32)
    cv2.polylines(img, [v], True, color, 2)
    d = ov.points()
    e = (d[0] - d[1]) if arrow_back else (d[1] - d[0])
    n = math.hypot(e[0], e[1]) or 1.0
    tip = (float(x) + e[0] / n * 90.0, float(y) + e[1] / n * 90.0)
    cv2.arrowedLine(img, (int(x), int(y)), (int(tip[0]), int(tip[1])), color, 2, tipLength=0.25)
    cv2.putText(img, label, (int(x) - 40, int(y) - int(th * scale) // 2 - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

tpl = cv2.imread(os.path.join(DST, 'Template', 'Template_F435.png'), cv2.IMREAD_GRAYSCALE)
rows = list(csv.DictReader(open(os.path.join(DST, 'manifest.csv'))))

h = shm.shm_create()
shm.shm_set_config(h, 2); shm.shm_set_refine(h, 2); shm.shm_set_max_candidates(h, 16)
t0 = time.perf_counter()
rc = shm.shm_add_template(h, arr(tpl), tpl.shape[1], tpl.shape[0], tpl.strides[0], None,
                          0.0, 360.0, 1.0, 1.0, 1.0, 1.0, 128, b'F')
assert rc == 0, shm.shm_last_error().decode()
print(f'trained 0..360 step 1 in {time.perf_counter()-t0:.1f} s')

M = 16
def find(img):
    xs = (ctypes.c_double * M)(); ys = (ctypes.c_double * M)(); an = (ctypes.c_double * M)()
    sc = (ctypes.c_double * M)(); sco = (ctypes.c_double * M)(); n = ctypes.c_int32(0)
    t0 = time.perf_counter()
    # min_score 65: the F435 scenes are different instances of similar cells
    # (cross-instance scores 66-75 after rotation interpolation; confuser cells
    # score <= 62 measured), so the same-instance acceptance threshold of 70
    # would confound rotation-search capability with instance variation.
    rc = shm.shm_find(h, arr(img), img.shape[1], img.shape[0], img.strides[0], b'F',
                      65.0, M, 0.5, xs, ys, an, sc, sco, ctypes.byref(n))
    dt = (time.perf_counter() - t0) * 1000
    assert rc == 0, shm.shm_last_error().decode()
    return [(xs[i], ys[i], an[i], sco[i]) for i in range(n.value)], dt

# ---- calibrate the rotation-direction sign on the first rotated image -------
first = next(r for r in rows if float(r['applied_angle']) > 0)
img = cv2.imread(os.path.join(DST, 'DS1_a', first['image']), cv2.IMREAD_GRAYSCALE)
dets, _ = find(img)
assert dets, 'calibration image found nothing'
ap, ta = float(first['applied_angle']), float(first['truth_angle'])
e_plus, e_minus = candiff(dets[0][2] - (ta + ap)), candiff(dets[0][2] - (ta - ap))
SIGN = 1 if e_plus <= e_minus else -1
print(f'calibration: applied={ap} det_angle={dets[0][2]:.1f} -> sign={SIGN:+d} '
      f'(err_plus={e_plus:.1f} err_minus={e_minus:.1f})')

# ---- full run ---------------------------------------------------------------
out, n_hit, fps = [], 0, 0
for r in rows:
    img = cv2.imread(os.path.join(DST, 'DS1_a', r['image']), cv2.IMREAD_GRAYSCALE)
    dets, dt = find(img)
    ap = float(r['applied_angle'])
    exp_ang = (float(r['truth_angle']) + SIGN * ap) % 360.0
    tx, ty = float(r['truth_x']), float(r['truth_y'])
    if dets:
        dx, dy, da, ds = dets[0]
        perr = math.hypot(dx - tx, dy - ty)
        aerr = candiff(da - exp_ang)
        hit = perr <= POS_TOL and aerr <= ANG_TOL
    else:
        dx = dy = da = ds = perr = aerr = float('nan')
        hit = False
    nfp = max(0, len(dets) - (1 if hit else 0))
    fps += nfp
    n_hit += 1 if hit else 0
    out.append(dict(image=r['image'], base=r['base'], applied_angle=f'{ap:.2f}',
                    truth_x=f'{tx:.3f}', truth_y=f'{ty:.3f}', truth_angle=f'{exp_ang:.2f}',
                    det_x=f'{dx:.3f}' if dets else '', det_y=f'{dy:.3f}' if dets else '',
                    det_angle=f'{da:.2f}' if dets else '', det_score=f'{ds:.1f}' if dets else '',
                    pos_err_px=f'{perr:.2f}' if dets else '', ang_err_deg=f'{aerr:.2f}' if dets else '',
                    hit=int(hit), n_detections=len(dets), fp=nfp, time_ms=f'{dt:.1f}'))

    vis = cv2.cvtColor(img, cv2.IMREAD_GRAYSCALE)
    draw_pose(vis, tx, ty, exp_ang, tpl.shape[1], tpl.shape[0], (0, 200, 0), 'expected',
              scale=1.08, arrow_back=True)
    if dets:
        draw_pose(vis, dx, dy, da, tpl.shape[1], tpl.shape[0], (0, 0, 255), 'detected')
    cv2.imwrite(os.path.join(DST, 'result', r['image']), vis)

with open(os.path.join(DST, 'results.csv'), 'w', newline='') as f:
    wtr = csv.DictWriter(f, fieldnames=list(out[0].keys()))
    wtr.writeheader(); wtr.writerows(out)

pe = np.array([float(o['pos_err_px']) for o in out if o['pos_err_px']])
ae = np.array([float(o['ang_err_deg']) for o in out if o['ang_err_deg']])
print(f'images={len(out)} hits={n_hit} ({100*n_hit/len(out):.1f}%) missed={len(out)-n_hit} FP={fps}')
print(f'pos_err px: med={np.median(pe):.2f} p95={np.percentile(pe,95):.2f} max={pe.max():.2f}')
print(f'ang_err deg: med={np.median(ae):.2f} p95={np.percentile(ae,95):.2f} max={ae.max():.2f}')
for o in out:
    if not o['hit']:
        print('MISS:', o['image'], 'applied', o['applied_angle'], 'det', o['det_x'], o['det_y'],
              o['det_angle'], 'score', o['det_score'])
