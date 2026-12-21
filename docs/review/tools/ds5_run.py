"""DS5 v2 runner: full-circle angle test on real F435 instances.

Trains Template\\Template_F435.png over the full circle (0..360 step 1) and
finds it in every DS5\\images image (5 scenes x 30 random rotations). Ground
truth: manifest truth_x/truth_y and truth_angle = base_angle + applied_angle
(the manifest already includes the rotation; the runner sanity-checks this
convention against the first detection before the run).

Engine config = current best (notes 006/012): refine 2 + float ICP points +
subpixel centroid correspondence. min_score 65: the F435 scenes are different
instances of similar cells (cross-instance scores 66-73 after rotation
interpolation; confusers <= 62), so the same-instance gate of 70 would
confound rotation capability with instance variation.

Outputs, both in DS5\\results\\: results.csv (one row per image) and
visual-check overlays as .jpg (quality 90) - red detected box + angle arrow +
angle label, green expected box.

NOTE: superseded by ds5_run_v3.py; kept as the v2 record. Its output layout
predates docs/review/TEST_RULES.md (result\\ + root-level results.csv) - do not
re-run this script; re-running writes the old-style folder back.
"""
import ctypes, csv, os, time, math
import numpy as np, cv2

DLL = r'D:\OpenCode\Projects\Bitmap_Vision\build\Release\shm.dll'
DST = r'D:\OpenCode\Projects\BitmapAI\Image\DS5'
VIS = r'D:\OpenCode\Projects\BitmapAI\Image\DS5\results'
POS_TOL, ANG_TOL = 15.0, 10.0
os.makedirs(VIS, exist_ok=True)

shm = ctypes.WinDLL(DLL)
u8p = ctypes.POINTER(ctypes.c_uint8); i32 = ctypes.POINTER(ctypes.c_int32); f64 = ctypes.POINTER(ctypes.c_double)
shm.shm_create.restype = ctypes.c_void_p; shm.shm_create.argtypes = []
for fn, args in [('shm_set_config', [ctypes.c_void_p, ctypes.c_int32]),
                 ('shm_set_refine', [ctypes.c_void_p, ctypes.c_int32]),
                 ('shm_set_max_candidates', [ctypes.c_void_p, ctypes.c_int32]),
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

def candiff(a):
    a = a % 360.0
    return min(a, 360.0 - a)

def draw_pose(img, x, y, ang, tw, th, color, label, scale=1.0, arrow_len=90.0):
    """Rotated template box + angle arrow pointing ALONG the true orientation.
    The expected box is drawn slightly larger with a longer arrow so both stay
    visible when they coincide (arrows must never be reversed: a flipped
    ground-truth arrow reads as a 180-deg truth error).
    Boxes get a 4-px colored line with a 1-px black core: some viewers render
    thin pure-color lines as black, and the black core keeps the box visible
    there while the colored halo keeps the red/green meaning everywhere else."""
    ov = cv2.RotatedRect((float(x), float(y)), (float(tw) * scale, float(th) * scale), float(-ang))
    v = cv2.boxPoints(ov).astype(np.int32)
    cv2.polylines(img, [v], True, color, 4)
    cv2.polylines(img, [v], True, (0, 0, 0), 1)
    d = ov.points()
    e = d[1] - d[0]
    n = math.hypot(e[0], e[1]) or 1.0
    tip = (float(x) + e[0] / n * arrow_len, float(y) + e[1] / n * arrow_len)
    cv2.arrowedLine(img, (int(x), int(y)), (int(tip[0]), int(tip[1])), color, 2, tipLength=0.25)
    cv2.putText(img, label, (int(x) - 40, int(y) - int(th * scale) // 2 - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

tpl = cv2.imread(os.path.join(DST, 'Template', 'Template_F435.png'), cv2.IMREAD_GRAYSCALE)
rows = list(csv.DictReader(open(os.path.join(DST, 'manifest.csv'))))

h = shm.shm_create()
shm.shm_set_config(h, 2); shm.shm_set_refine(h, 2); shm.shm_set_max_candidates(h, 16)
shm.shm_set_icp_float_points(h, 1); shm.shm_set_icp_corr(h, 1)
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
    rc = shm.shm_find(h, arr(img), img.shape[1], img.shape[0], img.strides[0], b'F',
                      65.0, M, 0.5, xs, ys, an, sc, sco, ctypes.byref(n))
    dt = (time.perf_counter() - t0) * 1000
    assert rc == 0, shm.shm_last_error().decode()
    return [(xs[i], ys[i], an[i], sco[i]) for i in range(n.value)], dt

# ---- verify the manifest angle convention on the first rotated image --------
# manifest truth_angle = base_angle + applied_angle (already includes the
# rotation). Sanity-check that against the alternative reading (base-only).
first = next(r for r in rows if float(r['applied_angle']) > 0)
img = cv2.imread(os.path.join(DST, 'images', first['image']), cv2.IMREAD_GRAYSCALE)
dets, _ = find(img)
assert dets, 'calibration image found nothing'
ta, ap = float(first['truth_angle']), float(first['applied_angle'])
e_direct, e_baseonly = candiff(dets[0][2] - ta), candiff(dets[0][2] - (ta - ap))
print(f'angle convention check: applied={ap} det_angle={dets[0][2]:.1f} '
      f'manifest_truth={ta:.2f} (err {e_direct:.1f}) vs base-only reading (err {e_baseonly:.1f})')
assert e_direct < e_baseonly, 'manifest truth_angle convention does not match detections'

# ---- full run ---------------------------------------------------------------
out, n_hit, fps = [], 0, 0
for r in rows:
    img = cv2.imread(os.path.join(DST, 'images', r['image']), cv2.IMREAD_GRAYSCALE)
    dets, dt = find(img)
    dets, dt = find(img)
    ap = float(r['applied_angle'])
    exp_ang = float(r['truth_angle']) % 360.0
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

    # proper 3-channel clone: cv2.cvtColor(img, cv2.IMREAD_GRAYSCALE) is a
    # constant misuse (code 0 = BGR2BGRA) and yields 4-channel BGRA whose
    # alpha stays 0 -> viewers composite the overlay as BLACK (owner found).
    vis = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    draw_pose(vis, tx, ty, exp_ang, tpl.shape[1], tpl.shape[0], (0, 200, 0), 'expected',
              scale=1.08, arrow_len=125.0)
    if dets:
        draw_pose(vis, dx, dy, da, tpl.shape[1], tpl.shape[0], (0, 0, 255), f'det {da:.1f}deg')
    cv2.imwrite(os.path.join(VIS, os.path.splitext(r['image'])[0] + '.jpg'), vis,
                [cv2.IMWRITE_JPEG_QUALITY, 90])

with open(os.path.join(VIS, 'results.csv'), 'w', newline='') as f:
    wtr = csv.DictWriter(f, fieldnames=list(out[0].keys()))
    wtr.writeheader(); wtr.writerows(out)

pe = np.array([float(o['pos_err_px']) for o in out if o['pos_err_px']])
ae = np.array([float(o['ang_err_deg']) for o in out if o['ang_err_deg']])
tm = np.array([float(o['time_ms']) for o in out])
print(f'images={len(out)} hits={n_hit} ({100*n_hit/len(out):.1f}%) missed={len(out)-n_hit} FP={fps}')
print(f'pos_err px: med={np.median(pe):.2f} p95={np.percentile(pe,95):.2f} max={pe.max():.2f}')
print(f'ang_err deg: med={np.median(ae):.2f} p95={np.percentile(ae,95):.2f} max={ae.max():.2f}')
print(f'find ms: med={np.median(tm):.1f}')
for o in out:
    if not o['hit']:
        print('MISS:', o['image'], 'applied', o['applied_angle'], 'det', o['det_x'], o['det_y'],
              o['det_angle'], 'score', o['det_score'])
