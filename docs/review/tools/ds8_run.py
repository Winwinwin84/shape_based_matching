"""DS8 runner: how does the rotation+scale engine degrade under skew?

Production config (note 017): context recipe via shm_add_template_roi on the
FULL source 112_46_P.png, ROI (256,215,287,228), pad 12, 0..360 step 1,
refine 2 + float ICP + corr, gate 75.

Two passes per image:
  thr 0   - measurement: best score anywhere (thr0_top_score) and best score
            within 15 px of truth (thr0_gt_score). This is the score-vs-shear
            curve: where the part still matches, and how well.
  thr 75  - production gate: hit/FP/pose errors exactly as a line would see.

Outputs per docs/review/TEST_RULES.md: overlays in DS8\\result\\ (green =
expected sheared box from the manifest corners + true-direction arrow, red =
production top detection), results.csv at the DS8 root naming the recipe.
"""
import ctypes, csv, os, time, math
import numpy as np, cv2

DLL = r'D:\OpenCode\Projects\Bitmap_Vision\build\Release\shm.dll'
SRC = r'D:\OpenCode\Projects\BitmapAI\Image\F435'
DST = r'D:\OpenCode\Projects\BitmapAI\Image\DS8'
VIS = r'D:\OpenCode\Projects\BitmapAI\Image\DS8\result'
POS_TOL, ANG_TOL = 15.0, 10.0
GATE = 75.0
ROI = (256, 215, 287, 228)
PAD = 12
os.makedirs(VIS, exist_ok=True)

shm = ctypes.WinDLL(DLL)
u8p = ctypes.POINTER(ctypes.c_uint8); i32 = ctypes.POINTER(ctypes.c_int32); f64 = ctypes.POINTER(ctypes.c_double)
shm.shm_create.restype = ctypes.c_void_p; shm.shm_create.argtypes = []
for fn, args in [('shm_set_config', [ctypes.c_void_p, ctypes.c_int32]),
                 ('shm_set_refine', [ctypes.c_void_p, ctypes.c_int32]),
                 ('shm_set_max_candidates', [ctypes.c_void_p, ctypes.c_int32]),
                 ('shm_set_icp_float_points', [ctypes.c_void_p, ctypes.c_int32]),
                 ('shm_set_icp_corr', [ctypes.c_void_p, ctypes.c_int32]),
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

M = 16
def find(img, thr):
    xs = (ctypes.c_double * M)(); ys = (ctypes.c_double * M)(); an = (ctypes.c_double * M)()
    sc = (ctypes.c_double * M)(); sco = (ctypes.c_double * M)(); n = ctypes.c_int32(0)
    t0 = time.perf_counter()
    rc = shm.shm_find(h, arr(img), img.shape[1], img.shape[0], img.strides[0], b'F',
                      thr, M, 0.5, xs, ys, an, sc, sco, ctypes.byref(n))
    dt = (time.perf_counter() - t0) * 1000
    assert rc == 0, shm.shm_last_error().decode()
    return [(xs[i], ys[i], an[i], sc[i], sco[i]) for i in range(n.value)], dt

src = cv2.imread(os.path.join(SRC, '112_46_P.png'), cv2.IMREAD_GRAYSCALE)
tpl = cv2.imread(os.path.join(DST, 'Template', 'Template_F435.png'), cv2.IMREAD_GRAYSCALE)
th, tw = tpl.shape
assert np.array_equal(src[ROI[1]:ROI[1]+th, ROI[0]:ROI[0]+tw], tpl), 'ROI no longer byte-exact'
rows = list(csv.DictReader(open(os.path.join(DST, 'manifest.csv'))))

h = shm.shm_create()
shm.shm_set_config(h, 2); shm.shm_set_refine(h, 2); shm.shm_set_max_candidates(h, 16)
shm.shm_set_icp_float_points(h, 1); shm.shm_set_icp_corr(h, 1)
rc = shm.shm_add_template_roi(h, arr(src), src.shape[1], src.shape[0], src.strides[0],
                              ROI[0], ROI[1], ROI[2], ROI[3], PAD,
                              0.0, 360.0, 1.0, 1.0, 1.0, 1.0, 128, b'F')
assert rc == 0, shm.shm_last_error().decode()
print(f'trained context model (roi {ROI} pad {PAD}) 0..360 step 1')

# sanity: the zero-skew warp must still be a ~100 self-match at truth pose
img0 = cv2.imread(os.path.join(DST, 'images', 'skew_s00.png'), cv2.IMREAD_GRAYSCALE)
d0, _ = find(img0, 0.0)
r0 = rows[0]
assert d0 and math.hypot(d0[0][0] - float(r0['truth_x']), d0[0][1] - float(r0['truth_y'])) < 2.0 \
    and d0[0][4] > 95.0, f'zero-skew sanity failed: {d0[:1]}'
print(f'zero-skew sanity: top {d0[0][4]:.1f} at ({d0[0][0]:.1f},{d0[0][1]:.1f}) a={d0[0][2]:.1f}')

def draw_quad(img, pts, color, label):
    v = np.array(pts, dtype=np.int32)
    cv2.polylines(img, [v], True, color, 4)
    cv2.polylines(img, [v], True, (0, 0, 0), 1)
    # Arrow along the ROI's -y edge (c3 -> c0): OpenCV 5 boxPoints orders the
    # red RotatedRect so its arrow edge (d1-d0) is the HEIGHT direction, i.e.
    # the engine's angle-0 reference is the crop's -y. Drawing green along the
    # x edge (c0->c1) reads as a +90-deg truth offset (owner catch, 2026-12-21).
    e = v[0] - v[3]
    n = math.hypot(e[0], e[1]) or 1.0
    c = v.mean(axis=0)
    tip = (c[0] + e[0] / n * 125.0, c[1] + e[1] / n * 125.0)
    cv2.arrowedLine(img, (int(c[0]), int(c[1])), (int(tip[0]), int(tip[1])), color, 2, tipLength=0.25)
    cv2.putText(img, label, (v[0][0], v[0][1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

def draw_box(img, x, y, ang, color, label):
    rr = cv2.RotatedRect((float(x), float(y)), (float(tw), float(th)), float(-ang))
    v = cv2.boxPoints(rr).astype(np.int32)
    cv2.polylines(img, [v], True, color, 4)
    cv2.polylines(img, [v], True, (0, 0, 0), 1)
    d = rr.points()
    e = d[1] - d[0]
    n = math.hypot(e[0], e[1]) or 1.0
    tip = (float(x) + e[0] / n * 90.0, float(y) + e[1] / n * 90.0)
    cv2.arrowedLine(img, (int(x), int(y)), (int(tip[0]), int(tip[1])), color, 2, tipLength=0.25)
    cv2.putText(img, label, (int(x) - 40, int(y) - th // 2 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

out, n_hit, fps = [], 0, 0
for r in rows:
    img = cv2.imread(os.path.join(DST, 'images', r['image']), cv2.IMREAD_GRAYSCALE)
    tx, ty = float(r['truth_x']), float(r['truth_y'])
    ta = float(r['truth_angle'])
    dets0, _ = find(img, 0.0)
    dets, dt = find(img, GATE)
    top0 = max((d[4] for d in dets0), default=float('nan'))
    near = [d for d in dets0 if math.hypot(d[0] - tx, d[1] - ty) <= POS_TOL]
    gt0 = max((d[4] for d in near), default=float('nan'))
    if dets:
        dx, dy, da, dsc, dsco = dets[0]
        perr = math.hypot(dx - tx, dy - ty)
        aerr = candiff(da - ta)
        hit = perr <= POS_TOL and aerr <= ANG_TOL
    else:
        dx = dy = da = dsc = dsco = perr = aerr = float('nan')
        hit = False
    nfp = max(0, len(dets) - (1 if hit else 0))
    fps += nfp; n_hit += 1 if hit else 0
    out.append(dict(image=r['image'], rot_deg=r['rot_deg'], shear_deg=r['shear_deg'],
                    truth_x=f'{tx:.3f}', truth_y=f'{ty:.3f}', truth_angle=f'{ta:.2f}',
                    truth_scale=r['truth_scale'],
                    thr0_top_score=f'{top0:.1f}', thr0_gt_score=f'{gt0:.1f}' if near else '',
                    gate_top_score=f'{dsco:.1f}' if dets else '',
                    gate_det_x=f'{dx:.3f}' if dets else '', gate_det_y=f'{dy:.3f}' if dets else '',
                    gate_det_angle=f'{da:.2f}' if dets else '', gate_det_scale=f'{dsc:.3f}' if dets else '',
                    pos_err_px=f'{perr:.2f}' if dets else '', ang_err_deg=f'{aerr:.2f}' if dets else '',
                    hit=int(hit), n_gate_dets=len(dets), fp=nfp, time_ms=f'{dt:.1f}',
                    train_recipe=f'context+mask(roi{PAD})', min_score=f'{GATE:.0f}'))

    vis = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    quad = [(float(r[f'c{i}x']), float(r[f'c{i}y'])) for i in range(4)]
    draw_quad(vis, quad, (0, 200, 0), f"expected shear {int(r['shear_deg'])}")
    if dets:
        draw_box(vis, dx, dy, da, (0, 0, 255), f'det {dsco:.1f} a{da:.1f}')
    else:
        cv2.putText(vis, f'no det @75 (best {top0:.1f})', (30, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    cv2.imwrite(os.path.join(VIS, os.path.splitext(r['image'])[0] + '.jpg'), vis,
                [cv2.IMWRITE_JPEG_QUALITY, 90])

with open(os.path.join(DST, 'results.csv'), 'w', newline='') as f:
    wtr = csv.DictWriter(f, fieldnames=list(out[0].keys()))
    wtr.writeheader(); wtr.writerows(out)

print(f'{"image":22s} {"shear":>5s} {"rot":>4s} {"thr0top":>7s} {"thr0gt":>6s} {"gate":>6s} '
      f'{"pos":>6s} {"ang":>6s} {"scale":>6s} hit')
for o in out:
    print(f'{o["image"]:22s} {o["shear_deg"]:>5s} {o["rot_deg"]:>4s} {o["thr0_top_score"]:>7s} '
          f'{o["thr0_gt_score"] or "-":>6s} {o["gate_top_score"] or "-":>6s} '
          f'{o["pos_err_px"] or "-":>6s} {o["ang_err_deg"] or "-":>6s} '
          f'{o["gate_det_scale"] or "-":>6s} {o["hit"]}')
print(f'images={len(out)} hits@{GATE:.0f}={n_hit} FP={fps}')
