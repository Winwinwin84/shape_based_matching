"""tuner.py - setup-time tuning tool: suggest best / fastest / safest config.

Owner workflow (machine setup):
  1. Capture ~20 example images with the part -> workdir\\images\\pos\\
     Capture some images WITHOUT the part (optional but strongly recommended)
     -> workdir\\images\\neg\\
  2. python tuner.py <workdir> --crop        interactive ROI crop -> template.png
     (cropping from a full frame also records source.png + roi.txt so the
      context recipe can be evaluated)
  3. python tuner.py <workdir>              sweep, evaluate, suggest
  4. Production: shm_create -> shm_setup(handle, "setup_best.yml", &min_score)
     -> shm_find(..., min_score, ...)

A graphical front end for the same engine lives in tuner_gui.py (tkinter). Its
crop dialog can also rotate the rectangle: save_rotated_crop() below
de-rotates the frame so a part sitting at an angle still yields an upright
template (roi.txt then carries crop_angle as well).

What it does (this is a labeled parameter sweep + threshold calibration, not a
decision tree): a reference model establishes each positive image's pose
(pseudo-GT, saved to gt.json - edit if the top match was wrong), then every
config in the grid is trained and measured on the SAME images:

  recall   = positives with a match within pos-tol px / ang-tol deg of GT
  min_pos  = lowest score a true instance reaches
  max_neg  = highest score anywhere in the negatives (confuser ceiling);
             with no negatives, the best score outside the GT window inside
             the positives is used, and the report says FP risk is unmeasured
  margin   = min_pos - max_neg;  suggested gate = midpoint (the note-017 rule)
  time     = median shm_find ms over all images (thr 0, worst case: the gate is
             not known yet, so every candidate is refined). The three picks are
             additionally timed at their own gate -> that is the cycle time
             production sees (on F435: 28.3 ms at thr 0 vs 9.5 ms at gate 71).

Suggestions among configs with recall == 100% and margin >= 3:
  safest  = max margin
  fastest = min median time
  best    = max margin among configs within 1.25x the fastest time

Template constraints (GUI Template page / <workdir>\constraints.json):
  min_angle..max_angle  only this angle range is trained and searched
                        (angle_start / angle_extent in the setup files)
  target_qty            matches expected above the gate on every positive
                        image; negatives expect 0. The sweep counts the
                        target_qty best instances per positive as true (one
                        of them inside the GT window) and verifies the count.

Outputs: report.csv, setup_safest.yml / setup_fastest.yml / setup_best.yml
(shm_setup format). Grid: recipe (context if source.png exists, else tight)
x angle_step {1,2} x pyramid_depth {2,3}; refine 2 + float ICP + corr fixed
(accuracy knobs, not recall knobs). --grid full adds num_features {64,128,192}.
"""
import argparse, ctypes, csv, json, math, os, statistics, sys, time
import numpy as np, cv2

def _dll_path():
    """Locate shm.dll: bundled (frozen exe), SHM_DLL env, next to this script,
    then the repo build folder (dev default)."""
    if getattr(sys, 'frozen', False):
        for base in (getattr(sys, '_MEIPASS', None), os.path.dirname(sys.executable)):
            if base:
                p = os.path.join(base, 'shm.dll')
                if os.path.exists(p):
                    return p
    env = os.environ.get('SHM_DLL')
    if env and os.path.exists(env):
        return env
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'shm.dll')
    if os.path.exists(here):
        return here
    return r'D:\OpenCode\Projects\Bitmap_Vision\build\Release\shm.dll'


DLL = _dll_path()
POS_TOL, ANG_TOL = 15.0, 10.0
CTX_PAD = 12
M = 16                      # find() returns at most this many candidates
DEFAULT_CONSTRAINTS = {'min_angle': 0.0, 'max_angle': 360.0, 'target_qty': 1}
CONSTRAINTS_FILE = 'constraints.json'


class SetupError(RuntimeError):
    """User-fixable setup problem (missing template, no images, bad crop)."""


def parse_constraints(min_angle, max_angle, target_qty):
    """Validate the template constraints: angle range (deg, min <= max, span
    <= 360; min == max = single angle) and target match qty (1..M matches
    expected above the gate on every positive image). Accepts strings."""
    try:
        mn, mx, qf = float(min_angle), float(max_angle), float(target_qty)
    except (TypeError, ValueError):
        raise SetupError('constraints: min angle, max angle and target qty must be numbers')
    if not (math.isfinite(mn) and math.isfinite(mx) and math.isfinite(qf)):
        raise SetupError('constraints: min angle, max angle and target qty must be finite')
    if mx < mn:
        raise SetupError(f'constraints: max angle ({mx:g}) is below min angle ({mn:g})')
    if mx - mn > 360.0:
        raise SetupError('constraints: angle range cannot exceed 360 deg')
    if abs(qf - round(qf)) > 1e-9 or not (1 <= int(round(qf)) <= M):
        raise SetupError(f'constraints: target match qty must be an integer in 1..{M}')
    return {'min_angle': mn, 'max_angle': mx, 'target_qty': int(round(qf))}


def load_constraints(wd):
    """Read <wd>/constraints.json; defaults 0..360 deg, 1 match per positive."""
    p = os.path.join(wd, CONSTRAINTS_FILE)
    if os.path.exists(p):
        try:
            c = json.load(open(p))
        except Exception as e:
            raise SetupError(f'constraints.json is unreadable: {e}')
        return parse_constraints(c.get('min_angle', 0.0), c.get('max_angle', 360.0),
                                 c.get('target_qty', 1))
    return parse_constraints(DEFAULT_CONSTRAINTS['min_angle'], DEFAULT_CONSTRAINTS['max_angle'],
                             DEFAULT_CONSTRAINTS['target_qty'])


def save_constraints(wd, c):
    c = parse_constraints(c.get('min_angle', 0.0), c.get('max_angle', 360.0),
                          c.get('target_qty', 1))
    with open(os.path.join(wd, CONSTRAINTS_FILE), 'w') as f:
        json.dump(c, f, indent=1)
    return c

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

def find(h, img, cls, min_score=0.0):
    xs = (ctypes.c_double * M)(); ys = (ctypes.c_double * M)(); an = (ctypes.c_double * M)()
    sc = (ctypes.c_double * M)(); sco = (ctypes.c_double * M)(); n = ctypes.c_int32(0)
    t0 = time.perf_counter()
    rc = shm.shm_find(h, arr(img), img.shape[1], img.shape[0], img.strides[0], cls,
                      min_score, M, 0.5, xs, ys, an, sc, sco, ctypes.byref(n))
    dt = (time.perf_counter() - t0) * 1000
    if rc != 0:
        raise RuntimeError(shm.shm_last_error().decode())
    return [(xs[i], ys[i], an[i], sco[i]) for i in range(n.value)], dt

def train(h, cfg, tpl, src, roi):
    shm.shm_set_config(h, cfg['depth']); shm.shm_set_refine(h, 2)
    shm.shm_set_max_candidates(h, 16); shm.shm_set_icp_float_points(h, 1); shm.shm_set_icp_corr(h, 1)
    step = cfg['step']; nf = cfg.get('features', 128)
    astart = cfg.get('angle_start', 0.0); aextent = cfg.get('angle_extent', 360.0)
    if cfg['recipe'] == 'context':
        rc = shm.shm_add_template_roi(h, arr(src), src.shape[1], src.shape[0], src.strides[0],
                                      *roi, CTX_PAD, astart, aextent, step, 0.0, 0.0, 0.0, nf, b'C')
    else:
        rc = shm.shm_add_template(h, arr(tpl), tpl.shape[1], tpl.shape[0], tpl.strides[0], None,
                                  astart, aextent, step, 0.0, 0.0, 0.0, nf, b'C')
    if rc != 0:
        raise RuntimeError(f"train failed ({cfg}): {shm.shm_last_error().decode()}")

def crop_flow(wd):
    pos = sorted(glob_images(os.path.join(wd, 'images', 'pos')))
    if not pos:
        sys.exit(f'no positive images in {wd}\\images\\pos - copy the setup captures there first')
    img = cv2.imread(pos[0], cv2.IMREAD_GRAYSCALE)
    print(f'crop the object in {os.path.basename(pos[0])} (drag rect; Enter=accept, c=cancel)')
    r = cv2.selectROI('tuner crop', img, False)
    cv2.destroyAllWindows()
    x, y, w, h = (int(v) for v in r)
    if w < 16 or h < 16:
        sys.exit('crop too small')
    save_crop(wd, img, x, y, w, h, os.path.basename(pos[0]))
    print(f'saved template.png + source.png + roi.txt (context recipe available). Now run: tuner.py {wd}')

def save_crop(wd, img, x, y, w, h, source_name):
    """Persist a crop: tight template + the source frame + roi (context recipe)."""
    cv2.imwrite(os.path.join(wd, 'template.png'), img[y:y + h, x:x + w])
    json.dump({'source': source_name, 'roi': [x, y, w, h]},
              open(os.path.join(wd, 'roi.txt'), 'w'))
    cv2.imwrite(os.path.join(wd, 'source.png'), img)

def save_rotated_crop(wd, img, cx, cy, w, h, angle_deg, source_name):
    """Persist a crop from a (possibly rotated) rectangle.

    (cx, cy) is the rectangle centre in source pixels, (w, h) its size along
    its own axes, angle_deg its rotation (degrees, counter-clockwise on
    screen). The frame is de-rotated around the rectangle centre so the
    rectangle becomes axis-aligned: template.png is the crop of that frame,
    source.png the de-rotated frame (the context recipe stays valid) and
    roi.txt the axis-aligned ROI plus `crop_angle`. With angle ~ 0 this is
    exactly save_crop(). Returns the integer ROI written (x, y, w, h)."""
    H, W = img.shape[:2]
    ang = ((float(angle_deg) + 180.0) % 360.0) - 180.0
    if ang <= -180.0:
        ang += 360.0
    if not (w >= 1 and h >= 1):
        raise ValueError('crop is empty')
    if abs(ang) < 0.05:
        x0 = int(round(cx - w / 2.0)); x1 = int(round(cx + w / 2.0))
        y0 = int(round(cy - h / 2.0)); y1 = int(round(cy + h / 2.0))
        x0 = max(0, min(W - 1, x0)); y0 = max(0, min(H - 1, y0))
        x1 = max(x0 + 1, min(W, x1)); y1 = max(y0 + 1, min(H, y1))
        wi, hi = x1 - x0, y1 - y0
        if wi < 16 or hi < 16:
            raise ValueError('crop too small (min 16x16)')
        save_crop(wd, img, x0, y0, wi, hi, source_name)
        return (x0, y0, wi, hi)
    x0 = max(0, min(W, int(round(cx - w / 2.0))))
    x1 = max(0, min(W, int(round(cx + w / 2.0))))
    y0 = max(0, min(H, int(round(cy - h / 2.0))))
    y1 = max(0, min(H, int(round(cy + h / 2.0))))
    wi, hi = x1 - x0, y1 - y0
    if wi < 16 or hi < 16:
        raise ValueError('crop too small (min 16x16)')
    # de-rotate: dst(q) = src(c + R_ccw(ang) * (q - c)), pixel-index coords
    # (pixel centres sit on integer indices, hence the -0.5 centre).
    M = cv2.getRotationMatrix2D((cx - 0.5, cy - 0.5), ang, 1.0)
    derot = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                           borderMode=cv2.BORDER_REPLICATE)
    cv2.imwrite(os.path.join(wd, 'template.png'), derot[y0:y1, x0:x1])
    json.dump({'source': source_name, 'roi': [int(x0), int(y0), int(wi), int(hi)],
               'crop_angle': round(ang, 2)},
              open(os.path.join(wd, 'roi.txt'), 'w'))
    cv2.imwrite(os.path.join(wd, 'source.png'), derot)
    return (int(x0), int(y0), int(wi), int(hi))

def glob_images(d):
    if not os.path.isdir(d):
        return []
    return sorted(os.path.join(d, f) for f in os.listdir(d)
                  if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')))

def run_tuning(wd, grid='quick', cls=None, log=print, constraints=None):
    """Full sweep + evaluation + setup files. log(str) receives every report
    line (CLI: print; GUI: queue). constraints = {'min_angle', 'max_angle',
    'target_qty'} (None = read <wd>/constraints.json, else defaults
    0..360 deg and 1 match per positive). Returns (rows, picks); picks is None
    when no config qualified. Raises SetupError for user-fixable problems."""
    wd = os.path.abspath(wd)
    tpl_p = os.path.join(wd, 'template.png')
    if not os.path.exists(tpl_p):
        raise SetupError('no template.png - crop the template first')
    tpl = cv2.imread(tpl_p, cv2.IMREAD_GRAYSCALE)
    src, roi = None, None
    rp = os.path.join(wd, 'roi.txt')
    if os.path.exists(os.path.join(wd, 'source.png')) and os.path.exists(rp):
        src = cv2.imread(os.path.join(wd, 'source.png'), cv2.IMREAD_GRAYSCALE)
        roi = json.load(open(rp))['roi']

    if constraints is None:
        cons = load_constraints(wd)
    else:
        cons = parse_constraints(constraints.get('min_angle', 0.0),
                                 constraints.get('max_angle', 360.0),
                                 constraints.get('target_qty', 1))
    astart = cons['min_angle']
    aextent = cons['max_angle'] - astart       # 0 = single angle (min == max)
    qty = cons['target_qty']

    pos_f, neg_f = glob_images(os.path.join(wd, 'images', 'pos')), glob_images(os.path.join(wd, 'images', 'neg'))
    if not pos_f:
        raise SetupError('no positive images in images\\pos')
    pos = [(os.path.basename(p), cv2.imread(p, cv2.IMREAD_GRAYSCALE)) for p in pos_f]
    neg = [(os.path.basename(p), cv2.imread(p, cv2.IMREAD_GRAYSCALE)) for p in neg_f]
    log(f'positives={len(pos)} negatives={len(neg)} template={tpl.shape[1]}x{tpl.shape[0]} '
        f'context={"yes" if src is not None else "no"}')
    log(f'constraints: angle {astart:g}..{cons["max_angle"]:g} deg (extent {aextent:g}), '
        f'target qty {qty} per positive; negatives expect 0')

    # ---- pseudo-GT: reference model, top match per positive (gt.json editable) --
    gt_p = os.path.join(wd, 'gt.json')
    if os.path.exists(gt_p):
        gt = json.load(open(gt_p))
    else:
        ref = {'recipe': 'context' if src is not None else 'tight', 'step': 1, 'depth': 2,
               'angle_start': astart, 'angle_extent': aextent}
        h = shm.shm_create(); train(h, ref, tpl, src, roi)
        gt = {}
        for name, img in pos:
            dets, _ = find(h, img, b'C')
            if dets:
                gt[name] = [round(dets[0][0], 2), round(dets[0][1], 2), round(dets[0][2], 2), round(dets[0][3], 1)]
                if dets[0][3] < 60:
                    log(f'  WARNING {name}: reference top score {dets[0][3]:.1f} < 60 - check the crop')
            else:
                log(f'  WARNING {name}: reference found NOTHING - excluded from GT, will count as miss')
        shm.shm_destroy(h)
        json.dump(gt, open(gt_p, 'w'), indent=1)
        log('wrote gt.json from the reference model - EDIT IT if a top match was wrong, then re-run')
    log(f'GT for {len(gt)}/{len(pos)} positives')

    # ---- sweep ---------------------------------------------------------------
    grid_cfg = []
    recipes = ['context', 'tight'] if src is not None else ['tight']
    feats = [128] if grid == 'quick' else [64, 128, 192]
    for recipe in recipes:
        for step in (1, 2):
            for depth in (2, 3):
                for nf in feats:
                    grid_cfg.append({'recipe': recipe, 'step': step, 'depth': depth,
                                     'features': nf, 'angle_start': astart,
                                     'angle_extent': aextent, 'target_qty': qty})
    rows = []
    for cfg in grid_cfg:
        h = shm.shm_create(); train(h, cfg, tpl, src, roi)
        pos_scores, times, recall, in_frame_conf = [], [], 0, []
        for name, img in pos:
            dets, dt = find(h, img, b'C')
            times.append(dt)
            g = gt.get(name)
            if g:
                near = [d for d in dets if math.hypot(d[0] - g[0], d[1] - g[1]) <= POS_TOL
                        and candiff(d[2] - g[2]) <= ANG_TOL]
                outside = [d for d in dets if not (math.hypot(d[0] - g[0], d[1] - g[1]) <= POS_TOL)]
            else:
                near, outside = [], list(dets)
            # target qty: the near-GT instances plus the highest-scoring others
            # are the expected true instances; the rest are in-frame confusers.
            # With qty == 1 this is exactly the previous rule (all outside the
            # GT window are confusers).
            if near and len(dets) >= qty:
                recall += 1
                need = max(0, qty - len(near))
                assumed = outside[:need]
                conf = outside[need:]
                sc = max(d[3] for d in near)
                if need:
                    sc = min(sc, min(d[3] for d in assumed))
                pos_scores.append(sc)
            else:
                conf = outside
            in_frame_conf.append(max((d[3] for d in conf), default=0.0))
        neg_scores = []
        for name, img in neg:
            dets, dt = find(h, img, b'C')
            times.append(dt)
            neg_scores.append(max((d[3] for d in dets), default=0.0))
        conf_note = 'negatives'
        if not neg:  # no negatives: confusers inside the positive frames (outside the expected set)
            conf_note = 'in-frame confusers (no negatives given - FP risk unmeasured)'
            neg_scores = in_frame_conf
        min_pos = min(pos_scores) if pos_scores else float('nan')
        max_neg = max(neg_scores) if neg_scores else 0.0
        margin = min_pos - max_neg if pos_scores else float('nan')
        gate = round((min_pos + max_neg) / 2.0 * 2) / 2 if pos_scores else float('nan')
        rows.append({**cfg, 'recall': f'{100.0 * recall / len(pos):.1f}', 'n_found': recall, 'n_pos': len(pos),
                     'min_pos': round(min_pos, 1), 'max_confuser': round(max_neg, 1),
                     'margin': round(margin, 1), 'gate': gate,
                     'time_ms_med': round(statistics.median(times), 1)})
        shm.shm_destroy(h)
        r = rows[-1]
        log(f"  {r['recipe']:8s} step{r['step']} d{r['depth']} f{r['features']:3d}: recall {r['recall']}%  "
            f"min_pos {r['min_pos']:5.1f}  confuser {r['max_confuser']:5.1f}  margin {r['margin']:5.1f}  "
            f"gate {r['gate']:5.1f}  {r['time_ms_med']:6.1f} ms")

    qual = [r for r in rows if r['n_found'] == r['n_pos'] and r['margin'] >= 3]
    picks = None
    if qual:
        safest = max(qual, key=lambda r: r['margin'])
        fastest = min(qual, key=lambda r: r['time_ms_med'])
        best = max((r for r in qual if r['time_ms_med'] <= 1.25 * fastest['time_ms_med']),
                   key=lambda r: r['margin'])
        picks = {'safest': safest, 'fastest': fastest, 'best': best}
    for r in rows:
        r.setdefault('time_ms_gate', None)
    if picks:
        # the sweep times at thr 0 (worst case: the gate is not known yet and
        # every candidate gets refined). The picks additionally get the median
        # at their own gate - the cycle time production will actually see.
        timed = {}
        for r in picks.values():
            key = (r['recipe'], r['step'], r['depth'], r['features'])
            if key not in timed:
                h = shm.shm_create(); train(h, r, tpl, src, roi)
                ts = [find(h, img, b'C', r['gate'])[1] for _, img in pos + neg]
                shm.shm_destroy(h)
                timed[key] = round(statistics.median(ts), 1)
            r['time_ms_gate'] = timed[key]

    with open(os.path.join(wd, 'report.csv'), 'w', newline='') as f:
        wtr = csv.DictWriter(f, fieldnames=list(rows[0].keys())); wtr.writeheader(); wtr.writerows(rows)

    if not picks:
        log('NO config reached 100% recall with margin >= 3. See report.csv. Typical causes: '
            'crop includes non-part edges, part deforms between frames, negatives contain look-alikes. '
            'Widen the grid, check gt.json, or re-crop with a cleaner region.')
        return rows, None
    cls = cls or os.path.basename(wd)
    for tag, r in picks.items():
        p = write_setup(wd, cls, tag, r, src is not None)
        log(f'{tag:8s} -> {os.path.basename(p)}   [{r["recipe"]} step{r["step"]} d{r["depth"]} f{r["features"]}, '
            f'gate {r["gate"]}, margin {r["margin"]}, {r["time_ms_med"]} ms at thr 0, '
            f'{r["time_ms_gate"]} ms at gate]')
    log(f'confuser source: {conf_note}')
    log('production: shm_create -> shm_setup(handle, setup_best.yml, &min_score) -> shm_find(min_score)')
    return rows, picks

def write_setup(wd, cls, tag, r, use_ctx, out=None):
    lines = [f'class_id: {cls}']
    if use_ctx:
        lines += ['source: source.png',
                  'roi: [%d, %d, %d, %d]' % tuple(json.load(open(os.path.join(wd, 'roi.txt')))['roi']),
                  f'context_pad: {CTX_PAD}']
    lines += ['template: template.png',
              f'angle_start: {r.get("angle_start", 0.0):g}',
              f'angle_extent: {r.get("angle_extent", 360.0):g}',
              f'angle_step: {r["step"]}',
              'scale_min: 0', 'scale_max: 0', 'scale_step: 0', f'num_features: {r["features"]}',
              f'min_score: {r["gate"]}', 'settings:']
    lines += [f'  pyramid_depth: {r["depth"]}', '  refine: 2', '  icp_float_points: 1', '  icp_corr: 1',
              '  max_candidates: 16']
    out = out or os.path.join(wd, f'setup_{tag}.yml')
    with open(out, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('workdir')
    ap.add_argument('--crop', action='store_true', help='interactive template crop from the first positive image')
    ap.add_argument('--grid', choices=['quick', 'full'], default='quick')
    ap.add_argument('--class', dest='cls', default=None, help='class_id for the setup files (default: workdir name)')
    ap.add_argument('--min-angle', type=float, default=None, help='min trained/searched angle in deg (default: constraints.json or 0)')
    ap.add_argument('--max-angle', type=float, default=None, help='max trained/searched angle in deg (default: constraints.json or 360)')
    ap.add_argument('--qty', type=int, default=None, help='matches expected per positive image, 1..16 (default: constraints.json or 1)')
    a = ap.parse_args()
    wd = os.path.abspath(a.workdir)

    if a.crop:
        crop_flow(wd)
        return
    try:
        flags = a.min_angle is not None or a.max_angle is not None or a.qty is not None
        try:
            cons = load_constraints(wd)
        except SetupError:
            if not flags:
                raise
            cons = parse_constraints(0.0, 360.0, 1)
        if flags:
            cons = parse_constraints(a.min_angle if a.min_angle is not None else cons['min_angle'],
                                     a.max_angle if a.max_angle is not None else cons['max_angle'],
                                     a.qty if a.qty is not None else cons['target_qty'])
            save_constraints(wd, cons)
        _, picks = run_tuning(wd, a.grid, a.cls, constraints=cons)
    except SetupError as e:
        sys.exit(str(e))

if __name__ == '__main__':
    main()
