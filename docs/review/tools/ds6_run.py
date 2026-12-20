"""DS6 runner (reviewer P0.1): separates seed error from ICP error on EXACT
ground truth (self-rotations of the template's own source scene).

Three passes over the same 288 images: refine 0 (integer lattice seed),
refine 1 (sub-pixel parabola), refine 2 (sub-pixel + ICP = final). Reports
per-level error, per 15-deg angle bucket, per fractional-pixel phase, the
pixel-locking histogram (reviewer 3.3), and the DS5-vs-DS6 decision rule.
"""
import ctypes, csv, os, math, time
import numpy as np, cv2

DLL = r'D:\OpenCode\Projects\Bitmap_Vision\build\Release\shm.dll'
DST = r'D:\OpenCode\Projects\BitmapAI\Image\DS6'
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

tpl = cv2.imread(os.path.join(DST, 'Template_F435.png'), cv2.IMREAD_GRAYSCALE)
rows = list(csv.DictReader(open(os.path.join(DST, 'manifest.csv'))))
imgs = {r['image']: cv2.imread(os.path.join(DST, 'images', r['image']), cv2.IMREAD_GRAYSCALE)
        for r in rows}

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
    return (xs[0], ys[0], an[0], sco[0], n.value) if n.value else None

out = []
t0 = time.perf_counter()
for level in (0, 1, 2):
    shm.shm_set_refine(h, level)
    for r in rows:
        d = find(imgs[r['image']])
        tx, ty, ta = float(r['truth_x']), float(r['truth_y']), float(r['truth_angle'])
        rec = dict(image=r['image'], angle=float(r['angle']), phase=int(r['phase']),
                   refine=level, truth_x=tx, truth_y=ty, truth_angle=ta)
        if d:
            dx, dy, da, ds, nd = d
            rec.update(det_x=dx, det_y=dy, det_angle=da, det_score=ds, n_det=nd,
                       pos_err=math.hypot(dx - tx, dy - ty), ang_err=candiff(da - ta),
                       hit=int(math.hypot(dx - tx, dy - ty) <= POS_TOL
                               and candiff(da - ta) <= ANG_TOL))
        else:
            rec.update(det_x='', det_y='', det_angle='', det_score='', n_det=0,
                       pos_err='', ang_err='', hit=0)
        out.append(rec)
print(f'{len(out)} finds in {time.perf_counter()-t0:.1f} s')

with open(os.path.join(DST, 'results.csv'), 'w', newline='') as f:
    wtr = csv.DictWriter(f, fieldnames=list(out[0].keys()))
    wtr.writeheader(); wtr.writerows(out)

def stats(arr):
    a = np.array(arr, dtype=float)
    return f'n={len(a):3d} med={np.median(a):6.3f} p95={np.percentile(a,95):6.3f} max={a.max():6.3f}'

for level in (0, 1, 2):
    sub = [o for o in out if o['refine'] == level]
    pe = [o['pos_err'] for o in sub if o['pos_err'] != '']
    ae = [o['ang_err'] for o in sub if o['ang_err'] != '']
    nm = sum(1 for o in sub if not o['hit'])
    sc = [o['det_score'] for o in sub if o['det_score'] != '']
    print(f'refine {level}: pos px  {stats(pe)}')
    print(f'refine {level}: ang deg {stats(ae)}   misses={nm}  score {min(sc):.1f}-{max(sc):.1f}')

print('\nper 15-deg bucket (refine 2): pos med / ang med')
for lo in range(0, 360, 15):
    sub = [o for o in out if o['refine'] == 2 and lo <= o['angle'] < lo + 15 and o['pos_err'] != '']
    if sub:
        pe = np.array([o['pos_err'] for o in sub]); ae = np.array([o['ang_err'] for o in sub])
        print(f'  {lo:3d}-{lo+15:3d}: n={len(sub)} pos {np.median(pe):.2f}/{pe.max():.2f} '
              f'ang {np.median(ae):.2f}/{ae.max():.2f}')

print('\nper fractional-pixel phase (refine 2): pos med/max')
for pi in range(4):
    sub = [o for o in out if o['refine'] == 2 and o['phase'] == pi and o['pos_err'] != '']
    pe = np.array([o['pos_err'] for o in sub])
    print(f'  phase {pi}: n={len(sub)} pos {np.median(pe):.2f}/{pe.max():.2f}')

# pixel-locking: fractional part of detected coords (refine 0 and 1)
for level in (0, 1):
    sub = [o for o in out if o['refine'] == level and o['det_x'] != '']
    fx = np.array([o['det_x'] % 1.0 for o in sub])
    hist, _ = np.histogram(fx, bins=10, range=(0, 1))
    print(f'\npixel-lock frac(det_x) refine {level}: ' + ' '.join(f'{v:4d}' for v in hist))

r2 = [o for o in out if o['refine'] == 2 and o['pos_err'] != '']
ds6_pos, ds6_ang = np.median([o['pos_err'] for o in r2]), np.median([o['ang_err'] for o in r2])
print(f'\nDECISION (reviewer P0.1): DS6 final med pos {ds6_pos:.2f} px / ang {ds6_ang:.2f} deg '
      f'vs DS5 1.44 px / 0.71 deg')
if ds6_pos < 0.72:
    print('  -> DS6 << DS5: DS5 error is dominated by INSTANCE VARIATION, not the engine')
elif ds6_pos > 1.0:
    print('  -> DS6 ~= DS5: the error is mostly ENGINE (grid/seed/ICP), not instance variation')
else:
    print('  -> mixed: engine contributes materially; instance variation adds on top')
