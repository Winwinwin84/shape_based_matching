"""P4.3 experiment: null (chance) score calibration on HSSM.

Per scene: (a) raw scores at true poses (TP) and confuser poses (detections
not matching GT within 15 px) from shm_find at thr 10, verify OFF (raw shape
score); (b) shm_measure_null_score on a MASKED scene (instances painted over
with their local background median) = the chance distribution.
Calibration claim under test: null_max(masked) < TP min (a threshold above
the chance ceiling cannot lose a true instance), and where confusers land
relative to null_max (confusers > null_max would show the residual gap is
structure, not chance -> motivates the clutter axis, P4.4).
"""
import ctypes, glob, os, math, time
import numpy as np, cv2

DLL = r'D:\OpenCode\Projects\Bitmap_Vision\build\Release\shm.dll'
sys_path = r'C:\Users\Winston\AppData\Local\Temp\opencode\hssm_work'
import sys
sys.path.insert(0, sys_path)
from eval_hssm import VDM  # ground truth tables

shm = ctypes.WinDLL(DLL)
u8p = ctypes.POINTER(ctypes.c_uint8); i32 = ctypes.POINTER(ctypes.c_int32); f64 = ctypes.POINTER(ctypes.c_double)
shm.shm_create.restype = ctypes.c_void_p; shm.shm_create.argtypes = []
for fn, args in [('shm_set_config', [ctypes.c_void_p, ctypes.c_int32]),
                 ('shm_set_refine', [ctypes.c_void_p, ctypes.c_int32]),
                 ('shm_set_max_candidates', [ctypes.c_void_p, ctypes.c_int32]),
                 ('shm_set_score_relax', [ctypes.c_void_p, ctypes.c_float]),
                 ('shm_set_feature_sensitivity', [ctypes.c_void_p, ctypes.c_float, ctypes.c_int32]),
                 ('shm_add_template', [ctypes.c_void_p, u8p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
                                       u8p, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
                                       ctypes.c_float, ctypes.c_float, ctypes.c_int32, ctypes.c_char_p]),
                 ('shm_find', [ctypes.c_void_p, u8p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
                               ctypes.c_char_p, ctypes.c_float, ctypes.c_int32, ctypes.c_float,
                               f64, f64, f64, f64, f64, i32]),
                 ('shm_measure_null_score', [ctypes.c_void_p, u8p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
                                             ctypes.c_char_p, ctypes.c_int32, ctypes.c_double,
                                             f64, f64, f64, i32])]:
    getattr(shm, fn).argtypes = args
shm.shm_last_error.restype = ctypes.c_char_p
def arr(m): return m.ctypes.data_as(u8p)

tpl = np.ascontiguousarray(cv2.imread(os.path.join(sys_path, 'tpl_nat_16.png'), 0))
h = shm.shm_create()
shm.shm_set_config(h, 2); shm.shm_set_refine(h, 2); shm.shm_set_max_candidates(h, 96)
shm.shm_set_score_relax(h, 0.3); shm.shm_set_feature_sensitivity(h, 25, 3)
assert shm.shm_add_template(h, arr(tpl), tpl.shape[1], tpl.shape[0], tpl.strides[0], None,
                            0, 0, 1, 1, 1, 1, 128, b'T0') == 0
print(f'template {tpl.shape}, null tool on step_px=4')

M = 96
def find_raw(img, thr=10.0):
    xs = (ctypes.c_double * M)(); ys = (ctypes.c_double * M)(); an = (ctypes.c_double * M)()
    sc = (ctypes.c_double * M)(); sco = (ctypes.c_double * M)(); n = ctypes.c_int32(0)
    rc = shm.shm_find(h, arr(img), img.shape[1], img.shape[0], img.strides[0], b'T0',
                      thr, M, 0.5, xs, ys, an, sc, sco, ctypes.byref(n))
    assert rc == 0, shm.shm_last_error().decode()
    return [(xs[i], ys[i], sco[i]) for i in range(n.value)]

def mask_instances(img, gt, r=60):
    # r must exceed half the template diagonal (88x86 -> ~62) or part
    # remnants stay in the "negative" scene and contaminate the null.
    msk = np.zeros(img.shape, np.uint8)
    for gx, gy in gt:
        cv2.circle(msk, (int(gx), int(gy)), r, 255, -1)
    return cv2.inpaint(img, msk, 8, cv2.INPAINT_TELEA)

def null_stats(img):
    mean = ctypes.c_double(); p99 = ctypes.c_double(); mx = ctypes.c_double(); poses = ctypes.c_int32()
    t0 = time.perf_counter()
    rc = shm.shm_measure_null_score(h, arr(img), img.shape[1], img.shape[0], img.strides[0],
                                    b'T0', 4, 0.0,
                                    ctypes.byref(mean), ctypes.byref(p99), ctypes.byref(mx),
                                    ctypes.byref(poses))
    assert rc == 0, shm.shm_last_error().decode()
    return mean.value, p99.value, mx.value, poses.value, time.perf_counter() - t0

print(f'{"scene":14s} {"TPmin":>6s} {"TPmed":>6s} {"confmax":>7s} {"nullmean":>8s} {"nullp99":>7s} {"nullmax":>7s} '
      f'{"safe?":>5s} {"conf>null?":>10s}')
for p in sorted(glob.glob(r'D:\OpenCode\Projects\BitmapAI\Image\Bitmap_HSSM\*.png')):
    name = os.path.basename(p)
    gt = VDM[name]
    img = np.ascontiguousarray(cv2.imread(p, 0))
    det = find_raw(img)
    # greedy TP match within 15 px
    pairs = sorted((math.hypot(dx - gx, dy - gy), i, j)
                   for i, (gx, gy) in enumerate(gt) for j, (dx, dy, s) in enumerate(det)
                   if math.hypot(dx - gx, dy - gy) <= 15)
    used_g, used_d, tp_s = set(), set(), []
    for d, i, j in pairs:
        if i in used_g or j in used_d: continue
        used_g.add(i); used_d.add(j); tp_s.append(det[j][2])
    conf_s = [s for j, (_, _, s) in enumerate(det) if j not in used_d]
    masked = mask_instances(img, gt)
    nm, np99, nmx, npos, dt = null_stats(masked)
    tpmin = min(tp_s) if tp_s else float('nan')
    confmax = max(conf_s) if conf_s else float('nan')
    safe = 'yes' if tp_s and nmx < tpmin else 'NO'
    cn = 'yes' if conf_s and confmax > nmx else ('no' if conf_s else '-')
    print(f'{name:14s} {tpmin:6.1f} {np.median(tp_s):6.1f} {confmax:7.1f} {nm:8.2f} {np99:7.2f} {nmx:7.2f} '
          f'{safe:>5s} {cn:>10s}   ({npos} poses, {dt:.2f}s)')
