"""P4.3 experiment part 2: null-score calibration on F435 (clean-background part).

Same method as p43_null.py: TP raw scores from shm_find at low thr, null from
shm_measure_null_score on the instance-masked (inpainted) scene. F435 scenes
have one instance each (truth.csv). Expectation on a clean substrate: null
ceiling far below TP min -> a calibrated threshold exists with wide margin.
"""
import ctypes, os, math, time
import numpy as np, cv2

DLL = r'D:\OpenCode\Projects\Bitmap_Vision\build\Release\shm.dll'
SRC = r'D:\OpenCode\Projects\BitmapAI\Image\F435'

shm = ctypes.WinDLL(DLL)
u8p = ctypes.POINTER(ctypes.c_uint8); i32 = ctypes.POINTER(ctypes.c_int32); f64 = ctypes.POINTER(ctypes.c_double)
shm.shm_create.restype = ctypes.c_void_p; shm.shm_create.argtypes = []
for fn, args in [('shm_set_config', [ctypes.c_void_p, ctypes.c_int32]),
                 ('shm_set_refine', [ctypes.c_void_p, ctypes.c_int32]),
                 ('shm_set_max_candidates', [ctypes.c_void_p, ctypes.c_int32]),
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

import csv
truth = {r['scene']: r for r in csv.DictReader(open(os.path.join(SRC, 'truth.csv')))}
tpl = cv2.imread(os.path.join(SRC, 'Template', 'Template_F435.png'), cv2.IMREAD_GRAYSCALE)
h = shm.shm_create()
shm.shm_set_config(h, 2); shm.shm_set_refine(h, 2); shm.shm_set_max_candidates(h, 16)
assert shm.shm_add_template(h, arr(tpl), tpl.shape[1], tpl.shape[0], tpl.strides[0], None,
                            0.0, 360.0, 1.0, 1.0, 1.0, 1.0, 128, b'F') == 0
print(f'template {tpl.shape}, 361 variants, null tool step_px=8 angle_step=10')

M = 16
def find_raw(img, thr=10.0):
    xs = (ctypes.c_double * M)(); ys = (ctypes.c_double * M)(); an = (ctypes.c_double * M)()
    sc = (ctypes.c_double * M)(); sco = (ctypes.c_double * M)(); n = ctypes.c_int32(0)
    rc = shm.shm_find(h, arr(img), img.shape[1], img.shape[0], img.strides[0], b'F',
                      thr, M, 0.5, xs, ys, an, sc, sco, ctypes.byref(n))
    assert rc == 0, shm.shm_last_error().decode()
    return [(xs[i], ys[i], sco[i]) for i in range(n.value)]

def null_stats(img):
    mean = ctypes.c_double(); p99 = ctypes.c_double(); mx = ctypes.c_double(); poses = ctypes.c_int32()
    t0 = time.perf_counter()
    rc = shm.shm_measure_null_score(h, arr(img), img.shape[1], img.shape[0], img.strides[0],
                                    b'F', 8, 10.0,
                                    ctypes.byref(mean), ctypes.byref(p99), ctypes.byref(mx),
                                    ctypes.byref(poses))
    assert rc == 0, shm.shm_last_error().decode()
    return mean.value, p99.value, mx.value, poses.value, time.perf_counter() - t0

print(f'{"scene":16s} {"TP":>6s} {"nullmean":>8s} {"nullp99":>7s} {"nullmax":>7s} {"margin":>6s} {"safe?":>5s}')
for name in sorted(truth):
    p = os.path.join(SRC, name)
    if not os.path.exists(p):
        continue
    img = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
    t = truth[name]
    gx, gy = float(t['x']), float(t['y'])
    det = find_raw(img)
    tp = [s for (dx, dy, s) in det if math.hypot(dx - gx, dy - gy) <= 15]
    msk = np.zeros(img.shape, np.uint8)
    r = int(math.hypot(tpl.shape[0], tpl.shape[1]) / 2) + 20  # exceed half template diagonal
    cv2.circle(msk, (int(gx), int(gy)), r, 255, -1)
    masked = cv2.inpaint(img, msk, 8, cv2.INPAINT_TELEA)
    nm, np99, nmx, npos, dt = null_stats(masked)
    tps = min(tp) if tp else float('nan')
    safe = 'yes' if tp and nmx < tps else 'NO'
    print(f'{name:16s} {tps:6.1f} {nm:8.2f} {np99:7.2f} {nmx:7.2f} {tps - nmx:6.1f} {safe:>5s}'
          f'   ({npos} poses, {dt:.2f}s)')
