"""P4.4: cost of shm_measure_clutter (for experiment note 011)."""
import ctypes, time
import numpy as np, cv2

DLL = r'D:\OpenCode\Projects\Bitmap_Vision\build\Release\shm.dll'
shm = ctypes.WinDLL(DLL)
u8p = ctypes.POINTER(ctypes.c_uint8); i32 = ctypes.POINTER(ctypes.c_int32)
shm.shm_create.restype = ctypes.c_void_p; shm.shm_create.argtypes = []
for fn, args in [('shm_set_config', [ctypes.c_void_p, ctypes.c_int32]),
                 ('shm_set_refine', [ctypes.c_void_p, ctypes.c_int32]),
                 ('shm_add_template', [ctypes.c_void_p, u8p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
                                       u8p, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
                                       ctypes.c_float, ctypes.c_float, ctypes.c_int32, ctypes.c_char_p]),
                 ('shm_measure_clutter', [ctypes.c_void_p, u8p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
                                          ctypes.c_char_p, ctypes.c_int32,
                                          ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                                          ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                                          ctypes.c_void_p])]:
    getattr(shm, fn).argtypes = args
shm.shm_last_error.restype = ctypes.c_char_p
def arr(m): return m.ctypes.data_as(u8p)

h = shm.shm_create(); shm.shm_set_config(h, 2); shm.shm_set_refine(h, 2)
tpl = np.ascontiguousarray(cv2.imread(r'C:\Users\Winston\AppData\Local\Temp\opencode\hssm_work\tpl_nat_16.png', 0))
assert shm.shm_add_template(h, arr(tpl), tpl.shape[1], tpl.shape[0], tpl.strides[0], None,
                            0, 0, 1, 1, 1, 1, 128, b'T0') == 0
img = np.ascontiguousarray(cv2.imread(r'D:\OpenCode\Projects\BitmapAI\Image\Bitmap_HSSM\8_187_P.png', 0))
H, W = img.shape
print(f'scene {W}x{H}, template {tpl.shape[1]}x{tpl.shape[0]}')

def batch(n):
    rng = np.random.default_rng(1)
    xs = (ctypes.c_double * n)(*[float(x) for x in rng.integers(100, W-100, n)])
    ys = (ctypes.c_double * n)(*[float(y) for y in rng.integers(100, H-100, n)])
    an = (ctypes.c_double * n)(*([0.0] * n)); sc = (ctypes.c_double * n)(*([1.0] * n))
    cl = (ctypes.c_double * n)(); co = (ctypes.c_double * n)()
    rc = shm.shm_measure_clutter(h, arr(img), W, H, img.strides[0], b'T0', n, xs, ys, an, sc, 0, cl, co, None, None)
    assert rc == 0, shm.shm_last_error().decode()
    return cl, co

for n in (1, 9, 32):
    ts = []
    for _ in range(5):
        t0 = time.perf_counter(); batch(n); ts.append(time.perf_counter() - t0)
    ts.sort()
    print(f'  n={n:2d} poses: median {ts[2]*1000:7.1f} ms  p95-ish {ts[-1]*1000:7.1f} ms')
