"""P4.4 probe: where does the clean-fixture clutter (255% at r=3) come from?

Hypotheses: (a) subpixel placement shifts the scene ridge off the model
features; (b) the quantized scene ridge is wider than the model's subsampled
features so ridge pixels beyond radius r are 'unexplained'; (c) corners.
Test: same model, integer vs fractional pose; and clutter vs radius on the
template placed at its exact trained pose.
"""
import ctypes
import numpy as np, cv2

DLL = r'D:\OpenCode\Projects\Bitmap_Vision\build\Release\shm.dll'
shm = ctypes.WinDLL(DLL)
u8p = ctypes.POINTER(ctypes.c_uint8); i32 = ctypes.POINTER(ctypes.c_int32); f64 = ctypes.POINTER(ctypes.c_double)
shm.shm_create.restype = ctypes.c_void_p; shm.shm_create.argtypes = []
for fn, args in [('shm_add_template', [ctypes.c_void_p, u8p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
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

clean = np.zeros((120, 120), np.uint8)
cv2.rectangle(clean, (20, 20), (99, 99), 255, 1)
cv2.circle(clean, (60, 60), 20, 255, 1)
h = shm.shm_create()
assert shm.shm_add_template(h, arr(clean), 120, 120, clean.strides[0], None,
                            0, 0, 1, 1, 1, 1, 128, b'c') == 0

def clutter(img, x, y, r):
    xs = (ctypes.c_double * 1)(x); ys = (ctypes.c_double * 1)(y)
    an = (ctypes.c_double * 1)(0.0); sc = (ctypes.c_double * 1)(1.0)
    cl = (ctypes.c_double * 1)(); ep = ctypes.c_int32()
    rc = shm.shm_measure_clutter(h, arr(img), img.shape[1], img.shape[0], img.strides[0], b'c',
                                 1, xs, ys, an, sc, r, cl, None, ctypes.byref(ep), None)
    assert rc == 0, shm.shm_last_error().decode()
    return cl[0], ep.value

# Scene: template pasted at integer offset on black 640 canvas
sc = np.zeros((640, 640), np.uint8)
sc[240:360, 240:360] = clean
print('integer pose (part top-left exactly at feature grid):')
for r in (3, 6, 10, 16, 24):
    cl, ep = clutter(sc, 300.0, 300.0, r)
    print(f'  r={r:2d}  clutter={cl:7.1f}%  edge_px={ep}')
print('fractional pose (0.375, 0.625):')
for r in (3, 6, 10, 16, 24):
    cl, ep = clutter(sc, 300.375, 300.625, r)
    print(f'  r={r:2d}  clutter={cl:7.1f}%  edge_px={ep}')
print('subpixel-interpolated placement (cv2 warp like composite does):')
M = np.float32([[1, 0, 60.375], [0, 1, 60.625]])
sc2 = np.zeros((640, 640), np.uint8)
sc2[180:300, 180:300] = cv2.warpAffine(clean, M, (120, 120))
for r in (3, 6, 10, 16, 24):
    cl, ep = clutter(sc2, 300.375, 300.625, r)
    print(f'  r={r:2d}  clutter={cl:7.1f}%  edge_px={ep}')

# How many nonzero quantized-ish edge px does a plain Sobel-threshold map have?
gx = cv2.Sobel(sc, cv2.CV_32F, 1, 0, ksize=3)
gy = cv2.Sobel(sc, cv2.CV_32F, 0, 1, ksize=3)
mag = cv2.magnitude(gx, gy)
print(f'Sobel>30 px in footprint bbox: {int(((mag[230:371, 230:371]) > 30).sum())}')
