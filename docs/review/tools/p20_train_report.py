"""Experiment 021 probe: make_angles wrap-dedup + shm_get_train_report on real grids.

1) F435 production scale grid (0.90..1.10 step 0.05 -> 5 scales x 361 angles):
   does any scale silently fail to train? (trained == expected?)
2) Wrap extents: 0..360 step 1 must train 360 variants (360 == 0 dropped),
   0..360 step 2 -> 180, 0..90 step 30 -> 4 (non-wrap untouched).
3) shm_get_train_report: values, error paths, and that a loaded model reports
   loaded-count for both fields.
"""
import ctypes, os
import numpy as np, cv2

DLL = r'D:\OpenCode\Projects\Bitmap_Vision\build\Release\shm.dll'
F435 = r'D:\OpenCode\Projects\BitmapAI\Image\F435'

shm = ctypes.WinDLL(DLL)
u8p = ctypes.POINTER(ctypes.c_uint8); i32 = ctypes.POINTER(ctypes.c_int32)
shm.shm_create.restype = ctypes.c_void_p; shm.shm_create.argtypes = []
for fn, args in [('shm_add_template', [ctypes.c_void_p, u8p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, u8p,
     ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
     ctypes.c_int32, ctypes.c_char_p]),
     ('shm_get_train_report', [ctypes.c_void_p, ctypes.c_char_p, i32, i32]),
     ('shm_save', [ctypes.c_void_p, ctypes.c_char_p]),
     ('shm_load', [ctypes.c_void_p, ctypes.c_char_p])]:
    getattr(shm, fn).argtypes = args
shm.shm_last_error.restype = ctypes.c_char_p
def arr(m): return m.ctypes.data_as(u8p)

tpl = cv2.imread(os.path.join(F435, 'Template', 'Template_F435.png'), cv2.IMREAD_GRAYSCALE)
th, tw = tpl.shape

def train(h, cls, a0, ext, astep, s0, s1, sstep):
    rc = shm.shm_add_template(h, arr(tpl), tw, th, tpl.strides[0], None,
                              a0, ext, astep, s0, s1, sstep, 128, cls)
    assert rc == 0, shm.shm_last_error().decode()

def report(h, cls):
    e = ctypes.c_int32(); t = ctypes.c_int32()
    assert shm.shm_get_train_report(h, cls, ctypes.byref(e), ctypes.byref(t)) == 0
    return e.value, t.value

h = shm.shm_create()
train(h, b'grid', 0.0, 360.0, 1.0, 0.90, 1.10, 0.05)
e, t = report(h, b'grid')
print(f'F435 scale grid 0.90..1.10/0.05 x 361 angles: expected {e} trained {t} '
      f'{"FULL" if e == t else "DEGRADED"}')

train(h, b'w1', 0.0, 360.0, 1.0, 0.0, 0.0, 0.0)
print('wrap 0..360 step 1 :', report(h, b'w1'), '(want 360)')
train(h, b'w2', 0.0, 360.0, 2.0, 0.0, 0.0, 0.0)
print('wrap 0..360 step 2 :', report(h, b'w2'), '(want 180)')
train(h, b'nw', 0.0, 90.0, 30.0, 0.0, 0.0, 0.0)
print('span 0..90 step 30 :', report(h, b'nw'), '(want 4, non-wrap untouched)')
train(h, b'w-', 10.0, -360.0, 45.0, 0.0, 0.0, 0.0)
print('wrap 10..-350/45   :', report(h, b'w-'), '(want 8)')

# error paths
x = ctypes.c_int32()
assert shm.shm_get_train_report(h, b'nope', ctypes.byref(x), ctypes.byref(x)) == -5  # NOT_TRAINED
assert shm.shm_get_train_report(h, b'w1', None, ctypes.byref(x)) == -2                # INVALID_ARG
print('error paths OK (NOT_TRAINED, INVALID_ARG)')

# save/load: loaded model reports loaded-count for both
p = r'C:\Users\Winston\AppData\Local\Temp\opencode\p20_model.bin'
assert shm.shm_save(h, p.encode()) == 0
h2 = shm.shm_create()
assert shm.shm_load(h2, p.encode()) == 0
print('loaded model w1   :', report(h2, b'w1'), '(both = loaded count)')
print('num_templates w1  :', shm.shm_num_templates(h2, b'w1'))
