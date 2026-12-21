"""Border-ceiling audit (reviewer round 2).

Question: does a byte-exact self-match really top out at ~70 because features
near the template crop border were extracted from a gradient that was computed
with BORDER_REPLICATE (blur 7x7 + Sobel + 3x3 majority vote), i.e. from pixels
that do not exist in the scene?

Usage:
  python border_ceiling_audit.py --dll D:\\...\\shm.dll --scene 112_46_P.png --template Template_F435.png

What it does (no engine change, only existing exports):
  1. locates the template inside the scene (TM_SQDIFF; 0 => byte-exact crop)
  2. trains angle-0-only models from the SAME pixels in several ways
       tight           : template as is, no mask (current practice)
       guard G         : template as is + interior-only mask, G px excluded at the border
       context+mask    : template padded with PAD px of REAL scene context, mask = original rect
  3. runs shm_find on the scene it came from and prints score + position offset
Expected if the hypothesis is right: tight ~70, guard/context ~100.
If it is NOT right, the numbers stay ~70 - and that is also a result worth recording
in docs/review/experiments/.
"""
import argparse, ctypes, os, sys
import numpy as np, cv2

ap = argparse.ArgumentParser()
ap.add_argument('--dll', required=True); ap.add_argument('--scene', required=True); ap.add_argument('--template', required=True)
ap.add_argument('--nfeat', type=int, default=128); ap.add_argument('--pad', type=int, default=12)
ap.add_argument('--guards', type=int, nargs='*', default=[2, 4, 6, 8, 12])
ap.add_argument('--depth', type=int, default=2, help='shm_set_config pyramid depth (3 needs ~2x the guard)')
a = ap.parse_args()

lib = (ctypes.WinDLL if os.name == 'nt' else ctypes.CDLL)(a.dll)
u8p = ctypes.POINTER(ctypes.c_uint8); f64 = ctypes.POINTER(ctypes.c_double); i32 = ctypes.POINTER(ctypes.c_int32)
lib.shm_create.restype = ctypes.c_void_p
lib.shm_set_config.argtypes = [ctypes.c_void_p, ctypes.c_int32]
lib.shm_add_template.argtypes = [ctypes.c_void_p, u8p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, u8p] + [ctypes.c_float] * 6 + [ctypes.c_int32, ctypes.c_char_p]
lib.shm_find.argtypes = [ctypes.c_void_p, u8p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_char_p, ctypes.c_float, ctypes.c_int32, ctypes.c_float, f64, f64, f64, f64, f64, i32]
lib.shm_last_error.restype = ctypes.c_char_p
P = lambda m: m.ctypes.data_as(u8p)

def run(scene, tpl, mask=None):
    h = lib.shm_create(); lib.shm_set_config(h, a.depth)
    rc = lib.shm_add_template(h, P(tpl), tpl.shape[1], tpl.shape[0], tpl.strides[0], P(mask) if mask is not None else None,
                              0, 0, 1, 1, 1, 1, a.nfeat, b'c')
    if rc: return None, lib.shm_last_error().decode()
    M = 8; xs, ys, an, sc, so = [(ctypes.c_double * M)() for _ in range(5)]; n = ctypes.c_int32(0)
    rc = lib.shm_find(h, P(scene), scene.shape[1], scene.shape[0], scene.strides[0], b'c', 5.0, M, 0.5, xs, ys, an, sc, so, ctypes.byref(n))
    if rc or n.value == 0: return None, 'no match'
    return (xs[0], ys[0], so[0]), None

scene = np.ascontiguousarray(cv2.imread(a.scene, cv2.IMREAD_GRAYSCALE)); tpl = np.ascontiguousarray(cv2.imread(a.template, cv2.IMREAD_GRAYSCALE))
assert scene is not None and tpl is not None, 'cannot read images'
res = cv2.matchTemplate(scene, tpl, cv2.TM_SQDIFF); mn, _, loc, _ = cv2.minMaxLoc(res)
x0, y0 = loc; th, tw = tpl.shape
print(f'template {tw}x{th} found at ({x0},{y0}); mean sq diff per pixel = {mn/(tw*th):.4f} ({"byte-exact crop" if mn/(tw*th) < 0.01 else "NOT an exact crop - self-match caveat"})')
cx, cy = x0 + tw / 2, y0 + th / 2

def show(label, r, e):
    print(f'{label:<28}', ('ERR ' + e) if r is None else f'score {r[2]:6.1f}   offset ({r[0]-cx:+.1f},{r[1]-cy:+.1f}) px')

r, e = run(scene, tpl); show('tight (current practice)', r, e)
for g in a.guards:
    m = np.zeros_like(tpl); m[g:th - g, g:tw - g] = 255
    r, e = run(scene, tpl, m); show(f'tight + guard {g}px', r, e)
p = a.pad
if x0 >= p and y0 >= p and x0 + tw + p <= scene.shape[1] and y0 + th + p <= scene.shape[0]:
    padded = np.ascontiguousarray(scene[y0 - p:y0 + th + p, x0 - p:x0 + tw + p]); m = np.zeros_like(padded); m[p:p + th, p:p + tw] = 255
    r, e = run(scene, padded, m); show(f'real context {p}px + mask', r, e)
else:
    print('template too close to the scene edge for the real-context variant')
