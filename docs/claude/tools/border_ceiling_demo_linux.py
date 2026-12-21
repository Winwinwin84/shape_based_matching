import ctypes, numpy as np, cv2, sys
lib = ctypes.CDLL('/home/claude/b2/libshm.so')
u8p = ctypes.POINTER(ctypes.c_uint8); f64 = ctypes.POINTER(ctypes.c_double); i32 = ctypes.POINTER(ctypes.c_int32)
lib.shm_create.restype = ctypes.c_void_p
lib.shm_add_template.argtypes = [ctypes.c_void_p,u8p,ctypes.c_int32,ctypes.c_int32,ctypes.c_int32,u8p]+[ctypes.c_float]*6+[ctypes.c_int32,ctypes.c_char_p]
lib.shm_find.argtypes = [ctypes.c_void_p,u8p,ctypes.c_int32,ctypes.c_int32,ctypes.c_int32,ctypes.c_char_p,ctypes.c_float,ctypes.c_int32,ctypes.c_float,f64,f64,f64,f64,f64,i32]
lib.shm_last_error.restype = ctypes.c_char_p
def P(a): return a.ctypes.data_as(u8p)
def run(scene, tpl, mask=None, nfeat=128):
    h = lib.shm_create()
    rc = lib.shm_add_template(h, P(tpl), tpl.shape[1], tpl.shape[0], tpl.strides[0], P(mask) if mask is not None else None, 0,0,1, 1,1,1, nfeat, b'c')
    if rc: return None, lib.shm_last_error()
    M=8; xs=(ctypes.c_double*M)(); ys=(ctypes.c_double*M)(); an=(ctypes.c_double*M)(); sc=(ctypes.c_double*M)(); so=(ctypes.c_double*M)(); n=ctypes.c_int32(0)
    rc = lib.shm_find(h, P(scene), scene.shape[1], scene.shape[0], scene.strides[0], b'c', 5.0, M, 0.5, xs,ys,an,sc,so,ctypes.byref(n))
    if rc or n.value==0: return None, 'nomatch'
    return (xs[0], ys[0], so[0]), None
imgs = {'case2_test': cv2.imread('/home/claude/repo3/test/case2/test.png',0), 'case0_2': cv2.imread('/home/claude/repo3/test/case0/2.jpg',0), 'case0_1': cv2.imread('/home/claude/repo3/test/case0/1.jpg',0)}
rng = np.random.default_rng(1)
PAD=12
for name, img in imgs.items():
    gx=cv2.Sobel(img,cv2.CV_32F,1,0); gy=cv2.Sobel(img,cv2.CV_32F,0,1); mag=cv2.magnitude(gx,gy)
    H,W=img.shape; S=130
    # pick top edge-density windows
    integ=cv2.integral((mag>80).astype(np.float32))
    cands=[]
    for y in range(PAD,H-S-PAD,25):
        for x in range(PAD,W-S-PAD,25):
            d=integ[y+S,x+S]-integ[y,x+S]-integ[y+S,x]+integ[y,x]; cands.append((d,x,y))
    cands.sort(reverse=True)
    picked=[]
    for d,x,y in cands:
        if all(abs(x-px)>S or abs(y-py)>S for _,px,py in picked): picked.append((d,x,y))
        if len(picked)==4: break
    for d,x,y in picked:
        tight = np.ascontiguousarray(img[y:y+S, x:x+S])
        pad = np.ascontiguousarray(img[y-PAD:y+S+PAD, x-PAD:x+S+PAD])
        mask = np.zeros_like(pad); mask[PAD:PAD+S, PAD:PAD+S]=255
        rt,et = run(img, tight); rp,ep = run(img, pad, mask)
        f=lambda r,e: ('ERR %s'%e) if r is None else 'score %.1f (dx,dy)=(%.1f,%.1f)'%(r[2], r[0]-(x+S/2), r[1]-(y+S/2))
        print(f'{name} crop@({x},{y}) tight: {f(rt,et)} | padded+mask: {f(rp,ep)}')

print('--- tight crop + interior-only mask (guard band), no extra context ---')
for G in (4,6,8):
    res=[]
    for name, img in imgs.items():
        gx=cv2.Sobel(img,cv2.CV_32F,1,0); gy=cv2.Sobel(img,cv2.CV_32F,0,1); mag=cv2.magnitude(gx,gy)
        H,W=img.shape; S=130
        integ=cv2.integral((mag>80).astype(np.float32)); cands=[]
        for y in range(PAD,H-S-PAD,25):
            for x in range(PAD,W-S-PAD,25):
                d=integ[y+S,x+S]-integ[y,x+S]-integ[y+S,x]+integ[y,x]; cands.append((d,x,y))
        cands.sort(reverse=True); picked=[]
        for d,x,y in cands:
            if all(abs(x-px)>S or abs(y-py)>S for _,px,py in picked): picked.append((d,x,y))
            if len(picked)==4: break
        for d,x,y in picked:
            tight=np.ascontiguousarray(img[y:y+S,x:x+S]); m=np.zeros_like(tight); m[G:S-G,G:S-G]=255
            r,e=run(img,tight,m); res.append(r[2] if r else -1)
    print('guard %d px: scores min %.1f med %.1f max %.1f'%(G,min(res),float(np.median(res)),max(res)))
