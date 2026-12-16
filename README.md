# shape_based_matching  

update:   
**[fusion implementation to run faster!](https://github.com/meiqua/shape_based_matching/issues/77)**  
**[icp is also refined to be faster and easier to use](https://github.com/meiqua/shape_based_matching/issues/100)**  

[Transforms in shape-based matching](./Transforms%20in%20shape-based%20matching.pdf)  
[pose refine with icp branch](https://github.com/meiqua/shape_based_matching/tree/icp2D), 0.1-0.5 degree accuracy   
[icp + subpixel branch](https://github.com/meiqua/shape_based_matching/tree/subpixel), < 0.1 degree accuracy  
[icp + subpixel + sim3(previous is so3) branch](https://github.com/meiqua/shape_based_matching/tree/sim3), deal with scale error  

try to implement halcon shape based matching, refer to machine vision algorithms and applications, page 317 3.11.5, written by halcon engineers  
We find that shape based matching is the same as linemod. [linemod pdf](Gradient%20Response%20Maps%20for%20Real-TimeDetection%20of%20Textureless%20Objects.pdf)  

halcon match solution guide for how to select matching methods([halcon documentation](https://www.mvtec.com/products/halcon/documentation/#reference_manual)):  
![match](./match.png)  

## shm.dll — flat C API for production use (Windows x64)

This fork adds a production wrapper around the detector: `shm_api.h/.cpp`
exports a flat `__stdcall` C API (`shm_create`, `shm_add_template`, `shm_find`,
`shm_save/shm_load`, `shm_set_config`, `shm_set_num_threads`,
`shm_set_subpixel`, …) built as `shm.dll` with the static CRT, for hosts like
LabVIEW's Call Library Function Node. Highlights:

- `shm_find` is fully reentrant: N worker threads may match on one handle
  concurrently (results are bit-identical to single-threaded runs).
- `shm_set_subpixel(handle, 1)` adds a parabolic sub-pixel correction to the
  reported centre (measured RMS 1.2 px → 0.4 px on synthetic ground truth);
  off by default so integer results stay bit-identical.
- `shm_set_refine(handle, 2)` adds ICP SE(2) refinement: sub-pixel position
  and sub-degree angle (measured on rotated composites: angle RMS 1.68° →
  0.09°, position RMS 0.76 px → 0.08 px); corrections bounded ±3°/±3 px and
  silently rejected on untrustworthy fits; ≤ 1 ms per returned match. Modes:
  0 off (default, bit-identical), 1 = `shm_set_subpixel(1)`, 2 = ICP.
  `shm_set_max_deformation(handle, px)` sets the ICP correspondence cap
  (default 3.0 px = bit-identical; larger tolerates deformed parts).
- `shm_set_score_relax(handle, 0.7)` relaxes the score gate at the coarse
  (½-res) pyramid level only, so genuine objects whose context differs from
  the training crop are no longer dropped before level-0 refinement; the full
  `min_score` still applies at level 0. Default 1.0 = bit-identical.
- `shm_set_config(handle, 0)` auto-selects the search pyramid depth by inspecting
  the template: the deepest level whose coarsest template still yields at least
  `max(8, num_features/16)` model points is used, so a template too small to
  survive the coarse pass stays at depth 2 instead of being missed (measured:
  64 px → 2, 90 px → 3, 270 px → 3); the model file always stores the resolved
  concrete depth. The match path reuses per-thread scratch buffers (no per-frame
  multi-MB heap churn); results are unchanged.
- `shm_score_visualization(handle, …, pose, …)` breaks a `shm_find` pose down per
  model feature: how many found their edge, how many were one orientation bin
  off, and the scene coordinates of the ones with no edge at all — so you can see
  *where* a match is weak and use the missing-feature count as an occlusion /
  missing-part measure. The counts reproduce the score exactly:
  `score = (4·matched + 3·partial)·100 / (4·total)`, which is the scorer's own
  per-feature credit. Pure post-hoc analysis; `shm_find` is untouched.
- `shm_set_auto_contrast(handle, 1)` estimates the gradient thresholds from each
  template's own gradient histogram instead of the fixed 30/60, for low-contrast
  or reflective parts. Default 0 = bit-identical.
- `shm_train_from_samples(handle, N, ...)` trains one class from N pre-aligned
  samples and keeps only the edge features that recur across them (automatic
  contour pruning): reflections/shadows/noise present in only some samples are
  dropped. `min_support` sets the required sample count; `N == 1` is identical to
  `shm_add_template`. Produces standard templates (no file-format change).
- `shm_test.cpp` (acceptance) and `shm_stress.cpp` (determinism, threads,
  sub-pixel accuracy, edge cases, fuzz, memory) are built as console harnesses.
- **User manual**: [USER_MANUAL.md](USER_MANUAL.md) — deployment, quick start,
  training/finding guidance, symptom table, recipes, measured performance.
- LabVIEW wiring: see [labview/README.md](labview/README.md).

## steps

1. change test.cpp line 9 prefix to top level folder

2. in cmakeList line 23, change /opt/ros/kinetic to somewhere opencv3 can be found(if opencv3 is installed in default env then don't need to)

3. cmake make & run. To learn usage, see different tests in test.cpp. Particularly, scale_test are fully commented.

NOTE: On windows, it's confirmed that visual studio 17 works fine, but there are some problems with MIPP in vs13. You may want old codes without [MIPP](https://github.com/aff3ct/MIPP): [old commit](https://github.com/meiqua/shape_based_matching/tree/fc3560a1a3bc7c6371eacecdb6822244baac17ba)  

## thoughts about the method

The key of shape based matching, or linemod, is using gradient orientation only. Though both edge and orientation are resistant to disturbance,
edge have only 1bit info(there is an edge or not), so it's hard to dig wanted shapes out if there are too many edges, but we have to have as many edges as possible if we want to find all the target shapes. It's quite a dilemma.  

However, gradient orientation has much more info than edge, so we can easily match shape orientation in the overwhelming img orientation by template matching across the img.  

Speed is also important. Thanks to the speeding up magic in linemod, we can handle 1000 templates in 20ms or so.  

[Chinese blog about the thoughts](https://www.zhihu.com/question/39513724/answer/441677905)  

## improvment

Comparing to opencv linemod src, we improve from 6 aspects:  

1. delete depth modality so we don't need virtual func, this may speed up  

2. opencv linemod can't use more than 63 features. Now wo can have up to 8191  

3. simple codes for rotating and scaling img for training. see test.cpp for examples  

4. nms for accurate edge selection  

5. one channel orientation extraction to save time, slightly faster for gray img

6. use [MIPP](https://github.com/aff3ct/MIPP) for multiple platforms SIMD, for example, x86 SSE AVX, arm neon.
   To have better performance, we have extended MIPP to uint8_t for some instructions.(Otherwise we can only use
   half feature points to avoid int8_t overflow)  

7. rotate features directly to speed up template extractions; selectScatteredFeatures more 
evenly; exautive select all features if not enough rather than abort templates(but features <= 4 will abort)

## some test

### Example for circle shape  

#### You can imagine how many circles we will find if use edges  
![circle1](test/case0/1.jpg)
![circle1](test/case0/result/1.png)  

#### Not that circular  
![circle2](test/case0/2.jpg)
![circle2](test/case0/result/2.png)  

#### Blur  
![circle3](test/case0/3.png)
![circle3](test/case0/result/3.png)  

### circle template before and after nms  

#### before nms

![before](test/case0/features/no_nms_templ.png)

#### after nms

![after](test/case0/features/nms_templ.png)  

### Simple example for arbitary shape

Well, the example is too simple to show the robustness  
running time: 1024x1024, 60ms to construct response map, 7ms for 360 templates  

test img & templ features  
![test](./test/case1/result.png)  
![templ](test/case1/templ.png)  


### noise test  

![test2](test/case2/result/together.png)  

## some issues you may want to know  
Well, issues are not clearly classified and many questions are discussed in one issue sometimes. For better reference, some typical discussions are pasted here.  

[object too small?](https://github.com/meiqua/shape_based_matching/issues/13#issuecomment-474780205)  
[failure case?](https://github.com/meiqua/shape_based_matching/issues/19#issuecomment-481153907)  
[how to run even faster?](https://github.com/meiqua/shape_based_matching/issues/21#issuecomment-489664586)  

