# GPU inference backend decision — ncnn Vulkan bake-off vs ONNX Runtime CUDA (CORE C10)

Status: **decided (2026-12-16)** — keep **ONNX Runtime 1.32.0 CUDA execution
provider** as the only supported GPU backend of `shm.dll`; do **not** adopt ncnn
Vulkan now (deferred, see revisit criteria). The bake-off was temporary R&D
work: ncnn and the bench binaries are not repo dependencies and are not
shipped.

## Question

C10 asked whether the optional GPU path should stay on ONNX Runtime's CUDA
execution provider (already integrated in C6/C8/C9) or move to ncnn's Vulkan
backend. Scope: steady-state inference latency and per-process resource
overhead on the dev RTX 4060 Laptop, plus operational fit with the existing
runtime, packaging, model-package and guardrail contracts.

## Method

- **Station:** Windows host `DESKTOP-7EI6G6Q6`, NVIDIA GeForce RTX 4060 Laptop
  GPU (8187 MB, driver 595.79) plus an AMD Radeon 780M integrated GPU.
- **Runtimes:**
  - ONNX Runtime 1.32.0 GPU CUDA12 (pinned production runtime, invoked through
    the production `ai/ort_runtime` wrapper with `use_cuda = true`,
    `cuda_device_id = 0`, bounded 1 GiB CUDA arena default profile; lazy
    preload of the pinned 14-DLL CUDA/cuDNN pack exactly as C8/C9).
  - ncnn prebuilt shared package `20261020` (`windows-vs2022-shared`, x64,
    Vulkan enabled) with `use_vulkan_compute = true`,
    `set_vulkan_device(1)` (the NVIDIA adapter), 4 CPU threads for the CPU
    reference.
- **Model:** synthetic two-layer 3x3 Conv + ReLU network, 32 → 64 → 64
  channels at 64×64 spatial resolution, identical random weights exported to
  ONNX (222 KB) and ncnn param/bin (222 KB). Input is a deterministic 1×32×64×64
  tensor. Both runtimes' outputs were cross-checked against a NumPy reference
  checksum **45123.4750**.
- **Method:** standalone benchmark processes; each report measures process
  model load, first inference (includes lazy init / shader/pipeline setup),
  and steady-state inference time after warm-up. GPU runs: 10 warm-up + 200
  timed iterations (repeated 3×); CPU runs: 5 warm-up + 100 timed iterations.
  Per-process overhead was measured by holding a process alive after warm-up
  and querying `nvidia-smi` free VRAM plus process working set.

## Numeric validation

| Runtime / device | Output checksum | Result |
|---|---|---|
| NumPy reference (float32) | 45123.4750 | reference |
| ncnn CPU | 45123.4785 | matches |
| ONNX Runtime CPU | 45123.4776 | matches |
| ONNX Runtime CUDA (RTX 4060) | 45123.4774 | matches |
| ncnn Vulkan (RTX 4060) | 45102.9611 | fp16 Vulkan path; −0.045 % sum shift |

ncnn Vulkan runs the graph with fp16 arithmetic/weights where supported. The
tiny relative difference here is consistent with fp16 rounding, but it means
every production model would need numerical-parity validation before Vulkan
could be trusted for grading/OCR thresholds.

## Latency (RTX 4060 Laptop, driver 595.79)

Values are ranges over repeated runs; "load" is `get_or_load` / ncnn
`load_param + load_model` and excludes process start-up. ONNX Runtime CUDA
load includes lazy CUDA/cuDNN pack DLL preload and session creation; the very
first cold-process load was ~2.4–5.8 s, subsequent runs ~1.2–1.4 s with warm OS
file cache. ncnn `create_gpu_instance()` also costs ~1.5–1.8 s before its
measured load; cold process start-to-first-result was ~2.2 s.

| Backend / device | Load (ms) | First inference (ms) | Steady mean (ms) | p50 (ms) | p90 (ms) | p99 (ms) |
|---|---|---|---|---|---|---|
| ncnn CPU (4 threads) | ~2 | 3.3–3.5 | 1.79–1.85 | 1.79–1.84 | 1.95–2.00 | 2.23–2.24 |
| ONNX Runtime CPU | 147–162 | 2.7–5.9 | 2.17–2.44 | 2.09–2.35 | 2.33–2.55 | 2.96–3.40 |
| ncnn Vulkan (RTX 4060) | 316–406 | 17.0–17.9 | 0.789–0.827 | 0.766–0.790 | 0.887–0.946 | 1.07–1.42 |
| ONNX Runtime CUDA (RTX 4060) | 1182–1434 | 151–217 | 0.861–1.046 | 0.809–1.052 | 1.058–1.264 | 1.26–1.50 |

Interpretation: on this very small conv-only model both GPU paths complete in
well under 1 ms steady state. ncnn Vulkan is roughly 0.1–0.2 ms faster per
inference (~10–15 % relative on this toy model); both are dominated by much
larger overheads in a real OCR/decode pipeline, and no production model or
per-station cycle-time budget exists yet to show this difference matters.

## Per-process overhead

Held after warm-up; VRAM delta is `nvidia-smi` free-memory drop from a
7956 MB baseline; working set is the benchmark process RSS.

| Backend / device | VRAM delta (MB) | Working set (MB) |
|---|---|---|
| ncnn CPU | 0 | 20.5 |
| ONNX Runtime CPU | 0 | 39.6 |
| ncnn Vulkan (RTX 4060) | 39 | 166.7 |
| ONNX Runtime CUDA (RTX 4060) | 108 | 491.6 |

Both GPU paths need one context per owning process, so the C9 single
GPU-owning-process rule still applies. ncnn Vulkan has a smaller footprint for
this tiny model (39 MB / 167 MB); ORT CUDA's footprint is consistent with C9
(87 MB context + ~8–21 MB for a small session under the bounded arena cap,
plus the CUDA/cuDNN provider host DLLs).

## Operational findings

- **Vulkan adapter enumeration is vendor-dependent.** ncnn saw two Vulkan
  devices on the dev station: index 0 = AMD Radeon 780M iGPU, index 1 =
  NVIDIA RTX 4060 Laptop (ncnn's default selected index 1). Relying on ncnn's
  default device would silently depend on driver enumeration order and could
  pick an integrated GPU on another station; ncnn support would need an
  explicit adapter allowlist matching the CUDA `device_index` contract.
- **Prebuilt ncnn GPU teardown fault.** With the shared prebuilt `ncnn.dll`
  and Vulkan enabled, the benchmark process reliably exited with
  `-1073741819` (`0xC0000005`, access violation) during process/library
  teardown **after** all results were printed and flushed. The CPU path exited
  0. Skipping DLL detach with `TerminateProcess` produced a clean exit 0,
  locating the fault in runtime/library shutdown rather than inference. A
  production integration would require a clean-shutdown build or source-level
  fix and validation; a DLL that crashes on unload is not acceptable for the
  LabVIEW host.
- **Packaging / integration cost.** ONNX Runtime CUDA is already wired into
  `shm.dll`: pinned DLLs preloaded from the module directory, bounded arena
  profile, free-VRAM guard, fail-safe CPU fallback, session cache keyed by
  device/EP, model package manifests/checksums, and the C8/C9 test matrix.
  ncnn would add a second model format/conversion pipeline, a second model
  package path, Vulkan loader/ICD deployment (GPU vendor drivers), duplicate
  guardrail/ownership work, and a separate fp16 parity qualification.
- **Production model direction.** Track A/B models (e.g. PaddleOCR PP-OCRv5
  mobile and detector exports) target ONNX and Apache-2.0 tooling; ONNX Runtime
  already executes them on CPU or CUDA with the same model files and package
  loader. ncnn would require per-model conversion and re-validation.

## Decision

**Keep ONNX Runtime CUDA as the supported GPU backend. Do not add ncnn or a
Vulkan backend to the CORE runtime in this project phase.**

Reasons, in order:

1. The latency gain measured on the synthetic model (0.79–0.83 ms vs
   0.86–1.05 ms) is small in absolute terms and unproven against any
   production model or station cycle-time budget (still blocked on user
   input).
2. ORT CUDA already satisfies the CORE requirements — optional GPU with
   silent CPU fallback, strict explicit-GPU failure, bounded VRAM, free-VRAM
   guard, single-owner process rule, versioned model packages — with a
   validated pinned deployment.
3. ncnn Vulkan adds significant operational surface (vendor adapter
   enumeration, fp16 numerics, teardown fault in the tested prebuilt, Vulkan
   driver deployment, second model format) for a marginal tiny-model speedup.
4. CPU-only stations remain the default and work identically; the GPU path is
   strictly opt-in acceleration for NVIDIA RTX stations.

## Revisit criteria

Re-open this decision only if one of these happens:

- A production Track A/B model misses the per-station cycle-time budget and
  profiling shows the ORT CUDA execution provider is the bottleneck (not
  pre/post-processing or model size), with the bake-off repeated on that
  real model on the target station hardware.
- Non-NVIDIA GPU acceleration (AMD/Intel) becomes a product requirement;
  Vulkan would then be evaluated as a separate backend behind the same
  `SessionParams` / session-cache / guardrail contract.
- The pinned ORT CUDA deployment proves unusable on a target station.

Before any ncnn adoption, require: clean process shutdown, explicit adapter
selection instead of default enumeration order, numeric parity qualification
(including fp16 tolerance) on production models, model conversion pipeline,
and the same fail-safe tests (missing DLL, low VRAM, OOM, concurrency) now
covering ORT CUDA.

## Caveats

- Single station (RTX 4060 Laptop, driver 595.79), single synthetic 2-conv
  model; larger real OCR/detector graphs may shift relative GPU overhead and
  make memory footprint or kernel selection more significant.
- GPU latency on a laptop is sensitive to power/clock state; ranges above show
  run-to-run spread rather than controlled-clock measurements.
- ncnn was evaluated as the prebuilt shared `20261020` package only; a
  custom/static build might avoid the teardown fault but does not change the
  integration and portability findings.
