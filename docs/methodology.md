# SkullView 3D Professional Edition — Methodology & Algorithms

## 1. CUDA C++ GPU Kernels (Compute Capability 8.6, CUDA 12.4)

| # | Kernel | Grid / Memory Pattern | Purpose |
|---|---|---|---|
| 1 | `bgraToGrayscaleKernel` | 1D coalesced (`256` threads/block) | Windows GDI+ BGRA -> 8-bit luminance |
| 2 | `gaussianFilterKernel` | 3D (`16×16×1` blocks × `depth`) | 3×3 binomial Gaussian denoising with exact integer rounding |
| 3 | `medianFilterKernel` | 3D (`16×16×1` blocks × `depth`) | 3×3 salt-and-pepper removal via in-register 9-element sort |
| 4 | `normalizeKernel` | 1D coalesced (`256` threads/block) | Linear min-max intensity stretch to `[0, 255]` |
| 5 | `histogram256Kernel` | **Shared-memory privatized** `sHist[256]` + global `atomicAdd` | Exact 256-bin volume intensity histogram |
| 6 | `thresholdKernel` | 1D coalesced, **64 MB chunk-safe** | Binary bone mask segmentation |
| 7 | `classifyVoxelsKernel` | 1D coalesced | 4-class tissue band classification |
| 8 | `volumeStatsKernel` | **Shared-memory tree reduction** + block-leader atomics | Min, max, mean, stddev, bone fraction, class counts |
| 9 | `removeIsolatedNoiseKernel` | 3D (`16×16×1`) 6-neighbor stencil | Morphological removal of isolated floating noise specks |
| 10 | `ccInitLabelsKernel`, `ccMergeNeighborsKernel`, `ccFlattenAndCountKernel`, `ccFilterMaskKernel` | 3D **GPU lock-free atomic Union-Find** (`atomicMin` path halving) | Exact 3D 6-connected component labeling & small-fragment removal |
| 11 | `mcCountTrianglesKernel` + **`thrust::exclusive_scan`** + `mcEmitTrianglesKernel` | **2-pass GPU Marching Cubes** with `__constant__` 256-case Montani-Scateni-Scopigno lookup table & Thrust parallel prefix-sum | Coalesced GPU isosurface extraction |

## 2. Crack-Free GPU Marching Cubes Table & Thrust Prefix-Sum

To guarantee zero face cracks across ambiguous saddle configurations, SkullView 3D generates the complete 256-case **Montani–Scateni–Scopigno (1994)** lookup table directly from the 6 oriented cube faces (separating inside corners consistently on saddle faces), verifies all 256 cases mathematically in `SkullView3D_Tests.exe`, and uploads the table into CUDA `__constant__` memory (`dMcTriTable`, `dMcTriCount`). Pass 1 counts triangles per voxel cell, `thrust::exclusive_scan` computes exact output triangle offsets in parallel on the GPU, and Pass 2 emits coalesced triangles into GPU memory before edge-key vertex deduplication and area-weighted smooth normal computation.

## 3. Mesh Post-Processing & Exports

- **Taubin Smoothing (`smoothMesh`):** Alternating shrinkage ($\lambda = 0.45$) and inflation ($\mu = -0.48$) Laplacian passes smooth voxel stair-stepping while preserving cranial volume.
- **Mesh Simplification (`simplifyMesh`):** Spatial vertex clustering over a uniform 3D grid averages clustered vertices, discards degenerate triangles, and recomputes smooth normals.
- **Transparent (X-Ray) Rendering:** Uses depth-write-disabled alpha blending (`GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA`) with Fresnel silhouette boosting in `shaders/skull.frag`.
- **GLSL 3D Ray-Casting (`shaders/volume.vert`, `shaders/volume.frag`):** Procedural fullscreen triangle with analytical ray-box intersection against the physical-aspect bounding box, sampling `GL_TEXTURE_3D` (`GL_R8`) and a 256-entry `GL_TEXTURE_1D` RGBA transfer function with front-to-back compositing, early ray termination (`alpha > 0.97`), central-difference 3D gradient lighting, and Maximum Intensity Projection (MIP).

## 4. OpenMP Parallelization & Efficiency

OpenMP implementations support configurable thread counts (`1..N`) and both `schedule(static)` and `schedule(dynamic)` policies. Parallel efficiency is calculated directly from measured median times as:
$$\text{Efficiency (\%)} = \frac{T_{\text{CPU}} / T_{\text{OpenMP}}}{P_{\text{threads}}} \times 100\%$$

## 5. Limitations & Medical Safety

- **Educational Scope:** Intensity thresholding, CCL, measurements, and annotations are for academic visualization only and are not clinically validated.
- **DICOM Transfer Syntaxes:** Native DICOM Part-10 loader supports uncompressed Explicit and Implicit VR Little-Endian CT series; compressed JPEG2000/RLE DICOMs should be decompressed first (`dcmdjpeg` or `dcm2niix -z n`).
- **8-Bit Image Stacks:** PNG/JPG/BMP/TIFF slices represent display intensities and do not preserve calibrated Hounsfield Units or physical spacing.
