# Project Report: SkullView 3D

## GPU-Accelerated 3D Skull Reconstruction and Medical CT Visualization Using CUDA, OpenMP and OpenGL

| Field | Details |
|---|---|
| **Project Title** | SkullView 3D — GPU-Accelerated 3D Skull Reconstruction and Medical CT Visualization Using CUDA, OpenMP and OpenGL |
| **Course Domains** | Parallel Architecture & GPU Programming (PAGP) · Computer Graphics & Virtual Reality (CGVR) |
| **Team Size** | 2 Students |
| **Target Platform** | Windows 11 64-bit · Intel Core i5 (12 Logical Threads) · 8 GB RAM · NVIDIA GeForce RTX 2050 (4 GB VRAM, Compute Capability 8.6) |
| **Technology Stack** | C++17 · CUDA C++ 12.4 (`sm_86`) · OpenMP 2.0 · OpenGL 3.3 Core · GLSL · GLFW 3.4 · Dear ImGui v1.91.5 · CMake + Ninja / Visual Studio 2022 |
| **Verification Status** | 28 / 28 Automated Verification Tests Passed · 28 / 28 Benchmark Rows Exact CPU/OpenMP/CUDA Match (`PASS`) |

> **Medical Safety & Academic Disclaimer:** SkullView 3D is an educational and academic visualization prototype, **not a medical device**. It is not clinically validated and must never be used for clinical diagnosis, surgical planning, or patient treatment. Only anonymized public research datasets or synthetic phantoms should be used.

---

## Abstract

Volumetric visualization of computed tomography (CT) scans combines two computationally demanding domains: high-throughput 3D voxel processing and interactive 3D surface graphics. This report presents the design, implementation, verification, and empirical evaluation of **SkullView 3D**, a native Windows 11 desktop workstation written in C++17, CUDA C++, OpenMP, and OpenGL 3.3. The application loads anonymized CT slice stacks (PNG, JPG, BMP, TIFF) with natural numerical ordering as well as uncompressed NIfTI-1 (`.nii`) medical volumes that preserve physical voxel spacing and calibrated Hounsfield Units (HU). It executes six genuine CUDA C++ GPU kernels—BGRA-to-grayscale conversion, 3×3 per-slice Gaussian denoising, min-max intensity normalization, bone intensity thresholding, 4-class voxel classification, and shared-memory parallel volume statistics—alongside equivalent sequential CPU and multi-threaded OpenMP (static and dynamic scheduling) implementations. Segmented bone masks are reconstructed into deduplicated, smoothly shaded triangular meshes using indexed **Marching Tetrahedra** and rendered interactively via OpenGL 3.3 Core GLSL Blinn-Phong shaders inside an eight-panel Dear ImGui desktop interface. Empirical 5-trial median benchmarks measured on an **NVIDIA GeForce RTX 2050** and **12-thread Intel Core i5** demonstrate **100% byte-for-byte CPU/OpenMP/CUDA equivalence** across all operations and up to **69.53× kernel speedup (9.28× end-to-end including PCIe transfers)** for 3×3 Gaussian filtering and **100.42× kernel speedup (8.18× end-to-end)** for shared-memory volume statistics at 192³ voxels (7.08 million voxels).

---

## 1. Introduction & Problem Statement

### 1.1 Motivation

Modern head CT scanners produce stacks of hundreds of 2D axial slices representing millions of volumetric pixels (voxels). Inspecting 2D slices alone makes it difficult to perceive complex 3D cranial anatomy such as orbital cavities, cranial vault contours, and skull-base openings. Reconstructing a 3D bone surface interactively requires:

1. **Fast volumetric preprocessing and segmentation** (noise filtering, contrast normalization, thresholding, classification, and statistical summarization across millions of voxels).
2. **Accurate isosurface extraction** that converts binary volumetric masks into clean, outward-facing, smoothly shaded triangular meshes.
3. **Interactive 2D/3D visualization** allowing simultaneous exploration of axial slices, segmentation masks, and rotatable 3D geometry on modest consumer hardware (8 GB RAM and an entry-level RTX 2050 laptop GPU).

### 1.2 Objectives

- **PAGP Objectives:** Implement real CUDA C++ kernels with explicit grid/block/thread indexing, shared-memory reductions, persistent GPU VRAM management (`CudaVolumeSession`), CUDA event timing vs. full host-device transfer timing, OpenMP static/dynamic CPU scheduling comparisons, and strict CPU/GPU correctness verification.
- **CGVR Objectives:** Implement 3D volume assembly, indexed Marching Tetrahedra surface reconstruction with vertex deduplication and smooth area-weighted normals, OpenGL 3.3 Core GLSL three-point Blinn-Phong lighting, offscreen FBO rendering, wireframe/solid modes, orbit/pan/zoom camera controls, and a synchronized 2D CT slice viewer.

---

## 2. Hardware, Software & Development Environment

| Component | Specification (Verified on Target Machine) |
|---|---|
| Operating System | Windows 11 64-bit |
| CPU | Intel Core i5 (12 OpenMP hardware threads) |
| System Memory | 8 GB RAM (application enforces a 512 MB volume safety ceiling) |
| GPU | NVIDIA GeForce RTX 2050 (Ampere, Compute Capability 8.6, 16 SMs, 4096 MB VRAM) |
| GPU Driver / CUDA | NVIDIA Driver 552.27 · CUDA Toolkit 12.4 (`nvcc` 12.4.131, target `sm_86`) |
| C++ Compiler | Visual Studio 2022 Build Tools v17.14.45 (MSVC 19.44.35230.0, C++17, `/W4`) |
| CPU Parallelism | OpenMP (`-openmp`, configurable 1–12 threads, Static & Dynamic scheduling) |
| Graphics & UI | OpenGL 3.3 Core Profile · GLSL 330 · GLFW 3.4 · Dear ImGui v1.91.5 |
| Build System | CMake 4.4.4 with Ninja / Visual Studio 17 2022 generator and CTest |

---

## 3. System Architecture

SkullView 3D separates data ingestion, parallel compute (CUDA, OpenMP, Sequential CPU), 3D mesh reconstruction, OpenGL rendering, benchmarking, and Dear ImGui user interaction into decoupled C++/CUDA modules linked into a shared `skullview_core` static library used by both `SkullView3D.exe` and `SkullView3D_Tests.exe`.

```mermaid
flowchart LR
    subgraph Input["Module 1: Dataset Loading"]
        A1["CT Image Folder - PNG JPG BMP TIFF"]
        A2["NIfTI-1 Volume - .nii HU and Spacing"]
        A3["8-bit RAW or Synthetic Phantom"]
        A4["GDI+ LockBits and Natural Sort"]
        A1 --> A4
    end

    subgraph Compute["Modules 3-6: Parallel Processing - PAGP"]
        B1["CUDA GPU Engine - RTX 2050 sm_86"]
        B2["Persistent CudaVolumeSession VRAM"]
        B3["OpenMP CPU Engine - Static and Dynamic"]
        B4["Sequential CPU Reference"]
        B1 --- B2
    end

    subgraph Recon["Module 7: 3D Reconstruction"]
        C1["Indexed Marching Tetrahedra"]
        C2["Edge Deduplication and Smooth Normals"]
        C1 --> C2
    end

    subgraph Vis["Modules 2, 8, 9, 10: OpenGL 3.3 and Dear ImGui"]
        D1["OpenGL 3.3 FBO Blinn-Phong 3D Viewer"]
        D2["2D CT Slice Texture Viewer and Histogram"]
        D3["Benchmark Dashboard and CSV Export"]
    end

    A4 --> B1
    A2 --> B1
    A3 --> B1
    A4 --> B3
    A4 --> B4
    B1 --> C1
    B3 --> C1
    C2 --> D1
    B1 --> D2
    B1 --> D3
    B3 --> D3
    B4 --> D3
```

### 3.1 Directory & Module Structure

| Module | Files | Key Responsibilities |
|---|---|---|
| Volume Container | `include/volume.hpp`, `src/volume.cpp` | 3D Z-major voxel array, physical spacing & HU metadata, synthetic skull phantom (`makeDemoVolume`), RAW loader, BMP slice stack exporter |
| Image Loader | `include/image_loader.hpp`, `src/image_loader.cpp` | Natural numerical filename comparator (`naturalLessWide`), GDI+ `LockBits` folder loader, NIfTI-1 `.nii` reader/writer, native Windows folder/file dialogs |
| Preprocessing | `include/preprocessing.hpp`, `src/preprocessing.cpp` | CPU reference BGRA-to-grayscale, 3×3 Gaussian blur, min-max normalization, image quality validation (`validateVolumeQuality`) |
| Segmentation | `include/segmentation.hpp`, `src/segmentation.cpp` | Sequential CPU thresholding, 4-class voxel tissue classification, volume statistics reference |
| CUDA Processor | `include/cuda_processor.hpp`, `src/cuda_processor.cu` | 6 CUDA kernels, device query (`queryCudaDevice`), CUDA event & total wall-clock timing, resident VRAM `CudaVolumeSession` |
| OpenMP Processor | `include/openmp_processor.hpp`, `src/openmp_processor.cpp` | Parallel thresholding, Gaussian blur, normalization, classification, and stats with configurable thread count and static/dynamic scheduling |
| 3D Reconstruction | `include/reconstruction.hpp`, `src/reconstruction.cpp` | Indexed Marching Tetrahedra with edge hashing, outward winding, area-weighted smooth normals, and physical voxel spacing |
| OpenGL Renderer | `include/gl_loader.hpp`, `src/gl_loader.cpp`, `include/renderer.hpp`, `src/renderer.cpp`, `shaders/*` | Zero-dependency OpenGL 3.3 function loader, GLSL 330 Blinn-Phong shaders, offscreen FBO rendering, 2D slice textures, PNG screenshot capture |
| Benchmarking | `include/benchmark.hpp`, `src/benchmark.cpp` | Multi-trial median benchmarking, exactness checks, scaling suite (`64³`–`192³`), CSV export |
| Desktop GUI & CLI | `include/gui.hpp`, `src/gui.cpp`, `src/main.cpp` | 8-tab Dear ImGui workstation, keyboard/mouse controls, CLI loading/benchmarking/screenshot automation |
| Verification Tests | `tests/test_suite.cpp` | 28 automated end-to-end correctness and regression tests |

---

## 4. Methodology & Module Implementation

### 4.1 CT Dataset Loading & Medical Calibration Fidelity

- **Image-Stack Folder Loading:** Scans a user-selected directory for `.png`, `.jpg`, `.jpeg`, `.bmp`, `.tif`, and `.tiff` files, sorts filenames with a custom **natural numerical comparator** (`slice_2.png` precedes `slice_10.png`), verifies identical dimensions across every slice, decodes pixels using Windows GDI+ `Bitmap::LockBits` (avoiding per-pixel `GetPixel` overhead), and converts BGRA rows to 8-bit grayscale on the GPU via `bgraToGrayscaleKernel` (with automatic CPU fallback).
- **Direct NIfTI-1 (`.nii`) Support:** Parses uncompressed 348-byte little-endian NIfTI-1 headers (`magic == "n+1"`), supporting `uint8`, `int16`, `uint16`, and `float32` payloads. Unlike 8-bit PNG/JPG exports, the NIfTI-1 reader preserves physical voxel spacing (`pixdim[1..3]` in mm) and calibrated Hounsfield Unit scaling ($HU = \text{raw} \cdot \text{scl\_slope} + \text{scl\_inter}$), applying bone window/level mapping (`center = 400`, `width = 1800` by default) for 8-bit display while retaining the raw HU array and displaying an explicit calibration notice in the UI.
- **8 GB RAM Safeguards:** Enforces a 512 MB safety ceiling for 8-bit stacks and 128M voxels for NIfTI volumes, with automatic `voxelStep = 2` mesh downsampling above 16M voxels.

### 4.2 Image Preprocessing & Quality Validation

- **3×3 Gaussian Denoising:** Applies a separable-equivalent 3×3 binomial kernel per axial slice:
  $$K = \frac{1}{16}\begin{bmatrix}1 & 2 & 1 \\ 2 & 4 & 2 \\ 1 & 2 & 1\end{bmatrix}$$
  with clamped borders and exact integer rounding `(sum + 8) >> 4` across CPU, OpenMP, and CUDA so all three implementations match bit-for-bit.
- **Min-Max Normalization:** Stretches intensities from $[v_{\min}, v_{\max}]$ to $[0, 255]$ via `((v - min) * 255 + span / 2) / span`.
- **Quality Validation:** Reports dynamic range, intensity mean, standard deviation, estimated signal-to-noise ratio ($\text{mean} / \sigma$), blank/constant slice count, and low-contrast or uncalibrated-HU warnings.

### 4.3 CUDA C++ GPU Parallel Processing (PAGP)

Six real CUDA kernels execute natively on the RTX 2050 (`sm_86`):

1. **`bgraToGrayscaleKernel`** — 1D grid (`256` threads/block), luminance conversion `(299R + 587G + 114B) / 1000`.
2. **`gaussianFilterKernel`** — 3D grid (`16 × 16 × 1` blocks over `(ceil(W/16), ceil(H/16), D)`), parallel per-slice 3×3 denoising.
3. **`normalizeKernel`** — 1D grid (`256` threads/block), linear intensity scaling using GPU-computed extrema.
4. **`thresholdKernel`** — 1D grid (`256` threads/block), binary bone mask generation (`v >= threshold ? 255 : 0`).
5. **`classifyVoxelsKernel`** — 1D grid (`256` threads/block), 4-band intensity classification (Air/Background, Soft Tissue, Low-Density Bone, Dense Cortical Bone).
6. **`volumeStatsKernel`** — Grid-stride parallel loop with **256-thread shared-memory tree reduction** (`sMin`, `sMax`, `sSum`, `sSumSq`, `sAbove`, `sCls0..3`) followed by a single block-leader atomic merge (`atomicMin`, `atomicMax`, `atomicAdd`) into global memory.

To minimize PCIe transfer overhead during interactive threshold slider adjustment, `CudaVolumeSession` allocates resident VRAM buffers (`dRaw_`, `dWork_`, `dScratch_`, `dMask_`, `dStats_`) once per dataset load and runs preprocessing, thresholding, and statistics directly in GPU memory.

### 4.4 OpenMP CPU Parallel Processing (PAGP)

`src/openmp_processor.cpp` implements multi-threaded CPU counterparts with runtime-configurable thread counts (`num_threads(threads)`) and both `schedule(static)` and `schedule(dynamic, chunk)` directives. Because MSVC implements OpenMP 2.0 (which lacks `reduction(min/max:...)` and unsigned loop counters), loops use signed `long long` indices and reductions use thread-local accumulators merged inside `#pragma omp critical` to guarantee race-free, exact results.

### 4.5 Indexed Marching Tetrahedra 3D Reconstruction (CGVR)

Each voxel cell `(x, y, z)` that straddles the isosurface (skipping `0/8` empty and `8/8` solid cells) is split into 6 non-overlapping Kuhn tetrahedra. For every surface-crossing tetrahedron:

1. Edge-midpoint vertices are deduplicated via an `std::unordered_map<EdgeKey, uint32_t>` keyed by canonical grid endpoint indices `(minIdx, maxIdx)`. On the `96³` synthetic skull phantom, this produces **267,856 triangles** sharing only **133,918 unique vertices** (a **6.0× vertex reduction** compared to 803,568 unindexed vertices).
2. Triangle winding is oriented consistently from the inside-corner centroid toward the outside-corner centroid so all surface normals face outward.
3. Degenerate near-zero-area triangles are discarded, and area-weighted face normals are accumulated per vertex and normalized for smooth shading.
4. Physical voxel spacing (`spacingX`, `spacingY`, `spacingZ`) is preserved and normalized into $[-1, 1]$. Empty masks safely produce a valid zero-triangle mesh without crashing.

### 4.6 OpenGL 3.3 Core Rendering & Dear ImGui Workstation (CGVR)

- **Offscreen FBO 3D Viewport:** Uploads indexed `Vertex { position, normal }` arrays into a VAO/VBO/EBO and renders to a dynamically resized offscreen RGBA8 + Depth24 framebuffer displayed inside Dear ImGui (`ImGui::Image`).
- **GLSL 330 Core Three-Point Blinn-Phong Shading (`shaders/skull.vert`, `shaders/skull.frag`):** Combines a warm key directional light, cool fill light, subtle back rim light, hemisphere ambient shading, specular highlights, and two-sided normal flipping (`gl_FrontFacing`) so hollow cranial interiors shade naturally.
- **Interactive Workstation:** Provides 8 left-sidebar views (*Dashboard, Load CT Dataset, CT Slice Viewer, Image Preprocessing, Bone Segmentation, 3D Reconstruction, Performance Benchmark, About Project*) with Solid, Wireframe, and Solid+Wireframe modes, mouse orbit/pan/zoom, real-time 2D slice overlay, intensity histogram, and live benchmark charts.

---

## 5. Experimental Evaluation & Performance Benchmarks

### 5.1 Benchmarking Protocol

All performance data was measured directly on the target Windows 11 laptop (**Intel Core i5, 12 OpenMP threads, 8 GB RAM, NVIDIA GeForce RTX 2050, CUDA 12.4**) using `SkullView3D.exe --benchmark-csv benchmarks/benchmark_results.csv 5`:

- **Trials:** Median of **5 repeated trials** per configuration (after one GPU warmup launch to exclude initial CUDA context creation).
- **CUDA Event Timing (`cuda_kernel_ms`):** Strictly measures GPU kernel execution via `cudaEventRecord` / `cudaEventElapsedTime`.
- **CUDA Total Timing (`cuda_total_ms`):** Measures end-to-end wall-clock latency including `cudaMalloc`, host-to-device `cudaMemcpy`, kernel execution, synchronization, device-to-host `cudaMemcpy`, and `cudaFree`.
- **Correctness:** Every single benchmark row validates OpenMP Static, OpenMP Dynamic, and CUDA output byte-for-byte against the sequential CPU reference (`28 / 28 PASS`).

### 5.2 Operation-Wise Comparison at `192 × 192 × 192` (7,077,888 Voxels, Threshold = 135)

| Operation | Seq CPU (ms) | OpenMP Static 12T (ms) | OpenMP Dynamic 12T (ms) | CUDA Total w/ Transfers (ms) | CUDA Kernel Only (ms) | OpenMP Best Speedup | CUDA Total Speedup | CUDA Kernel Speedup | CPU/GPU Match |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Thresholding** | 10.9816 | 4.2092 | 4.0185 | 4.1537 | 0.4754 | 2.73× | 2.64× | **23.10×** | PASS |
| **Gaussian Filter 3×3** | 40.0024 | 15.3783 | 12.1181 | 4.3090 | 0.5753 | 3.30× | **9.28×** | **69.53×** | PASS |
| **Intensity Normalization** | 21.8480 | 7.0301 | 6.0869 | 4.5902 | 0.4299 | 3.59× | **4.76×** | **50.82×** | PASS |
| **Voxel Classification** | 14.0623 | 4.9001 | 4.8333 | 4.2706 | 0.4582 | 2.91× | **3.29×** | **30.69×** | PASS |
| **Volume Stats (Reduction)** | 21.0805 | 4.1501 | 4.1501 | 2.5770 | 0.2099 | 5.08× | **8.18×** | **100.42×** | PASS |

### 5.3 Scaling Across Volume Sizes (Gaussian 3×3 Filter, Threshold = 135)

| Volume Size | Voxel Count | Seq CPU (ms) | OpenMP Dynamic (ms) | CUDA Total (ms) | CUDA Kernel (ms) | CUDA Total Speedup | CUDA Kernel Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|
| `64 × 64 × 64` | 262,144 | 1.4470 | 0.3964 | 0.9207 | 0.0763 | 1.57× | 18.97× |
| `96 × 96 × 96` | 884,736 | 4.8000 | 1.2087 | 1.2525 | 0.1093 | 3.83× | 43.90× |
| `128 × 128 × 128` | 2,097,152 | 11.3898 | 3.7894 | 1.8572 | 0.1493 | 6.13× | 76.30× |
| `192 × 192 × 192` | 7,077,888 | 40.0024 | 12.1181 | 4.3090 | 0.5753 | **9.28×** | **69.53×** |

```mermaid
xychart-beta
    title "Gaussian 3x3 Execution Time vs Volume Size (ms, Lower is Faster)"
    x-axis ["64^3 (0.26M)", "96^3 (0.88M)", "128^3 (2.10M)", "192^3 (7.08M)"]
    y-axis "Median Time (ms)" 0 --> 42
    bar [1.45, 4.80, 11.39, 40.00]
    bar [0.40, 1.21, 3.79, 12.12]
    bar [0.92, 1.25, 1.86, 4.31]
    line [0.08, 0.11, 0.15, 0.58]
```
*(Bars from left to right at each volume size: Sequential CPU, OpenMP Dynamic 12T, CUDA Total with Transfers; Line: CUDA Kernel Only.)*

### 5.4 Thresholding Scaling & PCIe Transfer Crossover Analysis

| Volume Size | Voxels | Threshold | Seq CPU (ms) | OpenMP Dynamic (ms) | CUDA Total (ms) | CUDA Kernel (ms) | Total Speedup | Kernel Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `64³` | 262,144 | 100 | 0.3276 | 0.0890 | 0.8501 | 0.0614 | 0.39× | 5.34× |
| `64³` | 262,144 | 135 | 0.3428 | 0.0892 | 0.8076 | 0.0646 | 0.42× | 5.31× |
| `64³` | 262,144 | 180 | 0.3164 | 0.0853 | 0.7852 | 0.0618 | 0.40× | 5.12× |
| `96³` | 884,736 | 135 | 1.1069 | 0.2175 | 1.2366 | 0.0928 | 0.90× | 11.92× |
| `128³` | 2,097,152 | 135 | 3.2171 | 1.1771 | 1.9691 | 0.0995 | 1.63× | 32.34× |
| `192³` | 7,077,888 | 135 | 10.9816 | 4.0185 | 4.1537 | 0.4754 | **2.64×** | **23.10×** |

### 5.5 Key Analytical Findings

1. **Memory-Bound vs. Compute-Bound Behavior:** Simple thresholding performs only one comparison per byte. At `64³` (256 KB), PCIe transfer + allocation overhead (~0.75 ms) exceeds the entire CPU execution time (0.34 ms), giving a total speedup < 1× even though the GPU kernel runs in 0.065 ms (5.3× faster). Above `128³` (2.1M voxels), GPU compute bandwidth overtakes transfer overhead (1.63× at `128³`, 2.64× at `192³`).
2. **Value of Persistent VRAM (`CudaVolumeSession`):** Keeping the active volume resident in GPU memory eliminates repeated `cudaMalloc` and H2D uploads during interactive threshold exploration, bringing interactive latency down near kernel + D2H times (~0.6 ms at `96³`).
3. **High Arithmetic Intensity & Parallel Reductions Excel on GPU:** 3×3 Gaussian filtering (9 neighbor reads + weighted multiply-add per voxel) achieves **9.28× end-to-end / 69.53× kernel** speedup, and shared-memory parallel statistics reduction achieves **8.18× end-to-end / 100.42× kernel** speedup (requiring only a 72-byte D2H result transfer!).
4. **OpenMP Scheduling Comparison:** On the hybrid Intel Core i5 (P-cores + E-cores), OpenMP **Dynamic** scheduling consistently matched or outperformed **Static** scheduling on memory-intensive loops (e.g., 12.12 ms vs. 15.38 ms on `192³` Gaussian filtering, a 21% improvement) because dynamic chunk assignment balances work across asymmetric core speeds and OS background activity.
5. **Threshold Invariance:** Execution times at thresholds `100`, `135`, and `180` remained virtually identical because thresholding executes branchless predicated writes with uniform memory access patterns regardless of output sparsity.

---

## 6. Testing, Verification & Visual Results

### 6.1 Automated C++ Verification Suite (`SkullView3D_Tests.exe`)

All **28 automated tests passed** on the target RTX 2050 system:

- Natural numerical filename sorting (`slice_2.png < slice_10.png`, `ct_001.bmp < ct_002.bmp`, `slice_100.png > slice_20.png`) — **PASS**
- Synthetic skull phantom generation & image quality validation — **PASS**
- Windows GDI+ `LockBits` + CUDA grayscale CT folder export/reload round-trip & progress callback — **PASS**
- NIfTI-1 (`.nii`) export/reload round-trip preserving physical spacing (`0.45 × 0.45 × 1.25 mm`) & calibrated HU — **PASS**
- CUDA RTX 2050 (`CC 8.6`) detection & initialization — **PASS**
- Byte-for-byte CPU vs. OpenMP (Static & Dynamic) vs. CUDA equivalence for:
  - BGRA-to-Grayscale — **PASS**
  - 3×3 Gaussian Filter — **PASS**
  - Min-Max Normalization — **PASS**
  - Intensity Thresholding — **PASS**
  - 4-Class Voxel Classification — **PASS**
  - Shared-Memory Volume Statistics Reduction — **PASS**
- Persistent `CudaVolumeSession` resident preprocess + segmentation parity — **PASS**
- Marching Tetrahedra deduplicated indexed mesh (`118,092` triangles, `59,030` unique vertices at `64³`) & empty segmentation safety — **PASS**
- 5-operation benchmark runner & CSV export — **PASS**

### 6.2 Live Application Visual Results (Captured at 1440 × 860)

#### Figure 1 — Main Dashboard (2D Slice Preview, 3D Skull Viewer, Hardware Status & Live Benchmark Bar Chart)
![Main Dashboard](../screenshots/01_dashboard.png)

#### Figure 2 — Dedicated 3D Reconstruction & OpenGL 3.3 Smooth Blinn-Phong Viewer
![3D Reconstruction](../screenshots/02_3d_reconstruction.png)

#### Figure 3 — Dedicated 2D CT Slice Viewer with Bone Overlay & Intensity Histogram
![2D CT Slice Viewer](../screenshots/03_slice_viewer.png)

#### Figure 4 — PAGP Performance Benchmarking Dashboard (Live CPU / OpenMP / CUDA Charts & Exactness Table)
![Performance Benchmark Dashboard](../screenshots/04_performance_benchmark.png)

### 6.3 Key Engineering Issues Debugged & Resolved

1. **Windows `<windows.h>` Macro Conflict (`C2589`):** Windows headers define global `min`/`max` macros that break `std::min`/`std::max` and redefine `APIENTRY` if included after GLFW. Resolved by defining `NOMINMAX` globally in `CMakeLists.txt` and ordering `<windows.h>` before `<GLFW/glfw3.h>`.
2. **CUDA 12.4 + Visual Studio 2022 v17.14 (`MSVC 19.44`) Host Check:** CUDA 12.4 checks `_MSC_VER < 1940` by default; passing `-DCMAKE_CUDA_FLAGS=-allow-unsupported-compiler` enabled clean compilation with MSVC 19.44 and zero warnings under `/W4`.
3. **GDI+ Shutdown Ordering Crash (`0xC0000005`):** During PNG screenshot saving, calling `Gdiplus::GdiplusShutdown(token)` before the local `Gdiplus::Bitmap` destructor ran caused an access violation on return. Scoped `Gdiplus::Bitmap` inside an inner block prior to `GdiplusShutdown`, resolving the crash completely.
4. **ImGui Fill-Width Sentinel Sizing:** Passing `ImVec2(0, viewH)` to `render2DSliceCanvas` yielded a negative fit scale on the first layout pass. Resolved by querying `ImGui::GetContentRegionAvail()` whenever `avail.x <= 1.0f` or `avail.y <= 1.0f`.

---

## 7. Two-Student Work Distribution

| Team Member | Primary Modules & Deliverables |
|---|---|
| **Student 1 (PAGP & Data Pipeline)** | `volume`, `image_loader` (GDI+ `LockBits`, natural sort, NIfTI-1 reader), `preprocessing`, `segmentation`, `cuda_processor.cu` (all 6 CUDA kernels + `CudaVolumeSession`), `openmp_processor` (Static/Dynamic scheduling), `benchmark`, `tests/test_suite.cpp`, CSV benchmark analysis |
| **Student 2 (CGVR & Desktop GUI)** | `reconstruction` (indexed Marching Tetrahedra, edge deduplication, smooth outward normals), `gl_loader`, `renderer` (OpenGL 3.3 FBO, Blinn-Phong GLSL shaders, solid/wireframe, PNG screenshots), `gui` (8-tab Dear ImGui workstation, camera orbit/pan/zoom, 2D slice viewer & histogram), UI screenshots & user documentation |

Both team members participated in system architecture design, CMake integration, cross-module testing, and final acceptance verification.

---

## 8. Ethical Considerations, Medical Safety & Limitations

- **Non-Clinical Educational Scope:** Simple intensity thresholding (`0–255`) is not a clinically validated bone segmentation algorithm and can misclassify calcifications, metal dental artifacts, contrast agents, or thin orbital bone walls.
- **Data Privacy:** No real patient data or Protected Health Information (PHI) is stored in the repository; `.gitignore` explicitly excludes `data/private/`, `data/real_ct/`, `.dcm`, `.nii`, and `.raw` files.
- **8-Bit Export Limitations:** Ordinary PNG/JPG/BMP/TIFF slices represent display intensities and do not preserve DICOM Hounsfield Units, window/level, or patient orientation. Only the NIfTI-1 (`.nii`) reader preserves physical spacing and calibrated HU scaling.
- **Current Technical Limitations:** Compressed `.nii.gz` files must be decompressed before loading; raw DICOM `.dcm` directories require prior conversion (e.g., via `dcm2niix`); and Marching Tetrahedra executes on the CPU (interactive performance on very large scans uses `Voxel Step = 2`).

---

## 9. Conclusion & Future Enhancements

SkullView 3D successfully demonstrates an end-to-end, reproducible Windows 11 desktop system bridging **PAGP** and **CGVR**. Every acceptance criterion was verified on real hardware: CT image-stack and NIfTI-1 loading, interactive 2D slice browsing, preprocessing and quality checks, 6 real CUDA C++ kernels on the RTX 2050 achieving up to **100.42× kernel speedup** and **9.28× end-to-end speedup**, multi-threaded OpenMP static/dynamic comparisons, byte-for-byte CPU/GPU verification (`28/28 PASS`), deduplicated Marching Tetrahedra 3D reconstruction, and smooth OpenGL 3.3 interactive rendering inside a professional Dear ImGui interface.

### Recommended Future Enhancements

1. **GPU Marching Cubes / Tetrahedra** using CUDA prefix-sum stream compaction (Thrust/CUB) to accelerate 3D mesh extraction alongside voxel processing.
2. **Direct DICOM Series Reader** (DCMTK / GDCM) with full `ImagePositionPatient`, `PixelSpacing`, and Hounsfield Unit rescaling.
3. **GPU Connected-Component Filtering & Morphological Cleanup** to automatically strip CT scanner table geometry and isolated noise fragments.
4. **Direct Volume Rendering (DVR)** via GLSL/CUDA ray-casting with customizable bone/soft-tissue transfer functions.
5. **STL / OBJ Mesh Export** for 3D printing and external CAD inspection.

---

## 10. References

1. NVIDIA Corporation, *CUDA C++ Programming Guide (Toolkit 12.4)*, 2024.
2. OpenMP Architecture Review Board, *OpenMP Application Programming Interface*, Microsoft MSVC OpenMP Documentation.
3. Lorensen, W. E., & Cline, H. E., "Marching Cubes: A High Resolution 3D Surface Construction Algorithm," *ACM SIGGRAPH Computer Graphics*, 21(4), 163–169, 1987.
4. Doi, A., & Koide, A., "An Efficient Method of Triangulating Equi-Valued Surfaces by Using Tetrahedral Cells," *IEICE Transactions on Information and Systems*, E74-D(1), 214–224, 1991.
5. Khronos Group, *OpenGL 3.3 Core Profile Specification & OpenGL Shading Language (GLSL 330)*.
6. Cornut, O., *Dear ImGui (v1.91.5)* — Bloat-free Graphical User Interface for C++, GitHub.
7. National Institute of Mental Health (NIMH), *NIfTI-1 Data Format Specification (348-byte Header)*.
