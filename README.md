# SkullView 3D — Professional Edition

**GPU-Accelerated 3D Skull Reconstruction and Medical CT Visualization Workstation Using CUDA 12.4, OpenMP and OpenGL 3.3**

An academic Windows 11 desktop medical-imaging workstation developed in **C++17, CUDA C++ 12.4 (`sm_86`), Thrust, OpenMP, OpenGL 3.3 Core, GLSL, GLFW 3.4, and Dear ImGui v1.91.5** for a two-student **RVCE PAGP + CGVR** project. Engineered to run smoothly on an **NVIDIA GeForce RTX 2050 (4 GB VRAM)**, **Intel Core i5 (12 threads)**, and **8 GB RAM**.

> **Medical Safety Disclaimer:** SkullView 3D is an educational and academic visualization prototype, **not a medical device**. It is not clinically validated and must never be used for clinical diagnosis, surgical planning, or patient treatment. Measurements and segmentations are for visualization and academic study only. Use only anonymized public research datasets or synthetic phantoms.

---

## Live Workstation Screenshots (`1540 × 900`, NVIDIA RTX 2050)

| Main Workstation Dashboard | Synchronized Multi-Planar Reconstruction (MPR) |
|---|---|
| ![Dashboard](screenshots/01_dashboard.png) | ![MPR](screenshots/02_mpr_views.png) |

| GPU Marching Cubes 3D Surface (CUDA + Thrust Prefix-Sum) | GLSL 3D Ray-Casting Volume Renderer (`1.24 ms/frame`) |
|---|---|
| ![GPU Marching Cubes](screenshots/03_gpu_marching_cubes_3d.png) | ![Volume Ray-Casting](screenshots/04_volume_raycasting.png) |

| Measurement & Annotation Tools | 10-Operation GPU & OpenMP Benchmarking Dashboard |
|---|---|
| ![Measurements](screenshots/05_measurements_annotations.png) | ![Benchmarking](screenshots/06_gpu_benchmarking.png) |

---

## Workstation Modules (12 Navigation Sections)

1. **Dashboard** — Multi-dataset toolbar, live GPU VRAM meter (`cudaMemGetInfo`), Undo/Redo, Axial CT preview with crosshair/annotations, switchable 3D Surface / GPU Volume Ray-Cast viewport, right-side properties panel, and live performance chart.
2. **Dataset Manager** — Multi-dataset workspace (up to 5 active volumes), **Direct DICOM Part-10 (`.dcm`) Series Loader** (preserving calibrated Hounsfield Units, `PixelSpacing`, `SliceThickness`, `ImagePositionPatient`, and `ImageOrientationPatient`), **NIfTI-1 (`.nii`) Loader**, **PNG/JPG/BMP/TIFF Image-Stack Loader** (GDI+ `LockBits` + natural numerical sorting + GPU grayscale), **8-bit RAW Loader**, **Synthetic Skull Phantom**, and **1× / 2× / 4× Downsampling** for 8 GB RAM / 4 GB VRAM safety.
3. **CT Slice Viewer** — Axial navigation, scroll/zoom/pan, **Window/Level adjustment + presets**, **Original vs. Processed side-by-side comparison**, bone mask overlay, binary mask mode, and **256-bin GPU-computed histogram**.
4. **Multi-Planar Reconstruction (MPR)** — Synchronized **Axial (XY)**, **Coronal (XZ)**, **Sagittal (YZ)**, and **3D Reference** quad layout with interactive click-and-drag crosshairs preserving physical voxel spacing.
5. **Image Preprocessing** — 3×3 Median filtering, 3×3 Gaussian denoising (`1–3` passes), min-max intensity normalization, and image quality validation (dynamic range, blank slices, SNR) across CPU, OpenMP, and CUDA.
6. **Bone Segmentation** — Interactive thresholding (`0–255`), 4-class voxel intensity classification, **3D Isolated Noise Removal**, and **3D Connected-Component Filtering (CUDA Atomic Union-Find / OpenMP / CPU BFS)**.
7. **3D Reconstruction** — Switchable **2-Pass GPU Marching Cubes (CUDA `__constant__` 256-case Montani-Scateni-Scopigno table + Thrust `exclusive_scan` parallel prefix-sum)** and **CPU Marching Tetrahedra (Reference)**, **Taubin mesh smoothing**, **spatial vertex-clustering simplification**, **Solid / Wireframe / Solid+Wireframe / Transparent (X-Ray Fresnel)** shading, and **Binary STL / Wavefront OBJ export**.
8. **Volume Rendering** — Interactive **GLSL 3.3 3D Ray-Casting Volume Renderer** (`GL_TEXTURE_3D` + 1D RGBA transfer-function LUT) with 5 presets (*CT Bone*, *Soft Tissue + Bone*, *Skin + Skull*, *MIP*, *Custom*), transfer-function editor, opacity & sampling-step sliders, 3D gradient shading, and real-time frame-time/FPS monitor.
9. **Measurement Tools** — Interactive point-to-point distance (physical mm when spacing is present), 3-point angle (degrees), live 3D voxel/physical/HU cursor readout, anatomical region markers, and save/reload persistence.
10. **GPU Benchmarking** — Live multi-trial median benchmarks across **10 operations** comparing Sequential CPU, OpenMP Static, OpenMP Dynamic, CUDA Kernel-Only, and CUDA Total (with H2D+D2H transfers), showing **speedup**, **OpenMP parallel efficiency (%)**, **live VRAM usage**, **benchmark history**, background async scaling suite, exact `PASS/FAIL` parity, and CSV export.
11. **Export Center** — One-click export for **Binary STL**, **Wavefront OBJ**, **PNG Screenshot**, **CSV Benchmarks**, **Native PDF 1.4 Processing Report**, and **Project Session Save/Load (`.svproj`)**.
12. **Settings & About** — Compute backend configuration, **Undo/Redo processing history**, timestamped **Activity Log**, two-student RVCE work distribution, and medical safety notice.

---

## Measured Benchmarks (NVIDIA RTX 2050 + Intel Core i5, 12 Threads)

All results below are **actual measured 5-trial medians** (3 trials for CCL & 3D Reconstruction) exported by `SkullView3D.exe --benchmark-csv benchmarks/benchmark_results.csv 5` ([benchmarks/benchmark_results.csv](benchmarks/benchmark_results.csv)). All **48 / 48 rows passed** exact CPU / OpenMP / CUDA verification.

| Operation (`128×128×128`, 2.10M voxels, th=135) | Seq CPU (ms) | OpenMP Static (ms) | OpenMP Dynamic (ms) | OMP Best Eff. | CUDA Total (ms) | CUDA Kernel (ms) | CUDA Total Spd | CUDA Kernel Spd | Match |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Thresholding** | 6.811 | 4.457 | 3.809 | 14.9% | 2.919 | 0.402 | 2.33× | **16.95×** | PASS |
| **Gaussian Filter 3×3** | 26.232 | 14.892 | 14.611 | 15.0% | 4.383 | 0.545 | **5.99×** | **48.13×** | PASS |
| **Median Filter 3×3** | 446.690 | 151.668 | 161.227 | 24.5% | 9.762 | 1.946 | **45.76×** | **229.54×** | PASS |
| **Normalization** | 16.122 | 6.469 | 6.423 | 20.9% | 5.223 | 0.185 | 3.09× | **87.18×** | PASS |
| **Voxel Classification** | 9.495 | 5.335 | 6.019 | 14.8% | 4.635 | 0.404 | 2.05× | **23.53×** | PASS |
| **256-Bin Histogram** | 3.709 | 3.014 | 3.014 | 10.3% | 3.370 | 0.379 | 1.10× | **9.78×** | PASS |
| **Isolated Noise Removal** | 13.012 | 6.833 | 7.094 | 15.9% | 5.954 | 0.395 | 2.19× | **32.93×** | PASS |
| **Connected Components 3D** | 36.729 | 41.650 | 41.650 | 7.3% | 6.741 | 0.610 | **5.45×** | **60.18×** | PASS |
| **Volume Stats Reduction** | 19.258 | 6.549 | 6.549 | 24.5% | 2.380 | 0.097 | **8.09×** | **197.96×** | PASS |
| **Surface Reconstruction 3D** | 474.081 | — | — | — | 124.053 | 8.102 | **3.82×** | **58.52×** | PASS |

*(At `192³` / 7.08M voxels: Median 3×3 runs in `1527.88 ms` CPU vs `63.83 ms` CUDA Total (**23.94×**) and Surface Reconstruction runs in `1310.73 ms` CPU Marching Tetrahedra vs `473.16 ms` GPU Marching Cubes Total (**2.77×**) / `206.22 ms` GPU Kernel.)*

---

## Build & Run (Windows 11 + Visual Studio 2022 + CUDA 12.4)

### Build with CMake + Ninja (from VS 2022 x64 Native Tools Command Prompt)

```powershell
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release `
  -DCMAKE_C_COMPILER=cl -DCMAKE_CXX_COMPILER=cl `
  -DCMAKE_CUDA_ARCHITECTURES=86 `
  -DCMAKE_CUDA_FLAGS=-allow-unsupported-compiler `
  -DCMAKE_POLICY_VERSION_MINIMUM=3.5
cmake --build build
```

### Automated Verification Suite (32 Tests)

```powershell
.\build\SkullView3D_Tests.exe
```

### Launch & CLI Modes

```powershell
.\build\SkullView3D.exe                                     # Interactive Workstation GUI
.\build\SkullView3D.exe --folder .\data\sample_ct_slices 135 # Load CT Image Stack
.\build\SkullView3D.exe --dicom .\data\real_ct\dicom_series  # Load DICOM Part-10 Series
.\build\SkullView3D.exe --nifti .\data\real_ct\head.nii      # Load NIfTI-1 Medical Volume
.\build\SkullView3D.exe --benchmark-csv benchmarks/benchmark_results.csv 5
.\build\SkullView3D.exe --export-demo-artifacts exports
```

---

## Documentation Links

- [Full Academic Project Report](docs/project_report.md)
- [System Architecture & Memory Budget](docs/architecture.md)
- [PAGP + CGVR Methodology & Algorithms](docs/methodology.md)
- [Dataset Preparation Guide (DICOM / NIfTI / Image Stacks)](docs/dataset_guide.md)
- [Measured RTX 2050 Benchmark CSV (48 Rows)](benchmarks/benchmark_results.csv)
- [Generated Sample Exports (`exports/skull_phantom.stl`, `.obj`, `skullview_report.pdf`)](exports/skullview_report.pdf)
