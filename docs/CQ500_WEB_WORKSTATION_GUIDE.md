# SkullView 3D — CQ500 DICOM CT & Web Workstation Guide (Windows 11)

This guide covers building, running, and testing the **CQ500 Head CT DICOM + FastAPI + React/Three.js + Native C++17 / CUDA 12.4 / OpenMP** workstation integrated alongside the existing OpenGL desktop application.

---

## 1. Architecture Overview

| Layer | Technology | Responsibility |
|---|---|---|
| **Frontend (`frontend/`)** | React 18, Vite, Tailwind CSS, Three.js (WebGL PBR), Chart.js | 8-page medical imaging dashboard, DICOM folder picker & browser upload, patient/series selector, axial CT slice viewer (Window/Level, zoom/pan), HU segmentation controls, interactive 3D skull viewer, 5-mode benchmark charts, STL/OBJ/CSV/JSON exports |
| **Backend (`backend/`)** | Python 3.11+, FastAPI, Uvicorn, `pydicom`, OpenCV, NumPy | Recursive DICOM scanning (`.dcm` & extensionless CQ500 files), strict Patient/Study/Series isolation, `ImagePositionPatient` + `ImageOrientationPatient` anatomical slice ordering, `HU = PixelValue * RescaleSlope + RescaleIntercept`, anisotropic volume assembly & optional trilinear isotropic resampling, REST API (`/api/...`) |
| **Native GPU/CPU Engine (`build/SkullViewEngine.exe`)** | C++17, CUDA C++ 12.4 (`sm_86`), OpenMP (Static/Dynamic/Guided), Thrust | Real CUDA kernels (3D separable Gaussian, thresholding, normalization, 3D connected-component filtering, Sub-Voxel GPU Marching Cubes + Thrust `exclusive_scan`), volumetric AO, Taubin smoothing, mesh decimation, STL/OBJ/CSV export, automatic CPU fallback |
| **Desktop App (`build/SkullView3D.exe`)** | C++17, CUDA 12.4, OpenMP, OpenGL 3.3 Core, GLFW, Dear ImGui | Existing native desktop workstation preserved untouched |

---

## 2. Windows 11 Prerequisites & Build Instructions

### A. Native C++17 / CUDA 12.4 / OpenMP Build
Requires **Visual Studio 2022 Build Tools (Desktop C++)**, **CUDA Toolkit 12.4**, and **CMake 3.24+**.

```powershell
# From repository root (Developer PowerShell for VS 2022):
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release `
  -DCMAKE_CUDA_ARCHITECTURES=86 `
  -DCMAKE_CUDA_FLAGS="-allow-unsupported-compiler" `
  -DCMAKE_POLICY_DEFAULT_CMP0141=NEW `
  -DCMAKE_MSVC_DEBUG_INFORMATION_FORMAT=Embedded

cmake --build build
```

Verify the native GPU engine and C++ test suite:
```powershell
.\build\SkullViewEngine.exe --info
.\build\SkullView3D_Tests.exe
```

### B. Python FastAPI Backend Setup
```powershell
python -m venv backend\.venv
.\backend\.venv\Scripts\pip.exe install -r backend\requirements.txt
```

Verify all 9 backend endpoints + CUDA/OpenMP engine end-to-end:
```powershell
.\backend\.venv\Scripts\python.exe backend\test_direct.py
```

### C. React + Tailwind + Three.js + Chart.js Frontend Setup
```powershell
npm --prefix frontend install
npm --prefix frontend run build
```

---

## 3. Launching the Web Workstation

Run the included launcher script or start backend and frontend in two terminals:

**Terminal 1 — FastAPI Backend (`http://127.0.0.1:8000`):**
```powershell
.\backend\.venv\Scripts\python.exe -m uvicorn main:app --app-dir backend --host 127.0.0.1 --port 8000
```

**Terminal 2 — React + Three.js Frontend (`http://127.0.0.1:5173`):**
```powershell
npm --prefix frontend run dev
```

Or simply run:
```powershell
.\start_web_workstation.ps1
```

Then open **http://127.0.0.1:5173** in your browser.

---

## 4. Testing Workflow (Sample Dataset & Real CQ500 Head CT)

### Quick Sample DICOM Test (No Download Needed)
1. Open **1. Dashboard** or **2. DICOM Upload** and click **Load Sample DICOM Dataset**.
2. In **3. Patient & Series**, observe the 2 isolated series (`CT Thin Bone Axial` with extensionless DICOM files sorted by `ImagePositionPatient`, and `CT Thick Brain 5mm`). Select the thin bone series and inspect the First / Middle / Last axial previews.
3. Click **Build 3D HU Volume** (optionally toggle **Isotropic Resampling (Trilinear)**).
4. Open **4. CT Slice Viewer** to scroll slices, adjust Window/Level (`Bone 400/1800` vs `Brain 40/80`), zoom/pan, and verify DICOM metadata.
5. Open **5. Segmentation** or **6. 3D Skull Recon**, choose `CUDA GPU` (or `OpenMP Guided` / `Dynamic` / `Static` / `Sequential CPU`), set `Min Bone HU = 300`, and click **Reconstruct 3D Skull** to inspect the smooth PBR skull in Three.js.
6. Open **7. Performance Benchmark** and click **Run 5-Mode Benchmark** to measure real timings, speedups, OpenMP parallel efficiency, and CUDA kernel vs transfer overhead on your RTX 2050.
7. Open **8. Export Results** to download **STL**, **OBJ**, **CSV**, and **JSON**.

### Using Genuine CQ500 Head CT Scans (8 GB RAM / 4 GB VRAM Safe)
1. Extract your CQ500 patient folder (e.g. `C:\Datasets\CQ500-CT-0\`).
2. In **2. DICOM Upload**, use **Option A · Direct Local CQ500 Folder Path** (click **Browse...** or paste the folder path) — this scans directly on disk without duplicating gigabytes in browser memory.
3. In **3. Patient & Series**, pick **one** thin-slice axial bone series (typically named `CT Thin Plain`, `CT 0.625mm`, or `CT Bone` with 150–350 slices). Avoid scout/localizer series.
4. Keep **Max XY Resolution = 256 px** (recommended for 8 GB RAM / 4 GB RTX 2050 VRAM; preserves exact physical mm dimensions) and click **Build 3D HU Volume**.
5. Set **Min Bone HU = 300–400 HU** (cortical cranial bone), **Gaussian $\sigma = 0.75–0.90$**, **3D Connected-Component Filtering = On**, and reconstruct on **CUDA GPU**.

> **Academic Disclaimer:** SkullView 3D is an educational GPU-computing and medical-visualization research prototype. Reconstructed meshes and intensity thresholds are not clinically validated and must not be used for medical diagnosis or treatment planning.
