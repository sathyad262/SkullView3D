# SkullView 3D Professional Edition — System Architecture

## Workstation Pipeline Diagram

```mermaid
flowchart LR
    subgraph Ingest["Dataset Manager & Loaders"]
        I1["DICOM Part-10 Series (.dcm)<br/>HU + Spacing + Orientation"]
        I2["NIfTI-1 (.nii)<br/>HU + Spacing"]
        I3["CT Image Folder (PNG/JPG/BMP/TIFF)<br/>GDI+ LockBits + Natural Sort"]
        I4["RAW / Synthetic Phantom<br/>1x/2x/4x Downsampling"]
    end

    subgraph Parallel["PAGP Parallel Compute (CUDA 12.4 sm_86 & OpenMP)"]
        P1["CUDA Preprocessing & Analysis<br/>BGRA->Gray, Gaussian, Median, Norm<br/>256-Bin Shared-Mem Histogram<br/>Stats Reduction"]
        P2["CUDA Segmentation & CCL<br/>Chunked Threshold, 4-Class,<br/>3D Isolated Noise, GPU Union-Find CCL"]
        P3["Persistent CudaVolumeSession<br/>Resident VRAM Buffers + cudaMemGetInfo"]
        P4["OpenMP Static/Dynamic & CPU Ref<br/>Exact Byte-for-Byte Verification"]
        P1 --- P3
        P2 --- P3
    end

    subgraph Recon["3D Surface & Volume Engines (CGVR)"]
        R1["GPU Marching Cubes<br/>Constant 256-Case Table +<br/>Thrust exclusive_scan Prefix-Sum"]
        R2["CPU Marching Tetrahedra (Ref)<br/>Taubin Smoothing + Simplification"]
        R3["GLSL 3.3 3D Ray-Casting<br/>GL_TEXTURE_3D + 1D Transfer LUT"]
    end

    subgraph UI["12-Section Dear ImGui Workstation"]
        U1["OpenGL 3.3 FBO 3D Viewer<br/>Solid / Wire / Hybrid / Transparent"]
        U2["Synchronized MPR & Slice Viewer<br/>Axial / Coronal / Sagittal + W/L"]
        U3["Measurements, Undo/Redo, Activity Log<br/>STL / OBJ / PDF / CSV / .svproj Export"]
    end

    I1 --> P1
    I2 --> P1
    I3 --> P1
    I4 --> P1
    P1 --> P2
    P2 --> R1
    P2 --> R2
    P1 --> R3
    P4 -.-> P2
    R1 --> U1
    R2 --> U1
    R3 --> U1
    P2 --> U2
    U1 --> U3
    U2 --> U3
```

## Memory & VRAM Safety Design (8 GB RAM / 4 GB VRAM)

- **System RAM Guard:** Rejects 8-bit stacks above 512 MB and medical float HU volumes above 128M voxels; offers 2× (`1/8` RAM) and 4× (`1/64` RAM) block-averaged downsampling at load time; caps workspace to 5 concurrent datasets.
- **GPU VRAM Guard (`RTX 2050 4096 MB`):** `CudaVolumeSession` caps resident 4-buffer workspace at 1.2 GB, `thresholdCUDA` processes oversized volumes in 64 MB chunks, `reconstructMarchingCubesCUDA` enforces a 512 MB triangle buffer guard, and live `cudaMemGetInfo` telemetry is displayed in the top toolbar and benchmark dashboard.
