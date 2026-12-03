# SkullView 3D — Dataset Preparation Guide

> **Privacy & Medical Safety Notice:** Only use **anonymized public research datasets** (never private patient scans containing Protected Health Information). SkullView 3D is an academic visualization prototype, not a clinical diagnostic tool.

## Option 1: Bundled Synthetic Sample CT Stack (Ready Immediately)

A small synthetic 64-slice skull phantom stack is included at `data/sample_ct_slices/` (`slice_0001.bmp` .. `slice_0064.bmp`).

- Load in GUI: **Load CT Dataset** → **Load Bundled Sample Stack**
- Or via command line:
  ```powershell
  .\build\SkullView3D.exe --folder .\data\sample_ct_slices 135
  ```

## Option 2: Real Anonymized CT Image Stack (PNG / JPG / BMP / TIFF)

1. Obtain an anonymized public head CT series (for example, from The Cancer Imaging Archive (TCIA), CQ500, or NIH Open-i anonymized educational sets).
2. Export the axial slices as grayscale PNG, JPG, BMP, or TIFF images into a single folder (e.g., `data/real_ct/head_01/` — ignored by `.gitignore` so large scans are never pushed to GitHub).
3. Name slices with sequential numbers (`slice_0001.png`, `slice_0002.png`, ... or `slice_1.png`, `slice_2.png`, `slice_10.png`). SkullView 3D uses **natural numerical sorting**, so `slice_2.png` is ordered before `slice_10.png`.
4. Ensure all images in the folder have **identical width and height** and at least **2 slices**.
5. For an 8 GB RAM system, keep slice stacks under `512 × 512 × 400` (~100 MB).

**Important calibration note:** Ordinary 8-bit PNG/JPG/BMP/TIFF exports store display grayscale intensities (`0–255`) and **do not preserve** original DICOM Hounsfield Units (HU), window/level metadata, patient orientation, or physical voxel spacing.

## Option 3: Direct NIfTI-1 Medical Volume (`.nii`)

To preserve real **physical voxel spacing (`pixdim[1..3]` in mm)** and **calibrated Hounsfield Unit scaling (`scl_slope`, `scl_inter`)**:

1. Convert an anonymized DICOM CT series to uncompressed NIfTI-1 (`.nii`) using a research converter such as `dcm2niix` (`dcm2niix -z n <dicom_dir>`).
2. Load the `.nii` file in **Load CT Dataset → NIfTI-1 Medical Volume** (adjusting HU Window Center / Width, default `400 / 1800` for bone) or via CLI:
   ```powershell
   .\build\SkullView3D.exe --nifti .\data\real_ct\head.nii 135
   ```
3. Supported NIfTI-1 datatypes: `uint8`, `int16`, `uint16`, and `float32` (uncompressed `.nii`; decompress `.nii.gz` first).

## Option 4: 8-bit Unsigned RAW Volume (`.raw`)

If you have a flat Z-major 8-bit unsigned RAW binary volume of known dimensions `W × H × D`:

```powershell
.\build\SkullView3D.exe .\path\to\skull.raw 256 256 128 135
```
