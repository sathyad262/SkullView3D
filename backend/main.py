from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel, Field

from dicom_service import (
    BuiltVolume,
    SeriesRecord,
    build_volume_from_series,
    create_sample_cq500_dicom_dataset,
    read_slice_hu,
    render_slice_png,
    scan_dicom_folder,
)
from engine_bridge import (
    query_hardware_info,
    run_native_benchmark,
    run_native_reconstruction,
    run_native_segmentation,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
WORK_DIR = REPO_ROOT / "backend" / "workspace_cache"
RESULTS_DIR = WORK_DIR / "results"
UPLOADS_DIR = WORK_DIR / "uploads"
SAMPLE_DICOM_DIR = REPO_ROOT / "data" / "sample_cq500_dicom"

WORK_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(
    title="SkullView 3D — CQ500 DICOM & CUDA/OpenMP Backend API",
    version="2.0.0",
    description="Medical CT DICOM scanning, HU volume construction, native C++/CUDA/OpenMP skull reconstruction & 5-mode benchmarking.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class SessionState:
    def __init__(self) -> None:
        self.last_scan: Optional[Dict[str, Any]] = None
        self.series_map: Dict[str, SeriesRecord] = {}
        self.selected_series: Optional[SeriesRecord] = None
        self.built_volume: Optional[BuiltVolume] = None
        self.last_mask: Optional[np.ndarray] = None  # [D, H, W] uint8
        self.last_seg_result: Optional[Dict[str, Any]] = None
        self.results: Dict[str, Dict[str, Any]] = {}
        self.progress: Dict[str, Any] = {
            "busy": False,
            "stage": "Idle",
            "percent": 0,
            "message": "Ready to scan a CQ500 DICOM folder.",
        }

    def set_progress(self, busy: bool, stage: str, percent: int, message: str) -> None:
        self.progress = {
            "busy": busy,
            "stage": stage,
            "percent": int(percent),
            "message": message,
        }


STATE = SessionState()


# --- Pydantic Request Schemas ---


class DicomScanRequest(BaseModel):
    folder_path: Optional[str] = None
    use_sample: bool = False


class SelectSeriesRequest(BaseModel):
    series_uid: str


class VolumeBuildRequest(BaseModel):
    resample_isotropic: bool = False
    max_xy_dim: int = Field(default=256, ge=64, le=512)


class SegmentationRequest(BaseModel):
    mode: str = Field(default="cuda", pattern="^(cpu|omp_static|omp_dynamic|omp_guided|cuda)$")
    hu_min: float = Field(default=300.0, ge=-500.0, le=2000.0)
    hu_max: float = Field(default=3000.0, ge=0.0, le=4000.0)
    gauss_sigma: float = Field(default=0.85, ge=0.0, le=2.5)
    normalize: bool = False
    enable_ccl: bool = True
    min_component_voxels: int = Field(default=250, ge=1, le=20000)


class ReconstructionRequest(BaseModel):
    mode: str = Field(default="cuda", pattern="^(cpu|omp_static|omp_dynamic|omp_guided|cuda)$")
    recon_algo: str = Field(default="auto", pattern="^(auto|gpu_mc|cpu_mt)$")
    sub_voxel: bool = True
    hu_min: float = Field(default=300.0, ge=-500.0, le=2000.0)
    hu_max: float = Field(default=3000.0, ge=0.0, le=4000.0)
    gauss_sigma: float = Field(default=0.85, ge=0.0, le=2.5)
    normalize: bool = False
    enable_ccl: bool = True
    min_component_voxels: int = Field(default=250, ge=1, le=20000)
    voxel_step: int = Field(default=1, ge=1, le=3)
    smooth_iters: int = Field(default=2, ge=0, le=8)
    decimate_grid: int = Field(default=0, ge=0, le=160)


class BenchmarkRequest(BaseModel):
    hu_min: float = Field(default=300.0, ge=-500.0, le=2000.0)
    gauss_sigma: float = Field(default=0.85, ge=0.0, le=2.5)
    trials: int = Field(default=3, ge=1, le=10)


# --- Endpoints ---


@app.get("/api/system/info")
def get_system_info() -> Dict[str, Any]:
    try:
        hw = query_hardware_info()
    except Exception as exc:
        hw = {
            "gpu_available": False,
            "gpu_name": f"Engine Error: {exc}",
            "compute_capability": "N/A",
            "vram_used_mb": 0.0,
            "vram_free_mb": 0.0,
            "vram_total_mb": 0.0,
            "omp_enabled": False,
            "omp_max_threads": os.cpu_count() or 4,
        }
    return {
        "hardware": hw,
        "progress": STATE.progress,
        "has_scan": STATE.last_scan is not None,
        "selected_series_uid": STATE.selected_series.series_uid if STATE.selected_series else None,
        "has_volume": STATE.built_volume is not None,
        "result_ids": list(STATE.results.keys()),
    }


@app.post("/api/dicom/browse-folder")
def browse_local_folder() -> Dict[str, Any]:
    """Opens a native Windows folder dialog so users can pick a multi-GB CQ500 folder directly."""
    try:
        ps_cmd = (
            "Add-Type -AssemblyName System.Windows.Forms; "
            "$dlg = New-Object System.Windows.Forms.FolderBrowserDialog; "
            "$dlg.Description = 'Select CQ500 or Head CT DICOM Folder'; "
            "$dlg.ShowNewFolderButton = $false; "
            "if ($dlg.ShowDialog() -eq 'OK') { Write-Output $dlg.SelectedPath }"
        )
        res = subprocess.run(
            ["powershell", "-NoProfile", "-STA", "-Command", ps_cmd],
            capture_output=True,
            text=True,
            timeout=120,
        )
        chosen = (res.stdout or "").strip()
        return {"ok": True, "folder_path": chosen}
    except Exception as exc:
        return {"ok": False, "folder_path": "", "error": str(exc)}


@app.post("/api/dicom/scan")
def api_dicom_scan(req: DicomScanRequest) -> Dict[str, Any]:
    STATE.set_progress(True, "Scanning DICOM", 15, "Recursively scanning DICOM folder...")
    try:
        if req.use_sample:
            folder = create_sample_cq500_dicom_dataset(str(SAMPLE_DICOM_DIR), size=96)
        else:
            if not req.folder_path or not req.folder_path.strip():
                raise HTTPException(status_code=400, detail="Provide 'folder_path' or set 'use_sample': true.")
            folder = req.folder_path.strip().strip('"')

        scan_data = scan_dicom_folder(folder)
        STATE.series_map = scan_data.pop("_series_map")
        STATE.last_scan = scan_data
        STATE.selected_series = None
        STATE.built_volume = None
        STATE.last_mask = None
        STATE.set_progress(False, "Scan Complete", 100, f"Found {scan_data['series_count']} series across {scan_data['patient_count']} patient(s).")
        return scan_data
    except FileNotFoundError as exc:
        STATE.set_progress(False, "Error", 0, str(exc))
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        STATE.set_progress(False, "Error", 0, str(exc))
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except HTTPException:
        STATE.set_progress(False, "Error", 0, "Invalid request.")
        raise
    except Exception as exc:
        STATE.set_progress(False, "Error", 0, str(exc))
        raise HTTPException(status_code=500, detail=f"DICOM scan failed: {exc}") from exc


@app.post("/api/dicom/upload-folder")
async def api_dicom_upload_folder(files: List[UploadFile] = File(...)) -> Dict[str, Any]:
    """Accepts a browser folder upload (webkitdirectory), preserves subfolder layout in temp cache, and scans it."""
    if not files:
        raise HTTPException(status_code=400, detail="No files uploaded.")

    batch_id = uuid.uuid4().hex[:10]
    dest_root = UPLOADS_DIR / batch_id
    dest_root.mkdir(parents=True, exist_ok=True)
    STATE.set_progress(True, "Uploading Folder", 10, f"Saving {len(files)} uploaded files...")

    saved = 0
    try:
        for uf in files:
            rel = (uf.filename or f"slice_{saved}").replace("\\", "/").lstrip("/")
            parts = [p for p in rel.split("/") if p and p not in (".", "..")]
            out_path = dest_root.joinpath(*parts) if parts else dest_root / f"file_{saved}"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with out_path.open("wb") as f:
                shutil.copyfileobj(uf.file, f)
            saved += 1

        scan_data = scan_dicom_folder(str(dest_root))
        STATE.series_map = scan_data.pop("_series_map")
        STATE.last_scan = scan_data
        STATE.selected_series = None
        STATE.built_volume = None
        STATE.last_mask = None
        STATE.set_progress(False, "Scan Complete", 100, f"Uploaded {saved} files; found {scan_data['series_count']} series.")
        return scan_data
    except Exception as exc:
        STATE.set_progress(False, "Error", 0, str(exc))
        raise HTTPException(status_code=422, detail=f"Uploaded DICOM folder scan failed: {exc}") from exc


@app.post("/api/dicom/select-series")
def api_select_series(req: SelectSeriesRequest) -> Dict[str, Any]:
    ser = STATE.series_map.get(req.series_uid)
    if ser is None:
        raise HTTPException(status_code=404, detail=f"SeriesInstanceUID '{req.series_uid}' not found. Scan a folder first.")

    STATE.selected_series = ser
    STATE.built_volume = None
    STATE.last_mask = None
    STATE.last_seg_result = None
    summary = ser.to_summary_dict()
    STATE.set_progress(False, "Series Selected", 100, f"Selected '{ser.series_description}' ({len(ser.slices)} slices).")
    return {
        "ok": True,
        "series": summary,
        "validation": {
            "is_valid_ct": ser.is_valid_ct,
            "warnings": ser.warnings,
            "missing_slice_gaps": ser.missing_slice_gaps,
            "inconsistent_spacing": ser.inconsistent_spacing,
        },
    }


@app.get("/api/dicom/metadata")
def api_dicom_metadata() -> Dict[str, Any]:
    if STATE.selected_series is None:
        raise HTTPException(status_code=400, detail="No CT series selected. Call POST /api/dicom/select-series first.")

    ser = STATE.selected_series
    first_sl = ser.slices[0]
    mid_sl = ser.slices[len(ser.slices) // 2]
    last_sl = ser.slices[-1]
    return {
        "series": ser.to_summary_dict(),
        "volume": STATE.built_volume.to_dict() if STATE.built_volume else None,
        "slice_samples": {
            "first": {
                "index": 0,
                "instance_number": first_sl.instance_number,
                "ipp": first_sl.ipp,
                "sort_position": round(first_sl.sort_position, 3),
            },
            "middle": {
                "index": len(ser.slices) // 2,
                "instance_number": mid_sl.instance_number,
                "ipp": mid_sl.ipp,
                "sort_position": round(mid_sl.sort_position, 3),
            },
            "last": {
                "index": len(ser.slices) - 1,
                "instance_number": last_sl.instance_number,
                "ipp": last_sl.ipp,
                "sort_position": round(last_sl.sort_position, 3),
            },
        },
    }


@app.get("/api/dicom/slice/{index}")
def api_dicom_slice(
    index: int,
    wc: float = Query(default=400.0, ge=-1200.0, le=3000.0),
    ww: float = Query(default=1800.0, ge=1.0, le=5000.0),
    overlay: bool = Query(default=False),
    hu_min: Optional[float] = Query(default=None),
    hu_max: Optional[float] = Query(default=None),
    invert: bool = Query(default=False),
    use_mask: bool = Query(default=False),
    series_uid: Optional[str] = Query(default=None),
) -> Response:
    ser = STATE.series_map.get(series_uid) if series_uid else STATE.selected_series
    if ser is None:
        raise HTTPException(status_code=400, detail="No DICOM series selected.")
    if index < 0 or index >= len(ser.slices):
        raise HTTPException(status_code=404, detail=f"Slice index {index} out of range [0..{len(ser.slices) - 1}].")

    try:
        hu_slice = read_slice_hu(ser.slices[index])
        mask_slice = None
        if overlay and use_mask and STATE.last_mask is not None and STATE.built_volume is not None and series_uid is None:
            vz = min(STATE.last_mask.shape[0] - 1, int(round(index * (STATE.last_mask.shape[0] - 1) / max(1, len(ser.slices) - 1))))
            mask_slice = STATE.last_mask[vz]
            if mask_slice.shape != hu_slice.shape:
                import cv2
                mask_slice = cv2.resize(mask_slice, (hu_slice.shape[1], hu_slice.shape[0]), interpolation=cv2.INTER_NEAREST)

        png_bytes = render_slice_png(
            hu_slice,
            wc=wc,
            ww=ww,
            overlay_mask=mask_slice,
            hu_threshold=hu_min if (overlay and mask_slice is None) else None,
            hu_max=hu_max if (overlay and mask_slice is None) else None,
            invert=invert,
        )
        return Response(content=png_bytes, media_type="image/png", headers={"Cache-Control": "no-store"})
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to render slice {index}: {exc}") from exc


@app.get("/api/dicom/pixel")
def api_dicom_pixel(
    z: int = Query(..., ge=0),
    y: int = Query(..., ge=0),
    x: int = Query(..., ge=0),
    from_volume: bool = Query(default=False),
) -> Dict[str, Any]:
    """Inspects exact Hounsfield Unit, intensity, and physical mm coordinate at voxel (x, y, z)."""
    if from_volume and STATE.built_volume is not None:
        bv = STATE.built_volume
        d, h, w = bv.hu_volume.shape
        cx = max(0, min(w - 1, x))
        cy = max(0, min(h - 1, y))
        cz = max(0, min(d - 1, z))
        hu_val = float(bv.hu_volume[cz, cy, cx])
        u8_val = int(bv.voxels_u8[cz, cy, cx])
        return {
            "x": cx, "y": cy, "z": cz,
            "hu": round(hu_val, 1),
            "intensity_8bit": u8_val,
            "physical_mm": [
                round(cx * bv.spacing_x, 2),
                round(cy * bv.spacing_y, 2),
                round(cz * bv.spacing_z, 2),
            ],
        }
    if STATE.selected_series is None:
        raise HTTPException(status_code=400, detail="No DICOM series selected.")
    ser = STATE.selected_series
    cz = max(0, min(len(ser.slices) - 1, z))
    hu_slice = read_slice_hu(ser.slices[cz])
    h, w = hu_slice.shape
    cx = max(0, min(w - 1, x))
    cy = max(0, min(h - 1, y))
    hu_val = float(hu_slice[cy, cx])
    u8_val = int(np.clip(round((hu_val + 1000.0) * (255.0 / 3000.0)), 0, 255))
    return {
        "x": cx, "y": cy, "z": cz,
        "hu": round(hu_val, 1),
        "intensity_8bit": u8_val,
        "physical_mm": [
            round(cx * ser.pixel_spacing_x, 2),
            round(cy * ser.pixel_spacing_y, 2),
            round(cz * ser.slice_spacing, 2),
        ],
    }


@app.get("/api/mpr/{plane}/{index}")
def api_mpr_slice(
    plane: str,
    index: int,
    wc: float = Query(default=400.0, ge=-1200.0, le=3000.0),
    ww: float = Query(default=1800.0, ge=1.0, le=5000.0),
    overlay: bool = Query(default=False),
    hu_min: Optional[float] = Query(default=300.0),
    hu_max: Optional[float] = Query(default=3000.0),
    invert: bool = Query(default=False),
) -> Response:
    """Renders synchronized Axial (XY), Coronal (XZ), or Sagittal (YZ) MPR slice from the built 3D HU volume."""
    if STATE.built_volume is None:
        if STATE.selected_series is None:
            raise HTTPException(status_code=400, detail="No DICOM series selected for MPR.")
        vol_file = str(WORK_DIR / "active_volume.svvol")
        STATE.built_volume = build_volume_from_series(STATE.selected_series, vol_file, resample_isotropic=False, max_xy_dim=256)

    bv = STATE.built_volume
    d, h, w = bv.hu_volume.shape
    p_low = plane.lower()
    mask_slice = None

    if p_low == "axial":
        iz = max(0, min(d - 1, index))
        hu_2d = bv.hu_volume[iz, :, :]
        if overlay and STATE.last_mask is not None and STATE.last_mask.shape == bv.hu_volume.shape:
            mask_slice = STATE.last_mask[iz, :, :]
    elif p_low == "coronal":
        iy = max(0, min(h - 1, index))
        hu_2d = bv.hu_volume[::-1, iy, :]  # Superior at top, Inferior at bottom
        if overlay and STATE.last_mask is not None and STATE.last_mask.shape == bv.hu_volume.shape:
            mask_slice = STATE.last_mask[::-1, iy, :]
    elif p_low == "sagittal":
        ix = max(0, min(w - 1, index))
        hu_2d = bv.hu_volume[::-1, :, ix]  # Superior at top, Anterior/Posterior horizontally
        if overlay and STATE.last_mask is not None and STATE.last_mask.shape == bv.hu_volume.shape:
            mask_slice = STATE.last_mask[::-1, :, ix]
    else:
        raise HTTPException(status_code=400, detail="Plane must be axial, coronal, or sagittal.")

    png_bytes = render_slice_png(
        hu_2d,
        wc=wc,
        ww=ww,
        overlay_mask=mask_slice,
        hu_threshold=hu_min if (overlay and mask_slice is None) else None,
        hu_max=hu_max if (overlay and mask_slice is None) else None,
        invert=invert,
    )
    return Response(content=png_bytes, media_type="image/png", headers={"Cache-Control": "no-store"})


@app.post("/api/volume/build")
def api_volume_build(req: VolumeBuildRequest) -> Dict[str, Any]:
    if STATE.selected_series is None:
        raise HTTPException(status_code=400, detail="Select a DICOM CT series before building a 3D volume.")
    if not STATE.selected_series.is_valid_ct and len(STATE.selected_series.slices) < 3:
        raise HTTPException(status_code=422, detail="Selected series is invalid for 3D reconstruction.")

    STATE.set_progress(True, "Building 3D Volume", 30, "Reading DICOM slices, converting HU, and assembling 3D volume...")
    try:
        vol_file = str(WORK_DIR / "active_volume.svvol")
        built = build_volume_from_series(
            STATE.selected_series,
            vol_file,
            resample_isotropic=req.resample_isotropic,
            max_xy_dim=req.max_xy_dim,
        )
        STATE.built_volume = built
        STATE.last_mask = None
        STATE.set_progress(False, "Volume Ready", 100, f"Built {built.hu_volume.shape[2]}x{built.hu_volume.shape[1]}x{built.hu_volume.shape[0]} HU volume.")
        return {"ok": True, "volume": built.to_dict(), "histogram": built.compute_hu_histogram()}
    except Exception as exc:
        STATE.set_progress(False, "Error", 0, str(exc))
        raise HTTPException(status_code=500, detail=f"3D volume construction failed: {exc}") from exc


@app.get("/api/volume/histogram")
def api_volume_histogram() -> Dict[str, Any]:
    if STATE.built_volume is None:
        raise HTTPException(status_code=400, detail="No 3D volume built yet.")
    return STATE.built_volume.compute_hu_histogram()


@app.post("/api/segmentation/run")
def api_segmentation_run(req: SegmentationRequest) -> Dict[str, Any]:
    if STATE.built_volume is None:
        if STATE.selected_series is None:
            raise HTTPException(status_code=400, detail="Select a DICOM series and build the 3D volume first.")
        # Auto-build volume with default anisotropic spacing if user goes straight to segmentation
        vol_file = str(WORK_DIR / "active_volume.svvol")
        STATE.built_volume = build_volume_from_series(STATE.selected_series, vol_file, resample_isotropic=False, max_xy_dim=256)

    bv = STATE.built_volume
    th8 = bv.hu_to_u8_threshold(req.hu_min)
    th8_max = max(th8, bv.hu_to_u8_threshold(req.hu_max))
    mask_path = str(WORK_DIR / "active_mask.bin")
    STATE.set_progress(True, "Segmenting Bone", 45, f"Running {req.mode} preprocessing + HU [{req.hu_min:.0f}..{req.hu_max:.0f}] segmentation...")
    try:
        res = run_native_segmentation(
            bv.svvol_path,
            mask_path,
            mode=req.mode,
            th8=th8,
            gauss_sigma=req.gauss_sigma,
            normalize=req.normalize,
            enable_ccl=req.enable_ccl,
            min_comp_voxels=req.min_component_voxels,
            th8_max=th8_max,
        )
        raw_mask = np.fromfile(mask_path, dtype=np.uint8)
        d, h, w = bv.voxels_u8.shape
        if raw_mask.size == d * h * w:
            STATE.last_mask = raw_mask.reshape((d, h, w))
        res["hu_min"] = req.hu_min
        res["hu_max"] = req.hu_max
        res["working_threshold_8bit"] = th8
        vox_cm3 = (bv.spacing_x * bv.spacing_y * bv.spacing_z) / 1000.0
        res["bone_volume_cm3"] = round(float(res["bone_voxels"]) * vox_cm3, 2)
        STATE.last_seg_result = res
        STATE.set_progress(False, "Segmentation Done", 100, f"Bone segmented ({res['bone_percent']:.2f}%) in {res['total_ms']:.2f} ms.")
        return res
    except Exception as exc:
        STATE.set_progress(False, "Error", 0, str(exc))
        raise HTTPException(status_code=500, detail=f"Segmentation failed: {exc}") from exc


@app.post("/api/reconstruction/run")
def api_reconstruction_run(req: ReconstructionRequest) -> Dict[str, Any]:
    if STATE.built_volume is None:
        if STATE.selected_series is None:
            raise HTTPException(status_code=400, detail="Select a DICOM series and build the 3D volume first.")
        vol_file = str(WORK_DIR / "active_volume.svvol")
        STATE.built_volume = build_volume_from_series(STATE.selected_series, vol_file, resample_isotropic=False, max_xy_dim=256)

    bv = STATE.built_volume
    th8 = bv.hu_to_u8_threshold(req.hu_min)
    th8_max = max(th8, bv.hu_to_u8_threshold(req.hu_max))
    result_id = f"recon_{int(time.time())}_{uuid.uuid4().hex[:6]}"
    out_dir = RESULTS_DIR / result_id
    out_dir.mkdir(parents=True, exist_ok=True)

    STATE.set_progress(True, "3D Skull Reconstruction", 60, f"Extracting 3D skull surface via {req.mode} ({req.recon_algo})...")
    try:
        res = run_native_reconstruction(
            bv.svvol_path,
            str(out_dir),
            mode=req.mode,
            th8=th8,
            gauss_sigma=req.gauss_sigma,
            normalize=req.normalize,
            enable_ccl=req.enable_ccl,
            min_comp_voxels=req.min_component_voxels,
            voxel_step=req.voxel_step,
            smooth_iters=req.smooth_iters,
            decimate_grid=req.decimate_grid,
            th8_max=th8_max,
            recon_algo=req.recon_algo,
            sub_voxel=req.sub_voxel,
        )
        mask_path = out_dir / "mask.bin"
        if mask_path.exists():
            raw_mask = np.fromfile(str(mask_path), dtype=np.uint8)
            d, h, w = bv.voxels_u8.shape
            if raw_mask.size == d * h * w:
                STATE.last_mask = raw_mask.reshape((d, h, w))

        res["bone_percent"] = round((100.0 * float(res["bone_voxels"])) / max(1.0, float(bv.hu_volume.size)), 2)
        vox_cm3 = (bv.spacing_x * bv.spacing_y * bv.spacing_z) / 1000.0
        res["bone_volume_cm3"] = round(float(res["bone_voxels"]) * vox_cm3, 2)
        record = {
            "id": result_id,
            "type": "reconstruction",
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "disclaimer": "Educational and academic 3D visualization output only. Not clinically validated for medical diagnosis or surgical planning.",
            "series": STATE.selected_series.to_summary_dict() if STATE.selected_series else None,
            "volume": bv.to_dict(),
            "parameters": req.model_dump(),
            "working_threshold_8bit": th8,
            "reconstruction": res,
            "files": {
                "mesh_url": f"/api/results/{result_id}/mesh",
                "stl_url": f"/api/results/{result_id}/stl",
                "obj_url": f"/api/results/{result_id}/obj",
                "json_url": f"/api/results/{result_id}/json",
            },
            "_dir": str(out_dir),
        }
        (out_dir / "metadata.json").write_text(
            json.dumps({k: v for k, v in record.items() if not k.startswith("_")}, indent=2),
            encoding="utf-8",
        )
        STATE.results[result_id] = record
        STATE.set_progress(False, "Reconstruction Complete", 100, f"Reconstructed {res['triangles']:,} triangles in {res['total_ms']:.1f} ms.")
        return {k: v for k, v in record.items() if not k.startswith("_")}
    except Exception as exc:
        STATE.set_progress(False, "Error", 0, str(exc))
        raise HTTPException(status_code=500, detail=f"3D reconstruction failed: {exc}") from exc


@app.post("/api/benchmark/run")
def api_benchmark_run(req: BenchmarkRequest) -> Dict[str, Any]:
    if STATE.built_volume is None:
        if STATE.selected_series is None:
            raise HTTPException(status_code=400, detail="Select a DICOM series and build the 3D volume first.")
        vol_file = str(WORK_DIR / "active_volume.svvol")
        STATE.built_volume = build_volume_from_series(STATE.selected_series, vol_file, resample_isotropic=False, max_xy_dim=256)

    bv = STATE.built_volume
    th8 = bv.hu_to_u8_threshold(req.hu_min)
    result_id = f"bench_{int(time.time())}_{uuid.uuid4().hex[:6]}"
    out_dir = RESULTS_DIR / result_id
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "benchmark_5modes.csv"

    STATE.set_progress(True, "Benchmarking 5 Modes", 50, "Running Sequential CPU, OpenMP Static/Dynamic/Guided, and CUDA GPU...")
    try:
        res = run_native_benchmark(
            bv.svvol_path,
            str(csv_path),
            th8=th8,
            gauss_sigma=req.gauss_sigma,
            trials=req.trials,
        )
        record = {
            "id": result_id,
            "type": "benchmark",
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "series": STATE.selected_series.to_summary_dict() if STATE.selected_series else None,
            "volume": bv.to_dict(),
            "parameters": req.model_dump(),
            "benchmark": res,
            "files": {
                "csv_url": f"/api/results/{result_id}/csv",
                "json_url": f"/api/results/{result_id}/json",
            },
            "_dir": str(out_dir),
        }
        (out_dir / "metadata.json").write_text(
            json.dumps({k: v for k, v in record.items() if not k.startswith("_")}, indent=2),
            encoding="utf-8",
        )
        STATE.results[result_id] = record
        STATE.set_progress(False, "Benchmark Complete", 100, f"Measured all 5 execution modes across {len(res.get('rows', []))} stages.")
        return {k: v for k, v in record.items() if not k.startswith("_")}
    except Exception as exc:
        STATE.set_progress(False, "Error", 0, str(exc))
        raise HTTPException(status_code=500, detail=f"Benchmark failed: {exc}") from exc


def _resolve_result_dir(result_id: str) -> Path:
    rec = STATE.results.get(result_id)
    if rec and "_dir" in rec:
        return Path(rec["_dir"])
    cand = RESULTS_DIR / result_id
    if cand.exists() and cand.is_dir():
        return cand
    raise HTTPException(status_code=404, detail=f"Result '{result_id}' not found.")


@app.get("/api/results/{result_id}")
def api_get_result(result_id: str) -> Dict[str, Any]:
    if result_id in STATE.results:
        return {k: v for k, v in STATE.results[result_id].items() if not k.startswith("_")}
    rdir = _resolve_result_dir(result_id)
    meta = rdir / "metadata.json"
    if meta.exists():
        return json.loads(meta.read_text(encoding="utf-8"))
    raise HTTPException(status_code=404, detail=f"Result metadata missing for '{result_id}'.")


@app.get("/api/results/{result_id}/mesh")
def api_get_result_mesh(result_id: str) -> FileResponse:
    p = _resolve_result_dir(result_id) / "mesh.svmesh"
    if not p.exists():
        raise HTTPException(status_code=404, detail="Binary 3D mesh file not found.")
    return FileResponse(str(p), media_type="application/octet-stream", filename=f"{result_id}.svmesh")


@app.get("/api/results/{result_id}/stl")
def api_get_result_stl(result_id: str) -> FileResponse:
    p = _resolve_result_dir(result_id) / "skull.stl"
    if not p.exists():
        raise HTTPException(status_code=404, detail="STL export not found.")
    return FileResponse(str(p), media_type="application/sla", filename=f"skullview_{result_id}.stl")


@app.get("/api/results/{result_id}/obj")
def api_get_result_obj(result_id: str) -> FileResponse:
    p = _resolve_result_dir(result_id) / "skull.obj"
    if not p.exists():
        raise HTTPException(status_code=404, detail="OBJ export not found.")
    return FileResponse(str(p), media_type="text/plain", filename=f"skullview_{result_id}.obj")


@app.get("/api/results/{result_id}/csv")
def api_get_result_csv(result_id: str) -> FileResponse:
    p = _resolve_result_dir(result_id) / "benchmark_5modes.csv"
    if not p.exists():
        raise HTTPException(status_code=404, detail="Benchmark CSV not found.")
    return FileResponse(str(p), media_type="text/csv", filename=f"skullview_{result_id}.csv")


@app.get("/api/results/{result_id}/json")
def api_get_result_json(result_id: str) -> FileResponse:
    p = _resolve_result_dir(result_id) / "metadata.json"
    if not p.exists():
        raise HTTPException(status_code=404, detail="Metadata JSON not found.")
    return FileResponse(str(p), media_type="application/json", filename=f"skullview_{result_id}.json")
