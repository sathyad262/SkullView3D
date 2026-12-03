from __future__ import annotations

import os
import struct
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pydicom
from pydicom.dataset import Dataset, FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, SecondaryCaptureImageStorage, generate_uid

SKIP_EXTENSIONS = {
    ".txt", ".md", ".csv", ".json", ".xml", ".html", ".pdf", ".png", ".jpg",
    ".jpeg", ".bmp", ".gif", ".zip", ".rar", ".7z", ".exe", ".dll", ".py",
    ".js", ".ts", ".tsx", ".css", ".log", ".ini", ".ds_store", ".db",
}

MAX_VOXELS_8GB_CAP = 96_000_000  # ~96M uint8 + float32 <= ~480 MB, safe for 8 GB RAM / 4 GB VRAM


def _safe_str(ds: Dataset, attr: str, default: str = "") -> str:
    val = getattr(ds, attr, None)
    if val is None:
        return default
    s = str(val).strip()
    return s if s else default


def _safe_float(ds: Dataset, attr: str, default: float) -> float:
    val = getattr(ds, attr, None)
    if val is None:
        return default
    try:
        return float(val)
    except Exception:
        return default


def _safe_float_list(ds: Dataset, attr: str, expected: int) -> Optional[List[float]]:
    val = getattr(ds, attr, None)
    if val is None:
        return None
    try:
        arr = [float(x) for x in val]
        if len(arr) == expected:
            return arr
    except Exception:
        return None
    return None


def _looks_like_dicom(path: Path) -> bool:
    ext = path.suffix.lower()
    if ext in SKIP_EXTENSIONS:
        return False
    try:
        size = path.stat().st_size
        if size < 132:
            return False
        with path.open("rb") as f:
            head = f.read(132)
        if len(head) >= 132 and head[128:132] == b"DICM":
            return True
        # Allow extensionless or .dcm files even without Part-10 preamble (implicit DICOM)
        if ext in ("", ".dcm", ".ima", ".dicom"):
            return True
    except OSError:
        return False
    return False


@dataclass
class SliceRecord:
    file_path: str
    instance_number: int
    rows: int
    cols: int
    pixel_spacing: Tuple[float, float]  # (row_mm, col_mm)
    slice_thickness: float
    ipp: Optional[Tuple[float, float, float]]
    iop: Tuple[float, float, float, float, float, float]
    rescale_slope: float
    rescale_intercept: float
    sort_position: float
    has_ipp: bool


@dataclass
class SeriesRecord:
    series_uid: str
    study_uid: str
    patient_id: str
    study_description: str
    series_description: str
    modality: str
    slices: List[SliceRecord] = field(default_factory=list)
    rows: int = 0
    cols: int = 0
    pixel_spacing_x: float = 1.0
    pixel_spacing_y: float = 1.0
    slice_spacing: float = 1.0
    slice_thickness: float = 1.0
    orientation: Tuple[float, float, float, float, float, float] = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
    rescale_slope: float = 1.0
    rescale_intercept: float = 0.0
    ordered_by: str = "ImagePositionPatient"
    warnings: List[str] = field(default_factory=list)
    is_valid_ct: bool = True
    missing_slice_gaps: int = 0
    inconsistent_spacing: bool = False
    is_anisotropic: bool = False

    def to_summary_dict(self) -> Dict[str, Any]:
        n = len(self.slices)
        return {
            "series_uid": self.series_uid,
            "study_uid": self.study_uid,
            "patient_id": self.patient_id,
            "study_description": self.study_description,
            "series_description": self.series_description,
            "modality": self.modality,
            "num_slices": n,
            "rows": self.rows,
            "cols": self.cols,
            "dimensions": f"{self.cols} x {self.rows} x {n}",
            "pixel_spacing": [round(self.pixel_spacing_x, 4), round(self.pixel_spacing_y, 4)],
            "slice_spacing": round(self.slice_spacing, 4),
            "slice_thickness": round(self.slice_thickness, 4),
            "orientation": [round(x, 4) for x in self.orientation],
            "rescale_slope": round(self.rescale_slope, 4),
            "rescale_intercept": round(self.rescale_intercept, 4),
            "ordered_by": self.ordered_by,
            "is_valid_ct": self.is_valid_ct,
            "is_anisotropic": self.is_anisotropic,
            "missing_slice_gaps": self.missing_slice_gaps,
            "inconsistent_spacing": self.inconsistent_spacing,
            "warnings": list(self.warnings),
            "preview_indices": {
                "first": 0,
                "middle": max(0, n // 2),
                "last": max(0, n - 1),
            },
        }


def scan_dicom_folder(root_folder: str) -> Dict[str, Any]:
    t0 = time.perf_counter()
    root = Path(root_folder)
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"DICOM folder not found: {root_folder}")

    grouped: Dict[Tuple[str, str, str], SeriesRecord] = {}
    scanned_files = 0
    valid_dicom_files = 0
    skipped_files = 0

    for dirpath, _, filenames in os.walk(root):
        for fname in filenames:
            fpath = Path(dirpath) / fname
            scanned_files += 1
            if not _looks_like_dicom(fpath):
                skipped_files += 1
                continue
            try:
                ds = pydicom.dcmread(str(fpath), stop_before_pixels=True, force=True)
                rows = int(getattr(ds, "Rows", 0) or 0)
                cols = int(getattr(ds, "Columns", 0) or 0)
                if rows <= 1 or cols <= 1:
                    skipped_files += 1
                    continue
                modality = _safe_str(ds, "Modality", "UNKNOWN").upper()
                patient_id = _safe_str(ds, "PatientID", "ANONYMOUS")
                study_uid = _safe_str(ds, "StudyInstanceUID", f"STUDY_{fpath.parent.parent.name}")
                series_uid = _safe_str(ds, "SeriesInstanceUID", f"SERIES_{fpath.parent.name}")
                study_desc = _safe_str(ds, "StudyDescription", "Head CT Study")
                series_desc = _safe_str(ds, "SeriesDescription", fpath.parent.name or "Unnamed Series")

                ps = _safe_float_list(ds, "PixelSpacing", 2) or [1.0, 1.0]
                thickness = _safe_float(ds, "SliceThickness", 1.0)
                ipp_list = _safe_float_list(ds, "ImagePositionPatient", 3)
                iop_list = _safe_float_list(ds, "ImageOrientationPatient", 6) or [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
                slope = _safe_float(ds, "RescaleSlope", 1.0)
                if abs(slope) < 1e-6:
                    slope = 1.0
                intercept = _safe_float(ds, "RescaleIntercept", 0.0)
                inst_num = int(_safe_float(ds, "InstanceNumber", 0.0))

                # Compute projection along slice normal n = row_cos x col_cos
                r_vec = np.array(iop_list[:3], dtype=np.float64)
                c_vec = np.array(iop_list[3:6], dtype=np.float64)
                normal = np.cross(r_vec, c_vec)
                n_norm = float(np.linalg.norm(normal))
                if n_norm > 1e-6:
                    normal /= n_norm
                else:
                    normal = np.array([0.0, 0.0, 1.0], dtype=np.float64)

                has_ipp = ipp_list is not None
                sort_pos = float(np.dot(np.array(ipp_list, dtype=np.float64), normal)) if has_ipp else float(inst_num)

                key = (patient_id, study_uid, series_uid)
                if key not in grouped:
                    grouped[key] = SeriesRecord(
                        series_uid=series_uid,
                        study_uid=study_uid,
                        patient_id=patient_id,
                        study_description=study_desc,
                        series_description=series_desc,
                        modality=modality,
                        rows=rows,
                        cols=cols,
                        pixel_spacing_x=float(ps[1]),
                        pixel_spacing_y=float(ps[0]),
                        slice_thickness=float(thickness),
                        orientation=tuple(float(x) for x in iop_list),
                        rescale_slope=float(slope),
                        rescale_intercept=float(intercept),
                    )
                grouped[key].slices.append(
                    SliceRecord(
                        file_path=str(fpath),
                        instance_number=inst_num,
                        rows=rows,
                        cols=cols,
                        pixel_spacing=(float(ps[0]), float(ps[1])),
                        slice_thickness=float(thickness),
                        ipp=tuple(float(x) for x in ipp_list) if ipp_list else None,
                        iop=tuple(float(x) for x in iop_list),
                        rescale_slope=float(slope),
                        rescale_intercept=float(intercept),
                        sort_position=sort_pos,
                        has_ipp=has_ipp,
                    )
                )
                valid_dicom_files += 1
            except Exception:
                skipped_files += 1
                continue

    if not grouped:
        img_fallback = _try_scan_image_stack_fallback(root, t0)
        if img_fallback is not None:
            return img_fallback
        raise ValueError(
            f"No valid DICOM or CT image slices found in '{root_folder}' "
            f"(scanned {scanned_files} files). Ensure folder contains CT .dcm, extensionless DICOM, or PNG/BMP/JPG slices."
        )

    # Order and validate each series strictly independently
    series_list: List[SeriesRecord] = []
    for ser in grouped.values():
        _order_and_validate_series(ser)
        series_list.append(ser)

    # Sort series list: valid CT series with most slices first
    series_list.sort(key=lambda s: (not s.is_valid_ct, s.modality != "CT", -len(s.slices)))

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    patients: Dict[str, List[Dict[str, Any]]] = {}
    for ser in series_list:
        patients.setdefault(ser.patient_id, []).append(ser.to_summary_dict())

    return {
        "root_folder": str(root.resolve()),
        "scanned_files": scanned_files,
        "valid_dicom_files": valid_dicom_files,
        "skipped_files": skipped_files,
        "scan_ms": round(elapsed_ms, 2),
        "series_count": len(series_list),
        "patient_count": len(patients),
        "series": [s.to_summary_dict() for s in series_list],
        "patients": patients,
        "_series_map": {s.series_uid: s for s in series_list},
    }


def _order_and_validate_series(ser: SeriesRecord) -> None:
    ser.warnings.clear()
    n = len(ser.slices)
    if ser.modality != "CT":
        ser.is_valid_ct = False
        ser.warnings.append(f"Modality is '{ser.modality}' (expected 'CT').")

    # Check dimension consistency across all slices in this series
    dims = {(s.rows, s.cols) for s in ser.slices}
    if len(dims) > 1:
        # Keep the dominant slice geometry so reconstruction cannot crash, but warn explicitly
        dim_counts: Dict[Tuple[int, int], int] = {}
        for s in ser.slices:
            dim_counts[(s.rows, s.cols)] = dim_counts.get((s.rows, s.cols), 0) + 1
        dom_rows, dom_cols = max(dim_counts.items(), key=lambda kv: kv[1])[0]
        dropped = sum(1 for s in ser.slices if (s.rows, s.cols) != (dom_rows, dom_cols))
        ser.slices = [s for s in ser.slices if (s.rows, s.cols) == (dom_rows, dom_cols)]
        ser.rows, ser.cols = dom_rows, dom_cols
        ser.warnings.append(
            f"Inconsistent slice dimensions detected ({len(dims)} sizes); retained {len(ser.slices)} slices of {dom_cols}x{dom_rows} and excluded {dropped}."
        )
        n = len(ser.slices)

    if n < 3:
        ser.is_valid_ct = False
        ser.warnings.append(f"Too few slices ({n}) for 3D reconstruction (need >= 3 axial slices).")

    all_have_ipp = all(s.has_ipp for s in ser.slices)
    if all_have_ipp and n >= 2:
        ser.slices.sort(key=lambda s: (s.sort_position, s.instance_number))
        ser.ordered_by = "ImagePositionPatient + ImageOrientationPatient"
        diffs = [abs(ser.slices[i + 1].sort_position - ser.slices[i].sort_position) for i in range(n - 1)]
        nonzero_diffs = [d for d in diffs if d > 1e-4]
        if nonzero_diffs:
            med = float(np.median(nonzero_diffs))
            ser.slice_spacing = med
            gaps = sum(1 for d in nonzero_diffs if d > med * 1.55)
            small_or_dup = sum(1 for d in diffs if d < med * 0.45)
            ser.missing_slice_gaps = gaps
            if gaps > 0:
                ser.inconsistent_spacing = True
                ser.warnings.append(
                    f"Detected {gaps} potential missing-slice gap(s) (spacing > 1.55x median {med:.2f} mm)."
                )
            if small_or_dup > 0:
                ser.inconsistent_spacing = True
                ser.warnings.append(
                    f"Detected {small_or_dup} duplicate or overlapping slice position(s)."
                )
            std_ratio = float(np.std(nonzero_diffs)) / max(med, 1e-5)
            if std_ratio > 0.15 and not ser.inconsistent_spacing:
                ser.inconsistent_spacing = True
                ser.warnings.append(
                    f"Variable inter-slice spacing detected (median {med:.2f} mm, std {np.std(nonzero_diffs):.2f} mm)."
                )
        else:
            ser.slices.sort(key=lambda s: s.instance_number)
            ser.ordered_by = "InstanceNumber (fallback - duplicate IPP)"
            ser.slice_spacing = max(0.1, ser.slice_thickness)
            ser.warnings.append("ImagePositionPatient values were identical; fell back to InstanceNumber.")
    else:
        ser.slices.sort(key=lambda s: s.instance_number)
        ser.ordered_by = "InstanceNumber (fallback - IPP missing)"
        ser.slice_spacing = max(0.1, ser.slice_thickness)
        ser.warnings.append("ImagePositionPatient missing on one or more slices; sorted by InstanceNumber fallback.")

    if ser.slice_spacing <= 1e-4:
        ser.slice_spacing = max(0.5, ser.slice_thickness)

    min_sp = min(ser.pixel_spacing_x, ser.pixel_spacing_y, ser.slice_spacing)
    max_sp = max(ser.pixel_spacing_x, ser.pixel_spacing_y, ser.slice_spacing)
    ser.is_anisotropic = (max_sp / max(min_sp, 1e-5)) > 1.15

    # Check if localizer/scout (often 1-5 slices or thick non-axial)
    desc_low = ser.series_description.lower()
    if any(tok in desc_low for tok in ("scout", "topogram", "localizer")):
        ser.is_valid_ct = False
        ser.warnings.append("Series appears to be a scout/localizer image, not an axial 3D CT stack.")


from collections import OrderedDict

_SLICE_HU_CACHE: "OrderedDict[str, np.ndarray]" = OrderedDict()
_SLICE_CACHE_MAX = 48


def _try_scan_image_stack_fallback(root: Path, t0: float) -> Optional[Dict[str, Any]]:
    """Fallback loader when user uploads a folder of 2D CT PNG/JPG/BMP/TIFF slices (e.g. bundled sample skulls)."""
    import re
    img_exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    imgs = [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in img_exts]
    if len(imgs) < 4:
        return None

    def nat_key(p: Path):
        return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", p.name)]

    imgs.sort(key=nat_key)
    first = cv2.imread(str(imgs[0]), cv2.IMREAD_GRAYSCALE)
    if first is None:
        return None
    h, w = first.shape[:2]
    ser_uid = f"IMGSTACK_{root.name}"
    px_mm = round(180.0 / max(1, w), 4)
    z_mm = round(180.0 / max(1, len(imgs)), 4)

    ser = SeriesRecord(
        series_uid=ser_uid,
        study_uid=f"STUDY_{root.name}",
        patient_id=root.name.upper(),
        study_description="CT Image Stack Folder (8-bit Uncalibrated)",
        series_description=f"{root.name} ({len(imgs)} slices)",
        modality="CT",
        rows=h,
        cols=w,
        pixel_spacing_x=px_mm,
        pixel_spacing_y=px_mm,
        slice_spacing=z_mm,
        slice_thickness=z_mm,
        rescale_slope=12.0,
        rescale_intercept=-1000.0,
        ordered_by="Natural Filename Sequence (8-bit Image Stack)",
        warnings=["8-bit image stack does not contain clinical DICOM HU metadata; mapped linearly for educational 3D visualization."],
        is_valid_ct=True,
    )
    for idx, p in enumerate(imgs):
        ser.slices.append(
            SliceRecord(
                file_path=str(p),
                instance_number=idx + 1,
                rows=h,
                cols=w,
                pixel_spacing=(px_mm, px_mm),
                slice_thickness=z_mm,
                ipp=(0.0, 0.0, float(idx) * z_mm),
                iop=(1.0, 0.0, 0.0, 0.0, 1.0, 0.0),
                rescale_slope=12.0,
                rescale_intercept=-1000.0,
                sort_position=float(idx) * z_mm,
                has_ipp=True,
            )
        )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    summary = ser.to_summary_dict()
    return {
        "root_folder": str(root.resolve()),
        "scanned_files": len(imgs),
        "valid_dicom_files": len(imgs),
        "skipped_files": 0,
        "scan_ms": round(elapsed_ms, 2),
        "series_count": 1,
        "patient_count": 1,
        "series": [summary],
        "patients": {ser.patient_id: [summary]},
        "_series_map": {ser.series_uid: ser},
    }


def read_slice_hu(sl: SliceRecord) -> np.ndarray:
    cached = _SLICE_HU_CACHE.get(sl.file_path)
    if cached is not None:
        _SLICE_HU_CACHE.move_to_end(sl.file_path)
        return cached
    p = Path(sl.file_path)
    if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}:
        im = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if im is None:
            raise RuntimeError(f"Could not read image slice: {sl.file_path}")
        hu = im.astype(np.float32) * float(sl.rescale_slope) + float(sl.rescale_intercept)
    else:
        ds = pydicom.dcmread(sl.file_path, force=True)
        arr = ds.pixel_array.astype(np.float32)
        if arr.ndim == 3:
            arr = arr[:, :, 0]
        hu = arr * float(sl.rescale_slope) + float(sl.rescale_intercept)
    _SLICE_HU_CACHE[sl.file_path] = hu
    if len(_SLICE_HU_CACHE) > _SLICE_CACHE_MAX:
        _SLICE_HU_CACHE.popitem(last=False)
    return hu


def render_slice_png(
    hu_slice: np.ndarray,
    wc: float = 400.0,
    ww: float = 1800.0,
    overlay_mask: Optional[np.ndarray] = None,
    hu_threshold: Optional[float] = None,
    hu_max: Optional[float] = None,
    invert: bool = False,
) -> bytes:
    safe_ww = max(1.0, float(ww))
    lo = float(wc) - safe_ww * 0.5
    norm = np.clip((hu_slice - lo) * (255.0 / safe_ww), 0.0, 255.0).astype(np.uint8)
    if invert:
        norm = 255 - norm
    bgr = cv2.cvtColor(norm, cv2.COLOR_GRAY2BGR)

    mask_bool = None
    if overlay_mask is not None and overlay_mask.shape == hu_slice.shape:
        mask_bool = overlay_mask > 0
    elif hu_threshold is not None:
        if hu_max is not None and float(hu_max) < 3500.0:
            mask_bool = (hu_slice >= float(hu_threshold)) & (hu_slice <= float(hu_max))
        else:
            mask_bool = hu_slice >= float(hu_threshold)

    if mask_bool is not None:
        # Clinical cyan/amber highlight for segmented bone
        bgr[mask_bool, 0] = (bgr[mask_bool, 0].astype(np.float32) * 0.35 + 45.0).astype(np.uint8)
        bgr[mask_bool, 1] = (bgr[mask_bool, 1].astype(np.float32) * 0.42 + 155.0).astype(np.uint8)
        bgr[mask_bool, 2] = (bgr[mask_bool, 2].astype(np.float32) * 0.42 + 215.0).astype(np.uint8)

    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        raise RuntimeError("OpenCV failed to encode CT slice PNG.")
    return buf.tobytes()


@dataclass
class BuiltVolume:
    series_uid: str
    hu_volume: np.ndarray      # float32 [D, H, W]
    voxels_u8: np.ndarray      # uint8   [D, H, W] mapped with bone-friendly wide window [-1000..+2000]
    spacing_x: float
    spacing_y: float
    spacing_z: float
    wc_map: float
    ww_map: float
    orientation: Tuple[float, float, float, float, float, float]
    isotropic_resampled: bool
    downsample_xy: int
    svvol_path: str
    build_ms: float
    warnings: List[str] = field(default_factory=list)

    def hu_to_u8_threshold(self, hu_min: float) -> int:
        lo = self.wc_map - self.ww_map * 0.5
        val = (float(hu_min) - lo) * (255.0 / max(1.0, self.ww_map))
        return int(np.clip(round(val), 0, 255))

    def to_dict(self) -> Dict[str, Any]:
        d, h, w = self.hu_volume.shape
        ram_mb = (self.hu_volume.nbytes + self.voxels_u8.nbytes) / (1024.0 * 1024.0)
        return {
            "series_uid": self.series_uid,
            "width": int(w),
            "height": int(h),
            "depth": int(d),
            "voxel_count": int(w * h * d),
            "spacing_mm": [round(self.spacing_x, 4), round(self.spacing_y, 4), round(self.spacing_z, 4)],
            "voxel_volume_cm3": round((self.spacing_x * self.spacing_y * self.spacing_z) / 1000.0, 8),
            "physical_size_mm": [
                round(w * self.spacing_x, 1),
                round(h * self.spacing_y, 1),
                round(d * self.spacing_z, 1),
            ],
            "hu_min": round(float(np.min(self.hu_volume)), 1),
            "hu_max": round(float(np.max(self.hu_volume)), 1),
            "isotropic_resampled": self.isotropic_resampled,
            "downsample_xy": self.downsample_xy,
            "memory_mb": round(ram_mb, 2),
            "build_ms": round(self.build_ms, 2),
            "warnings": list(self.warnings),
        }

    def compute_hu_histogram(self, bins: int = 96, hu_lo: float = -1000.0, hu_hi: float = 3000.0) -> Dict[str, Any]:
        # Sample cleanly for instant histogram (<10 ms even on 512x512x256)
        flat = self.hu_volume.ravel()
        stride = max(1, flat.size // 400_000)
        sample = flat[::stride]
        counts, edges = np.histogram(sample, bins=bins, range=(hu_lo, hu_hi))
        # Log-scaled normalized height [0..1] makes bone peak clearly visible beside air peak
        log_c = np.log1p(counts.astype(np.float64))
        max_v = float(np.max(log_c)) if log_c.size > 0 else 1.0
        norm = (log_c / max(max_v, 1e-6)).tolist()
        return {
            "hu_min": hu_lo,
            "hu_max": hu_hi,
            "bins": bins,
            "counts": [int(c) for c in counts.tolist()],
            "normalized": [round(float(v), 4) for v in norm],
            "edges": [round(float(e), 1) for e in edges.tolist()],
        }


def _resample_isotropic_trilinear(
    hu: np.ndarray, sx: float, sy: float, sz: float, max_voxels: int = 36_000_000
) -> Tuple[np.ndarray, float, float, float, List[str]]:
    """Memory-safe 3D trilinear isotropic resampling for 8 GB RAM systems."""
    warnings: List[str] = []
    d, h, w = hu.shape
    phys_x, phys_y, phys_z = (w - 1) * sx, (h - 1) * sy, (d - 1) * sz
    target = min(sx, sy, sz)

    nw = max(2, int(round(phys_x / target)) + 1)
    nh = max(2, int(round(phys_y / target)) + 1)
    nd = max(2, int(round(phys_z / target)) + 1)

    if nw * nh * nd > max_voxels:
        scale = (float(nw * nh * nd) / float(max_voxels)) ** (1.0 / 3.0)
        target *= scale
        nw = max(2, int(round(phys_x / target)) + 1)
        nh = max(2, int(round(phys_y / target)) + 1)
        nd = max(2, int(round(phys_z / target)) + 1)
        warnings.append(
            f"Isotropic spacing adjusted to {target:.2f} mm ({nw}x{nh}x{nd}) to stay within 8 GB RAM / 4 GB VRAM."
        )

    # First resize each XY slice smoothly with OpenCV linear interpolation if needed
    if nw != w or nh != h:
        xy_vol = np.empty((d, nh, nw), dtype=np.float32)
        for z in range(d):
            xy_vol[z] = cv2.resize(hu[z], (nw, nh), interpolation=cv2.INTER_LINEAR)
    else:
        xy_vol = hu

    # Then linearly interpolate along Z slice-by-slice (low peak memory)
    out = np.empty((nd, nh, nw), dtype=np.float32)
    z_coords = np.linspace(0.0, float(d - 1), nd, dtype=np.float32)
    for zi, fz in enumerate(z_coords):
        z0 = int(np.floor(fz))
        z1 = min(d - 1, z0 + 1)
        tz = float(fz - z0)
        if z0 == z1 or tz < 1e-6:
            out[zi] = xy_vol[z0]
        else:
            out[zi] = xy_vol[z0] * (1.0 - tz) + xy_vol[z1] * tz

    return out, float(target), float(target), float(target), warnings


def build_volume_from_series(
    ser: SeriesRecord,
    out_svvol_path: str,
    resample_isotropic: bool = False,
    max_xy_dim: int = 256,
) -> BuiltVolume:
    t0 = time.perf_counter()
    warnings: List[str] = list(ser.warnings)
    n = len(ser.slices)
    if n < 3:
        raise ValueError("Selected series has fewer than 3 slices and cannot build a 3D volume.")

    # Auto-guard XY size for 8 GB RAM & 4 GB RTX 2050 VRAM (CQ500 is 512x512xN)
    raw_h, raw_w = ser.rows, ser.cols
    downsample_xy = 1
    target_w, target_h = raw_w, raw_h
    if max_xy_dim > 0 and max(raw_w, raw_h) > max_xy_dim:
        scale = float(max_xy_dim) / float(max(raw_w, raw_h))
        target_w = max(32, int(round(raw_w * scale)))
        target_h = max(32, int(round(raw_h * scale)))
        downsample_xy = max(1, int(round(1.0 / scale)))
        warnings.append(
            f"XY slices resampled from {raw_w}x{raw_h} to {target_w}x{target_h} (preserving physical mm span) for 8 GB RAM / 4 GB VRAM safety."
        )

    sx = ser.pixel_spacing_x * (float(raw_w) / float(target_w))
    sy = ser.pixel_spacing_y * (float(raw_h) / float(target_h))
    sz = ser.slice_spacing

    hu_vol = np.empty((n, target_h, target_w), dtype=np.float32)
    for idx, sl in enumerate(ser.slices):
        sl_hu = read_slice_hu(sl)
        if sl_hu.shape != (target_h, target_w):
            sl_hu = cv2.resize(sl_hu, (target_w, target_h), interpolation=cv2.INTER_AREA)
        hu_vol[idx] = sl_hu

    did_iso = False
    if resample_isotropic:
        hu_vol, sx, sy, sz, iso_warn = _resample_isotropic_trilinear(hu_vol, sx, sy, sz)
        warnings.extend(iso_warn)
        did_iso = True

    # Wide linear HU window [-1000 .. +2000 HU] -> [0 .. 255] preserves full soft-tissue + cortical bone + implant range
    wc_map, ww_map = 500.0, 3000.0
    lo = wc_map - ww_map * 0.5
    voxels_u8 = np.clip(np.rint((hu_vol - lo) * (255.0 / ww_map)), 0.0, 255.0).astype(np.uint8)

    # Clear 1-voxel outer boundary so Marching Cubes always produces a clean closed surface without boundary artifacts
    voxels_u8[0, :, :] = 0
    voxels_u8[-1, :, :] = 0
    voxels_u8[:, 0, :] = 0
    voxels_u8[:, -1, :] = 0
    voxels_u8[:, :, 0] = 0
    voxels_u8[:, :, -1] = 0

    write_svvol(out_svvol_path, voxels_u8, hu_vol, sx, sy, sz, wc_map, ww_map, ser.orientation)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return BuiltVolume(
        series_uid=ser.series_uid,
        hu_volume=hu_vol,
        voxels_u8=voxels_u8,
        spacing_x=sx,
        spacing_y=sy,
        spacing_z=sz,
        wc_map=wc_map,
        ww_map=ww_map,
        orientation=ser.orientation,
        isotropic_resampled=did_iso,
        downsample_xy=downsample_xy,
        svvol_path=out_svvol_path,
        build_ms=elapsed_ms,
        warnings=warnings,
    )


def write_svvol(
    path: str,
    voxels_u8: np.ndarray,
    hu_f32: Optional[np.ndarray],
    sx: float,
    sy: float,
    sz: float,
    wc: float,
    ww: float,
    orientation: Tuple[float, float, float, float, float, float],
) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    d, h, w = voxels_u8.shape
    flags = 1 if (hu_f32 is not None and hu_f32.shape == voxels_u8.shape) else 0
    hdr = struct.pack(
        "<8siii5fI6fI",
        b"SVVOL01\x00",
        int(w),
        int(h),
        int(d),
        float(sx),
        float(sy),
        float(sz),
        float(wc),
        float(ww),
        int(flags),
        float(orientation[0]),
        float(orientation[1]),
        float(orientation[2]),
        float(orientation[3]),
        float(orientation[4]),
        float(orientation[5]),
        0,
    )
    with p.open("wb") as f:
        f.write(hdr)
        f.write(np.ascontiguousarray(voxels_u8, dtype=np.uint8).tobytes())
        if flags & 1:
            f.write(np.ascontiguousarray(hu_f32, dtype=np.float32).tobytes())


def create_sample_cq500_dicom_dataset(target_dir: str, size: int = 96) -> str:
    """
    Creates a realistic multi-series anonymized Head CT DICOM test dataset structured like CQ500:
      - Patient CQ500-CT-SAMPLE01 / Study: Plain Non-Contrast Head CT
        - Series 1 (extensionless DICOM files): "CT Thin Bone 1.2mm" (anisotropic 0.94x0.94x1.45 mm, calibrated HU)
        - Series 2 (.dcm files): "CT Thick Brain 5mm" (20 slices, demonstrates multi-series isolation!)
    """
    root = Path(target_dir)
    s1_dir = root / "CQ500-CT-SAMPLE01" / "Unknown_Study" / "CT_Thin_Bone_1.2mm"
    s2_dir = root / "CQ500-CT-SAMPLE01" / "Unknown_Study" / "CT_Thick_5mm"
    if s1_dir.exists() and len(list(s1_dir.iterdir())) >= size - 2:
        return str(root.resolve())

    s1_dir.mkdir(parents=True, exist_ok=True)
    s2_dir.mkdir(parents=True, exist_ok=True)

    # Load one of our smooth anatomical skull stacks from data/datasets/01_normal_skull if available,
    # otherwise synthesize a smooth cranial shell in calibrated HU.
    bmp_dir = Path(__file__).resolve().parent.parent / "data" / "datasets" / "01_normal_skull"
    vol_u8 = None
    if bmp_dir.exists():
        bmps = sorted(bmp_dir.glob("*.bmp"))
        if len(bmps) >= 32:
            slices = []
            for bf in bmps:
                im = cv2.imread(str(bf), cv2.IMREAD_GRAYSCALE)
                if im is not None:
                    if im.shape != (size, size):
                        im = cv2.resize(im, (size, size), interpolation=cv2.INTER_AREA)
                    slices.append(im)
            if slices:
                vol_u8 = np.stack(slices, axis=0)

    if vol_u8 is None:
        # Procedural smooth cranial shell fallback
        grid = np.linspace(-1.0, 1.0, size, dtype=np.float32)
        zz, yy, xx = np.meshgrid(grid, grid, grid, indexing="ij")
        r_out = np.sqrt((xx / 0.62) ** 2 + ((yy + 0.1) / 0.66) ** 2 + (zz / 0.72) ** 2)
        r_in = np.sqrt((xx / 0.53) ** 2 + ((yy + 0.1) / 0.57) ** 2 + (zz / 0.63) ** 2)
        bone = np.clip((1.0 - r_out) * 18.0, 0.0, 1.0) * np.clip((r_in - 1.0) * 18.0 + 1.0, 0.0, 1.0)
        vol_u8 = (12.0 + bone * 210.0).astype(np.uint8)

    # Map 8-bit phantom into realistic CT Hounsfield Units (-1000 air, +40 brain, +1150 cortical bone)
    # Using RescaleSlope = 1.0, RescaleIntercept = -1024.0 -> StoredPixel = HU + 1024
    hu_vol = np.where(
        vol_u8 < 22,
        -1000.0 + (vol_u8.astype(np.float32) / 22.0) * 40.0,
        np.where(
            vol_u8 < 105,
            -80.0 + ((vol_u8.astype(np.float32) - 22.0) / 83.0) * 135.0,
            55.0 + ((vol_u8.astype(np.float32) - 105.0) / 150.0) * 1250.0,
        ),
    )

    study_uid = generate_uid()
    ser1_uid = generate_uid()
    ser2_uid = generate_uid()

    def write_one_dcm(
        out_path: Path,
        hu_2d: np.ndarray,
        ser_uid: str,
        ser_desc: str,
        inst_num: int,
        z_mm: float,
        px_mm: float,
        thick_mm: float,
    ) -> None:
        meta = FileMetaDataset()
        meta.MediaStorageSOPClassUID = SecondaryCaptureImageStorage
        meta.MediaStorageSOPInstanceUID = generate_uid()
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        meta.ImplementationClassUID = generate_uid()

        ds = FileDataset(str(out_path), {}, file_meta=meta, preamble=b"\x00" * 128)
        ds.is_little_endian = True
        ds.is_implicit_VR = False
        ds.PatientID = "CQ500-CT-SAMPLE01"
        ds.PatientName = "ANON^CQ500_SAMPLE"
        ds.StudyInstanceUID = study_uid
        ds.SeriesInstanceUID = ser_uid
        ds.SOPClassUID = SecondaryCaptureImageStorage
        ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
        ds.Modality = "CT"
        ds.StudyDescription = "NCCT HEAD (CQ500-Compatible Sample)"
        ds.SeriesDescription = ser_desc
        ds.InstanceNumber = inst_num
        ds.Rows, ds.Columns = int(hu_2d.shape[0]), int(hu_2d.shape[1])
        ds.SamplesPerPixel = 1
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.BitsAllocated = 16
        ds.BitsStored = 16
        ds.HighBit = 15
        ds.PixelRepresentation = 0
        ds.PixelSpacing = [f"{px_mm:.4f}", f"{px_mm:.4f}"]
        ds.SliceThickness = f"{thick_mm:.4f}"
        ds.ImageOrientationPatient = ["1.0", "0.0", "0.0", "0.0", "1.0", "0.0"]
        ds.ImagePositionPatient = ["-90.0", "-90.0", f"{z_mm:.4f}"]
        ds.RescaleSlope = "1.0"
        ds.RescaleIntercept = "-1024.0"
        ds.WindowCenter = "400"
        ds.WindowWidth = "1800"
        stored = np.clip(np.rint(hu_2d + 1024.0), 0, 65535).astype(np.uint16)
        ds.PixelData = stored.tobytes()
        ds.save_as(str(out_path), write_like_original=False)

    depth = vol_u8.shape[0]
    px_mm = 180.0 / float(vol_u8.shape[1])
    z_step = 180.0 / float(depth)

    # Series 1: Thin axial bone series (extensionless files, intentionally shuffled filenames to prove IPP sorting!)
    for z in range(depth):
        # Intentionally name inversely so filename-only sort would be backwards, proving IPP ordering works
        fname = f"CT{depth - z:06d}"  # No extension (just like genuine CQ500 DICOM files!)
        write_one_dcm(
            s1_dir / fname,
            hu_vol[z],
            ser1_uid,
            "CT Thin Bone Axial (1.8mm Anisotropic)",
            z + 1,
            -90.0 + z * z_step * 1.15,  # Slightly anisotropic Z spacing
            px_mm,
            z_step * 1.15,
        )

    # Series 2: Thick brain series (.dcm files, 20 slices)
    step2 = max(1, depth // 20)
    inst = 1
    for z in range(0, depth, step2):
        write_one_dcm(
            s2_dir / f"thick_{inst:03d}.dcm",
            hu_vol[z],
            ser2_uid,
            "CT Thick Brain 5mm",
            inst,
            -90.0 + z * z_step * 1.15,
            px_mm,
            5.0,
        )
        inst += 1

    return str(root.resolve())
