"""Direct in-process end-to-end test for all 9 FastAPI endpoints + C++/CUDA SkullViewEngine."""
from __future__ import annotations

import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import main as m  # noqa: E402


def run() -> None:
    hw = m.get_system_info()["hardware"]
    print(f"[PASS] /api/system/info -> {hw['gpu_name']} (CC {hw['compute_capability']}), OMP {hw['omp_max_threads']}T")

    sc = m.api_dicom_scan(m.DicomScanRequest(use_sample=True))
    assert sc["series_count"] >= 2
    print(f"[PASS] /api/dicom/scan -> {sc['valid_dicom_files']} slices, {sc['series_count']} isolated series ({sc['scan_ms']} ms)")

    s0 = sc["series"][0]
    sel = m.api_select_series(m.SelectSeriesRequest(series_uid=s0["series_uid"]))
    assert sel["ok"] is True
    print(f"[PASS] /api/dicom/select-series -> '{s0['series_description']}' ({s0['num_slices']} slices, ordered by {s0['ordered_by']})")

    meta = m.api_dicom_metadata()
    assert meta["slice_samples"]["first"]["sort_position"] < meta["slice_samples"]["last"]["sort_position"]
    print("[PASS] /api/dicom/metadata -> anatomical IPP slice order verified (first < last)")

    mid_idx = meta["slice_samples"]["middle"]["index"]
    png = m.api_dicom_slice(mid_idx, wc=400.0, ww=1800.0, overlay=True, hu_min=300.0, series_uid=None)
    assert len(png.body) > 500
    print(f"[PASS] /api/dicom/slice/{mid_idx} -> PNG rendered ({len(png.body):,} bytes)")

    v1 = m.api_volume_build(m.VolumeBuildRequest(resample_isotropic=False, max_xy_dim=256))["volume"]
    print(f"[PASS] /api/volume/build (anisotropic) -> {v1['width']}x{v1['height']}x{v1['depth']}, spacing={v1['spacing_mm']} mm")

    v2 = m.api_volume_build(m.VolumeBuildRequest(resample_isotropic=True, max_xy_dim=256))["volume"]
    assert v2["isotropic_resampled"] is True
    print(f"[PASS] /api/volume/build (isotropic trilinear) -> {v2['width']}x{v2['height']}x{v2['depth']}, spacing={v2['spacing_mm']} mm")

    for mode in ("cuda", "omp_guided"):
        seg = m.api_segmentation_run(
            m.SegmentationRequest(mode=mode, hu_min=300.0, gauss_sigma=0.85, normalize=False, enable_ccl=True)
        )
        assert seg["ok"] and seg["bone_voxels"] > 1000
        print(
            f"[PASS] /api/segmentation/run ({mode}) -> {seg['bone_voxels']:,} bone voxels ({seg['bone_percent']:.2f}%), "
            f"kernel={seg['kernel_ms']:.2f} ms, transfer={seg['transfer_ms']:.2f} ms, total={seg['total_ms']:.2f} ms"
        )

    rec = m.api_reconstruction_run(
        m.ReconstructionRequest(
            mode="cuda",
            hu_min=300.0,
            gauss_sigma=0.85,
            normalize=False,
            enable_ccl=True,
            voxel_step=1,
            smooth_iters=2,
            decimate_grid=0,
        )
    )
    rid = rec["id"]
    tris = rec["reconstruction"]["triangles"]
    verts = rec["reconstruction"]["vertices"]
    assert tris > 10000 and verts > 5000
    mesh_file = Path(m._resolve_result_dir(rid)) / "mesh.svmesh"
    stl_file = Path(m._resolve_result_dir(rid)) / "skull.stl"
    obj_file = Path(m._resolve_result_dir(rid)) / "skull.obj"
    raw = mesh_file.read_bytes()
    assert raw[:7] == b"SVMESH1"
    _, vc, ic = struct.unpack("<8sII", raw[:16])
    assert vc == verts and ic == tris * 3
    assert stl_file.stat().st_size == 84 + tris * 50
    assert obj_file.stat().st_size > 1000
    print(
        f"[PASS] /api/reconstruction/run & /api/results/{rid} -> {tris:,} tris, {verts:,} verts, "
        f"method='{rec['reconstruction']['method']}', total={rec['reconstruction']['total_ms']:.1f} ms, STL/OBJ/SVMESH1 verified"
    )

    bm = m.api_benchmark_run(m.BenchmarkRequest(hu_min=300.0, gauss_sigma=0.85, trials=3))
    bid = bm["id"]
    rows = bm["benchmark"]["rows"]
    assert len(rows) == 5
    for r in rows:
        assert r["parity"] is True, f"Parity failed on {r['operation']}"
        print(
            f"  [BENCH] {r['operation']:22s} | CPU={r['cpu_ms']:.2f}ms | "
            f"OMP-S={r['omp_static_ms']:.2f}ms | OMP-D={r['omp_dynamic_ms']:.2f}ms | "
            f"OMP-G={r['omp_guided_ms']:.2f}ms | CUDA-K={r['cuda_kernel_ms']:.2f}ms "
            f"(Xfer={r['cuda_transfer_ms']:.2f}ms, Spd={r['speedup_cuda_kernel']:.1f}x)"
        )
    csv_file = Path(m._resolve_result_dir(bid)) / "benchmark_5modes.csv"
    assert "omp_guided_ms" in csv_file.read_text(encoding="utf-8")
    print(f"[PASS] /api/benchmark/run & CSV verified ({bid})")
    print("=== ALL BACKEND MODULES & NATIVE CUDA/OPENMP ENGINE VERIFIED ===")


if __name__ == "__main__":
    run()
