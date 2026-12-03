"""End-to-end HTTP integration test for SkullView 3D CQ500 DICOM FastAPI + C++/CUDA Engine."""
from __future__ import annotations

import json
import struct
import sys
import time
import urllib.error
import urllib.request

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"


def http_json(method: str, path: str, body: dict | None = None) -> dict:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(
        f"{BASE}{path}",
        data=data,
        method=method,
        headers={"Content-Type": "application/json"} if data is not None else {},
    )
    with urllib.request.urlopen(req, timeout=240) as resp:
        assert resp.status == 200, f"HTTP {resp.status}"
        return json.loads(resp.read().decode("utf-8"))


def http_bytes(path: str) -> tuple[bytes, str]:
    with urllib.request.urlopen(f"{BASE}{path}", timeout=120) as resp:
        assert resp.status == 200, f"HTTP {resp.status}"
        return resp.read(), resp.headers.get("Content-Type", "")


def wait_server(max_sec: float = 20.0) -> None:
    deadline = time.time() + max_sec
    while time.time() < deadline:
        try:
            http_json("GET", "/api/system/info")
            return
        except Exception:
            time.sleep(0.35)
    raise RuntimeError(f"Backend server did not respond at {BASE} within {max_sec}s")


def run_tests() -> None:
    wait_server()

    # 1. Hardware info
    sys_info = http_json("GET", "/api/system/info")
    hw = sys_info["hardware"]
    print(f"[PASS] GET /api/system/info -> GPU={hw['gpu_name']} (CC {hw['compute_capability']}), OMP={hw['omp_max_threads']}T")

    # 2. Scan multi-series CQ500-structured DICOM sample (including extensionless files)
    scan = http_json("POST", "/api/dicom/scan", {"use_sample": True})
    assert scan["series_count"] >= 2, f"Expected >=2 isolated series, got {scan['series_count']}"
    print(
        f"[PASS] POST /api/dicom/scan -> {scan['valid_dicom_files']} slices, "
        f"{scan['patient_count']} patient(s), {scan['series_count']} isolated series ({scan['scan_ms']} ms)"
    )

    thin = scan["series"][0]
    assert thin["modality"] == "CT"
    assert thin["ordered_by"].startswith("ImagePositionPatient")
    sel = http_json("POST", "/api/dicom/select-series", {"series_uid": thin["series_uid"]})
    assert sel["ok"] is True
    print(
        f"[PASS] POST /api/dicom/select-series -> '{thin['series_description']}' "
        f"({thin['num_slices']} slices, ordered by {thin['ordered_by']})"
    )

    # 3. Metadata & slice preview PNG
    meta = http_json("GET", "/api/dicom/metadata")
    assert meta["slice_samples"]["first"]["sort_position"] < meta["slice_samples"]["last"]["sort_position"]
    print("[PASS] GET /api/dicom/metadata -> anatomical IPP order verified (first < last)")

    mid_idx = meta["slice_samples"]["middle"]["index"]
    png, ctype = http_bytes(f"/api/dicom/slice/{mid_idx}?wc=400&ww=1800&overlay=true&hu_min=300")
    assert "image/png" in ctype and len(png) > 500
    print(f"[PASS] GET /api/dicom/slice/{mid_idx} -> PNG rendered ({len(png):,} bytes)")

    # 4. Build 3D volume (anisotropic + optional isotropic trilinear)
    v_aniso = http_json("POST", "/api/volume/build", {"resample_isotropic": False, "max_xy_dim": 256})["volume"]
    print(f"[PASS] POST /api/volume/build (anisotropic) -> {v_aniso['width']}x{v_aniso['height']}x{v_aniso['depth']}, spacing={v_aniso['spacing_mm']} mm")

    v_iso = http_json("POST", "/api/volume/build", {"resample_isotropic": True, "max_xy_dim": 256})["volume"]
    assert v_iso["isotropic_resampled"] is True
    print(f"[PASS] POST /api/volume/build (isotropic trilinear) -> {v_iso['width']}x{v_iso['height']}x{v_iso['depth']}, spacing={v_iso['spacing_mm']} mm")

    # 5. Segmentation across CUDA and OpenMP Guided
    for mode in ("cuda", "omp_guided"):
        seg = http_json(
            "POST",
            "/api/segmentation/run",
            {"mode": mode, "hu_min": 300.0, "gauss_sigma": 0.85, "normalize": False, "enable_ccl": True},
        )
        assert seg["ok"] and seg["bone_voxels"] > 1000
        print(
            f"[PASS] POST /api/segmentation/run ({mode}) -> {seg['bone_voxels']:,} bone voxels ({seg['bone_percent']:.2f}%), "
            f"kernel={seg['kernel_ms']:.2f} ms, transfer={seg['transfer_ms']:.2f} ms, total={seg['total_ms']:.2f} ms"
        )

    # 6. 3D Skull Reconstruction via CUDA Sub-Voxel Marching Cubes
    rec = http_json(
        "POST",
        "/api/reconstruction/run",
        {
            "mode": "cuda",
            "hu_min": 300.0,
            "gauss_sigma": 0.85,
            "normalize": False,
            "enable_ccl": True,
            "voxel_step": 1,
            "smooth_iters": 2,
            "decimate_grid": 0,
        },
    )
    rid = rec["id"]
    tris = rec["reconstruction"]["triangles"]
    verts = rec["reconstruction"]["vertices"]
    assert tris > 10000 and verts > 5000
    print(
        f"[PASS] POST /api/reconstruction/run -> id={rid}, {tris:,} tris, {verts:,} verts, "
        f"method='{rec['reconstruction']['method']}', total={rec['reconstruction']['total_ms']:.1f} ms"
    )

    # Verify binary SVMESH1, STL, OBJ, JSON downloads
    mesh_bytes, _ = http_bytes(f"/api/results/{rid}/mesh")
    assert mesh_bytes[:7] == b"SVMESH1"
    _, v_cnt, i_cnt = struct.unpack("<8sII", mesh_bytes[:16])
    assert v_cnt == verts and i_cnt == tris * 3
    stl_bytes, _ = http_bytes(f"/api/results/{rid}/stl")
    assert len(stl_bytes) == 84 + tris * 50
    obj_bytes, _ = http_bytes(f"/api/results/{rid}/obj")
    assert len(obj_bytes) > 1000
    res_meta = http_json("GET", f"/api/results/{rid}")
    assert res_meta["id"] == rid
    print(f"[PASS] GET /api/results/{rid} -> SVMESH1 ({len(mesh_bytes):,} B), STL ({len(stl_bytes):,} B), OBJ & JSON verified")

    # 7. 5-Mode Benchmark on active CT volume
    b = http_json("POST", "/api/benchmark/run", {"hu_min": 300.0, "gauss_sigma": 0.85, "trials": 3})
    bid = b["id"]
    rows = b["benchmark"]["rows"]
    assert len(rows) == 5
    for row in rows:
        assert row["parity"] is True, f"Parity failed on {row['operation']}"
        print(
            f"  [BENCH] {row['operation']:22s} | CPU={row['cpu_ms']:.2f}ms | "
            f"OMP-S={row['omp_static_ms']:.2f}ms | OMP-D={row['omp_dynamic_ms']:.2f}ms | "
            f"OMP-G={row['omp_guided_ms']:.2f}ms | CUDA-K={row['cuda_kernel_ms']:.2f}ms "
            f"(Xfer={row['cuda_transfer_ms']:.2f}ms, Spd={row['speedup_cuda_kernel']:.1f}x)"
        )
    csv_bytes, _ = http_bytes(f"/api/results/{bid}/csv")
    assert b"omp_guided_ms" in csv_bytes
    print(f"[PASS] POST /api/benchmark/run & CSV export verified (id={bid})")
    print("=== ALL 9 BACKEND REST ENDPOINTS & CUDA/OPENMP ENGINE TESTS PASSED ===")


if __name__ == "__main__":
    run_tests()
