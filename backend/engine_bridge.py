from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any, Dict


def find_engine_executable() -> Path:
    repo_root = Path(__file__).resolve().parent.parent
    candidates = [
        repo_root / "build" / "SkullViewEngine.exe",
        repo_root / "build" / "Release" / "SkullViewEngine.exe",
        repo_root / "SkullViewEngine.exe",
    ]
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError(
        "Native C++/CUDA engine 'build/SkullViewEngine.exe' not found. Build the CMake project first."
    )


def _run_engine_json(args: list[str], timeout_sec: int = 300) -> Dict[str, Any]:
    exe = find_engine_executable()
    proc = subprocess.run(
        [str(exe), *args],
        capture_output=True,
        text=True,
        timeout=timeout_sec,
        cwd=str(exe.parent.parent),
    )
    stdout = (proc.stdout or "").strip()
    stderr = (proc.stderr or "").strip()
    if not stdout:
        raise RuntimeError(f"SkullViewEngine exited ({proc.returncode}) with no output. stderr={stderr}")

    # Parse last JSON line (ignoring any CUDA/OpenMP driver notices if printed)
    last_line = stdout.splitlines()[-1]
    try:
        data = json.loads(last_line)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Invalid JSON from SkullViewEngine: {last_line} | stderr={stderr}") from exc

    if proc.returncode != 0 or data.get("ok") is False:
        raise RuntimeError(data.get("error") or f"SkullViewEngine failed (code {proc.returncode}): {stderr}")
    return data


def query_hardware_info() -> Dict[str, Any]:
    return _run_engine_json(["--info"], timeout_sec=30)


def run_native_segmentation(
    svvol_path: str,
    out_mask_path: str,
    mode: str,
    th8: int,
    gauss_sigma: float,
    normalize: bool,
    enable_ccl: bool,
    min_comp_voxels: int,
    th8_max: int = 255,
) -> Dict[str, Any]:
    return _run_engine_json(
        [
            "--segment",
            svvol_path,
            out_mask_path,
            "--mode", mode,
            "--th8", str(th8),
            "--th8-max", str(th8_max),
            "--gauss-sigma", f"{gauss_sigma:.3f}",
            "--normalize", "1" if normalize else "0",
            "--ccl", "1" if enable_ccl else "0",
            "--min-comp", str(min_comp_voxels),
        ]
    )


def run_native_reconstruction(
    svvol_path: str,
    out_dir: str,
    mode: str,
    th8: int,
    gauss_sigma: float,
    normalize: bool,
    enable_ccl: bool,
    min_comp_voxels: int,
    voxel_step: int,
    smooth_iters: int,
    decimate_grid: int,
    th8_max: int = 255,
    recon_algo: str = "auto",
    sub_voxel: bool = True,
) -> Dict[str, Any]:
    return _run_engine_json(
        [
            "--reconstruct",
            svvol_path,
            out_dir,
            "--mode", mode,
            "--th8", str(th8),
            "--th8-max", str(th8_max),
            "--gauss-sigma", f"{gauss_sigma:.3f}",
            "--normalize", "1" if normalize else "0",
            "--ccl", "1" if enable_ccl else "0",
            "--min-comp", str(min_comp_voxels),
            "--voxel-step", str(voxel_step),
            "--smooth-iters", str(smooth_iters),
            "--decimate-grid", str(decimate_grid),
            "--recon-algo", recon_algo,
            "--sub-voxel", "1" if sub_voxel else "0",
        ],
        timeout_sec=300,
    )


def run_native_benchmark(
    svvol_path: str,
    out_csv_path: str,
    th8: int,
    gauss_sigma: float,
    trials: int = 3,
) -> Dict[str, Any]:
    return _run_engine_json(
        [
            "--benchmark",
            svvol_path,
            out_csv_path,
            "--th8", str(th8),
            "--gauss-sigma", f"{gauss_sigma:.3f}",
            "--trials", str(trials),
        ],
        timeout_sec=360,
    )
