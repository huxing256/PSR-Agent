"""Build versioned dataset manifest with SHA-256 checksums, quality audit, and overlap checks."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.datasets.loader import (  # noqa: E402
    compute_sha256,
    ensure_hwb,
    infer_cube_and_gt_keys,
    inspect_scene_quality,
    load_mat_any,
)


def spectral_fingerprint(cube: np.ndarray) -> str:
    """Coarse content fingerprint to detect duplicate or identical scenes across repos."""
    arr = np.asarray(cube, dtype=np.float64)
    summary = np.concatenate(
        [
            np.array(arr.shape, dtype=np.float64),
            np.nanpercentile(arr, [5, 25, 50, 75, 95]).astype(np.float64),
        ]
    )
    return hashlib.sha256(np.round(summary, 4).tobytes()).hexdigest()[:12]


def discover_scenes(repo_root: Path) -> Dict[str, Any]:
    raw_dir = repo_root / "data" / "raw"
    scenes: Dict[str, Any] = {}

    # 1. ABU (13 scenes)
    abu_dir = raw_dir / "ABU_repo"
    if abu_dir.exists():
        for mat_path in sorted(abu_dir.rglob("abu-*.mat")):
            scene_id = mat_path.stem.lower()
            arrays = load_mat_any(mat_path)
            cube_key, gt_key = infer_cube_and_gt_keys(arrays)
            if cube_key is None or gt_key is None:
                print(f"[WARN] Skipping {mat_path.name}: keys={list(arrays.keys())}")
                continue
            gt = np.squeeze(arrays[gt_key])
            cube = ensure_hwb(arrays[cube_key], expected_hw=gt.shape[:2])
            gt_bin = (gt > 0).astype(np.uint8)
            quality = inspect_scene_quality(cube)
            rel_path = mat_path.relative_to(repo_root).as_posix()
            scenes[scene_id] = {
                "scene_id": scene_id,
                "collection": "ABU",
                "source_url": "https://github.com/sxt1996/Airport-Beach-Urban-ABU",
                "cube_path": rel_path,
                "gt_path": rel_path,
                "cube_key": cube_key,
                "gt_key": gt_key,
                "cube_sha256": compute_sha256(mat_path),
                "gt_sha256": compute_sha256(mat_path),
                "fingerprint": spectral_fingerprint(cube),
                "n_pixels": int(gt_bin.size),
                "n_anomalies": int(np.sum(gt_bin)),
                "anomaly_ratio": float(np.mean(gt_bin)),
                "quality": quality,
                "metadata": {
                    "spectral_axis": "relative_band_order",
                    "wavelength_nm_available": False,
                    "radiometric_calibration": "unknown",
                    "band_continuity": "unknown",
                    "normalization": "raw",
                },
            }

    # 2. HYDICE Urban
    hydice_path = raw_dir / "HYDICE_repo" / "HYDICE-urban.mat"
    if hydice_path.exists():
        arrays = load_mat_any(hydice_path)
        cube_key, gt_key = infer_cube_and_gt_keys(arrays)
        if cube_key is not None and gt_key is not None:
            gt = np.squeeze(arrays[gt_key])
            cube = ensure_hwb(arrays[cube_key], expected_hw=gt.shape[:2])
            gt_bin = (gt > 0).astype(np.uint8)
            quality = inspect_scene_quality(cube)
            rel_path = hydice_path.relative_to(repo_root).as_posix()
            scenes["hydice-urban"] = {
                "scene_id": "hydice-urban",
                "collection": "HYDICE",
                "source_url": "https://github.com/sxt1996/HYDICE",
                "cube_path": rel_path,
                "gt_path": rel_path,
                "cube_key": cube_key,
                "gt_key": gt_key,
                "cube_sha256": compute_sha256(hydice_path),
                "gt_sha256": compute_sha256(hydice_path),
                "fingerprint": spectral_fingerprint(cube),
                "n_pixels": int(gt_bin.size),
                "n_anomalies": int(np.sum(gt_bin)),
                "anomaly_ratio": float(np.mean(gt_bin)),
                "quality": quality,
                "metadata": {
                    "spectral_axis": "relative_band_order",
                    "wavelength_nm_available": False,
                    "radiometric_calibration": "unknown",
                    "band_continuity": "unknown",
                    "normalization": "raw",
                },
            }

    # 3. San Diego (inspect shapes carefully before registering)
    sd_cube_path = raw_dir / "SanDiego_repo" / "Sandiego.mat"
    sd_gt_path = raw_dir / "SanDiego_repo" / "PlaneGT.mat"
    if sd_cube_path.exists() and sd_gt_path.exists():
        c_arr = load_mat_any(sd_cube_path)
        g_arr = load_mat_any(sd_gt_path)
        cube_key, _ = infer_cube_and_gt_keys(c_arr)
        _, gt_key = infer_cube_and_gt_keys(g_arr)
        if cube_key is not None and gt_key is not None:
            raw_cube = c_arr[cube_key]
            raw_gt = np.squeeze(g_arr[gt_key])
            crop_box = None
            cube_used = raw_cube
            if raw_cube.shape[:2] != raw_gt.shape[:2] and raw_gt.shape == (100, 100):
                # Standard San Diego top-left 100x100 aircraft benchmark ROI
                crop_box = [0, 100, 0, 100]
                cube_used = raw_cube[0:100, 0:100, :]
            if cube_used.shape[:2] == raw_gt.shape[:2]:
                # Standard San Diego water-vapor & low-SNR bands (0-based) if 224 bands
                remove_bands: List[int] = []
                if cube_used.shape[2] == 224:
                    # Standard 35 bad bands removed -> 189 bands:
                    # 1-6, 33-35, 97, 107-113, 153-166, 221-224 (1-based)
                    one_based = (
                        list(range(1, 7))
                        + list(range(33, 36))
                        + [97]
                        + list(range(107, 114))
                        + list(range(153, 167))
                        + list(range(221, 225))
                    )
                    remove_bands = [b - 1 for b in one_based]
                    keep = [b for b in range(224) if b not in set(remove_bands)]
                    cube_used = cube_used[:, :, keep]

                gt_bin = (raw_gt > 0).astype(np.uint8)
                quality = inspect_scene_quality(cube_used)
                scenes["sandiego-100"] = {
                    "scene_id": "sandiego-100",
                    "collection": "AVIRIS-SanDiego",
                    "source_url": "https://github.com/huyanning/Hyperspectral-Anomaly-Detection",
                    "cube_path": sd_cube_path.relative_to(repo_root).as_posix(),
                    "gt_path": sd_gt_path.relative_to(repo_root).as_posix(),
                    "cube_key": cube_key,
                    "gt_key": gt_key,
                    "crop_box": crop_box,
                    "remove_bands": remove_bands,
                    "cube_sha256": compute_sha256(sd_cube_path),
                    "gt_sha256": compute_sha256(sd_gt_path),
                    "fingerprint": spectral_fingerprint(cube_used),
                    "n_pixels": int(gt_bin.size),
                    "n_anomalies": int(np.sum(gt_bin)),
                    "anomaly_ratio": float(np.mean(gt_bin)),
                    "quality": quality,
                    "metadata": {
                        "spectral_axis": "relative_band_order",
                        "wavelength_nm_available": False,
                        "radiometric_calibration": "unknown",
                        "band_continuity": "segmented" if remove_bands else "unknown",
                        "normalization": "raw",
                    },
                }

    # Check potential duplicate fingerprints across scenes
    fp_map: Dict[str, List[str]] = {}
    for sid, info in scenes.items():
        fp_map.setdefault(info["fingerprint"], []).append(sid)
    duplicates = {fp: sids for fp, sids in fp_map.items() if len(sids) > 1}

    return {
        "version": "1.0",
        "n_scenes": len(scenes),
        "potential_duplicate_fingerprints": duplicates,
        "scenes": scenes,
    }


def main() -> None:
    manifest = discover_scenes(REPO_ROOT)
    out_path = REPO_ROOT / "data" / "manifest.yaml"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(manifest, f, sort_keys=False, allow_unicode=True)

    print(f"Manifest written to {out_path} ({manifest['n_scenes']} scenes)")
    print(f"{'Scene ID':<18} {'Shape':<16} {'Anom':>6} {'Ratio':>8} {'Range':<22} {'ZeroVar'}")
    print("-" * 82)
    for sid, s in manifest["scenes"].items():
        q = s["quality"]
        rng = f"[{q['min']:.1f}, {q['max']:.1f}]"
        print(
            f"{sid:<18} {str(tuple(q['shape'])):<16} {s['n_anomalies']:>6} "
            f"{s['anomaly_ratio']*100:>7.3f}% {rng:<22} {len(q['zero_var_bands'])}"
        )
    if manifest["potential_duplicate_fingerprints"]:
        print("\n[AUDIT] Potential overlapping fingerprints:", manifest["potential_duplicate_fingerprints"])


if __name__ == "__main__":
    main()
