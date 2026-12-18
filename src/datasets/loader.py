"""Versioned dataset loader with strict GT isolation and metadata tracking."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import h5py
import numpy as np
import yaml
from scipy.io import loadmat


@dataclass(frozen=True)
class SpectralMetadata:
    """Explicit separation of wavelength knowledge and radiometric calibration."""

    spectral_axis: str = "relative_band_order"  # "wavelength_nm" | "relative_band_order"
    wavelength_nm_available: bool = False
    wavelengths_nm: Optional[List[float]] = None
    radiometric_calibration: str = "unknown"  # "reflectance" | "radiance" | "dn" | "unknown"
    band_continuity: str = "unknown"  # "contiguous" | "segmented" | "unknown"
    normalization: str = "raw"


@dataclass(frozen=True)
class SceneData:
    """Inference-safe hyperspectral scene container (strictly excludes ground truth)."""

    scene_id: str
    cube: np.ndarray  # float64, shape (H, W, B)
    valid_pixel_mask: np.ndarray  # bool, shape (H, W)
    valid_band_indices: np.ndarray  # int, shape (B_valid,)
    metadata: SpectralMetadata
    sha256: str


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_mat_any(path: Path) -> Dict[str, np.ndarray]:
    """Load MATLAB v5/v7 via scipy or fallback to HDF5 (v7.3)."""
    try:
        raw = loadmat(str(path))
        return {
            k: np.asarray(v)
            for k, v in raw.items()
            if not k.startswith("__") and isinstance(v, np.ndarray)
        }
    except NotImplementedError:
        out: Dict[str, np.ndarray] = {}
        with h5py.File(str(path), "r") as f:
            for k in f.keys():
                if isinstance(f[k], h5py.Dataset):
                    arr = np.asarray(f[k])
                    # MATLAB HDF5 stores column-major reversed dimensions
                    out[k] = np.transpose(arr)
        return out


def infer_cube_and_gt_keys(
    arrays: Dict[str, np.ndarray],
) -> Tuple[Optional[str], Optional[str]]:
    """Heuristically identify 3D HSI cube key and 2D binary/integer GT map key."""
    cube_key: Optional[str] = None
    gt_key: Optional[str] = None

    for k, arr in arrays.items():
        if arr.ndim == 3 and min(arr.shape) >= 10:
            if cube_key is None or arr.size > arrays[cube_key].size:
                cube_key = k

    for k, arr in arrays.items():
        squeezed = np.squeeze(arr)
        if squeezed.ndim == 2 and min(squeezed.shape) >= 10:
            # Prefer keys named map / gt / groundtruth / mask
            kl = k.lower()
            if gt_key is None or any(tok in kl for tok in ("map", "gt", "mask", "truth")):
                gt_key = k

    return cube_key, gt_key


def ensure_hwb(cube: np.ndarray, expected_hw: Optional[Tuple[int, int]] = None) -> np.ndarray:
    """Ensure hyperspectral cube is ordered as (H, W, B)."""
    if cube.ndim != 3:
        raise ValueError(f"Expected 3D cube, got shape {cube.shape}")
    if expected_hw is not None:
        h, w = expected_hw
        if cube.shape[0] == h and cube.shape[1] == w:
            return cube
        if cube.shape[1] == h and cube.shape[2] == w:
            return np.transpose(cube, (1, 2, 0))
        if cube.shape[0] == w and cube.shape[1] == h:
            return np.transpose(cube, (1, 0, 2))
    # Default heuristic: spectral axis is usually either largest or smallest when H==W;
    # in standard MATLAB HSI files it is already (H, W, B).
    return cube


def inspect_scene_quality(cube: np.ndarray) -> Dict[str, Any]:
    """Audit finite values, zero-variance bands, value range, and pixel validity."""
    cube64 = np.asarray(cube, dtype=np.float64)
    finite_mask = np.isfinite(cube64)
    valid_pixel_mask = np.all(finite_mask, axis=2)

    if not np.any(valid_pixel_mask):
        raise ValueError("Cube has zero finite pixels.")

    valid_pixels = cube64[valid_pixel_mask]
    band_std = np.std(valid_pixels, axis=0)
    zero_var_bands = np.where(band_std <= 1e-12)[0].tolist()
    valid_bands = np.where(band_std > 1e-12)[0].tolist()

    return {
        "shape": list(cube64.shape),
        "dtype_original": str(cube.dtype),
        "n_nonfinite_values": int(np.size(cube64) - np.sum(finite_mask)),
        "n_invalid_pixels": int(np.sum(~valid_pixel_mask)),
        "zero_var_bands": zero_var_bands,
        "n_valid_bands": len(valid_bands),
        "min": float(np.min(valid_pixels)),
        "max": float(np.max(valid_pixels)),
        "p01": float(np.percentile(valid_pixels, 1)),
        "p99": float(np.percentile(valid_pixels, 99)),
        "has_negative": bool(np.min(valid_pixels) < 0.0),
    }


def load_manifest(manifest_path: Path) -> Dict[str, Any]:
    with manifest_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _resolve_cube_and_gt(entry: Dict[str, Any], repo_root: Path) -> Tuple[np.ndarray, np.ndarray]:
    cube_path = repo_root / entry["cube_path"]
    cube_arrays = load_mat_any(cube_path)
    cube = cube_arrays[entry["cube_key"]]

    gt_path = repo_root / entry["gt_path"]
    gt_arrays = cube_arrays if gt_path == cube_path else load_mat_any(gt_path)
    gt = np.squeeze(gt_arrays[entry["gt_key"]])

    # Optional spatial crop (e.g., standard San Diego 100x100 aircraft ROI)
    crop = entry.get("crop_box")
    if crop is not None:
        r0, r1, c0, c1 = crop
        cube = cube[r0:r1, c0:c1, :]
        if gt.shape[0] != (r1 - r0) or gt.shape[1] != (c1 - c0):
            gt = gt[r0:r1, c0:c1]

    cube = ensure_hwb(cube, expected_hw=(gt.shape[0], gt.shape[1]))
    if cube.shape[:2] != gt.shape[:2]:
        raise ValueError(
            f"Spatial mismatch for {entry['scene_id']}: cube={cube.shape}, gt={gt.shape}"
        )

    # Optional explicit bad-band removal
    remove_bands = entry.get("remove_bands")
    if remove_bands:
        keep = [b for b in range(cube.shape[2]) if b not in set(remove_bands)]
        cube = cube[:, :, keep]

    gt_bin = (gt > 0).astype(np.uint8)
    return np.asarray(cube, dtype=np.float64), gt_bin


def load_scene_for_inference(
    scene_id: str,
    manifest_path: Path,
    repo_root: Path,
) -> SceneData:
    """Load ONLY the hyperspectral cube and metadata for inference/agent reasoning (NO GT)."""
    manifest = load_manifest(manifest_path)
    entry = manifest["scenes"][scene_id]
    cube, _ = _resolve_cube_and_gt(entry, repo_root)

    valid_pixel_mask = np.all(np.isfinite(cube), axis=2)
    valid_pixels = cube[valid_pixel_mask]
    band_std = np.std(valid_pixels, axis=0)
    valid_band_indices = np.where(band_std > 1e-12)[0]
    cube_clean = cube[:, :, valid_band_indices]

    meta_dict = entry.get("metadata", {})
    metadata = SpectralMetadata(
        spectral_axis=meta_dict.get("spectral_axis", "relative_band_order"),
        wavelength_nm_available=bool(meta_dict.get("wavelength_nm_available", False)),
        wavelengths_nm=meta_dict.get("wavelengths_nm"),
        radiometric_calibration=meta_dict.get("radiometric_calibration", "unknown"),
        band_continuity=meta_dict.get("band_continuity", "unknown"),
        normalization=meta_dict.get("normalization", "raw"),
    )

    return SceneData(
        scene_id=scene_id,
        cube=cube_clean,
        valid_pixel_mask=valid_pixel_mask,
        valid_band_indices=valid_band_indices,
        metadata=metadata,
        sha256=entry["cube_sha256"],
    )


def load_gt_for_evaluation(
    scene_id: str,
    manifest_path: Path,
    repo_root: Path,
) -> np.ndarray:
    """Isolated ground-truth loader; MUST only be called by offline evaluation scripts."""
    manifest = load_manifest(manifest_path)
    entry = manifest["scenes"][scene_id]
    _, gt_bin = _resolve_cube_and_gt(entry, repo_root)
    return gt_bin
