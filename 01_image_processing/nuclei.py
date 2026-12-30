"""The nuclei: segmentation with Cellpose and shape measurements."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import convolve
from skimage.measure import marching_cubes, mesh_surface_area, regionprops
from skimage.morphology import ball

from stack import DXY_UM, DZ_UM


def resolve_model_path(model_dir: Path) -> Path:
    """The Cellpose model file: the given file, or the first one in the given folder."""
    if model_dir.is_file():
        return model_dir
    if model_dir.is_dir():
        weights = sorted(
            p for p in model_dir.iterdir() if p.suffix in {".pt", ".pth", ".npy"}
        )
        if not weights:
            raise FileNotFoundError(f"No .pt/.pth/.npy weights in {model_dir}")
        return weights[0]
    raise FileNotFoundError(f"Model path not found: {model_dir}")


def load_model(model_dir):
    """The Cellpose-SAM model on the GPU. (cellpose is imported here: only the segmentation needs it.)"""
    from cellpose import models
    return models.CellposeModel(gpu=True, pretrained_model=str(resolve_model_path(Path(model_dir))))


def segment_nuclei(model, stack):
    """3D nucleus masks (Z, Y, X) of an H2B stack."""
    masks, _flows, _styles = model.eval(
        stack, do_3D=True, z_axis=0, channels=[0, 0], diameter=None, min_size=0, anisotropy=DZ_UM / DXY_UM, flow3D_smooth=1.0,
        progress=True)
    return masks.astype(np.uint16)


def _surface_area(mask_crop):
    """Surface area (um2) of one nucleus: a mesh around its mask smoothed with a 3x3x3 ball."""
    kernel = ball(1).astype(np.float32)
    smoothed = convolve(np.pad(mask_crop, 2, mode="constant", constant_values=0), weights=kernel) / kernel.sum()
    try:
        verts, faces, _, _ = marching_cubes(smoothed, level=0.5, spacing=(DZ_UM, DXY_UM, DXY_UM))
        return mesh_surface_area(verts, faces)
    except (ValueError, RuntimeError):
        return np.nan


def shape_features(mask_zyx, labels):
    """The shape of the given nuclei of a mask (Z, Y, X) with one row per label.

    sphericity (from surface area and volume), aspect_ratio (longest by shortest principal axis), pc2_sd_um (twice the SD along the
    middle axis), tilt_angle_deg (the long axis from the collagen plane, 0 flat to 90 upright), solidity (volume by convex hull)."""
    props = regionprops(mask_zyx.astype(np.int32))
    label_set = set(labels)
    records = []

    for p in props:
        if p.label not in label_set:
            continue

        coords = p.coords.astype(np.float64)
        # Convert to physical coordinates
        phys = coords.copy()
        phys[:, 0] *= DZ_UM
        phys[:, 1] *= DXY_UM
        phys[:, 2] *= DXY_UM

        n_voxels = len(phys)
        vol = n_voxels * DXY_UM * DXY_UM * DZ_UM

        # PCA on physical coordinates for shape descriptors
        centered = phys - phys.mean(axis=0)
        cov = np.cov(centered, rowvar=False)
        try:
            eigenvalues, eigenvectors = np.linalg.eigh(cov)
        except np.linalg.LinAlgError:
            records.append({
                "label": p.label, "sphericity": np.nan,
                "aspect_ratio": np.nan, "pc2_sd_um": np.nan,
                "tilt_angle_deg": np.nan, "solidity": np.nan,
            })
            continue
        order = np.argsort(eigenvalues)[::-1]
        eigenvalues = np.maximum(eigenvalues[order], 0.0)
        eigenvectors = eigenvectors[:, order]
        lam1, lam2, lam3 = eigenvalues

        # Aspect ratio = sqrt(lambda1/lambda3)
        aspect_ratio = np.sqrt(lam1 / lam3) if lam3 > 0 else np.nan

        # Mid axis length
        pc2_sd_um = 2.0 * np.sqrt(lam2) if lam2 > 0 else 0.0

        # Tilt angle: angle between major axis and collagen (XY) plane
        # 0 = parallel to collagen, 90 = perpendicular (columnar)
        major_vec = eigenvectors[:, 0]
        cos_z = abs(major_vec[0])
        tilt_angle_deg = np.degrees(np.arcsin(np.clip(cos_z, 0, 1)))

        # Solidity = volume / convex hull volume
        try:
            convex_vol = p.convex_area * DXY_UM * DXY_UM * DZ_UM
            solidity = vol / convex_vol if convex_vol > 0 else np.nan
        except (AttributeError, ValueError):
            solidity = np.nan

        # Surface area for sphericity
        bbox = p.bbox
        crop = (mask_zyx[bbox[0]:bbox[3], bbox[1]:bbox[4], bbox[2]:bbox[5]]
                == p.label).astype(np.float32)
        sa = _surface_area(crop)

        # Sphericity = (pi^(1/3) * (6V)^(2/3)) / A
        if np.isfinite(sa) and sa > 0:
            sphericity = (np.pi ** (1.0/3.0) * (6.0 * vol) ** (2.0/3.0)) / sa
            sphericity = min(sphericity, 1.0)
        else:
            sphericity = np.nan

        records.append({
            "label": p.label,
            "sphericity": sphericity,
            "aspect_ratio": aspect_ratio,
            "pc2_sd_um": pc2_sd_um,
            "tilt_angle_deg": tilt_angle_deg,
            "solidity": solidity,
        })

    return pd.DataFrame(records) if records else pd.DataFrame(
        columns=["label", "sphericity", "aspect_ratio", "pc2_sd_um",
                 "tilt_angle_deg", "solidity"])
