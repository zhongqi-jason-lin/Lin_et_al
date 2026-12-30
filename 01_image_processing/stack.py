"""The image stacks: voxel size, channels, and flattening onto the collagen."""
from pathlib import Path

import numpy as np

DZ_UM, DXY_UM = 0.50, 0.27                    # voxel size (um)
N_CHANNELS = 3
CH_SHG, CH_MCP, CH_NUC = 0, 1, 2              # channel order: second harmonic (collagen), reporter, H2B


def atomic_npy_save(path: Path, data: np.ndarray):
    """Write a .npy file under a temporary name first, so that a stopped run leaves no half file."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(str(tmp), "wb") as f:
        np.save(f, data)
    tmp.rename(path)


def column_shifts(z_surface, z_ref):
    """How many slices each column moves down so that its collagen lies at round(z_ref). Halves round to even."""
    return int(round(z_ref)) - np.rint(z_surface).astype(np.int32)


def flatten_volume(vol, z_surface, z_ref):
    """A stack (Z, C, Y, X) with every column moved by whole slices so that the collagen lies at one height. Slices without data
    are 0. No intensity is changed."""
    Z, C, Y, X = vol.shape
    shifts = column_shifts(z_surface, z_ref).ravel()
    src, out = vol.reshape(Z, C, Y * X), np.zeros((Z, C, Y * X), dtype=vol.dtype)
    for s in np.unique(shifts):
        cols = np.where(shifts == s)[0]
        if 0 <= s < Z:
            out[s:, :, cols] = src[:Z - s][:, :, cols]
        elif -Z < s < 0:
            out[:Z + s, :, cols] = src[-s:][:, :, cols]
    return out.reshape(Z, C, Y, X)
