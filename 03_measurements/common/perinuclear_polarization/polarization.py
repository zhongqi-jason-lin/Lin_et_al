"""Polarization index (PI) of the K10 transcripts around one nucleus (Methods, "Transcript and protein polarization").

The PI is the length of the intensity-weighted mean of the unit vectors that point from the nucleus center to the voxels
of the ring around it: R = sum(direction x weight) / sum(weight), PI = |R|. It is 0 when the signal is even all
around and approaches 1 when all of it lies on one side. A cell is called polarized when its PI exceeds 0.224.
"""
import numpy as np

import perinuclear_polarization as pp
from perinuclear_polarization.background import SUB_BASELINE_C0, subtract_background, territory_background
from perinuclear_polarization.geometry import build_shell


def ring_directions(shell, *, xy_um, z_um):
    """(voxel indices of the ring in the crop (z, y, x), unit vectors (x, y, z) from the nucleus center to them)."""
    rz, ry, rx = np.where(shell.ring3d_mask)
    cz, cy, cx = shell.centroid_um
    d = np.column_stack([rx * xy_um - cx, ry * xy_um - cy, rz * z_um - cz])
    r = np.sqrt(d[:, 0] ** 2 + d[:, 1] ** 2 + d[:, 2] ** 2)
    ok = r > 0
    return (rz[ok], ry[ok], rx[ok]), d[ok] / r[ok, None]


def polarization_index(shell, weight, *, xy_um, z_um):
    """PI of one nucleus. weight = MCP-GFP minus background in the crop of the ring (background.py) in the shape of
    shell.ring3d_mask. None when the ring holds no signal in the planes themselves or in their maximum projection around the
    outline of all planes together."""
    if not weight.max(axis=0)[shell.ring2d_mask].sum() > 0:
        return None
    voxels, direction = ring_directions(shell, xy_um=xy_um, z_um=z_um)
    w = weight.astype(np.float32)[voxels].astype(np.float64)
    if not w.sum() > 0:
        return None
    return float(np.linalg.norm([np.sum(direction[:, k] * w) / w.sum() for k in range(3)]))


def crop_of(vol, shell):
    """vol [z, y, x] cut to the crop of the ring. vol and the label image have the same shape, so the crop lies inside it."""
    z0, y0, x0 = shell.origin
    z0 += shell.z_slab.start
    n, h, w = shell.ring3d_mask.shape
    return vol[z0:z0 + n, y0:y0 + h, x0:x0 + w]


def pi_of_nucleus(label, mask, mcp, territory_map):
    """PI of nucleus `label`. mask = the label image, mcp = the MCP-GFP volume. Both are [z, y, x] in the frame of the field.
    None when the label is missing or its ring holds no signal."""
    try:
        shell = build_shell(mask, int(label), z_um=pp.Z_UM, xy_um=pp.XY_UM, shell_thickness_um=pp.SHELL_THICKNESS_UM,
                            nucleus_dilate_um=pp.NUCLEUS_DILATE_UM, center_n_slices=pp.CENTER_N_SLICES)
    except (ValueError, IndexError):
        return None
    bg = territory_background(mcp, mask, int(label), territory_map)
    if np.isnan(bg):
        bg = SUB_BASELINE_C0
    return polarization_index(shell, subtract_background(crop_of(mcp, shell), bg), xy_um=pp.XY_UM, z_um=pp.Z_UM)
