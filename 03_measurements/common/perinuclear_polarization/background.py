"""Local background of the transcript polarization index (Methods, "Transcript and protein polarization"): the median
MCP-GFP of the nucleus-free space 1-3 um from the nucleus that is closer to this nucleus than to any other. It is
subtracted from the ring, and negative values are set to 0.

compute_territory_map is called once per field and territory_background once per nucleus. Volumes are indexed [z, y, x],
distances are in um.
"""
from typing import NamedTuple

import numpy as np
from scipy.ndimage import binary_dilation, distance_transform_edt

from perinuclear_polarization import SHELL_THICKNESS_UM

SUB_BASELINE_C0 = 950.0      # background (gray values) for a nucleus that has no voxel to measure it from


class TerritoryMap(NamedTuple):
    """Per voxel of a field: territory = the label of the nearest nucleus, dist = the distance to it (um),
    near_nucleus = within SHELL_THICKNESS_UM of any nucleus."""

    territory: np.ndarray
    dist: np.ndarray
    near_nucleus: np.ndarray


def compute_territory_map(mask, *, xy_um, z_um):
    """The TerritoryMap of a label image (0 = background)."""
    dist, (iz, iy, ix) = distance_transform_edt(mask == 0, sampling=(float(z_um), float(xy_um), float(xy_um)),
                                                return_distances=True, return_indices=True)
    territory = mask[iz, iy, ix]
    del iz, iy, ix
    # an ellipsoid of SHELL_THICKNESS_UM with its half-axes rounded up to whole voxels
    rz, r = int(np.ceil(SHELL_THICKNESS_UM / z_um)), int(np.ceil(SHELL_THICKNESS_UM / xy_um))
    zz, yy, xx = np.ogrid[-rz:rz + 1, -r:r + 1, -r:r + 1]
    ball = (zz / rz) ** 2 + (yy / r) ** 2 + (xx / r) ** 2 <= 1.0
    return TerritoryMap(territory, dist, binary_dilation(mask > 0, structure=ball))


def territory_background(vol, mask, label, territory_map, *, ring_um=(1.0, 3.0)):
    """The background of nucleus `label`: the median of vol over the voxels outside all nuclei whose nearest nucleus is this
    one, more than ring_um[0] and at most ring_um[1] um from it, and not within SHELL_THICKNESS_UM of any nucleus.
    NaN when there is no such voxel."""
    t = territory_map
    use = ((t.territory == int(label)) & (mask == 0) & (t.dist > ring_um[0]) & (t.dist <= ring_um[1]) & ~t.near_nucleus)
    return float(np.median(vol[use].astype(np.float64))) if use.any() else float("nan")


def subtract_background(field, bg):
    """field - bg with negative values set to 0."""
    return np.clip(np.asarray(field, dtype=np.float64) - float(bg), 0.0, None)
