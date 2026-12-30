"""The ring around one nucleus in which the transcript polarization index is measured (Methods, "Transcript and
protein polarization"): 0.27-1.08 um outside the segmented nucleus in its median z-plane and the planes directly
above and below.

In every plane the nucleus outline is dilated by NUCLEUS_DILATE_UM (the gap), and the ring is what a further dilation by
SHELL_THICKNESS_UM adds. Both radii are rounded up to whole pixels. Everything is computed in a crop around the nucleus,
and Shell.origin and Shell.z_slab say where that crop sits in the full image.
"""
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import binary_dilation


@dataclass
class Shell:
    """The ring of one nucleus in a crop around it.

    z_slab       the planes used as a slice into the crop
    ring3d_mask  bool [plane, y, x]: the ring in each plane
    ring2d_mask  bool [y, x]: the ring around the outline of all planes together
    centroid_um  (z, y, x) of the nucleus center in um within the crop: the centroid of the dilated outline
    origin       (z, y, x) of the crop's corner in the full image (voxels)
    """

    z_slab: slice
    ring3d_mask: np.ndarray
    ring2d_mask: np.ndarray
    centroid_um: tuple
    origin: tuple


def _disk_footprint(r_px):
    """A disk of radius r_px pixels (at least 1) as a boolean structuring element."""
    r = int(max(1, r_px))
    yy, xx = np.ogrid[-r:r + 1, -r:r + 1]
    return (yy * yy + xx * xx) <= r * r


def build_shell(mask, label, *, z_um, xy_um, shell_thickness_um, nucleus_dilate_um, center_n_slices=3):
    """The ring of nucleus `label` in the label image `mask` [z, y, x] (0 = background). Sizes in um.
    Raises ValueError when the label is not in the mask."""
    label = int(label)
    ring_r_px = int(np.ceil(float(shell_thickness_um) / float(xy_um)))
    dilate_r_px = int(np.ceil(float(nucleus_dilate_um) / float(xy_um)))
    pad = ring_r_px + dilate_r_px

    # crop: the nucleus's box padded sideways by the outer radius of the ring
    zz, yy, xx = np.where(mask == label)
    if zz.size == 0:
        raise ValueError(f"label {label} not present in mask")
    Z, Y, X = mask.shape
    z0, z1 = int(zz.min()), int(zz.max()) + 1
    y0, y1 = max(0, int(yy.min()) - pad), min(Y, int(yy.max()) + pad + 1)
    x0, x1 = max(0, int(xx.min()) - pad), min(X, int(xx.max()) + pad + 1)
    nucleus = mask[z0:z1, y0:y1, x0:x1] == label

    # planes: center_n_slices of the nucleus around its median plane
    z_idx = np.where(nucleus.any(axis=(1, 2)))[0]
    z_mid = int(np.round(np.median(z_idx)))
    n = max(1, int(center_n_slices))
    half = (n - 1) // 2
    z_slab = slice(max(int(z_idx.min()), z_mid - half), min(int(z_idx.max()) + 1, z_mid + n - half))
    planes = nucleus[z_slab]

    disk, gap = _disk_footprint(ring_r_px), _disk_footprint(dilate_r_px)
    ring = np.zeros_like(planes)
    dilated = np.zeros_like(planes)
    for k, outline in enumerate(planes):
        if outline.any():
            dilated[k] = binary_dilation(outline, structure=gap)
            ring[k] = binary_dilation(dilated[k], structure=disk) & ~dilated[k]

    outline = binary_dilation(planes.any(axis=0), structure=gap)
    ring2d = binary_dilation(outline, structure=disk) & ~outline

    zc, yc, xc = np.where(dilated)
    centroid_um = (float(np.mean(zc)) * float(z_um), float(np.mean(yc)) * float(xy_um), float(np.mean(xc)) * float(xy_um))
    return Shell(z_slab=z_slab, ring3d_mask=ring, ring2d_mask=ring2d, centroid_um=centroid_um, origin=(z0, y0, x0))
