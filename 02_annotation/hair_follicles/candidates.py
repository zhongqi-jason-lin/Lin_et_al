#!/usr/bin/env python
"""Hair follicles (step 1): candidate outlines from the flattened SHG image as the starting point of the manual drawing.

    python candidates.py <mouse>/hpc_analysis

For every field and visit, <stem>_follicle_data.npz: mip (the maximum of the SHG channel from the collagen to 2 slices below it),
labels, mask and centroids of the candidates. A candidate is a dark, round gap in the collagen of 700-8000 um2.
"""
import sys
from pathlib import Path

import numpy as np
import tifffile
from scipy.ndimage import binary_fill_holes, gaussian_filter, label as ndi_label
from skimage.filters import threshold_niblack
from skimage.measure import regionprops
from skimage.morphology import binary_closing, binary_opening, disk

UM_PER_PX = 0.27
SLICES_BELOW = 2                              # of the collagen for the projection
SMOOTH_PX = 4.0
WINDOW_PX, WINDOW_K = 251, 0.4                # local threshold (Niblack): window and number of standard deviations below its mean
FLOOR_PCT = 10                                # and darker than this percentile of the image
OPEN_PX, CLOSE_PX = 3, 5
AREA_UM2 = (700.0, 8000.0)
CIRCULARITY_MIN = 0.45                        # 4 pi area / perimeter^2


def circularity(area, perimeter):
    return 4.0 * np.pi * area / (perimeter ** 2)


def _mirrored(rp, labeled):
    """(circularity, area) of a candidate cut by the image's edge after it is completed by its mirror image there."""
    minr, minc, maxr, maxc = rp.bbox
    Y, X = labeled.shape
    crop = labeled[minr:maxr, minc:maxc] == rp.label
    top, bottom, left, right = minr <= 0, maxr >= Y, minc <= 0, maxc >= X
    if top and not bottom:
        crop = np.vstack([crop[::-1, :], crop])
    elif bottom and not top:
        crop = np.vstack([crop, crop[::-1, :]])
    if left and not right:
        crop = np.hstack([crop[:, ::-1], crop])
    elif right and not left:
        crop = np.hstack([crop, crop[:, ::-1]])
    biggest = max(regionprops(ndi_label(crop)[0]), key=lambda p: p.area)
    if biggest.perimeter < 1:
        return 0.0, rp.area
    return circularity(biggest.area, biggest.perimeter), biggest.area


def follicle_candidates(flat, z_ref):
    """{mip, mask, labels, centroids} of one flattened stack (Z, C, Y, X; SHG first). z_ref: the slice of the collagen."""
    z = int(round(z_ref))
    mip = flat[max(0, z):min(flat.shape[0], z + SLICES_BELOW + 1), 0].astype(np.float32).max(axis=0)
    smooth = gaussian_filter(mip, sigma=SMOOTH_PX)
    gap = (smooth < threshold_niblack(smooth, window_size=WINDOW_PX, k=WINDOW_K)) & (smooth < np.percentile(smooth[smooth > 0], FLOOR_PCT))
    gap = binary_closing(binary_opening(gap, footprint=disk(OPEN_PX)), footprint=disk(CLOSE_PX))
    labeled, _ = ndi_label(binary_fill_holes(gap))
    lo, hi = (a / UM_PER_PX ** 2 for a in AREA_UM2)
    kept = []
    for rp in regionprops(labeled):
        area, circ = rp.area, circularity(rp.area, rp.perimeter) if rp.perimeter > 1 else 0.0
        minr, minc, maxr, maxc = rp.bbox
        if minr <= 0 or minc <= 0 or maxr >= labeled.shape[0] or maxc >= labeled.shape[1]:
            mirrored_circ, area = _mirrored(rp, labeled)
            circ = max(circ, mirrored_circ)
        if lo <= area <= hi and rp.perimeter >= 1 and circ >= CIRCULARITY_MIN:
            kept.append(rp)
    labels = np.where(np.isin(labeled, [rp.label for rp in kept]), labeled, 0)
    return {"mip": mip, "mask": labels > 0, "labels": labels,
            "centroids": np.array([rp.centroid for rp in kept]) if kept else np.empty((0, 2))}


def main(hpc_analysis):
    for flat in sorted(Path(hpc_analysis).glob("*/*/*_flat_p3.tif")):
        out = flat.with_name(flat.name.replace("_flat_p3.tif", "_follicle_data.npz"))
        if out.exists():
            print("exists and is left as it is:", out.name)
            continue
        z_ref = float(np.median(np.load(flat.with_name(flat.name.replace("_flat_p3.tif", "_z_p3.npy")))))
        found = follicle_candidates(tifffile.imread(flat), z_ref)
        np.savez_compressed(out, **found)
        print(out.name, len(found["centroids"]), "candidates")


if __name__ == "__main__":
    main(sys.argv[1])
