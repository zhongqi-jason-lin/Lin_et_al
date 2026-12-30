"""The dashed collagen line of the side views that were not flattened (Figs. 3D and 5A, fig. S3B): one smooth line along the surface of
the collagen and below every basal nucleus.

  surface   per column the first row from the top down where the SHG (smoothed over 1 um down and 3 um across, scaled 0-1) reaches 0.15
            and stays there for 1 um (median over 4 um along x)
  floor     the lowest pixel of the epidermal nuclei of the column (scaled H2B >= 0.5, a nucleus whose top lies above the surface) and
            0.6 um more. With K14 staining (cell_marker) also the lower edge of the stained cells (running maximum over 4 um)
  line      a cubic smoothing spline through the lower of the two, which smooths away bends shorter than about 16 um. Columns where it
            would run above the floor count more and are aimed 0.15 um below the floor, until none is left

Channels are smoothed with a Gaussian of 1 um and scaled 0-1 between their 1st and 99.5th percentiles."""
import numpy as np
from scipy import ndimage as ndi
from scipy.interpolate import make_smoothing_spline

BEND_UM, BELOW_NUCLEI_UM, MARGIN_UM = 16.0, 0.6, 0.15


def scaled(image, sigma):
    smooth = ndi.gaussian_filter(image.astype(float), sigma)
    lo, hi = np.percentile(smooth, [1, 99.5])
    return np.clip((smooth - lo) / (hi - lo), 0, 1)


def collagen_surface(shg, um_per_px):
    bright = scaled(shg, (1.0 / um_per_px, 3.0 / um_per_px)) >= 0.15
    stays = bright.copy()
    for k in range(1, max(1, int(round(1.0 / um_per_px)))):
        stays[:-k] &= bright[k:]
        stays[-k:] = False
    first = np.where(stays.any(0), stays.argmax(0), np.nan).astype(float)
    return ndi.median_filter(first, size=max(1, int(round(4.0 / um_per_px))) | 1, mode="nearest")


def lowest_epidermal(mask, surface, um_per_px):
    """Per column, the lower edge of the connected regions of mask whose top lies above the surface + 1 um in any column (-inf: none)"""
    regions, _ = ndi.label(mask)
    out = np.full(mask.shape[1], -np.inf)
    for i, box in enumerate(ndi.find_objects(regions), 1):
        region = regions[box] == i
        columns, some = np.arange(box[1].start, box[1].stop), region.any(0)
        top = np.where(some, region.argmax(0) + box[0].start, mask.shape[0])
        if (top < surface[columns] + 1.0 / um_per_px).any():
            out[columns] = np.maximum(out[columns], np.where(some, box[0].stop - region[::-1].argmax(0), -np.inf))
    return out


def collagen_line(h2b, shg, um_per_px, cell_marker=None):
    """The line's row in every column of an image (pixel edges from the top)"""
    surface = collagen_surface(shg, um_per_px)
    floor = lowest_epidermal(scaled(h2b, 1.0 / um_per_px) >= 0.5, surface, um_per_px) + BELOW_NUCLEI_UM / um_per_px
    if cell_marker is not None:
        cells = lowest_epidermal(scaled(cell_marker, 1.0 / um_per_px) >= 0.5, surface, um_per_px)
        floor = np.maximum(floor, ndi.maximum_filter1d(cells, size=max(1, int(round(4.0 / um_per_px))) | 1, mode="nearest"))
    x = (np.arange(shg.shape[1]) + 0.5) * um_per_px
    aim, weight = np.maximum(surface, floor), np.ones(len(x))
    for _ in range(60):
        line = make_smoothing_spline(x, aim, w=weight, lam=(BEND_UM / (2 * np.pi)) ** 4 / um_per_px)(x)
        above = line < floor - 0.05 / um_per_px
        if not above.any():
            break
        weight[above] *= 4.0
        aim[above] = floor[above] + MARGIN_UM / um_per_px
    return np.clip(np.maximum(line, floor), 0, shg.shape[0])
