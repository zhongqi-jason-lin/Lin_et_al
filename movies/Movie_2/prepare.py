"""The inputs of movie2.py: the field of Fig. 1 B (K10MS2 mouse 1, 0-h visit) from the image pipeline's output.

    python prepare.py <data_root> <out_dir>

  window.npy      the recorded SHG and K14-H2BmCh in the block shown in 3D and 12 um around it from the top to 8 um below the collagen
  sites.npy       MCP-GFP of the whole field as the pipeline calls transcription sites on it: median filter 2 x 2 x 2 and 0 outside the nuclei
  masks.npy       the whole field's nuclear masks
  cells.csv       the cells of this field that Fig. 2E′ and F count with the site of each transcribing cell (um from the block's middle and from the
                  collagen)
  geometry.json   where block and window lie, one color per nucleus, the plane of the side view, and the last view"""
import colorsys
import json
import os
import sys
from pathlib import Path

import numpy as np
import tifffile
from scipy import ndimage as ndi

sys.path[:0] = [str(Path(__file__).resolve().parents[2] / d) for d in ("01_image_processing", "code")]
os.environ["LIN_DATA_ROOT"] = sys.argv[1] if len(sys.argv) > 1 else ""       # where the names of the mice are looked up
from cell_stats import loader, schema  # noqa: E402
from lab_names import K10MS2  # noqa: E402

MOUSE, FIELD, VISIT = K10MS2[1].folder, "ROI2", "0h"
UM, DZ = 0.27, 0.5
BLOCK = (430, 180, 333)                                                 # x0, y0, side (px): 90 um around Fig. 1 B's section
MARGIN = 44                                                             # px, so the nuclei at the block's edge are whole


def in_window(a, window):
    x0, y0, n = window
    return a[..., y0:y0 + n, x0:x0 + n]


def cielab(rgb):
    c = np.asarray(rgb, float)
    c = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    xyz = c @ np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]]).T
    xyz = xyz / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.array([116 * f[1] - 16, 500 * (f[0] - f[1]), 200 * (f[1] - f[2])])


def nucleus_colors(masks):
    """One muted color per nucleus. Neighbors (touching, or centers less than 13 um apart) should differ by at least 28 in CIELAB: while a nucleus
    is closer than that to a neighbor, it swaps its color with the nucleus that helps most."""
    labels = np.unique(masks)
    labels = labels[labels > 0]
    rng, color = np.random.default_rng(1), {}
    for i, n in enumerate(rng.permutation(labels)):
        saturation, value = rng.uniform(0.35, 0.72), rng.uniform(0.62, 0.95)
        color[int(n)] = [round(c, 4) for c in colorsys.hsv_to_rgb((i * 0.61803398875) % 1.0, saturation, value)]
    labels = [int(n) for n in labels]
    centers = np.array(ndi.center_of_mass(masks > 0, masks, labels)) * [DZ, UM, UM]
    near = {n: set() for n in labels}
    for i, j in zip(*np.nonzero(((centers[:, None, :] - centers[None, :, :]) ** 2).sum(-1) < 13.0 ** 2)):
        if i != j:
            near[labels[i]].add(labels[j])
    for axis in range(3):
        a, b = np.moveaxis(masks, axis, 0)[1:].ravel(), np.moveaxis(masks, axis, 0)[:-1].ravel()
        touch = (a > 0) & (b > 0) & (a != b)
        for p, q in set(map(tuple, np.c_[a[touch], b[touch]].tolist())):
            near[p].add(q)
            near[q].add(p)
    seen = {n: cielab(color[n]) for n in labels}

    def difference(n):
        return min((float(np.linalg.norm(seen[n] - seen[q])) for q in near[n]), default=99.0)

    def swap(d, n, m):
        d[n], d[m] = d[m], d[n]
    for _ in range(6):
        for n in [n for n in labels if difference(n) < 28.0]:
            before = difference(n)
            if before >= 28.0:
                continue
            best, partner = before, None
            for m in labels:
                if m == n or m in near[n]:
                    continue
                partner_before = difference(m)
                swap(seen, n, m)
                after = min(difference(n), difference(m))
                swap(seen, n, m)
                if after > best and after >= min(before, partner_before):
                    best, partner = after, m
                    if after >= 28.0:
                        break
            if partner is not None:
                swap(seen, n, partner)
                swap(color, n, partner)
    return color


def side_plane(masks, half):
    """The x-z plane (a row of the window) and the middle of the 60 um side view in it, where most nuclei touch each other."""
    middle = (masks.shape[-1] - 1) / 2
    x, best = (np.arange(masks.shape[-1]) - middle) * UM, None
    for row in range(int(middle - half / UM) + 10, int(middle + half / UM) - 10, 2):
        for at in np.arange(-15.0, 15.01, 1.0):
            p, pairs = masks[:, row, :][:, np.abs(x - at) <= 30.0], set()
            for a, b in ((p[:, 1:], p[:, :-1]), (p[1:, :], p[:-1, :])):
                e = (a != b) & (a > 0) & (b > 0)
                pairs |= set(zip(np.minimum(a[e], b[e]).tolist(), np.maximum(a[e], b[e]).tolist()))
            if best is None or len(pairs) > best[0]:
                best = len(pairs), row, float(at)
    return dict(row=best[1], x_um=best[2])


def last_view(cells, half, field):
    """The largest rectangle around the block that keeps 3 um away from hair-follicle nuclei and from nuclei that were not found at all visits."""
    avoid = cells.loc[cells.avoid, ["x", "y"]].to_numpy()
    (fx0, fx1), (fy0, fy1) = field
    best = None
    for x0 in np.arange(np.ceil(fx0), -half + 1, 1.0):
        for x1 in np.arange(half, np.floor(fx1) + 1, 1.0):
            y = avoid[(avoid[:, 0] >= x0 - 3.0) & (avoid[:, 0] <= x1 + 3.0), 1]
            above, below = y[y < 0], y[y >= 0]
            y0 = max(above.max() + 3.0 if len(above) else fy0, fy0)
            y1 = min(below.min() - 3.0 if len(below) else fy1, fy1)
            if y0 > -half or y1 < half:
                continue
            if best is None or (x1 - x0) * (y1 - y0) > best[0]:
                best = (x1 - x0) * (y1 - y0), float(x0), float(x1), float(y0), float(y1)
    return dict(x=best[1:3], y=best[3:5])


def main(root, out):
    folder, out = Path(root) / f"snapshot/WT_revisits/{MOUSE}/hpc_analysis", Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (stack,), (masks,), (surface,) = (list((folder / FIELD / VISIT).glob(p))
                                      for p in ("*_flat_p3.tif", "*_toseg_nucleus_flattened_masks_p3.tif", "*_z_p3.npy"))
    stack, masks, collagen = tifffile.imread(stack), tifffile.imread(masks), float(np.nanmedian(np.load(surface)))        # z, channel, y, x
    planes = min(len(stack), int(np.ceil(collagen + 8.0 / DZ)) + 1)
    window, half = (BLOCK[0] - MARGIN, BLOCK[1] - MARGIN, BLOCK[2] + 2 * MARGIN), BLOCK[2] * UM / 2
    middle = [BLOCK[0] + (BLOCK[2] - 1) / 2, BLOCK[1] + (BLOCK[2] - 1) / 2]
    np.save(out / "window.npy", in_window(stack[:planes, [0, 2]], window))
    sites = ndi.median_filter(stack[:, 1], size=(2, 2, 2), mode="nearest")
    sites[masks <= 0] = 0
    np.save(out / "sites.npy", sites[:planes + 1])
    np.save(out / "masks.npy", masks[:planes + 1].astype(np.int32))

    key = (MOUSE, FIELD, VISIT)
    cells, _ = loader.load_commit(schema.PRODUCT_NATIVE, key, str(folder))
    matched = loader.load_commit(schema.PRODUCT_MATCHED, key, str(folder), include_rejected=True)[0].set_index("label")
    for name, columns in (("", "native_centroid_{}_vox"), ("site_", "native_active_{}_vox")):
        for axis, zero in zip("xy", middle):
            cells[name + axis] = (cells[columns.format(axis)] - zero) * UM
        cells[name + "z"] = (collagen - cells[columns.format("z")]) * DZ
    counted = matched[matched.passes_matched_selection]
    cells["transcribing"] = cells.label.isin(counted.index[counted.is_active_in_observed_region])
    follicle = ~cells.label.map(matched.passes_valid_ife).fillna(False).astype(bool)
    cells["avoid"] = ~cells.label.isin(matched.index) | follicle
    size = masks.shape[-1]
    view = last_view(cells, half, [((-0.5 - m) * UM, (size - 0.5 - m) * UM) for m in middle])
    cells = cells[cells.label.isin(counted.index)]
    cells[["label", "x", "y", "z", "transcribing", "site_x", "site_y", "site_z"]].to_csv(out / "cells.csv", index=False)
    in_block = cells.label[(cells.x.abs() <= half) & (cells.y.abs() <= half)]
    seen = in_window(masks[:planes], window)
    json.dump(dict(collagen_plane=collagen, block_half_um=half, margin_um=MARGIN * UM, window_px=window, block_middle_px=middle, last_view=view,
                   side_view=side_plane(np.where(np.isin(seen, in_block), seen, 0), half), colors=nucleus_colors(seen)),
              open(out / "geometry.json", "w"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:3])
