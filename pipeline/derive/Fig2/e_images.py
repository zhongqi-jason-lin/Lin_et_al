"""Fig. 2E: the basal stem cell layer of one field at 0, 12, 24 h and 7 days (K10MS2 mouse 7, field ROI2) in a tile of 254 x 254 px
whose place in each visit's registered stack is TILES.

A nucleus is shown when it is basal (at most 8.5 um above the collagen) and at least 60 % of its volume lies in the planes 0 to 8.5 um above
the collagen. Per visit:
  Fig2E_image_<visit>.png    maximum of these planes inside the nuclei shown: H2B in magenta and MCP-GFP in green displayed linearly
                             (DISPLAY)
  Fig2E_nuclei_<visit>.npz   map: the nuclei shown from below by label. Those with a transcription site lie in front, then the lowest;
                             f<label>: the outline of each nucleus with a site
and Fig2E_sites.csv: the transcription sites of the nuclei shown (tile px).
Needs pyarrow and about 6 GB. Minutes."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from PIL import Image
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import nuclei  # noqa: E402
from common.paths import K10MS2, inp, inputs, out  # noqa: E402

MOUSE, FIELD = f"snapshot/WT_revisits/{K10MS2[7].folder}", "ROI2"
FOLDER = f"{MOUSE}/hpc_analysis/{FIELD}"
SIZE, BASAL_UM, SHARE = 254, 8.5, 0.6
MCP, H2B = 1, 2                                                  # channels of the stacks
# turn (degrees), scale and center (x, y; px) of the tile in the stack
TILES = {"0h": (-5.021448714545903, 1.0002601240962867, 608.1718158717931, 670.3637375193291),
         "12h": (-5.008780849215574, 0.999627024264236, 608.1921417443257, 668.3311678104078),
         "24h": (-7.201093190378222, 1.0060825366167947, 612.4965063593883, 674.7478416654578),
         "168h": (-5.182768473322076, 1.0024443011286674, 615.7089563270915, 679.8238366404212)}
# red, green and blue level = slope x intensity + offset
DISPLAY = {"0h": ((0.03194498647556777, -12.475403862389085), (0.08095621445704346, -99.75125544605811), (0.03194498647556777, -12.475403862389085)),
           "12h": ((0.030979598174266463, -10.038212589585164), (0.07189496233132996, -79.6912814906994), (0.030757832077308544, -1.6974228724476412)),
           "24h": ((0.038975159416626146, -11.96472688996104), (0.06305263576925418, -42.16207014651863), (0.03873116094785973, -6.536953921402777)),
           "168h": ((0.03206309416301248, -14.649622625405872), (0.05280309622204214, -62.407073385828326), (0.03206309416301248, -14.649622625405872))}
OUTPUTS = [
    'images/E/Fig2E_sites.csv',
    'images/E/Fig2E_image_0h.png',
    'images/E/Fig2E_image_12h.png',
    'images/E/Fig2E_image_24h.png',
    'images/E/Fig2E_image_168h.png',
    'images/E/Fig2E_nuclei_0h.npz',
    'images/E/Fig2E_nuclei_12h.npz',
    'images/E/Fig2E_nuclei_24h.npz',
    'images/E/Fig2E_nuclei_168h.npz',
]


def to_stack(tile, xy):
    """Tile px -> px of the stack"""
    turn, scale, cx, cy = tile
    c, s = np.cos(np.radians(turn)), np.sin(np.radians(turn))
    d = xy - (SIZE - 1) / 2
    return np.c_[cx + scale * (c * d[:, 0] - s * d[:, 1]), cy + scale * (s * d[:, 0] + c * d[:, 1])]


def to_tile(tile, xy):
    turn, scale, cx, cy = tile
    c, s = np.cos(np.radians(turn)), np.sin(np.radians(turn))
    d = (xy - [cx, cy]) / scale
    return np.c_[c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]] + (SIZE - 1) / 2


def registration(moving, fixed):
    """Scale and rotation of the least-squares similarity between two sets of points"""
    a, b = moving - moving.mean(0), fixed - fixed.mean(0)
    u, s, vt = np.linalg.svd(b.T @ a)
    flip = np.array([1, np.sign(np.linalg.det(u @ vt))])
    return (s * flip).sum() / (a ** 2).sum(), u @ np.diag(flip) @ vt


def closed(mask):
    return ndi.binary_fill_holes(ndi.binary_closing(np.pad(mask, 2)))[2:-2, 2:-2] | mask


def visit_images(visit):
    """(image, map of the nuclei, {label: outline}, sites) of a visit"""
    tile = TILES[visit]
    v, u = np.mgrid[:SIZE, :SIZE]
    x, y = to_stack(tile, np.c_[u.ravel(), v.ravel()].astype(float)).T

    def cut(planes, order):
        return np.stack([ndi.map_coordinates(p, [y, x], order=order).reshape(SIZE, SIZE) for p in planes])
    cells = nuclei.table(MOUSE, FIELD, visit)
    cells = cells.set_index(cells["label"].astype(int))
    height = cells["distance_above_collagen_um"].astype(float)
    active = cells["is_active_in_observed_region"].astype(bool)

    masks = tifffile.imread(sorted(inputs(f"{FOLDER}/{visit}/*_flat_refined_matched_nucleus_masks_filtered.tif"))[0])
    per_plane, bottom = np.polyfit(cells["matched_centroid_z_vox"].astype(float), height, 1)
    of_plane = per_plane * np.arange(len(masks)) + bottom
    planes = np.flatnonzero((of_plane >= -1e-6) & (of_plane <= BASAL_UM + 1e-6))
    basal = slice(planes[0], planes[-1] + 1)
    size = np.bincount(masks.ravel())
    inside = np.bincount(masks[basal].ravel(), minlength=len(size))
    labels = cut(masks, 0)
    shown = [q for q in np.unique(labels) if q and q in cells.index and height[q] <= BASAL_UM and inside[q] / size[q] >= SHARE]
    outline = {q: closed((labels == q).any(0)) for q in shown}
    seen = np.zeros((SIZE, SIZE), np.uint16)
    for q in sorted(shown, key=lambda q: (active[q], -height[q])):
        seen[outline[q]] = q

    with tifffile.TiffFile(inp(f"{FOLDER}/registered/ROI2_crop_{visit}_p3.tif")) as f:
        channels = f.series[0].shape[1]
        light = {c: cut([f.pages[k * channels + c].asarray() for k in range(basal.start, basal.stop)], 1).astype(float) for c in (MCP, H2B)}
    of_shown = np.isin(labels[basal], shown)
    light = {c: np.where(of_shown, planes, 0).max(0) for c, planes in light.items()}
    image = np.dstack([np.clip(light[c] * slope + offset, 0, 255) for c, (slope, offset) in zip((H2B, MCP, H2B), DISPLAY[visit])]).astype(np.uint8)
    image[seen == 0] = 0

    native, matched = (cells[[f"{kind}_centroid_x_vox", f"{kind}_centroid_y_vox"]].to_numpy(float) for kind in ("native", "matched"))
    scale, turn = registration(native, matched)
    site = matched + scale * (turn @ (cells[["native_active_x_vox", "native_active_y_vox"]].to_numpy(float) - native).T).T
    sites = pd.DataFrame(to_tile(tile, site), columns=["x", "y"], index=cells.index)[active & cells.index.isin(shown)].round(4)
    sites = sites[sites["x"].between(-0.5, SIZE - 0.5) & sites["y"].between(-0.5, SIZE - 0.5)]
    return image, seen, {q: outline[q] for q in sorted(sites.index)}, sites.rename_axis("label").reset_index()


def main(out_dir):
    tables = []
    for visit in TILES:
        image, seen, outlines, sites = visit_images(visit)
        Image.fromarray(image).save(out(out_dir, f"images/E/Fig2E_image_{visit}.png"))
        np.savez_compressed(out(out_dir, f"images/E/Fig2E_nuclei_{visit}.npz"), map=seen, **{f"f{q}": o for q, o in outlines.items()})
        tables.append(sites.assign(visit=visit)[["visit", "label", "x", "y"]])
    pd.concat(tables).to_csv(out(out_dir, "images/E/Fig2E_sites.csv"), index=False)


if __name__ == "__main__":
    main(sys.argv[1])
