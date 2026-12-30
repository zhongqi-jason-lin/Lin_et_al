"""Images of Fig. S3F: the ablated region of K10MS2 mouse 10 at 0 and 24 h from above (S3F_top_view_<visit>.png) and from the side
(S3F_side_view_<visit>.png). The images are 50 um wide around the ablation center.

Nuclei outside the region are magenta at 0.55 of their brightness and collagen is blue (side views). The nuclei of the region (selected manually,
_region.py) are cyan when suprabasal (more than 0.40 of the field's thickness above the collagen) and white when basal, gray when the
table does not hold them. The top views show the suprabasal ones only. Display ranges: the 1st to the 98.5th percentile of the side view at 0 h.
Heights: 24 um above to 4 um below the collagen, which is taken from the selected nuclei (the median of their plane plus their height).
Top views: maximum over the heights across 34 um of the field. Side views: maximum over a 20-um slab through the center.
S3F_tiles.json: the sizes and places of these views."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from PIL import Image

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
import _region as rg  # noqa: E402
from common import ablation as A  # noqa: E402
from common.paths import K10MS2, inp, out  # noqa: E402

OUTPUTS = ["images/F/S3F_top_view_0h.png", "images/F/S3F_side_view_0h.png", "images/F/S3F_top_view_24h.png", "images/F/S3F_side_view_24h.png",
           "images/F/S3F_tiles.json"]
ANN = "downstream/paper_inputs/ablation_center_annotation"
STACKS = "working_files/ablation_center_annotation/scout/shipped"     # the flattened stacks (channel 0 = collagen)
MOUSE, STEM = K10MS2[10].folder, f"WT_K10_single_EDU_ablation__{K10MS2[10].stem}"
HALF_PX, SLAB_HALF_PX = round(25.0 / rg.XY_UM), round(10.0 / rg.XY_UM)
TOP_UM, BELOW_UM, TOP_VIEW_UM = 24.0, 4.0, 34.0
COLORS = {"basal": np.array([0.92, 0.92, 0.92]), "not found": np.array([0.55, 0.55, 0.55]), "suprabasal": np.array([0.0, 0.85, 1.0])}
OUTSIDE = 0.55
SIDE_VIEW_ASPECT = 42 / 86                                              # height / width of the side views on the page


def visit_files(visit):
    """The flattened stack's name and the last clicked ablation center (x, y)"""
    keys = ["cohort", "animal", "timepoint"]
    m = pd.read_csv(inp(f"{ANN}/annotation/manifest.tsv"), sep="\t", dtype=str)
    c = pd.read_csv(inp(f"{ANN}/build/testdata_count_region/ablation_centers.tsv"), sep="\t", dtype=str)
    m = m.merge(c.drop_duplicates(keys, keep="last")[keys + ["cx", "cy"]], on=keys, validate="one_to_one").set_index(keys)
    r = m.loc[(Path(A.COHORT).name, MOUSE, visit)]
    return r.src_stack, float(r.cx), float(r.cy)


def views(visit):
    """Maximum projections: ({group: from above}, {group: from the side}) with the groups of COLORS, "outside" and (side) "collagen", and the
    center in um from the corner of the window"""
    stack, cx, cy = visit_files(visit)
    cells = A.visit_nuclei(MOUSE, visit)
    n = rg.region_nuclei(MOUSE, visit, cells)
    selected = rg.selected()
    selected = selected[(selected.animal == MOUSE) & (selected.timepoint == visit)].label.to_numpy(int)
    collagen = round(float(np.median(n.z + n.distance_above_collagen_um / rg.Z_UM)))
    z0, z1 = collagen - round(TOP_UM / rg.Z_UM), collagen + round(BELOW_UM / rg.Z_UM) + 1
    x0, yc = round(cx) - HALF_PX, round(cy)
    y0 = yc - HALF_PX
    nuclei = tifffile.imread(inp(f"{ANN}/build/count_fullres_out/images/{STEM}__{visit}.tif"), key=None)[:, 0]
    masks = tifffile.imread(inp(f"{ANN}/build/count_fullres_out/masks/{STEM}__{visit}__masks.tif"))
    shg = tifffile.imread(inp(f"{STACKS}/{stack}"))[:, 0]
    high = n.distance_above_collagen_um > rg.FRAC * A.thickness_um(cells)
    labels = {"suprabasal": n.selected_label[high], "basal": n.selected_label[~high], "not found": np.setdiff1d(selected, n.selected_label)}

    def groups(window, axis):
        out = {name: np.where(np.isin(masks[window], v), nuclei[window], 0).max(axis) for name, v in labels.items()}
        return out | {"outside": np.where(np.isin(masks[window], selected), 0, nuclei[window]).max(axis)}
    xs, zs = slice(x0, x0 + 2 * HALF_PX), slice(max(z0, 0), z1)
    top = groups((zs, slice(y0, y0 + 2 * HALF_PX), xs), 0)
    slab = (zs, slice(yc - SLAB_HALF_PX, yc + SLAB_HALF_PX), xs)
    side = groups(slab, 1) | {"collagen": shg[slab].max(1)}
    if z0 < 0:                                                                 # planes above the stack are black
        side = {k: np.vstack([np.zeros((-z0, a.shape[1]), a.dtype), a]) for k, a in side.items()}
    return top, side, ((cx - x0) * rg.XY_UM, (cy - y0) * rg.XY_UM)


def display_range(image):
    return np.percentile(image[image > 0].astype(float), (1.0, 98.5))


def scaled(image, limits):
    return np.clip((image.astype(float) - limits[0]) / (limits[1] - limits[0]), 0, 1)


def save(image, path):
    Image.fromarray((image * 255).astype(np.uint8)).save(path)


def main(out_dir):
    size = 2 * HALF_PX * rg.XY_UM
    limits, centers, heights = None, {}, []
    for visit in rg.VISITS:
        top, side, center = views(visit)
        centers[visit] = list(center)
        region = np.maximum.reduce([side[name] for name in COLORS])
        if limits is None:
            limits = display_range(np.maximum(region, side["outside"])), display_range(side["collagen"])
        rows = np.flatnonzero(region.max(1) > 0)
        heights += [TOP_UM - rows.min() * rg.Z_UM * 56 / 57, TOP_UM - (rows.max() + 1) * rg.Z_UM * 56 / 57]

        at = (np.arange(2 * HALF_PX) + 0.5) * size / (2 * HALF_PX)
        outside = OUTSIDE * scaled(side["outside"], limits[0])
        outside[:, np.abs(at - center[0]) <= rg.R_UM] = 0.0
        image = np.dstack([outside, 0 * outside, np.clip(outside + scaled(side["collagen"], limits[1]), 0, 1)])
        for name, color in COLORS.items():
            image = np.maximum(image, scaled(side[name], limits[0])[..., None] * color)
        save(image, out(out_dir, f"images/F/S3F_side_view_{visit}.png"))

        outside = OUTSIDE * scaled(top["outside"], limits[0])
        outside[np.hypot(at[None] - center[0], at[:, None] - center[1]) <= rg.R_UM] = 0.0
        image = np.dstack([outside, 0 * outside, outside])
        cyan = scaled(top["suprabasal"], limits[0])[..., None] * COLORS["suprabasal"]
        image = np.where((top["suprabasal"] > 0)[..., None], cyan, image)
        rows = [round((center[1] + s * TOP_VIEW_UM / 2) / rg.XY_UM) for s in (-1, 1)]
        save(image[rows[0]:rows[1]], out(out_dir, f"images/F/S3F_top_view_{visit}.png"))
    middle, half = (min(heights) + max(heights)) / 2, size * SIDE_VIEW_ASPECT / 2
    out(out_dir, OUTPUTS[-1]).write_text(json.dumps(dict(
        tile_um=size, region_radius_um=rg.R_UM, region_center_um=centers, top_view_um=[r * rg.XY_UM for r in rows],
        side_view_um=[-BELOW_UM, TOP_UM], side_view_shown_um=[middle - half, middle + half]), indent=1) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
