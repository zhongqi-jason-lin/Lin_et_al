"""The single-EDU laser ablation (Fig. 3 G to H′, fig. S3 D to F): four mice, one field each, imaged at 0, 4, 12 and 24 h.

The ablated region is a circle of 30 um diameter around the ablation center, which was clicked manually on each visit
(03_measurements/ablation_centers/). Positions are in pixels of the visit's full field."""
import numpy as np
import pandas as pd

from . import nuclei
from .paths import K10MS2, inp, inputs

COHORT = "snapshot/WT_ablation/WT_K10_single_EDU_ablation"
MICE = (K10MS2[10].folder, K10MS2[11].folder, K10MS2[12].folder, K10MS2[9].folder)
VISITS = ("0h", "4h", "12h", "24h")
CENTERS = "downstream/paper_inputs/ablation_centers_full_frame/out/centres_fullframe.tsv"
XY_UM, Z_UM = 0.27, 0.5
RADIUS_UM = 15.0
BANDS_UM = ((0, 20), (20, 60), (60, 100))          # distance from the edge of the ablated region


def mouse_dir(mouse):
    return f"{COHORT}/{mouse}"


def center_rows():
    """The table of centers by (mouse, visit). The columns fit_* say how the image on which a center was clicked lies in the full field."""
    rows = pd.read_csv(inp(CENTERS), sep="\t").rename(columns=lambda name: name.replace("centre", "center"))
    return rows[rows["animal"].isin(MICE) & (rows["cohort"] == COHORT.split("/")[-1])].set_index(["animal", "timepoint"])


def centers():
    """{(mouse, visit): (x, y)}"""
    rows = center_rows()
    return {key: (float(r.center_x_native), float(r.center_y_native)) for key, r in rows.iterrows()}


def visit_nuclei(mouse, visit):
    """The table of the visit's nuclei."""
    return nuclei.table(mouse_dir(mouse), "ablated", visit)


def distance_um(cells, center):
    """Distance of each nucleus from the edge of the ablated region (negative inside)."""
    x, y = cells.native_centroid_x_vox.astype(float), cells.native_centroid_y_vox.astype(float)
    return np.hypot(x - center[0], y - center[1]) * XY_UM - RADIUS_UM


def thickness_um(cells):
    """Thickness of the epidermis of a field: the 99th percentile of the top edges of its nuclei (distance of the centroid from the collagen +
    one SD of the voxels along the middle principal axis)"""
    return float(np.quantile(cells.distance_above_collagen_um.astype(float) + cells.native_pc2_sd_um.astype(float) / 2, 0.99))


def band_name(lo, hi):
    return f"{lo}–{hi} µm"


def file(mouse, pattern):
    """The one file of the mouse's ablated field that matches the pattern."""
    hits = inputs(f"{mouse_dir(mouse)}/hpc_analysis/ablated/{pattern}")
    if len(hits) != 1:
        raise FileNotFoundError(f"{mouse} {pattern}: {len(hits)} files")
    return hits[0]
