"""Single-EDU ablation (4 mice, 0 and 24 h): the nuclei of the ablated region and the unablated EDUs of each imaged field for
fig. S3F (f_area_exposed.py, f_tiles.py).

- region_nuclei: the nuclei selected manually in the 30-um ablated region (region_counts.tsv: at 0 h every segmented nucleus, at
  24 h the live ones). Each is found in the pipeline's table of matched nuclei for its distance from the collagen: the
  selection is moved into the table's frame (the fit_* columns of the ablation centers), and the nearest
  nucleus within 3 um is taken.
- unablated_circles: the centers of 30-um circles on the unablated EDUs. The cap of an EDU is a granular nucleus (more than
  13.5 um above the collagen) that is the highest within 10 um. The circle's center is the mean position of the nuclei
  within 10 um of the cap. Cap and center lie at least 45 um from the ablation center and 15 um inside the field."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import ConvexHull, cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import ablation as A  # noqa: E402
from common.paths import K10MS2, inp  # noqa: E402

COUNTS = "downstream/paper_inputs/ablated_region_counts/work/s3c/region_counts.tsv"
MOUSE_NAMES = {K10MS2[11].folder: K10MS2[11].words, K10MS2[10].folder: K10MS2[10].words,
               K10MS2[12].folder: K10MS2[12].words, K10MS2[9].folder: K10MS2[9].words}
VISITS = ("0h", "24h")
XY_UM, Z_UM, R_UM = A.XY_UM, A.Z_UM, A.RADIUS_UM
FRAC = 0.40                       # suprabasal: more than 0.40 of the field's thickness above the collagen
GRANULAR_UM, EDU_UM = 13.5, 10.0
FROM_ABLATION_UM, INSIDE_FIELD_UM = 45.0, 15.0
MATCH_UM = 3.0


def selected():
    """The nuclei selected manually inside the circle: animal, timepoint, label (counting masks), x, y, z (their frame)"""
    d = pd.read_csv(inp(COUNTS), sep="\t", dtype={"animal": str, "timepoint": str})
    return d[d.inside.astype(str).str.lower() == "true"]


def region_nuclei(animal, tp, cells):
    """The selected nuclei found in the table: selected_label (counting masks), z (counting frame), label (table),
    distance_above_collagen_um"""
    g = selected()
    g = g[(g.animal == animal) & (g.timepoint == tp)]
    r = A.center_rows().loc[(animal, tp)]
    a = np.deg2rad(r.fit_angle_deg)
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    xy = (rot @ g[["x", "y"]].to_numpy(float).T).T + [r.fit_tx, r.fit_ty]
    table = np.c_[cells.native_centroid_x_vox * XY_UM, cells.native_centroid_y_vox * XY_UM, cells.native_centroid_z_vox * Z_UM]
    dist, i = cKDTree(table).query(np.c_[xy * XY_UM, (g.z.to_numpy(float) + r.fit_dz) * Z_UM])
    d = pd.DataFrame(dict(selected_label=g.label.to_numpy(int), z=g.z.to_numpy(float), label=cells.label.to_numpy(int)[i],
                          distance_above_collagen_um=cells.distance_above_collagen_um.to_numpy(float)[i]))
    return d[dist <= MATCH_UM].reset_index(drop=True)


def unablated_circles(animal, tp, cells):
    """The centers (x, y in um) of the circles on the unablated EDUs of the field"""
    ablation = np.array(A.centers()[animal, tp]) * XY_UM
    xy = np.c_[cells.native_centroid_x_vox, cells.native_centroid_y_vox].astype(float) * XY_UM
    h = cells.distance_above_collagen_um.to_numpy(float)
    edges = ConvexHull(xy).equations

    def admissible(p):
        inside = -(edges[:, :2] @ p + edges[:, 2]).max()
        return np.hypot(*(p - ablation)) >= FROM_ABLATION_UM and inside >= INSIDE_FIELD_UM

    tree, out = cKDTree(xy), []
    for i in np.flatnonzero(h > GRANULAR_UM):
        near = tree.query_ball_point(xy[i], EDU_UM)
        if h[i] < h[near].max():
            continue
        center = xy[near].mean(axis=0)
        if admissible(xy[i]) and admissible(center):
            out.append(center)
    return out
