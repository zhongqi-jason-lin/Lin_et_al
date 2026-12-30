"""Fig. 3H: the nuclei and K10 transcription sites of the ablated field of K10MS2 mouse 11 at 0, 4, 12 and 24 h:
  Fig3H_nuclei_<visit>.npz  labels: the nucleus masks seen from below (per pixel the mask whose center is nearest to the collagen) in the largest
                   square around the ablation center (registered images, 0.27 um per pixel)
  Fig3H_sites.csv  one row per transcription site: visit, nucleus, position in the square (um), distance of the nucleus from the collagen,
                   in_square, in_region (the site or its nucleus lies in the ablated region) and live
  Fig3H_map.json   side of the square, ablation center (mean of the four visits), visits
Ablated tissue is autofluorescent, so the map draws a site in the region only when its nucleus is live. The live nuclei were clicked manually
at 4, 12 and 24 h. Each click is moved into the frame of the visit (fit_* columns of the
ablation centers) and matched to the nearest nucleus within 3 um. NOT_A_SITE: judged by eye not to be a transcription site."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import ablation as A  # noqa: E402
from common.paths import K10MS2, inp, out  # noqa: E402

MOUSE = K10MS2[11].folder
CLICKS = "downstream/paper_inputs/figure_source_tables/wt_fig3/Main_figures/Fig2/data/H/s3c_region_counts_*.tsv"
MATCH_UM = 3.0
NOT_A_SITE = {("4h", 187)}                                 # visit, nucleus
D = "images/H/Fig3H_"
OUTPUTS = ["images/H/Fig3H_nuclei_0h.npz", "images/H/Fig3H_nuclei_4h.npz",
           "images/H/Fig3H_nuclei_12h.npz", "images/H/Fig3H_nuclei_24h.npz",
           "images/H/Fig3H_sites.csv", "images/H/Fig3H_map.json"]


def similarity(source, target):
    """(scale, rotation, shift) of the least-squares fit target = scale * rotation @ source + shift"""
    ms, mt = source.mean(0), target.mean(0)
    a, b = source - ms, target - mt
    u, s, vt = np.linalg.svd(b.T @ a)
    d = np.diag([1, np.sign(np.linalg.det(u @ vt))])
    rotation = u @ d @ vt
    scale = (s * np.diag(d)).sum() / (a ** 2).sum()
    return scale, rotation, mt - scale * rotation @ ms


def lowest_mask(cells, masks):
    """Per pixel, the label of the mask whose center is nearest to the collagen"""
    z = np.nonzero(masks)[0]
    labels = masks[masks > 0]
    n = int(masks.max()) + 1
    center = np.bincount(labels, z, minlength=n) / np.maximum(np.bincount(labels, minlength=n), 1)
    up = np.sign(np.polyfit(cells.matched_centroid_z_vox.astype(float), cells.distance_above_collagen_um.astype(float), 1)[0])
    height = np.full(n, np.inf, np.float32)
    height[1:] = (up * center[1:]).astype(np.float32)
    return np.take_along_axis(masks, height[masks].argmin(0)[None], 0)[0]


def live_nuclei(visit, cells):
    """The labels of the nuclei clicked as live inside the region"""
    clicks = pd.read_csv(inp(CLICKS), sep="\t")
    clicks = clicks[(clicks.animal == MOUSE) & (clicks["mode"] == "live") & (clicks.timepoint == visit) & clicks.inside]
    if clicks.empty:
        return set()
    fit = A.center_rows().loc[(MOUSE, visit)]
    angle = np.deg2rad(fit.fit_angle_deg)
    x = np.cos(angle) * clicks.x - np.sin(angle) * clicks.y + fit.fit_tx
    y = np.sin(angle) * clicks.x + np.cos(angle) * clicks.y + fit.fit_ty
    p = np.c_[x * A.XY_UM, y * A.XY_UM, (clicks.z + fit.fit_dz) * A.Z_UM]
    q = cells[["native_centroid_x_vox", "native_centroid_y_vox", "native_centroid_z_vox"]].to_numpy(float) * [A.XY_UM, A.XY_UM, A.Z_UM]
    distance = np.linalg.norm(p[:, None] - q[None], axis=2)
    return set(cells.label.to_numpy()[distance.argmin(1)][distance.min(1) <= MATCH_UM])


def main(out_dir):
    maps, sites, centers = {}, [], []
    for visit in A.VISITS:
        cells = A.visit_nuclei(MOUSE, visit)
        native = cells[["native_centroid_x_vox", "native_centroid_y_vox"]].to_numpy(float)
        registered = cells[["matched_centroid_x_vox", "matched_centroid_y_vox"]].to_numpy(float)
        scale, rotation, shift = similarity(native, registered)
        center = A.centers()[MOUSE, visit]
        centers.append(scale * rotation @ np.array(center) + shift)
        maps[visit] = lowest_mask(cells, tifffile.imread(A.file(MOUSE, f"{visit}/*_flat_refined_matched_nucleus_masks.tif")))
        on = cells.is_active_in_observed_region.to_numpy(bool)
        offset = cells[["native_active_x_vox", "native_active_y_vox"]].to_numpy(float)[on] - native[on]
        site = registered[on] + scale * (rotation @ offset.T).T
        label = cells.label.to_numpy(int)[on]
        live = live_nuclei(visit, cells) - {l for v, l in NOT_A_SITE if v == visit}
        sites.append(pd.DataFrame(dict(
            tp=visit, label=label, x=site[:, 0], y=site[:, 1], cen_x=registered[on, 0], cen_y=registered[on, 1],
            depth_um=cells.distance_above_collagen_um.to_numpy(float)[on],
            in_region=A.distance_um(cells, center).to_numpy()[on] <= 0, live=np.isin(label, list(live)))))

    cx, cy = np.mean(centers, axis=0)
    height, width = maps["0h"].shape
    half = int(np.floor(min(cx, width - 1 - cx, cy, height - 1 - cy)))
    x0, y0, n = int(round(cx)) - half, int(round(cy)) - half, 2 * half
    for visit, labels in maps.items():
        np.savez_compressed(out(out_dir, D + f"nuclei_{visit}.npz"), labels=labels[y0:y0 + n, x0:x0 + n].astype(np.uint16))
    side, center = n * A.XY_UM, ((cx - x0) * A.XY_UM, (cy - y0) * A.XY_UM)
    s = pd.concat(sites, ignore_index=True)
    for name, origin in (("x", x0), ("y", y0), ("cen_x", x0), ("cen_y", y0)):
        s[f"{name}_um"] = (s[name] - origin) * A.XY_UM
    s["in_square"] = s.x_um.between(0, side) & s.y_um.between(0, side)
    for x, y in ((s.x_um, s.y_um), (s.cen_x_um, s.cen_y_um)):
        s["in_region"] |= np.hypot(x - center[0], y - center[1]) <= A.RADIUS_UM
    columns = ["tp", "label", "x_um", "y_um", "cen_x_um", "cen_y_um", "depth_um", "in_square", "in_region", "live"]
    s[columns].to_csv(out(out_dir, D + "sites.csv"), index=False, float_format="%.4f")
    out(out_dir, D + "map.json").write_text(json.dumps(dict(
        visits=list(A.VISITS), side_um=side, center_um=list(center), r_um=A.RADIUS_UM, xy_um=A.XY_UM), indent=1) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
