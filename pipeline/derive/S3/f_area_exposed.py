"""S3 F: how much of the suprabasal nuclei's area is exposed when seen from above compared with random packing at 0 and 24 h
after single-EDU ablation per mouse (4 mice): the ablated region and the unablated EDUs.

Inputs: the pipeline's table of matched nuclei and the nucleus masks of each mouse's ablated field, the ablated region's nuclei
(selected manually) and the circles on the unablated EDUs (_region.py).
Rules:
- an unablated circle holds the nuclei whose center is within 15 um of its center. The ablated circle holds the nuclei selected manually.
  Suprabasal = more than 0.40 of the field's thickness above the collagen;
- per circle with at least 2 suprabasal nuclei: share = area of the union of their footprints (the masks projected along z) /
  sum of their areas. random = the median of the same share over 1000 placements of the same footprints at random in the
  circle (seed 20261118 + the circle's running number). R = share / random;
- per mouse, group and visit: medians over the circles of R, share, random and the number of suprabasal nuclei.
Rows: Unablated comes before Ablated and the mice are in the order of their names."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from scipy import ndimage as ndi

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
import _region as rg  # noqa: E402
from common import ablation as A  # noqa: E402
from common.paths import out  # noqa: E402

OUTPUTS = ["tables/F/S3F_area_exposed_0_24h_per_mouse.csv"]
RPX = rg.R_UM / rg.XY_UM
N_DRAW, SEED = 1000, 20261118


def nucleus_masks(mouse, visit):
    """(the field's masks, the bounding box of each label)"""
    m = tifffile.imread(A.file(mouse, f"{visit}/*_toseg_nucleus_flattened_masks_p3.tif"))
    return m, ndi.find_objects(m)


def footprints(m, boxes, labels):
    """(top row, left column, footprint) of each nucleus"""
    fps = []
    for lab in labels:
        b = boxes[int(lab) - 1]
        fps.append((b[1].start, b[2].start, (m[b] == lab).any(0)))
    return fps


def observed(fps):
    """Area of the union / sum of the areas"""
    y0, x0 = min(f[0] for f in fps), min(f[1] for f in fps)
    y1, x1 = max(f[0] + f[2].shape[0] for f in fps), max(f[1] + f[2].shape[1] for f in fps)
    c = np.zeros((y1 - y0, x1 - x0), bool)
    for y, x, fp in fps:
        c[y - y0:y - y0 + fp.shape[0], x - x0:x - x0 + fp.shape[1]] |= fp
    return c.sum() / sum(int(f[2].sum()) for f in fps)


def random_shares(fps, rng):
    """observed() of N_DRAW random placements: the footprints' centers uniform in the circle"""
    ms = [f[2] for f in fps]
    cen = [np.array(ndi.center_of_mass(fp)) for fp in ms]
    tot = sum(int(fp.sum()) for fp in ms)
    pad = int(np.ceil(RPX)) + max(max(fp.shape) for fp in ms) + 2
    c = np.zeros((2 * pad, 2 * pad), bool)
    r = RPX * np.sqrt(rng.random((N_DRAW, len(ms))))
    th = 2 * np.pi * rng.random((N_DRAW, len(ms)))
    py, px = pad + r * np.sin(th), pad + r * np.cos(th)
    res = np.empty(N_DRAW)
    for k in range(N_DRAW):
        c[:] = False
        for j, fp in enumerate(ms):
            oy, ox = int(round(py[k, j] - cen[j][0])), int(round(px[k, j] - cen[j][1]))
            c[oy:oy + fp.shape[0], ox:ox + fp.shape[1]] |= fp
        res[k] = np.count_nonzero(c) / tot
    return res


def main(out_dir):
    thickness, rows, number = {}, [], 0
    for animal in rg.MOUSE_NAMES:
        for tp in rg.VISITS:
            cells = A.visit_nuclei(animal, tp)
            m, boxes = nucleus_masks(animal, tp)
            xy = np.c_[cells.native_centroid_x_vox, cells.native_centroid_y_vox].astype(float) * rg.XY_UM
            height, label = cells.distance_above_collagen_um.to_numpy(float), cells.label.to_numpy(int)
            circles = []
            for center in rg.unablated_circles(animal, tp, cells):
                near = np.hypot(*(xy - center).T) <= rg.R_UM
                circles.append(("Unablated", label[near], height[near]))
            n = rg.region_nuclei(animal, tp, cells)
            circles.append(("Ablated", n.label.to_numpy(int), n.distance_above_collagen_um.to_numpy(float)))
            thickness[rg.MOUSE_NAMES[animal], tp] = A.thickness_um(cells)
            cut = rg.FRAC * thickness[rg.MOUSE_NAMES[animal], tp]
            for group, labels, h in circles:
                number += 1
                supra = labels[h > cut]
                share = random = np.nan
                if len(supra) >= 2:
                    fps = footprints(m, boxes, supra)
                    share = observed(fps)
                    random = float(np.median(random_shares(fps, np.random.default_rng(SEED + number))))
                rows.append(dict(group=group, mouse=rg.MOUSE_NAMES[animal], timepoint=tp, n_supra=len(supra),
                                 share=share, random=random, R=share / random))
    per = pd.DataFrame(rows).groupby(["group", "mouse", "timepoint"]).agg(
        R=("R", "median"), share=("share", "median"), random_share=("random", "median"), n_circles=("n_supra", "size"),
        n_supra=("n_supra", "median")).unstack("timepoint")
    order = [(g, name) for g in ("Unablated", "Ablated") for name in sorted(rg.MOUSE_NAMES.values())]
    d = per.loc[order]
    d.columns = [f"{a}_{b}" for a, b in d.columns]
    d = d[[f"{c}_{tp}" for c in ("R", "share", "random_share", "n_circles", "n_supra") for tp in rg.VISITS]].reset_index()
    d["supra_frac"] = rg.FRAC
    for tp in rg.VISITS:
        d[f"thickness_{tp}_um"] = d.mouse.map(lambda name: thickness[name, tp]).round(4)
        d[f"cut_{tp}_um"] = (rg.FRAC * d[f"thickness_{tp}_um"]).round(4)
    assert d.notna().all().all()
    d.to_csv(out(out_dir, OUTPUTS[0]), index=False)


if __name__ == "__main__":
    main(sys.argv[1])
