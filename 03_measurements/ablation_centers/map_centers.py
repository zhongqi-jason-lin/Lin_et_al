"""Ablation centers of the single-EDU ablations (4 mice, 0, 4, 12 and 24 h) in the frame of the pipeline's full-field stacks.

The centers were clicked manually on images cropped around the ablation (export_images.py, annotate_centers.py). For each visit the
cropped image is placed on the full field by a rotation and a shift, and the click is moved with it:
1. start: phase correlation of the two maximum projections of the nuclei at rotations of -10 to 10 degrees in steps of 0.5 and
   then 0.1 around the best (-30 to 30 degrees when no clear peak is found). Compared with no rotation, the start with more nuclei of
   the crop within 3 um of a nucleus of the field is taken together with the shift in z that matches most nuclei;
2. fit: nuclei of the two images that are each other's nearest neighbor within 3 um. The nuclei cut by the crop's border are left out.
   RANSAC and least squares repeated until the result does not change.
A visit passes (gates_pass) when the median residual is below one pixel (0.27 um), at least 200 pairs were used, less than half as
many nuclei match after a shift of 15 pixels, and the center lies inside the field.

Output: centres_fullframe.tsv has one row per visit: the click in the crop (click_*_shipped, shipped_H, shipped_W), the center in the
full field (center_*_native), the fit and the checks. Distances in pixels of 0.27 um unless named _um.

    LIN_DATA_ROOT=<data root> python map_centers.py [--out <folder>]"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from scipy.signal.windows import tukey
from scipy.spatial import cKDTree
from skimage.measure import ransac
from skimage.transform import AffineTransform, EuclideanTransform, warp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.settings import data, out_dir  # noqa: E402
from export_images import COHORT, MICE, NUCLEUS, STACKS, VISITS  # noqa: E402

CLICKS = "downstream/paper_inputs/ablation_centers_full_frame/inputs/ablation_centers.tsv"
FIELDS = "snapshot/WT_ablation"
XY_UM, Z_UM = 0.27, 0.5
CANVAS = (1536, 1536)
MATCH_UM, CONTROL_PX, MIN_PAIRS = 3.0, 15, 200
CLEAR_PEAK = 0.05


def shift(dx, dy):
    return np.array([[1, 0, dx], [0, 1, dy], [0, 0, 1]], float)


def rotation(deg):
    t = np.deg2rad(deg)
    return np.array([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1]], float)


def move(m, xy):
    return (np.c_[xy, np.ones(len(xy))] @ m.T)[:, :2]


def faded(image):
    """Zero mean and unit SD with the edges faded out"""
    x = image.astype(np.float64)
    x = (x - x.mean()) / (x.std() + 1e-9)
    return x * np.outer(tukey(x.shape[0], 0.1), tukey(x.shape[1], 0.1))


def correlate(field, crop, angles):
    """[(angle, height of the correlation peak, matrix crop -> field)]"""
    a, b = faded(field), faded(crop)
    canvas = np.zeros(CANVAS)
    canvas[:a.shape[0], :a.shape[1]] = a
    fa = np.fft.fft2(canvas)
    middle = shift((CANVAS[1] - 1) / 2, (CANVAS[0] - 1) / 2)
    center = shift(-(crop.shape[1] - 1) / 2, -(crop.shape[0] - 1) / 2)
    out = []
    for angle in angles:
        turned = middle @ rotation(angle) @ center
        r = fa * np.conj(np.fft.fft2(warp(b, inverse_map=AffineTransform(matrix=turned).inverse, output_shape=CANVAS, order=1, cval=0.0)))
        r = np.real(np.fft.ifft2(r / (np.abs(r) + 1e-12)))
        y, x = np.unravel_index(np.argmax(r), r.shape)
        dy, dx = (v - n if v >= n // 2 else v for v, n in zip((y, x), r.shape))
        out.append((float(angle), float(r[y, x]), shift(dx, dy) @ turned))
    return out


def in_um(xyz):
    return xyz * [XY_UM, XY_UM, Z_UM]


def matched(m, dz, crop, tree, shape=None):
    """Share of the crop's nuclei with a nucleus of the field within 3 um (shape: only those that fall inside the field)"""
    p = np.c_[move(m, crop[:, :2]), crop[:, 2] + dz]
    if shape is not None:
        p = p[(p[:, 0] >= 0) & (p[:, 0] <= shape[1] - 1) & (p[:, 1] >= 0) & (p[:, 1] <= shape[0] - 1)]
    return float((tree.query(in_um(p))[0] <= MATCH_UM).mean())


def best_dz(m, crop, tree, tried):
    share = [matched(m, dz, crop, tree) for dz in tried]
    return tried[int(np.argmax(share))]


def pairs(m, dz, crop, field, tree):
    """Indices of the nuclei that are each other's nearest neighbor within 3 um"""
    p = in_um(np.c_[move(m, crop[:, :2]), crop[:, 2] + dz])
    d, j = tree.query(p)
    back = cKDTree(p).query(in_um(field))[1]
    i = np.where((back[j] == np.arange(len(p))) & (d <= MATCH_UM))[0]
    return i, j[i]


def fit(m, dz, crop, field, tree, whole):
    """(rotation and shift, dz, crop points, field points)"""
    def xy_pairs():
        i, j = pairs(m, dz, crop, field, tree)
        i, j = i[whole[i]], j[whole[i]]
        return crop[i, :2], field[j, :2]

    def least_squares(a, b):
        t = EuclideanTransform()
        t.estimate(a, b)
        return t

    for _ in range(8):
        a, b = xy_pairs()
        _, good = ransac((a, b), EuclideanTransform, min_samples=2, residual_threshold=2.0, max_trials=3000, rng=0)
        new = np.asarray(least_squares(a[good], b[good]).params, float)
        dz = best_dz(new, crop, tree, range(dz - 5, dz + 6))
        done, m = np.allclose(new, m, atol=1e-5), new
        if done:
            break
    a, b = xy_pairs()
    return least_squares(a, b), dz, a, b


def one(folder, pattern):
    f, = folder.glob(pattern)
    return f


def visit(click):
    mouse, tp = click.animal, click.timepoint
    crops = data(STACKS) / COHORT / mouse / "hpc_analysis/ablated" / tp
    fields = data(FIELDS) / COHORT / mouse / "hpc_analysis"
    crop_file = one(crops, f"*_{tp}_flat_fused_refined.tif")
    stamp = crop_file.name.split(f"_{tp}_")[0]
    crop = tifffile.imread(crop_file)[:, NUCLEUS].max(0).astype(np.float32)
    field = tifffile.imread(fields / "ablated" / tp / f"{stamp}_{tp}_flat_p3.tif")[:, NUCLEUS].max(0).astype(np.float32)
    table = pd.read_csv(one(crops, "*_roi_stats_filtered.csv"))
    crop_xyz = table[["centroid-2", "centroid-1", "centroid-0"]].to_numpy(float)
    whole = ~table["touch_border"].astype(str).str.strip().str.lower().eq("true").to_numpy()
    manifest = one(fields / "_stats/native/ablated", f"{tp}.*.manifest.json")
    table = pd.read_parquet(manifest.with_name(manifest.name.replace(".manifest.json", ".parquet")))
    field_xyz = table[["native_centroid_x_vox", "native_centroid_y_vox", "native_centroid_z_vox"]].to_numpy(float)
    tree = cKDTree(in_um(field_xyz))

    def finer(coarse):
        a = max(coarse, key=lambda r: r[1])[0]
        return max(correlate(field, crop, np.arange(a - 0.5, a + 0.51, 0.1)), key=lambda r: r[1])

    coarse, scan = correlate(field, crop, np.arange(-10, 10.01, 0.5)), "+/-10 deg"
    best = finer(coarse)
    if best[1] < CLEAR_PEAK:
        best, scan = finer(correlate(field, crop, np.arange(-30, 30.01, 0.5))), "+/-30 deg"
    starts = {"pcc_angle0": next(r for r in coarse if abs(r[0]) < 1e-9)[2], "pcc_best": best[2]}
    dzs = {k: best_dz(m, crop_xyz, tree, range(-30, 31)) for k, m in starts.items()}
    start = max(starts, key=lambda k: round(matched(starts[k], dzs[k], crop_xyz, tree, field.shape), 4))
    t, dz, a, b = fit(starts[start], dzs[start], crop_xyz, field_xyz, tree, whole)
    m = np.asarray(t.params, float)
    residual = np.hypot(*(t(a) - b).T) * XY_UM
    share = round(matched(m, dz, crop_xyz, tree, field.shape), 4)
    control = round(matched(shift(CONTROL_PX, 0) @ m, dz, crop_xyz, tree, field.shape), 4)
    x, y = move(m, np.array([[click.cx, click.cy]], float))[0]
    median = round(float(np.median(residual)), 4)
    gates = dict(resid=median < XY_UM, pairs=len(a) >= MIN_PAIRS, control=control < 0.5 * share,
                 inside=0 <= x <= field.shape[1] - 1 and 0 <= y <= field.shape[0] - 1)
    return dict(cohort=COHORT, animal=mouse, timepoint=tp, stamp=stamp, click_x_shipped=float(click.cx), click_y_shipped=float(click.cy),
                shipped_H=crop.shape[0], shipped_W=crop.shape[1], center_x_native=round(float(x), 2), center_y_native=round(float(y), 2),
                native_H=field.shape[0], native_W=field.shape[1], fit_angle_deg=round(float(np.rad2deg(t.rotation)), 4),
                fit_tx=round(float(m[0, 2]), 3), fit_ty=round(float(m[1, 2]), 3), fit_dz=int(dz), fit_n_pairs_nonborder=len(a),
                fit_resid_median_um=median, fit_resid_p90_um=round(float(np.percentile(residual, 90)), 4), fit_start=start, pcc_scan=scan,
                pcc_best_angle=round(best[0], 2), pcc_best_peak=round(best[1], 4), nn3d_within3um_fit=share,
                nn3d_within3um_ctrl15px=control, gates_pass=all(gates.values()),
                gates_failed=",".join(k for k, ok in gates.items() if not ok), annotator=click.annotator, click_timestamp=click.timestamp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", help="output folder (default: $LIN_MEASURE_OUT/ablation_centers)")
    out = out_dir("ablation_centers", ap.parse_args().out)
    clicks = pd.read_csv(data(CLICKS), sep="\t", dtype={"animal": str})
    clicks = clicks[(clicks.cohort == COHORT) & clicks.animal.isin(MICE)].groupby(["animal", "timepoint"], sort=False).tail(1)
    assert len(clicks) == len(MICE) * len(VISITS)
    rows = []
    for click in clicks.itertuples():
        rows.append(visit(click))
        print(rows[-1]["animal"], rows[-1]["timepoint"], "passes" if rows[-1]["gates_pass"] else "FAILS " + rows[-1]["gates_failed"], flush=True)
    pd.DataFrame(rows).to_csv(out / "centres_fullframe.tsv", sep="\t", index=False)


if __name__ == "__main__":
    main()
