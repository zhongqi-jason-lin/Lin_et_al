"""Fig. S1, B-E: the calls of the pipeline against manual scoring in three tables: one row per stack (B, E), one row per matched
nucleus (C), one row per detector setting (D).

16 stacks (8 at 0.27 um per pixel, 8 at 0.1 um down-sampled to 0.27 um). Per stack: the nuclei marked manually (type 2 = transcribing,
5 = not, 8 = a marker of a corner, dropped), the segmented nuclei (center, volume, contact with a face of the stack), and the transcription
sites of every setting of the detector.
Rules (Methods):
- voxel 0.27 um in xy, 0.5 um in z. ImageJ counts slices from 1: z = (slice - 1) x 0.5 um;
- a segmented nucleus is retained when its volume is 100-500 um3 and it touches no face of the stack;
- a nucleus marked manually is eligible when it lies in the stack and its nearest segmented nucleus is retained. Eligible and
  retained nuclei are paired one to one by a minimum-cost assignment on the 3-D distance (up to 3 um apart in xy and in z);
- over the pairs, agreement, precision, recall (0 when undefined) and F1 per stack. A setting's score = the harmonic mean of its mean
  precision and mean recall over the 16 stacks. Snapshot setting: 20 bright neighbors, Q 0.99, time-lapse: 16, 0.99."""
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.paths import K10MS2, inp, out  # noqa: E402

OUTPUTS = ["tables/B/S1-benchmark_per_stack.csv", "tables/C/S1-centroid_distances.csv", "tables/D/S1-sweep_scores.csv",
           "tables/E/S1-benchmark_per_stack.csv"]

SRC = "downstream/paper_inputs/figure_source_tables/wt_s1/Supplementary_figures/S1/data"
INPUTS, CALLS = f"{SRC}/B-E", f"{SRC}/D-E"
XY_UM, Z_UM = 0.27, 0.5
MATCH_XY_UM, MATCH_Z_UM = 3.0, 3.0
RETAINED_VOLUME_UM3 = (100.0, 500.0)
TYPE_TRANSCRIBING, TYPE_NOT_TRANSCRIBING = 2, 5
NUCLEUS_TYPES = (TYPE_TRANSCRIBING, TYPE_NOT_TRANSCRIBING)
SNAPSHOT, TIMELAPSE = (20, 0.99), (16, 0.99)
NEIGHBORS_GRID = tuple(range(4, 45, 2))
Q_GRID = tuple(round(0.9 + 0.005 * i, 3) for i in range(20))
SERIES_LABEL = {"native": "0.27 µm native", "downsampled": "0.1 µm down-sampled"}
# The mice as Data S6 names them. stacks.csv uses short names, and two different animals share one.
MOUSE = {("native", K10MS2[14].tag): K10MS2[14].id, ("native", K10MS2[15].tag): K10MS2[15].id, ("native", K10MS2[16].tag): K10MS2[16].id,
         ("downsampled", K10MS2[17].tag): K10MS2[17].id, ("downsampled", K10MS2[18].tag): K10MS2[18].id}


def load_stacks():
    df = pd.read_csv(inp(f"{INPUTS}/stacks.csv"))
    assert len(df) == 16 and not df["stack"].duplicated().any()
    return df


def load_manual(stack):
    df = pd.read_csv(inp(f"{INPUTS}/manual/{stack}.csv"))
    assert not set(df["Type"]) - {*NUCLEUS_TYPES, 8}, stack
    return df


def load_segmentation(stack):
    df = pd.read_csv(inp(f"{INPUTS}/segmentation/{stack}_roi_stats.csv"))
    lo, hi = RETAINED_VOLUME_UM3
    df["retained"] = df["volume_um3"].between(lo, hi) & ~df["touch_border"].astype(bool)
    assert (df["retained"] == df["benchmark_kept"].astype(bool)).all(), stack
    return df


def load_sweep_calls():
    df = pd.read_csv(inp(f"{CALLS}/sweep_calls.csv.gz"))
    df["null_q"] = df["null_q"].round(3)
    return df


def manual_um(man):
    z = man["Z-pos"].to_numpy(float) - 1.0
    return np.column_stack([man["X"].to_numpy(float) * XY_UM, man["Y"].to_numpy(float) * XY_UM, z * Z_UM])


def centroids_um(seg):
    return np.column_stack([seg["centroid-2"].to_numpy(float) * XY_UM, seg["centroid-1"].to_numpy(float) * XY_UM,
                            seg["centroid-0"].to_numpy(float) * Z_UM])


def inside_stack(man, shape_zyx):
    x, y = man["X"].to_numpy(float), man["Y"].to_numpy(float)
    z = man["Z-pos"].to_numpy(float) - 1.0
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(z) & (x >= 0) & (y >= 0) & (z >= 0)
    if shape_zyx is not None and np.all(np.isfinite(shape_zyx)):
        Z, Y, X = shape_zyx
        ok &= (x < X) & (y < Y) & (z < Z)
    return ok


def gated_assignment(M, A):
    if len(M) == 0 or len(A) == 0:
        return np.array([], int), np.array([], int)
    dxy = np.hypot(M[:, None, 0] - A[None, :, 0], M[:, None, 1] - A[None, :, 1])
    dz = np.abs(M[:, None, 2] - A[None, :, 2])
    ok = (dxy <= MATCH_XY_UM) & (dz <= MATCH_Z_UM)
    cost = np.where(ok, np.sqrt(dxy ** 2 + dz ** 2), 1e9)
    r, c = linear_sum_assignment(cost)
    keep = ok[r, c]
    return r[keep], c[keep]


@dataclass
class StackMatch:
    manual: pd.DataFrame
    segmentation: pd.DataFrame
    eligible: np.ndarray
    pair_manual: np.ndarray
    pair_label: np.ndarray
    delta_um: np.ndarray


def match_stack(stack, shape_zyx):
    man = load_manual(stack)
    man = man[man["Type"].isin(NUCLEUS_TYPES)].reset_index(drop=True)
    seg = load_segmentation(stack)
    M, A_all = manual_um(man), centroids_um(seg)
    retained = seg["retained"].to_numpy()
    _, nearest = cKDTree(A_all).query(M)
    eligible = inside_stack(man, shape_zyx) & retained[nearest]
    idx_e = np.flatnonzero(eligible)
    A_ret, lab_ret = A_all[retained], seg["label"].to_numpy(int)[retained]
    r, c = gated_assignment(M[idx_e], A_ret)
    return StackMatch(man, seg, eligible, idx_e[r], lab_ret[c], M[idx_e[r]] - A_ret[c])


def confusion(m, called):
    manual_pos = m.manual["Type"].to_numpy()[m.pair_manual] == TYPE_TRANSCRIBING
    auto_pos = np.isin(m.pair_label, list(called))
    return dict(TP=int((manual_pos & auto_pos).sum()), TN=int((~manual_pos & ~auto_pos).sum()),
                FP=int((~manual_pos & auto_pos).sum()), FN=int((manual_pos & ~auto_pos).sum()))


def rates(TP, TN, FP, FN):
    n = TP + TN + FP + FN
    return dict(agreement_pct=100.0 * (TP + TN) / n if n else 0.0,
                precision_pct=100.0 * TP / (TP + FP) if TP + FP else 0.0,
                recall_pct=100.0 * TP / (TP + FN) if TP + FN else 0.0)


def harmonic(p, r):
    return 2 * p * r / (p + r) if p + r else 0.0


def main(out_dir):
    stacks = load_stacks()
    ms = {}
    for row in stacks.itertuples(index=False):
        shape = (row.stack_z, row.stack_y, row.stack_x)
        ms[row.stack] = match_stack(row.stack, shape if np.all(np.isfinite(shape)) else None)
    calls = load_sweep_calls()
    by_setting = {k: {s: set(g2["label"]) for s, g2 in g.groupby("stack")} for k, g in calls.groupby(["min_neighbors", "null_q"])}
    settings = {"snapshot": SNAPSHOT, "timelapse": TIMELAPSE}

    rows = []                                   # B, E: one row per stack
    for st in stacks.itertuples(index=False):
        m, raw = ms[st.stack], load_manual(st.stack)
        n_ret = int(m.segmentation["retained"].sum())
        rec = dict(stack=st.stack, series=st.series, scale=SERIES_LABEL[st.series], mouse=MOUSE[(st.series, st.mouse)], timepoint=st.timepoint,
                   manual_rows=len(raw), markers=int((raw["Type"] == 8).sum()), nuclei=int(raw["Type"].isin(NUCLEUS_TYPES).sum()),
                   nuclei_transcribing=int((raw["Type"] == TYPE_TRANSCRIBING).sum()), manual_scored=len(m.manual),
                   segmented=len(m.segmentation), retained=n_ret, eligible=int(m.eligible.sum()), matched=len(m.pair_manual))
        rec["pct_manual_in_auto"] = 100.0 * rec["matched"] / rec["eligible"]
        rec["pct_auto_in_manual"] = 100.0 * rec["matched"] / n_ret
        rec["median_distance_um"] = float(np.median(np.linalg.norm(m.delta_um, axis=1)))
        for tag, (n, q) in settings.items():
            sub = calls[(calls["min_neighbors"] == n) & (calls["null_q"] == round(q, 3))]
            assert not sub.empty, (n, q)
            called = {s: set(g["label"].astype(int)) for s, g in sub.groupby("stack")}
            cf = confusion(m, called.get(st.stack, set()))
            rec.update({f"{tag}_{k}": v for k, v in {**cf, **rates(**cf)}.items()})
            rec[f"{tag}_f1_pct"] = harmonic(rec[f"{tag}_precision_pct"], rec[f"{tag}_recall_pct"])
        rows.append(rec)
    per = pd.DataFrame(rows)

    dist = pd.concat([pd.DataFrame({                # C: one row per matched pair
        "stack": s, "manual_row": m.pair_manual, "label": m.pair_label, "manual_type": m.manual["Type"].to_numpy()[m.pair_manual],
        "dx_um": m.delta_um[:, 0], "dy_um": m.delta_um[:, 1], "dz_um": m.delta_um[:, 2],
        "distance_um": np.linalg.norm(m.delta_um, axis=1)}) for s, m in ms.items()], ignore_index=True)
    assert len(dist) == per["matched"].sum()

    srows = []                                  # D: one row per setting
    for (n, q), cs in sorted(by_setting.items()):
        p = pd.DataFrame([rates(**confusion(ms[s], cs.get(s, set()))) for s in ms])
        P, R = p["precision_pct"].mean(), p["recall_pct"].mean()
        srows.append(dict(min_neighbors=int(n), null_q=round(float(q), 3), mean_agreement_pct=p["agreement_pct"].mean(),
                          mean_precision_pct=P, mean_recall_pct=R, harmonic_pct=harmonic(P, R), n_stacks=len(p)))
    sweep = pd.DataFrame(srows)
    assert len(sweep) == len(NEIGHBORS_GRID) * len(Q_GRID), len(sweep)

    for rel, df in zip(OUTPUTS, (per, dist, sweep, per)):
        df.to_csv(out(out_dir, rel), index=False)


if __name__ == "__main__":
    main(sys.argv[1])
