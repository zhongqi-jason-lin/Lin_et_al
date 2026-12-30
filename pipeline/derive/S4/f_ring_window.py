"""Fig. S4F: the nuclei around one EDU column from above (K10MS2 mouse 8, ROI1, 0 h, column 39 as outlined in fig. S4E) in a 47
um window. Each is colored by the mean PI_3D at its distance from the nearest column.

  ring means   per 2 um from 0 to 14 um from the center of the nearest column. Each is the mean of the 4 mice's mean PI_3D over the
               K10-transcribing cells of the 4 tracked fields at 0 h (1,763 cells at any distance)
  shapes       the segmented nuclei with the highest one in each pixel
  distance     from the center of a nucleus to the mean position of the nuclei of the nearest column (corrected manually)"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.paths import K10MS2, inp, out  # noqa: E402

OUTPUTS = ["tables/F/S4F_ring_means.csv", "tables/F/S4F_window_columns.csv", "tables/F/S4F_window_nuclei.csv",
           "images/F/S4F_window_top.npz"]
CA = "downstream/column_annotator/k10_transcript"
AN, CID, SHOW, RMAX = K10MS2[8].tag, 39, 23.5, 14.0


def census_cells():
    p = Path(__file__).resolve().parents[1] / "Fig4" / "d_cells_census.py"
    spec = importlib.util.spec_from_file_location("fig4_d_cells_census", p)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m.census_cells()


def main(out_dir):
    P = census_cells()
    assert len(P) == 1763 and sorted(P.an.unique()) == [K10MS2[13].tag, K10MS2[7].tag, K10MS2[8].tag, K10MS2[1].tag]
    rows = []
    for lo in np.arange(0, RMAX, 2.0):
        s = P[(P.coldist >= lo) & (P.coldist < lo + 2)]
        g = s.groupby("an").PI3_0h.mean()
        assert len(g) == 4
        rows.append(dict(ring_lo_um=lo, ring_hi_um=lo + 2, n_cells=len(s), n_mice=len(g), mean_PI=g.mean(),
                         sd_PI_mice=g.std(ddof=1), pooled_mean_PI=s.PI3_0h.mean(), **{f"mean_PI_{a}": g[a] for a in g.index}))
    R = pd.DataFrame(rows)
    z = np.load(inp(f"{CA}/bundles/{AN}_bundle.npz"), allow_pickle=True)
    assert str(z["roi"]) == f"WTrev_{K10MS2[8].id}_ROI1"
    dxy, m = float(z["dxy"]), z["mask"]
    cc = pd.read_csv(inp(f"{CA}/corrected/{AN}_columns_corrected.csv"))
    C = cc[cc.column_id > 0].groupby("column_id")[["x_um", "y_um"]].mean()
    cx, cy = C.loc[CID]
    npx = int(round(2 * SHOW / dxy))
    x0, y0 = int(round((cx - SHOW) / dxy)), int(round((cy - SHOW) / dxy))
    sub = m[:, y0:y0 + npx, x0:x0 + npx]
    any_ = sub > 0
    top = np.take_along_axis(sub, np.argmax(any_, axis=0)[None], axis=0)[0]
    top[~any_.any(axis=0)] = 0
    b = pd.DataFrame(dict(label=z["label"], x=z["x_um"], y=z["y_um"], depth=z["depth_um"])).set_index("label")
    b["dist_um"] = cKDTree(C.to_numpy()).query(b[["x", "y"]].to_numpy())[0]
    labs = np.unique(top[top > 0])
    ox, oy = x0 * dxy - cx, y0 * dxy - cy
    N = b.loc[labs, ["x", "y", "depth", "dist_um"]].rename(columns=dict(x="x_um", y="y_um", depth="depth_um")).reset_index()
    N["dx_um"], N["dy_um"] = N.x_um - cx, N.y_um - cy
    N["ring_lo_um"] = np.where(N.dist_um < RMAX, np.floor(N.dist_um / 2) * 2, np.nan)
    N = N.merge(R[["ring_lo_um", "mean_PI"]].rename(columns=dict(mean_PI="fill_PI")), on="ring_lo_um", how="left")
    N["transcribing"] = N.label.isin(P[P.an == AN].label)
    near = C[(np.abs(C.x_um - cx) < 30) & (np.abs(C.y_um - cy) < 30)].copy()
    near["dx_um"], near["dy_um"] = near.x_um - cx, near.y_um - cy
    R.round(6).to_csv(out(out_dir, OUTPUTS[0]), index=False)
    near.round(4).reset_index().to_csv(out(out_dir, OUTPUTS[1]), index=False)
    N.round(6).to_csv(out(out_dir, OUTPUTS[2]), index=False)
    np.savez_compressed(out(out_dir, OUTPUTS[3]), top=top.astype(np.int16), dxy=dxy, origin_um=np.array([ox, oy]),
                        center_um=np.array([cx, cy]), roi=str(z["roi"]), column_id=CID)


if __name__ == "__main__":
    main(sys.argv[1])
