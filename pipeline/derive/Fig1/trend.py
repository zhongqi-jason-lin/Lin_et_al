"""Fig. 1D: K10 along the basal stem cell layer from its bottom (0) to delamination (1) as fold change (log2) from the first of its windows
(0.2 wide, every 0.02).
  Live imaging: cumulative burst size of the ever-active basal cells of the four movies. A cell's place is its distance from the collagen
    between the 1st percentile of its movie's basal cells and 8.5 um. Geometric mean per mouse and window, then of the mice.
  scRNA-seq: normalized Krt10 count of the basal cells of Cockburn et al. 2022 (clusters IFE B, DI and DII before delamination) that have any.
    Published data: Zenodo, https://doi.org/10.5281/zenodo.6998285.
    A cell's place is its pseudotime between the 1st percentile of the basal cells and delamination. Geometric mean per window.
Needs anndata. Seconds."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import timelapse  # noqa: E402
from common.paths import inp, out  # noqa: E402

SCRNA = "downstream/public_scrna/cockburn2022/NCB_2022_final_integrated_dataset.h5ad"
DELAMINATION = 0.8725141776937618                                # on the ordered pseudotime
BASAL_UM = 8.5
WINDOWS = np.round(np.arange(0.1, 0.9 + 1e-9, 0.02), 3)
OUTPUTS = ['tables/D/k10_trend_fold.csv']


def window_means(place, log_value):
    return np.array([log_value[(place >= x - 0.1) & (place <= x + 0.1)].mean() for x in WINDOWS])


def live_imaging():
    """Geometric mean of the mice per window"""
    cells = timelapse.cells()
    cells = cells[cells["distance_above_collagen_um"] <= BASAL_UM].rename(columns={"distance_above_collagen_um": "height"})
    bursts = timelapse.tables()["full_prepared"].set_index("Cell_ID")["Cumulative_Size_minutes"]
    mice = []
    for _, t in cells.groupby("Sample"):
        bottom = np.percentile(t["height"], 1)
        place, size = ((t["height"] - bottom) / (BASAL_UM - bottom)).clip(0, 1), np.log10(t["Cell_ID"].map(bursts))
        mice.append(window_means(place[size.notna()], size.dropna()))
    return 10 ** np.mean(mice, axis=0)


def scrna():
    """Geometric mean of the cells per window"""
    import anndata
    data = anndata.read_h5ad(inp(SCRNA))
    order, time = data.obs["dpt_ordered"].to_numpy(float), data.obs["dpt_pseudotime"].to_numpy(float)
    basal = (order < DELAMINATION) & data.obs["pred_cluster_imp"].isin(["IFE B", "IFE DI", "IFE DII"]).to_numpy()
    end, start = np.interp(DELAMINATION, np.sort(order), np.sort(time)), np.percentile(time[basal], 1)
    place = np.clip((time[basal] - start) / (end - start), 0, 1)
    k10 = data.raw.obs_vector("Krt10")[basal]
    return 2 ** window_means(place[k10 > 0], np.log2(np.expm1(k10[k10 > 0])))


def main(out_dir):
    t = pd.DataFrame(dict(x=WINDOWS, **{f"{name}_log2fc": np.log2(v / v[0]).round(4) for name, v in (("burst", live_imaging()), ("mrna", scrna()))}))
    t.to_csv(out(out_dir, OUTPUTS[0]), index=False)


if __name__ == "__main__":
    main(sys.argv[1])
