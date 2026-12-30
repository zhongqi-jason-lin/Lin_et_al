"""Fig. 2 E′ and F: K10-transcribing cells of the 3 revisited mice (K10MS2 mice 1, 7 and 8, 3 fields each,
at 0 h, 12 h, 24 h and 7 days) from the pipeline's tables of matched nuclei:
  E′  Fig1-snapshot_transcription_total_absolute.csv   per mouse and visit: nuclei and % with a K10 transcription site
  F   Fig1-snapshot_depth_profile_all.csv              per field and visit: nuclei and % with a K10 transcription site in 1-um bins
                                                       of distance from the collagen
Needs pyarrow. Seconds."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import nuclei  # noqa: E402
from common.paths import K10MS2, out  # noqa: E402

COHORT = "snapshot/WT_revisits"
MICE = (K10MS2[8].folder, K10MS2[1].folder, K10MS2[7].folder)
VISITS = {"0h": "D0", "12h": "D0.5", "24h": "D1", "168h": "D7"}
TOP_UM = 30
OUTPUTS = [
    'tables/Eprime/Fig1-snapshot_transcription_total_absolute.csv',
    'tables/F/Fig1-snapshot_depth_profile_all.csv',
]


def main(out_dir):
    rows = []
    for mouse in MICE:
        for roi, visit in nuclei.fields(f"{COHORT}/{mouse}"):
            t = nuclei.table(f"{COHORT}/{mouse}", roi, visit)
            rows.append(pd.DataFrame(dict(animal=mouse, roi=roi, sample=VISITS[visit], condition="WT",
                                          height=t.distance_above_collagen_um.to_numpy(float),
                                          active=t.is_active_in_observed_region.to_numpy(bool))))
    cells = pd.concat(rows, ignore_index=True)

    total = cells.groupby(["animal", "sample"]).agg(total_cells=("active", "size"), n=("active", "sum")).reset_index()
    total["Total_pct"] = (total["n"] / total["total_cells"] * 100).round(2)
    total[["animal", "sample", "total_cells", "Total_pct"]].to_csv(out(out_dir, OUTPUTS[0]), index=False)

    edges = np.arange(0, TOP_UM + 1.0, 1.0)
    cells["bin"] = pd.cut(cells["height"].clip(lower=0), bins=edges, labels=edges[:-1] + 0.5, include_lowest=True)
    bins = cells.groupby(["sample", "animal", "roi", "condition", "bin"], observed=True).agg(
        cell_count=("active", "size"), active_count=("active", "sum")).reset_index()
    bins["distance_above_collagen_um"] = bins["bin"].astype(float)
    bins["percent_active"] = (bins["active_count"] / bins["cell_count"] * 100).round(2)
    bins.to_csv(out(out_dir, OUTPUTS[1]), index=False)


if __name__ == "__main__":
    main(sys.argv[1])
