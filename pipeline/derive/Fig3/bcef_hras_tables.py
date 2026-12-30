"""Fig. 3 B, C, E, F: the tables of the HRas and control mice before induction and at days 3 and 7 (4 control mice: HRAS mice 1, 3, 4 and 5.
5 HRas mice: HRAS mice 2, 6, 7, 8 and 9. 2-3 fields each) from the pipeline's tables of matched nuclei:
  B, F  Fig2-hras_tissue_thickness.csv              tissue thickness per mouse and visit: the mean over its fields of the 99th
                                                    percentile of the top edges of its nuclei (distance of the centroid from
                                                    the collagen + one SD of the voxels along the middle principal axis)
  C     Fig2-hras_cell_counts_over_time.csv         per mouse and visit: nuclei, those with a K10 transcription site, basal
                                                    (<= 8.5 um above the collagen) and suprabasal nuclei
  E     Fig2-hras_transcription_total_absolute.csv  per mouse and visit: nuclei and % with a K10 transcription site
  F     Fig2-hras_depth_profile_fractional.csv      per field, visit and bin of fractional distance (distance / the field's
                                                    thickness, 20 bins): nuclei and % with a K10 transcription site
Needs pyarrow. About a minute."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import nuclei  # noqa: E402
from common.paths import HRAS, out  # noqa: E402

COHORT = "snapshot/HRas"
CONDITION = {HRAS[3].folder: "CTR", HRAS[4].folder: "CTR", HRAS[5].folder: "CTR", HRAS[1].folder: "CTR",
             HRAS[6].folder: "HRAS", HRAS[7].folder: "HRAS", HRAS[2].folder: "HRAS",
             HRAS[8].folder: "HRAS", HRAS[9].folder: "HRAS"}
VISITS = {"preinduce": "Preinduce", "d3": "D3", "d7": "D7"}
BASAL_TOP_UM = 8.5
BIN = 0.05
OUTPUTS = [
    "tables/B/Fig2-hras_tissue_thickness.csv",
    "tables/C/Fig2-hras_cell_counts_over_time.csv",
    "tables/E/Fig2-hras_transcription_total_absolute.csv",
    "tables/F/Fig2-hras_depth_profile_fractional.csv",
    "tables/F/Fig2-hras_tissue_thickness.csv",
]


def all_nuclei():
    rows = []
    for mouse, condition in CONDITION.items():
        for roi, visit in nuclei.fields(f"{COHORT}/{mouse}"):
            if visit.lower() in VISITS:
                t = nuclei.table(f"{COHORT}/{mouse}", roi, visit)
                height = t.distance_above_collagen_um.to_numpy(float)
                rows.append(pd.DataFrame(dict(
                    animal=mouse, roi=roi, sample=VISITS[visit.lower()], condition=condition, height=height,
                    apical=height + t.native_pc2_sd_um.to_numpy(float) / 2, basal=height <= BASAL_TOP_UM,
                    active=t.is_active_in_observed_region.to_numpy(bool))))
    return pd.concat(rows, ignore_index=True)


def main(out_dir):
    cells = all_nuclei()
    field, mouse = ["animal", "roi", "sample", "condition"], ["animal", "sample", "condition"]

    thickness = cells.groupby(field)["apical"].quantile(0.99).reset_index(name="thickness_um")
    per_mouse = thickness.groupby(mouse)["thickness_um"].mean().reset_index()
    for rel in (OUTPUTS[0], OUTPUTS[4]):
        per_mouse.to_csv(out(out_dir, rel), index=False)

    counts = cells.groupby(mouse).agg(total_cells=("active", "size"), total_active=("active", "sum"),
                                      basal_cells=("basal", "sum")).reset_index()
    counts["suprabasal_cells"] = counts["total_cells"] - counts["basal_cells"]
    counts.to_csv(out(out_dir, OUTPUTS[1]), index=False)
    counts["Total_pct"] = (counts["total_active"] / counts["total_cells"] * 100).round(2)
    counts[mouse + ["total_cells", "Total_pct"]].to_csv(out(out_dir, OUTPUTS[2]), index=False)

    cells = cells.merge(thickness, on=field, how="left", validate="many_to_one")
    edges = np.arange(0, 1.0 + BIN, BIN)
    fraction = (cells["height"] / cells["thickness_um"]).clip(0.0, 1.0)        # nuclei above the thickness lie in the top bin
    cells["frac_bin"] = pd.cut(fraction, bins=edges, labels=edges[:-1] + BIN / 2, include_lowest=True)
    bins = cells.groupby(["sample", "animal", "roi", "condition", "frac_bin"], observed=True).agg(
        cell_count=("active", "size"), active_count=("active", "sum")).reset_index()
    bins["frac_depth"] = bins["frac_bin"].astype(float)
    bins["percent_active"] = (bins["active_count"] / bins["cell_count"] * 100).round(2)
    bins.to_csv(out(out_dir, OUTPUTS[3]), index=False)


if __name__ == "__main__":
    main(sys.argv[1])
