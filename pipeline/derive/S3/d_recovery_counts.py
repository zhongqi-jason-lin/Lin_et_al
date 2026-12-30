"""Fig. S3D: the nuclei per mouse (4 mice) that are back inside the ablated region at 4, 12 and 24 h after the ablation of one EDU and the
nuclei of the region at 0 h.

The region: 15 um around the ablation center, which was clicked manually on every visit (the last click in ablation_centers.tsv).
0 h: the segmented nuclei of 50-500 um3 with their center in it. Later visits: the live nuclei selected manually in it
(region_counts.tsv, inside = True)."""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.paths import K10MS2, inp, out  # noqa: E402

OUTPUTS = ["tables/D/S3D_recovery_counts.csv"]

PI = "downstream/paper_inputs"
ANN = f"{PI}/ablation_center_annotation"
COUNTS = f"{PI}/ablated_region_counts/work/s3c/region_counts.tsv"
COHORT = "WT_K10_single_EDU_ablation"
ANIMALS = (K10MS2[10].folder, K10MS2[11].folder, K10MS2[12].folder, K10MS2[9].folder)
TP_ORDER = ("0h", "4h", "12h", "24h")
KEY = ["cohort", "animal", "timepoint"]
XY_UM, RADIUS_UM = 0.27, 15.0
VOL_UM3 = (50.0, 500.0)


def is_inside(x, y, cx, cy):
    return float(np.hypot(x - cx, y - cy)) * XY_UM <= RADIUS_UM


def load_rows():
    man = pd.read_csv(inp(f"{ANN}/annotation/manifest.tsv"), sep="\t", dtype=str)
    cen = pd.read_csv(inp(f"{ANN}/build/testdata_count_region/ablation_centers.tsv"), sep="\t", dtype=str)
    cen = cen.drop_duplicates(KEY, keep="last")[KEY + ["cx", "cy"]]
    man = man[(man["cohort"] == COHORT) & man["animal"].isin(ANIMALS)]
    assert set(ANIMALS) == set(man["animal"])
    df = man.merge(cen, on=KEY, how="left", validate="one_to_one")
    assert not df["cx"].isna().any()
    for c in ("cx", "cy"):
        df[c] = df[c].astype(float)
    df["_tp"] = df["timepoint"].map(TP_ORDER.index)
    return list(df.sort_values(["animal", "_tp"]).drop(columns="_tp").reset_index(drop=True).itertuples(index=False))


def main(out_dir):
    cnt = pd.read_csv(inp(COUNTS), sep="\t", dtype={"animal": str, "timepoint": str, "inside": str})
    den, num = {}, []
    for r in load_rows():
        if r.timepoint == "0h":
            stats = os.path.splitext(f"{ANN}/scout/shipped/{r.src_stack}")[0] + "_roi_stats_filtered.csv"
            vol = pd.read_csv(inp(stats)).set_index("label")["volume_um3"]
            cen = pd.read_csv(inp(f"{ANN}/build/count_fullres_out/masks/{os.path.splitext(r.asset)[0]}__centroids.tsv"), sep="\t")
            v = vol.loc[cen.label[[is_inside(x, y, r.cx, r.cy) for x, y in zip(cen.x, cen.y)]]]
            den[r.animal] = int(v.between(*VOL_UM3).sum())
        else:
            n = int(((cnt.animal == r.animal) & (cnt.timepoint == r.timepoint) & (cnt.inside == "True")).sum())
            num.append(dict(animal=r.animal, timepoint=r.timepoint, n_live=n))
    d = pd.DataFrame(num)
    d["n_0h"] = d.animal.map(den)
    d[["animal", "timepoint", "n_live", "n_0h"]].sort_values(["animal", "timepoint"]).to_csv(out(out_dir, OUTPUTS[0]), index=False)


if __name__ == "__main__":
    main(sys.argv[1])
