"""Fig. 4D: every K10-transcribing nucleus at 0 h less than 14 um from the center of the nearest EDU column in the 4 tracked fields
(K10MS2 mice 1, 7 and 8, ROI1, and mouse 13, ROI2): its offset from that center (cdx, cdy,
coldist, um), PI_3D, distance from the collagen and layer.

The center of a column is the mean position of its nuclei. The columns were corrected manually."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.paths import K10MS2, inp, out  # noqa: E402

OUTPUTS = ["tables/D/cells_census.csv"]
CA = "downstream/column_annotator/k10_transcript"
CENSUS = "downstream/K10patterning_singlecell_tracking/pi_dynamics/data/pi_k10_0h_census.csv"
KEY = {K10MS2[13].tag: K10MS2[13].cage_tag, K10MS2[7].tag: K10MS2[7].cage_tag, K10MS2[8].tag: K10MS2[8].cage_tag, K10MS2[1].tag: K10MS2[1].cage_tag}
MAX_UM = 14.0


def census_cells():
    """The same for nuclei at any distance from a column (fig. S4F uses them all)."""
    cen = pd.read_csv(inp(CENSUS))
    parts = []
    for an, ak in KEY.items():
        z = np.load(inp(f"{CA}/bundles/{an}_bundle.npz"), allow_pickle=True)
        roi = str(z["roi"]).split("_")[-1]
        cc = pd.read_csv(inp(f"{CA}/corrected/{an}_columns_corrected.csv"))
        C = cc[cc.column_id > 0].groupby("column_id")[["x_um", "y_um"]].mean().to_numpy()
        b = pd.DataFrame(dict(label=z["label"], x=z["x_um"], y=z["y_um"]))
        k = cen[cen.animal_key.str.startswith(ak) & (cen.region == roi)]
        k = k[k.is_active_in_observed_region.astype(bool) & k.native_activity_call_valid.astype(bool) & k.PI_3D.notna()]
        m = k.merge(b, left_on="matched_label", right_on="label", how="inner")
        assert len(m) == len(k), an
        d, i = cKDTree(C).query(m[["x", "y"]].to_numpy())
        parts.append(pd.DataFrame(dict(an=an, label=m.matched_label, cdx=m.x - C[i, 0], cdy=m.y - C[i, 1], coldist=d,
                                       PI3_0h=m.PI_3D, depth0=m.distance_above_collagen_um)))
    P = pd.concat(parts, ignore_index=True)
    P["layer"] = np.where(P.depth0 < 8.5, "basal", np.where(P.depth0 < 13.5, "spinous", "granular+"))
    return P


def main(out_dir):
    P = census_cells()
    P[(P.coldist >= 0) & (P.coldist < MAX_UM)].to_csv(out(out_dir, OUTPUTS[0]), index=False)


if __name__ == "__main__":
    main(sys.argv[1])
