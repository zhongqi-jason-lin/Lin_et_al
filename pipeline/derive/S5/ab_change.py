"""S5 A and B: each mouse's change from day 3 to day 17 (thickness in um, basal and suprabasal cell numbers in %) in 17
mice and each genotype pair's Welch t-test on that change (A: thickness, B: basal cells %). The P values are not adjusted.

Basal nuclei lie up to 8.5 um above the collagen and suprabasal nuclei higher. Thickness = the 99th percentile of the nuclear apical-edge
distances from the collagen. Change = day 17 - day 3 (thickness), (day 17 / day 3 - 1) x 100 (cell numbers); every mouse is 0 on day 3. A mouse imaged in
several fields carries the mean of its fields' changes (common/ecad.py).
Thickness is rounded to 4 decimals. The data file holds two mice (UNROUNDED) with all decimals. The difference is below 0.0001 um."""
import json
import sys
from pathlib import Path

import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import ecad  # noqa: E402
from common.paths import ECAD, lab_name, out  # noqa: E402

OUTPUTS = ["tables/A/change_per_mouse.csv", "tables/B/change_per_mouse.csv", "tables/A/A_pair_tests.json", "tables/B/B_pair_tests.json"]

UNROUNDED = [ECAD[3].name, ECAD[13].name]
GROUP = {"CTR": "Control", "het": "Ecad-het", "homo": "Ecad-homo"}
TEST = "Welch's t-test (two-sided) on each mouse's change from day 3 to day 17, per genotype pair; P not adjusted"


def main(out_dir):
    v = ecad.visits()
    v["thickness_um"] = v.thickness_um.where(v.mouse.isin(UNROUNDED), v.thickness_um.round(4))
    d17 = pd.DataFrame(dict(thickness=ecad.change(v, "thickness_um", percent=False), basalc=ecad.change(v, "basal_cells"),
                            supra=ecad.change(v, "suprabasal_cells"))).reset_index()
    d17.insert(0, "group", d17.genotype.replace("CTR", "Control"))
    d17.insert(2, "visit", lab_name("Day 17"))
    d17 = d17.assign(mouse=d17.mouse.map(ecad.named))[["group", "mouse", "visit", "thickness", "basalc", "supra"]]
    d3 = d17.assign(visit=lab_name("Day 3"), thickness=0.0, basalc=0.0, supra=0.0)
    t = pd.concat([d3, d17]).sort_values(["group", "mouse", "visit"])
    for panel in "AB":
        t.to_csv(out(out_dir, f"tables/{panel}/change_per_mouse.csv"), index=False)
    d17 = t[t.visit == lab_name("Day 17")]
    for panel, col in (("A", "thickness"), ("B", "basalc")):
        x = {k: d17[d17.group == g][col].to_numpy(float) for k, g in GROUP.items()}
        pr = {f"{a} v {b}": float(stats.ttest_ind(x[a], x[b], equal_var=False).pvalue) for a, b in (("CTR", "het"), ("CTR", "homo"), ("het", "homo"))}
        out(out_dir, f"tables/{panel}/{panel}_pair_tests.json").write_text(json.dumps(dict(test=TEST, p_raw=pr), indent=1) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
