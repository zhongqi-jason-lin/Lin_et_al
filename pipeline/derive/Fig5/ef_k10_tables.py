"""Fig. 5E and F: K10-transcribing cells (%) and epidermal thickness of each mouse at both visits, and the cells by fractional distance from the
collagen.

A mouse imaged in several fields has the mean of its fields' percentages and thicknesses, and the sum of their nuclei (common/ecad.py). A group's
curve = mean and SEM of its mice per bin of 0.05 where the group has 10 nuclei or more. Both are smoothed by a centered rolling mean over 3 bins.
curves_per_mouse_frac.csv has one curve per field for a mouse with several (field = ROI1, ...), else one curve (field = all)."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import ecad  # noqa: E402
from common.paths import lab_name, out  # noqa: E402

OUTPUTS = ["tables/E/tables_per_mouse_visit.csv", "tables/F/tables_thickness_per_mouse_visit.csv", "tables/F/tables_drawn_curves_frac.csv",
           "tables/F/curves_per_mouse_frac.csv"]
GROUP = {"CTR": "Control", "Ecad-het": "Ecad het", "Ecad-homo": "Ecad knockout"}             # genotype: its name in the tables


def main(out_dir):
    v, b = ecad.visits(), ecad.depth_bins()
    v["pct"], b["pct"] = v.n_active / v.n_nuclei * 100, b.active_count / b.cell_count * 100
    v["group"], b["group"] = v.genotype.map(GROUP), b.genotype.map(GROUP)
    n_fields = v.groupby("mouse").field.nunique()

    m = v.groupby(["group", "mouse", "visit"], as_index=False, sort=False).agg(
        n_nuclei=("n_nuclei", "sum"), n_active=("n_active", "sum"), pct=("pct", "mean"), thickness_um=("thickness_um", "mean"))
    m["animal"] = m.mouse
    m[["group", "animal", "visit", "n_nuclei", "n_active", "pct", "mouse"]].to_csv(out(out_dir, OUTPUTS[0]), index=False)
    m[["group", "animal", "visit", "thickness_um", "mouse"]].to_csv(out(out_dir, OUTPUTS[1]), index=False)

    mb = b.groupby(["group", "mouse", "visit", "frac_depth"], as_index=False, sort=False).agg(cell_count=("cell_count", "sum"), pct=("pct", "mean"))
    mb["pooled_n"] = mb.groupby(["group", "visit", "frac_depth"]).cell_count.transform("sum")
    curves = [ecad.group_curve(mb[(mb.group == g) & (mb.visit == day)], "frac_depth").assign(group=g, visit=day)
              for g in GROUP.values() for day in (lab_name("Day 3"), lab_name("Day 17"))]
    pd.concat(curves).to_csv(out(out_dir, OUTPUTS[2]), index=False)

    b["group"], b["field"] = b.genotype, b.field.where(b.mouse.map(n_fields) > 1, "all")
    b[["group", "mouse", "field", "visit", "frac_depth", "cell_count", "active_count", "pct"]].sort_values(
        ["group", "mouse", "field", "visit", "frac_depth"]).to_csv(out(out_dir, OUTPUTS[3]), index=False)


if __name__ == "__main__":
    main(sys.argv[1])
