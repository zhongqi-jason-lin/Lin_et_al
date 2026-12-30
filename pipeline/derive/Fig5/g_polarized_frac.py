"""Fig 5 G: nuclei polarized (%) against fractional distance from the collagen on day 3 and day 17 per genotype (the
drawn curves) and each mouse's change in slope from day 3 to day 17 (the test table) in 17 mice.

Rules (Methods; common/ecad.py):
- polarized = PI_3D > 0.2238957 (S4's crossover cutoff); fractional distance = depth / the field's thickness at that visit
  (thickness = the 99th percentile of the nuclear apical-edge distances from the collagen) clipped to [0, 1]; 20 right-closed bins of 0.05;
- per mouse and bin: % polarized (a mouse with several fields = the mean of its fields' %, fields with nuclei in the bin); a group's
  curve = mean and SEM over its mice in every bin where the group's mice pool >= 10 nuclei. On a grid without gaps, mean and SEM
  are each smoothed by a centered 3-bin rolling mean (empty bins stay empty);
- slope: per mouse and visit, the OLS slope of polarized (0/1) on fractional distance over the nuclei between 0.40 and 0.80
  (pooled over its fields), x 10 (= percentage points per 0.1 of thickness); change = day 17 - day 3. Written to 3 decimals.
Mouse rows sorted by genotype (control, Ecad-het, Ecad-homo) and mouse."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import ecad  # noqa: E402
from common.paths import lab_name, out  # noqa: E402

OUTPUTS = ["tables/G/n3_frac_curves_day.csv", "tables/G/ecad_5G_test_per_mouse.csv"]

LO, HI = 0.40, 0.80
GROUPS = {"CTR": "CTR", "Ecad-het": "Ecad-het", "Ecad-homo": "Ecad-cKO"}      # genotype: its name in the curves' table


def ols10(x, y):
    x = x - x.mean()
    return float(10 * (x * (y - y.mean())).sum() / (x * x).sum())


def main(out_dir):
    c = ecad.polarized()
    mb = ecad.polarized_bins(c)
    curves = [ecad.group_curve(mb[(mb.genotype == g) & (mb.visit == day)], "bin").assign(genotype=name, visit=day)
              for g, name in GROUPS.items() for day in (lab_name("Day 3"), lab_name("Day 17"))]
    pd.concat(curves).to_csv(out(out_dir, "tables/G/n3_frac_curves_day.csv"), index=False)

    rows = []
    for (genotype, mouse), q in c.groupby(["genotype", "mouse"]):
        cage, tag = mouse.split()
        r = dict(genotype=genotype, mouse=mouse, cage=cage, tag=tag[:-1], sex={"M": "male", "F": "female"}[tag[-1]], fields=q.field.nunique())
        for day in ("Day 3", "Day 17"):
            w = q[(q.visit == lab_name(day)) & q.frac.between(LO, HI)]
            r[f"slope_{day.replace(' ', '')}"] = ols10(w.frac.to_numpy(float), w.y.to_numpy(float))
            r[f"nuclei_in_range_{day.replace(' ', '')}"] = len(w)
        rows.append(dict(r, change=r["slope_Day17"] - r["slope_Day3"]))
    t = pd.DataFrame(rows)[["genotype", "mouse", "cage", "tag", "sex", "fields", "slope_Day3", "slope_Day17", "change", "nuclei_in_range_Day3",
                            "nuclei_in_range_Day17"]]
    t.round(3).to_csv(out(out_dir, "tables/G/ecad_5G_test_per_mouse.csv"), index=False)


if __name__ == "__main__":
    main(sys.argv[1])
