"""Fig 5 D: EDUs per 10,000 um2 of interfollicular epidermis on day 17 per mouse (17 mice) and each genotype pair's Welch
t-test (two-sided, P not adjusted).

Per imaged field on day 17: the EDU tops (rule in common/edu.py) whose center lies in the IFE (the registered valid area minus the
drawn follicles) divided by the IFE area. The cells come from the image pipeline's tables of matched cells, for mice 1, 5, 6,
10, 11 and 12 (control and Ecad-het mice with one field) through their column-annotator bundles.
Density: a mouse with one field = 1e4 x tops / IFE area (2 decimals); a mouse imaged in several fields = the mean over its fields
of 1e4 x tops / the field's IFE area (area to 0.1 um2)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import edu as E  # noqa: E402
from common.paths import ECAD, lab_name, out  # noqa: E402

OUTPUTS = ["tables/D/day17_density.json"]
BATCH = lab_name("Ecad batch 1")
# (geno, animal, source, genotype folder or batch, sample folder, fields: None = the one field (field1))
MICE = [("CTR", ECAD[5].dash, "bundle", "CTR", ECAD[5].folder, None),
        ("CTR", ECAD[1].dash, "bundle", "CTR", ECAD[1].folder, None),
        ("het", ECAD[11].dash, "bundle", "Ecad_het", ECAD[11].folder, None),
        ("homo", ECAD[15].dash, "loader", "Ecad_cKO", ECAD[15].folder, None),
        ("homo", ECAD[16].dash, "loader", "Ecad_cKO", ECAD[16].folder, None),
        ("homo", ECAD[17].dash, "loader", "Ecad_cKO", ECAD[17].folder, None),
        ("CTR", ECAD[4].dash, "store", BATCH, ECAD[4].folder, ("ROI1", "ROI2")),
        ("CTR", ECAD[3].dash, "store", BATCH, ECAD[3].folder, ("ROI1", "ROI2", "ROI3")),
        ("het", ECAD[9].dash, "store", BATCH, ECAD[9].folder, ("ROI1", "ROI2", "ROI3")),
        ("het", ECAD[8].dash, "store", BATCH, ECAD[8].folder, ("ROI1", "ROI2", "ROI3")),
        ("het", ECAD[7].dash, "store", BATCH, ECAD[7].folder, ("ROI1", "ROI2", "ROI3")),
        ("homo", ECAD[13].dash, "store", lab_name("Ecad batch 2"), ECAD[13].folder, ("ROI1", "ROI2", "ROI3")),
        ("CTR", ECAD[6].dash, "bundle", "CTR", ECAD[6].folder, None),
        ("het", ECAD[12].dash, "bundle", "Ecad_het", ECAD[12].folder, None),
        ("homo", ECAD[2].dash, "loader", "Ecad_cKO", ECAD[2].folder, None),
        ("het", ECAD[10].dash, "bundle", "EDU", ECAD[10].folder, None),
        ("homo", ECAD[14].dash, "loader", "EDU", ECAD[14].folder, None)]
NM = {"CTR": "CTR", "het": "Ecad-het", "homo": "Ecad-homo"}
PAIRS = (("CTR", "het"), ("CTR", "homo"), ("het", "homo"))


def tops_in_ife(xy, d, ife):
    return int(E.in_ife(xy[E.edu_tops(xy, d)], ife).sum())


def main(out_dir):
    rows = []
    for geno, an, src, gf, samp, rois in MICE:
        if rois is None:
            ife = E.ife_of(gf, samp)
            xy, d, _ = E.load(geno, an, src, gf, samp, "2weeks")
            d17 = round(1e4 * tops_in_ife(xy, d, ife) / (float(ife.sum()) * E.DXY ** 2), 2)
        else:
            per = []
            for roi in rois:
                ife = E.ife_store(gf, samp, roi)
                xy, d, _ = E.load_store(gf, samp, roi, "2weeks")
                per.append(1e4 * tops_in_ife(xy, d, ife) / round(float(ife.sum()) * E.DXY ** 2, 1))
            d17 = float(pd.DataFrame(dict(k=0, d17=per)).groupby("k").d17.mean().iloc[0])
        rows.append(dict(geno=geno, animal=an, d17=float(d17)))
    e = {g: np.array([r["d17"] for r in rows if r["geno"] == g]) for g in NM}
    assert {g: len(v) for g, v in e.items()} == {"CTR": 5, "het": 6, "homo": 6}
    pairs = {f"{NM[a]} v {NM[b]}": {"p": float(stats.ttest_ind(e[a], e[b], equal_var=False).pvalue)} for a, b in PAIRS}
    d = {"unit": "EDUs per 10,000 um2 of interfollicular epidermis, day 17",
         "test": "Welch's t-test (two-sided) per genotype pair; P not adjusted",
         "per_mouse": rows, "pairs": {"d17": pairs}}
    out(out_dir, OUTPUTS[0]).write_text(json.dumps(d, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
