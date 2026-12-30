"""S5 D and E: nucleus stacking above random packing per mouse (D) and stacking against polarization (E, day 17 and day 3).

Input: one JSON per imaged field and visit from 03_measurements/nucleus_stacking/stacking.py: 'real' = the share of the field's
suprabasal nuclei (more than 8.5 um above the collagen) that is stacked, 'floor' = the same share under random packing (mean of 5
chains), 'n_cells' = the suprabasal nuclei. A suprabasal nucleus is stacked when another one 2-10 um higher overlaps it by at least
25% of the smaller outline, or when it is the top of its column and one 2-10 um lower does.
Polarization: % polarized nuclei per mouse in 0.05 bins of fractional distance as in Fig 5 G (common/ecad.py).

Rules (Methods):
- per field: stacking above random = (real - floor) / (1 - floor); per mouse: the mean of its fields (equal weight per mouse);
- D: day 17 per genotype n, mean and SD (ddof 1) of 100 x the mouse values; Welch's t-test per pair (difference, 95 % CI, df, P);
- E: x = 100 x the mouse value; y = the mean % polarized over the bins above fractional distance 0.40 that hold >= 10 pooled
  nuclei in every genotype at both visits; Spearman r_s with a permutation P (100,000 shuffles, seed 20261118).
  Day 3 is computed on the 3 decimals of s5e_day3.csv.
Row order (the shuffles depend on it): by genotype and mouse with E-cadherin mice 10 and 14 last."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import ecad  # noqa: E402
from common.paths import ECAD, inputs, lab_name, out  # noqa: E402

OUTPUTS = ["tables/D/stacking.csv", "tables/D/stacking_stats.json", "tables/E/stacking_v_polarization.json",
           "tables/E/s5e_day3.csv", "tables/E/s5e_day3.json"]

LAST = [ECAD[10].name, ECAD[14].name]
SEED = 20261118
GENOTYPES = {"CTR": "CTR", "Ecad-het": "Ecad-het", "Ecad-homo": "Ecad-cKO"}       # genotype: its name in tables/E
PAIRS = [("CTR", "Ecad-het"), ("CTR", "Ecad-homo"), ("Ecad-het", "Ecad-homo")]


def welch(a, b):
    r = stats.ttest_ind(a, b, equal_var=False)
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    d = a.mean() - b.mean(); h = stats.t.ppf(0.975, df) * np.sqrt(va + vb)
    return dict(diff=float(d), ci95=[float(d - h), float(d + h)], df=float(df), p=float(r.pvalue))


def perm_test(x, y, nperm=100000):
    x, y = np.asarray(x, float), np.asarray(y, float)
    rho = float(stats.spearmanr(x, y).correlation); rx, ry = stats.rankdata(x), stats.rankdata(y)
    pm = np.argsort(np.random.default_rng(SEED).random((nperm, len(x))), axis=1)
    rxc = rx - rx.mean(); ryp = ry[pm]; ryp = ryp - ryp.mean(axis=1, keepdims=True)
    r = (ryp @ rxc) / np.sqrt((ryp ** 2).sum(axis=1) * (rxc ** 2).sum())
    return rho, float((np.abs(r) >= abs(rho) - 1e-12).mean())


def y_above(mb, line, visit):
    q = mb[mb.bin > line]
    gate = q.groupby(["genotype", "visit", "bin"]).pooled_n.first().unstack(["genotype", "visit"])
    keep = gate.index[(gate >= 10).all(axis=1)].round(3).tolist()
    q = q[q.bin.round(3).isin(keep)]
    w = q.pivot_table(index=["mouse", "bin"], columns="visit", values="pct").dropna()
    return w[visit].groupby("mouse").mean()


def per_mouse(day):
    w = pd.DataFrame([json.load(open(f)) for f in inputs(f"{ecad.FOLDER}/stacking/{lab_name(f'Day{day}')}/field_*.json")])
    assert len(w) == 28 and w.mouse.nunique() == 17, (day, len(w))
    w["score"] = (w.real - w.floor) / (1.0 - w.floor)
    m = w.groupby(["genotype", "mouse"]).agg(score=("score", "mean"), n_suprabasal=("n_cells", "sum"), n_fields=("field", "size")).reset_index()
    return m.sort_values("mouse", key=lambda c: c.isin(LAST), kind="stable").set_index("mouse")


def main(out_dir):
    p17, p3 = per_mouse(17), per_mouse(3)
    order = p17.index.tolist()
    assert order == p3.index.tolist()

    rows = []
    for m in order:
        for day, p in ((3, p3), (17, p17)):
            rows.append(dict(geno=p.genotype[m].removeprefix("Ecad-"), animal=m.replace(" ", "-"), day=day,
                             stacking_above_chance=p.score[m] if day == 17 else np.nan, n_suprabasal=p.n_suprabasal[m], n_fields=p.n_fields[m]))
    pd.DataFrame(rows).to_csv(out(out_dir, "tables/D/stacking.csv"), index=False)
    v = {g: 100 * p17[p17.genotype == g].score.to_numpy(float) for g in GENOTYPES}
    sstats = dict(groups={g: {"day 17": dict(n=len(x), mean=float(x.mean()), sd=float(x.std(ddof=1)))} for g, x in v.items()},
                  pairs={"day 17": {f"{a} v {b}": welch(v[a], v[b]) for a, b in PAIRS}})
    out(out_dir, "tables/D/stacking_stats.json").write_text(json.dumps(sstats, indent=1) + "\n")

    mb = ecad.polarized_bins(ecad.polarized())
    y17, y3 = y_above(mb, 0.40, lab_name("Day 17")), y_above(mb, 0.40, lab_name("Day 3"))
    pm = [dict(genotype=GENOTYPES[p17.genotype[m]], mouse=m, x=float(100 * p17.score[m]), y=float(y17[m])) for m in order]
    rho17, pp17 = perm_test([r["x"] for r in pm], [r["y"] for r in pm])
    with open(out(out_dir, "tables/E/stacking_v_polarization.json"), "w") as fh:
        json.dump(dict(per_mouse=pm, rho=rho17, p_perm=pp17), fh, indent=1)
    t = pd.DataFrame(dict(mouse=order, genotype=[GENOTYPES[g] for g in p17.genotype], y_d3=y3[order].to_numpy(), y_d17=y17[order].to_numpy(),
                          x_d3=100 * p3.score.to_numpy(), x_d17=100 * p17.score.to_numpy(), n_fields=p3.n_fields.to_numpy())).round(3)
    t.to_csv(out(out_dir, "tables/E/s5e_day3.csv"), index=False)
    rho3, pp3 = perm_test(t.x_d3, t.y_d3)
    out(out_dir, "tables/E/s5e_day3.json").write_text(
        json.dumps({"d3": {"rho": round(float(rho3), 3), "p_perm": float(round(pp3, 5)), "n": int(len(t))}}, indent=1) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
