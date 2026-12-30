"""Fig. 4, H and I: the cutoff of the protein polarization index between polarized and uniform cells.

Where the density curves of the polarized and the uniform cells cross (Gaussian kernels, Scott's bandwidth, 4,000 points from 0 to
0.6 or the highest index) over the cells classified manually in the 3 mice of H (hprime_cells_pi.py). It has 4 decimals."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.paths import K10MNG, inp, out  # noqa: E402

OUTPUTS = ["tables/Hprime/polarization_cutoff.json"]
INDEX = "downstream/paper_inputs/k10mng_protein/index"
COHORT = {K10MNG[2].tag: f"{INDEX}/{K10MNG[2].id}_ROI1_pick_benchmark.csv", K10MNG[3].tag: f"{INDEX}/{K10MNG[3].id}_ROI1_pick_benchmark.csv",
          K10MNG[1].tag: f"{INDEX}/{K10MNG[1].id}_ROI2_pick_benchmark.csv"}
METRIC = "PI_ungated_amp"


def crossover(pol, uni, xs):
    diff = stats.gaussian_kde(pol)(xs) - stats.gaussian_kde(uni)(xs)
    i = np.where(np.diff(np.sign(diff)) != 0)[0][-1]
    x0, x1, d0, d1 = xs[i], xs[i + 1], diff[i], diff[i + 1]
    return float(x0 - d0 * (x1 - x0) / (d1 - d0))


def main(out_dir):
    parts = []
    for an, f in COHORT.items():
        d = pd.read_csv(inp(f))
        d = d[d.cell_valid != False].dropna(subset=[METRIC])          # noqa: E712
        d = d[d.type.isin([1, 5])]
        parts.append(d.assign(cls=np.where(d.type == 1, "polarized", "uniform"))[["cls", METRIC]])
    d = pd.concat(parts, ignore_index=True)
    xs = np.linspace(0, max(d[METRIC].max(), 0.6), 4000)
    xc = crossover(d[d.cls == "polarized"][METRIC].to_numpy(), d[d.cls == "uniform"][METRIC].to_numpy(), xs)
    out(out_dir, OUTPUTS[0]).write_text(json.dumps({"cut": round(xc, 4)}, indent=1) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
