"""Methods, Fig. 4B: the random K14 cells are drawn 5,000 times more, and each draw is tested against the uniform K10 cells as in the figure
(one-way ANOVA over the four groups, Tukey). Written: the share of draws with P > 0.05.

A draw takes the same numbers as Fig. 4B's (b_cells_pi.py): 67 basal and 70 suprabasal nuclei of each of the four K14MS2 mice in the
interfollicular epidermis drawn without replacement and with transcribing nuclei first. The three K10 groups stay as in the figure. Half a minute."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import studentized_range

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _k14  # noqa: E402
from common.paths import out  # noqa: E402

OUTPUTS = ["tables/B/k14_draws.json"]
DRAWS, SEED = 5000, 1
PER_MOUSE = {"basal": 67, "suprabasal": 70}
K10 = ["K10 polarized", "K10 uniform", "K10 random"]


def pools():
    """[(PI of the transcribing nuclei, PI of the others, nuclei to draw)] per mouse and layer"""
    c = _k14.census()
    c = c[c.in_valid_ife].dropna(subset=["PI_3D"])
    layer = np.where(c.distance_above_collagen_um < 8.5, "basal", "suprabasal")
    active = c.is_active_in_observed_region.astype(bool)
    return [(m.PI_3D[active[m.index]].to_numpy(), m.PI_3D[~active[m.index]].to_numpy(), PER_MOUSE[name])
            for (_, name), m in c.groupby(["animal_key", layer])]


def draw(rng, nuclei):
    parts = []
    for transcribing, others, n in nuclei:
        first = min(n, len(transcribing))
        parts += [rng.choice(transcribing, first, replace=False), rng.choice(others, n - first, replace=False)]
    return np.concatenate(parts)


def main(out_dir):
    cells = pd.read_csv(Path(out_dir) / "tables/B/cells_pi.csv")
    k10 = {g: cells.PI[cells.group == g].to_numpy() for g in K10}
    uniform, within = k10["K10 uniform"], sum(((v - v.mean()) ** 2).sum() for v in k10.values())
    nuclei, rng, q = pools(), np.random.default_rng(SEED), []
    for _ in range(DRAWS):
        k14 = draw(rng, nuclei)
        freedom = sum(map(len, k10.values())) + len(k14) - 4
        variance = (within + ((k14 - k14.mean()) ** 2).sum()) / freedom
        q.append(abs(k14.mean() - uniform.mean()) / np.sqrt(variance / 2 * (1 / len(uniform) + 1 / len(k14))))
    share = float(np.mean(np.array(q) < studentized_range.ppf(0.95, 4, freedom)))                  # below the 5 % point = P > 0.05
    print(f"uniform K10 v random K14: P > 0.05 in {100 * share:.1f} % of {DRAWS} draws")
    out(out_dir, OUTPUTS[0]).write_text(json.dumps({"draws": DRAWS, "share of draws with P > 0.05": share}))


if __name__ == "__main__":
    main(sys.argv[1])
