"""How well the polarization index (PI) agrees with the eye and the eye with itself (Methods, "Transcript and protein polarization").

    python score_blind.py [--out DIR]   -> agreement.csv (default folder: $LIN_MEASURE_OUT/pi_reliability)

The same person called cells polarized (P) or uniform (U) by eye, without seeing the PI, the mouse or an earlier call. The cells:
  random   100 cells drawn at random from the transcribing cells of the four K10MS2 mice of Fig. 4 at 0 h by mouse and layer
  pick     50 of the 743 cells that had been classified by eye before
Cells called "unsure" are left out. Every cell carries a weight (design_weight), so that the agreement holds for the population the
cells were drawn from: all transcribing cells, or the 743 classified cells. PI calls a cell polarized above 0.2238957."""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.settings import data, out_dir  # noqa: E402

IN = "downstream/paper_inputs/polarization_reliability/work"
CUTOFF = 0.2238957


def agreement(a, b, w):
    """(share of cells called alike, Cohen's kappa) of two yes / no calls with weights."""
    a, b, w = (np.asarray(x, float) for x in (a, b, w))
    w = w / w.sum()
    same, pa, pb = float((w * (a == b)).sum()), float((w * a).sum()), float((w * b).sum())
    chance = pa * pb + (1 - pa) * (1 - pb)
    return same, float((same - chance) / (1 - chance))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    a = ap.parse_args()
    cells = pd.read_csv(data(f"{IN}/wf_3d/followup_2/blind_key.csv"))
    calls = pd.read_csv(next(data(f"{IN}/blind_scores").glob("answer_sheet_*.csv")), dtype=str)
    calls.columns = [c.strip().lower() for c in calls.columns]
    calls["code"] = calls.code.str.strip()
    calls["eye"] = calls.call.str.strip().str.upper().map({"P": 1.0, "U": 0.0})          # unsure = missing
    d = cells.merge(calls[["code", "eye"]], on="code", validate="one_to_one")
    d = d[(d.dup == 0) & d.eye.notna()]
    rows = []
    for which, reference, other in (("random", "PI", (d.PI_3D > CUTOFF).astype(float)),
                                    ("pick", "earlier call by eye", d.manual_class.map({"polarized": 1.0, "uniform": 0.0}))):
        s = d.set == which
        same, kappa = agreement(d.eye[s], other[s], d.design_weight[s])
        rows.append(dict(cells=which, compared_with=reference, n=int(s.sum()), agreement=same, kappa=kappa))
    t = pd.DataFrame(rows)
    t.to_csv(out_dir("pi_reliability", a.out) / "agreement.csv", index=False)
    print(t.to_string(index=False))


if __name__ == "__main__":
    main()
