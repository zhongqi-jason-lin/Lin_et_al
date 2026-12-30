"""Fig. S4H: the share of dynamic cells (polarized at some visits and uniform at others, cutoff 0.2238957) per mouse of Fig. 4F for the
visits every 12 h (0, 12, 24 h) and 24 h apart (0, 24 h): observed, expected from measurement noise alone, expected from random
switching.

Noise    The measurement SD of PI_3D from the four time-lapse movies of Fig. 1 (one image every 5 min, frames 14-50): the SD of the
         change of a cell between two frames / sqrt(2) by the mean PI of the two. It is the mean of the 4 movies. A cell's true PI is
         taken as its mean over the visits. pa = P(PI above the cutoff) with that SD (normal distribution). The expected share with v
         visits is the mean of 1 - pa^v - (1 - pa)^v over the mouse's cells.
Random   1 - prod p_t - prod (1 - p_t). p_t is the mouse's share of polarized cells at visit t."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[1] / "Fig4")]
import _track_pi  # noqa: E402
from common.paths import K10MS2, inputs, out  # noqa: E402

OUTPUTS = ["tables/H/fig4f_dynamic_vs_noise_random.csv"]
FRAMES = "downstream/paper_inputs/polarization_time_courses/out/pi_frames"      # PI per cell and frame
MOVIES = (K10MS2[2].id, K10MS2[3].id, K10MS2[4].id, K10MS2[5].id)
CUT = 0.2238957
BINS = [0.0, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 1.01]
BARS = (("12 h", ("p0", "p12", "p24")), ("24 h", ("p0", "p24")))


def sd_by_bin():
    d = pd.concat([pd.read_csv(f, usecols=["sample", "frame", "label", "PI_3D"])
                   for s in MOVIES for f in inputs(f"{FRAMES}/{s}_f*.csv")], ignore_index=True)
    d["sample"] = d["sample"].astype(str)
    d = d.dropna(subset=["PI_3D"])
    b = d[["sample", "frame", "label", "PI_3D"]].assign(frame=d.frame - 1)
    m = d.merge(b, on=["sample", "frame", "label"], suffixes=("", "_b"))          # the same cell 5 min apart
    m["dpi"] = m.PI_3D_b - m.PI_3D
    m["pi_bin"] = pd.cut((m.PI_3D + m.PI_3D_b) / 2, BINS, right=False)
    sd = m.groupby(["sample", "pi_bin"], observed=True).dpi.apply(
        lambda x: float(np.std(x, ddof=1) / np.sqrt(2)) if len(x) > 2 else np.nan)
    return sd.groupby(level="pi_bin", observed=True).mean().reindex(
        pd.IntervalIndex.from_breaks(BINS, closed="left")).to_numpy()


def main(out_dir):
    sd_vals, edges = sd_by_bin(), np.array(BINS)
    c = _track_pi.pi_dynamics_3tp()
    mu = c[["p0", "p12", "p24"]].to_numpy().mean(axis=1)
    sd = sd_vals[np.clip(np.searchsorted(edges, mu, side="right") - 1, 0, len(sd_vals) - 1)]
    c["pa"] = 1 - stats.norm.cdf((CUT - mu) / sd)
    rows = []
    for bar, cols in BARS:
        for a, g in c.groupby("an"):
            v = g[list(cols)].to_numpy()
            p_t = (v > CUT).mean(axis=0)
            rows.append(dict(mouse=a, bar=bar, n_cells=len(g),
                             observed=round(float((~((v > CUT).all(axis=1) | (v < CUT).all(axis=1))).mean()), 6),
                             noise_only=round(float((1 - g.pa ** len(cols) - (1 - g.pa) ** len(cols)).mean()), 6),
                             random=round(float(1 - np.prod(p_t) - np.prod(1 - p_t)), 6)))
    pd.DataFrame(rows).to_csv(out(out_dir, OUTPUTS[0]), index=False)


if __name__ == "__main__":
    main(sys.argv[1])
