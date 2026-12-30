"""Fig. 4G: the transcript PI_3D of every tracked cell at 0, 12 and 24 h and its distance from the center of its EDU column at 0 and
12 h for the cells that are 1-16 um from it at 0 or 12 h (the panel's range).

A cell keeps the column it was assigned to, and the columns are the manually corrected ones of 0 h."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _track_pi  # noqa: E402
from common.paths import inp, out  # noqa: E402

OUTPUTS = ["tables/G/pi_dynamics_dist.csv"]
TPS = ("0h", "12h", "24h")


def main(out_dir):
    tp3 = _track_pi.pi_dynamics_3tp()
    parts = []
    for an, field in _track_pi.FIELDS.items():
        fc = pd.read_csv(inp(f"{_track_pi.PI_ROOT}/{field}/frozen_columns.csv"))
        cols = fc[["gid"] + [f"coldist_assigned_{t}" for t in TPS]].rename(
            columns={f"coldist_assigned_{t}": f"coldist_{t}" for t in TPS})
        parts.append(tp3[tp3.an == an].merge(cols, on="gid", how="inner"))
    d = pd.concat(parts, ignore_index=True)
    keep = ((d.coldist_0h >= 1) & (d.coldist_0h < 16)) | ((d.coldist_12h >= 1) & (d.coldist_12h < 16))
    d[keep][["an", "gid", "coldist_0h", "coldist_12h", "p0", "p12", "p24"]].to_csv(out(out_dir, OUTPUTS[0]), index=False)


if __name__ == "__main__":
    main(sys.argv[1])
