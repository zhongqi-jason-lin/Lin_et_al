"""Fig. 4E: the tracks over 24 h of the cells that start more than 10 um from the center of their EDU column. Positions at each visit
relative to that center (um), those within the 20 um view, and maxPI3 (the cell's highest PI_3D over the visits).

movement_tracks_pool.csv holds the positions of all cells tracked manually (the centers of their nuclei after the registration of
the visits on the basal nuclei). maxPI3 is checked against the PI tables of the fields (_track_pi.py). The numbers' text is copied
as it is."""
import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _track_pi  # noqa: E402
from common.paths import inp, out  # noqa: E402

OUTPUTS = ["tables/E/tracks.csv"]
MOVEMENT = f"{_track_pi.KT}/movement_tracks_pool.csv"
COLS = ["an", "gid", "cX_0h", "cY_0h", "cX_12h", "cY_12h", "cX_24h", "cY_24h", "maxPI3"]
RING_UM, VIEW_UM = 10.0, 20.0


def main(out_dir):
    src = inp(MOVEMENT)
    mov = pd.read_csv(src, float_precision="round_trip")
    keep = (mov.an.isin(_track_pi.FIELDS) & (mov.coldist_0h > RING_UM)
            & mov[["cX_0h", "cX_12h", "cX_24h", "cY_24h", "maxPI3"]].notna().all(axis=1))
    for c in ("cX_0h", "cY_0h", "cX_24h", "cY_24h"):
        keep &= mov[c].abs() <= VIEW_UM
    pi = _track_pi.track_pi()
    pi["maxPI3"] = pi[["PI3_0h", "PI3_12h", "PI3_24h"]].max(axis=1)
    k = mov[keep][["an", "gid", "maxPI3"]].merge(pi[["an", "gid", "maxPI3"]], on=["an", "gid"], how="left",
                                                  suffixes=("", "_pi"), validate="one_to_one")
    assert np.array_equal(k.maxPI3.to_numpy(), k.maxPI3_pi.to_numpy()), "maxPI3 differs from the per-field PI tables"
    with open(src, newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len(keep)
    with open(out(out_dir, OUTPUTS[0]), "w", newline="") as g:
        w = csv.writer(g, lineterminator="\n")
        w.writerow(COLS)
        for r, kk in zip(rows, keep):
            if kk:
                w.writerow([r[c] for c in COLS])


if __name__ == "__main__":
    main(sys.argv[1])
