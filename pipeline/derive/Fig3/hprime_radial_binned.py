"""Fig. 3H′: K10-transcribing cells around the ablated region per mouse, visit (0, 4, 12 and 24 h) and distance from its edge (0-20,
20-60 and 60-100 um): nuclei (n_cells), those with a K10 transcription site (n_active), their share (pct_active) and that share
relative to the same band at 0 h. Nuclei inside the region are not counted. Mice and rules: common/ablation.py.
Needs pyarrow. Seconds."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import ablation as A  # noqa: E402
from common.paths import out  # noqa: E402

OUTPUTS = ["tables/Hprime/Fig3-ablation_radial_binned.csv"]


def main(out_dir):
    centers, rows = A.centers(), []
    for mouse in A.MICE:
        at_0h = {}
        for visit in A.VISITS:
            cells = A.visit_nuclei(mouse, visit)
            distance = A.distance_um(cells, centers[mouse, visit]).to_numpy()
            active = cells.is_active_in_observed_region.to_numpy(bool)
            for lo, hi in A.BANDS_UM:
                band = (distance > 0) & (distance >= lo) & (distance < hi)
                n, n_active = int(band.sum()), int((band & active).sum())
                pct = 100.0 * n_active / n
                at_0h.setdefault((lo, hi), pct)
                rows.append(dict(animal=mouse, experiment="edu", timepoint=visit, bin=A.band_name(lo, hi), bin_lo=lo, bin_hi=hi,
                                 n_cells=n, n_active=n_active, pct_active=round(pct, 2),
                                 pct_relative_to_0h=round(pct / at_0h[lo, hi] * 100, 2)))
    pd.DataFrame(rows).to_csv(out(out_dir, OUTPUTS[0]), index=False)


if __name__ == "__main__":
    main(sys.argv[1])
