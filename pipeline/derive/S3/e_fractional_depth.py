"""Fig. S3E: K10-transcribing nuclei 0-60 and 60-100 um from the edge of the ablated region per mouse and visit by distance from the collagen as a
fraction of the thickness of the field. The thickness of each field is written as well (mice, region and thickness: common/ablation.py).

20 bins of 0.05. Nuclei above the thickness lie in the top bin. Nuclei inside the region are not counted."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import ablation as A  # noqa: E402
from common.paths import out  # noqa: E402

OUTPUTS = ["tables/E/S3E-fractional_depth_by_radial.csv", "tables/E/S3E-field_thickness.csv"]
BANDS_UM = ((0, 60), (60, 100))
BIN = 0.05


def main(out_dir):
    centers, rows, thickness = A.centers(), [], []
    edges = np.arange(0, 1.0 + BIN, BIN)
    for mouse in A.MICE:
        for visit in A.VISITS:
            cells = A.visit_nuclei(mouse, visit)
            height = cells.distance_above_collagen_um.astype(float)
            top = A.thickness_um(cells)
            thickness.append(dict(animal=mouse, timepoint=visit, thickness_um=top, n_nuclei=len(cells)))
            distance = A.distance_um(cells, centers[mouse, visit])
            bins = pd.cut((height / top).clip(0.0, 1.0), bins=edges, labels=edges[:-1] + BIN / 2, include_lowest=True)
            for lo, hi in BANDS_UM:
                band = (distance > 0) & (distance >= lo) & (distance < hi)
                active = cells.is_active_in_observed_region[band].astype(bool)
                for b, a in active.groupby(bins[band], observed=True):
                    rows.append(dict(animal=mouse, experiment="edu", timepoint=visit, radial_bin=A.band_name(lo, hi),
                                     frac_depth=round(float(b), 3), n_cells=len(a), n_active=int(a.sum())))
    t = pd.DataFrame(rows)
    t["pct_active"] = (100 * t["n_active"] / t["n_cells"]).round(2)
    t.to_csv(out(out_dir, OUTPUTS[0]), index=False)
    pd.DataFrame(thickness).to_csv(out(out_dir, OUTPUTS[1]), index=False)


if __name__ == "__main__":
    main(sys.argv[1])
