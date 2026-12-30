"""Fig. 3G′: density of the basal nuclei (up to 8.5 um above the collagen) around the ablated region per mouse, visit and distance from
its edge (0-20, 20-60 and 60-100 um). Mice and rules: common/ablation.py.

n_cells = the basal nuclei of the band. area_fov_um2 = the band's area inside the imaged epidermis: the band is drawn around the ablation
center moved into the registered images (an affine fit of the visit's nuclei) and cut with the area imaged at every visit.
density_per_1000um2 = n_cells per 1000 um2 of it, pct_relative_to_0h = the density relative to the same band at 0 h.
Needs pyarrow. Seconds."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import ablation as A  # noqa: E402
from common.paths import out  # noqa: E402

OUTPUTS = ["tables/Gprime/Fig3-ablation_radial_binned.csv"]
BASAL_TOP_UM = 8.5
QUANTITY = "basal nuclear density, % of the band's own 0 h (edge-corrected)"


def main(out_dir):
    centers, rows = A.centers(), []
    for mouse in A.MICE:
        imaged = np.load(A.file(mouse, "registered/ablated_valid_ife.npz"))["valid_ife"]
        yy, xx = np.mgrid[0:imaged.shape[0], 0:imaged.shape[1]]
        at_0h = {}
        for visit in A.VISITS:
            cells = A.visit_nuclei(mouse, visit)
            field = np.c_[cells.native_centroid_x_vox, cells.native_centroid_y_vox, np.ones(len(cells))].astype(float)
            registered = np.c_[cells.matched_centroid_x_vox, cells.matched_centroid_y_vox].astype(float)
            affine, *_ = np.linalg.lstsq(field, registered, rcond=None)
            x, y = np.array([*centers[mouse, visit], 1.0]) @ affine
            radius = np.hypot(xx - x, yy - y) * A.XY_UM
            distance = A.distance_um(cells, centers[mouse, visit]).to_numpy()
            basal = cells.distance_above_collagen_um.to_numpy(float) <= BASAL_TOP_UM
            for lo, hi in A.BANDS_UM:
                n = int((basal & (distance >= lo) & (distance < hi)).sum())
                ring = (radius >= A.RADIUS_UM + lo) & (radius < A.RADIUS_UM + hi)
                area = float((ring & imaged).sum()) * A.XY_UM ** 2
                density = 1000 * n / area
                at_0h.setdefault((lo, hi), density)
                rows.append(dict(animal=mouse, experiment="edu", timepoint=visit, bin=A.band_name(lo, hi), bin_lo=lo, bin_hi=hi,
                                 n_cells=n, area_fov_um2=round(area, 1), density_per_1000um2=round(density, 4),
                                 pct_relative_to_0h=round(100 * density / at_0h[lo, hi], 3), quantity=QUANTITY))
    pd.DataFrame(rows).to_csv(out(out_dir, OUTPUTS[0]), index=False)


if __name__ == "__main__":
    main(sys.argv[1])
