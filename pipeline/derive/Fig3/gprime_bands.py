"""Image of Fig. 3G′: Fig3Gprime_map.png has the basal nuclei (up to 8.5 um above the collagen) of the field of Fig. 3G at 0 h (K10MS2
mouse 9) in a 240-um square around the ablation center. Each nucleus is its mask seen from above with a black outline. It is colored by the distance
of its center from the edge of the ablated region (0-20, 20-60 and 60-100 um, farther ones gray, inside the region light gray). Dark gray =
outside the area imaged at every visit. Fig3Gprime_map.json: the side of the square and the circle of the region."""
import json
import sys
from pathlib import Path

import numpy as np
import tifffile
from matplotlib.colors import to_rgb
from PIL import Image
from skimage.segmentation import find_boundaries

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _ablation_images as I  # noqa: E402
from common import ablation as A  # noqa: E402
from common.paths import out  # noqa: E402

OUTPUTS = ["images/Gprime/Fig3Gprime_map.png", "images/Gprime/Fig3Gprime_map.json"]
SQUARE_UM = 240.0
BASAL_TOP_UM = 8.5
BAND_COLORS, FAR_GRAY = ("#ef4237", "#ffa500", "#4878cf"), "#484848"
INSIDE_GRAY, NOT_IMAGED_GRAY = 0.75, 0.16


def main(out_dir):
    x0, y0, n = I.window(SQUARE_UM)
    square = (slice(y0, y0 + n), slice(x0, x0 + n))
    cells = A.visit_nuclei(I.MOUSE, "0h")
    cells = cells[cells.distance_above_collagen_um <= BASAL_TOP_UM]
    distance = A.distance_um(cells, A.centers()[I.MOUSE, "0h"]).to_numpy()
    colors = np.tile(to_rgb(FAR_GRAY), (len(cells), 1))
    for (lo, hi), color in zip(A.BANDS_UM, BAND_COLORS):
        colors[(distance >= lo) & (distance < hi)] = to_rgb(color)
    colors[distance < 0] = INSIDE_GRAY

    masks = tifffile.imread(A.file(I.MOUSE, "0h/*_flat_refined_matched_nucleus_masks.tif"))[(slice(None), *square)]
    label = cells.label.to_numpy()
    seen = np.where(np.isin(masks, label), masks, 0).max(0)
    lookup = np.zeros((max(seen.max(), label.max()) + 1, 3))
    lookup[label] = colors
    image = lookup[seen]
    image[find_boundaries(seen, mode="inner")] = 0.0
    imaged = np.load(A.file(I.MOUSE, "registered/ablated_valid_ife.npz"))["valid_ife"][square]
    image[~imaged & (seen == 0)] = NOT_IMAGED_GRAY
    Image.fromarray((image * 255).round().astype(np.uint8)).save(out(out_dir, OUTPUTS[0]))
    center = [(c - o) * A.XY_UM for c, o in zip(I.center(), (x0, y0))]
    out(out_dir, OUTPUTS[1]).write_text(json.dumps(dict(
        field_um=n * A.XY_UM, center_um=center, circle_radius_um=A.RADIUS_UM), indent=1) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
