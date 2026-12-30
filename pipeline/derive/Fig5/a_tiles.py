"""Fig. 5A: the side views of the E-cadherin staining: E-cadherin green, nuclei (K14-H2BmCh or SiR-DNA) magenta, collagen (SHG) blue.
Fig5A_<genotype>_<day>.png, and Fig5A_collagen_lines.json: the row of the collagen line in every column of each image (pixel edges from
the top, common/collagen_line.py).

The side views were cut from the stained stacks of one mouse each at places picked manually. They are turned so that the collagen's edge is level:
  image        plane   center (px)   turned by
  CTR_day3     32      1536, 1532    179 deg
  CTR_day18    22      608, 372      3.05 deg
  homo_day3    19      336, 776      -31.13 deg
  homo_day18   39      1533, 312     -4.33 deg
Each image is the central 72.6 um and as high as its partner in B. Linear display: E-cadherin with one range for the four images (30th to
99.8th percentile of the two control images, white point 10 % lower), SHG per image (30th to 99.8th percentile), nuclei per image so that
the levels in and between the nuclei are those of B's Ecad-homo images."""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.filters import threshold_otsu

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.collagen_line import collagen_line  # noqa: E402
from common.paths import inp, out  # noqa: E402

CUTS = "downstream/paper_inputs/ecad_staining_cuts/work"
# image: (file, name of the cut in it, um per pixel, rows, rows above the collagen). In the names of the files 0 is day 3 and 15 is day 18.
IMAGES = {"CTR_day3": (f"{CUTS}/v6/cand_ctr0_cuts.npz", "ctr0b_z32_x1536_y1532", 0.266667, slice(223, 335), 88),
          "CTR_day18": (f"{CUTS}/v4/cand_ctr15_top_cuts.npy", 0, 0.27, slice(239, 354), 91),
          "homo_day3": (f"{CUTS}/v6/cand_homo0_cuts.npz", "homo0a_z19_x336_y776", 0.266667, slice(222, 357), 112),
          "homo_day18": ("downstream/paper_inputs/ecad_image_windows/work/homo15_orange.npz", "window", 0.27, slice(199, 353), 131)}
WIDTH_UM = 269 * 0.27
REFERENCE = "repo:figures/Fig5/images/B/Fig5B_homo_{}.png"
BELOW_COLLAGEN = 24                                              # rows of B's images
OUTPUTS = ["images/A/Fig5A_CTR_day3.png", "images/A/Fig5A_CTR_day18.png", "images/A/Fig5A_homo_day3.png", "images/A/Fig5A_homo_day18.png",
           "images/A/Fig5A_collagen_lines.json"]


def side_view(file, name, um_per_px, rows, _):
    """E-cadherin, nuclei and SHG of the image"""
    cut = np.load(inp(file))[name].astype(np.float32)
    if len(cut) > 3:                                             # channel 1 is not shown
        cut = cut[[0, 2, 3]]
    width = int(round(WIDTH_UM / um_per_px))
    left = (cut.shape[2] - width) // 2
    return cut[:, rows, left:left + width]


def levels(image):
    """The level between and in the nuclei: the medians below and above Otsu's threshold"""
    t = threshold_otsu(image)
    return float(np.median(image[image <= t])), float(np.median(image[image > t]))


def display(image, black, white):
    return np.clip((image - black) / (white - black), 0, 1)


def main(out_dir):
    views = {k: side_view(*v) for k, v in IMAGES.items()}
    black, white = map(float, np.percentile(np.concatenate([views[k][0].ravel() for k in ("CTR_day3", "CTR_day18")]), [30, 99.8]))
    white = black + (white - black) / 1.10
    b = [np.asarray(Image.open(inp(REFERENCE.format(day))))[:-BELOW_COLLAGEN, :, 0].astype(float).ravel() for day in ("day3", "day17")]
    between_b, in_b = (v / 255 for v in levels(np.concatenate(b)))
    lines = {}
    for name, (ecad, nuclei, shg) in views.items():
        between, within = levels(nuclei[:IMAGES[name][4]].astype(float))
        per_count = (in_b - between_b) / (within - between)
        zero = between - between_b / per_count
        magenta = display(nuclei, zero, zero + 1 / per_count)
        rgb = np.clip(np.dstack([magenta, display(ecad, black, white), magenta + display(shg, *np.percentile(shg, [30, 99.8]))]), 0, 1)
        Image.fromarray((rgb * 255).astype(np.uint8)).save(out(out_dir, f"images/A/Fig5A_{name}.png"))
        lines[name] = collagen_line(nuclei, shg, IMAGES[name][2]).tolist()
    out(out_dir, OUTPUTS[-1]).write_text(json.dumps(lines) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
