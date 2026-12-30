"""Fig. 4I: two tracked cells at 0, 24 and 48 h (K10-mNeonGreen mouse 1, ROI2).

  followed_tiles.npz        150 x 150 px at the cell's plane per cell and visit: K10-mNeonGreen (k) and H2B (h). At 24 and 48 h the plane is
                            histogram-matched to the cell's plane at 0 h (skimage match_histograms)
  followed_cells.json       the cells (top row: integrating, bottom row: integrated), and per visit the outline of the nucleus (an ellipse:
                            center, half axes, angle, px), the center of its EDU (px) and the protein polarization index (PI_ungated_amp)
  tile_display_range.json   the display range of H2B

The cells were tracked manually (annotations.csv: per step the label of the cell and of the same cell at the next visit). Their index is that
of 03_measurements/k10mng_protein_polarization/."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from skimage.exposure import match_histograms

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.paths import K10MNG, inp, lab_name, out  # noqa: E402

FIELD = f"{K10MNG[1].id}_ROI2"
MOVIES = f"downstream/paper_inputs/{lab_name('K10MNG unmixed')}/out"
STACK = f"{MOVIES}/protein/{FIELD}/{FIELD}_timelapse_prealign.tif"                           # visit, z, channel, y, x
TRACKS = f"{MOVIES}/packets/{FIELD}/annotations.csv"
INDEX = "downstream/paper_inputs/k10mng_protein/index/pi_allcells_{}_{}.csv"
VISITS, SHOWN, SIDE = ("0h", "12h", "24h", "36h", "48h"), ("0h", "24h", "48h"), 150
# cell: per visit shown (plane, left, top) of the image, outline of the nucleus, center of the EDU
CELLS = {"usr_0020": [((35, 140, 329), [95.452, 50.882, 20.094, 12.035, 0.012], [74.58, 75.16]),
                      ((30, 143, 329), [79.053, 62.356, 20.205, 13.995, 2.868], [75.47, 75.05]),
                      ((26, 143, 326), [80.29, 70.363, 21.185, 15.498, 2.83], [75.27, 74.51])],
         "usr_0080": [((41, 443, 155), [49.952, 83.839, 15.028, 14.721, 2.49], [75.2, 75.45]),
                      ((38, 443, 160), [50.946, 80.43, 16.026, 15.276, 1.19], [74.98, 75.31]),
                      ((34, 440, 160), [56.956, 79.535, 16.799, 15.585, 2.133], [75.49, 74.85])]}
H2B_RANGE = [0.0, 6482.480122558602]                             # 1st to 99.7th percentile over the images of the field's tracked cells
OUTPUTS = ["images/I/followed_tiles.npz", "images/I/followed_cells.json", "images/I/tile_display_range.json"]


def labels(cell):
    """{visit: label of the cell}"""
    steps, out = pd.read_csv(inp(TRACKS)).query("gt_track_id == @cell").set_index("step"), {}
    for before, after in zip(VISITS, VISITS[1:]):
        out[before], out[after] = (int(v) for v in steps.loc[f"{before}->{after}", ["parent_label", "blinded_child_labels"]])
    return out


def main(out_dir):
    stack, tiles, places = tifffile.memmap(inp(STACK)), {}, {}
    index = {visit: pd.read_csv(inp(INDEX.format(FIELD, visit))).set_index("native_label")["PI_ungated_amp"] for visit in SHOWN}
    for cell, visits in CELLS.items():
        label = labels(cell)
        for visit, ((z, x, y), oval, circle) in zip(SHOWN, visits):
            for name, channel in (("k", 1), ("h", 2)):
                plane = np.asarray(stack[VISITS.index(visit), z, channel])
                if visit != "0h":
                    plane = match_histograms(plane, np.asarray(stack[0, visits[0][0][0], channel]))
                tiles[f"{cell}|{visit}|{name}"] = plane.astype(np.float32)[y:y + SIDE, x:x + SIDE]
            places[f"{cell}|{visit}"] = dict(oval=oval, circle=circle, pi=float(index[visit][label[visit]]))
    np.savez_compressed(out(out_dir, OUTPUTS[0]), **tiles)
    top, bottom = CELLS
    out(out_dir, OUTPUTS[1]).write_text(json.dumps(dict(top=top, uniform=bottom, visits=SHOWN, side=SIDE, visit=places), indent=1) + "\n")
    out(out_dir, OUTPUTS[2]).write_text(json.dumps(dict(h2b=H2B_RANGE)) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
