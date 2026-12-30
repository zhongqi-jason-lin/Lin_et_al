"""K10MS2 curve of Fig 4 C: every first-visit nucleus of the 4 tracked K10MS2 mice with its distance from the collagen and
its polarization index (PI_3D) from the 0-h PI census of the 11 first-visit regions (K10MS2 mice 1, 7 and 8,
ROI1-3; mouse 13, ROI1-2). Keeps the three columns panel C reads and copies each cell's text unchanged so the
numbers parse to the same floats."""
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.paths import inp, out  # noqa: E402

OUTPUTS = ["tables/C/nuclei_depth_pi.csv"]
CENSUS = "downstream/K10patterning_singlecell_tracking/pi_dynamics/data/pi_k10_0h_census.csv"


def main(out_dir):
    with open(inp(CENSUS), newline="") as f, open(out(out_dir, OUTPUTS[0]), "w", newline="") as g:
        w = csv.writer(g, lineterminator="\n")
        w.writerow(["mouse", "distance_above_collagen_um", "PI_3D"])
        for row in csv.DictReader(f):
            w.writerow([row["animal_key"], row["distance_above_collagen_um"], row["PI_3D"]])


if __name__ == "__main__":
    main(sys.argv[1])
