"""Plot of Fig. 4H: the protein polarization index (PI_ungated_amp) of the K10-mNeonGreen cells classified manually at 0 h in 3 mice
(mouse 1 ROI2, mice 2 and 3 ROI1).

From the tables of 03_measurements/k10mng_protein_polarization/protein_index.py (type 1 = polarized, 5 = uniform) without the
cells whose nucleus is not valid (cell_valid)."""
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.paths import K10MNG, inp, out  # noqa: E402

OUTPUTS = ["tables/Hprime/cells_pi.csv"]
INDEX = "downstream/paper_inputs/k10mng_protein/index"
FILES = {f"{K10MNG[2].name} (ROI1)": f"{INDEX}/{K10MNG[2].id}_ROI1_pick_benchmark.csv", f"{K10MNG[3].name} (ROI1)": f"{INDEX}/{K10MNG[3].id}_ROI1_pick_benchmark.csv",
         f"{K10MNG[1].name} (ROI2)": f"{INDEX}/{K10MNG[1].id}_ROI2_pick_benchmark.csv"}
CLASS = {"1": "polarized", "5": "uniform"}


def main(out_dir):
    with open(out(out_dir, OUTPUTS[0]), "w", newline="") as g:
        w = csv.writer(g, lineterminator="\n")
        w.writerow(["mouse", "class", "PI"])
        for mouse, f in FILES.items():
            with open(inp(f), newline="") as fh:
                for r in csv.DictReader(fh):
                    if r.get("cell_valid") == "False" or r["PI_ungated_amp"] == "" or r["type"] not in CLASS:
                        continue
                    w.writerow([mouse, CLASS[r["type"]], r["PI_ungated_amp"]])


if __name__ == "__main__":
    main(sys.argv[1])
