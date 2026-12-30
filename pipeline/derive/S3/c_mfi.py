"""Fig. S3C: K10 protein fluorescence per mouse (3 control, 3 HRas) in the basal and the suprabasal cells. It was measured manually on the
immunofluorescence images (each value = the mean of 2-3 regions minus their background) and read from the Prism files of the measurements."""
import csv
import json
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.paths import STAINED, inp, out  # noqa: E402

BASAL = "downstream/paper_inputs/hras_dot_offsets/wt/Main_figures/Fig2/data/D/source/*_Hras IF analysis.prism"
SUPRABASAL = "downstream/paper_inputs/hras_prism_file/inputs/*_Hras_IF_analysis.prism"
OUTPUTS = ["tables/C/S3-k10_protein_basal_per_mouse.csv", "tables/C/S3-k10_protein_suprabasal_per_mouse.csv"]
TABLES = ((BASAL, "K10", {"CTR": (STAINED[1].tag, STAINED[3].tag, STAINED[5].tag), "HRAS": (STAINED[6].tag, STAINED[2].tag, STAINED[4].tag)}),
          (SUPRABASAL, "K10 suprabasal analysis", {"CTR": "123", "HRAS": "123"}))


def prism_table(path, title):
    """The rows of numbers of a data sheet of a Prism file: one column per group"""
    z = zipfile.ZipFile(inp(path))
    sheets = [json.loads(z.read(f"data/sheets/{s}/sheet.json")) for s in json.loads(z.read("document.json"))["sheets"]["data"]]
    sheet = next(s for s in sheets if s["title"] == title)
    rows = [r.split(",") for r in z.read(f"data/tables/{sheet['table']['uid']}/data.csv").decode().splitlines()]
    return [[float(v) for v in r[:2]] for r in rows if r[0].strip()]


def main(out_dir):
    for rel, (path, title, mice) in zip(OUTPUTS, TABLES):
        rows = prism_table(path, title)
        with open(out(out_dir, rel), "w", newline="") as fh:
            table = csv.writer(fh, lineterminator="\n")
            table.writerow(["condition", "mouse", "value"])
            for k, (condition, names) in enumerate(mice.items()):
                table.writerows([condition, name, row[k]] for name, row in zip(names, rows))


if __name__ == "__main__":
    main(sys.argv[1])
