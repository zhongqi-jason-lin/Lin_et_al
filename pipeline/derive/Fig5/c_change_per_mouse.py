"""Fig 5 C: change in suprabasal cell number (%) from day 3 to day 17 per mouse in 17 mice (control 5, Ecad-het 6, Ecad-homo 6).

Suprabasal cells = nuclei more than 8.5 um above the collagen in the imaged field. Change = (day 17 / day 3 - 1) x 100. A mouse
imaged in several fields carries the mean of its fields' changes (common/ecad.py).
Rows sorted by group and mouse."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import ecad  # noqa: E402
from common.paths import out  # noqa: E402

OUTPUTS = ["tables/C/change_per_mouse.csv"]


def main(out_dir):
    t = ecad.change(ecad.visits(), "suprabasal_cells").rename("supra").reset_index()
    t["mouse"], t["group"] = t.mouse.map(ecad.named), t.genotype.replace("CTR", "Control")
    t[["mouse", "group", "supra"]].sort_values(["group", "mouse"]).to_csv(out(out_dir, OUTPUTS[0]), index=False)


if __name__ == "__main__":
    main(sys.argv[1])
