"""K14MS2 curve of Fig 4 C: every interfollicular census nucleus of the 4 K14MS2 control mice (_k14.py) with its distance
from the collagen and its PI_3D (7,010 nuclei)."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _k14  # noqa: E402
from common.paths import out  # noqa: E402

OUTPUTS = ["tables/C/k14_nuclei_depth_pi.csv"]


def main(out_dir):
    c = _k14.census()
    c = c[c.in_valid_ife]
    pd.DataFrame({"mouse": c.animal_key, "distance_above_collagen_um": c.distance_above_collagen_um,
                  "PI_3D": c.PI_3D}).to_csv(out(out_dir, OUTPUTS[0]), index=False)


if __name__ == "__main__":
    main(sys.argv[1])
