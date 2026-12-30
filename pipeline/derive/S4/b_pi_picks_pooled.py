"""Fig. S4B: the polarized and the uniform cells of the 4 tracked K10MS2 fields with their PI_3D (an = the mouse). They were picked and
classified manually in Cell Counter at 0 h."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.paths import K10MS2, inp, out  # noqa: E402

OUTPUTS = ["tables/B/pi_picks_pooled.csv"]
DATA = "downstream/K10patterning_singlecell_tracking/pi_dynamics/data"
FIELDS = {K10MS2[8].tag: f"WTrev_{K10MS2[8].id}_ROI1", K10MS2[1].tag: f"WTrev_{K10MS2[1].id}_ROI1", K10MS2[7].tag: f"WTrev_{K10MS2[7].id}_ROI1",
          K10MS2[13].tag: f"{K10MS2[13].id}_ROI2"}


def main(out_dir):
    parts = [pd.read_csv(inp(f"{DATA}/{field}/pi_picks_bgvariants.csv")).assign(an=an) for an, field in FIELDS.items()]
    t = pd.concat(parts, ignore_index=True).rename(columns={"PI_3D_adaptive": "PI_3D"})
    t[["an", "class", "PI_3D"]].to_csv(out(out_dir, OUTPUTS[0]), index=False)


if __name__ == "__main__":
    main(sys.argv[1])
