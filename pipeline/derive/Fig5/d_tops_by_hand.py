"""Methods, EDU density: the EDU tops found by the rule (common/edu.py, edu_tops) against the tops called manually, in the three control mice
with one imaged field on day 17. Counted: tops whose center lies in the interfollicular epidermis. A top agrees when both call the same nucleus.

recovered = share of the tops called manually that the rule finds, confirmed = share of the rule's tops that were called manually."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import edu as E  # noqa: E402
from common.paths import ECAD, inp, lab_name, out  # noqa: E402

OUTPUTS = ["tables/D/tops_by_hand.csv"]
BY_HAND = f"downstream/column_annotator/ecad_revisit/corrected/CTR_{{}}_{lab_name('field')}_2weeks_caps_corrected.csv"
MICE = {ECAD[5].dash: ECAD[5].folder, ECAD[1].dash: ECAD[1].folder, ECAD[6].dash: ECAD[6].folder}      # mouse: its folder


def main(out_dir):
    rows = []
    for mouse, folder in MICE.items():
        ife = E.ife_of("CTR", folder)
        xy, height, label = E.load("CTR", mouse, "bundle", "CTR", folder, "2weeks")
        tops = E.edu_tops(xy, height)
        rule = set(label[tops][E.in_ife(xy[tops], ife)])
        t = pd.read_csv(inp(BY_HAND.format(mouse)))
        hand = set(t.label[E.in_ife(t[["x_um", "y_um"]].to_numpy(float), ife)].astype(int))
        both = len(rule & hand)
        rows.append(dict(mouse=mouse, by_hand=len(hand), by_rule=len(rule), both=both, recovered=both / len(hand), confirmed=both / len(rule)))
    table = pd.DataFrame(rows)
    print(table.round(3).to_string(index=False))
    table.to_csv(out(out_dir, OUTPUTS[0]), index=False)


if __name__ == "__main__":
    main(sys.argv[1])
