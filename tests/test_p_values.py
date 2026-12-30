"""Every P value printed in the paper is computed again from the paper's data files by the figures' own code and compared with the sheets "P values"
of these files. Three need random draws that start from more than the sheets hold (Fig. 2A in the Methods, fig. S5E). They are read from the sheet
of the P values, and only the correlations of fig. S5E are computed again."""
import importlib
import re
import sys
from pathlib import Path

import data_s
import numpy as np
import pandas as pd
import pytest
from scipy import stats

REPO = Path(__file__).resolve().parents[1]


def code(figure):
    sys.path.insert(0, str(REPO / "figures" / figure / "code"))
    return importlib.import_module(figure.lower())


def ripley():
    """The mice's z combined by Stouffer's method with Holm's correction over the three curves of the heterotypic plot"""
    z = data_s.sheet("Fig. 2A ripley per mouse").query("Plot == 'Heterotypic'").groupby("Curve")["z"]
    p = 2 * stats.norm.sf(abs(z.sum() / np.sqrt(z.size())))
    order = np.argsort(p)
    p[order] = np.maximum.accumulate(np.minimum(1, p[order] * (3 - np.arange(3))))
    return p[p < 0.05]


def condition(figure, values):
    return code(figure).condition_test(values)[0]


def stacking_and_polarization():
    for day, t in data_s.sheet("fig. S5E").groupby("Day (days after last tamoxifen injection)"):
        r, p = code("S5").correlation(day)
        assert stats.spearmanr(t[code("S5").X], t[code("S5").Y]).statistic == pytest.approx(r, abs=5e-4)
        yield p


COMPUTED = {
    "Fig. 1E": lambda: [code("Fig1").size_and(m)[3] for m, *_ in code("Fig1").E_MEASURES],
    "Fig. 2A": ripley,
    "Methods (ever-active cells)": lambda: data_s.p_values("Fig. 2A")["P"].tail(1),
    "Fig. 3B, C": lambda: [condition("Fig3", code("Fig3").test_table(p)) for p in "BC"],
    "Fig. 3E": lambda: [condition("Fig3", code("Fig3").test_table("E"))],
    "Fig. 3G′, H′": lambda: [code("Fig3").distance_test(p)[0] for p in ("G′", "H′")],
    "Fig. 4B": lambda: [code("Fig4").tukey_test()[pair] for pair in ((0, 1), (2, 3), (1, 3))],
    "Fig. 4B legend (polarized K10 v random K14)": lambda: [code("Fig4").tukey_test()[0, 3]],
    "Fig. 4C": lambda: [code("Fig4").height_test()],
    "Fig. 4D": lambda: [code("Fig4").distance_test()],
    "Fig. 4E": lambda: [code("Fig4").pi_and_track_length()[1]],
    "Fig. 4H′": lambda: [code("Fig4").protein_index()[1]],
    "Fig. 5C": lambda: code("Fig5").suprabasal_change()[1].values(),
    "Fig. 5D": lambda: code("Fig5").edu_density()[1].values(),
    "Fig. 5F": lambda: code("Fig5").center_of_mass_tests().values(),
    "Fig. 5G": lambda: code("Fig5").slope_tests().values(),
    "fig. S2F": lambda: [code("S2").test_of_cells(m)[1] for m, *_ in code("S2").F_MEASURES],
    "fig. S3A": lambda: [condition("S3", code("S3").basal_change().query("sample != 'Pre-induction'"))],
    "fig. S3C": lambda: [code("S3").k10_protein(layer)[1] for layer in ("basal stem cell layer", "suprabasal layers")],
    "fig. S3D": lambda: code("S3").cells_back()[1].values(),
    "fig. S3F": lambda: [p for _, p in code("S3").exposed_area().values()],
    "fig. S4G": lambda: [code("S4").track_lengths()[2]],
    "fig. S4H": lambda: [p for interval in ("12 h", "24 h") for p in code("S4").dynamic_cells(interval)[1]],
    "fig. S5A": lambda: code("S5").change("A")[1].values(),
    "fig. S5B": lambda: code("S5").change("B")[1].values(),
    "fig. S5D": lambda: code("S5").stacking()[1].values(),
    "fig. S5E": stacking_and_polarization,
}
ROWS = re.findall(r"^\| ((?:Fig|fig|Methods).*?) \|", (REPO / "docs/P_VALUES.md").read_text(), re.M)
# where a row's P values stand in the sheet when they are not in all rows of the panel of its name: the panels and their rows in the order of COMPUTED
POLARIZED_V_K14 = "Fig. 4B legend (polarized K10 v random K14)"
SHEET_PANELS = {"Methods (ever-active cells)": ["Fig. 2A"], "Fig. 3B, C": ["Fig. 3B", "Fig. 3C"], "Fig. 3G′, H′": ["Fig. 3G′", "Fig. 3H′"],
                POLARIZED_V_K14: ["Fig. 4B"]}
SHEET_ROWS = {"Fig. 2A": [0, 1], "Methods (ever-active cells)": [2], "Fig. 4B": [0, 1, 2], POLARIZED_V_K14: [3], "Fig. 5F": [2, 1, 0],
              "Fig. 5G": [2, 1, 0]}


def test_every_row_is_computed():
    assert ROWS == list(COMPUTED)


@pytest.mark.parametrize("panel", COMPUTED)
def test_against_the_sheet(panel):
    rows = pd.concat([data_s.p_values(p) for p in SHEET_PANELS.get(panel, [panel])])
    if panel in SHEET_ROWS:
        rows = rows.iloc[SHEET_ROWS[panel]]
    computed = [float(p) for p in COMPUTED[panel]()]
    assert len(computed) == len(rows), computed
    for p, there in zip(computed, rows["P adjusted"].where(rows["P adjusted"].notna(), rows["P"])):
        if str(there).startswith("<"):                           # the sheets give very small ones as "<0.0001"
            assert p < float(there[1:]), computed
        else:
            assert p == pytest.approx(there, rel=1e-4, abs=0), computed
