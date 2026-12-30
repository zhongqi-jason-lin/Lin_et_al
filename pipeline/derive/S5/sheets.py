"""The values of Data S10 (fig. S5) from the tables of this folder's scripts. The days count from the last tamoxifen injection."""
import json

import pandas as pd
from common import ecad
from common.paths import lab_name

X, Y, DAY = "Stacking above random (% of maximum)", "Polarized nuclei in suprabasal layer (%)", "Day (days after last tamoxifen injection)"


def sheets(tables):
    change = pd.read_csv(tables / "A/change_per_mouse.csv").query(f"visit == '{lab_name('Day 17')}'").set_index("mouse").rename_axis("Mouse")
    stacking = pd.read_csv(tables / "D/stacking.csv").query("day == 17")
    stacking.index = stacking["animal"].str.replace("-", " ").map(ecad.named).rename("Mouse")
    early = pd.read_csv(tables / "E/s5e_day3.csv").set_index("mouse")[["x_d3", "y_d3"]].set_axis([X, Y], axis=1)
    late = pd.DataFrame(json.loads((tables / "E/stacking_v_polarization.json").read_text())["per_mouse"]).set_index("mouse")[["x", "y"]].set_axis([X, Y], axis=1)
    return {
        "fig. S5A": change[["thickness"]].set_axis(["Change in epidermal thickness, day 3 to day 17 (µm)"], axis=1),
        "fig. S5B": change[["basalc"]].set_axis(["Change in basal cell number (nuclei up to 8.5 µm above collagen), day 3 to day 17 (%)"], axis=1),
        "fig. S5D": (100 * stacking[["stacking_above_chance"]]).set_axis(["Stacking above random, day 17 (% of maximum)"], axis=1),
        "fig. S5E": pd.concat({3: early.rename(ecad.named), 17: late.rename(ecad.named)}, names=[DAY, "Mouse"])}
