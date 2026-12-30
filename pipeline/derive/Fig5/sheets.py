"""The values of Data S5 (Fig. 5) from the tables of this folder's scripts. The days count from the last tamoxifen injection."""
import json

import pandas as pd
from common import ecad
from common.paths import lab_name

DAYS = {lab_name("Day 3"): 3, lab_name("Day 17"): 17}
GENOTYPES = {"Control": "CTR", "Ecad het": "Ecad-het", "Ecad knockout": "Ecad-homo", "Ecad-cKO": "Ecad-homo"}
DAY = "Day (days after last tamoxifen injection)"


def curves(t, height, name):
    t = t.dropna(subset=["mean"]).rename(columns={"group": "genotype"})
    t = t.assign(genotype=t["genotype"].replace(GENOTYPES), visit=t["visit"].map(DAYS)).rename(columns={"genotype": "Genotype", "visit": DAY, height: "Fractional distance above collagen, bin center (fraction of thickness)"})
    t = t.set_index(["Genotype", DAY, "Fractional distance above collagen, bin center (fraction of thickness)"])[["mean", "sem"]]
    return t.set_axis([f"Mean {name}", f"SEM {name}"], axis=1)


def center_of_mass(c):
    """Each mouse's change (day 17 - day 3) in the center of mass of its curve over the bins 0.075-0.875. A mouse imaged in several fields counts with
    the mean of its fields"""
    c = c[c["frac_depth"].between(0.074, 0.876)]
    weighted = c.assign(at=c["frac_depth"] * c["pct"]).groupby(["mouse", "visit", "field"])[["at", "pct"]].sum()
    center = (weighted["at"] / weighted["pct"]).groupby(["mouse", "visit"]).mean().unstack("visit")
    return center[lab_name("Day 17")] - center[lab_name("Day 3")]


def sheets(tables):
    def by_mouse(values, name):
        """One value per mouse by the name of the mouse in the sheets"""
        return values.rename(lambda mouse: mouse if " tag " in mouse else ecad.named(mouse.replace("-", " "))).rename_axis("Mouse").to_frame(name)
    density = pd.DataFrame(json.loads((tables / "D/day17_density.json").read_text())["per_mouse"])
    percent = pd.read_csv(tables / "E/tables_per_mouse_visit.csv")
    percent["Mouse"], percent["visit"] = percent["mouse"].map(ecad.named), percent["visit"].map(DAYS)
    return {
        "Fig. 5C": by_mouse(pd.read_csv(tables / "C/change_per_mouse.csv").set_index("mouse")["supra"], "Change in suprabasal cell number, day 3 to day 17 (%)"),
        "Fig. 5D": by_mouse(density.set_index("animal")["d17"], "EDU density, day 17 (EDUs per 10,000 µm² of interfollicular epidermis)"),
        "Fig. 5E": percent.rename(columns={"visit": DAY, "pct": "K10-transcribing cells (%)"}).set_index(["Mouse", DAY])[["K10-transcribing cells (%)"]],
        "Fig. 5F": curves(pd.read_csv(tables / "F/tables_drawn_curves_frac.csv"), "frac_depth", "K10-transcribing cells (%)"),
        "Fig. 5F test": by_mouse(center_of_mass(pd.read_csv(tables / "F/curves_per_mouse_frac.csv")), "Change in center of mass, day 3 to day 17 (fraction of thickness)"),
        "Fig. 5G": curves(pd.read_csv(tables / "G/n3_frac_curves_day.csv"), "bin", "nuclei with polarized transcript (%)"),
        "Fig. 5G test": by_mouse(pd.read_csv(tables / "G/ecad_5G_test_per_mouse.csv").set_index("mouse")["change"],
                                 "Change in slope, day 3 to day 17 (percentage points per 0.1 of thickness)")}
