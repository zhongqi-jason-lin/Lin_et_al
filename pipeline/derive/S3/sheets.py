"""The values of Data S8 (fig. S3) from the tables of this folder's scripts and, for A, of ../Fig3/bcef_hras_tables.py."""
import importlib.util
from pathlib import Path

import pandas as pd
from common.curves import fraction_curve
from common.paths import K10MS2

VISITS = {"Preinduce": "Pre-induction", "D3": "Day 3", "D7": "Day 7"}


def hours(visit):
    return visit.str.replace("h", " h")


def basal_change():
    """Each mouse's change in the number of basal cells from preinduction (%)"""
    spec = importlib.util.spec_from_file_location("hras_tables", Path(__file__).resolve().parents[1] / "Fig3/bcef_hras_tables.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    n = module.all_nuclei().replace({"sample": VISITS}).groupby(["animal", "sample"])["basal"].sum().unstack()
    change = 100 * n.div(n["Pre-induction"], axis=0) - 100
    return change.stack().rename_axis(["Mouse", "Visit"]).to_frame("Change in basal cell number from pre-induction (%)")


def live_cells(t):
    """Live nuclei in the ablated region as % of its nuclei at 0 h (none is alive at 0 h)"""
    t = t.assign(percent=100 * t["n_live"] / t["n_0h"], time=hours(t["timepoint"]))
    t = pd.concat([t, pd.DataFrame(dict(animal=t["animal"].unique(), time="0 h", percent=0.0))])
    return t.set_index(["animal", "time"])[["percent"]].rename_axis(["Mouse", "Time after ablation"]).set_axis(["Live cells (% of the region's 0 hours nuclei)"], axis=1)


def curves(t):
    """K10-transcribing cells near and far from the ablated region by distance from the collagen as a fraction of the thickness of the field: mean
    and SEM of the mice"""
    t = t.assign(cell_count=t["n_cells"], pct=100 * t["n_active"] / t["n_cells"], band=t["radial_bin"].str.replace("–", "-"), time=hours(t["timepoint"]))
    t = pd.concat({key: fraction_curve(g) for key, g in t.groupby(["band", "time"])})
    return t.rename_axis(["Distance band from the ablated-region edge", "Time after ablation", "Fractional distance from collagen (bin center)"]).set_axis(
        ["Plotted line: mean, 3-bin rolling (%)", "Plotted band: SEM, 3-bin rolling (%)"], axis=1)


def exposed_area(t):
    """One row per region, mouse and time"""
    mice = {K10MS2[11].words: K10MS2[11].folder, K10MS2[10].words: K10MS2[10].folder, K10MS2[12].words: K10MS2[12].folder,
            K10MS2[9].words: K10MS2[9].folder}
    t = t.assign(Region=t["group"].map({"Unablated": "unablated EDUs", "Ablated": "ablated region"}), Mouse=t["mouse"].map(mice)).set_index(["Region", "Mouse"])
    columns = {"R": "Suprabasal area exposed relative to random (ratio)", "thickness": "Epidermal thickness of the field (µm)"}
    out = {time: pd.DataFrame({columns["R"]: t[f"R_{visit}"], columns["thickness"]: t[f"thickness_{visit}_um"]}) for visit, time in (("0h", "0 h"), ("24h", "24 h"))}
    return pd.concat(out, names=["Time after ablation"])


def sheets(tables):
    protein = pd.concat({layer: pd.read_csv(tables / f"C/S3-k10_protein_{name}_per_mouse.csv")["value"]
                         for layer, name in (("basal stem cell layer", "basal"), ("suprabasal layers", "suprabasal"))}, names=["Layer"])
    return {
        "fig. S3A": basal_change(),
        "fig. S3C": protein.reset_index("Layer").rename(columns={"value": "K10 protein mean fluorescence intensity (a.u.)"}).reset_index(drop=True),
        "fig. S3D": live_cells(pd.read_csv(tables / "D/S3D_recovery_counts.csv")),
        "fig. S3E curve": curves(pd.read_csv(tables / "E/S3E-fractional_depth_by_radial.csv")),
        "fig. S3F": exposed_area(pd.read_csv(tables / "F/S3F_area_exposed_0_24h_per_mouse.csv"))}
