"""The values of Data S3 (Fig. 3) from the tables of this folder's scripts."""
import pandas as pd
from common.curves import fraction_curve

VISITS = {"Preinduce": "Pre-induction", "D3": "Day 3", "D7": "Day 7"}
GROUPS = {"CTR": "CTR", "HRAS": "HRasG12V/+"}


def by_visit(path):
    """One row per mouse (animal) and visit (sample)"""
    t = pd.read_csv(path).replace({"sample": VISITS, "condition": GROUPS})
    return t.set_index(["animal", "sample"]).rename_axis(["Mouse", "Visit"])


def change(values, percent=False):
    """Each mouse's change from preinduction"""
    before = values.xs("Pre-induction", level="Visit").reindex(values.index.get_level_values("Mouse")).to_numpy()
    return 100 * (values / before - 1) if percent else values - before


def curves(path):
    """K10-transcribing cells by distance from the collagen as a fraction of the thickness of the field: mean and SEM of the mice (fields pooled)"""
    t = pd.read_csv(path).replace({"sample": VISITS, "condition": GROUPS}).round({"frac_depth": 3})
    t = t.groupby(["animal", "condition", "sample", "frac_depth"], as_index=False)[["cell_count", "active_count"]].sum()
    t["pct"] = t["active_count"] / t["cell_count"] * 100
    t = pd.concat({key: fraction_curve(g) for key, g in t.groupby(["condition", "sample"])}, names=["Group", "Visit"])
    return t.rename_axis(["Group", "Visit", "Fractional distance from collagen (bin center)"]).set_axis(
        ["Plotted line: mean, 3-bin rolling (%)", "Plotted band: SEM, 3-bin rolling (%)"], axis=1)


def bands(path, quantity):
    t = pd.read_csv(path).rename(columns={"animal": "Mouse", "bin_lo": "Band inner edge (µm)", "pct_relative_to_0h": f"{quantity} (% of the mouse's 0 hours)"})
    t["Time after ablation"] = t["timepoint"].str.replace("h", " h")
    return t.set_index(["Mouse", "Time after ablation", "Band inner edge (µm)"])[[f"{quantity} (% of the mouse's 0 hours)"]]


def sheets(tables):
    thickness = by_visit(tables / "B/Fig2-hras_tissue_thickness.csv")["thickness_um"]
    cells = by_visit(tables / "C/Fig2-hras_cell_counts_over_time.csv")["suprabasal_cells"]
    return {
        "Fig. 3B": pd.DataFrame({"Epidermal thickness (µm)": thickness, "Change in epidermal thickness from pre-induction (µm)": change(thickness)}),
        "Fig. 3C": change(cells, percent=True).to_frame("Change in suprabasal cell number from pre-induction (%)"),
        "Fig. 3E": by_visit(tables / "E/Fig2-hras_transcription_total_absolute.csv")[["Total_pct"]].set_axis(["K10-transcribing cells (%)"], axis=1),
        "Fig. 3F curve": curves(tables / "F/Fig2-hras_depth_profile_fractional.csv"),
        "Fig. 3G′": bands(tables / "Gprime/Fig3-ablation_radial_binned.csv", "Basal cell density"),
        "Fig. 3H′": bands(tables / "Hprime/Fig3-ablation_radial_binned.csv", "K10-transcribing cells")}
