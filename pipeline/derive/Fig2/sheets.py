"""The values of Data S2 (Fig. 2) from the cells of the four movies (common/timelapse.py) and the tables of this folder's scripts."""
import _ripley
import numpy as np
import pandas as pd
from common import timelapse
from common.paths import K10MS2

CLASSES, HEIGHT = timelapse.CLASSES, timelapse.HEIGHT
WINDOW, MINUTES = "Window center, distance from collagen (µm)", "Time in the analysis window (min)"
VISITS = {"D0": "0 h", "D0.5": "12 h", "D1": "24 h", "D7": "7 days"}


def percent_by_height(height, mouse, true):
    """Mean and SEM of the mice's percent of cells that are true in windows of 3 um where every mouse has at least 5 cells"""
    um, rows = np.floor(height), {}
    for start in range(int(um.max()) - 1):
        near = um.between(start, start + 2)
        share = 100 * true[near].groupby(mouse[near]).mean()
        if len(share) == mouse.nunique() and mouse[near].value_counts().min() >= 5:
            rows[start + 1.5] = share.mean(), share.std() / np.sqrt(len(share))
    return pd.DataFrame.from_dict(rows, orient="index", columns=["mean", "sem"]).rename_axis(WINDOW)


def modality_shares(cells, breaks):
    """Percent of the ever-active cells in each burst class by distance from the collagen with the classes of the basal cells applied to all"""
    classes = pd.cut(cells["Cumulative_Size_minutes"], [-np.inf, *breaks, np.inf], labels=CLASSES)
    t = pd.concat({name.capitalize(): percent_by_height(cells[HEIGHT], cells["Sample"], classes == name) for name in CLASSES}, names=["Modality"])
    return t.set_axis(["Ever-active cells in this modality, mean of 4 mice (%)", "SEM across mice (%)"], axis=1)


def ripley_curves(t, fields):
    """The drawn curves: dL minus its median under shuffled classes in units of the distance from that median to the global envelope on the same side.
    A curve starts at the first distance where a mouse has a pair of cells"""
    rows = []
    for family, pairs in _ripley.FAMILIES.items():
        for pair in pairs:
            curve = _ripley.curve_name(*pair)
            counts = sum(field.pair_ratio(field.label, *pair)[0] for field in fields.values())
            c = t[(t["block"] == "equal_weight") & (t["curve"] == curve)].sort_values("r")[counts > 0]
            above = c["obs"] - c["null_median"]
            edge = np.where(above >= 0, c["global_hi"] - c["null_median"], c["null_median"] - c["global_lo"])
            marked = t.loc[(t["block"] == "dagger") & (t["curve"] == curve), "dagger"].astype(str).eq("True").all()
            rows.append(pd.DataFrame({"Curve": printed(curve), "Distance r (µm)": c["r"], "Normalized ΔL": above / edge, "Marked †": "yes" if marked else "no"}))
    return pd.concat(rows).set_index(["Curve", "Distance r (µm)"])


def printed(curve):
    return " × ".join(name.capitalize() for name in curve.split("_x_"))


def visits_by_height(t):
    """Percent of the cells that transcribe K10 per 1 um of distance from the collagen: mean and SEM of the mice (fields pooled) where every mouse
    has at least 5 nuclei. Both are smoothed over 3 bins"""
    n, out = t.groupby(["sample", HEIGHT, "animal"])[["cell_count", "active_count"]].sum(), {}
    for visit, name in VISITS.items():
        bins = (100 * n.loc[visit, "active_count"] / n.loc[visit, "cell_count"]).groupby(level=0)
        full = (bins.size() == t["animal"].nunique()) & (n.loc[visit, "cell_count"].groupby(level=0).min() >= 5)
        curve = pd.DataFrame(dict(mean=bins.mean(), sem=bins.std() / np.sqrt(bins.size())))[full]
        curve = curve.reindex(np.arange(curve.index.min(), curve.index.max() + 0.5))
        out[name] = curve.rolling(3, center=True, min_periods=1).mean()[curve["mean"].notna()]
    t = pd.concat(out, names=["Visit", "Bin center, distance from collagen (µm)"])
    return t.set_axis(["K10-transcribing cells, mean of 3 mice, 3-bin rolling mean (%)", "SEM across mice, 3-bin rolling mean (%)"], axis=1)


def sheets(tables):
    t = timelapse.tables()
    basal, cells = t["basal_modality_clusters"], timelapse.cells()
    active = timelapse.transcribing(cells["Cell_ID"]).reset_index(drop=True)
    places = timelapse.basal_positions(K10MS2[5].id, basal)
    places = places.assign(label=places["label"].str.capitalize()).set_axis(["Cell", "X (µm)", "Y (µm)", "Modality"], axis=1).set_index("Cell")
    ripley = pd.read_csv(tables / "A/Fig1-timelapse_ripley_mouse_level.csv")
    ripley["Curve"] = ripley["curve"].map(printed)
    tests = {block: ripley[ripley["block"] == block] for block in ("per_mouse", "dagger")}
    revisits = pd.read_csv(tables / "Eprime/Fig1-snapshot_transcription_total_absolute.csv").replace({"sample": VISITS})
    percent = "K10-transcribing cells (%)"
    share = 100 * active.groupby(cells["Sample"]).mean()
    lines = pd.concat({m: percent_by_height(cells[HEIGHT], cells["Sample"], active[m])[["mean"]] for m in active}, names=[MINUTES])
    return {
        "Fig. 2A map": places,
        "Fig. 2A ripley": ripley_curves(ripley, _ripley.load_fields(basal)[0]),
        "Fig. 2A ripley per mouse": tests["per_mouse"].rename(columns={"field": "Mouse"}).set_index(["Mouse", "Curve"])[["z"]],
        "Fig. 2A ripley test": tests["dagger"].set_index("Curve")[["stouffer_z", "holm3"]].set_axis(
            ["Stouffer z", "P, Holm-corrected over the plot's 3 curves"], axis=1),
        "Fig. 2B": modality_shares(t["full_prepared"], basal[["modality_t1", "modality_t2"]].iloc[0]),
        "Fig. 2C": share[[0, 60, 120, 180]].stack().rename_axis(["Mouse", MINUTES]).to_frame(percent),
        "Fig. 2D": lines.set_axis(["K10-transcribing cells, mean of 4 mice (%)"], axis=1),
        "Fig. 2E′": revisits.rename(columns={"animal": "Mouse", "sample": "Visit", "Total_pct": percent}).set_index(["Mouse", "Visit"])[[percent]],
        "Fig. 2F": visits_by_height(pd.read_csv(tables / "F/Fig1-snapshot_depth_profile_all.csv"))}
