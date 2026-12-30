"""The values of Data S4 (Fig. 4) from the tables of this folder's scripts."""
import numpy as np
import pandas as pd
from common.paths import K10MS2, K14MS2

CUTOFF = 0.2238957                                               # polarization index above which a cell is polarized
MICE = {K10MS2[13].tag: K10MS2[13].id, K10MS2[7].tag: K10MS2[7].id, K10MS2[8].tag: K10MS2[8].id, K10MS2[1].tag: K10MS2[1].id}


def mouse_name(key):
    """The name in the data file of a mouse named by its key"""
    return {m.key: m.id for m in (*(K10MS2[n] for n in (1, 7, 8, 13)), *(K14MS2[n] for n in (1, 2, 3, 4)))}[key]


def polarized_by_height(nuclei):
    """Mean and SEM of the mice's percent of polarized nuclei per 1 um of distance from the collagen. Both are smoothed over 3 bins. A mouse counts
    in a bin where it has 5 nuclei. A bin counts where it has 3 mice"""
    bins = nuclei.groupby([np.floor(nuclei["distance_above_collagen_um"]) + 0.5, "mouse"])["polarized"]
    share = (100 * bins.mean()[bins.size() >= 5]).groupby(level=0)
    curve = pd.DataFrame(dict(mean=share.mean(), sem=share.std() / np.sqrt(share.size())))
    curve = curve.reindex(np.arange(0.5, 25)).where(share.size().reindex(np.arange(0.5, 25)) >= 3)
    return curve.rolling(3, center=True, min_periods=1).mean()[curve["mean"].notna()]


def slopes_by_height(nuclei):
    """Each mouse's slope of polarized (0 or 1) on the distance from the collagen between 5 and 19 um"""
    near = nuclei[(nuclei["distance_above_collagen_um"] >= 5) & (nuclei["distance_above_collagen_um"] < 19)]
    return pd.Series({mouse: 10 * np.polyfit(m["distance_above_collagen_um"], m["polarized"].astype(float), 1)[0] for mouse, m in near.groupby("mouse")})


def pi_by_distance(cells):
    """(mean distance and polarization index per mouse and 2 um from the nearest EDU center and the mean and SD of the mice)"""
    cells = cells[cells["coldist"] < 14]
    mice = cells.groupby([cells["an"].map(MICE), np.floor(cells["coldist"] / 2) * 2])[["coldist", "PI3_0h"]].mean().rename_axis(["Mouse", "Bin start (µm)"])
    bins = mice.groupby(level=1)
    return (mice.set_axis(["Distance from EDU center, mean (µm)", "PI, mean (unitless)"], axis=1), pd.DataFrame({
        "Distance from EDU center, mean across mice (µm)": bins["coldist"].mean(), "Mean PI, mean across mice (unitless)": bins["PI3_0h"].mean(),
        "Mean PI, SD across mice (unitless)": bins["PI3_0h"].std()}))


def track_table(t):
    """The integrating cells: positions relative to the EDU center, length of the two 12-h steps, highest polarization index and its half"""
    length = sum(np.hypot(t[f"cX_{b}h"] - t[f"cX_{a}h"], t[f"cY_{b}h"] - t[f"cY_{a}h"]) for a, b in ((0, 12), (12, 24)))
    return pd.DataFrame({"Mouse": t["an"].map(MICE), "Cell": t["gid"], "Peak-PI group": np.where(t["maxPI3"] > t["maxPI3"].median(), "high PI", "low PI"),
                         "Peak PI over 0, 12, 24 hours (unitless)": t["maxPI3"],
                         **{f"{axis} at {hours} hours (µm)": t[f"c{axis}_{hours}h"] for hours in (0, 12, 24) for axis in "XY"},
                         "0-24 hours track length (µm)": length}).set_index(["Mouse", "Cell"])


def dynamics(cells):
    """Share of the cells that stay polarized, change and stay uniform over the visits with the SEM of the mice's shares"""
    out = {}
    for interval, visits in (("12 h", ["p0", "p12", "p24"]), ("24 h", ["p0", "p24"])):
        polarized, uniform = cells[visits].min(axis=1) > CUTOFF, cells[visits].max(axis=1) < CUTOFF
        kinds = pd.DataFrame({"stable polarized": polarized, "dynamic": ~polarized & ~uniform, "stable uniform": uniform})
        out[interval] = pd.DataFrame({"Fraction of cells, pooled (fraction)": kinds.mean(),
                                      "SEM across mice (fraction)": kinds.groupby(cells["an"]).mean().sem()})
    return pd.concat(out, names=["Interval", "Class"])


def conversion(cells):
    """Mean and SEM of the mice's share of cells that change within 12 h per 3 um from the EDU center"""
    steps = pd.concat([pd.DataFrame(dict(mouse=cells["an"], distance=cells[f"coldist_{start}h"], before=cells[f"p{start}"] >= CUTOFF,
                                         after=cells[f"p{start + 12}"] >= CUTOFF)) for start in (0, 12)])
    steps["bin"] = pd.cut(steps["distance"], range(1, 17, 3), right=False, labels=[2.5, 5.5, 8.5, 11.5, 14.5]).astype(float)
    steps["Conversion"] = steps["before"].map({False: "uniform to polarized (Become polarized)", True: "polarized to uniform (Become uniform)"})
    steps["changed"] = steps["before"] != steps["after"]
    rates = steps.groupby(["Conversion", "bin", "mouse"])["changed"].mean().groupby(level=[0, 1])
    return pd.DataFrame({"12-h conversion rate, mean across mice (fraction of steps)": rates.mean(),
                         "SEM across mice (fraction of steps)": rates.sem()}).rename_axis(["Conversion", "Bin center (µm)"])


def sheets(tables):
    lines = {line: pd.read_csv(tables / "C" / name) for line, name in (("K10MS2", "nuclei_depth_pi.csv"), ("K14MS2", "k14_nuclei_depth_pi.csv"))}
    lines = {line: t.assign(polarized=t["PI_3D"] > CUTOFF, mouse=t["mouse"].map(mouse_name)) for line, t in lines.items()}
    by_height = pd.concat({line: polarized_by_height(t) for line, t in lines.items()}, names=["Reporter line", "Bin center (µm)"])
    slopes = pd.concat({line: slopes_by_height(t) for line, t in lines.items()}, names=["Reporter line", "Mouse"])
    per_mouse, by_distance = pi_by_distance(pd.read_csv(tables / "D/cells_census.csv"))
    return {
        "Fig. 4B": pd.read_csv(tables / "B/cells_pi.csv")[["group", "PI"]].set_axis(["Group", "Polarization index (unitless)"], axis=1),
        "Fig. 4C": by_height.set_axis(["Line: 3-bin rolling mean (%)", "Band: 3-bin rolling SEM (%)"], axis=1),
        "Fig. 4C slopes": slopes.to_frame("Slope of polarized (1) or not (0) on distance (fraction per 10 µm)"),
        "Fig. 4D": by_distance,
        "Fig. 4D per mouse": per_mouse,
        "Fig. 4E": track_table(pd.read_csv(tables / "E/tracks.csv")),
        "Fig. 4F": dynamics(pd.read_csv(tables / "F/pi_dynamics_3tp.csv")),
        "Fig. 4G": conversion(pd.read_csv(tables / "G/pi_dynamics_dist.csv")),
        "Fig. 4H′": pd.read_csv(tables / "Hprime/cells_pi.csv")[["class", "PI"]].set_axis(["Class", "Protein polarization index (unitless)"], axis=1)}
