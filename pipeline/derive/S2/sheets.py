"""The values of Data S7 (fig. S2) from the bursts of the cells of the four movies (common/timelapse.py)."""
import numpy as np
import pandas as pd
from common import timelapse
from scipy import stats

HEIGHT = timelapse.HEIGHT
MINUTES, WINDOW = "Time in the analysis window (min)", "Window center, distance from collagen (µm)"
MEASURES = {"Avg_Mean_Amplitude": "mean burst amplitude (a.u.)", "Avg_Duration_minutes": "mean burst duration (min)",
            "Burst_Frequency_per_hour": "burst frequency (bursts/h)", "Avg_Size_minutes": "mean burst size (a.u.·min)"}


def capital(name):
    return name[0].upper() + name[1:]


# ---- A, B: cells that have transcribed -------------------------------------------------------------------------------

def ever_active(cells, active, group):
    """Percent of the cells that have transcribed at least once by each time: mean and SD of the mice"""
    share = (100 * active.cummax(axis=1)).groupby([group, cells["Sample"]], observed=True).mean()
    t = pd.concat({g: t.agg(["mean", "std"]).T for g, t in share.groupby(level=0, observed=True)}, names=["Layer", MINUTES])
    return t.set_axis(["Ever-active cells, mean of 4 mice (%)", "SD across mice (%)"], axis=1)


# ---- C: Shannon's entropy --------------------------------------------------------------------------------------------

SIZE_BINS = np.arange(1.5, 5.6, 0.5)                             # of log10 cumulative burst size


def entropy(sizes):
    """Shannon's entropy (bits) of the histogram of log10 burst sizes with Miller and Madow's correction for the number of cells as a share
    of its largest possible value"""
    n = np.histogram(sizes, SIZE_BINS)[0]
    p = n[n > 0] / n.sum()
    return (-(p * np.log2(p)).sum() + (len(p) - 1) / (2 * n.sum() * np.log(2))) / np.log2(len(SIZE_BINS) - 1)


def entropy_by_height(cells):
    """Mean and SD of the mice in windows of 3 um where every mouse has at least 10 cells"""
    size, height, rows = np.log10(cells["Cumulative_Size_minutes"]), np.floor(cells[HEIGHT]), {}
    for start in range(int(height.max()) - 1):
        near = size[height.between(start, start + 2)].groupby(cells["Sample"])
        if near.ngroups == cells["Sample"].nunique() and near.size().min() >= 10:
            rows[start + 1.5] = near.apply(entropy).agg(["mean", "std"])
    return pd.DataFrame(rows).T.rename_axis(WINDOW).set_axis(["Normalized entropy, mean of 4 mice", "SD across mice"], axis=1)


# ---- D: number of groups ---------------------------------------------------------------------------------------------

def best_groups(values, k):
    """The split of sorted values into k groups with the smallest sum of squares within the groups"""
    n = len(values)
    s, q = np.r_[0, np.cumsum(values)], np.r_[0, np.cumsum(values ** 2)]
    within = lambda i, j: np.where(j - i > 1, q[j] - q[i] - (s[j] - s[i]) ** 2 / (j - i), 0)                     # noqa: E731
    cost, start = np.full((k + 1, n + 1), np.inf), np.zeros((k + 1, n + 1), int)
    cost[0, 0] = 0
    for g in range(1, k + 1):
        for j in range(g, n + 1):
            i = np.arange(g - 1, j)
            total = cost[g - 1, i] + within(i, j)
            start[g, j], cost[g, j] = i[np.argmin(total)], total.min()
    groups, j = [], n
    for g in range(k, 0, -1):
        groups.append(values[start[g, j]:j])
        j = start[g, j]
    return groups


def bic(values, k):
    """Bayesian information criterion of a mixture of k Gaussians (one per group of the best split)"""
    groups = best_groups(values, k)
    density = sum(len(g) / len(values) * stats.norm.pdf(values, g.mean(), g.std(ddof=1)) for g in groups)
    return -2 * np.log(density).sum() + (3 * k - 1) * np.log(len(values))


# ---- E, F: the measures of the bursts --------------------------------------------------------------------------------

def burst_interval(off):
    """Each cell's mean interval between bursts without those that reach an end of the window"""
    gaps = off[(off["Start Frame"] > timelapse.FIRST) & (off["End Frame"] < timelapse.LAST)]
    return gaps.groupby("Cell_ID")["Duration (minutes)"].mean()


def random_groups(cells, active, bursts):
    """100 random groups of 30 cells per mouse: the share of their cells that transcribe (mean over the movie) and the mean of each burst
    measure over the group's ever-active cells"""
    active, bursts, rows = active.to_numpy(), bursts.set_index("Cell_ID").reindex(cells["Cell_ID"]), []
    for k, (mouse, of_mouse) in enumerate(cells.groupby("Sample")):
        rng = np.random.default_rng([20261111, k])
        for number in range(1, 101):
            group = of_mouse.index[rng.choice(len(of_mouse), 30, replace=False)]
            rows.append({"Mouse": mouse, "Group": number,
                         "K10-transcribing cells, mean over the frames of the window (%)": np.mean(100 * active[group].sum(axis=0) / 30),
                         **{f"{capital(name)}, mean of the group's ever-active cells": bursts[m].iloc[group].dropna().mean() for m, name in MEASURES.items()}})
    return pd.DataFrame(rows).set_index(["Mouse", "Group"])


def correlations(bursts):
    """Per mouse, Spearman's correlation of a cell's share of time spent transcribing with each burst measure"""
    r = {(name, mouse): stats.spearmanr(t["ON_Fraction"], t[m]).statistic for m, name in MEASURES.items() for mouse, t in bursts.groupby("Sample")}
    return pd.Series(r).rename_axis(["Measure", "Mouse"]).to_frame("Spearman r_s, single ever-active cells")


def sheets(tables):
    t = timelapse.tables()
    cells, bursts = timelapse.cells(), t["full_prepared"]
    active = timelapse.transcribing(cells["Cell_ID"]).reset_index(drop=True)
    layers = pd.cut(cells[HEIGHT], [0, timelapse.BASAL_MAX, timelapse.SPINOUS_MAX, np.inf], right=False, labels=["Basal", "Spinous", "Granular"])
    basal = t["basal_modality_clusters"]
    basal = basal.assign(Modality=basal["Modality"].str.capitalize(), log=np.log10(basal["Cumulative_Size_minutes"]),
                         interval=basal["Cell_ID"].map(burst_interval(t["merged_off_periods"]))).rename(columns={
                             "Sample": "Mouse", "log": "log10 cumulative burst size", "interval": "Burst interval (min)",
                             **{m: capital(name) for m, name in MEASURES.items()}}).set_index(["Mouse", "Cell"])
    sizes = np.sort(basal["log10 cumulative burst size"].to_numpy())
    return {
        "fig. S2A": ever_active(cells, active, pd.Series("All cells", cells.index)).droplevel(0),
        "fig. S2B": ever_active(cells, active, layers),
        "fig. S2C": entropy_by_height(bursts),
        "fig. S2D cells": basal[["log10 cumulative burst size", "Modality"]],
        "fig. S2D BIC": pd.DataFrame({"BIC": {k: bic(sizes, k) for k in range(1, 6)}}).rename_axis("Groups (n)"),
        "fig. S2E": basal[["Modality", "Mean burst amplitude (a.u.)", "Mean burst duration (min)", "Burst frequency (bursts/h)", "Burst interval (min)"]],
        "fig. S2F groups": random_groups(cells, active, bursts),
        "fig. S2F spearman": correlations(bursts)}
