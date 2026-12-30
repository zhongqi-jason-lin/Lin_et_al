"""The bursts of the cells of the paper's four time-lapse movies (Fig. 1, Fig. 2, fig. S2) from the image pipeline's tables of the movies
(Methods, "Time-lapse bursting analysis").

tables              every burst cut to the analysis window with its size and amplitude measured on the frames inside the window, the OFF
                    periods, one row per cell with every measure of its bursts, and the low / mid / high class of every transcribing cell
cells, transcribing the cells that passed the quality filter and whether each one transcribes in each frame
basal_positions     position and class of every basal stem cell (the input of Ripley's L, ../Fig2/_ripley.py)

A movie is one mouse (K10MS2 mice 2 to 5). Heights are um above the collagen."""
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.paths import K10MS2, inp, lab_name  # noqa: E402

ROOT = "timelapse/WT_timelapse"

MOVIES = (K10MS2[2].id, K10MS2[3].id, K10MS2[4].id, K10MS2[5].id)
MINUTES_PER_FRAME = 5.0
FIRST, LAST = 14, 50                     # the analysis window: 37 frames with 180 min from the first to the last
PIXEL_SIZE_UM = 0.27
BASAL_MAX, SPINOUS_MAX = 8.5, 13.5       # the upper limits of the two layers
HEIGHT = "distance_above_collagen_um"
CLASSES = ["low", "mid", "high"]
COLUMNS = {   # names in the image pipeline's tables -> names in the tables made here
    "track_id": "Cell", "start_frame": "Start Frame", "end_frame": "End Frame", "duration_frames": "Duration (frames)",
    "duration_min": "Duration (minutes)", "size_frames": "Size (frames)", "size_minutes": "Size (minutes)",
    "mean_amplitude": "Mean Amplitude"}


def pipeline_table(sample, name, **kwargs):
    """One of the pipeline's tables of a movie."""
    folder = lab_name(f"movie {sample}")
    return pd.read_csv(inp(f"{ROOT}/{folder}/timelapse_analysis/{folder.replace(' ', '_')}_{name}.csv"), **kwargs).rename(columns=COLUMNS)


def cells():
    """The cells that passed the pipeline's quality filter: Sample (mouse), Cell, Cell_ID, distance_above_collagen_um."""
    out = []
    for sample in MOVIES:
        t = pipeline_table(sample, "cell_depths", usecols=["track_id", HEIGHT])
        t = t[t["Cell"].isin(pipeline_table(sample, "roi_stats_filtered", usecols=["label"])["label"])].sort_values("Cell")
        out.append(t.assign(Sample=sample, Cell_ID=sample + "_" + t["Cell"].astype(str)))
    return pd.concat(out, ignore_index=True)


def transcribing(cell_ids):
    """Whether each cell transcribes in each frame of the window: Cell_ID x minutes."""
    out = []
    for sample in MOVIES:
        t = pipeline_table(sample, "foci_per_frame", usecols=["track_id", "time_index", "is_active"])
        out.append(t.assign(Cell_ID=sample + "_" + t["Cell"].astype(str)))
    t = pd.concat(out)
    t = t[t["time_index"].between(FIRST, LAST) & t["Cell_ID"].isin(cell_ids)]
    t = t.assign(minutes=(t["time_index"] - FIRST) * int(MINUTES_PER_FRAME))
    return t.pivot(index="Cell_ID", columns="minutes", values="is_active").loc[cell_ids].astype(bool)


# ---- bursts in the analysis window -----------------------------------------------------------------------------------

def burst_size(values, dx):
    """Trapezoid over the frames of a burst (dx apart). A burst of one frame counts value x dx / 2."""
    v = np.asarray(values, dtype=float)
    return float(v[0] * dx / 2.0) if v.size == 1 else float(np.trapezoid(v, dx=dx))


def bursts_in_window(bursts, trace):
    """The bursts that overlap the window after each is cut to its frames inside the window.

    trace = the movie's table of excess intensity per cell and frame (rows = Cell, columns t0, t1, ..., 0 when not
    transcribing), on which the pipeline called the bursts. Duration, size and mean amplitude are measured on the frames inside
    the window for every burst. Clipped = part of the burst lies outside the window.
    A burst inside the window must give the pipeline's own values. If not, the two tables do not belong together."""
    b = bursts[(bursts["Start Frame"] <= LAST) & (bursts["End Frame"] >= FIRST)].copy()
    b["Clipped"] = (b["Start Frame"] < FIRST) | (b["End Frame"] > LAST)
    b["Start Frame"] = b["Start Frame"].clip(lower=FIRST)
    b["End Frame"] = b["End Frame"].clip(upper=LAST)
    b["Duration (frames)"] = b["End Frame"] - b["Start Frame"] + 1
    b["Duration (minutes)"] = b["Duration (frames)"] * MINUTES_PER_FRAME
    values = [trace.loc[cell, [f"t{f}" for f in range(int(s), int(e) + 1)]].to_numpy(dtype=float)
              for cell, s, e in zip(b["Cell"], b["Start Frame"], b["End Frame"])]
    if not all((np.isfinite(v) & (v > 0)).all() for v in values):
        raise ValueError("a burst holds a frame without signal: the trace is not the one the bursts were called on")
    measured = {"Size (frames)": np.array([burst_size(v, 1) for v in values]),
                "Mean Amplitude": np.array([float(v.mean()) for v in values])}
    whole = ~b["Clipped"].to_numpy(dtype=bool)
    for col, new in measured.items():
        if not (np.abs(new[whole] - b[col].to_numpy(dtype=float)[whole]) <= 1e-6).all():
            raise ValueError(f"{col} of a burst inside the window differs from the pipeline's value")
    b["Size (frames)"] = measured["Size (frames)"]
    b["Size (minutes)"] = np.array([burst_size(v, MINUTES_PER_FRAME) for v in values])
    b["Mean Amplitude"] = measured["Mean Amplitude"]
    return b


def off_periods():
    """The OFF periods of every cell cut to the window."""
    parts = []
    for sample in MOVIES:
        d = pipeline_table(sample, "off_periods")
        d = d[(d["Start Frame"] <= LAST) & (d["End Frame"] >= FIRST)].copy()
        d["Start Frame"] = d["Start Frame"].clip(lower=FIRST)
        d["End Frame"] = d["End Frame"].clip(upper=LAST)
        d["Duration (frames)"] = d["End Frame"] - d["Start Frame"] + 1
        d["Duration (minutes)"] = d["Duration (frames)"] * MINUTES_PER_FRAME
        d["Sample"] = sample
        d["Cell_ID"] = sample + "_" + d["Cell"].astype(str)
        parts.append(d)
    return pd.concat(parts, ignore_index=True)


def cumulative(g):
    return {"Total Bursts": len(g), "Cumulative Burst Duration (frames)": g["Duration (frames)"].sum(),
            "Cumulative Burst Duration (minutes)": g["Duration (minutes)"].sum(),
            "Cumulative Size (frames)": g["Size (frames)"].sum(), "Cumulative Size (minutes)": g["Size (minutes)"].sum()}


def average(g):
    return {"Total Bursts": len(g), "Avg Duration (minutes)": g["Duration (minutes)"].mean(),
            "Avg Size (minutes)": g["Size (minutes)"].mean(), "Avg Mean Amplitude": g["Mean Amplitude"].mean()}


def burst_tables():
    """(every burst in the window, and one row per cell: sums, means)."""
    bursts, per_cell = [], {cumulative: [], average: []}
    for sample in MOVIES:
        b = bursts_in_window(pipeline_table(sample, "burst_parameters"), pipeline_table(sample, "foci_intensity_matrix").set_index("Cell"))
        b["Sample"] = sample
        b["Cell_ID"] = sample + "_" + b["Cell"].astype(str)
        bursts.append(b)
        height = pipeline_table(sample, "cell_depths").groupby("Cell")[HEIGHT].mean().reset_index()
        for summary, tables in per_cell.items():
            t = pd.DataFrame([{"Cell": cell, **summary(g)} for cell, g in b.groupby("Cell")])
            t["Sample"] = sample
            t["Cell_ID"] = sample + "_" + t["Cell"].astype(str)
            tables.append(t.merge(height, on="Cell", how="left"))
    return (pd.concat(bursts, ignore_index=True), *(pd.concat(t, ignore_index=True) for t in per_cell.values()))


# ---- activity classes ------------------------------------------------------------------------------------------------

def prepare_cells(cum, avg):
    """(all cells, the basal stem cells and the spinous cells that burst): one row per cell with every measure of its bursts."""
    d = cum.merge(avg[["Cell_ID", "Avg Mean Amplitude", "Avg Duration (minutes)", "Avg Size (minutes)"]], on="Cell_ID", how="left")
    d = d.rename(columns={
        "Avg Duration (minutes)": "Avg_Duration_minutes", "Avg Size (minutes)": "Avg_Size_minutes",
        "Avg Mean Amplitude": "Avg_Mean_Amplitude", "Cumulative Size (minutes)": "Cumulative_Size_minutes",
        "Cumulative Burst Duration (minutes)": "Cumulative_Duration_minutes", "Total Bursts": "Total_Bursts"})
    d["n_frames"] = LAST - FIRST + 1
    d["total_minutes"] = d["n_frames"] * MINUTES_PER_FRAME
    d["ON_Fraction"] = d["Cumulative_Duration_minutes"] / d["total_minutes"]
    d["Burst_Frequency_per_hour"] = d["Total_Bursts"] / (d["total_minutes"] / 60)
    d = d[d[HEIGHT].notna()].copy()
    bursting = d[d["Total_Bursts"] > 0]
    return (d, bursting[bursting[HEIGHT] <= BASAL_MAX],
            bursting[(bursting[HEIGHT] > BASAL_MAX) & (bursting[HEIGHT] <= SPINOUS_MAX)])


def natural_break_cutpoints(values):
    """The two cutpoints that split values into three groups by natural breaks (Jenks): the split of log10(values) with the
    smallest sum of squared distances from the group means. It is found by trying every pair of cuts. A cutpoint is the geometric
    mean of the two values it lies between."""
    v = np.sort(np.log10(np.asarray(values, dtype=float)))
    n = len(v)
    csum = np.concatenate([[0.0], np.cumsum(v)])
    csq = np.concatenate([[0.0], np.cumsum(v ** 2)])

    def sse(i, j):                                     # sum of squares of v[i:j] about its mean
        if j - i <= 1:
            return 0.0
        tot = csum[j] - csum[i]
        return (csq[j] - csq[i]) - tot * tot / (j - i)

    best = None
    for a in range(1, n - 1):
        left = sse(0, a)
        for b in range(a + 1, n):
            e = left + sse(a, b) + sse(b, n)
            if best is None or e < best[0]:
                best = (e, a, b)
    return [float(10 ** ((v[e - 1] + v[e]) / 2)) for e in best[1:]]


def classes_by_burst_size(basal, spinous):
    """Low, mid and high cells by cumulative burst size. The cutpoints come from the basal stem cells of all four movies, and the
    spinous cells are classed with the same cutpoints."""
    t1, t2 = natural_break_cutpoints(basal["Cumulative_Size_minutes"].to_numpy())
    classed = []
    for name, d in (("basal", basal), ("spinous", spinous)):
        d = d.copy()
        d["Modality"] = pd.cut(d["Cumulative_Size_minutes"], bins=[-np.inf, t1, t2, np.inf], labels=CLASSES)
        d["Layer"], d["modality_t1"], d["modality_t2"] = name, t1, t2
        print(f"{name}: {len(d)} cells, " + ", ".join(f"{int((d.Modality == c).sum())} {c}" for c in CLASSES))
        classed.append(d)
    print(f"cutpoints of cumulative burst size (min): {t1:.2f}, {t2:.2f}")
    return classed


@lru_cache
def tables():
    """{name: table}: merged_burst_parameters, merged_off_periods, full_prepared, basal_modality_clusters, spinous_modality_clusters"""
    bursts, cum, avg = burst_tables()
    cells, basal, spinous = prepare_cells(cum, avg)
    basal, spinous = classes_by_burst_size(basal, spinous)
    return {"merged_burst_parameters": bursts, "merged_off_periods": off_periods(), "full_prepared": cells, "basal_modality_clusters": basal,
            "spinous_modality_clusters": spinous}


# ---- the basal stem cells of one movie for Ripley's L ---------------------------------------------------------------

def basal_positions(sample, basal):
    """Cell, cx_um, cy_um (mean over the window) and label (low / mid / high, or inactive = never transcribing in the window) of
    every basal stem cell of one movie that passed the pipeline's quality rules."""
    t = pipeline_table(sample, "tracks")
    t = t[(t["time_index"] >= FIRST) & (t["time_index"] <= LAST)].copy()
    t["cx_um"], t["cy_um"] = t["centroid_x"] * PIXEL_SIZE_UM, t["centroid_y"] * PIXEL_SIZE_UM
    xy = t.groupby("Cell")[["cx_um", "cy_um"]].mean().reset_index()
    height = pipeline_table(sample, "cell_depths").groupby("Cell")[HEIGHT].mean().reset_index()
    passed = pipeline_table(sample, "roi_stats_filtered", usecols=["label"])["label"].unique()
    height = height[height["Cell"].isin(passed) & (height[HEIGHT] <= BASAL_MAX)]
    d = xy.merge(height[["Cell"]], on="Cell", how="inner")
    d = d.merge(basal.loc[basal["Sample"] == sample, ["Cell", "Modality"]], on="Cell", how="left")
    d["label"] = d["Modality"].astype(object).fillna("inactive")
    return d[["Cell", "cx_um", "cy_um", "label"]]
