"""The values of Data S1 (Fig. 1) from the bursts of the cells of the four movies (common/timelapse.py)."""
import numpy as np
import pandas as pd
from common import timelapse
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import pdist

FRAMES = [f"t{k}" for k in range(timelapse.FIRST, timelapse.LAST + 1)]
SIZE = "Cumulative burst size (a.u.·min)"


def burst_traces(basal):
    """{class: amplitude of cells x frames (0 outside bursts)}: as many basal cells of each class as in the smallest (drawn at random) in the order of
    hierarchical clustering"""
    classes, traces = basal.set_index("Cell_ID")["Modality"], {}
    for mouse in timelapse.MOVIES:
        t = timelapse.pipeline_table(mouse, "foci_intensity_matrix").set_index("Cell")[FRAMES]
        for cell, trace in t.iterrows():
            if f"{mouse}_{cell}" in classes.index:
                traces.setdefault(classes[f"{mouse}_{cell}"], []).append(trace.to_numpy(float))
    n, rng, out = min(len(v) for v in traces.values()), np.random.default_rng(0), {}
    for name, v in traces.items():
        v = np.array(v if len(v) == n else [v[i] for i in sorted(rng.choice(len(v), n, replace=False))])
        out[name] = v[leaves_list(linkage(np.nan_to_num(pdist(v, metric="correlation")), method="average", optimal_ordering=True))]
    return out


def heat_maps(basal):
    """The amplitudes and their percentiles among all that are shown, by class, row and frame"""
    traces = burst_traces(basal)
    shown, rows = np.sort(np.concatenate([t[t > 0] for t in traces.values()])), []
    for name, t in traces.items():
        row, frame = np.indices(t.shape)
        percentile = 100 * (np.searchsorted(shown, t, side="right") - 1) / (len(shown) - 1)
        rows.append(pd.DataFrame({"Modality": name, "Row from top (1 = top)": row.ravel() + 1, "Frame in analysis window (0-36)": frame.ravel(),
                                  "Focus intensity (a.u.; 0 = no transcription site)": t.ravel(),
                                  "Amplitude percentile, all three modalities (%)": np.where(t > 0, percentile, np.nan).ravel()}))
    return pd.concat(rows).set_index(["Modality", "Row from top (1 = top)", "Frame in analysis window (0-36)"])


def sheets(tables):
    t = timelapse.tables()
    basal, spinous = t["basal_modality_clusters"], t["spinous_modality_clusters"]
    cells = t["full_prepared"].rename(columns={
        "Cell_ID": "Cell ID", timelapse.HEIGHT: "Distance from collagen (µm)", "Cumulative_Size_minutes": SIZE, "Avg_Mean_Amplitude": "Mean burst amplitude (a.u.)",
        "Cumulative_Duration_minutes": "Total burst duration (min)", "Burst_Frequency_per_hour": "Burst frequency (bursts/h)"}).set_index("Cell ID")
    trend = pd.read_csv(tables / "D/k10_trend_fold.csv")
    groups = pd.concat([basal.set_index("Cell_ID")["Modality"].astype(str).radd("basal "), pd.Series("spinous", spinous["Cell_ID"])])
    bursts = t["merged_burst_parameters"].rename(columns={"Cell_ID": "Cell ID", "Start Frame": "Start frame", "Mean Amplitude": "Burst amplitude (a.u.)"})
    bursts["Group"] = bursts["Cell ID"].map(groups)
    share = 100 * pd.crosstab(basal["Sample"], basal["Modality"], normalize="index")
    return {
        "Fig. 1C": cells[["Distance from collagen (µm)", SIZE]],
        "Fig. 1D": trend.set_axis(["Window center, position along the basal stem cell layer (0 = bottom, 1 = delamination)",
                                   "Live imaging, cumulative burst size (log2 fold change from first window)",
                                   "scRNA-seq, Krt10 mRNA (log2 fold change from first window)"], axis=1),
        "Fig. 1E cells": cells[["Mean burst amplitude (a.u.)", "Total burst duration (min)", "Burst frequency (bursts/h)", SIZE]],
        "Fig. 1G mice": share.stack().rename_axis(["Mouse", "Modality"]).to_frame("Share of ever-active basal cells (%)"),
        "Fig. 1H": heat_maps(basal),
        "Fig. 1I bursts": bursts.dropna(subset=["Group"]).set_index(["Cell ID", "Start frame"])[["Group", "Burst amplitude (a.u.)"]]}
