"""The values of Data S6 (fig. S1) from the tables of benchmark_tables.py."""
import numpy as np
import pandas as pd


def sheets(tables):
    stacks = pd.read_csv(tables / "B/S1-benchmark_per_stack.csv").rename(columns={
        "stack": "Image stack", "eligible": "Annotated nuclei, eligible (count)", "retained": "Segmented nuclei kept for analysis (count)",
        "matched": "Matched pairs (count)", "snapshot_precision_pct": "Precision (%)", "snapshot_recall_pct": "Recall (%)", "snapshot_f1_pct": "F1 (%)"})
    distance = pd.read_csv(tables / "C/S1-centroid_distances.csv")["distance_um"]
    print(f"  median distance (dashed line of C): {distance.median():.6f} um")
    pairs, edges = np.histogram(distance, np.arange(0, distance.max() + 0.25, 0.25))
    scores = pd.read_csv(tables / "D/S1-sweep_scores.csv").rename(columns={
        "null_q": "Null cutoff quantile Q", "min_neighbors": "Minimum bright neighbors N (voxels)", "harmonic_pct": "Harmonic score (%)"})
    return {
        "fig. S1B stacks": stacks.set_index("Image stack")[["Annotated nuclei, eligible (count)", "Segmented nuclei kept for analysis (count)", "Matched pairs (count)"]],
        "fig. S1C": pd.DataFrame({"Bin start (µm)": edges[:-1], "Matched pairs (count)": pairs}).set_index("Bin start (µm)"),
        "fig. S1D": scores.set_index(["Null cutoff quantile Q", "Minimum bright neighbors N (voxels)"])[["Harmonic score (%)"]],
        "fig. S1E stacks": stacks.set_index("Image stack")[["Precision (%)", "Recall (%)", "F1 (%)"]]}
