#!/usr/bin/env python
"""Distance of every QC nucleus from the collagen surface in ROI1 and ROI2 of K14MS2 mouse 4 at 0 h (S4 D).

Writes DEPTH_from_zref.csv per field: label, distance_above_collagen_um.

Distance = (z_bm_slice - centroid-0) * DZ_UM, where z_bm_slice is the median of the pipeline's collagen surface (not rounded) and
DZ_UM = 0.50. The pipeline writes this column only for revisit snapshots (its matched step 7).

Inputs relative to the data root LIN_DATA_ROOT:
  <stats_root>/<ROI>/0h/<stem>_flat_p3_roi_stats_filtered.csv   the pipeline's QC nuclei (label, centroid-0 in slices)
  <surface_root>/<ROI>/0h/<stem>_z_p3.npy                       the pipeline's step-3 collagen surface (slices)
Output: <out>/<ROI>/0h/DEPTH_from_zref.csv   (<out> = --out, else the env var LIN_OUT)

Run: LIN_DATA_ROOT=<data root> python nucleus_height_above_collagen.py --out <dir>
Deterministic (no random numbers).
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[2] / "code"))
from lab_names import K14MS2  # noqa: E402

DZ_UM = 0.50                                   # pipeline z step (um per slice)
FIELDS = ("ROI1", "ROI2")
# the pipeline's tables for the mouse
STATS_ROOT = f"downstream/paper_inputs/k14_pipeline_output/raw/{K14MS2[4].id}/hpc_analysis"
# the collagen surfaces of the same run
SURFACE_ROOT = f"working_files/k14_pipeline_output/raw/{K14MS2[4].id}/hpc_analysis"


def data_root():
    v = os.environ.get("LIN_DATA_ROOT")
    if not v or not Path(v).is_dir():
        raise SystemExit("LIN_DATA_ROOT is not set to a directory: point it at the data root")
    return Path(v)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=os.environ.get("LIN_OUT"), help="output dir (default: env LIN_OUT)")
    ap.add_argument("--stats_root", default=STATS_ROOT, help="folder of the roi_stats tables relative to LIN_DATA_ROOT")
    ap.add_argument("--surface_root", default=SURFACE_ROOT, help="folder of the _z_p3.npy surfaces relative to LIN_DATA_ROOT")
    a = ap.parse_args()
    if not a.out:
        raise SystemExit("give --out or set LIN_OUT")
    root = data_root()
    for roi in FIELDS:
        table, = (root / a.stats_root / roi / "0h").glob("*_flat_p3_roi_stats_filtered.csv")
        surface, = (root / a.surface_root / roi / "0h").glob("*_z_p3.npy")
        st = pd.read_csv(table)
        z_bm_slice = float(np.median(np.load(surface)))
        out = pd.DataFrame({"label": st["label"],
                            "distance_above_collagen_um": (z_bm_slice - st["centroid-0"]) * DZ_UM})
        dst = Path(a.out) / roi / "0h" / "DEPTH_from_zref.csv"
        dst.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(dst, index=False)
        print(f"{roi}: z_ref {z_bm_slice:.4f} slices, {len(out)} nuclei, "
              f"height {out.distance_above_collagen_um.min():.2f}..{out.distance_above_collagen_um.max():.2f} um -> {dst}")


if __name__ == "__main__":
    main()
