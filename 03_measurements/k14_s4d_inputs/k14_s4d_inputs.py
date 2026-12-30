#!/usr/bin/env python3
"""Step B of k14_s4d_inputs: the inputs of fig. S4 D for K14MS2 mice 1, 2 and 3 (one field each as in Fig. 4 B
and C) from the outputs of step A (segment_field.sh).

S4 D counts the nuclei and the site calls of the Fig. 4 B/C census (../k14_control_pi_census/). Its script
(pipeline/derive/S4/d_k14.py) recomputes each call on the flattened stack and nucleus masks of step A. So each census nucleus
is matched here to its nucleus in those masks (mutual-nearest centroid at most 2 voxels apart).
Hair follicles: the manually drawn outlines with pipeline/derive/common/hf_zone.py.

Writes <OUT>/k14_s4d/<field>/ROI1/0h/ (<field> = the mouse's folder in the lab's files, K14MS2[1].field):
  <stack>_0h_flat_p3.tif, <stack>_0h_toseg_nucleus_flattened_masks_p3_filtered.tif   copies of step A's outputs
  <stack>_0h_rerun_cells_k14pilot.csv    every nucleus of step A: label (in the masks), in_calibration_set (it passed the
      pipeline's size and border checks, so its voxels set the field's cutoff), centroid, the pipeline's own cutoff and call
  <stack>_0h_k14_nuclei_k14pilot.csv     every census nucleus: label (its nucleus in the masks, -1 = no match), census_row,
      centroid (px), distance_above_collagen_um, in_valid_ife (outside the follicles), is_active_k23_census (its call)

Usage: k14_s4d_inputs.py [OUT] [--seg_root DIR]
  OUT         output folder (default: common/settings.py out_dir)
  --seg_root  step A's run folders, <seg_root>/<field>/hpc_analysis/ (default: OUT/seg)"""
import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from scipy.spatial import cKDTree

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "03_measurements"), str(REPO / "01_image_processing"), str(REPO / "pipeline/derive/common")]
import hf_zone                                                                      # noqa: E402
from cell_stats import loader, schema                                               # noqa: E402
from common.settings import K14MS2, data, lab_name, out_dir                                           # noqa: E402

CENSUS = "downstream/paper_inputs/k14_census/deliver/census"
OUTLINES = "downstream/paper_inputs/k14_follicle_outlines/follicle_files"
MICE = (K14MS2[1], K14MS2[2], K14MS2[3])
CENTROID = ["native_centroid_z_vox", "native_centroid_y_vox", "native_centroid_x_vox"]
MAX_DISTANCE_VOX = 2


def match(census, cells):
    """Per census nucleus the row of its nucleus in cells (-1 when the two are not each other's nearest within 2 voxels)."""
    P, C = cells[CENTROID].to_numpy(float), census[["centroid_z", "centroid_y", "centroid_x"]].to_numpy(float)
    d, i = cKDTree(P).query(C)
    _, back = cKDTree(C).query(P)
    return np.where((d <= MAX_DISTANCE_VOX) & (back[i] == np.arange(len(C))), i, -1)


def field(mouse, seg_root, out):
    name = mouse.field
    run = seg_root / name / "hpc_analysis"
    image, = (run / "ROI1" / "0h").glob("*_flat_p3.tif")
    stack = image.name.removesuffix("_flat_p3.tif")
    cells = loader.load(schema.PRODUCT_NATIVE, (name, "ROI1", "0h"), run, include_rejected=True
                        ).sort_values("label").reset_index(drop=True)
    qc = cells.native_qc_volume_ok.astype(bool) & cells.native_qc_border_ok.astype(bool)
    table = cells[["label", *CENTROID, "native_qc_volume_ok", "native_qc_border_ok"]].copy()
    table.insert(1, "in_calibration_set", qc)
    table["ratio_cutoff_default_store"] = cells.native_ratio_cutoff_adaptive
    table["is_active_default_store"] = cells.is_active_in_observed_region

    c = pd.read_csv(data(f"{CENSUS}/k14_census_{lab_name('K14MS2 visit')}_{mouse.id}_ROI1.csv"))
    row = match(c, cells)
    z = np.load(data(f"{OUTLINES}/{name}/ROI1/0h/{stack}_follicle_data.npz"), allow_pickle=True)
    assert bool(z["manual"]), (name, "the follicle outline is not the manually drawn one")
    zone = hf_zone.follicle_zone(np.asarray(z["mask"], bool))
    nuclei = pd.DataFrame({
        "label": np.where(row >= 0, cells.label.to_numpy()[row], -1), "census_row": np.arange(len(c)),
        "centroid_z": c.centroid_z, "centroid_y": c.centroid_y, "centroid_x": c.centroid_x,
        "distance_above_collagen_um": c.distance_above_collagen_um,
        "in_valid_ife": hf_zone.in_valid_ife(zone, c.centroid_y, c.centroid_x),
        "is_active_k23_census": c.is_active_in_observed_region.astype(bool)})

    o = out / name / "ROI1" / "0h"
    o.mkdir(parents=True, exist_ok=True)
    for f in (f"{stack}_flat_p3.tif", f"{stack}_toseg_nucleus_flattened_masks_p3_filtered.tif"):
        shutil.copy2(run / "ROI1" / "0h" / f, o / f)
    assert zone.shape == tifffile.imread(o / f).shape[1:], (name, "the outline and the masks differ in size")
    table.to_csv(o / f"{stack}_rerun_cells_k14pilot.csv", index=False)
    nuclei.to_csv(o / f"{stack}_k14_nuclei_k14pilot.csv", index=False)
    print(f"{name}: {int(nuclei.label.isin(table.label[qc]).sum())}/{len(nuclei)} census nuclei matched, "
          f"{int(nuclei.in_valid_ife.sum())} outside the follicles, {int(nuclei.is_active_k23_census.sum())} transcribing",
          flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out", nargs="?")
    ap.add_argument("--seg_root", type=Path)
    a = ap.parse_args()
    base = Path(out_dir("k14_s4d_inputs", a.out))
    for mouse in MICE:
        field(mouse, a.seg_root or base / "seg", base / "k14_s4d")
