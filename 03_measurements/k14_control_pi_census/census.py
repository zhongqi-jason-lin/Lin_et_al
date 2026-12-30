#!/usr/bin/env python3
"""Per-nucleus table of the five K14MS2 control fields (Fig. 4 B and C): distance from the collagen, polarization index and
K14 transcription call.

Inputs with one set per field from the image pipeline (01_image_processing/revisit_pipeline.py):
  <pipe>/<root>/hpc_analysis/ROI<n>/0h/<stem>_flat_p3.tif                             [z, channel, y, x]: SHG, MCP-GFP, H2B
  <pipe>/<root>/hpc_analysis/ROI<n>/0h/<stem>_toseg_nucleus_flattened_masks_p3.tif    nucleus labels
  <pipe>/<root>/hpc_analysis/ROI<n>/0h/<stem>_z_p3.npy                                collagen surface before flattening
Call    the pipeline's transcription-site detector (run_active_site_analysis) on MCP-GFP with the K14 setting: at least
        23 neighboring voxels above the cutoff, and the cutoff at the 0.99 quantile of the null.
Index   ../common/perinuclear_polarization/ as for the K10 nuclei.
Height  0.5 um x (collagen plane - nucleus center). The collagen plane is the rounded median of the surface.
Nuclei  the pipeline's volume (50-500 um3) and border rules, center at or above the collagen, index defined.

    python census.py --pipe <pipeline products> --out <folder> [--mouse 4] [--roi ROI1]
--pipe (or LIN_K14_PIPE) is absolute or relative to LIN_DATA_ROOT. Output: <out>/census/k14_census_<kind>_<mouse>_<ROI>.csv."""
import argparse
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from scipy import ndimage as ndi

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / "common"), str(HERE.parents[1] / "01_image_processing")]
from common.settings import K14MS2, data, lab_name, out_dir  # noqa: E402
import perinuclear_polarization as pp  # noqa: E402
from perinuclear_polarization.background import compute_territory_map  # noqa: E402
from perinuclear_polarization.polarization import pi_of_nucleus  # noqa: E402

MIN_NEIGHBORS, NULL_QUANTILE = 23, 0.99
ROOTS = {   # pipeline root: (mouse, animal key, kind of field)
    K14MS2[1].field: (K14MS2[1].id, K14MS2[1].key, lab_name("K14MS2 visit")),
    K14MS2[2].field: (K14MS2[2].id, K14MS2[2].key, lab_name("K14MS2 visit")),
    K14MS2[3].field: (K14MS2[3].id, K14MS2[3].key, lab_name("K14MS2 visit")),
    K14MS2[4].id: (K14MS2[4].id, K14MS2[4].key, "unablated_0h")}


def transcription_calls(flat, mask):
    """The detector's row of every nucleus: label, is_active, the volume and border rules, whether the call is valid."""
    import revisit_pipeline as pipeline
    rows = {}
    make = pd.DataFrame.__init__

    def keep_rows(self, d=None, *a, **k):              # the detector returns counts only: take the rows it builds
        make(self, d, *a, **k)
        if isinstance(d, list) and d and isinstance(d[0], dict) and "ratio_cutoff_adaptive" in d[0]:
            rows["cells"] = list(d)
    pd.DataFrame.__init__ = keep_rows
    try:
        with tempfile.TemporaryDirectory() as tmp:
            pipeline.run_active_site_analysis(flat, mask, Path(tmp), ch_meas=pp.CH_MEASUREMENT, reporter="transcription",
                                              min_neighbors_above_thr=MIN_NEIGHBORS, null_q=NULL_QUANTILE)
    finally:
        pd.DataFrame.__init__ = make
    return pd.DataFrame(rows["cells"])


def census(flat, animal_key, region):
    stem = flat.name[:-len("_flat_p3.tif")]
    mask_file = flat.parent / f"{stem}_toseg_nucleus_flattened_masks_p3.tif"
    calls = transcription_calls(flat, mask_file)
    mask = tifffile.imread(mask_file).astype(np.int32)
    labels = np.unique(mask[mask > 0])
    center = pd.DataFrame(ndi.center_of_mass(mask > 0, mask, labels), index=labels, columns=list("zyx"))
    collagen = float(np.round(np.median(np.load(flat.parent / f"{stem}_z_p3.npy"))))
    mcp = tifffile.imread(flat)[:, pp.CH_MEASUREMENT].astype(np.float64)
    territories = compute_territory_map(mask, xy_um=pp.XY_UM, z_um=pp.Z_UM)
    rows = []
    for c in calls.itertuples():
        z, y, x = center.loc[c.label]
        height = (collagen - z) * pp.Z_UM
        if not (c.native_qc_volume_ok and c.native_qc_border_ok and height >= 0):
            continue
        pi = pi_of_nucleus(c.label, mask, mcp, territories)
        if pi is not None:
            rows.append(dict(animal_key=animal_key, region=region, native_label=int(c.label), distance_above_collagen_um=height,
                             is_active_in_observed_region=bool(c.is_active),
                             native_activity_call_valid=bool(c.native_activity_call_valid), PI_3D=pi,
                             centroid_z=z, centroid_y=y, centroid_x=x))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pipe", default=os.environ.get("LIN_K14_PIPE"))
    ap.add_argument("--out")
    ap.add_argument("--mouse", type=int, choices=(1, 2, 3, 4))
    ap.add_argument("--roi", default="ROI*")
    a = ap.parse_args()
    if not a.pipe:
        raise SystemExit("give the pipeline products: --pipe or LIN_K14_PIPE")
    pipe = Path(a.pipe) if Path(a.pipe).is_absolute() else data(a.pipe)
    out = out_dir("k14_control_pi_census", a.out) / "census"
    out.mkdir(exist_ok=True)
    for root in [K14MS2[a.mouse].field] if a.mouse else ROOTS:
        mouse, animal_key, kind = ROOTS[root]
        for flat in sorted((pipe / root / "hpc_analysis").glob(f"{a.roi}/0h/*_flat_p3.tif")):
            roi = flat.parent.parent.name
            t = census(flat, animal_key, f"{kind}|{roi}")
            t.to_csv(out / f"k14_census_{kind}_{mouse}_{roi}.csv", index=False)
            print(mouse, roi, len(t), "nuclei", flush=True)


if __name__ == "__main__":
    main()
