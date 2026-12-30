#!/usr/bin/env python3
"""Per-frame polarization index (../common/perinuclear_polarization/) of every ever-transcribing Fig. 1 time-lapse cell.
It gives fig. S4H its measurement noise: how much the index of the same cell changes between frames 5 min apart.

One call = one mouse x one frame of the Fig. 1 analysis window -> <out>/<sample>_f<frame>.csv: sample, animal_key,
frame, label (the cell's number, track_id in the pipeline's tables), PI_3D (empty when the ring holds no signal), one row per ever-transcribing cell
present in that frame.

Usage: LIN_DATA_ROOT=<data root> python pi_timecourse.py --mouse 2 --frame 14 [--out <folder>]
Default output folder: $LIN_MEASURE_OUT/pi_timecourse (common/settings.py).
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / "common")]
from common.settings import K10MS2, data, lab_name, out_dir  # noqa: E402
import perinuclear_polarization as pp  # noqa: E402
from perinuclear_polarization.background import compute_territory_map  # noqa: E402
from perinuclear_polarization.polarization import pi_of_nucleus  # noqa: E402

MOVIES = "timelapse/WT_timelapse"             # the outputs of 01_image_processing/timelapse_pipeline.py relative to the data root
MICE = {   # the four movies (K10MS2 mice 2 to 5): animal key
    K10MS2[2].id: K10MS2[2].key,
    K10MS2[3].id: K10MS2[3].key,
    K10MS2[4].id: K10MS2[4].key,
    K10MS2[5].id: K10MS2[5].key,
}
WINDOW = list(range(14, 51))                  # the 37 frames of the Fig. 1 analysis window


def run(sample, frame, out):
    animal_key = MICE[sample]
    d = data(f"{MOVIES}/{lab_name(f'movie {sample}')}/timelapse_analysis")
    movie = tifffile.memmap(next(d.glob("*_flat_drift_corrected_cropped.tif")))     # [t, z, channel, y, x]
    n_z = movie.shape[1]
    with tifffile.TiffFile(next(d.glob("*_tracked_filtered_masks.tif"))) as tf:
        mask = np.stack([tf.pages[frame * n_z + z].asarray() for z in range(n_z)]).astype(np.int32)
    mcp = np.asarray(movie[frame, :, pp.CH_MEASUREMENT], dtype=np.float64)
    territories = compute_territory_map(mask, xy_um=pp.XY_UM, z_um=pp.Z_UM)
    bursts = pd.read_csv(next(d.glob("*_burst_parameters.csv")))
    cells = np.unique(bursts.loc[(bursts["start_frame"] <= WINDOW[-1]) & (bursts["end_frame"] >= WINDOW[0]), "track_id"])
    present = set(np.unique(mask)) - {0}
    rows = [dict(sample=sample, animal_key=animal_key, frame=frame, label=c, PI_3D=pi_of_nucleus(c, mask, mcp, territories))
            for c in cells if c in present]
    dest = out / f"{sample}_f{frame:02d}.csv"
    pd.DataFrame(rows).to_csv(dest.with_suffix(".tmp"), index=False)
    os.replace(dest.with_suffix(".tmp"), dest)
    print(f"{sample} frame {frame}: {len(rows)} cells -> {dest}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", help="output folder (default: $LIN_MEASURE_OUT/pi_timecourse)")
    ap.add_argument("--mouse", required=True, type=int, choices=(2, 3, 4, 5))
    ap.add_argument("--frame", required=True, type=int, choices=WINDOW, metavar="14-50")
    a = ap.parse_args()
    run(K10MS2[a.mouse].id, a.frame, out_dir("pi_timecourse", a.out))


if __name__ == "__main__":
    main()
