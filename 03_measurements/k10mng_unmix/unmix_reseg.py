"""K10-mNeonGreen fields: the nuclei segmented again after the mNeonGreen signal that bleeds into the H2B-mCherry channel is removed.

For each visit of a field:
  1. the flattened stack (*_flat_p3.tif: channel 1 mNeonGreen, channel 2 H2B-mCherry) and the pipeline's nucleus masks
     (*_toseg_nucleus_flattened_masks_p3.tif) are read;
  2. alpha = slope of mCherry on mNeonGreen (least squares) over the background: voxels at least 4 dilations away from any nucleus
     and in the top quarter of mNeonGreen;
  3. unmixed = max(mCherry - alpha x mNeonGreen, 0);
  4. Cellpose-SAM segments the unmixed channel with the settings of the image pipeline.
Writes <out>/masks/<field>/<visit>_unmix_nucmask.tif and <out>/stats/<field>.json (alpha, number of nuclei).

    LIN_DATA_ROOT=<data root> python unmix_reseg.py --idx <0-2> --out <out> --model_dir <Cellpose-SAM model file>"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import tifffile
from scipy.ndimage import binary_dilation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.settings import K10MNG, data, lab_name, out_dir  # noqa: E402

DXY, DZ = 0.27, 0.50
VISITS = ["0h", "12h", "24h", "36h", "48h"]
FIELDS = [(K10MNG[2].id, "ROI1"), (K10MNG[3].id, "ROI1"), (K10MNG[1].id, "ROI2")]   # Fig. 4H': all three at 0 h. Fig. 4I: the last one (0-48 h)
CELLPOSE = dict(do_3D=True, z_axis=0, channels=[0, 0], diameter=None, min_size=0, anisotropy=DZ / DXY, flow3D_smooth=1.0,
                progress=False)


def bleed_through(green, red, nuclei):
    """(alpha, offset) of red = alpha x green + offset over the bright-green background"""
    far = ~binary_dilation(nuclei > 0, iterations=4)
    g, r = green[far].astype(np.float64), red[far].astype(np.float64)
    high = g > np.quantile(g, 0.75)
    g, r = g[high], r[high]
    if len(g) > 500000:
        i = np.random.default_rng(0).choice(len(g), 500000, replace=False)
        g, r = g[i], r[i]
    a, b = np.linalg.lstsq(np.vstack([g, np.ones_like(g)]).T, r, rcond=None)[0]
    return float(max(a, 0.0)), float(b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--idx", type=int, required=True, choices=range(len(FIELDS)))
    ap.add_argument("--out", help="output folder (default: $LIN_MEASURE_OUT/k10mng_unmix)")
    ap.add_argument("--model_dir", required=True, help="the Cellpose-SAM model file")
    args = ap.parse_args()
    key, field = FIELDS[args.idx]
    out = out_dir("k10mng_unmix", args.out)
    masks = out / "masks" / f"{key}_{field}"
    masks.mkdir(parents=True, exist_ok=True)
    (out / "stats").mkdir(exist_ok=True)
    from cellpose import models
    model = models.CellposeModel(gpu=True, pretrained_model=args.model_dir)
    rows = []
    for visit in VISITS:
        d = data(f"snapshot/K10_pattern_revisit/K10mNG/{lab_name(key)}/hpc_analysis") / field / visit
        stack = tifffile.imread(next(d.glob("*_flat_p3.tif")))
        green, red = stack[:, 1].astype(np.float32), stack[:, 2].astype(np.float32)
        alpha, offset = bleed_through(green, red, tifffile.imread(next(d.glob("*_toseg_nucleus_flattened_masks_p3.tif"))))
        nuclei, _, _ = model.eval(np.clip(red - alpha * green, 0, None).astype(np.float32), **CELLPOSE)
        tifffile.imwrite(masks / f"{visit}_unmix_nucmask.tif", nuclei.astype(np.uint16), compression="zlib")
        rows.append(dict(visit=visit, alpha=round(alpha, 4), offset=round(offset, 1), n_nuclei=int(len(np.unique(nuclei)) - 1)))
        print(f"{key} {field} {visit}: alpha {alpha:.3f}, {rows[-1]['n_nuclei']} nuclei", flush=True)
    (out / "stats" / f"{key}_{field}.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
