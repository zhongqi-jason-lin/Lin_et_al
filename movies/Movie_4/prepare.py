"""The inputs of movie4.py: the ablated field of Fig. 3 G (K10MS2 mouse 9, 0 h) cut from the image pipeline's output.

    python prepare.py <data_root> <out_dir>

  vol_0h.npy            the registered 0-h image (SHG, MCP-GFP, K14-H2BmCh) with all planes in a square of 80 um around the circle's middle
  field0h_mip_epi.npy   maximum projections of the whole 0-h field: the nuclei and MCP-GFP down to the collagen and SHG 4 um further
  masks_0h.npz          the masks of the analyzed nuclei whose center lies in Fig. 3 G's tile (50.2 um square), inside and outside the circle (15 um
                        around the laser's aim), suprabasal (above 40 % of the field's thickness as in Fig. S3 F) and basal
  cut.json              where the cut lies"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import tifffile

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "01_image_processing"), str(REPO / "pipeline/derive")]
os.environ["LIN_DATA_ROOT"] = sys.argv[1] if len(sys.argv) > 1 else ""       # where the names of the mice are looked up
from cell_stats import loader, schema  # noqa: E402
from common import ablation  # noqa: E402
from common.paths import K10MS2  # noqa: E402

MOUSE, VISIT = K10MS2[9].folder, "0h"
FOLDER = f"snapshot/WT_ablation/WT_K10_single_EDU_ablation/{MOUSE}/hpc_analysis"
UM, DZ = 0.27, 0.5


def planes(tif, shape, first, last, channel):
    return (tif.pages[k * shape[1] + channel].asarray() for k in range(first, min(last, shape[0] - 1) + 1))


def main(root, out):
    folder, out = Path(root) / FOLDER, Path(out)
    out.mkdir(parents=True, exist_ok=True)
    os.environ["LIN_DATA_ROOT"] = str(root)                             # where the module ablation reads
    aim = ablation.center_rows().loc[(MOUSE, VISIT)]
    row, col = json.loads((folder / "ablated/registered/ablated_crop_info.json").read_text())["wedge_free_offset"]
    cx, cy = float(aim.center_x_native) - col, float(aim.center_y_native) - row
    half = int(round(80.0 / 2 / UM))
    x0, y0 = int(round(cx - half)), int(round(cy - half))
    cut = np.s_[y0:y0 + 2 * half, x0:x0 + 2 * half]
    (surface,), (stack,), (masks,) = (list((folder / f"ablated/{VISIT}").glob(p))
                                      for p in ("*_z_p3.npy", "*_flat_p3.tif", "*_flat_refined_matched_nucleus_masks.tif"))
    collagen = int(np.floor(float(np.nanmedian(np.load(surface)))))
    with tifffile.TiffFile(folder / f"ablated/registered/ablated_crop_{VISIT}_p3.tif") as t:
        shape = t.series[0].shape
        np.save(out / "vol_0h.npy", np.stack([np.stack([t.pages[k * shape[1] + c].asarray()[cut] for c in range(shape[1])]) for k in range(shape[0])]))
    with tifffile.TiffFile(stack) as t:
        shape = t.series[0].shape
        np.save(out / "field0h_mip_epi.npy", np.stack([np.max(list(planes(t, shape, 0, last, c)), axis=0)
                                                        for c, last in enumerate((collagen + 8, collagen, collagen))]))
    json.dump(dict(win_origin_crop_px=[x0, y0], win_n_px=2 * half, center_crop_px=[cx, cy], wedge_free_offset_rc=[row, col], collagen_plane=collagen),
              open(out / "cut.json", "w"), indent=1)

    cells, _ = loader.load_commit(schema.PRODUCT_MATCHED, (MOUSE, "ablated", VISIT), str(folder))
    cells = cells[cells.passes_matched_selection.fillna(False).astype(bool)]
    circle = np.hypot(cells.native_centroid_x_vox - aim.center_x_native, cells.native_centroid_y_vox - aim.center_y_native) * UM <= 15.0
    tile = ((cells.matched_centroid_x_vox - cx).abs() * UM <= 25.1) & ((cells.matched_centroid_y_vox - cy).abs() * UM <= 25.1)
    high = cells.distance_above_collagen_um > 0.40 * ablation.thickness_um(ablation.visit_nuclei(MOUSE, VISIT))
    labels, save = tifffile.imread(masks)[(slice(None), *cut)], {}
    for name, where in (("region", circle), ("outside", ~circle)):
        kept = np.where(np.isin(labels, cells.label[where & tile]), labels, 0)
        touching = np.zeros(kept.shape, bool)                          # touching nuclei are set two voxels apart
        for axis in range(3):
            for step in (1, -1):
                beside = np.roll(kept, step, axis=axis)
                touching |= (beside > 0) & (beside != kept) & (kept > 0)
        kept = np.where(touching, 0, kept)
        for layer, sel in (("suprabasal", high), ("basal", ~high)):
            save[f"{name}_{layer}"] = np.isin(kept, cells.label[where & tile & sel]).astype(np.uint8)
    np.savez_compressed(out / "masks_0h.npz", **save)


if __name__ == "__main__":
    main(*sys.argv[1:3])
