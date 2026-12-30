"""The images of the single-EDU ablations (4 mice, 0, 4, 12 and 24 h) that were annotated manually:
  annotation/assets/<visit>.tif   nucleus (H2B) and MCP-GFP channels at every second pixel in x and y for clicking the
                                  ablation center (annotate_centers.py). annotation/manifest.tsv lists them
  count_inputs/images/<visit>.tif the same two channels at full resolution for selecting the nuclei of the ablated region
  count_inputs/masks/<visit>__masks.tif, <visit>__centroids.tsv  its nucleus labels and their centers (z, y, x in pixels)

    LIN_DATA_ROOT=<data root> python export_images.py [--out <folder>]"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.settings import K10MS2, data, out_dir  # noqa: E402

STACKS = "working_files/ablation_center_annotation/scout/shipped"   # the flattened stacks and masks relative to the data root
COHORT = "WT_K10_single_EDU_ablation"
MICE = [K10MS2[10].folder, K10MS2[11].folder, K10MS2[12].folder, K10MS2[9].folder]
VISITS = ["0h", "4h", "12h", "24h"]
MCP, NUCLEUS = 1, 2                                                  # channels of the stacks (0 = SHG)
STEP = 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", help="output folder (default: $LIN_MEASURE_OUT/ablation_centers)")
    out, root = out_dir("ablation_centers", ap.parse_args().out), data(STACKS)
    small, images, masks = out / "annotation/assets", out / "count_inputs/images", out / "count_inputs/masks"
    for d in (small, images, masks):
        d.mkdir(parents=True, exist_ok=True)
    rows = []
    for mouse in MICE:
        for visit in VISITS:
            stack_file, = (root / COHORT / mouse / "hpc_analysis/ablated" / visit).glob("*_flat_fused_refined.tif")
            stack = tifffile.imread(stack_file)                       # z, channel, y, x
            labels = tifffile.imread(stack_file.with_name(stack_file.stem + "_nucleus_flattened_masks_filtered.tif"))
            if (stack.shape[0], *stack.shape[2:]) != labels.shape:
                raise ValueError(f"{mouse} {visit}: stack {stack.shape}, masks {labels.shape}")
            name = f"{COHORT}__{mouse.replace(' ', '_')}__{visit}"
            pair = np.ascontiguousarray(stack[:, [NUCLEUS, MCP]]).astype(np.uint16)
            tifffile.imwrite(small / f"{name}.tif", np.ascontiguousarray(pair[..., ::STEP, ::STEP]), imagej=True,
                             metadata={"axes": "ZCYX", "Labels": ["nucleus", "MCP"]}, compression="zlib")
            tifffile.imwrite(images / f"{name}.tif", pair, compression="zlib")
            tifffile.imwrite(masks / f"{name}__masks.tif", labels.astype(np.uint16), compression="zlib")
            ids = np.unique(labels)[1:]
            z, y, x = np.array(ndi.center_of_mass(labels > 0, labels, ids)).T.round(2)
            pd.DataFrame(dict(label=ids, z=z, y=y, x=x)).to_csv(masks / f"{name}__centroids.tsv", sep="\t", index=False)
            rows.append(dict(cohort=COHORT, animal=mouse, timepoint=visit, asset=f"{name}.tif", ds_xy=STEP, mask_H=labels.shape[1],
                             mask_W=labels.shape[2], src_stack=stack_file.relative_to(root).as_posix()))
            print(f"{mouse} {visit}: {len(ids)} nuclei", flush=True)
    pd.DataFrame(rows).to_csv(out / "annotation/manifest.tsv", sep="\t", index=False)


if __name__ == "__main__":
    main()
