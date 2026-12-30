"""Cut two regions out of the lab's processed stacks. pipeline/derive/Fig4/ah_images.py cuts the example cells of Fig. 4A and 4H from them.

    python crop_regions.py <K10-mNeonGreen stack> <K10MS2 stack> <out>
The first holds both cells of Fig. 4H, the second the polarized cell of Fig. 4A. The regions are plain slices of the arrays
(z, channel, y, x) written to <out>/inputs/. The K10MS2 one has a .json that says where it lies in the full stack."""
import json
import sys
from pathlib import Path

import numpy as np
import tifffile


def main(k10_mng, k10_ms2, out):
    out = Path(out) / "inputs"
    to = out / "src_4H"
    to.mkdir(parents=True, exist_ok=True)
    with tifffile.TiffFile(k10_mng) as t:                                  # read only the planes needed (3 channels per plane)
        region = np.stack([np.stack([t.pages[z * 3 + c].asarray()[1300:2200, 0:800] for c in range(3)]) for z in range(15, 32)])
    tifffile.imwrite(to / "k10mng_region_z15-31_x0_y1300.tif", region, imagej=True, metadata={"axes": "ZCYX"})

    to = out / "src_3B" / "t17"
    to.mkdir(parents=True, exist_ok=True)
    stack = tifffile.imread(k10_ms2)
    y0, y1, x0, x1 = 718, 1340, 1231, 1826                                       # 900 px around (x 1681, y 1168) cut at the edges
    region = stack[:, :, y0:y1, x0:x1]
    tifffile.imwrite(to / "day0_FLAT_desp_selZ_region.tif", region, imagej=True, metadata=dict(axes="ZCYX"))
    (to / "day0_FLAT_desp_selZ_region.json").write_text(json.dumps(dict(
        source=Path(k10_ms2).name, full_shape=list(stack.shape), region_x0=x0, region_y0=y0, region_shape=list(region.shape)), indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:4])
