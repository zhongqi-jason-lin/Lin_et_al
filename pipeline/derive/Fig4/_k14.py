"""The nuclei of the K14MS2 mice in Fig. 4B and C: distance from the collagen, PI_3D, transcription call, and in_valid_ife = in the
interfollicular epidermis (outside the hair follicles, which were outlined manually).

5 fields of 4 mice: two of K14MS2 mouse 4 and one each of mice 1, 2 and 3."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import hf_zone  # noqa: E402
from common.paths import K14MS2, inp, lab_name  # noqa: E402

CENSUS = "downstream/paper_inputs/k14_census/deliver/census"
OUTLINES = "downstream/paper_inputs/k14_follicle_outlines/follicle_files"
# (field, census file, folder of the outlines) in the row order of Fig. 4C's table
FIELDS = [(f"{K14MS2[4].tag}_ROI1", f"k14_census_unablated_0h_{K14MS2[4].id}_ROI1", f"{K14MS2[4].id}/ROI1/0h"),
          (f"{K14MS2[4].tag}_ROI2", f"k14_census_unablated_0h_{K14MS2[4].id}_ROI2", f"{K14MS2[4].id}/ROI2/0h"),
          (K14MS2[1].tag, f"k14_census_{lab_name('K14MS2 visit')}_{K14MS2[1].id}_ROI1", f"{K14MS2[1].field}/ROI1/0h"),
          (K14MS2[2].tag, f"k14_census_{lab_name('K14MS2 visit')}_{K14MS2[2].id}_ROI1", f"{K14MS2[2].field}/ROI1/0h"),
          (K14MS2[3].tag, f"k14_census_{lab_name('K14MS2 visit')}_{K14MS2[3].id}_ROI1", f"{K14MS2[3].field}/ROI1/0h")]


def outline_mask(rel):
    z = np.load(inp(f"{OUTLINES}/{rel}/*_follicle_data.npz"), allow_pickle=True)
    assert bool(z["manual"]), rel
    return np.asarray(z["mask"], bool)


def census():
    parts = []
    for fld, name, rel in FIELDS:
        c = pd.read_csv(inp(f"{CENSUS}/{name}.csv"))
        zone = hf_zone.follicle_zone(outline_mask(rel))
        parts.append(c.assign(field=fld, in_valid_ife=hf_zone.in_valid_ife(zone, c.centroid_y, c.centroid_x)))
    return pd.concat(parts, ignore_index=True)
