"""Nuclei, K10-transcribing nuclei and epidermal thickness of every field of the E-cadherin mice on day 3 and day 17 (Fig. 5 C and
E-G, fig. S5 A and B).

    python k10_tables.py [--out DIR]
        -> <DIR>/per_field_visit.csv      one row per field and visit: nuclei, K10-transcribing nuclei, basal nuclei (up to 8.5 um above
                                          the collagen), suprabasal nuclei, thickness
           <DIR>/per_field_frac_bin.csv   nuclei and K10-transcribing nuclei in each bin of fractional distance from the collagen
Settings: LIN_DATA_ROOT (the data root), --out or LIN_MEASURE_OUT. The mice and fields: ../common/ecad_mice.py.

The nuclei, their distances from the collagen and their transcription calls come from the image pipeline's table of matched cells
(cell_stats), which keeps the interfollicular nuclei of 50-500 um3.
Thickness of a field = the 99th percentile, over its nuclei, of the top edge of the nucleus: the distance of its centroid from the collagen + one
SD of its voxels along its middle principal axis.
Fractional distance = distance / thickness of the field. It is clipped to [0, 1] and sorted into 20 bins of 0.05 closed on the right."""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.ecad_mice import FIELDS, MICE  # noqa: E402
from common.settings import data, lab_name, out_dir  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "01_image_processing"))
from cell_stats.loader import load as load_cells  # noqa: E402

BASAL_UM, BIN = 8.5, 0.05


def one_field(mouse, field, day):
    """(row of the visit table, rows of the bin table) of one field at one visit."""
    genotype, folder, name, _, visits = MICE[mouse]
    c = load_cells("matched", (name, field, visits[day]), data(folder))
    height, active = c.distance_above_collagen_um.astype(float), c.is_active_in_observed_region.astype(bool)
    assert (c.matched_collagen_surface_variant == "p3").all() and height.notna().all(), (mouse, field, day)
    thickness = (height + c.native_pc2_sd_um.astype(float) / 2).quantile(0.99)
    key = dict(genotype=genotype, mouse=mouse.replace("-", " "), field=field, visit=lab_name(f"Day {day}"))
    basal = int((height <= BASAL_UM).sum())
    visit = dict(key, n_nuclei=len(c), n_active=int(active.sum()), basal_cells=basal, suprabasal_cells=len(c) - basal, thickness_um=thickness)
    edges = np.arange(0, 1.0 + BIN, BIN)
    frac = pd.cut((height / thickness).clip(0.0, 1.0), bins=edges, labels=(edges[:-1] + BIN / 2).round(3), include_lowest=True).astype(float)
    bins = active.groupby(frac.rename("frac_depth")).agg(cell_count="size", active_count="sum").reset_index()
    return visit, bins.assign(**key)[[*key, "frac_depth", "cell_count", "active_count"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    out = out_dir("ecad_tables", ap.parse_args().out)
    visits, bins = zip(*(one_field(*f) for f in FIELDS))
    pd.DataFrame(visits).to_csv(out / "per_field_visit.csv", index=False)
    pd.concat(bins).to_csv(out / "per_field_frac_bin.csv", index=False)
    print(len(visits), "fields x visits,", sum(v["n_nuclei"] for v in visits), "nuclei")


if __name__ == "__main__":
    main()
