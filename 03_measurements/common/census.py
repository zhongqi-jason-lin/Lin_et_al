"""Per-nucleus table of one field at one visit: distance from the collagen, polarization index and transcription call of every
interfollicular nucleus (Methods, "Transcript and protein polarization"; Fig. 5 E-G).

The nuclei, their distances from the collagen and their calls come from the image pipeline's table of matched cells (cell_stats). The index is
measured on the flattened stack of the visit itself (*_flat_p3.tif), whose nucleus labels differ from those of the
matched cells, so each matched cell is first linked to the label it overlaps most.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from skimage.transform import AffineTransform

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "01_image_processing")]
import perinuclear_polarization as pp  # noqa: E402
from cell_stats import loader, schema  # noqa: E402
from perinuclear_polarization.background import compute_territory_map  # noqa: E402
from perinuclear_polarization.polarization import pi_of_nucleus  # noqa: E402
from registration_refinement import compose_coordinate_map, warp_with_coord_map  # noqa: E402

HEIGHT = "distance_above_collagen_um"


def one_file(folder, pattern):
    """The one file of a visit's folder that matches pattern."""
    return next(iter(Path(folder).glob(pattern)))


def link_to_native(visit_dir, visit):
    """({label in the matched mask: label in the visit's own mask}, the visit's own mask). The visit's mask is carried into the
    matched frame with the transform the pipeline stored (registered/*crop_info.json), and each matched label takes the label
    it shares the most voxels with (the smaller label on a tie)."""
    reg = visit_dir.parent / "registered"
    ci = json.loads(one_file(reg, "*crop_info.json").read_text())
    (h, w), (row0, col0), (n_rows, n_cols) = ci["original_ref_shape"], ci["wedge_free_offset"], ci["ref_shape"]
    native = tifffile.imread(one_file(visit_dir, "*_toseg_nucleus_flattened_masks_p3.tif")).astype(np.int32)
    matched = tifffile.imread(one_file(visit_dir, "*_flat_refined_matched_nucleus_masks.tif")).astype(np.int32)
    t = ci["transforms"][visit]
    local = np.load(str(reg / t["local_field_path"])) if t.get("has_local_field") else None
    cmap = compose_coordinate_map(AffineTransform(matrix=np.array(t["matrix"], float)), local, (h, w))
    cmap = cmap[:, row0:row0 + n_rows, col0:col0 + n_cols]
    pairs = []
    for z in range(native.shape[0]):
        warped = warp_with_coord_map(native[z], cmap)
        both = (warped > 0) & (matched[z] > 0)
        pairs.append(pd.DataFrame({"matched": matched[z][both], "native": warped[both]}))
    link = pd.concat(pairs).groupby("matched").native.agg(lambda s: np.bincount(s).argmax()).to_dict()
    return link, native


def load_cells(root, animal, roi, visit):
    """The pipeline's table of matched cells of one field at one visit (root = the mouse's hpc_analysis folder)."""
    cells = loader.load(schema.PRODUCT_MATCHED, (animal, roi, visit), root)
    if "passes_matched_native_volume" not in cells.columns:
        raise RuntimeError(f"{animal}/{roi}/{visit}: the stored table has no passes_matched_native_volume column")
    return cells


def census_field(root, animal, roi, visit):
    """One row per interfollicular nucleus with a distance from the collagen: label, depth (that distance, um), PI_3D,
    is_active_in_observed_region (transcribing), native_activity_call_valid."""
    visit_dir = Path(root) / roi / visit
    link, native = link_to_native(visit_dir, visit)
    mcp = tifffile.imread(one_file(visit_dir, "*_flat_p3.tif"))[:, pp.CH_MEASUREMENT].astype(np.float64)
    territories = compute_territory_map(native, xy_um=pp.XY_UM, z_um=pp.Z_UM)
    cells = load_cells(root, animal, roi, visit)
    rows = []
    for _, c in cells[cells.matched_in_valid_ife == True].dropna(subset=[HEIGHT]).iterrows():  # noqa: E712
        label = link.get(int(c.label))
        pi = pi_of_nucleus(label, native, mcp, territories) if label is not None else None
        if pi is not None:
            rows.append(dict(label=int(c.label), depth=float(c[HEIGHT]), PI_3D=pi,
                             is_active_in_observed_region=bool(c.is_active_in_observed_region),
                             native_activity_call_valid=bool(c.native_activity_call_valid)))
    return pd.DataFrame(rows)
