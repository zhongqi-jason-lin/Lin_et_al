"""Put the two tables of a field and visit together from what the pipeline measured. One row per nucleus."""
import pandas as pd

from cell_stats import schema

# The measured columns and their names in the tables
ROI_STATS_RENAME = {
    "label": "label", "area": "native_area_vox", "volume_um3": "native_volume_um3", "centroid-0": "native_centroid_z_vox",
    "centroid-1": "native_centroid_y_vox", "centroid-2": "native_centroid_x_vox", "touch_border": "native_touch_border",
    "touch_border_faces": "native_touch_border_faces",
}
MORPHO_RENAME = {
    "label": "label", "sphericity": "native_sphericity", "aspect_ratio": "native_aspect_ratio",
    "pc2_sd_um": "native_pc2_sd_um", "tilt_angle_deg": "native_tilt_angle_deg", "solidity": "native_solidity",
}
PER_CELL_RENAME = {
    "label": "label", "z": "native_brightest_z_vox", "y": "native_brightest_y_vox", "x": "native_brightest_x_vox",
    "cell_median": "native_brightest_cell_median", "peak_value": "native_brightest_peak_value",
    "max_over_median": "native_brightest_max_over_median", "is_active_in_observed_region": "is_active_in_observed_region",
    "active_rank": "native_active_rank", "active_z": "native_active_z_vox", "active_y": "native_active_y_vox",
    "active_x": "native_active_x_vox", "peak2_value": "native_peak2_value", "peak2_ratio": "native_peak2_ratio",
    "peak3_value": "native_peak3_value", "peak3_ratio": "native_peak3_ratio",
    "ratio_cutoff_adaptive": "native_ratio_cutoff_adaptive", "native_qc_volume_ok": "native_qc_volume_ok",
    "native_qc_border_ok": "native_qc_border_ok", "observation_complete": "observation_complete",
    "native_activity_call_valid": "native_activity_call_valid",
}
# the chosen site
ACTIVE_SITES_RENAME = {
    "label": "label", "cell_median": "native_active_site_cell_median", "peak_value": "native_active_site_peak_value",
    "max_over_median": "native_active_site_max_over_median", "neighbor_count_bright": "native_active_neighbor_count_bright",
    "avg_neighbor_ratio": "native_active_avg_neighbor_ratio", "nhood_r_z": "native_active_nhood_r_z",
    "nhood_r_xy": "native_active_nhood_r_xy", "threshold_ratio": "native_active_threshold_ratio",
    "peak_rank": "native_active_peak_rank",
}
MATCHED_PROPS_RENAME = {
    "label": "label", "centroid-0": "matched_centroid_z_vox", "centroid-1": "matched_centroid_y_vox",
    "centroid-2": "matched_centroid_x_vox", "nuc_z_min_vox": "matched_nuc_z_min_vox",
    "nuc_y_min_vox": "matched_nuc_y_min_vox", "nuc_x_min_vox": "matched_nuc_x_min_vox",
    "nuc_z_max_vox": "matched_nuc_z_max_vox", "nuc_y_max_vox": "matched_nuc_y_max_vox",
    "nuc_x_max_vox": "matched_nuc_x_max_vox", "distance_above_collagen_um": "distance_above_collagen_um",
    "kde_mode_um": "matched_kde_mode_um", "touch_z_top": "matched_touch_z_top", "touch_z_bottom": "matched_touch_z_bottom",
    "touch_border": "matched_touch_border", "touch_border_faces": "matched_touch_border_faces", "in_rect": "matched_in_rect",
    "in_hf": "matched_in_hf", "in_valid_ife": "matched_in_valid_ife", "_warped_volume_um3": "matched_warped_volume_um3",
    "too_deep": "matched_too_deep", "collagen_surface_variant": "matched_collagen_surface_variant",
    "depth_calculation": "matched_depth_calculation",
}


def _renamed(df, names):
    return df[list(names)].rename(columns=names)


def _with_key(df, key, columns, dtypes):
    """The table with its key columns (mouse, field, visit). Its rows are sorted by label, and its columns and types are those of schema.py."""
    df = df.assign(**dict(zip(("animal", "roi", "timepoint"), key))).sort_values("label", kind="stable").reset_index(drop=True)
    return schema.cast_dtypes(df.reindex(columns=columns), dtypes)


def build_native_stats(key, *, roi_stats, per_cell, active_sites, morpho):
    """The table of step 3: every nucleus of the stack, its place, size, shape, brightest voxels and transcription site.

    The four inputs are joined by label. active_sites holds the nuclei with a site only (it can be empty)."""
    if not set(roi_stats["label"]) == set(per_cell["label"]) == set(morpho["label"]):
        raise ValueError("a nucleus was not measured in every input")
    df = _renamed(roi_stats, ROI_STATS_RENAME)
    parts = [(morpho, MORPHO_RENAME), (per_cell, PER_CELL_RENAME)] + ([(active_sites, ACTIVE_SITES_RENAME)] if len(active_sites) else [])
    for part, names in parts:
        df = df.merge(_renamed(part, names), on="label", how="left", validate="one_to_one")
    return _with_key(df, key, schema.NATIVE_COLUMNS, schema.NATIVE_STATS_DTYPES)


def build_matched_stats(key, *, matched_props, native_stats, lo, hi, keep_labels, coord_lookup):
    """The table of step 7: every nucleus of the cropped stack, with its columns of step 3's table (by label), its brightest voxel in
    the cropped stack (coord_lookup: label -> z, y, x, value) and the six conditions a kept nucleus meets.

    lo, hi: the volume band (um3) for the whole nucleus and for its part inside the shared region."""
    df = _renamed(matched_props, MATCHED_PROPS_RENAME)
    if not set(df["label"]) <= set(native_stats["label"]):
        raise ValueError("a nucleus has no row in step 3's table")
    df = df.merge(native_stats[["label", *schema.COPIED_NATIVE_COLUMNS]], on="label", how="left", validate="one_to_one")
    peaks = [coord_lookup.get(int(lab), (pd.NA,) * 4) for lab in df["label"]]
    for i, name in enumerate(("matched_peak_z_vox", "matched_peak_y_vox", "matched_peak_x_vox", "matched_peak_value")):
        df[name] = pd.array([p[i] for p in peaks], dtype="Float64")
    df["passes_matched_warped_volume"] = df["matched_warped_volume_um3"].astype("Float64").between(lo, hi)
    df["passes_matched_native_volume"] = df["native_volume_um3"].astype("Float64").between(lo, hi)
    df["passes_valid_ife"] = df["matched_in_valid_ife"].astype("boolean")
    df["passes_depth"] = ~df["matched_too_deep"].astype("boolean")
    df["passes_z_top"] = ~df["matched_touch_z_top"].astype("boolean")
    df["passes_z_bottom"] = ~df["matched_touch_z_bottom"].astype("boolean")
    selected = pd.Series(True, index=df.index)
    for name in schema.MATCHED_SELECTION_PREDICATES:
        selected &= df[name].fillna(False).astype(bool)
    df["passes_matched_selection"] = selected.astype("boolean")
    if set(df.loc[selected, "label"]) != set(keep_labels):
        raise ValueError("the table keeps other nuclei than the filtered mask")
    return _with_key(df, key, schema.MATCHED_COLUMNS, schema.MATCHED_STATS_DTYPES)
