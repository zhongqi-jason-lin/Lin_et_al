"""The two tables of a field and visit: columns, types, and the states a table can have.

native (step 3): every nucleus of the stack. matched (step 7): every nucleus of the region all visits share (with its native
columns). In the shared region a nucleus is kept (passes_matched_selection) when it meets MATCHED_SELECTION_PREDICATES.
"""
import pandas as pd

SCHEMA_VERSION = "0.3.0"            # of the columns
ALGORITHM_VERSION = "0.2.0"         # of the measurements. The reader takes tables of these two versions only

PRODUCT_NATIVE = "native"
PRODUCT_MATCHED = "matched"
KEY_COLUMNS = ["animal", "roi", "timepoint", "label"]
SELECTION_COLUMN = "passes_matched_selection"

STATUS_SUCCESS = "success"
STATUS_ACTIVITY_UNCALIBRATED = "activity_uncalibrated"          # all nuclei measured but no cutoff: no site calls
STATUS_ACTIVITY_NOT_APPLICABLE = "activity_not_applicable"      # all nuclei measured without a transcription reporter: no site calls
STATUS_PARTIAL_ENRICHMENT = "partial_enrichment"                # matched: the brightest voxel is missing for some nuclei
# without a table
STATUS_NO_SEGMENTED_CELLS = "no_segmented_cells"
STATUS_ACTIVITY_FAILED = "activity_failed"
STATUS_NO_MATCHED_CELLS = "no_matched_cells"
STATUS_FAILED_SELECTION = "failed_selection"

SHARD_BEARING_STATUSES = frozenset({
    STATUS_SUCCESS, STATUS_ACTIVITY_UNCALIBRATED, STATUS_ACTIVITY_NOT_APPLICABLE, STATUS_PARTIAL_ENRICHMENT})
# what the reader accepts when nothing else is asked for, and what step 7 accepts from step 3
SERVING_DEFAULT_STATUSES = frozenset({STATUS_SUCCESS, STATUS_ACTIVITY_NOT_APPLICABLE})
NATIVE_LOADABLE_STATUSES = frozenset({STATUS_SUCCESS, STATUS_ACTIVITY_UNCALIBRATED, STATUS_ACTIVITY_NOT_APPLICABLE})
PRODUCT_STATUSES = {
    PRODUCT_NATIVE: NATIVE_LOADABLE_STATUSES | {STATUS_NO_SEGMENTED_CELLS, STATUS_ACTIVITY_FAILED},
    PRODUCT_MATCHED: frozenset({STATUS_SUCCESS, STATUS_PARTIAL_ENRICHMENT, STATUS_NO_MATCHED_CELLS, STATUS_FAILED_SELECTION})}

# Columns in the order of the table. native_brightest_*: the brightest voxel. native_active_*: the transcription site (empty without
# one). is_active_in_observed_region: the site call (empty where native_activity_call_valid is False). observation_complete is False
# for a nucleus cut by a face of the stack. The paper uses one of the shape measures: native_pc2_sd_um (thickness).
NATIVE_STATS_DTYPES = {
    "animal": "string", "roi": "string", "timepoint": "string", "label": "Int64", "native_area_vox": "Int64",
    "native_volume_um3": "Float64", "native_centroid_z_vox": "Float64", "native_centroid_y_vox": "Float64",
    "native_centroid_x_vox": "Float64", "native_touch_border": "boolean", "native_touch_border_faces": "string",
    "native_sphericity": "Float64", "native_aspect_ratio": "Float64", "native_pc2_sd_um": "Float64",
    "native_tilt_angle_deg": "Float64", "native_solidity": "Float64", "native_qc_volume_ok": "boolean",
    "native_qc_border_ok": "boolean", "observation_complete": "boolean", "native_brightest_z_vox": "Float64",
    "native_brightest_y_vox": "Float64", "native_brightest_x_vox": "Float64", "native_brightest_cell_median": "Float64",
    "native_brightest_peak_value": "Float64", "native_brightest_max_over_median": "Float64",
    "native_activity_call_valid": "boolean", "is_active_in_observed_region": "boolean", "native_active_rank": "Float64",
    "native_active_z_vox": "Float64", "native_active_y_vox": "Float64", "native_active_x_vox": "Float64",
    "native_peak2_value": "Float64", "native_peak2_ratio": "Float64", "native_peak3_value": "Float64",
    "native_peak3_ratio": "Float64", "native_ratio_cutoff_adaptive": "Float64", "native_active_site_cell_median": "Float64",
    "native_active_site_peak_value": "Float64", "native_active_site_max_over_median": "Float64",
    "native_active_neighbor_count_bright": "Int64", "native_active_avg_neighbor_ratio": "Float64",
    "native_active_nhood_r_z": "Int64", "native_active_nhood_r_xy": "Int64", "native_active_threshold_ratio": "Float64",
    "native_active_peak_rank": "Int64",
}
NATIVE_COLUMNS = list(NATIVE_STATS_DTYPES)
COPIED_NATIVE_COLUMNS = [c for c in NATIVE_COLUMNS if c not in KEY_COLUMNS]

# matched_*: measured in the cropped stack. distance_above_collagen_um: um (positive above the collagen)
MATCHED_STATS_DTYPES = {
    "animal": "string", "roi": "string", "timepoint": "string", "label": "Int64", "matched_centroid_z_vox": "Float64",
    "matched_centroid_y_vox": "Float64", "matched_centroid_x_vox": "Float64", "matched_nuc_z_min_vox": "Float64",
    "matched_nuc_y_min_vox": "Float64", "matched_nuc_x_min_vox": "Float64", "matched_nuc_z_max_vox": "Float64",
    "matched_nuc_y_max_vox": "Float64", "matched_nuc_x_max_vox": "Float64", "matched_peak_z_vox": "Float64",
    "matched_peak_y_vox": "Float64", "matched_peak_x_vox": "Float64", "matched_peak_value": "Float64",
    "distance_above_collagen_um": "Float64", "matched_kde_mode_um": "Float64", "matched_touch_z_top": "boolean",
    "matched_touch_z_bottom": "boolean", "matched_touch_border": "boolean", "matched_touch_border_faces": "string",
    "matched_in_rect": "boolean", "matched_in_hf": "boolean", "matched_in_valid_ife": "boolean",
    "matched_warped_volume_um3": "Float64", "matched_too_deep": "boolean", "matched_collagen_surface_variant": "string",
    "matched_depth_calculation": "string", "passes_matched_warped_volume": "boolean",
    "passes_matched_native_volume": "boolean", "passes_valid_ife": "boolean", "passes_depth": "boolean",
    "passes_z_top": "boolean", "passes_z_bottom": "boolean", "passes_matched_selection": "boolean",
    **{c: NATIVE_STATS_DTYPES[c] for c in COPIED_NATIVE_COLUMNS},
}
MATCHED_COLUMNS = list(MATCHED_STATS_DTYPES)

# A nucleus of the shared region is kept when all of these hold: the volume of its part inside the region and of the whole nucleus in
# the band, the center in the interfollicular region, above the collagen, and not cut by the top or bottom of the stack
MATCHED_SELECTION_PREDICATES = [
    "passes_matched_warped_volume", "passes_matched_native_volume", "passes_valid_ife",
    "passes_depth", "passes_z_top", "passes_z_bottom",
]


def selected_view(df):
    """The kept nuclei of a matched table."""
    mask = df[SELECTION_COLUMN].astype("boolean").fillna(False)
    return df[mask.to_numpy(dtype=bool)].reset_index(drop=True)


def cast_dtypes(df: pd.DataFrame, dtype_map):
    out = df.copy()
    for col, dt in dtype_map.items():
        out[col] = out[col].astype(dt)
    return out
