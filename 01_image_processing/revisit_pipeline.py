#!/usr/bin/env python3
"""The image pipeline for revisit snapshots (0 h, 12 h, 24 h and so on) and for ablation fields.

Phase 1 runs once per visit (step 2 needs a GPU):
  1  find the fields and assemble their 3-channel stacks (SHG, reporter, H2B)
  2  segment the nuclei in 3D (Cellpose)
  3  find the collagen surface, flatten the stack onto it, measure every nucleus and call its transcription site
Phase 2 runs once per mouse:
  4  load the manually checked hair follicle outlines
  5  register the visits to the first one
  6  crop to the region all visits share
  7  keep the interfollicular nuclei of 50-500 um3 above the collagen, and write the per-cell tables

    python revisit_pipeline.py --root_dir <mouse> --phase 1 --timepoints 0h 12h 24h
    # draw the hair follicles of every field and visit (02_annotation/README.md)
    python revisit_pipeline.py --root_dir <mouse> --phase 2 --timepoints 0h 12h 24h

--steps runs a part of a phase. The outputs go to <mouse>/hpc_analysis/<field>/<visit>/.
"""
import sys
import re
import gc
import argparse
import logging
from pathlib import Path
from typing import List, Tuple, Optional, Dict, Any
from collections import Counter
from collections.abc import Mapping

from datetime import datetime

import numpy as np
import tifffile as tiff
import json as json_mod

import pandas as pd
from scipy.ndimage import binary_dilation, distance_transform_edt, gaussian_filter, median_filter
from scipy.optimize import linear_sum_assignment, minimize
from scipy.spatial.distance import cdist
from scipy.stats import gaussian_kde
from skimage.filters import threshold_otsu
from skimage.measure import ransac, regionprops as ski_regionprops, regionprops_table
from skimage.morphology import disk
from skimage.registration import phase_cross_correlation
from skimage.transform import AffineTransform, EuclideanTransform, SimilarityTransform, warp, warp_polar
from tqdm import tqdm

import cell_stats
from cell_stats import publish, schema
from channel_validation import ChannelValidationError, assert_shg_channel
from collagen_surface import collagen_surface
from region_discovery import discover_region_roi_mapping, has_region_layout      # ablation regions are handled as fields
from lab_names import lab_name
from registration_refinement import (
    MAX_LOCAL_SHIFT_UM,
    TILE_SIZE_UM,
    TILE_SMOOTH_SIGMA_UM,
    build_local_field,
    compose_coordinate_map,
    extract_nucleus_centroids,
    match_nucleus_anchors,
    refine_phase_correlation,
    warp_with_coord_map,
)
from resolved_config import write_resolved_config
from wedgefree import crop_to_shared_rectangle, resolve_crop_tif
from label_voxels import label_voxels
from nuclei import load_model, segment_nuclei, shape_features
from stack import CH_MCP, CH_NUC, CH_SHG, DXY_UM, DZ_UM, N_CHANNELS, atomic_npy_save, flatten_volume

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
plt.rcParams["figure.figsize"] = (10, 6)

# ---------- Parameters ----------
MODEL_DIR = Path("cpsam_epi_nucleus_new")  # the custom Cellpose-SAM model file: pass its path with --model_dir

OVERWRITE = False

# The collagen surface (collagen_surface.py). Its name is part of its files' names.
COLLAGEN_SURFACE = "p3"
FLAT_SUFFIX, SURFACE_SUFFIX, MASKS_FLAT_SUFFIX = "_flat_p3.tif", "_z_p3.npy", "_toseg_nucleus_flattened_masks_p3.tif"

# What the reporter shows (--reporter). Transcription sites are called on MS2/MCP reporters only.
REPORTERS = ("transcription", "protein")
REPORTER = "transcription"
# The mouse's name in the tables (--animal_name, else the name of --root_dir)
ANIMAL = ""

EXIT_PHASE1_INCOMPLETE = 75       # exit code: outputs of phase 1 are missing

# ---------- Transcription sites (step 3) ----------
THR_UM3_LO = 50.0    # nuclear volume (um3)
THR_UM3_HI = 500.0

CH_MEAS = 0

# A site: a voxel whose ratio to the nucleus's median reaches the cutoff and that has enough bright voxels among its neighbors
NHOOD_R_XY = 1
NHOOD_R_Z = 2
MIN_NEIGHBORS_ABOVE_THR = 20

MEDIAN_SIZE = (2, 2, 2)

# The cutoff of a site call: this quantile of the ratios drawn at random inside the nuclei
NULL_Q = 0.99
NULL_MAX_SAMPLES_PER_CELL = 1000
NULL_HARD_MIN = 1
NULL_HARD_MAX = 8

# ---------- Phase 2: hair follicles (step 4) ----------
# Follicles are left out with a margin of 10 um around their outline (37 px at 0.27 um per pixel).
FOLLICLE_DILATION_UM = 10.0
FOLLICLE_DILATION_PX = int(round(FOLLICLE_DILATION_UM / DXY_UM))

# Registrations set manually (--force_transforms_json): {field: {visit: {"rotation_deg": float, "translation_xy": [tx, ty]}}}.
# They replace the automatic one of that visit.
FORCE_TRANSFORMS_OVERRIDE = None


# ---------- Phase 2: Registration (Step 5) ----------
RANSAC_RESIDUAL_THRESHOLD = 10.0
RANSAC_MIN_SAMPLES = 3
# a fixed seed: the same follicles always give the same transform
RANSAC_RNG_SEED = 0
MAX_REFINEMENT_SHIFT_PX = 100.0
MAX_REFINEMENT_ROT_DEG = 10.0
FINAL_MATCH_DIST_PX = 100.0

# ---------- Visits ----------
# The sets of visits. The one with the most folders present in a mouse's folder is taken.
TP_SCHEMES = {
    "revisit": {
        "timepoints": ["0h", "12h", "24h", "168h"],
        "ref_tp": "0h",
    },
    "revisit_48h": {
        "timepoints": ["0h", "12h", "24h", "36h", "48h"],
        "ref_tp": "0h",
    },
    # before induction and days after it. The paper does not show D14. It counts for the region that a field is cropped to (step 6).
    "preinduce": {
        "timepoints": ["preinduce", "D3", "D7", "D14"],
        "ref_tp": "preinduce",
    },
    # days after the last tamoxifen injection. The paper shows the first and the last. The visit between them counts for the crop too.
    "postinduce": {
        "timepoints": [lab_name("D3"), lab_name("D10"), lab_name("D17")],
        "ref_tp": lab_name("D3"),
    },
}
# the reference visit (set by the scheme)
REF_TP = "0h"

# The SHG fibers are widened by this before their overlap is measured: a shift of one pixel would otherwise halve the overlap of
# fibers two pixels wide.
SHG_FIBER_DILATION_PX = 2

# Registration by phase correlation of the SHG images is tried when the follicles match poorly
PC_TRIGGER_FIBER_IOU = 0.40       # the fibers overlap less than this
PC_TRIGGER_FOLL_FRACTION = 0.5    # or fewer than this share of the follicles match
# A result with a large rotation or shift must overlap the fibers better by this margin
PC_MAX_ROT_DEG = 10.0
PC_MAX_CENTER_DISP_PX = 150.0
PC_SUSPECT_FIBER_MARGIN = 0.05

# ---------- The nuclei kept (step 7) ----------
FILTER_THR_UM3_LO = 50.0          # nuclear volume (um3)
FILTER_THR_UM3_HI = 500.0

def _fiji_lut(color):
    """The ImageJ color table of a channel."""
    r = np.arange(256, dtype=np.uint8); z = np.zeros(256, dtype=np.uint8)
    return {"blue": np.stack([z, z, r]), "green": np.stack([z, r, z]),
            "magenta": np.stack([r, z, r])}[color]


def atomic_tiff_write(path: Path, data: np.ndarray, **kwargs):
    """Write a TIFF under a temporary name first, so that a stopped run leaves no half file.

    A stack with three channels is saved as an ImageJ composite: SHG blue, reporter green, H2B magenta. The pixels do not change.
    """
    if (kwargs.get("imagej") and getattr(data, "ndim", 0) == 4 and data.shape[1] == 3
            and getattr(data, "nbytes", 0) < 3_900_000_000):
        meta = dict(kwargs.get("metadata") or {})
        if str(meta.get("axes", "")).upper() == "ZCYX" and "LUTs" not in meta:
            meta.setdefault("mode", "composite")
            meta["LUTs"] = [_fiji_lut("blue"), _fiji_lut("green"), _fiji_lut("magenta")]
            meta.setdefault("Labels", ["SHG (blue)", "reporter (green)", "H2B (magenta)"] * data.shape[0])
            rngs = []
            for c in range(3):
                lo, hi = np.percentile(data[:, c], [2, 99.7]); rngs += [float(lo), float(hi)]
            meta.setdefault("Ranges", tuple(rngs))
            kwargs["metadata"] = meta
            kwargs["bigtiff"] = False
    tmp = path.with_suffix(path.suffix + ".tmp")
    tiff.imwrite(str(tmp), data, **kwargs)
    tmp.rename(path)


# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

def reorder_to_ZCYX(arr, axes):
    if axes is None:
        if arr.ndim != 4:
            raise ValueError(f"Expected 4D (Z,C,Y,X), got {arr.shape}.")
        return arr
    axes = axes.upper()
    if arr.ndim != len(axes):
        raise ValueError(f"Axes tag '{axes}' length != data ndim {arr.ndim}")
    required = "ZCYX"
    missing = [a for a in required if a not in axes]
    if missing:
        raise ValueError(f"Axes tag '{axes}' missing required axes {missing}")
    perm = [axes.index(a) for a in required]
    return np.moveaxis(arr, perm, range(4))


# Where the SHG signal has a hole (debris, a follicle), the surface can jump far too high. Such columns are filled from their
# surroundings before flattening.
SURFACE_SPIKE_MARGIN = 22.0
SURFACE_SPIKE_FILL_CLOSE = 161


def interpolate_surface_spikes(z_surface, margin=SURFACE_SPIKE_MARGIN,
                               grow_margin=8.0, mask_close=101, dilate=3,
                               fill_close=SURFACE_SPIKE_FILL_CLOSE,
                               smooth_sigma=8.0, max_repair_frac=0.5):
    """Fill the columns where the collagen surface jumped too high over a hole in the SHG signal (debris or a follicle).

    Such a column lies more than `margin` slices above the closed (grey closing, `mask_close` px) surface around it. The patch is
    grown to all connected columns more than `grow_margin` slices above, widened by `dilate`, and filled to the depth of its
    surroundings: the deeper of the closed surface (`fill_close` px) and the nearest column outside. The patch is smoothed at the edge.
    Nothing is done when the patches would cover more than `max_repair_frac` of the field.
    Returns (surface, number of columns filled)."""
    from scipy.ndimage import (binary_dilation, grey_closing, label,
                               distance_transform_edt, gaussian_filter)
    z = np.asarray(z_surface, dtype=float)
    base = grey_closing(z, size=int(mask_close))
    core = z < (base - float(margin))
    if not core.any():
        return z_surface, 0
    shallow = z < (base - float(grow_margin))
    lab, _ = label(shallow)
    keep = set(np.unique(lab[core])) - {0}
    mask = np.isin(lab, list(keep))
    if int(dilate) > 0:
        mask = binary_dilation(mask, iterations=int(dilate))
    if not mask.any() or mask.mean() > max_repair_frac:
        return z_surface, 0
    env = grey_closing(z, size=int(fill_close))
    ind = distance_transform_edt(mask, return_distances=False, return_indices=True)
    nn = z[tuple(ind)]
    comp = z.copy()
    comp[mask] = np.maximum(env, nn)[mask]
    fill = gaussian_filter(comp, float(smooth_sigma))
    out = z.copy()
    out[mask] = fill[mask]
    return out.astype(z_surface.dtype, copy=False), int(mask.sum())


# =============================================================================
# STEP 1 — FINDING THE FIELDS AND THEIR STACKS
# =============================================================================

def _normalize_tp(name: str) -> str:
    """A visit's name without hyphens, underscores and spaces."""
    return re.sub(r"[-_\s]", "", name).lower()


def resolve_timepoint_dir(root_dir: Path, requested_tp: str) -> Optional[Path]:
    """The folder of a visit: the exact name, else another case, else the name with a suffix, else the name without separators."""
    # the visits can lie in a folder raw/
    if not (root_dir / requested_tp).is_dir() and (root_dir / "raw").is_dir():
        _raw_hit = resolve_timepoint_dir(root_dir / "raw", requested_tp)
        if _raw_hit is not None:
            return _raw_hit

    exact = root_dir / requested_tp
    if exact.is_dir():
        return exact

    for d in root_dir.iterdir():
        if (d.is_dir() and d.name.lower() == requested_tp.lower()
                and not d.name.endswith("_DISCARDED")):
            logger.info(
                f"Using timepoint folder '{d.name}' for requested label '{requested_tp}'"
            )
            return d

    tp_re = re.compile(
        rf"^{re.escape(requested_tp)}(?:[\s_-].+)?$",
        re.IGNORECASE,
    )
    # a visit left out manually has a folder named <visit>_DISCARDED
    candidates = sorted(
        d for d in root_dir.iterdir()
        if d.is_dir() and tp_re.match(d.name)
        and not d.name.endswith("_DISCARDED")
    )
    if len(candidates) == 1:
        logger.info(
            f"Using timepoint folder '{candidates[0].name}' for requested label '{requested_tp}'"
        )
        return candidates[0]
    if len(candidates) > 1:
        chosen = sorted(candidates, key=lambda p: (len(p.name), p.name.lower()))[0]
        logger.warning(
            f"Multiple folders match timepoint '{requested_tp}' in {root_dir}; "
            f"using '{chosen.name}'"
        )
        return chosen

    norm_req = _normalize_tp(requested_tp)
    for d in root_dir.iterdir():
        if (d.is_dir() and _normalize_tp(d.name) == norm_req
                and not d.name.endswith("_DISCARDED")):
            logger.info(
                f"Using timepoint folder '{d.name}' for requested label '{requested_tp}' (normalized match)"
            )
            return d

    return None


def detect_timepoint_scheme(root_dir: Path) -> Tuple[str, List[str], str]:
    """The set of visits with the most folders present: (its name, the visits present, the reference visit)."""
    scores: Dict[str, int] = {}
    for scheme_name, scheme in TP_SCHEMES.items():
        n_found = sum(
            1 for tp in scheme["timepoints"]
            if resolve_timepoint_dir(root_dir, tp) is not None
        )
        scores[scheme_name] = n_found

    best = max(scores, key=lambda k: scores[k])

    if scores[best] == 0:
        logger.warning(
            f"No timepoint folders matched any scheme in {root_dir}; "
            f"using all CLI timepoints as fallback"
        )
        return "unknown", None, "0h"

    scheme = TP_SCHEMES[best]
    present_tps = [tp for tp in scheme["timepoints"]
                   if resolve_timepoint_dir(root_dir, tp) is not None]
    logger.info(
        f"Detected timepoint scheme '{best}' for {root_dir.name} "
        f"({scores[best]}/{len(scheme['timepoints'])} folders found)"
    )
    return best, present_tps, scheme["ref_tp"]


def assert_requested_timepoints_detected(
    root_dir: Path,
    requested: List[str],
    detected_tps: Optional[List[str]],
) -> None:
    """Stop when a requested visit has a folder but is not in the detected set, so that no visit is dropped unseen."""
    if detected_tps is None:
        return
    dropped = [
        tp for tp in requested
        if resolve_timepoint_dir(root_dir, tp) is not None
        and tp not in detected_tps
    ]
    if dropped:
        raise ValueError(
            f"Requested timepoint(s) {dropped} exist as folders under {root_dir} "
            f"but are not covered by the detected timepoint scheme "
            f"(detected: {detected_tps}). Add a set of visits with them to TP_SCHEMES."
        )


def index_acquisition_sources(tp_dir: Path) -> Dict[Tuple[str, str], Dict[str, Any]]:
    """The acquisitions of a visit's folder by date and time: a subfolder or one .tif each."""
    folder_re = re.compile(r"(?P<date>\d{6})_(?P<hms>\d{2}-\d{2}-\d{2})$")
    tif_re = re.compile(
        r"(?P<date>\d{6})_(?P<hms>\d{2}-\d{2}-\d{2})(?:\.ome)?\.tiff?$",
        re.IGNORECASE,
    )
    indexed: Dict[Tuple[str, str], Dict[str, Any]] = {}

    for entry in sorted(tp_dir.iterdir()):
        if entry.is_dir():
            m = folder_re.match(entry.name)
            if not m:
                continue
            date_prefix = m.group("date")
            ts_hms = m.group("hms")
            key = (date_prefix, ts_hms)
            if key not in indexed:
                indexed[key] = {
                    "date_prefix": date_prefix,
                    "timestamp": ts_hms,
                    "folder": None,
                    "consolidated": None,
                }
            indexed[key]["folder"] = entry
        elif entry.is_file():
            m = tif_re.match(entry.name)
            if not m:
                continue
            date_prefix = m.group("date")
            ts_hms = m.group("hms")
            key = (date_prefix, ts_hms)
            if key not in indexed:
                indexed[key] = {
                    "date_prefix": date_prefix,
                    "timestamp": ts_hms,
                    "folder": None,
                    "consolidated": None,
                }
            indexed[key]["consolidated"] = entry

    return indexed


def infer_capture_timestamp(raw_capture_digits: str, valid_compact_times: set) -> Optional[str]:
    """The time (HHMMSS) in a screen capture's name (also when typed with an extra digit)."""
    digits = "".join(ch for ch in raw_capture_digits if ch.isdigit())
    if len(digits) == 6 and digits in valid_compact_times:
        return digits

    # one digit too many
    if len(digits) == 7:
        deletion_matches = sorted(
            {
                digits[:i] + digits[i + 1:]
                for i in range(len(digits))
                if (digits[:i] + digits[i + 1:]) in valid_compact_times
            }
        )
        if len(deletion_matches) == 1:
            return deletion_matches[0]
        if len(deletion_matches) > 1:
            return deletion_matches[0]

    # any six digits in a row
    if len(digits) >= 6:
        window_matches = sorted(
            {
                digits[i:i + 6]
                for i in range(len(digits) - 5)
                if digits[i:i + 6] in valid_compact_times
            }
        )
        if len(window_matches) == 1:
            return window_matches[0]
        if len(window_matches) > 1:
            return window_matches[0]

    return None


def _recover_roi_mapping_from_hpc_analysis(
    root_dir: Path, tp: str, roi_map: dict
) -> int:
    """The fields of a visit from the assembled stacks (hpc_analysis/ROI*/<visit>/*_toanalyze.tif) when the raw files are gone.
    Adds them to roi_map and returns how many."""
    hpc_root = root_dir / "hpc_analysis"
    if not hpc_root.is_dir():
        return 0

    fname_re = re.compile(
        r"^(?P<date>\d{6})_(?P<hms>\d{2}-\d{2}-\d{2})_"
        + re.escape(tp)
        + r"_toanalyze\.tif$"
    )
    added = 0
    for roi_dir in sorted(hpc_root.iterdir()):
        if not (roi_dir.is_dir() and re.match(r"^ROI\d+$", roi_dir.name)):
            continue
        tp_subdir = roi_dir / tp
        if not tp_subdir.is_dir():
            continue
        match = next(
            (m for m in (fname_re.match(p.name) for p in sorted(tp_subdir.iterdir())) if m),
            None,
        )
        if match is None:
            continue
        roi_key = roi_dir.name
        if roi_key in roi_map and tp in roi_map[roi_key]:
            continue
        roi_map.setdefault(roi_key, {})[tp] = {
            "timestamp": match.group("hms"),
            "date_prefix": match.group("date"),
            "tp_dir": tp_subdir,
            "folder": None,
            "consolidated": None,
            "assignment": "recovered_from_hpc_analysis",
        }
        added += 1
    return added


def discover_roi_mapping(root_dir: Path, timepoints: list) -> dict:
    """The fields of a mouse: {field: {visit: its acquisition}}.

    A field's number is written in the name of the microscope's screen capture ("Capture <time> ROI<number>"), which names the
    acquisition by its time. Acquisitions without a capture take the free numbers in the order of their times. When the raw files
    are gone the fields are read from the outputs of phase 1.
    """
    capture_re = re.compile(
        r"Capture\s+(\d+)\s+(?:better\s+image\s+)?ROI(\d+)",
        re.IGNORECASE,
    )
    # a capture without a field number
    partial_capture_re = re.compile(
        r"Capture\s+(\d+)",
        re.IGNORECASE,
    )
    roi_map: dict = {}

    for tp in timepoints:
        tp_dir = resolve_timepoint_dir(root_dir, tp)
        if tp_dir is None:
            n = _recover_roi_mapping_from_hpc_analysis(root_dir, tp, roi_map)
            if n:
                logger.info(
                    f"[RECOVERY] {tp}: top-level folder missing — recovered "
                    f"{n} ROI(s) from hpc_analysis/"
                )
            continue

        source_index = index_acquisition_sources(tp_dir)
        if not source_index:
            n = _recover_roi_mapping_from_hpc_analysis(root_dir, tp, roi_map)
            if n:
                logger.info(
                    f"[RECOVERY] {tp}: no timestamped TIFs in {tp_dir.name}/ — "
                    f"recovered {n} ROI(s) from hpc_analysis/"
                )
            else:
                logger.warning(f"No timestamped folders/files found in {tp_dir}")
            continue

        by_hms: Dict[str, List[Dict[str, Any]]] = {}
        for src in source_index.values():
            by_hms.setdefault(src["timestamp"], []).append(src)
        for ts_hms, srcs in by_hms.items():
            by_hms[ts_hms] = sorted(
                srcs,
                key=lambda s: (s["date_prefix"], 0 if s["folder"] is not None else 1),
            )

        valid_compact = {ts_hms.replace("-", "") for ts_hms in by_hms}

        pngs = sorted(tp_dir.glob("*.PNG")) + sorted(tp_dir.glob("*.png"))
        captures: dict = {}
        claimed_hms: set = set()

        for png in pngs:
            m_full = capture_re.search(png.stem)
            if m_full:
                raw_ts = m_full.group(1)
                roi_num = int(m_full.group(2))
                roi_key = f"ROI{roi_num}"
                is_preferred = ("2nd" in png.stem.lower()) or ("better" in png.stem.lower())
                if roi_key not in captures or is_preferred:
                    captures[roi_key] = {"raw_ts": raw_ts, "png_name": png.name}
                continue

            m_partial = partial_capture_re.search(png.stem)
            if m_partial:
                logger.warning(
                    f"PNG has 'Capture' but no ROI label: {png.name} in {tp_dir.name}",
                )

        for roi_key, capture_info in captures.items():
            ts_compact = infer_capture_timestamp(capture_info["raw_ts"], valid_compact)
            if ts_compact is None:
                logger.warning(
                    f"Could not map capture timestamp '{capture_info['raw_ts']}' from "
                    f"{capture_info['png_name']} in {tp_dir}",
                )
                continue

            ts_hms = f"{ts_compact[0:2]}-{ts_compact[2:4]}-{ts_compact[4:6]}"
            matches = by_hms.get(ts_hms)
            if not matches:
                logger.warning(
                    f"No acquisition matching {ts_hms} in {tp_dir}",
                )
                continue

            src = matches[0]
            claimed_hms.add(ts_hms)
            if roi_key not in roi_map:
                roi_map[roi_key] = {}
            roi_map[roi_key][tp] = {
                "timestamp": src["timestamp"],
                "date_prefix": src["date_prefix"],
                "tp_dir": tp_dir,
                "folder": src["folder"],
                "consolidated": src["consolidated"],
                "assignment": "capture",
            }

        # Acquisitions without a capture: first the fields that lack this visit, then new numbers
        unclaimed_hms = sorted(set(by_hms.keys()) - claimed_hms)
        if unclaimed_hms:
            existing_gaps = sorted(
                (k for k in roi_map if tp not in roi_map[k]),
                key=lambda k: int(re.search(r"\d+", k).group()),
            )

            taken_nums: set = set()
            for k in roi_map:
                m_num = re.match(r"ROI(\d+)$", k)
                if m_num:
                    taken_nums.add(int(m_num.group(1)))

            fallback_targets = list(existing_gaps)
            next_num = 1
            while len(fallback_targets) < len(unclaimed_hms):
                while next_num in taken_nums:
                    next_num += 1
                fallback_targets.append(f"ROI{next_num}")
                taken_nums.add(next_num)
                next_num += 1

            existing_gaps_set = set(existing_gaps)
            for ts_hms, fallback_key in zip(unclaimed_hms, fallback_targets):
                src = by_hms[ts_hms][0]

                if fallback_key not in roi_map:
                    roi_map[fallback_key] = {}
                roi_map[fallback_key][tp] = {
                    "timestamp": src["timestamp"],
                    "date_prefix": src["date_prefix"],
                    "tp_dir": tp_dir,
                    "folder": src["folder"],
                    "consolidated": src["consolidated"],
                    "assignment": "fallback_hhmmss",
                }

                src_desc = (
                    src["consolidated"].name if src.get("consolidated") else
                    src["folder"].name if src.get("folder") else "UNKNOWN"
                )
                tag = "gap-fill" if fallback_key in existing_gaps_set else "new"
                logger.info(
                    f"[FALLBACK {tag}] {tp}: {src['date_prefix']}_{src['timestamp']} "
                    f"-> {fallback_key}  (source={src_desc})",
                )

    for roi_key in sorted(roi_map):
        tps = list(roi_map[roi_key].keys())
        logger.info(f"{roi_key}: {len(tps)} timepoints — {tps}")
        for tp, info in roi_map[roi_key].items():
            if info.get("consolidated") is not None:
                src_desc = info["consolidated"].name
            elif info.get("folder") is not None:
                src_desc = info["folder"].name
            else:
                src_desc = "UNKNOWN"
            tag = info.get("assignment", "capture")
            logger.info(
                f"  {tp}: {info['date_prefix']}_{info['timestamp']}  "
                f"source={src_desc}  [{tag}]"
            )

    return roi_map


def filter_complete_rois(roi_mapping: dict, timepoints: list) -> tuple:
    """The fields that have every visit, and the dropped ones with their missing visits."""
    tp_set = set(timepoints)
    complete = {}
    dropped = {}
    for roi_key in sorted(roi_mapping):
        present = set(roi_mapping[roi_key].keys()) & tp_set
        if present >= tp_set:
            complete[roi_key] = roi_mapping[roi_key]
        else:
            missing = sorted(tp_set - present)
            dropped[roi_key] = missing
            logger.warning(
                f"[DROP] {roi_key}: missing timepoints {missing} "
                f"(has {sorted(present)})"
            )

    if dropped:
        logger.info(
            f"ROI completeness filter: kept {len(complete)}, "
            f"dropped {len(dropped)} ({list(dropped.keys())})"
        )
    else:
        logger.info(f"ROI completeness filter: all {len(complete)} ROIs have full timepoint coverage")

    return complete, dropped


def collect_work_items(timepoints: list, roi_mapping: dict) -> List[Tuple[str, str, dict]]:
    """(field, visit, acquisition) of every stack in order."""
    items: List[Tuple[str, str, dict]] = []
    for roi_key in sorted(roi_mapping):
        for tp in timepoints:
            if tp in roi_mapping[roi_key]:
                items.append((roi_key, tp, roi_mapping[roi_key][tp]))
    return items


def assemble_volume_consolidated(tif_path: Path, n_channels: int = 3) -> np.ndarray:
    """A stack from one .tif: (Z, C, Y, X)."""
    arr = tiff.imread(str(tif_path))
    if arr.ndim == 2:
        raise ValueError(f"Got 2D image: {arr.shape}")
    if arr.ndim == 4:
        with tiff.TiffFile(str(tif_path)) as tf:
            axes = tf.series[0].axes if tf.series else None
        return reorder_to_ZCYX(arr, axes)
    total_planes = arr.shape[0]
    if total_planes % n_channels != 0:
        raise ValueError(
            f"Total planes {total_planes} not divisible by {n_channels}"
        )
    Z = total_planes // n_channels
    vol = arr.reshape(Z, n_channels, *arr.shape[1:])
    return vol


def assemble_volume_ome(folder: Path, n_channels: int = 3) -> np.ndarray:
    """A stack (Z, C, Y, X) from a folder of .ome.tif files. The channels are put in the order SHG, reporter, H2B."""
    OME_TO_BIO = [2, 0, 1]

    first_file = sorted(folder.glob("*_C00_xyz-Table Z0000.ome.tif"))
    if first_file:
        first_arr = tiff.imread(str(first_file[0]))
        if first_arr.ndim == 4:
            with tiff.TiffFile(str(first_file[0])) as tf:
                axes = tf.series[0].axes if tf.series else None
            vol = reorder_to_ZCYX(first_arr, axes) if axes else first_arr
            vol = vol[:, OME_TO_BIO, :, :]
            logger.info(
                f"  Z0000 full volume {first_arr.shape} -> remapped to "
                f"[SHG, MCP, Nuc] -> {vol.shape}"
            )
            return vol

    channel_stacks = []
    for ch in range(n_channels):
        pattern = f"*_C{ch:02d}_xyz-Table Z*.ome.tif"
        files = sorted(folder.glob(pattern))
        if not files:
            raise FileNotFoundError(
                f"No files for channel C{ch:02d} in {folder} (pattern={pattern})"
            )
        slices = []
        for f in files:
            arr = tiff.imread(str(f))
            if arr.ndim == 2:
                slices.append(arr)
            else:
                logger.info(f"  Skipping multi-page {f.name} shape={arr.shape}")
        if not slices:
            raise ValueError(f"No 2D slices found for C{ch:02d} in {folder}")
        channel_stacks.append(np.stack(slices, axis=0))
        logger.info(
            f"  C{ch:02d}: {len(slices)} slices -> {channel_stacks[-1].shape}"
        )
    vol = np.stack(channel_stacks, axis=1)
    vol = vol[:, OME_TO_BIO, :, :]
    logger.info(f"  Remapped channels [C00,C01,C02] -> [SHG, MCP, Nuc]")
    return vol


def run_step1_assembly(
    root_dir: Path,
    output_dir: Path,
    timepoints: list,
    roi_mapping: dict,
    work_items: Optional[List[Tuple[str, str, dict]]] = None,
):
    """Step 1: the 3-channel stack of every field and visit."""
    logger.info("=" * 60)
    logger.info("STEP 1 — ROI Discovery and Stack Assembly")
    logger.info("=" * 60)

    ij_meta = {"spacing": DZ_UM, "unit": "um", "axes": "ZCYX"}
    resolution = (1.0 / DXY_UM, 1.0 / DXY_UM)

    items = work_items if work_items is not None else collect_work_items(timepoints, roi_mapping)
    for roi_key, tp, info in items:
        out_dir = output_dir / roi_key / tp
        out_dir.mkdir(parents=True, exist_ok=True)
        stem = f"{info['date_prefix']}_{info['timestamp']}_{tp}"
        out_path = out_dir / f"{stem}_toanalyze.tif"

        if out_path.exists() and not OVERWRITE:
            logger.info(f"[SKIP] {out_path.name}")
            continue

        consolidated = info.get("consolidated")
        if consolidated is None:
            for ext in (".tif", ".tiff", ".TIF", ".TIFF"):
                candidate = info["tp_dir"] / f"{info['date_prefix']}_{info['timestamp']}{ext}"
                if candidate.exists():
                    consolidated = candidate
                    break

        if consolidated is not None and consolidated.exists():
            logger.info(f"[LOAD consolidated] {consolidated.name}")
            vol = assemble_volume_consolidated(consolidated, N_CHANNELS)
        elif info.get("folder") is not None and info["folder"].is_dir():
            logger.info(f"[ASSEMBLE ome.tif] {info['folder'].name}")
            vol = assemble_volume_ome(info["folder"], N_CHANNELS)
        else:
            raise FileNotFoundError(
                f"No input source found for {roi_key} {tp} "
                f"({info['date_prefix']}_{info['timestamp']}) in {info['tp_dir']}"
            )

        logger.info(f"  Volume: {vol.shape} dtype={vol.dtype}")
        atomic_tiff_write(
            out_path, vol, imagej=True, bigtiff=True,
            resolution=resolution, metadata=ij_meta,
        )
        logger.info(f"[SAVE] {out_path.name}")

        # QC picture: maximum projection
        fig, axes_qc = plt.subplots(1, 3, figsize=(15, 5))
        ch_names = ["SHG", "MCP", "Nucleus"]
        for c in range(min(3, vol.shape[1])):
            mip = vol[:, c].max(axis=0)
            axes_qc[c].imshow(mip, cmap="gray")
            axes_qc[c].set_title(f"{ch_names[c]} MIP")
            axes_qc[c].axis("off")
        fig.suptitle(f"{roi_key} / {tp} — {stem}", fontsize=11)
        plt.tight_layout()
        fig.savefig(str(out_dir / f"{stem}_assembly_qc.png"), dpi=150, bbox_inches="tight")
        plt.close(fig)

    logger.info("=== Step 1 complete ===")


# =============================================================================
# STEP 2 — 3D SEGMENTATION
# =============================================================================

def extract_channels(arr: np.ndarray):
    """(reporter and H2B, H2B alone) of a stack."""
    if arr.ndim == 5:
        arr = arr[0]
    if arr.ndim != 4:
        raise ValueError(f"Unsupported shape {arr.shape}")
    Z, C, Y, X = arr.shape
    if C < 3:
        raise ValueError(f"Need >= 3 channels, got {C}")
    seg = arr[:, [1, 2], :, :]
    nuc = arr[:, 2, :, :]
    return seg, nuc


def run_step2_segmentation(
    output_dir: Path,
    timepoints: list,
    roi_mapping: dict,
    model_dir: Path,
    work_items: Optional[List[Tuple[str, str, dict]]] = None,
    on_flat: bool = False,
):
    """Step 2: 3D nucleus segmentation (Cellpose).

    on_flat=False: the H2B channel of the raw stack. These masks give step 3 the floor of the epidermis (collagen_surface).
    on_flat=True: the H2B channel of the flattened stack. These masks are the ones measured.
    """

    logger.info("=" * 60)
    logger.info("STEP 2 — Cellpose 3D segmentation" + (" (flattened stack)" if on_flat else " (raw stack)"))
    logger.info("=" * 60)

    model = load_model(model_dir)
    logger.info(f"Cellpose GPU: {model.gpu}")

    items = work_items if work_items is not None else collect_work_items(timepoints, roi_mapping)
    for roi_key, tp, info in items:
        out_dir = output_dir / roi_key / tp
        stem = f"{info['date_prefix']}_{info['timestamp']}_{tp}"

        # ----- the flattened stack -----
        if on_flat:
            out_flat = out_dir / f"{stem}{FLAT_SUFFIX}"
            out_masks_flat = out_dir / f"{stem}{MASKS_FLAT_SUFFIX}"
            if not out_flat.exists():
                logger.warning(
                    f"[MISSING] {out_flat.name} — Step 3 must flatten before "
                    f"segment-on-flat; skipping {roi_key}/{tp}"
                )
                continue
            if out_masks_flat.exists() and not OVERWRITE:
                logger.info(f"[SEG-ON-FLAT SKIP] {out_masks_flat.name}")
                logger.info(f"[DONE] {roi_key}/{tp} -> {out_masks_flat.name}")
                continue
            # The H2B channel (Ch2) of the flattened stack
            with tiff.TiffFile(str(out_flat)) as tf:
                flat = tf.asarray()
                axes = tf.series[0].axes if tf.series else None
            if flat.ndim == 4 and axes:
                flat = reorder_to_ZCYX(flat, axes)
            if flat.ndim == 3:
                Zc = flat.shape[0] // N_CHANNELS
                flat = flat.reshape(Zc, N_CHANNELS, *flat.shape[1:])
            nuc_flat = np.ascontiguousarray(flat[:, CH_NUC])
            logger.info(f"[SEG-ON-FLAT] {out_flat.name} Ch{CH_NUC} nucleus shape={nuc_flat.shape}")
            masks = segment_nuclei(model, nuc_flat)
            atomic_tiff_write(out_masks_flat, masks, compression="zlib")
            n_obj = len(np.unique(masks)) - 1
            logger.info(f"[SEG-ON-FLAT] saved {out_masks_flat.name}  ({n_obj} objects)")
            logger.info(f"[DONE] {roi_key}/{tp} -> {out_masks_flat.name}")
            continue

        # ----- the raw stack: extract the channels, segment H2B -----
        toanalyze = out_dir / f"{stem}_toanalyze.tif"
        if not toanalyze.exists():
            logger.warning(f"[MISSING] {toanalyze}")
            continue

        out_seg = out_dir / f"{stem}_toanalyze_toseg.tif"
        out_nuc = out_dir / f"{stem}_toanalyze_toseg_nucleus.tif"

        if not (out_seg.exists() and out_nuc.exists()) or OVERWRITE:
            arr = tiff.imread(str(toanalyze))
            if arr.ndim == 3:
                Z = arr.shape[0] // N_CHANNELS
                arr = arr.reshape(Z, N_CHANNELS, *arr.shape[1:])
            with tiff.TiffFile(str(toanalyze)) as tf:
                axes = tf.series[0].axes if tf.series else None
            if arr.ndim == 4 and axes:
                arr = reorder_to_ZCYX(arr, axes)
            # Ch0 must be SHG and Ch2 H2B: a stack in another order is left out
            try:
                assert_shg_channel(arr, label=f"{roi_key}/{tp}")
            except ChannelValidationError as e:
                logger.error(f"[SKIP] {roi_key}/{tp}: channel guard failed: {e}")
                continue
            seg, nuc = extract_channels(arr)
            atomic_tiff_write(out_seg, seg.astype(arr.dtype, copy=False), compression="zlib")
            atomic_tiff_write(out_nuc, nuc.astype(arr.dtype, copy=False), compression="zlib")
            logger.info(f"[CHAN] {roi_key}/{tp}: seg={seg.shape}, nuc={nuc.shape}")
        else:
            logger.info(f"[CHAN SKIP] {roi_key}/{tp}")

        mask_path = out_nuc.with_name(out_nuc.stem + "_masks.tif")
        if mask_path.exists() and not OVERWRITE:
            logger.info(f"[SEG SKIP] {mask_path.name}")
        else:
            stack = tiff.imread(str(out_nuc))
            logger.info(f"[SEG] {out_nuc.name}  shape={stack.shape}")
            masks = segment_nuclei(model, stack)
            atomic_tiff_write(mask_path, masks, compression="zlib")
            n_obj = len(np.unique(masks)) - 1
            logger.info(f"[SEG] saved {mask_path.name}  ({n_obj} objects)")

        logger.info(f"[DONE] {roi_key}/{tp} -> {mask_path.name}")

    logger.info("=== Step 2 complete ===")


# =============================================================================
# STEP 3 — MEASUREMENTS AND TRANSCRIPTION SITES
# =============================================================================

def estimate_ratio_threshold_null_sampling(
    vol_filt: np.ndarray,
    label_vox: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]],
    q: float = NULL_Q,
    max_samples_per_cell: int = NULL_MAX_SAMPLES_PER_CELL,
    hard_min: float = NULL_HARD_MIN,
    hard_max: float = NULL_HARD_MAX,
    rng_seed: int = 0,
) -> Tuple[float, np.ndarray]:
    """The cutoff of the site call: voxels are drawn at random inside every nucleus, and the cutoff is the quantile q of their
    ratios to the nucleus's median. Returns (cutoff, the ratios)."""
    rng = np.random.default_rng(rng_seed)
    null_ratios = []

    for zz, yy, xx in label_vox.values():
        if zz.size == 0:
            continue
        vals = vol_filt[zz, yy, xx].astype(float, copy=False)
        med = np.median(vals) if vals.size else 0.0
        if med <= 0:
            continue
        n = min(max_samples_per_cell, vals.size)
        idx = rng.choice(vals.size, size=n, replace=(vals.size < n))
        r = vals[idx] / med
        r = r[np.isfinite(r) & (r >= 0)]
        if r.size:
            null_ratios.append(r)

    if len(null_ratios) == 0:
        return np.nan, np.array([])

    null_ratios = np.concatenate(null_ratios, axis=0)
    thr = float(np.quantile(null_ratios, q))
    thr = float(np.clip(thr, hard_min, hard_max))
    return thr, null_ratios


def run_active_site_analysis(
    raw_tif: Path,
    mask_tif: Path,
    out_dir: Path,
    xy_um: float = DXY_UM,
    z_um: float = DZ_UM,
    ch_meas: int = CH_MEAS,
    thr_um3_lo: float = THR_UM3_LO,
    thr_um3_hi: float = THR_UM3_HI,
    nhood_r_xy: int = NHOOD_R_XY,
    nhood_r_z: int = NHOOD_R_Z,
    min_neighbors_above_thr: int = MIN_NEIGHBORS_ABOVE_THR,
    median_size: Tuple[int, int, int] = MEDIAN_SIZE,
    null_q: float = NULL_Q,
    roi_key: str = None,
    tp: str = None,
    animal_root: Path = None,
    reporter: str = "transcription",
) -> Dict[str, Any]:
    """Measure every segmented nucleus and call its transcription site.

    The site call runs on transcription (MS2/MCP) reporters only. With another reporter there is no site to call: the nuclei are
    measured, the call columns stay empty (NA) and the status is `activity_not_applicable`. Writes
    `{raw_tif.stem}_step4_status.json` (status, number of nuclei, reporter).
    """
    if reporter not in REPORTERS:
        raise ValueError(f"reporter {reporter!r} is not one of {REPORTERS}")
    activity_applicable = reporter == "transcription"
    logger.info(f"[REPORTER] {reporter}: site calls {'on' if activity_applicable else 'off'}")

    result = {
        "status": "unknown",
        "kept_cells": 0,
        "cells_with_active": 0,
        "percent_positive": 0.0,
        "reporter": reporter,
        "activity_applicable": activity_applicable,
    }

    sentinel_path = out_dir / f"{raw_tif.stem}_step4_status.json"
    def _write_step4_sentinel(
        status: str,
        n_cells_input: int,
    ) -> None:
        payload = {
            "status": status,
            "timestamp": datetime.now().isoformat(),
            "n_cells_input": int(n_cells_input),
            "collagen_surface": COLLAGEN_SURFACE,
            "activity_applicable": bool(activity_applicable),
            "reporter": reporter,
        }
        tmp = sentinel_path.with_suffix(sentinel_path.suffix + ".tmp")
        with open(str(tmp), "w") as f:
            json_mod.dump(payload, f, indent=2)
        tmp.rename(sentinel_path)

    raw = tiff.imread(str(raw_tif))
    mask = tiff.imread(str(mask_tif)).astype(np.int32, copy=False)

    if raw.ndim == 5:
        frame = raw[0].astype(np.float32, copy=False)
    elif raw.ndim == 4:
        frame = raw.astype(np.float32, copy=False)
    else:
        raise ValueError(f"Unsupported raw shape: {raw.shape}")

    Z, C, Y, X = frame.shape
    assert ch_meas < C and mask.shape == (Z, Y, X), (
        f"Shape mismatch: frame={frame.shape}, mask={mask.shape}"
    )
    logger.info(f"[ANALYSIS] frame={frame.shape}  mask={mask.shape}")

    props = pd.DataFrame(regionprops_table(mask, properties=("label", "area", "centroid")))
    vox2um3 = xy_um * xy_um * z_um
    props["volume_um3"] = props["area"] * vox2um3

    z_top_set = set(np.unique(mask[0, :, :])) - {0}
    y_min_set = set(np.unique(mask[:, 0, :])) - {0}
    y_max_set = set(np.unique(mask[:, -1, :])) - {0}
    x_min_set = set(np.unique(mask[:, :, 0])) - {0}
    x_max_set = set(np.unique(mask[:, :, -1])) - {0}

    Zm = mask.shape[0]
    bottom_slices = []
    if Zm >= 1:
        bottom_slices.append(set(np.unique(mask[-1, :, :])) - {0})
    if Zm >= 2:
        bottom_slices.append(set(np.unique(mask[-2, :, :])) - {0})

    cnt = Counter()
    for s in bottom_slices:
        cnt.update(s)
    z_bottom_multi_set = {lab for lab, c in cnt.items() if c >= 2}

    props["touch_z_top"] = props["label"].isin(z_top_set)
    props["touch_z_bottom"] = props["label"].isin(z_bottom_multi_set)
    props["touch_y_min"] = props["label"].isin(y_min_set)
    props["touch_y_max"] = props["label"].isin(y_max_set)
    props["touch_x_min"] = props["label"].isin(x_min_set)
    props["touch_x_max"] = props["label"].isin(x_max_set)

    props["touch_border"] = (
        props[
            [
                "touch_z_top",
                "touch_z_bottom",
                "touch_y_min",
                "touch_y_max",
                "touch_x_min",
                "touch_x_max",
            ]
        ].any(axis=1)
    )

    face_cols = [
        ("z_top", "touch_z_top"),
        ("z_bottom", "touch_z_bottom"),
        ("y_min", "touch_y_min"),
        ("y_max", "touch_y_max"),
        ("x_min", "touch_x_min"),
        ("x_max", "touch_x_max"),
    ]

    def _faces_str(row):
        names = [name for name, col in face_cols if bool(row[col])]
        return "; ".join(names)

    props["touch_border_faces"] = props.apply(_faces_str, axis=1)

    # A nucleus counts for the quality set when its volume is in the band and it touches no face of the stack.
    df_keep = props[
        props["volume_um3"].between(thr_um3_lo, thr_um3_hi)
        & (~props["touch_border"])
    ].copy()
    segmented_labels = set(map(int, props["label"]))          # every nucleus is measured
    native_qc_labels = set(map(int, df_keep["label"]))        # the quality set: the cutoff is calibrated on it

    # observation_complete: a nucleus that touches a face of the stack is only partly seen, so its call is marked.
    props["native_qc_volume_ok"] = props["volume_um3"].between(thr_um3_lo, thr_um3_hi)
    props["native_qc_border_ok"] = ~props["touch_border"]
    props["observation_complete"] = ~props["touch_border"]

    logger.info(
        f"[FILTER] labels total={len(props)} | native_qc={len(native_qc_labels)} | "
        f"scanned={len(segmented_labels)}"
    )

    mask_out = out_dir / f"{Path(mask_tif).stem}_filtered.tif"

    if len(segmented_labels) == 0:
        logger.warning("[ANALYSIS] Segmentation is empty — no cells to measure.")
        result["status"] = "no_segmented_cells"
        _write_step4_sentinel(
            status="no_segmented_cells",
            n_cells_input=len(props),
        )
        return result

    label_vox = label_voxels(mask, sorted(segmented_labels))
    # The calibration draws from the quality set in this order: the random draws depend on it.
    calib_label_vox = {lab: label_vox[lab] for lab in native_qc_labels}

    vol_meas = frame[:, ch_meas].astype(np.float32, copy=False)
    vol_filt = median_filter(vol_meas, size=median_size, mode="nearest")
    vol_filt[mask <= 0] = 0.0

    if activity_applicable:
        cutoff, null_ratios = estimate_ratio_threshold_null_sampling(
            vol_filt, calib_label_vox, q=null_q
        )
    else:
        # Without a transcription reporter there is no cutoff to calibrate.
        cutoff, null_ratios = float("nan"), np.array([])
    # Every nucleus gets a row even when the cutoff cannot be calibrated: its call is then NA.
    activity_calibrated = bool((null_ratios.size > 0) and np.isfinite(cutoff))
    if not activity_applicable:
        final_status = schema.STATUS_ACTIVITY_NOT_APPLICABLE
    else:
        final_status = "success" if activity_calibrated else "activity_uncalibrated"
    if not activity_applicable:
        logger.info(
            f"[ANALYSIS] {reporter} reporter: no site calls, all {len(segmented_labels)} nuclei measured")
    elif not activity_calibrated:
        logger.warning(
            "[ANALYSIS] The cutoff could not be calibrated (nuclei for the calibration: "
            f"{len(native_qc_labels)}): all {len(segmented_labels)} nuclei measured without site calls."
        )
        cutoff = float("nan")

    min_ratio_peak_to_cellmed_active = float(cutoff)
    if activity_applicable:
        logger.info(
            f"[CUTOFF] adaptive ratio cutoff = {min_ratio_peak_to_cellmed_active:.3f} "
            f"(null samples: {null_ratios.size})"
        )
    else:
        logger.info("[CUTOFF] no cutoff: no site calls for this reporter")

    def _neighbors_within_bounds(z, y, x, Z, Y, X, rz, ry, rx):
        z0, z1 = max(0, z - rz), min(Z, z + rz + 1)
        y0, y1 = max(0, y - ry), min(Y, y + ry + 1)
        x0, x1 = max(0, x - rx), min(X, x + rx + 1)
        return z0, z1, y0, y1, x0, x1

    _vol_ok_by_label = dict(zip(props["label"].astype(int), props["native_qc_volume_ok"].astype(bool)))
    _border_ok_by_label = dict(zip(props["label"].astype(int), props["native_qc_border_ok"].astype(bool)))
    _obs_complete_by_label = dict(zip(props["label"].astype(int), props["observation_complete"].astype(bool)))

    active_rows = []
    per_cell_rows = []

    for lab in tqdm(sorted(segmented_labels), desc="Active site scan", unit="cell"):
        zz, yy, xx = label_vox[lab]
        if zz.size == 0:
            continue

        vals = vol_filt[zz, yy, xx]
        cell_med = float(np.median(vals)) if vals.size else 0.0

        # the three brightest voxels
        k = int(min(3, vals.size))
        cand_idx = np.argpartition(vals, -k)[-k:]
        cand_idx = cand_idx[np.argsort(vals[cand_idx])[::-1]]

        idx1 = int(cand_idx[0])
        z1, y1, x1 = int(zz[idx1]), int(yy[idx1]), int(xx[idx1])
        peak1_val = float(vals[idx1])

        # no ratio when the median is 0, no call when there is no cutoff
        ratio_defined = bool(cell_med > 0)
        call_valid = bool(activity_calibrated and ratio_defined)

        is_active = False
        chosen_rank = np.nan
        chosen_xyz = (np.nan, np.nan, np.nan)
        chosen_peak_val = np.nan
        chosen_peak_ratio = np.nan
        chosen_nb_count = 0
        avg_neighbor_ratio = np.nan
        peak2_val = peak2_ratio = np.nan
        peak3_val = peak3_ratio = np.nan
        mom = pd.NA

        if ratio_defined:
            peak1_ratio = float(peak1_val / cell_med)
            mom = float(peak1_ratio)

            def _val_ratio(idx):
                if idx is None:
                    return np.nan, np.nan
                v = float(vals[int(idx)])
                return v, float(v / cell_med)

            peak2_val, peak2_ratio = _val_ratio(int(cand_idx[1]) if k >= 2 else None)
            peak3_val, peak3_ratio = _val_ratio(int(cand_idx[2]) if k >= 3 else None)

            if call_valid:
                thr_val = float(min_ratio_peak_to_cellmed_active * cell_med)
                for rank_i, idx in enumerate(cand_idx, start=1):
                    z0, y0, x0 = int(zz[idx]), int(yy[idx]), int(xx[idx])
                    pv = float(vol_filt[z0, y0, x0])
                    pr = float(pv / cell_med)

                    if pr >= min_ratio_peak_to_cellmed_active:
                        rz, ry, rx = nhood_r_z, nhood_r_xy, nhood_r_xy
                        zlo, zhi, ylo, yhi, xlo, xhi = _neighbors_within_bounds(
                            z0, y0, x0, Z, Y, X, rz, ry, rx
                        )

                        sub = vol_filt[zlo:zhi, ylo:yhi, xlo:xhi]
                        sub_lab = mask[zlo:zhi, ylo:yhi, xlo:xhi] == lab
                        sub_bright = sub >= thr_val

                        zz_win, yy_win, xx_win = np.indices(sub.shape)
                        is_center = (
                            (zz_win == (z0 - zlo))
                            & (yy_win == (y0 - ylo))
                            & (xx_win == (x0 - xlo))
                        )
                        nb_mask = sub_bright & sub_lab & (~is_center)
                        nb_count = int(np.count_nonzero(nb_mask))

                        if nb_count >= int(min_neighbors_above_thr):
                            is_active = True
                            chosen_rank = float(rank_i)
                            chosen_xyz = (float(z0), float(y0), float(x0))
                            chosen_peak_val = float(pv)
                            chosen_peak_ratio = float(pr)
                            chosen_nb_count = int(nb_count)
                            if nb_count > 0:
                                avg_neighbor_ratio = float(np.mean(sub[nb_mask] / cell_med))
                            break

        # the call: True, False or NA (no call was possible)
        is_active_obs = bool(is_active) if call_valid else pd.NA

        per_cell_rows.append(
            {
                "label": int(lab),
                "z": float(z1),
                "y": float(y1),
                "x": float(x1),
                "cell_median": float(cell_med),
                "peak_value": float(peak1_val),
                "max_over_median": mom,
                "is_active": bool(is_active),
                "active_rank": chosen_rank,          # 1-based (rank 1 = brightest) or NaN (inactive)
                "active_z": chosen_xyz[0],
                "active_y": chosen_xyz[1],
                "active_x": chosen_xyz[2],
                # the site (max_over_median above is that of the brightest voxel even when it is no site)
                "active_value": float(chosen_peak_val) if is_active else np.nan,
                "active_over_median": float(chosen_peak_ratio) if is_active else np.nan,
                "peak2_value": float(peak2_val),
                "peak2_ratio": float(peak2_ratio),
                "peak3_value": float(peak3_val),
                "peak3_ratio": float(peak3_ratio),
                "ratio_cutoff_adaptive": float(min_ratio_peak_to_cellmed_active),
                "native_qc_volume_ok": bool(_vol_ok_by_label[int(lab)]),
                "native_qc_border_ok": bool(_border_ok_by_label[int(lab)]),
                "observation_complete": bool(_obs_complete_by_label[int(lab)]),
                "is_active_in_observed_region": is_active_obs,
                "native_activity_call_valid": call_valid,
            }
        )

        if is_active:
            active_rows.append(
                {
                    "label": int(lab),
                    "z": chosen_xyz[0],
                    "y": chosen_xyz[1],
                    "x": chosen_xyz[2],
                    "cell_median": float(cell_med),
                    "peak_value": float(chosen_peak_val),
                    "max_over_median": float(chosen_peak_ratio),
                    "neighbor_count_bright": int(chosen_nb_count),
                    "avg_neighbor_ratio": float(avg_neighbor_ratio),
                    "nhood_r_z": int(nhood_r_z),
                    "nhood_r_xy": int(nhood_r_xy),
                    "threshold_ratio": float(min_ratio_peak_to_cellmed_active),
                    "peak_rank": int(chosen_rank),
                }
            )

    active_df = pd.DataFrame(active_rows)
    per_cell_df = pd.DataFrame(per_cell_rows)

    kept_n = len(native_qc_labels)
    pos_labels = set(active_df["label"].astype(int).unique()) if not active_df.empty else set()
    pos_in_kept = len(pos_labels & native_qc_labels)
    pct_pos = (100.0 * pos_in_kept / kept_n) if kept_n > 0 else 0.0
    if not activity_applicable:
        # no site calls: the counts are undefined
        pos_in_kept, pct_pos = float("nan"), float("nan")
        logger.info(f"[ACTIVE SITES] kept={kept_n} | no site calls")
    else:
        logger.info(f"[ACTIVE SITES] kept={kept_n} | with_active={pos_in_kept} | pct={pct_pos:.2f}%")

    tiff.imwrite(
        str(mask_out),
        np.where(np.isin(mask, list(native_qc_labels)), mask, 0).astype(np.uint16),
        compression="zlib",
    )

    morpho_df = shape_features(mask, props["label"].values)


    if animal_root is not None:
        _native_status = final_status
        _native_roi_stats = props[[
            "label", "area", "volume_um3", "centroid-0", "centroid-1", "centroid-2",
            "touch_border", "touch_border_faces",
        ]].copy()
        native_df = cell_stats.assemble.build_native_stats(
            (ANIMAL, roi_key, tp), roi_stats=_native_roi_stats, per_cell=per_cell_df, active_sites=active_df, morpho=morpho_df)
        # The file the signal was measured on and its checksum
        _volume_key = ("mcp_volume_file" if activity_applicable else "reporter_volume_file")
        _fps = {
            "native_mask_file": {"path": str(mask_tif),
                                 "hash": cell_stats.integrity.fingerprint_file(mask_tif)},
            _volume_key: {"path": str(raw_tif),
                          "hash": cell_stats.integrity.fingerprint_file(raw_tif)},
            "reporter_domain": reporter,
        }
        cell_stats.publish.write_shard(
            cell_stats.schema.PRODUCT_NATIVE, (ANIMAL, roi_key, tp), native_df,
            status=_native_status, input_fingerprints=_fps, root=Path(animal_root))

    result["status"] = final_status
    result["kept_cells"] = kept_n
    result["cells_with_active"] = pos_in_kept
    result["percent_positive"] = pct_pos
    result["ratio_cutoff"] = min_ratio_peak_to_cellmed_active
    _write_step4_sentinel(
        status=final_status,
        n_cells_input=len(props),
    )
    return result


# =============================================================================
# STEP 3 — COLLAGEN SURFACE AND FLATTENING
# =============================================================================

def _surface_path(out_dir: Path, stem: str) -> Path:
    return out_dir / f"{stem}{SURFACE_SUFFIX}"


def _flat_path(out_dir: Path, stem: str) -> Path:
    return out_dir / f"{stem}{FLAT_SUFFIX}"


def _flat_mask_path(out_dir: Path, stem: str) -> Path:
    return out_dir / f"{stem}{MASKS_FLAT_SUFFIX}"


class MissingNativeStatsError(RuntimeError):
    """Step 7 has no volume of the whole nucleus (step 3's table) for this field and visit, so it cannot choose the nuclei."""


def _native_terminal_status(analysis_status):
    """The status to record when step 3 wrote no table: only a stack without any nucleus."""
    return {"no_segmented_cells": schema.STATUS_NO_SEGMENTED_CELLS}.get(analysis_status)


def _finalize_phase1_native_exit(failed_keys):
    """After all fields are done, exit with an error if one failed."""
    if failed_keys:
        logger.error(f"[PHASE 1] {len(failed_keys)} field(s) failed: {sorted(failed_keys)}")
        sys.exit(EXIT_PHASE1_INCOMPLETE)


def _find_flat_mask(tp_dir: Path) -> Path:
    """The flattened nucleus masks of one visit's folder."""
    found = sorted(tp_dir.glob(f"*{MASKS_FLAT_SUFFIX}"))
    return found[0] if found else tp_dir / "NOTFOUND"


def run_step3_flattening(
    output_dir: Path,
    timepoints: list,
    roi_mapping: dict,
    work_items: Optional[List[Tuple[str, str, dict]]] = None,
    do_flatten: bool = True,
    do_analysis: bool = True,
):
    """Step 3 in two parts around the segmentation of the flattened stack.

    do_flatten: find the collagen surface and flatten the stack onto it. do_analysis: measure the nuclei of the flattened masks.
    """

    logger.info("=" * 60)
    logger.info("STEP 3 — " + (" + ".join(w for w, on in (("collagen surface, flattening", do_flatten), ("measurements", do_analysis)) if on)))
    logger.info("=" * 60)

    ij_meta_zcyx = {"spacing": DZ_UM, "unit": "um", "axes": "ZCYX"}
    resolution = (1.0 / DXY_UM, 1.0 / DXY_UM)

    items = work_items if work_items is not None else collect_work_items(timepoints, roi_mapping)
    _native_failures = []
    for roi_key, tp, info in items:
        out_dir = output_dir / roi_key / tp
        stem = f"{info['date_prefix']}_{info['timestamp']}_{tp}"
        toanalyze = out_dir / f"{stem}_toanalyze.tif"
        mask_path = out_dir / f"{stem}_toanalyze_toseg_nucleus_masks.tif"
        out_flat = _flat_path(out_dir, stem)
        out_surface = _surface_path(out_dir, stem)
        out_masks_flat = _flat_mask_path(out_dir, stem)

        did_flatten = False
        if not do_flatten or (out_flat.exists() and out_surface.exists() and not OVERWRITE):
            logger.info(f"[FLAT SKIP{' — measurements only' if not do_flatten else ''}] {roi_key}/{tp}")
        else:
            if not toanalyze.exists():
                logger.warning(f"[MISSING] {toanalyze}")
                continue

            logger.info(f"[FLATTEN] {roi_key}/{tp}: {stem}")
            with tiff.TiffFile(str(toanalyze)) as tf:
                arr = tf.asarray()
                axes = tf.series[0].axes if tf.series else None
            vol = reorder_to_ZCYX(arr, axes) if (arr.ndim == 4 and axes) else arr
            if vol.ndim == 3:
                Z = vol.shape[0] // N_CHANNELS
                vol = vol.reshape(Z, N_CHANNELS, *vol.shape[1:])
            Z, C, Y, X = vol.shape
            # Ch0 must be SHG: a stack with another channel there is left out
            try:
                assert_shg_channel(vol, label=f"{roi_key}/{tp}")
            except ChannelValidationError as e:
                logger.error(f"[SKIP] {roi_key}/{tp}: channel guard failed: {e}")
                continue
            shg_raw = vol[:, CH_SHG].astype(np.float32, copy=True)

            # the raw nucleus masks give the floor of the epidermis
            nuc_masks = tiff.imread(str(mask_path))
            if nuc_masks.ndim > 3:
                nuc_masks = nuc_masks[:, 0] if nuc_masks.shape[1] < nuc_masks.shape[0] else nuc_masks[0]
            z_ds, z_shg_only, fired = collagen_surface(shg_raw, nuc_masks)
            logger.info(
                f"  collagen surface: std={np.std(z_ds):.2f} slices. The nucleus floor moved {fired:.0%} of the columns by "
                f"at most {np.abs(z_ds - z_shg_only).max():.2f} slices"
            )
            z_ds, n_spike_px = interpolate_surface_spikes(z_ds)
            if n_spike_px:
                logger.info(f"  {n_spike_px} px ({100 * n_spike_px / (Y * X):.1f}% of the field) filled where the surface jumped")

            z_ref = float(np.median(z_ds))
            flat = flatten_volume(vol, z_ds, z_ref)

            atomic_tiff_write(
                out_flat, flat,
                imagej=True, bigtiff=True,
                resolution=resolution, metadata=ij_meta_zcyx,
            )
            atomic_npy_save(out_surface, z_ds)


            logger.info(f"  Saved: {out_flat.name}, z_ref={z_ref:.2f}")
            did_flatten = True

            del vol, flat, arr
            gc.collect()

        analysis_status = "not_run"
        if do_analysis:
            if not out_flat.exists():
                analysis_status = "missing_flat_volume"
            elif not out_masks_flat.exists():
                analysis_status = "missing_flat_masks"
                logger.warning("  No flattened nucleus masks found; skipping analysis")
            else:
                try:
                    analysis_result = run_active_site_analysis(
                        raw_tif=out_flat,
                        mask_tif=out_masks_flat,
                        out_dir=out_dir,
                        ch_meas=CH_MCP,
                        roi_key=roi_key,
                        tp=tp,
                        animal_root=output_dir,
                        reporter=REPORTER,
                    )
                    analysis_status = analysis_result.get("status", "unknown")
                    if analysis_result.get("activity_applicable", True):
                        logger.info(
                            f"[ANALYSIS] {roi_key}/{tp}: "
                            f"{analysis_result.get('cells_with_active', 0)}/"
                            f"{analysis_result.get('kept_cells', 0)} active "
                            f"({analysis_result.get('percent_positive', 0.0):.2f}%)"
                        )
                    else:
                        logger.info(
                            f"[ANALYSIS] {roi_key}/{tp}: no site calls ({REPORTER} reporter), "
                            f"{analysis_result.get('kept_cells', 0)} nuclei measured"
                        )
                    _term = _native_terminal_status(analysis_status)
                    if _term is not None:
                        publish.write_failure(schema.PRODUCT_NATIVE, (ANIMAL, roi_key, tp), status=_term,
                                              reason=f"run_active_site_analysis status={analysis_status}", root=Path(output_dir))
                except Exception as e:
                    analysis_status = "failed"
                    logger.error(f"[ANALYSIS] {roi_key}/{tp} failed: {e}")
                    publish.write_failure(schema.PRODUCT_NATIVE, (ANIMAL, roi_key, tp),
                                          status=schema.STATUS_ACTIVITY_FAILED, reason=str(e), root=Path(output_dir))
                    _native_failures.append((ANIMAL, roi_key, tp))

        logger.info(
            f"[DONE] {roi_key}/{tp} "
            f"(flattened={did_flatten}, analysis={analysis_status})"
        )

    _finalize_phase1_native_exit(_native_failures)
    logger.info("=== Step 3 complete ===")


def record_settings(args, phase: int, output_dir: Path, steps) -> None:
    """Log the settings of this run and write them to <output_dir>/resolved_config.json."""
    cfg = {
        "script": "revisit_pipeline.py",
        "phase": phase,
        "steps": sorted(steps),
        "overwrite": bool(args.overwrite),
        "timepoints": list(args.timepoints),
        "reporter": REPORTER,
        "collagen_surface": COLLAGEN_SURFACE,
        "volume_band_um3": [FILTER_THR_UM3_LO, FILTER_THR_UM3_HI],
        "pixel_size_um": {"xy": DXY_UM, "z": DZ_UM},
        "follicle_dilation_px": FOLLICLE_DILATION_PX,
    }
    for name, value in cfg.items():
        logger.info(f"  {name}: {value}")
    logger.info(f"Settings: {write_resolved_config(output_dir, __file__, cfg)}")


def _phase1_expected_outputs(stem: str) -> List[str]:
    """The files phase 1 leaves for one field and visit."""
    return [f"{stem}_toanalyze.tif", f"{stem}_toanalyze_toseg_nucleus_masks.tif",
            f"{stem}{FLAT_SUFFIX}", f"{stem}{SURFACE_SUFFIX}", f"{stem}{MASKS_FLAT_SUFFIX}"]


def check_phase1_completeness(
    roi_mapping: dict,
    timepoints: list,
    output_dir: Path,
) -> list:
    """The missing outputs of phase 1 as (field, visit, file)."""
    missing = []
    for roi_key in sorted(roi_mapping):
        for tp in timepoints:
            if tp not in roi_mapping[roi_key]:
                continue
            info = roi_mapping[roi_key][tp]
            out_dir = output_dir / roi_key / tp
            stem = f"{info['date_prefix']}_{info['timestamp']}_{tp}"
            expected = _phase1_expected_outputs(stem)
            for fname in expected:
                if not (out_dir / fname).exists():
                    missing.append((roi_key, tp, fname))
    return missing


# =============================================================================
# STEP 6 — THE RECTANGLE ALL VISITS SHARE
# =============================================================================

def largest_inscribed_rectangle(mask):
    """The largest rectangle inside a mask: (first row, first column, height, width)."""
    rows, cols = mask.shape
    heights = np.zeros((rows, cols), dtype=np.int32)
    for r in range(rows):
        for c in range(cols):
            if mask[r, c]:
                heights[r, c] = (heights[r - 1, c] + 1) if r > 0 else 1
            else:
                heights[r, c] = 0
    best_area = 0
    best_rect = (0, 0, 0, 0)
    for r in range(rows):
        stack = []
        for c in range(cols + 1):
            h = heights[r, c] if c < cols else 0
            start = c
            while stack and stack[-1][1] > h:
                s_start, s_h = stack.pop()
                area = s_h * (c - s_start)
                if area > best_area:
                    best_area = area
                    best_rect = (r - s_h + 1, s_start, s_h, c - s_start)
                start = s_start
            stack.append((start, h))
    return best_rect


def rect_bounded_valid_ife(common_valid, follicle_union):
    """The interfollicular region all visits share: the largest rectangle that every visit covers minus the follicles.

    Returns (the region, the rectangle as a mask, (first row, first column, height, width))."""
    r0, c0, h, w = largest_inscribed_rectangle(common_valid)
    rect_mask = np.zeros(common_valid.shape, dtype=bool)
    if h > 0 and w > 0:
        rect_mask[r0:r0 + h, c0:c0 + w] = True
    valid_ife = common_valid & (~follicle_union) & rect_mask
    return valid_ife, rect_mask, (int(r0), int(c0), int(h), int(w))


def run_step4_follicles(
    roi_mapping: dict,
    timepoints: list,
    output_dir: Path,
) -> dict:
    """Step 4: load the manually drawn and checked hair follicle outlines of every visit (02_annotation/hair_follicles)."""
    logger.info("=" * 60)
    logger.info("Step 4: Hair follicle outlines")
    logger.info("=" * 60)
    follicle_data = {}
    for roi_key in sorted(roi_mapping):
        follicle_data[roi_key] = {}
        for tp in timepoints:
            if tp not in roi_mapping[roi_key]:
                continue
            info = roi_mapping[roi_key][tp]
            path = output_dir / roi_key / tp / f"{info['date_prefix']}_{info['timestamp']}_{tp}_follicle_data.npz"
            if not path.exists():
                raise FileNotFoundError(f"no follicle outlines: {path} (draw them with 02_annotation/hair_follicles)")
            npz = np.load(str(path), allow_pickle=True)
            follicle_data[roi_key][tp] = {
                "mip": npz["mip"], "mask": npz["mask"], "centroids": npz["centroids"], "labels": npz["labels"],
                "props": ski_regionprops(npz["labels"]),
            }
    logger.info("Step 4 complete")
    return follicle_data


# =============================================================================
# STEP 5 — REGISTRATION OF THE VISITS
# =============================================================================

def match_follicles_hungarian(src_pts, dst_pts, max_dist=200.0):
    """The pairs of follicles of two visits with the smallest total distance (Hungarian method). The partners of a pair lie at most max_dist apart."""
    if src_pts.shape[0] == 0 or dst_pts.shape[0] == 0:
        return np.empty((0,), dtype=int), np.empty((0,), dtype=int)
    cost = cdist(src_pts, dst_pts)
    BIG = max_dist * 10
    # a center that is not a number matches nothing
    cost[~np.isfinite(cost)] = BIG
    cost[cost > max_dist] = BIG
    row_ind, col_ind = linear_sum_assignment(cost)
    valid = cost[row_ind, col_ind] < max_dist
    return row_ind[valid], col_ind[valid]


def follicle_registration(ref_centroids, mov_centroids, image_shape):
    """The rotation and shift that bring a visit's hair follicles onto the reference visit's.

    A rigid transform: the magnification does not change between visits. From three matched follicles on it is fitted with RANSAC.
    When that fails, or with two follicles, it is the least-squares fit to all of them. With one follicle it is a shift."""
    src_idx, dst_idx = match_follicles_hungarian(mov_centroids, ref_centroids, max_dist=max(image_shape) * 0.5)
    n_matches = len(src_idx)
    if n_matches == 0:
        logger.warning("  No matched follicles found")
        return SimilarityTransform()
    src_xy = mov_centroids[src_idx][:, ::-1]
    dst_xy = ref_centroids[dst_idx][:, ::-1]
    if n_matches >= RANSAC_MIN_SAMPLES:
        try:
            model, inliers = ransac(
                (src_xy, dst_xy), EuclideanTransform,
                min_samples=RANSAC_MIN_SAMPLES, residual_threshold=RANSAC_RESIDUAL_THRESHOLD,
                max_trials=5000, rng=RANSAC_RNG_SEED,
            )
        except Exception as e:
            logger.warning(f"  RANSAC failed: {e}")
            model, inliers = None, None
        if model is not None and np.isfinite(np.asarray(model.params)).all():
            logger.info(
                f"  RANSAC: {inliers.sum() if inliers is not None else 0}/{n_matches} follicles, "
                f"rotation={np.degrees(np.arctan2(model.params[1, 0], model.params[0, 0])):.1f} deg, "
                f"shift=({model.translation[0]:.1f}, {model.translation[1]:.1f}) px")
            return AffineTransform(matrix=model.params)
    if n_matches >= 2:
        rigid = EuclideanTransform()
        if rigid.estimate(src_xy, dst_xy):
            logger.info(f"  Least-squares fit ({n_matches} follicles): rotation={np.degrees(rigid.rotation):+.2f} deg, "
                        f"shift=({rigid.translation[0]:+.1f}, {rigid.translation[1]:+.1f}) px")
            return AffineTransform(matrix=rigid.params)
    shift = (dst_xy - src_xy).mean(axis=0)
    logger.info(f"  Shift alone ({n_matches} follicles): ({shift[0]:+.1f}, {shift[1]:+.1f}) px")
    return AffineTransform(matrix=SimilarityTransform(translation=(shift[0], shift[1])).params)


def refine_with_shg_mask_optimization(
    ref_mip, mov_mip, coarse_transform, output_shape,
    max_shift=MAX_REFINEMENT_SHIFT_PX, max_rot=MAX_REFINEMENT_ROT_DEG,
):
    """The transform refined over shift and rotation so that the bright SHG fibers of the two visits overlap best (intersection
    over union). Kept only if it improves and stays within bounds. Returns (transform, overlap before, overlap after)."""
    ref_nz = ref_mip[ref_mip > 0]
    if ref_nz.size < 100:
        return coarse_transform, 0.0, 0.0
    ref_thresh = threshold_otsu(ref_nz)
    ref_binary = ref_mip > ref_thresh
    mov_nz = mov_mip[mov_mip > 0]
    if mov_nz.size < 100:
        return coarse_transform, 0.0, 0.0
    mov_thresh = threshold_otsu(mov_nz)
    mov_binary = (mov_mip > mov_thresh).astype(np.float32)

    def _iou_for_transform(tfm):
        warped = warp(
            mov_binary, tfm.inverse, output_shape=output_shape,
            preserve_range=True, order=0,
        ) > 0.5
        common = (ref_mip > 0) & (warped.astype(bool) | ref_binary)
        r = ref_binary & common
        w = warped & common
        inter = (r & w).sum()
        union = (r | w).sum()
        return float(inter / union) if union > 0 else 0.0

    iou_before = _iou_for_transform(coarse_transform)

    def _neg_iou(params):
        dx, dy, dtheta_deg = params
        rad = np.deg2rad(dtheta_deg)
        cos_a, sin_a = np.cos(rad), np.sin(rad)
        cy, cx = output_shape[0] / 2.0, output_shape[1] / 2.0
        R = np.array([
            [cos_a, -sin_a, cx - cos_a * cx + sin_a * cy + dx],
            [sin_a,  cos_a, cy - sin_a * cx - cos_a * cy + dy],
            [0,      0,     1],
        ])
        composed = AffineTransform(matrix=R @ coarse_transform.params)
        return -_iou_for_transform(composed)

    result = minimize(
        _neg_iou, x0=[0.0, 0.0, 0.0], method="Powell",
        bounds=[(-max_shift, max_shift), (-max_shift, max_shift), (-max_rot, max_rot)],
        options={"maxiter": 200, "ftol": 1e-5},
    )
    dx, dy, dtheta = result.x
    shift_mag = np.sqrt(dx**2 + dy**2)
    if shift_mag > max_shift or abs(dtheta) > max_rot:
        logger.warning(f"    SHG-mask refinement out of bounds: keeping coarse")
        return coarse_transform, iou_before, iou_before
    rad = np.deg2rad(dtheta)
    cos_a, sin_a = np.cos(rad), np.sin(rad)
    cy, cx = output_shape[0] / 2.0, output_shape[1] / 2.0
    R = np.array([
        [cos_a, -sin_a, cx - cos_a * cx + sin_a * cy + dx],
        [sin_a,  cos_a, cy - sin_a * cx - cos_a * cy + dy],
        [0,      0,     1],
    ])
    refined = AffineTransform(matrix=R @ coarse_transform.params)
    iou_after = _iou_for_transform(refined)
    if iou_after < iou_before:
        logger.warning(f"    SHG-mask refinement worsened IoU ({iou_before:.3f} -> {iou_after:.3f}): keeping coarse")
        return coarse_transform, iou_before, iou_before
    return refined, iou_before, iou_after


def shg_phase_correlation_register(ref_mip, mov_mip, output_shape):
    """A registration from the SHG images alone: the rotation from the phase correlation of their Fourier magnitudes in log-polar
    coordinates, then the shift from the phase correlation of the images. Returns None when an image has too little signal.
    """
    from scipy.fft import fft2, fftshift

    def _binarize(im):
        nz = im[im > 0]
        if nz.size < 100:
            return None
        thr = threshold_otsu(nz)
        return (im > thr).astype(np.float32)

    ref_b = _binarize(ref_mip)
    mov_b = _binarize(mov_mip)
    if ref_b is None or mov_b is None:
        return None

    # Both images are padded to one shape: the visits' images can differ by a pixel or two.
    H = max(ref_b.shape[0], mov_b.shape[0], output_shape[0])
    W = max(ref_b.shape[1], mov_b.shape[1], output_shape[1])
    def _pad(a):
        if a.shape == (H, W):
            return a
        out = np.zeros((H, W), dtype=a.dtype)
        out[:a.shape[0], :a.shape[1]] = a
        return out
    ref_b = _pad(ref_b)
    mov_b = _pad(mov_b)

    # The rotation. The magnitude of an image's Fourier transform does not depend on where the image lies, so two images that are
    # rotated and shifted differ in it only by the rotation, which is a shift along the angle in log-polar coordinates.
    ref_fft = np.abs(fftshift(fft2(ref_b)))
    mov_fft = np.abs(fftshift(fft2(mov_b)))
    # leave out the bright center (the lowest frequencies)
    h, w = ref_fft.shape
    cy_f, cx_f = h // 2, w // 2
    yy, xx = np.ogrid[:h, :w]
    hp_mask = ((yy - cy_f) ** 2 + (xx - cx_f) ** 2) > (8 ** 2)
    ref_fft *= hp_mask
    mov_fft *= hp_mask

    radius = min(ref_fft.shape) // 2
    ref_lp = warp_polar(ref_fft, radius=radius, scaling="log")
    mov_lp = warp_polar(mov_fft, radius=radius, scaling="log")
    # and use the outer half of the radii (the high frequencies)
    cut = ref_lp.shape[1] // 2
    ref_lp = ref_lp[:, cut:]
    mov_lp = mov_lp[:, cut:]

    shift_polar, _, _ = phase_cross_correlation(ref_lp, mov_lp, normalization=None)
    n_angles = ref_lp.shape[0]                                      # 360
    # the magnitude is the same after half a turn, so the angle is known up to 180 degrees: the smaller rotation is taken
    rotation_deg = (360.0 * shift_polar[0] / n_angles) % 180.0
    if rotation_deg > 90.0:
        rotation_deg -= 180.0

    # The shift after turning the image back about its center.
    rad = np.deg2rad(rotation_deg)
    cos_a, sin_a = np.cos(rad), np.sin(rad)
    cy, cx = output_shape[0] / 2.0, output_shape[1] / 2.0
    rotate_only = AffineTransform(matrix=np.array([
        [cos_a, -sin_a, cx - cos_a * cx + sin_a * cy],
        [sin_a,  cos_a, cy - sin_a * cx - cos_a * cy],
        [0, 0, 1],
    ]))
    mov_rot = warp(mov_b, rotate_only.inverse, output_shape=output_shape,
                   preserve_range=True, order=0)
    shift_xy, _, _ = phase_cross_correlation(ref_b, mov_rot, normalization=None)
    dy, dx = float(shift_xy[0]), float(shift_xy[1])

    # Both as one transform (rotation about the origin, then a translation): R(p - c) + c + d = R p + (c - R c + d)
    tx = cx - cos_a * cx + sin_a * cy + dx
    ty = cy - sin_a * cx - cos_a * cy + dy
    return EuclideanTransform(rotation=rad, translation=(tx, ty))


def transform_summary(tf, output_shape):
    """The rotation (degrees) of a transform, and how far it moves the image's center (px)."""
    rot_deg = float(np.degrees(np.arctan2(tf.params[1, 0], tf.params[0, 0])))
    cx, cy = output_shape[1] / 2.0, output_shape[0] / 2.0
    p = tf(np.array([[cx, cy]]))[0]
    disp = float(np.hypot(p[0] - cx, p[1] - cy))
    return rot_deg, disp


def warp_2d_image(image_2d, transform, output_shape):
    return warp(image_2d.astype(np.float32), transform.inverse,
                output_shape=output_shape, preserve_range=True, order=1).astype(np.float32)


def warp_binary_mask(mask_2d, transform, output_shape):
    warped = warp(mask_2d.astype(np.float32), transform.inverse,
                  output_shape=output_shape, preserve_range=True, order=0)
    return warped > 0.5


def warp_centroids(centroids_rc, transform):
    if centroids_rc.shape[0] == 0:
        return centroids_rc.copy()
    xy = centroids_rc[:, ::-1]
    warped_xy = transform(xy)
    return warped_xy[:, ::-1]


def compute_shg_fiber_overlap(ref_mip, mov_mip):
    """The overlap (intersection over union) of the bright SHG fibers of two images after each is widened by SHG_FIBER_DILATION_PX."""
    common = (ref_mip > 0) & (mov_mip > 0)
    if common.sum() < 100:
        return 0.0
    ref_vals = ref_mip[ref_mip > 0]
    mov_vals = mov_mip[mov_mip > 0]
    ref_thresh = threshold_otsu(ref_vals)
    mov_thresh = threshold_otsu(mov_vals)
    ref_binary = (ref_mip > ref_thresh) & common
    mov_binary = (mov_mip > mov_thresh) & common
    struct = disk(SHG_FIBER_DILATION_PX)
    ref_binary = binary_dilation(ref_binary, structure=struct) & common
    mov_binary = binary_dilation(mov_binary, structure=struct) & common
    intersection = (ref_binary & mov_binary).sum()
    union = (ref_binary | mov_binary).sum()
    return float(intersection / union) if union > 0 else 0.0


def compute_follicle_overlap(
    ref_labels, ref_props, ref_centroids,
    mov_labels, mov_props, mov_centroids,
    transform, output_shape,
    max_dist=FINAL_MATCH_DIST_PX,
):
    """The overlap of every matched pair of follicles after the registration."""
    n_ref = len(ref_props)
    n_mov = len(mov_props)

    if n_ref == 0 or n_mov == 0:
        return {
            "n_matched": 0, "n_ref": n_ref, "n_mov": n_mov,
            "per_pair_iou": [], "mean_iou": 0.0, "match_frac": 0.0,
            "matched_mov_idx": [], "matched_ref_idx": [],
        }

    warped_mov_c = warp_centroids(mov_centroids, transform)
    s_idx, d_idx = match_follicles_hungarian(warped_mov_c, ref_centroids, max_dist=max_dist)

    if len(s_idx) == 0:
        return {
            "n_matched": 0, "n_ref": n_ref, "n_mov": n_mov,
            "per_pair_iou": [], "mean_iou": 0.0, "match_frac": 0.0,
            "matched_mov_idx": [], "matched_ref_idx": [],
        }

    warped_mov_labels = warp(
        mov_labels.astype(np.float32),
        transform.inverse,
        output_shape=output_shape,
        preserve_range=True,
        order=0,
    ).astype(np.int32)

    per_pair_iou = []
    for si, di in zip(s_idx, d_idx):
        mov_label_val = mov_props[si].label
        ref_label_val = ref_props[di].label

        mov_mask = warped_mov_labels == mov_label_val
        ref_mask_i = ref_labels == ref_label_val

        intersection = (mov_mask & ref_mask_i).sum()
        union = (mov_mask | ref_mask_i).sum()
        iou = intersection / union if union > 0 else 0.0
        per_pair_iou.append(iou)

    mean_iou = float(np.mean(per_pair_iou))
    n_matched = len(s_idx)
    match_frac = n_matched / min(n_ref, n_mov)

    return {
        "n_matched": n_matched,
        "n_ref": n_ref,
        "n_mov": n_mov,
        "per_pair_iou": per_pair_iou,
        "mean_iou": mean_iou,
        "match_frac": match_frac,
        "matched_mov_idx": [int(i) for i in s_idx],
        "matched_ref_idx": [int(i) for i in d_idx],
    }


def run_step5_registration(
    follicle_data: dict,
    timepoints: list,
    output_dir: Path,
) -> dict:
    """Step 5: register every visit to the reference visit."""
    logger.info("=" * 60)
    logger.info("Step 5: Cross-timepoint registration")
    logger.info("=" * 60)

    registration_results = {}
    for roi_key in sorted(follicle_data):
        logger.info(f"\n=== Registration: {roi_key} ===")
        roi_fd = follicle_data[roi_key]
        ref_tp = REF_TP
        if ref_tp not in roi_fd:
            available = [tp for tp in timepoints if tp in roi_fd]
            if not available:
                logger.warning(f"  No timepoints available for {roi_key}, skipping")
                continue
            ref_tp = available[0]
            logger.info(f"  Using '{ref_tp}' as reference ('{REF_TP}' not found)")
        ref_fd = roi_fd[ref_tp]
        ref_shape = ref_fd["mip"].shape
        ref_centroids = ref_fd["centroids"]
        ref_labels = ref_fd["labels"]
        ref_props = ref_fd["props"]
        ref_mip = ref_fd["mip"]

        if len(ref_props) == 0:
            logger.warning(
                f"  WARNING: 0 follicles in reference timepoint '{ref_tp}' for {roi_key}! "
                f"All registrations will use identity transforms (no alignment). "
                f"Cross-timepoint matching may be unreliable."
            )

        reg_dir = output_dir / roi_key / "registered"
        reg_dir.mkdir(parents=True, exist_ok=True)

        # remove the local shifts of an earlier run: each belongs to one transform
        for _old_lf in reg_dir.glob(f"{roi_key}_local_field_*.npy"):
            try:
                _old_lf.unlink()
            except OSError:
                pass

        transforms = {}
        registered_mips = {}
        registered_masks = {}
        follicle_overlaps = {}
        refinement_metrics_by_tp = {}

        for tp in timepoints:
            if tp not in roi_fd:
                continue
            if tp == ref_tp:
                transforms[tp] = SimilarityTransform()
                registered_mips[tp] = roi_fd[tp]["mip"]
                registered_masks[tp] = roi_fd[tp]["mask"]
                n_ref = len(ref_props)
                follicle_overlaps[tp] = {
                    "n_matched": n_ref, "n_ref": n_ref, "n_mov": n_ref,
                    "per_pair_iou": [1.0] * n_ref, "mean_iou": 1.0, "match_frac": 1.0,
                }
                logger.info(f"  {tp}: reference (identity)")
                continue
            mov_fd = roi_fd[tp]
            logger.info(f"  {tp}: registering to {ref_tp}...")

            # a registration set manually replaces the automatic one
            override = None
            if FORCE_TRANSFORMS_OVERRIDE is not None:
                override = FORCE_TRANSFORMS_OVERRIDE.get(roi_key, {}).get(tp)
            if override is not None:
                rot_deg = float(override["rotation_deg"])
                tx, ty = float(override["translation_xy"][0]), float(override["translation_xy"][1])
                refined_model = SimilarityTransform(
                    rotation=np.deg2rad(rot_deg), translation=(tx, ty),
                )
                logger.info(
                    f"  {tp}: FORCED transform override — rot={rot_deg:+.2f}°, "
                    f"translation=({tx:+.1f}, {ty:+.1f}) "
                    f"(skipping auto-registration)"
                )
            else:
                model = follicle_registration(ref_centroids, mov_fd["centroids"], ref_shape)
                refined_model, iou_before, iou_after = refine_with_shg_mask_optimization(
                    ref_mip, mov_fd["mip"], model, ref_shape,
                )
                logger.info(f"  {tp}: SHG-mask refinement IoU {iou_before:.3f} -> {iou_after:.3f}")
                det = np.linalg.det(refined_model.params)
                if abs(det) < 1e-6:
                    logger.warning(f"  {tp}: degenerate transform: using identity")
                    refined_model = SimilarityTransform()
            # Refinement: phase correlation of the SHG images, then a smooth local shift that brings the nuclei of the two
            # visits onto each other.
            _refinement_metrics = {}
            coarse_model_pre_dense = refined_model
            if override is None:
                try:
                    refined_model, pc_error = refine_phase_correlation(
                        ref_mip, mov_fd["mip"], refined_model)
                    _refinement_metrics["phase_corr_error"] = round(float(pc_error), 6)

                    ref_mask_p = _find_flat_mask(output_dir / roi_key / ref_tp)
                    mov_mask_p = _find_flat_mask(output_dir / roi_key / tp)
                    if ref_mask_p.exists() and mov_mask_p.exists():
                        ref_centroids_zyx = extract_nucleus_centroids(tiff.imread(str(ref_mask_p)))
                        mov_centroids_zyx = extract_nucleus_centroids(tiff.imread(str(mov_mask_p)))
                        if len(ref_centroids_zyx) > 0 and len(mov_centroids_zyx) > 0:
                            ref_xy = ref_centroids_zyx[:, [2, 1]]  # (x, y)
                            mov_xy = mov_centroids_zyx[:, [2, 1]]
                            anchors = match_nucleus_anchors(
                                ref_xy, mov_xy, refined_model, xy_um=DXY_UM)
                            _refinement_metrics["n_nucleus_anchors"] = anchors["n_total"]
                            _refinement_metrics["gate_um"] = round(anchors["gate_um"], 3)

                            if anchors["n_total"] >= 10:
                                residuals_px = (
                                    mov_xy[anchors["mov_idx"]]
                                    - refined_model.inverse(ref_xy[anchors["ref_idx"]]))
                                local_field, field_metrics = build_local_field(
                                    ref_xy[anchors["ref_idx"]], residuals_px,
                                    output_shape=ref_shape,
                                    tile_size_px=int(round(TILE_SIZE_UM / DXY_UM)),
                                    sigma_px=int(round(TILE_SMOOTH_SIGMA_UM / DXY_UM)),
                                    max_shift_px=MAX_LOCAL_SHIFT_UM / DXY_UM, return_metrics=True)
                                np.save(reg_dir / f"{roi_key}_local_field_{tp}.npy", local_field)
                                residual_dists = np.sqrt(
                                    residuals_px[:, 0]**2 + residuals_px[:, 1]**2) * DXY_UM
                                _refinement_metrics.update({
                                    "nucleus_anchor_residual_median_um": round(float(np.median(residual_dists)), 4),
                                    "nucleus_anchor_residual_p90_um": round(float(np.percentile(residual_dists, 90)), 4),
                                    "local_field_magnitude_median_um": round(field_metrics["magnitude_median_px"] * DXY_UM, 4),
                                    "local_field_magnitude_p95_um": round(field_metrics.get("magnitude_p95_px", 0) * DXY_UM, 4),
                                    "local_field_n_tiles": field_metrics["n_tiles"],
                                    "local_field_underpopulated_tiles": field_metrics["underpopulated_tiles"],
                                    "local_field_flagged_tiles": field_metrics["flagged_tiles"],
                                })
                                logger.info(
                                    f"  {tp}: local shift — {anchors['n_total']} pairs of nuclei, "
                                    f"distance {_refinement_metrics['nucleus_anchor_residual_median_um']:.3f} µm, "
                                    f"shift {_refinement_metrics['local_field_magnitude_median_um']:.3f} µm (medians)")
                            else:
                                logger.warning(f"  {tp}: only {anchors['n_total']} pairs of nuclei: no local shift")
                    else:
                        logger.warning(f"  {tp}: no local shift without flattened masks")
                except Exception as e:
                    logger.warning(f"  {tp}: refinement failed: {e}")
            # never keep a transform that is not a number or has no inverse
            _rp = np.asarray(refined_model.params)
            if not np.isfinite(_rp).all() or abs(np.linalg.det(_rp)) < 1e-6:
                logger.warning(f"  {tp}: refinement gave no valid transform. The one before it is kept")
                refined_model = coarse_model_pre_dense
            refinement_metrics_by_tp[tp] = _refinement_metrics
            transforms[tp] = refined_model
            registered_mips[tp] = warp_2d_image(mov_fd["mip"], refined_model, ref_shape)
            registered_masks[tp] = warp_binary_mask(mov_fd["mask"], refined_model, ref_shape)

            foll_ov = compute_follicle_overlap(
                ref_labels, ref_props, ref_centroids,
                mov_fd["labels"], mov_fd["props"], mov_fd["centroids"],
                refined_model, ref_shape,
                max_dist=FINAL_MATCH_DIST_PX,
            )
            follicle_overlaps[tp] = foll_ov
            logger.info(
                f"  {tp}: follicle overlap \u2014 {foll_ov['n_matched']} matched "
                f"(of {foll_ov['n_ref']} ref, {foll_ov['n_mov']} mov), "
                f"mean mask IoU = {foll_ov['mean_iou']:.1%}, "
                f"per-pair IoUs = {[f'{v:.2f}' for v in foll_ov['per_pair_iou']]}"
            )

            shg_iou = compute_shg_fiber_overlap(ref_mip, registered_mips[tp])
            logger.info(f"  {tp}: SHG fiber IoU = {shg_iou:.3f}")

            # When the follicles match poorly (fewer than half of them, or a low overlap of the SHG fibers), a registration by
            # phase correlation of the SHG images is tried. It is kept only if it overlaps the fibers better.
            n_mov = len(mov_fd["centroids"])
            foll_threshold = max(2, int(n_mov * PC_TRIGGER_FOLL_FRACTION))
            if override is None and (
                foll_ov['n_matched'] < foll_threshold or shg_iou < PC_TRIGGER_FIBER_IOU):
                logger.info(
                    f"  {tp}: trying SHG phase correlation fallback "
                    f"(follicle path: n_matched={foll_ov['n_matched']}/{n_mov}, "
                    f"fiber={shg_iou:.3f}; threshold n_matched<{foll_threshold} "
                    f"OR fiber<{PC_TRIGGER_FIBER_IOU})"
                )
                pc_coarse = shg_phase_correlation_register(ref_mip, mov_fd["mip"], ref_shape)
                if pc_coarse is not None:
                    pc_refined, pc_iou_b, pc_iou_a = refine_with_shg_mask_optimization(
                        ref_mip, mov_fd["mip"], pc_coarse, ref_shape,
                    )
                    pc_registered = warp_2d_image(mov_fd["mip"], pc_refined, ref_shape)
                    pc_shg = compute_shg_fiber_overlap(ref_mip, pc_registered)
                    pc_foll = compute_follicle_overlap(
                        ref_labels, ref_props, ref_centroids,
                        mov_fd["labels"], mov_fd["props"], mov_fd["centroids"],
                        pc_refined, ref_shape, max_dist=FINAL_MATCH_DIST_PX,
                    )
                    pc_rot, pc_disp = transform_summary(pc_refined, ref_shape)
                    pc_suspect = (abs(pc_rot) > PC_MAX_ROT_DEG
                                  or pc_disp > PC_MAX_CENTER_DISP_PX)
                    margin = PC_SUSPECT_FIBER_MARGIN if pc_suspect else 0.0
                    logger.info(
                        f"  {tp}: PC candidate — fiber IoU {pc_shg:.3f} "
                        f"(SHG-refine {pc_iou_b:.3f}->{pc_iou_a:.3f}), "
                        f"n_matched={pc_foll['n_matched']}/{n_mov}, "
                        f"rot={pc_rot:+.2f}° disp={pc_disp:.1f}px"
                        f"{' [SUSPECT]' if pc_suspect else ''}"
                    )
                    if pc_shg > shg_iou + margin:
                        verdict = "WINS (suspect, beat margin)" if pc_suspect else "WINS"
                        logger.info(
                            f"  {tp}: PC fallback {verdict} — "
                            f"fiber {shg_iou:.3f}->{pc_shg:.3f}, "
                            f"n_matched {foll_ov['n_matched']}->{pc_foll['n_matched']}"
                        )
                        transforms[tp] = pc_refined
                        # the local shift belonged to the transform just replaced
                        (reg_dir / f"{roi_key}_local_field_{tp}.npy").unlink(missing_ok=True)
                        # the same for its numbers. The phase correlation error belongs to the kept transform.
                        _superseded = {
                            "dense_refinement_superseded_by": "shg_phase_correlation_fallback",
                            "pc_shg_iou": round(float(pc_shg), 6),
                            "pc_suspect": bool(pc_suspect),
                        }
                        _prior = refinement_metrics_by_tp.get(tp) or {}
                        if "phase_corr_error" in _prior:
                            _superseded["phase_corr_error"] = _prior["phase_corr_error"]
                        refinement_metrics_by_tp[tp] = _superseded
                        registered_mips[tp] = pc_registered
                        registered_masks[tp] = warp_binary_mask(
                            mov_fd["mask"], pc_refined, ref_shape,
                        )
                        foll_ov = pc_foll
                        follicle_overlaps[tp] = foll_ov
                        shg_iou = pc_shg
                    else:
                        why = (f"suspect (rot/disp out of bounds) and "
                               f"didn't beat by margin {margin:.2f}"
                               if pc_suspect else "didn't improve fiber IoU")
                        logger.info(
                            f"  {tp}: PC fallback rejected — {why} "
                            f"({shg_iou:.3f} kept; PC had {pc_shg:.3f})"
                        )
                else:
                    logger.warning(f"  {tp}: PC fallback skipped (insufficient image signal)")

        registration_results[roi_key] = {
            "transforms": transforms,
            "registered_mips": registered_mips,
            "registered_masks": registered_masks,
            "follicle_overlaps": follicle_overlaps,
            "ref_shape": ref_shape,
            "ref_tp": ref_tp,
        }

        # QC picture: the registered visits on each other
        colors = plt.cm.tab10(np.linspace(0, 1, max(len(timepoints), 1)))
        fig, axes_qc = plt.subplots(1, 5, figsize=(35, 7))

        # 1: SHG
        composite = np.zeros((*ref_shape, 3), dtype=np.float32)
        for i, tp in enumerate(timepoints):
            if tp not in registered_mips:
                continue
            m = registered_mips[tp]
            m_norm = m / (np.percentile(m[m > 0], 99) + 1e-6) if m.max() > 0 else m
            for c in range(3):
                composite[:, :, c] += m_norm * colors[i, c]
        composite = np.clip(composite / max(composite.max(), 1e-6), 0, 1)
        axes_qc[0].imshow(composite)
        axes_qc[0].set_title(f"{roi_key}: registered SHG overlay")
        axes_qc[0].axis("off")

        # 2: follicles
        mask_overlay = np.zeros((*ref_shape, 3), dtype=np.float32)
        for i, tp in enumerate(timepoints):
            if tp not in registered_masks:
                continue
            for c in range(3):
                mask_overlay[:, :, c] += registered_masks[tp].astype(np.float32) * colors[i, c]
        mask_overlay = np.clip(mask_overlay, 0, 1)
        axes_qc[1].imshow(mask_overlay)
        axes_qc[1].set_title(f"{roi_key}: registered follicle masks overlay")
        axes_qc[1].axis("off")

        # 3: SHG fibers
        shg_binary_overlay = np.zeros((*ref_shape, 3), dtype=np.float32)
        for i, tp in enumerate(timepoints):
            if tp not in registered_mips:
                continue
            mip = registered_mips[tp]
            nz = mip[mip > 0]
            if nz.size < 100:
                continue
            thresh = threshold_otsu(nz)
            binary = (mip > thresh).astype(np.float32)
            for c in range(3):
                shg_binary_overlay[:, :, c] += binary * colors[i, c]
        shg_binary_overlay = np.clip(shg_binary_overlay, 0, 1)
        axes_qc[2].imshow(shg_binary_overlay)
        axes_qc[2].set_title(f"{roi_key}: registered SHG binary masks")
        axes_qc[2].axis("off")

        tp_labels = []
        shg_ious = []
        foll_mean_ious = []
        foll_match_counts = []
        for tp in timepoints:
            if tp not in registered_mips or tp == ref_tp:
                continue
            tp_labels.append(tp)
            shg_ious.append(compute_shg_fiber_overlap(ref_mip, registered_mips[tp]))
            fov = follicle_overlaps[tp]
            foll_mean_ious.append(fov["mean_iou"])
            foll_match_counts.append((fov["n_matched"], fov["n_ref"], fov["n_mov"]))

        # 4: overlap of the fibers
        if tp_labels:
            x = np.arange(len(tp_labels))
            w = 0.35
            bar_colors_shg = ["green" if v >= 0.4 else "orange" if v >= 0.2 else "red" for v in shg_ious]
            axes_qc[3].bar(x, shg_ious, w * 2, color=bar_colors_shg, edgecolor="black")
            for j in range(len(tp_labels)):
                axes_qc[3].text(j, shg_ious[j] + 0.01, f"{shg_ious[j]:.2f}",
                                ha="center", va="bottom", fontsize=8)
            axes_qc[3].set_xticks(x)
            axes_qc[3].set_xticklabels(tp_labels, rotation=45, ha="right")
            axes_qc[3].set_ylim(0, 1)
            axes_qc[3].set_ylabel("SHG Fiber IoU")
            axes_qc[3].set_title("SHG fiber overlap (IoU)")
        else:
            axes_qc[3].set_visible(False)

        # 5: overlap of the follicles
        if tp_labels:
            bar_colors_foll = ["green" if v >= 0.5 else "orange" if v >= 0.25 else "red" for v in foll_mean_ious]
            axes_qc[4].bar(x, foll_mean_ious, w * 2, color=bar_colors_foll, edgecolor="black")
            for j in range(len(tp_labels)):
                nm, nr, nmov = foll_match_counts[j]
                axes_qc[4].text(j, foll_mean_ious[j] + 0.02,
                                f"{nm}/{min(nr, nmov)} matched\nIoU={foll_mean_ious[j]:.0%}",
                                ha="center", va="bottom", fontsize=7)
            axes_qc[4].set_xticks(x)
            axes_qc[4].set_xticklabels(tp_labels, rotation=45, ha="right")
            axes_qc[4].set_ylim(0, 1.2)
            axes_qc[4].set_ylabel("Mean Follicle Mask IoU")
            axes_qc[4].set_title("Hair follicle overlap vs reference")
        else:
            axes_qc[4].set_visible(False)

        legend_labels = [tp for tp in timepoints if tp in registered_mips]
        for lbl in legend_labels:
            i = timepoints.index(lbl)
            axes_qc[0].plot([], [], "s", color=colors[i], label=lbl, markersize=10)
        axes_qc[0].legend(loc="upper right")
        fig.suptitle(f"{roi_key} \u2014 cross-timepoint registration QC", fontsize=12)
        plt.tight_layout()
        fig.savefig(str(reg_dir / f"{roi_key}_registration_qc.png"), dpi=150, bbox_inches="tight")
        plt.close(fig)

        reg_metrics = {"roi": roi_key, "ref_timepoint": ref_tp, "timepoints": {}}
        for j, tp in enumerate(tp_labels):
            fov = follicle_overlaps[tp]
            tf = transforms.get(tp)
            tf_rot, tf_disp = (transform_summary(tf, ref_shape)
                               if tf is not None else (0.0, 0.0))
            reg_metrics["timepoints"][tp] = {
                "shg_fiber_iou": round(shg_ious[j], 4),
                "follicle_n_ref": fov["n_ref"],
                "follicle_n_mov": fov["n_mov"],
                "follicle_n_matched": fov["n_matched"],
                "follicle_mean_iou": round(fov["mean_iou"], 4),
                "follicle_per_pair_iou": [round(v, 4) for v in fov["per_pair_iou"]],
                "transform_rotation_deg": round(tf_rot, 3),
                "transform_center_disp_px": round(tf_disp, 1),
            }
            _tp_refine = refinement_metrics_by_tp.get(tp)
            if _tp_refine:
                reg_metrics["timepoints"][tp].update(_tp_refine)
        ref_fov = follicle_overlaps.get(ref_tp)
        if ref_fov:
            reg_metrics["ref_follicle_count"] = ref_fov["n_ref"]
        metrics_path = reg_dir / f"{roi_key}_registration_metrics.json"
        metrics_path.write_text(json_mod.dumps(reg_metrics, indent=2), encoding="utf-8")
        logger.info(f"  Registration metrics saved: {metrics_path}")

    logger.info("Step 5 complete")
    return registration_results


# =============================================================================
# STEP 6 — THE REGION ALL VISITS SHARE
# =============================================================================

def follicle_exclusion(reg_masks, dilation_px):
    """The follicles of all visits (binary masks in the reference frame) after each is widened by dilation_px: left out of the analysis."""
    tps = list(reg_masks.keys())
    if not tps:
        return None
    ref_shape = next(iter(reg_masks.values())).shape
    se = disk(dilation_px)
    union = np.zeros(ref_shape, dtype=bool)
    for m in reg_masks.values():
        if m is not None and m.any():
            union |= binary_dilation(m, structure=se)
    return union


def run_step6_cropping(
    registration_results: dict,
    follicle_data: dict,
    roi_mapping: dict,
    timepoints: list,
    output_dir: Path,
):
    """Step 6: warp every visit into the reference frame, and crop to the region all visits share."""
    logger.info("=" * 60)
    logger.info("Step 6: Common region cropping")
    logger.info("=" * 60)

    ij_meta_zcyx = {"spacing": DZ_UM, "unit": "um", "axes": "ZCYX"}
    ij_meta_zyx = {"spacing": DZ_UM, "unit": "um", "axes": "ZYX"}
    resolution = (1.0 / DXY_UM, 1.0 / DXY_UM)

    for roi_key in sorted(registration_results):
        logger.info(f"\n=== Common region: {roi_key} ===")
        rr = registration_results[roi_key]
        ref_shape = rr["ref_shape"]
        ref_tp = rr.get("ref_tp", REF_TP)
        transforms = rr["transforms"]
        reg_mips = rr["registered_mips"]
        reg_masks = rr["registered_masks"]

        reg_dir = output_dir / roi_key / "registered"
        reg_dir.mkdir(parents=True, exist_ok=True)

        # A field that is already cropped stays as it is (--overwrite crops it again from the start).
        _existing_ci_path = reg_dir / f"{roi_key}_crop_info.json"
        if not OVERWRITE and _existing_ci_path.exists():
            try:
                _existing_style = json_mod.load(open(_existing_ci_path)).get("crop_style")
            except Exception:
                _existing_style = None
            if _existing_style == "wedgefree_fullframe":
                logger.info(f"  [SKIP] {roi_key}: already cropped")
                continue


        # 1) Common overlap
        common_valid = np.ones(ref_shape, dtype=bool)
        for tp, mip in reg_mips.items():
            common_valid &= mip > 0

        # 2) The follicles of all visits with their margin
        dilation_px = FOLLICLE_DILATION_PX
        follicle_union = follicle_exclusion(reg_masks, dilation_px)

        # 3) The shared rectangle without the follicles
        valid_ife, rect_mask, (rect_r0, rect_c0, rect_h, rect_w) = rect_bounded_valid_ife(
            common_valid, follicle_union)
        logger.info(
            f"  Common overlap: {common_valid.mean():.1%}, "
            f"Follicle union: {follicle_union.mean():.1%}, "
            f"Inscribed rect: {rect_h}x{rect_w} px @({rect_r0},{rect_c0}), "
            f"Valid IFE: {valid_ife.mean():.1%}"
        )

        # 4) Its masks
        Yr, Xr = ref_shape
        common_valid_frac = float(common_valid.mean())
        follicle_union_frac = float(follicle_union.mean())
        valid_ife_frac = float(valid_ife.mean())
        valid_ife_area_um2 = float(valid_ife.sum()) * DXY_UM * DXY_UM
        if valid_ife.sum() == 0:
            logger.error(f"  Empty valid_ife for {roi_key}! Skipping.")
            continue
        logger.info(f"  Region: {valid_ife_area_um2:.0f} um^2 "
                    f"({valid_ife_frac:.1%} of FOV)")
        ife_mask_path = reg_dir / f"{roi_key}_valid_ife.npz"
        np.savez_compressed(str(ife_mask_path),
                            valid_ife=valid_ife.astype(bool),
                            common_valid=common_valid.astype(bool),
                            follicle_union=follicle_union.astype(bool),
                            rect_mask=rect_mask.astype(bool),
                            rect_bounds=np.asarray([rect_r0, rect_c0, rect_h, rect_w], dtype=np.int64),
                            ref_shape=np.asarray(ref_shape, dtype=np.int64),
                            follicle_dilation_px=np.int64(dilation_px))
        logger.info(f"  Saved keep-mask: {ife_mask_path.name}")

        # 5) Crop and warp
        crop_info = {
            "roi": roi_key,
            "crop_style": "full_fov_rect_valid_ife",
            "ref_timepoint": ref_tp,
            "ref_shape": [int(ref_shape[0]), int(ref_shape[1])],
            "valid_ife_area_um2": valid_ife_area_um2,
            "valid_ife_frac": valid_ife_frac,
            "common_valid_frac": common_valid_frac,
            "follicle_union_frac": follicle_union_frac,
            "follicle_dilation_px": int(dilation_px),
            "rect_row_start": int(rect_r0),
            "rect_col_start": int(rect_c0),
            "rect_height": int(rect_h),
            "rect_width": int(rect_w),
            "exclusion_mask_path": ife_mask_path.name,
            "transforms": {},
        }

        for tp in timepoints:
            if tp not in roi_mapping[roi_key] or tp not in transforms:
                continue
            info = roi_mapping[roi_key][tp]
            out_dir = output_dir / roi_key / tp
            stem = f"{info['date_prefix']}_{info['timestamp']}_{tp}"
            flat_path = _flat_path(out_dir, stem)
            flat_mask_path = _flat_mask_path(out_dir, stem)
            matched_mask_path = out_dir / f"{stem}_flat_refined_matched_nucleus_masks.tif"
            crop_path = reg_dir / f"{roi_key}_crop_{tp}.tif"
            existing_crop = resolve_crop_tif(reg_dir, roi_key, tp)

            if existing_crop is not None and matched_mask_path.exists() and not OVERWRITE:
                logger.info(f"  [CROP SKIP] {existing_crop.name}")
                p = transforms[tp].params
                rot_deg = float(np.degrees(np.arctan2(p[1, 0], p[0, 0])))
                crop_info["transforms"][tp] = {
                    "rotation_deg": rot_deg,
                    "translation_xy": [float(transforms[tp].translation[0]),
                                       float(transforms[tp].translation[1])],
                    "matrix": [[float(v) for v in row] for row in transforms[tp].params],
                    "transform_class": type(transforms[tp]).__name__,
                }
                _lf_skip = reg_dir / f"{roi_key}_local_field_{tp}.npy"
                if _lf_skip.exists():
                    crop_info["transforms"][tp]["has_local_field"] = True
                    crop_info["transforms"][tp]["local_field_path"] = _lf_skip.name
                continue

            if not flat_path.exists():
                logger.warning(f"  [MISSING flat] {flat_path}")
                continue

            flat_vol = tiff.imread(str(flat_path))
            if flat_vol.ndim == 3:
                Zf = flat_vol.shape[0] // N_CHANNELS
                flat_vol = flat_vol.reshape(Zf, N_CHANNELS, *flat_vol.shape[1:])
            with tiff.TiffFile(str(flat_path)) as tf:
                axes_tag = tf.series[0].axes if tf.series else None
            if flat_vol.ndim == 4 and axes_tag:
                flat_vol = reorder_to_ZCYX(flat_vol, axes_tag)
            Zf, Cf, Yf, Xf = flat_vol.shape

            # transform and local shift in one map
            _lf_path = reg_dir / f"{roi_key}_local_field_{tp}.npy"
            _local_field = np.load(_lf_path) if _lf_path.exists() else None
            _coord_map = compose_coordinate_map(transforms[tp], _local_field, ref_shape)

            crop_vol = np.zeros((Zf, Cf, Yr, Xr), dtype=flat_vol.dtype)
            for z_i in range(Zf):
                for c_i in range(Cf):
                    crop_vol[z_i, c_i] = warp_with_coord_map(
                        flat_vol[z_i, c_i], _coord_map)

            atomic_tiff_write(crop_path, crop_vol, imagej=True, bigtiff=True,
                             resolution=resolution, metadata=ij_meta_zcyx)
            logger.info(f"  Saved crop: {crop_path.name}  shape={crop_vol.shape}")

            # a cropped stack of an earlier run would be read instead of this one
            for _stale in reg_dir.glob(f"{roi_key}_crop_{tp}_*.tif"):
                try:
                    _stale.unlink()
                except OSError:
                    pass

            # the masks by nearest neighbor: the labels stay
            if flat_mask_path.exists():
                flat_mask = tiff.imread(str(flat_mask_path))
                if flat_mask.ndim > 3:
                    flat_mask = flat_mask[:, 0] if flat_mask.shape[1] < flat_mask.shape[0] else flat_mask[0]
                if flat_mask.ndim == 3:
                    z_mask = flat_mask.shape[0]
                    z_use = min(Zf, z_mask)
                    crop_mask_labels = np.zeros((Zf, Yr, Xr), dtype=np.uint16)
                    for z_i in range(z_use):
                        warped_mask = warp_with_coord_map(
                            flat_mask[z_i].astype(np.int32), _coord_map)
                        crop_mask_labels[z_i] = np.clip(
                            warped_mask, 0, np.iinfo(np.uint16).max).astype(np.uint16)
                    atomic_tiff_write(matched_mask_path, crop_mask_labels, imagej=True,
                                      bigtiff=True, resolution=resolution, metadata=ij_meta_zyx)
                    logger.info(f"  Saved matched masks: {matched_mask_path.name}")
                    del crop_mask_labels
                del flat_mask
            else:
                logger.warning(f"  [MISSING flattened masks] {flat_mask_path}")

            p = transforms[tp].params
            rot_deg = float(np.degrees(np.arctan2(p[1, 0], p[0, 0])))
            crop_info["transforms"][tp] = {
                "rotation_deg": rot_deg,
                "translation_xy": [float(transforms[tp].translation[0]),
                                   float(transforms[tp].translation[1])],
                "matrix": [[float(v) for v in row] for row in transforms[tp].params],
                "transform_class": type(transforms[tp]).__name__,
            }
            if _local_field is not None:
                crop_info["transforms"][tp]["has_local_field"] = True
                crop_info["transforms"][tp]["local_field_path"] = _lf_path.name
            del flat_vol, crop_vol; gc.collect()

        info_path = reg_dir / f"{roi_key}_crop_info.json"
        with open(info_path, "w") as f:
            json_mod.dump(crop_info, f, indent=2)
        logger.info(f"  Saved: {info_path.name}")

        # Crop everything to the rectangle all visits share.
        _wf_status, _wf_info = crop_to_shared_rectangle(output_dir / roi_key, roi_key, timepoints)
        logger.info(f"  Cropped to the shared rectangle: {_wf_status} {_wf_info or ''}")

        # QC picture: the region kept (cyan) and the follicles (red)
        fig, ax_qc = plt.subplots(1, 1, figsize=(8, 8))

        ref_mip = reg_mips.get(ref_tp)
        if ref_mip is not None:
            vmax = np.percentile(ref_mip[ref_mip > 0], 99) if ref_mip.max() > 0 else 1
            ax_qc.imshow(ref_mip, cmap="gray", vmin=0, vmax=vmax)
        ax_qc.contour(follicle_union, colors="red", linewidths=1.0, alpha=0.7)
        ax_qc.contour(valid_ife, colors="cyan", linewidths=0.5, alpha=0.5)
        ax_qc.set_title(
            f"{roi_key}: region kept and follicles "
            f"({valid_ife_frac:.0%} of FOV, {valid_ife_area_um2:.0f} um\u00b2)"
        )
        ax_qc.axis("off")
        ax_qc.legend(
            handles=[
                mpatches.Patch(edgecolor="cyan", facecolor="none", label="valid_ife (kept)"),
                mpatches.Patch(edgecolor="red", facecolor="none", label="follicle (excluded)"),
            ],
            fontsize=10,
        )
        fig.suptitle(f"{roi_key}: the region kept", fontsize=12)
        plt.tight_layout()
        qc_path = reg_dir / f"{roi_key}_qc_overlay.png"
        fig.savefig(str(qc_path), dpi=150, bbox_inches="tight")
        plt.close(fig)
        logger.info(f"  Saved QC: {qc_path.name}")

        # QC: cropped SHG MIP across visits
        n_crops = sum(
            1 for tp in timepoints
            if resolve_crop_tif(reg_dir, roi_key, tp) is not None
        )
        if n_crops > 0:
            fig, axes_qc = plt.subplots(1, n_crops, figsize=(5 * n_crops, 5))
            if n_crops == 1:
                axes_qc = [axes_qc]
            idx = 0
            for tp in timepoints:
                crop_path = resolve_crop_tif(reg_dir, roi_key, tp)
                if crop_path is None:
                    continue
                crop = tiff.imread(str(crop_path))
                if crop.ndim == 3:
                    Zc = crop.shape[0] // N_CHANNELS
                    crop = crop.reshape(Zc, N_CHANNELS, *crop.shape[1:])
                mip_shg = crop[:, CH_SHG].max(axis=0) if crop.ndim == 4 else crop.max(axis=0)
                vmin = 0
                vmax = np.percentile(mip_shg[mip_shg > 0], 99) if (mip_shg > 0).any() else 1
                axes_qc[idx].imshow(mip_shg, cmap="gray", vmin=vmin, vmax=vmax)
                axes_qc[idx].set_title(f"{tp}")
                axes_qc[idx].axis("off")
                idx += 1
            fig.suptitle(f"{roi_key}: cropped SHG MIP across timepoints", fontsize=12)
            plt.tight_layout()
            fig.savefig(str(reg_dir / f"{roi_key}_cropped_mip_qc.png"), dpi=150, bbox_inches="tight")
            plt.close(fig)

    logger.info("Step 6 complete")


# =============================================================================
# STEP 7 — THE NUCLEI KEPT AND THEIR TABLES
# =============================================================================

def _extract_measurement_zyx(vol: np.ndarray, ch_index: int) -> np.ndarray:
    """One channel of a stack as (Z, Y, X)."""
    arr = vol
    if arr.ndim == 5:
        arr = arr[0]
    if arr.ndim == 3:
        return arr.astype(np.float32, copy=False)
    if arr.ndim != 4:
        raise ValueError(f"Unsupported shape {arr.shape}")
    if arr.shape[1] <= 8:
        zcyx = arr
    elif arr.shape[0] <= 8:
        zcyx = np.moveaxis(arr, 0, 1)
    else:
        zcyx = arr
    ch = int(np.clip(ch_index, 0, zcyx.shape[1] - 1))
    return zcyx[:, ch].astype(np.float32, copy=False)


def build_label_peak_lookup(mask_zyx, meas_zyx, labels):
    """{label: (z, y, x, value)} of the brightest voxel of every nucleus."""
    labels_arr = np.array(sorted(labels), dtype=np.int32)
    member_mask = np.isin(mask_zyx, labels_arr)
    zz, yy, xx = np.where(member_mask)
    if zz.size == 0:
        return {}
    vox_labels = mask_zyx[zz, yy, xx]
    vox_vals = meas_zyx[zz, yy, xx]
    order = np.argsort(vox_labels, kind="mergesort")
    vox_labels_s = vox_labels[order]
    vox_vals_s = vox_vals[order]
    zz_s, yy_s, xx_s = zz[order], yy[order], xx[order]
    breaks = np.flatnonzero(np.diff(vox_labels_s)) + 1
    lab_chunks = np.split(vox_labels_s, breaks)
    val_chunks = np.split(vox_vals_s, breaks)
    z_chunks = np.split(zz_s, breaks)
    y_chunks = np.split(yy_s, breaks)
    x_chunks = np.split(xx_s, breaks)
    lookup = {}
    for lc, vc, zc, yc, xc in zip(lab_chunks, val_chunks, z_chunks, y_chunks, x_chunks):
        j = int(np.argmax(vc))
        lookup[int(lc[0])] = (float(zc[j]), float(yc[j]), float(xc[j]), float(vc[j]))
    return lookup


def stamp_exclusion_reason_flags(props, rect_mask, follicle_union):
    """Where every nucleus's center lies: in_rect (inside the shared rectangle), in_hf (inside a follicle or its margin), in_valid_ife
    (in the first and not in the second)."""
    props = props.copy()
    cy = np.rint(props["centroid-1"].values).astype(int)
    cx = np.rint(props["centroid-2"].values).astype(int)

    def _member(mask):
        if mask is None:
            return np.ones(len(props), dtype=bool)
        yy = np.clip(cy, 0, mask.shape[0] - 1)
        xx = np.clip(cx, 0, mask.shape[1] - 1)
        return mask[yy, xx]

    props["in_rect"] = _member(rect_mask)
    props["in_hf"]   = _member(follicle_union) if follicle_union is not None else False
    props["in_valid_ife"] = props["in_rect"] & ~props["in_hf"]
    return props


def _apply_valid_ife_keep(props, valid_ife, lo, hi):
    """The nuclei kept: center inside valid_ife (the interfollicular region all visits share, step 6), above the collagen, not cut by
    the top or bottom of the stack, and with a volume within [lo, hi] both as a whole (step 3) and inside the shared region.
    """
    props = props.copy()
    cy = np.rint(props["centroid-1"].values).astype(int).clip(0, valid_ife.shape[0] - 1)
    cx = np.rint(props["centroid-2"].values).astype(int).clip(0, valid_ife.shape[1] - 1)
    props["in_valid_ife"] = valid_ife[cy, cx]
    gate = (props["_warped_volume_um3"].between(lo, hi)
            & props["_native_volume_um3"].between(lo, hi)
            & props["in_valid_ife"] & (~props["too_deep"]))
    for zcol in ("touch_z_top", "touch_z_bottom"):
        if zcol in props.columns:
            gate &= ~props[zcol]
    return props[gate].copy()


def filter_mask_labels_matched(
    mask_zyx: np.ndarray,
    z_bm_slice: float,
    valid_ife: np.ndarray,
    rect_mask: np.ndarray,
    follicle_union: np.ndarray,
    *,
    native_volume_um3: Mapping,
):
    """Measure the nuclei of a cropped mask (Z, Y, X) and choose the ones kept (_apply_valid_ife_keep).

    z_bm_slice: the slice of the collagen in the flattened stack. native_volume_um3: {label: volume of the whole nucleus in um3}
    from step 3's table. Read only when the mask holds a nucleus. A nucleus without a volume there stops the run.
    Returns (all nuclei, kept nuclei, their labels, all nuclei with every measured column).
    """
    _mask_yx = mask_zyx.shape[1:]
    for _nm, _m2d in (("valid_ife", valid_ife), ("rect_mask", rect_mask),
                      ("follicle_union", follicle_union)):
        if _m2d is not None and tuple(_m2d.shape) != tuple(_mask_yx):
            raise ValueError(f"{_nm} shape {tuple(_m2d.shape)} is not the mask's {tuple(_mask_yx)}")
    required_cols = [
        "label", "area", "volume_um3",
        "centroid-0", "centroid-1", "centroid-2",
        "nuc_z_min_vox", "nuc_z_max_vox",
        "distance_above_collagen_um", "kde_mode_um",
        "touch_border", "touch_border_faces", "too_deep",
        "in_rect", "in_hf", "in_valid_ife",
        "sphericity", "aspect_ratio", "pc2_sd_um",
        "tilt_angle_deg", "solidity",
        "collagen_surface_variant",
        "depth_calculation",
    ]
    props = pd.DataFrame(regionprops_table(mask_zyx, properties=("label", "area", "centroid", "bbox")))
    if props.empty:
        empty = pd.DataFrame(columns=required_cols)
        return empty, empty.copy(), set(), empty.copy()
    props["nuc_z_min_vox"] = props["bbox-0"].astype(np.float32)
    props["nuc_y_min_vox"] = props["bbox-1"].astype(np.float32)
    props["nuc_x_min_vox"] = props["bbox-2"].astype(np.float32)
    props["nuc_z_max_vox"] = props["bbox-3"].astype(np.float32)
    props["nuc_y_max_vox"] = props["bbox-4"].astype(np.float32)
    props["nuc_x_max_vox"] = props["bbox-5"].astype(np.float32)
    props["collagen_surface_variant"] = COLLAGEN_SURFACE
    vox2um3 = DXY_UM * DXY_UM * DZ_UM

    # Two volumes decide: the one inside the shared region (a nucleus mostly outside it leaves a small piece) and the one of
    # the whole nucleus (from step 3 by label).
    props["_warped_volume_um3"] = props["area"] * vox2um3
    props["volume_um3"] = props["area"] * vox2um3
    _native_vol = dict(native_volume_um3)
    _no_native_row = sorted({int(lab) for lab in props["label"]} - set(_native_vol))
    if _no_native_row:
        raise MissingNativeStatsError(
            f"{len(_no_native_row)} of {len(props)} nuclei have no row in step 3's table (first {_no_native_row[:10]})")
    props["_native_volume_um3"] = pd.array(
        [_native_vol[int(lab)] for lab in props["label"]], dtype="Float64",
    ).to_numpy(dtype=float, na_value=np.nan)

    morpho = shape_features(mask_zyx, props["label"].values)
    props = props.merge(morpho, on="label", how="left")

    cz = props["centroid-0"]
    z_bottom = float(z_bm_slice)
    if not np.isfinite(z_bottom):
        raise ValueError("no height of the collagen")
    # Distance from the collagen (um): after flattening the collagen lies at one height in the whole field. Follicle cells can lie
    # below it.
    props["distance_above_collagen_um"] = np.nan
    props["kde_mode_um"] = np.nan
    props["too_deep"] = False
    props["depth_calculation"] = "scalar_median_flattened_bm"
    if len(props) > 0 and np.isfinite(z_bottom):
        distance_above_collagen_um = ((z_bottom - cz) * DZ_UM).values

        props["distance_above_collagen_um"] = distance_above_collagen_um
        props["too_deep"] = distance_above_collagen_um < 0

        # the most common height for the log
        if len(distance_above_collagen_um) > 1 and len(np.unique(distance_above_collagen_um)) > 1:
            grid = np.linspace(distance_above_collagen_um.min(), distance_above_collagen_um.max(), 1000)
            kde = gaussian_kde(distance_above_collagen_um)
            mode_z = grid[np.argmax(kde(grid))]
        else:
            mode_z = float(distance_above_collagen_um[0]) if len(distance_above_collagen_um) == 1 else 0.0
        props["kde_mode_um"] = mode_z
        n_negative = int((distance_above_collagen_um < 0).sum())
        logger.info(
            f"collagen-referenced distance_above_collagen_um: mode={mode_z:.2f} um, "
            f"{n_negative}/{len(distance_above_collagen_um)} cells below collagen"
        )
    # the faces of the stack it touches
    z_top_set = set(np.unique(mask_zyx[0, :, :])) - {0}
    y_min_set = set(np.unique(mask_zyx[:, 0, :])) - {0}
    y_max_set = set(np.unique(mask_zyx[:, -1, :])) - {0}
    x_min_set = set(np.unique(mask_zyx[:, :, 0])) - {0}
    x_max_set = set(np.unique(mask_zyx[:, :, -1])) - {0}
    zm = mask_zyx.shape[0]
    bottom_slices = []
    if zm >= 1:
        bottom_slices.append(set(np.unique(mask_zyx[-1, :, :])) - {0})
    if zm >= 2:
        bottom_slices.append(set(np.unique(mask_zyx[-2, :, :])) - {0})
    cnt = Counter()
    for s in bottom_slices:
        cnt.update(s)
    z_bottom_multi_set = {lab for lab, c in cnt.items() if c >= 2}
    props["touch_z_top"] = props["label"].isin(z_top_set)
    props["touch_z_bottom"] = props["label"].isin(z_bottom_multi_set)
    props["touch_y_min"] = props["label"].isin(y_min_set)
    props["touch_y_max"] = props["label"].isin(y_max_set)
    props["touch_x_min"] = props["label"].isin(x_min_set)
    props["touch_x_max"] = props["label"].isin(x_max_set)
    props["touch_border"] = props[["touch_z_top","touch_z_bottom","touch_y_min","touch_y_max","touch_x_min","touch_x_max"]].any(axis=1)
    _face_cols = ["touch_z_top","touch_z_bottom","touch_y_min","touch_y_max","touch_x_min","touch_x_max"]
    _face_names = ["z_top","z_bottom","y_min","y_max","x_min","x_max"]
    parts = [np.where(props[c], n, "") for c, n in zip(_face_cols, _face_names)]
    props["touch_border_faces"] = pd.Series(
        ["; ".join(p for p in row if p) for row in zip(*parts)], index=props.index,
    )
    props = stamp_exclusion_reason_flags(props, rect_mask, follicle_union)
    keep_df = _apply_valid_ife_keep(props, valid_ife, FILTER_THR_UM3_LO, FILTER_THR_UM3_HI)
    keep_labels = set(map(int, keep_df["label"]))
    props_out = props[required_cols].copy()
    keep_out = keep_df[required_cols].copy()
    return props_out, keep_out, keep_labels, props.copy()


STEP7_FAILURE_EXIT = 3        # exit code: step 7 failed for at least one field and visit


class _NativeCommitForKey(Mapping):
    """Step 3's table of one field and visit (read when first used): {label: volume of the whole nucleus in um3}.

    commit() returns the table and its manifest, so that the nuclei are chosen and the table is written from the same data."""

    def __init__(self, key, root):
        self._key = key
        self._root = Path(root)
        self._commit = None
        self._volume = None

    def commit(self):
        if self._commit is None:
            try:
                native_df, native_man = cell_stats.loader.load_commit(
                    schema.PRODUCT_NATIVE, self._key, self._root, statuses=schema.NATIVE_LOADABLE_STATUSES)
            except cell_stats.loader.NoValidCommit as exc:
                raise MissingNativeStatsError(f"{self._key}: no table of step 3 ({exc})") from exc
            self._volume = {int(lab): vol for lab, vol in
                            zip(native_df["label"], native_df["native_volume_um3"])}
            self._commit = (native_df, native_man)
        return self._commit

    def _volumes(self):
        self.commit()
        return self._volume

    def __getitem__(self, label):
        return self._volumes()[int(label)]

    def __iter__(self):
        return iter(self._volumes())

    def __len__(self):
        return len(self._volumes())


def _run_step7_one_key(roi_key, tp, info, output_dir):
    """Step 7 for one field and visit: choose the nuclei, save their masks and write their table."""
    out_dir = output_dir / roi_key / tp
    stem = f"{info['date_prefix']}_{info['timestamp']}_{tp}"
    mask_path = out_dir / f"{stem}_flat_refined_matched_nucleus_masks.tif"
    mask_out = mask_path.with_name(f"{mask_path.stem}_filtered.tif")
    if not mask_path.exists():
        logger.warning(f"[MISSING] {mask_path.name}")
        return
    if mask_out.exists() and not OVERWRITE:
        logger.info(f"[FILTER SKIP] {mask_out.name}")
        return

    mask = tiff.imread(str(mask_path))
    if mask.ndim > 3:
        mask = mask[:, 0] if mask.shape[1] < mask.shape[0] else mask[0]
    if mask.ndim != 3:
        logger.warning(f"[WARN] Non-3D mask: {mask_path.name} shape={mask.shape}")
        return
    mask_i32 = mask.astype(np.int32, copy=False)

    # The collagen's slice in the flattened stack: the median height rounded as the flattening rounds it.
    z_bm_slice = float(np.round(np.median(np.load(str(_surface_path(out_dir, stem))))))

    # the region all visits share, and what was left out of it (step 6)
    ife_npz = out_dir.parent / "registered" / f"{roi_key}_valid_ife.npz"
    _ife = np.load(str(ife_npz))
    _native = _NativeCommitForKey((ANIMAL, roi_key, tp), output_dir)
    props_out, keep_out, keep_labels, props_full = filter_mask_labels_matched(
        mask_i32,
        z_bm_slice=z_bm_slice,
        valid_ife=_ife["valid_ife"],
        rect_mask=_ife["rect_mask"],
        follicle_union=_ife["follicle_union"],
        native_volume_um3=_native,
    )

    filtered_mask = np.where(np.isin(mask_i32, list(keep_labels)), mask_i32, 0).astype(np.uint16)
    atomic_tiff_write(mask_out, filtered_mask, compression="zlib")

    # The brightest voxel of every nucleus in the cropped stack
    roi_dir = out_dir.parent
    crop_tif = resolve_crop_tif(roi_dir / "registered", roi_key, tp)
    coord_lookup = {}
    _all_matched_labels = set(map(int, props_full["label"])) if len(props_full) else set()
    if crop_tif is not None and _all_matched_labels:
        try:
            meas_arr = tiff.imread(str(crop_tif))
            meas_zyx = _extract_measurement_zyx(meas_arr, CH_MCP)
            if meas_zyx.shape == mask_i32.shape:
                coord_lookup = build_label_peak_lookup(mask_i32, meas_zyx, _all_matched_labels)
        except Exception as e:
            logger.warning(f"  Failed to build coord lookup: {e}")

    _key = (ANIMAL, roi_key, tp)
    if props_full.empty:
        publish.write_failure(schema.PRODUCT_MATCHED, _key, status=schema.STATUS_NO_MATCHED_CELLS,
                              reason="matched mask has zero labeled cells", root=Path(output_dir))
    else:
        # complete only if every nucleus has its brightest voxel
        _complete = {int(x) for x in props_full["label"]}.issubset(set(coord_lookup))
        native_df, _native_man = _native.commit()
        matched_df = cell_stats.assemble.build_matched_stats(
            _key, matched_props=props_full, native_stats=native_df,
            lo=FILTER_THR_UM3_LO, hi=FILTER_THR_UM3_HI, keep_labels=keep_labels,
            coord_lookup=coord_lookup)
        _file = lambda p: ({"path": str(p), "hash": cell_stats.integrity.fingerprint_file(p)}    # noqa: E731
                           if p is not None and Path(p).exists() else "absent")
        publish.write_shard(
            schema.PRODUCT_MATCHED, _key, matched_df,
            status=schema.STATUS_SUCCESS if _complete else schema.STATUS_PARTIAL_ENRICHMENT,
            input_fingerprints={
                "matched_mask_file": _file(mask_path),
                "valid_ife_file": _file(ife_npz),
                "crop_tif_file": _file(crop_tif),
                "z_bm_slice": cell_stats.integrity.fingerprint_scalar(z_bm_slice),
                "filter_thr_um3_lo": cell_stats.integrity.fingerprint_scalar(FILTER_THR_UM3_LO),
                "filter_thr_um3_hi": cell_stats.integrity.fingerprint_scalar(FILTER_THR_UM3_HI),
                "native_rows_hash": cell_stats.integrity.canonical_frame_hash(native_df),
                "native_status": _native_man.status,
                "native_attempt_id": _native_man.attempt_id,
                "native_generation_fence": int(_native_man.generation_fence),
                "matched_selection_predicates": ",".join(schema.MATCHED_SELECTION_PREDICATES),
            }, root=Path(output_dir))

    logger.info(
        f"  [SAVE] {roi_key}/{tp}: kept {len(keep_labels)}/{len(props_out)} cells"
    )


def run_step7_filtering(
    roi_mapping: dict,
    timepoints: list,
    output_dir: Path,
):
    """Step 7 for every field and visit. One that fails is recorded and the others go on. Returns the failed ones."""
    logger.info("=" * 60)
    logger.info("Step 7: Matched-region filtering")
    logger.info("=" * 60)

    failed_keys = []
    for roi_key in sorted(roi_mapping):
        for tp in timepoints:
            if tp not in roi_mapping[roi_key]:
                continue
            info = roi_mapping[roi_key][tp]
            try:
                _run_step7_one_key(roi_key, tp, info, output_dir)
            except Exception as exc:
                logger.error(f"  [STEP 7 FAILED] {roi_key}/{tp}: {type(exc).__name__}: {exc}", exc_info=True)
                publish.write_failure(schema.PRODUCT_MATCHED, (ANIMAL, roi_key, tp), status=schema.STATUS_FAILED_SELECTION,
                                      reason=f"{type(exc).__name__}: {exc}", root=output_dir)
                failed_keys.append((roi_key, tp))
                continue

    logger.info("Step 7 complete")
    return failed_keys


# =============================================================================
# RUN
# =============================================================================

def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root_dir", "-r", type=Path, required=True,
                        help="Folder of one mouse with one folder per visit")
    parser.add_argument("--output_dir", "-o", type=Path, default=None,
                        help="Output directory (default: ROOT_DIR/hpc_analysis)")
    parser.add_argument("--timepoints", "-t", nargs="+",
                        default=["preinduce", "0h", "12h", "24h", "D3", "D7", "168h"],
                        help="Visits: the folder names")
    parser.add_argument("--model_dir", "-m", type=Path, default=MODEL_DIR,
                        help="Path to Cellpose model directory")
    parser.add_argument("--steps", "-s", nargs="+", type=int, default=None,
                        help="Which steps to run (default: 1 2 3 in phase 1, 4 5 6 7 in phase 2)")
    parser.add_argument("--phase", "-p", type=int, required=True, choices=[1, 2],
                        help="Pipeline phase to run: 1 (GPU, steps 1-3) or 2 (CPU, steps 4-7)")
    parser.add_argument("--overwrite", "-f", action="store_true",
                        help="Overwrite existing outputs")
    parser.add_argument("--all_timepoints", nargs="+", default=None,
                        help="All visits of the mouse, so that the fields are numbered alike in every phase 1 run "
                             "(default: --timepoints)")
    parser.add_argument("--reporter", choices=REPORTERS, default="transcription",
                        help="What the reporter shows. Transcription sites are called for 'transcription' (MS2/MCP) only")
    parser.add_argument("--animal_name", default=None,
                        help="The mouse's name in the tables (default: the name of --root_dir)")
    parser.add_argument("--force_transforms_json", type=str, default=None,
                        help="Registrations set manually (step 5): a json file {field: {visit: {rotation_deg, "
                             "translation_xy: [tx, ty]}}}")
    return parser.parse_args()


def main_phase1(args):
    """Phase 1: steps 1-3 for one visit after the other."""
    global OVERWRITE
    OVERWRITE = args.overwrite
    root_dir = args.root_dir
    timepoints = args.timepoints

    steps = set(args.steps) if args.steps else {1, 2, 3}

    if not root_dir.is_dir():
        logger.error(f"Root directory not found: {root_dir}")
        sys.exit(1)

    output_dir = args.output_dir or root_dir / "hpc_analysis"
    output_dir.mkdir(parents=True, exist_ok=True)

    discovery_tps = args.all_timepoints if args.all_timepoints else timepoints

    logger.info(f"Root directory: {root_dir}")
    logger.info(f"Output directory: {output_dir}")
    logger.info(f"Timepoints (process): {timepoints}")
    if args.all_timepoints:
        logger.info(f"Timepoints (discovery): {discovery_tps}")
    logger.info(f"Steps (phase 1): {sorted(steps)}")
    record_settings(args, phase=1, output_dir=output_dir, steps=steps)

    if has_region_layout(root_dir):
        # the regions are found in the outputs when the raw stacks are no longer there
        roi_mapping = discover_region_roi_mapping(root_dir, discovery_tps, fallback_root=output_dir)
        logger.info(f"[REGION MODE] ablation layout — regions as ROIs: {sorted(roi_mapping)}")
    else:
        roi_mapping = discover_roi_mapping(root_dir, discovery_tps)
    if not roi_mapping:
        logger.info("No ROIs discovered for this timepoint/animal — nothing to do.")
        sys.exit(0)

    my_items = [(r, tp, info) for r, tp, info in collect_work_items(discovery_tps, roi_mapping) if tp in set(timepoints)]
    logger.info(f"Fields and visits: {len(my_items)}")

    if 1 in steps:
        run_step1_assembly(root_dir, output_dir, timepoints, roi_mapping, work_items=my_items)

    # The nuclei are segmented twice: on the raw stack to find the floor of the epidermis and on the flattened stack to measure.
    if 2 in steps:
        run_step2_segmentation(output_dir, timepoints, roi_mapping, args.model_dir, work_items=my_items)
    if 3 in steps:
        run_step3_flattening(output_dir, timepoints, roi_mapping, work_items=my_items, do_flatten=True, do_analysis=False)
    if 2 in steps:
        run_step2_segmentation(output_dir, timepoints, roi_mapping, args.model_dir, work_items=my_items, on_flat=True)
    if 3 in steps:
        run_step3_flattening(output_dir, timepoints, roi_mapping, work_items=my_items, do_flatten=False, do_analysis=True)

    logger.info("=" * 60)
    logger.info("Phase 1 complete!")
    logger.info("=" * 60)


def main_phase2(args):
    """Phase 2: steps 4-7 for all visits of one mouse."""
    global OVERWRITE, FORCE_TRANSFORMS_OVERRIDE
    OVERWRITE = args.overwrite
    if args.force_transforms_json is not None:
        ov_path = Path(args.force_transforms_json)
        if not ov_path.is_file():
            logger.error(f"--force_transforms_json path not found: {ov_path}")
            sys.exit(1)
        with open(ov_path) as f:
            FORCE_TRANSFORMS_OVERRIDE = {lab_name(k) if k.startswith("field") else k: v for k, v in json_mod.load(f).items()}
        logger.info(
            f"Loaded {sum(len(v) for v in FORCE_TRANSFORMS_OVERRIDE.values())} "
            f"transform override(s) from {ov_path}"
        )
    root_dir = args.root_dir
    timepoints = args.timepoints

    _region_mode = has_region_layout(root_dir)
    global REF_TP
    if _region_mode:
        # ablation fields: the visits as given. The first one is the reference
        REF_TP = None
        logger.info(f"[REGION MODE] ablation layout — using requested timepoints "
                    f"{timepoints}; reference = first-available")
    else:
        scheme_name, detected_tps, detected_ref = detect_timepoint_scheme(root_dir)
        # every visit asked for that has a folder must be used
        assert_requested_timepoints_detected(root_dir, args.timepoints, detected_tps)
        if detected_tps is not None:
            timepoints = detected_tps
            logger.info(f"Using scheme '{scheme_name}' timepoints: {timepoints}")
        REF_TP = detected_ref
        logger.info(f"Reference timepoint: {REF_TP}")

    steps = set(args.steps) if args.steps else {4, 5, 6, 7}

    if not root_dir.is_dir():
        logger.error(f"Root directory not found: {root_dir}")
        sys.exit(1)

    output_dir = args.output_dir or root_dir / "hpc_analysis"
    if not output_dir.is_dir():
        logger.error(f"Output directory not found: {output_dir} (has Phase 1 been run?)")
        sys.exit(1)

    logger.info(f"Root directory: {root_dir}")
    logger.info(f"Output directory: {output_dir}")
    logger.info(f"Timepoints: {timepoints}")

    record_settings(args, phase=2, output_dir=output_dir, steps=steps)

    if _region_mode:
        roi_mapping = discover_region_roi_mapping(root_dir, timepoints, fallback_root=output_dir)
        logger.info(f"[REGION MODE] regions as ROIs: {sorted(roi_mapping)}")
    else:
        roi_mapping = discover_roi_mapping(root_dir, timepoints)
    if not roi_mapping:
        logger.error("No ROIs discovered. Exiting.")
        sys.exit(1)

    # a registration set manually must be for a field of this mouse
    unknown = sorted(set(FORCE_TRANSFORMS_OVERRIDE or ()) - set(roi_mapping))
    if unknown:
        logger.error(f"--force_transforms_json: no field of this mouse: {', '.join(unknown)} (its fields: {', '.join(sorted(roi_mapping))})")
        sys.exit(1)

    # only the visits that hold a field
    present_tps = set()
    for roi_info in roi_mapping.values():
        present_tps.update(roi_info.keys())
    effective_tps = [tp for tp in timepoints if tp in present_tps]
    if effective_tps != timepoints:
        logger.info(
            f"Timepoints narrowed from {timepoints} to {effective_tps} "
            f"(based on actual ROI data)"
        )
        timepoints = effective_tps

    # all outputs of phase 1 must exist (step 7 alone does not need them)
    skip_gate = steps and min(steps) >= 7
    missing = [] if skip_gate else check_phase1_completeness(roi_mapping, timepoints, output_dir)
    if missing:
        logger.error(
            f"Phase 1 incomplete — {len(missing)} expected output(s) missing:"
        )
        for roi_key, tp, fname in missing[:20]:
            logger.error(f"  {roi_key}/{tp}: {fname}")
        if len(missing) > 20:
            logger.error(f"  ... and {len(missing) - 20} more")
        sys.exit(EXIT_PHASE1_INCOMPLETE)

    # keep the fields that have every visit
    roi_mapping, dropped_rois = filter_complete_rois(roi_mapping, timepoints)
    if not roi_mapping:
        logger.error("No ROIs with full timepoint coverage. Exiting.")
        sys.exit(1)

    follicle_data = {}
    registration_results = {}

    if 4 in steps:
        follicle_data = run_step4_follicles(roi_mapping, timepoints, output_dir)

    if 5 in steps:
        if not follicle_data:
            logger.error("Step 5 requires step 4 follicle data. Run with --steps 4 5.")
            sys.exit(1)
        registration_results = run_step5_registration(follicle_data, timepoints, output_dir)

    if 6 in steps:
        if not registration_results:
            logger.error("Step 6 requires step 5 registration. Run with --steps 4 5 6.")
            sys.exit(1)
        run_step6_cropping(registration_results, follicle_data, roi_mapping, timepoints, output_dir)

    failed_keys = []
    if 7 in steps:
        failed_keys = run_step7_filtering(roi_mapping, timepoints, output_dir)
    if failed_keys:
        logger.error(f"Step 7 failed for {len(failed_keys)}: {failed_keys}")
        sys.exit(STEP7_FAILURE_EXIT)

    logger.info("=" * 60)
    logger.info("Phase 2 complete!")
    logger.info("=" * 60)


def main():
    global REPORTER, ANIMAL
    args = parse_args()
    REPORTER = args.reporter
    ANIMAL = args.animal_name or args.root_dir.resolve().name
    (main_phase1 if args.phase == 1 else main_phase2)(args)


if __name__ == "__main__":
    main()
