#!/usr/bin/env python3
"""The image pipeline for the 5-minute time-lapse movies.

Phase 1 (step 2 needs a GPU):
  1  join the acquisitions into one movie and downsample it to 0.27 um per pixel
  2  segment the nuclei of every frame in 3D (Cellpose) on the raw and on the flattened movie
  3  find the collagen surface of every frame, flatten the frame onto it, and correct the drift in depth
Phase 2:
  3  correct the lateral drift and crop to the region all frames share
  4  follow the nuclei from frame to frame
  5  keep the nuclei of 50-500 um3 above the collagen that are seen whole in every frame
  6  call the transcription site of every kept nucleus in every frame
  7  the intensity of the sites over time and the bursts

    python timelapse_pipeline.py --root_dir <mouse> --phase 1 --model_dir <Cellpose model>
    python timelapse_pipeline.py --root_dir <mouse> --phase 2

--steps runs a part of a phase. The outputs go to <mouse>/timelapse_analysis/.
"""
import argparse
import gc
import json
import logging
import os
import re
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import tifffile as tiff
from scipy.ndimage import center_of_mass, gaussian_filter1d, median_filter
from scipy.spatial import cKDTree
from scipy.stats import gaussian_kde
from skimage.measure import regionprops_table
from skimage.transform import SimilarityTransform, resize, warp
from tqdm import tqdm

from channel_validation import ChannelValidationError, assert_shg_channel
from collagen_surface import collagen_surface
from label_voxels import label_voxels
from nuclei import load_model, segment_nuclei, shape_features
from resolved_config import write_resolved_config
from stack import CH_MCP, CH_NUC, CH_SHG, DXY_UM, DZ_UM, N_CHANNELS, atomic_npy_save, flatten_volume

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
logger = logging.getLogger(__name__)

MODEL_DIR = Path("cpsam_epi_nucleus_new")     # the custom Cellpose-SAM model file: pass its path with --model_dir
ORIG_XY_UM = 0.13                             # pixel size as acquired: 0.133 um. The pipeline works with 0.13.
DEFAULT_Z_PER_FRAME = 98                      # slices per frame when a folder's name does not give its number of frames
OVERWRITE = False
N_WORKERS = os.cpu_count() or 4

# The collagen surface (collagen_surface.py). Its name is part of the file's name.
COLLAGEN_SURFACE = "p3"
SURFACE_SUFFIX = "_z_surfaces_p3.npy"

# Lateral drift: the nuclei within 6 um above the collagen are matched to those of frame 0.
DRIFT_BAND_MAX_UM = 6.0
RANSAC_TOL_PX = 4.0                           # two nuclei match when they are this close
RANSAC_MAX_ITER = 3000
RANSAC_SEED = 42
XY_DRIFT_SMOOTH_SIGMA = 1.5                   # the drift over time is smoothed (frames)
XY_DRIFT_SMOOTH_STEP_PX = 8.0                 # but not across a jump larger than this: a move of the stage
REFERENCE_FRAMES = (10, 20)                   # the median position of these frames is the reference in depth and laterally

THR_UM3_LO, THR_UM3_HI = 50.0, 500.0          # nuclear volume (um3)

# A transcription site
NHOOD_R_XY = 1
NHOOD_R_Z = 2
MIN_NEIGHBORS_ABOVE_THR = 16
MEDIAN_SIZE = (2, 2, 2)
NULL_Q = 0.99                                 # the cutoff: this quantile of the ratios drawn at random inside the nuclei
NULL_MAX_SAMPLES_PER_CELL = 1000
NULL_HARD_MIN = 1
NULL_HARD_MAX = 8

# Tracking
MAX_FRAME_GAP = 10
MIN_OVERLAP_FRAC = 0.25
MAX_DISPLACEMENT_UM = 10.0

FRAME_INTERVAL_MIN = 5.0
QC_MAX_Z_JUMP_SLICES = 10                     # a frame whose collagen lies further than this from its neighbors' is reported

RESOLUTION = (1.0 / DXY_UM, 1.0 / DXY_UM)


def imagej(axes):
    """How the stacks are saved: ImageJ files with the voxel size."""
    return dict(imagej=True, bigtiff=True, resolution=RESOLUTION, metadata={"spacing": DZ_UM, "unit": "um", "axes": axes})


def atomic_tiff_write(path: Path, data: np.ndarray, **kwargs):
    """Write a TIFF under a temporary name first, so that a stopped run leaves no half file."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    kwargs.setdefault("bigtiff", True)
    tiff.imwrite(str(tmp), data, **kwargs)
    tmp.rename(path)


def atomic_csv_write(path, df):
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(str(tmp), index=False)
    tmp.rename(path)


def atomic_json_write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    tmp.rename(path)
    logger.info(f"[SAVE] {path.name}")


# =============================================================================
# STEP 1 — CONCATENATION + DOWNSAMPLE
# =============================================================================

def parse_acquisition_folders(root_dir: Path):
    """The acquisition folders YYMMDD_HH-MM-SS [<number of frames>f] in time order."""
    folder_re = re.compile(
        r"(?P<date>\d{6})_(?P<hms>\d{2}-\d{2}-\d{2})\s+(?P<nframes>\d+)[fF]$"
    )
    folder_re_noframes = re.compile(
        r"(?P<date>\d{6})_(?P<hms>\d{2}-\d{2}-\d{2})(?:\s.*)?$"
    )
    folders = []
    for entry in sorted(root_dir.iterdir()):
        if not entry.is_dir():
            continue
        m = folder_re.match(entry.name)
        if m:
            folders.append({
                "path": entry,
                "date": m.group("date"),
                "hms": m.group("hms"),
                "n_frames": int(m.group("nframes")),
                "sort_key": m.group("date") + "_" + m.group("hms"),
            })
        else:
            m2 = folder_re_noframes.match(entry.name)
            if m2:
                folders.append({
                    "path": entry,
                    "date": m2.group("date"),
                    "hms": m2.group("hms"),
                    "n_frames": None,  # infer from data
                    "sort_key": m2.group("date") + "_" + m2.group("hms"),
                })
    folders.sort(key=lambda x: x["sort_key"])
    return folders


def find_premerged_tif(root_dir: Path) -> Optional[Path]:
    """Look for a pre-merged TIFF (e.g., *merged*.tif or *meged*.tif)."""
    for pattern in ["*merged*.tif", "*meged*.tif", "*merged*.tiff", "*meged*.tiff"]:
        candidates = sorted(root_dir.glob(pattern))
        if candidates:
            return candidates[0]
    return None


def load_ome_folder_as_frames(folder: Path, expected_n_frames, n_channels: int = 3):
    """One acquisition folder of OME-TIFFs as (frames, Z, C, Y, X). The channels are put in the order SHG, reporter, H2B.

    expected_n_frames None: found from the number of slices (DEFAULT_Z_PER_FRAME)."""
    OME_TO_BIO = [2, 0, 1]

    tifs = sorted(folder.glob("*.ome.tif")) + sorted(folder.glob("*.ome.tiff"))
    if not tifs:
        tifs = sorted(folder.glob("*.tif")) + sorted(folder.glob("*.tiff"))
    if not tifs:
        raise FileNotFoundError(f"No TIFF files found in {folder}")

    # one file with the whole stack: (frames, Z, C, Y, X), or (Z, C, Y, X) for one frame
    arr = tiff.imread(str(tifs[0]))
    if arr.ndim == 5:
        return arr[:, :, OME_TO_BIO, :, :]
    if arr.ndim == 4 and arr.shape[1] == n_channels:
        return arr[np.newaxis, :, OME_TO_BIO, :, :]

    # or one file per slice and channel
    channel_stacks = []
    for ch in range(n_channels):
        pattern_ch = f"*_C{ch:02d}_xyz-Table Z*.ome.tif"
        files = sorted(folder.glob(pattern_ch))
        if not files:
            raise FileNotFoundError(f"No files for channel C{ch:02d} in {folder}")
        slices = []
        for f in files:
            arr = tiff.imread(str(f))
            if arr.ndim == 2:
                slices.append(arr)
        if not slices:
            raise ValueError(f"No 2D slices found for C{ch:02d} in {folder}")
        channel_stacks.append(np.stack(slices, axis=0))

    z_slices = channel_stacks[0].shape[0]
    vol = np.stack(channel_stacks, axis=1)  # (Z, C, Y, X)
    vol = vol[:, OME_TO_BIO, :, :]

    if expected_n_frames is None:
        expected_n_frames = max(1, z_slices // DEFAULT_Z_PER_FRAME)
        logger.info(f"  Inferred n_frames={expected_n_frames} from {z_slices} z-slices "
                    f"(default z={DEFAULT_Z_PER_FRAME})")

    z_per_frame = z_slices // expected_n_frames if expected_n_frames > 1 else z_slices
    if expected_n_frames > 1 and z_slices != z_per_frame * expected_n_frames:
        logger.warning(
            f"  Z-slice count {z_slices} not evenly divisible by "
            f"{expected_n_frames} frames (z_per_frame~{z_slices/expected_n_frames:.1f})"
        )
        z_per_frame = z_slices // expected_n_frames

    if expected_n_frames == 1:
        return vol[np.newaxis]
    return vol.reshape(expected_n_frames, z_per_frame, n_channels, *vol.shape[2:])


def run_step1_concatenation(root_dir: Path, output_dir: Path, stem: str):
    """Step 1: Concatenate acquisition folders + XY downsample -> _toanalyze.tif."""
    logger.info("=" * 60)
    logger.info("STEP 1 — Concatenation + Downsample")
    logger.info("=" * 60)

    out_path = output_dir / f"{stem}_toanalyze.tif"
    if out_path.exists() and not OVERWRITE:
        logger.info(f"[SKIP] {out_path.name} exists")
        return out_path

    acq_folders = parse_acquisition_folders(root_dir)

    if acq_folders:
        logger.info(f"Found {len(acq_folders)} acquisition folders:")
        all_frames = []
        z_counts = []
        for finfo in acq_folders:
            nf_str = f"{finfo['n_frames']} frames" if finfo['n_frames'] is not None else "frames=auto"
            logger.info(
                f"  {finfo['path'].name}: {nf_str}, "
                f"date={finfo['date']}, time={finfo['hms']}"
            )
            frames = load_ome_folder_as_frames(
                finfo["path"], finfo["n_frames"], N_CHANNELS
            )
            logger.info(f"    Loaded: {frames.shape} (T, Z, C, Y, X)")
            all_frames.append(frames)
            z_counts.append(frames.shape[1])

        z_unique = set(z_counts)
        if len(z_unique) > 1:
            z_min = min(z_counts)
            logger.warning(
                f"Inconsistent Z-slice counts across folders: {z_counts}. "
                f"Truncating all to {z_min}.",
            )
            all_frames = [f[:, :z_min] for f in all_frames]

        movie = np.concatenate(all_frames, axis=0)
        logger.info(f"Concatenated movie: {movie.shape} (T, Z, C, Y, X)")
        del all_frames
        gc.collect()

    else:
        # no acquisition folders: one TIFF of the whole movie
        premerged = find_premerged_tif(root_dir)
        if premerged is None:
            raise FileNotFoundError(
                f"No acquisition folders or pre-merged TIFFs found in {root_dir}"
            )
        logger.info(f"[LOAD pre-merged] {premerged.name}")
        movie = tiff.imread(str(premerged))
        logger.info(f"  Raw shape: {movie.shape}")

        if movie.ndim == 4:                                     # one frame
            movie = movie[np.newaxis]
        elif movie.ndim == 3:
            raise ValueError(
                f"3D pre-merged array shape {movie.shape} — "
                f"cannot auto-determine layout. Please provide raw folders."
            )
        logger.info(f"  Movie shape: {movie.shape} (T, Z, C, Y, X)")

    T, Z, C, Y, X = movie.shape
    logger.info(f"Movie dimensions: T={T}, Z={Z}, C={C}, Y={Y}, X={X}")

    # to DXY_UM per pixel
    scale = ORIG_XY_UM / DXY_UM
    if abs(scale - 1.0) > 0.01:
        new_Y = int(round(Y * scale))
        new_X = int(round(X * scale))
        logger.info(f"Downsampling XY: {Y} x {X} -> {new_Y} x {new_X} (scale={scale:.3f})")

        downsampled = np.empty((T, Z, C, new_Y, new_X), dtype=movie.dtype)

        def _resize_plane(t, z, c):
            plane = movie[t, z, c].astype(np.float32)
            resized = resize(
                plane, (new_Y, new_X), order=1,
                preserve_range=True, anti_aliasing=True,
            )
            return t, z, c, resized.astype(movie.dtype)

        with ThreadPoolExecutor(max_workers=N_WORKERS) as pool:
            futures = []
            for t in range(T):
                for z in range(Z):
                    for c in range(C):
                        futures.append(pool.submit(_resize_plane, t, z, c))

            done = 0
            total = T * Z * C
            for fut in as_completed(futures):
                t_i, z_i, c_i, result = fut.result()
                downsampled[t_i, z_i, c_i] = result
                done += 1
                if done % (Z * C) == 0:
                    logger.info(f"  Downsample: {done // (Z * C)}/{T} frames")

        movie = downsampled
        del downsampled
        gc.collect()
        logger.info(f"Downsampled movie: {movie.shape}")
    else:
        logger.info("No XY downsampling needed (scale ~1.0)")

    atomic_tiff_write(out_path, movie, **imagej("TZCYX"))
    logger.info(f"[SAVE] {out_path.name}  shape={movie.shape}")

    del movie
    gc.collect()
    return out_path


# =============================================================================
# STEP 2 — 3D SEGMENTATION
# =============================================================================

def flat_masks_path(output_dir, stem):
    """The nucleus masks of the flattened movie before the lateral drift correction."""
    return output_dir / f"{stem}_flat_masks_zdrift_segflat.tif"


def run_step2_segmentation(output_dir, stem, model_dir, on_flat=False):
    """Step 2: 3D nucleus segmentation of every frame (Cellpose).

    on_flat=False: the H2B channel of the raw movie. These masks give step 3 the floor of the epidermis (collagen_surface).
    on_flat=True: the H2B channel of the flattened movie. These masks are the ones tracked and measured.
    Every finished frame is kept in a folder until all are done, so a stopped run goes on where it was.
    """
    logger.info("STEP 2 — 3D segmentation" + (" (flattened movie)" if on_flat else " (raw movie)"))
    in_path = output_dir / (f"{stem}_flat_zdrift.tif" if on_flat else f"{stem}_toanalyze.tif")
    out_masks = flat_masks_path(output_dir, stem) if on_flat else output_dir / f"{stem}_toseg_nucleus_masks.tif"
    if out_masks.exists() and not OVERWRITE:
        logger.info(f"[SKIP] {out_masks.name} exists")
        return
    movie = tiff.imread(str(in_path))
    if movie.ndim == 4:
        movie = movie[np.newaxis]
    assert movie.shape[2] == N_CHANNELS, movie.shape
    nuc = np.ascontiguousarray(movie[:, :, CH_NUC])
    del movie
    model = load_model(model_dir)
    logger.info(f"Cellpose GPU: {model.gpu}")
    ckpt_dir = output_dir / f"{stem}_seg{'_flat' if on_flat else ''}_checkpoints"
    ckpt_dir.mkdir(exist_ok=True)
    masks = []
    for t, frame in enumerate(nuc):
        ckpt = ckpt_dir / f"masks_t{t:04d}.npy"
        if not ckpt.exists() or OVERWRITE:
            atomic_npy_save(ckpt, segment_nuclei(model, frame))
        masks.append(np.load(str(ckpt)))
        logger.info(f"  frame {t + 1}/{len(nuc)}: {len(np.unique(masks[-1])) - 1} nuclei")
    atomic_tiff_write(out_masks, np.stack(masks, axis=0), compression="zlib")
    logger.info(f"[SAVE] {out_masks.name}")
    shutil.rmtree(ckpt_dir, ignore_errors=True)


# =============================================================================
# STEP 3 — FLATTENING AND DRIFT CORRECTION
# =============================================================================

def flatten_frames(output_dir, stem):
    """3A: the collagen surface of every frame, and every frame flattened onto its own surface."""
    movie = tiff.imread(str(output_dir / f"{stem}_toanalyze.tif"))
    if movie.ndim == 4:
        movie = movie[np.newaxis]
    T, Z, C, Y, X = movie.shape
    # Ch0 must be SHG: checked on the middle frame
    try:
        assert_shg_channel(movie[T // 2], label=f"{stem}/t{T // 2}")
    except ChannelValidationError as e:
        logger.error(f"[STOP] {stem}: {e}")
        sys.exit(1)
    masks = tiff.imread(str(output_dir / f"{stem}_toseg_nucleus_masks.tif"))
    if masks.ndim == 3:
        masks = masks[np.newaxis]

    def one_frame(t):
        z_surface, z_shg_only, fired = collagen_surface(movie[t][:, CH_SHG].astype(np.float32, copy=True), masks[t])
        z_ref = float(np.median(z_surface))
        logger.info(f"  frame {t}: collagen at slice {z_ref:.2f}. The nucleus floor moved {fired:.0%} of the columns by "
                    f"at most {np.abs(z_surface - z_shg_only).max():.2f} slices")
        return t, z_surface, z_ref, flatten_volume(movie[t], z_surface, z_ref)

    surfaces, z_refs, frames = [None] * T, [0.0] * T, [None] * T
    with ThreadPoolExecutor(max_workers=min(N_WORKERS, T)) as pool:
        for fut in as_completed([pool.submit(one_frame, t) for t in range(T)]):
            t, surfaces[t], z_refs[t], frames[t] = fut.result()

    medians = [float(np.median(z)) for z in surfaces]
    for t in range(T):
        neighbors = medians[max(0, t - 1):t] + medians[t + 1:t + 2]
        jump = abs(medians[t] - float(np.median(neighbors))) if neighbors else 0.0
        if jump > QC_MAX_Z_JUMP_SLICES:
            logger.warning(f"  frame {t}: the collagen lies {jump:.1f} slices from its neighbors'")
    atomic_tiff_write(output_dir / f"{stem}_flat_preflight.tif", np.stack(frames, axis=0), **imagej("TZCYX"))
    atomic_npy_save(output_dir / f"{stem}{SURFACE_SUFFIX}", np.stack(surfaces, axis=0))
    atomic_json_write(output_dir / f"{stem}_z_refs.json", {str(t): z_refs[t] for t in range(T)})


def reference_window(n_frames):
    """The frames whose median position is the reference: 10-19, or a middle window of a shorter movie."""
    start, end = REFERENCE_FRAMES
    if n_frames <= 1:
        return 0, max(1, n_frames)
    if n_frames >= end:
        return start, end
    mid, half = n_frames // 2, max(2, n_frames // 6)
    start, end = max(0, mid - half), min(n_frames, mid + half)
    return start, max(end, min(n_frames, start + 1))


def shift_in_z(volume, z_shift):
    """A volume moved up by whole slices. The slices that come in are 0."""
    if abs(z_shift) >= volume.shape[0]:
        raise ValueError(f"a shift of {z_shift} slices leaves nothing of {volume.shape[0]}")
    out = np.zeros_like(volume)
    if z_shift >= 0:
        out[:volume.shape[0] - z_shift] = volume[z_shift:]
    else:
        out[-z_shift:] = volume[:z_shift]
    return out


def correct_z_drift(output_dir, stem):
    """3B: every frame moved by whole slices so that its collagen lies at the reference height."""
    z_surfaces = np.load(str(output_dir / f"{stem}{SURFACE_SUFFIX}"))
    T = z_surfaces.shape[0]
    medians = np.array([float(np.median(z_surfaces[t])) for t in range(T)])
    start, end = reference_window(T)
    ref_bm = float(np.median(medians[start:end]))
    shifts = np.round(medians - ref_bm).astype(int)
    atomic_json_write(output_dir / f"{stem}_z_drift_shifts.json", {
        "ref_bm": ref_bm, "z_reference_window": [int(start), int(end)], "raw_median_bm": [float(v) for v in medians],
        "shifts_slices_applied": [int(s) for s in shifts]})
    flat = tiff.imread(str(output_dir / f"{stem}_flat_preflight.tif"))
    if flat.ndim == 4:
        flat = flat[np.newaxis]
    atomic_tiff_write(output_dir / f"{stem}_flat_zdrift.tif", np.stack([shift_in_z(flat[t], int(shifts[t])) for t in range(T)]),
                      **imagej("TZCYX"))


def smooth_between_jumps(arr, sigma, step_thresh):
    """A drift over time smoothed with a Gaussian separately before and after every jump larger than step_thresh."""
    arr = np.asarray(arr, dtype=float)
    if arr.size < 3 or sigma <= 0:
        return arr.copy()
    splits = (np.where(np.abs(np.diff(arr)) > step_thresh)[0] + 1).tolist()
    bounds = [0, *splits, arr.size]
    out = arr.copy()
    for a, b in zip(bounds[:-1], bounds[1:]):
        if b - a >= 2:
            out[a:b] = gaussian_filter1d(arr[a:b], sigma=sigma, mode="nearest")
    return out


def lateral_drift(masks, ref_bm):
    """The lateral drift of every frame measured on the nuclei within DRIFT_BAND_MAX_UM above the collagen.

    Their centers are matched to those of frame 0: the shift that brings the most nuclei onto one another is searched at random
    (RANSAC) and refined to the median over the matched nuclei. The drift over time is smoothed between jumps, and is given
    relative to the median of the reference frames. Returns [(dy, dx)] in pixels. They are added to a frame's coordinates."""
    T, Z, Y, X = masks.shape
    basal_z_min = ref_bm - DRIFT_BAND_MAX_UM / DZ_UM
    basal_z_max = ref_bm

    rng = np.random.default_rng(RANSAC_SEED)
    per_frame = []
    for t in range(T):
        frame = masks[t]
        labels = np.unique(frame)
        labels = labels[labels > 0]
        if not len(labels):
            per_frame.append(np.zeros((0, 2)))
            continue
        c = np.array(center_of_mass(frame > 0, frame, index=labels))
        m = (c[:, 0] >= basal_z_min) & (c[:, 0] <= basal_z_max)
        per_frame.append(c[m, 1:].astype(np.float64))

    p0 = per_frame[0]
    if len(p0) < 4:
        raise RuntimeError(
            f"frame 0 has only {len(p0)} nuclei within {DRIFT_BAND_MAX_UM} um above the collagen (at least 4 are needed)"
        )

    dy_per_frame = [0.0]
    dx_per_frame = [0.0]
    tree0 = cKDTree(p0)

    for t in range(1, T):
        pt = per_frame[t]
        nt = len(pt)
        if nt < 4:
            dy_per_frame.append(0.0); dx_per_frame.append(0.0)
            continue
        best_n, best_dy, best_dx = 0, 0.0, 0.0
        for _ in range(min(RANSAC_MAX_ITER, len(p0) * nt)):
            i = rng.integers(nt)
            j = rng.integers(len(p0))
            cand_dy = p0[j, 0] - pt[i, 0]
            cand_dx = p0[j, 1] - pt[i, 1]
            d, _ = tree0.query(pt + np.array([cand_dy, cand_dx]),
                               k=1, distance_upper_bound=RANSAC_TOL_PX)
            n_in = int(np.isfinite(d).sum())
            if n_in > best_n:
                best_n = n_in
                best_dy, best_dx = float(cand_dy), float(cand_dx)
        shifted = pt + np.array([best_dy, best_dx])
        d, idx = tree0.query(shifted, k=1, distance_upper_bound=RANSAC_TOL_PX)
        mask = np.isfinite(d)
        if mask.sum() >= 3:
            best_dy = float(np.median(p0[idx[mask], 0] - pt[mask, 0]))
            best_dx = float(np.median(p0[idx[mask], 1] - pt[mask, 1]))
        dy_per_frame.append(best_dy); dx_per_frame.append(best_dx)

    dy, dx = (smooth_between_jumps(v, XY_DRIFT_SMOOTH_SIGMA, XY_DRIFT_SMOOTH_STEP_PX) for v in (dy_per_frame, dx_per_frame))
    start, end = REFERENCE_FRAMES
    if T <= end:
        start, end = max(0, T // 2 - 1), min(T, T // 2 + 1)
    win_dy, win_dx = float(np.median(dy[start:end])), float(np.median(dx[start:end]))
    return [(-win_dy + float(dy[t]), -win_dx + float(dx[t])) for t in range(T)]


def correct_xy_drift(output_dir, stem):
    """3C: every frame of the movie and of the masks moved laterally by whole pixels. No intensity is changed."""
    masks = tiff.imread(str(flat_masks_path(output_dir, stem)))
    if masks.ndim == 3:
        masks = masks[np.newaxis]
    ref_bm = float(json.loads((output_dir / f"{stem}_z_drift_shifts.json").read_text())["ref_bm"])
    drift = lateral_drift(masks, ref_bm)
    shifts = [(int(round(dy)), int(round(dx))) for dy, dx in drift]
    movie = tiff.imread(str(output_dir / f"{stem}_flat_zdrift.tif"))
    if movie.ndim == 4:
        movie = movie[np.newaxis]
    Y, X = movie.shape[-2:]
    atomic_json_write(output_dir / f"{stem}_xy_drift_transforms.json", {
        "image_shape_yx": [int(Y), int(X)], "transforms": [[[1.0, 0.0, dx], [0.0, 1.0, dy], [0.0, 0.0, 1.0]] for dy, dx in drift],
        "translation_int_px": [list(s) for s in shifts]})
    # the pixels that leave on one side come back on the other. The crop (3D) removes them
    for name, data, axes in (("_flat_drift_corrected.tif", movie, "TZCYX"), ("_flat_nucleus_masks.tif", masks.astype(np.uint16), "TZYX")):
        moved = np.stack([np.roll(frame, shift=s, axis=(-2, -1)) for frame, s in zip(data, shifts)])
        atomic_tiff_write(output_dir / f"{stem}{name}", moved, **imagej(axes))
    for used in (output_dir / f"{stem}_flat_zdrift.tif", flat_masks_path(output_dir, stem)):
        used.unlink()


def _max_rect_histogram(heights):
    """The largest rectangle under a row of heights: (first column, width, height)."""
    n = len(heights)
    best_area, best_c, best_w, best_h = 0, 0, 0, 0
    stack = []  # (start_col, height)
    for x in range(n + 1):
        h = int(heights[x]) if x < n else 0
        start = x
        while stack and stack[-1][1] > h:
            sx, sh = stack.pop()
            area = sh * (x - sx)
            if area > best_area:
                best_area = area
                best_c = sx
                best_w = x - sx
                best_h = sh
            start = sx
        stack.append((start, h))
    return best_c, best_w, best_h


def shared_rectangle(transforms, image_shape):
    """The largest rectangle that every frame still covers after the drift correction: (first row, first column, height, width)."""
    Y, X = image_shape
    common_valid = np.ones((Y, X), dtype=bool)
    full = np.ones((Y, X), dtype=np.float32)

    for tfm in transforms:
        if np.allclose(tfm.params, np.eye(3)):
            valid = np.ones((Y, X), dtype=bool)
        else:
            valid = warp(
                full, tfm.inverse, output_shape=(Y, X),
                order=0, preserve_range=True,
            ) > 0.5
        common_valid &= valid

    if not common_valid.any():
        raise ValueError("no pixel is covered by every frame")

    heights = np.zeros(X, dtype=np.int64)
    best_area = 0
    best_r0, best_c0, best_h, best_w = 0, 0, 0, 0
    for y in range(Y):
        heights = np.where(common_valid[y], heights + 1, 0)
        c, w, h = _max_rect_histogram(heights)
        area = w * h
        if area > best_area:
            best_area = area
            best_r0 = y - h + 1
            best_c0 = c
            best_h = h
            best_w = w

    return best_r0, best_c0, best_h, best_w


def crop_to_shared_rectangle(output_dir, stem):
    """3D: the movie and the masks cut to the rectangle all frames share."""
    flat = tiff.imread(str(output_dir / f"{stem}_flat_drift_corrected.tif"))
    masks = tiff.imread(str(output_dir / f"{stem}_flat_nucleus_masks.tif"))
    if flat.ndim == 4:
        flat, masks = flat[np.newaxis], masks[np.newaxis]
    record = json.loads((output_dir / f"{stem}_xy_drift_transforms.json").read_text())
    transforms = [SimilarityTransform(matrix=np.asarray(m, dtype=float)) for m in record["transforms"]]
    r0, c0, h, w = (int(v) for v in shared_rectangle(transforms, flat.shape[-2:]))
    atomic_tiff_write(output_dir / f"{stem}_flat_drift_corrected_cropped.tif", flat[..., r0:r0 + h, c0:c0 + w], **imagej("TZCYX"))
    atomic_tiff_write(output_dir / f"{stem}_flat_nucleus_masks_cropped.tif", masks[..., r0:r0 + h, c0:c0 + w], **imagej("TZYX"))
    atomic_json_write(output_dir / f"{stem}_crop_params.json", {"r0": r0, "c0": c0, "height": h, "width": w})


# =============================================================================
# STEP 4 — TRACKING
# =============================================================================

def run_step4_tracking(output_dir: Path, stem: str):
    """Step 4: follow the nuclei from frame to frame: by overlap with an earlier frame, else by the nearest center."""
    logger.info("=" * 60)
    logger.info("STEP 4 — Tracking")
    logger.info("=" * 60)

    out_tracked = output_dir / f"{stem}_tracked_labels.tif"
    out_tracks_csv = output_dir / f"{stem}_tracks.csv"

    if out_tracked.exists() and not OVERWRITE:
        logger.info(f"[SKIP] {out_tracked.name} exists")
        return out_tracked

    masks_path = output_dir / f"{stem}_flat_nucleus_masks_cropped.tif"
    masks = tiff.imread(str(masks_path))
    if masks.ndim == 3:
        masks = masks[np.newaxis]
    T, Z, Y, X = masks.shape
    logger.info(f"Unfiltered masks: {masks.shape}")

    vox2um3 = DXY_UM * DXY_UM * DZ_UM

    frame_info = []
    for t in range(T):
        props = regionprops_table(
            masks[t].astype(np.int32),
            properties=("label", "area", "centroid"),
        )
        df = pd.DataFrame(props)
        df["time_index"] = t
        df["volume_um3"] = df["area"] * vox2um3
        frame_info.append(df)

    next_track_id = 1
    label_to_track = {}                  # (frame, label) -> track_id

    # every nucleus of the first frame starts a track
    if not frame_info[0].empty:
        for lab in frame_info[0]["label"]:
            label_to_track[(0, int(lab))] = next_track_id
            next_track_id += 1

    for t in range(1, T):
        if frame_info[t].empty:
            continue

        curr_labels = set(frame_info[t]["label"].astype(int))
        curr_centroids = {}
        for _, row in frame_info[t].iterrows():
            lab = int(row["label"])
            curr_centroids[lab] = np.array([
                row["centroid-0"] * DZ_UM,
                row["centroid-1"] * DXY_UM,
                row["centroid-2"] * DXY_UM,
            ])

        linked = {}  # curr_label -> track_id
        used_past_tracks = set()

        # by overlap with the frame before, else with the one before that and so on down to t - MAX_FRAME_GAP
        for dt in range(1, min(MAX_FRAME_GAP + 1, t + 1)):
            t_past = t - dt
            past_mask = masks[t_past]
            curr_mask = masks[t]

            unlinked = curr_labels - set(linked.keys())
            if not unlinked:
                break

            for lab_c in sorted(unlinked):
                voxels_c = (curr_mask == lab_c)
                n_c = int(voxels_c.sum())
                if n_c == 0:
                    continue

                overlap_labels = past_mask[voxels_c]
                overlap_labels = overlap_labels[overlap_labels > 0]
                if overlap_labels.size == 0:
                    continue

                unique_past, counts = np.unique(overlap_labels, return_counts=True)
                for idx in np.argsort(counts)[::-1]:
                    lab_p = int(unique_past[idx])
                    overlap_frac = counts[idx] / n_c
                    if overlap_frac < MIN_OVERLAP_FRAC:
                        continue
                    track_key = (t_past, lab_p)
                    if track_key not in label_to_track:
                        continue
                    tid = label_to_track[track_key]
                    if tid in used_past_tracks:
                        continue
                    linked[lab_c] = tid
                    used_past_tracks.add(tid)
                    break

        # the others by the nearest center
        unlinked = curr_labels - set(linked.keys())
        if unlinked:
            past_candidates = []
            for dt in range(1, min(MAX_FRAME_GAP + 1, t + 1)):
                t_past = t - dt
                if frame_info[t_past].empty:
                    continue
                for _, row in frame_info[t_past].iterrows():
                    lab_p = int(row["label"])
                    track_key = (t_past, lab_p)
                    if track_key not in label_to_track:
                        continue
                    tid = label_to_track[track_key]
                    if tid in used_past_tracks:
                        continue
                    centroid = np.array([
                        row["centroid-0"] * DZ_UM,
                        row["centroid-1"] * DXY_UM,
                        row["centroid-2"] * DXY_UM,
                    ])
                    past_candidates.append((tid, centroid))

            if past_candidates:
                past_tids = [pc[0] for pc in past_candidates]
                past_cents = np.array([pc[1] for pc in past_candidates])

                for lab_c in sorted(unlinked):
                    if lab_c not in curr_centroids:
                        continue
                    cc = curr_centroids[lab_c]
                    dists = np.linalg.norm(past_cents - cc, axis=1)
                    best_idx = np.argmin(dists)
                    if dists[best_idx] <= MAX_DISPLACEMENT_UM:
                        tid = past_tids[best_idx]
                        if tid not in used_past_tracks:
                            linked[lab_c] = tid
                            used_past_tracks.add(tid)

        # a nucleus linked to none starts a track
        for lab_c in sorted(curr_labels):
            if lab_c in linked:
                label_to_track[(t, lab_c)] = linked[lab_c]
            else:
                label_to_track[(t, lab_c)] = next_track_id
                next_track_id += 1

    tracked = np.zeros_like(masks, dtype=np.uint16)
    track_rows = []

    for t in range(T):
        if frame_info[t].empty:
            continue
        for _, row in frame_info[t].iterrows():
            lab = int(row["label"])
            tid = label_to_track.get((t, lab), 0)
            if tid > 0:
                tracked[t][masks[t] == lab] = tid
                track_rows.append({
                    "track_id": tid,
                    "time_index": t,
                    "original_label": lab,
                    "centroid_z": row["centroid-0"],
                    "centroid_y": row["centroid-1"],
                    "centroid_x": row["centroid-2"],
                    "volume_um3": row["volume_um3"],
                })

    atomic_tiff_write(out_tracked, tracked, compression="zlib")
    tracks_df = pd.DataFrame(track_rows)
    atomic_csv_write(out_tracks_csv, tracks_df)

    n_tracks = tracks_df["track_id"].nunique() if not tracks_df.empty else 0
    logger.info(f"[SAVE] {out_tracked.name}: {n_tracks} unique tracks across {T} frames")
    return out_tracked

# =============================================================================
# STEP 5 — THE NUCLEI KEPT
# =============================================================================

def run_step5_filtering(output_dir: Path, stem: str):
    """Step 5: keep a track only if its nucleus is seen in every frame, never touches a face of the movie, always has a volume of
    50-500 um3, and lies above the collagen on average."""
    logger.info("=" * 60)
    logger.info("STEP 5 — The nuclei kept")
    logger.info("=" * 60)

    out_filtered = output_dir / f"{stem}_tracked_filtered_masks.tif"
    out_stats = output_dir / f"{stem}_roi_stats.csv"
    out_stats_filt = output_dir / f"{stem}_roi_stats_filtered.csv"
    out_depths = output_dir / f"{stem}_cell_depths.csv"

    if out_filtered.exists() and not OVERWRITE:
        logger.info(f"[SKIP] {out_filtered.name} exists")
        return out_filtered

    tracked_path = output_dir / f"{stem}_tracked_labels.tif"
    tracks_csv = output_dir / f"{stem}_tracks.csv"

    for p in [tracked_path, tracks_csv]:
        if not p.exists():
            logger.error(f"[MISSING] {p}")
            sys.exit(1)

    tracked = tiff.imread(str(tracked_path))
    if tracked.ndim == 3:
        tracked = tracked[np.newaxis]
    T, Z = tracked.shape[:2]
    logger.info(f"Tracked masks: {tracked.shape}")

    tracks_df = pd.read_csv(str(tracks_csv))
    vox2um3 = DXY_UM * DXY_UM * DZ_UM

    # The collagen's slice in the drift-corrected movie. The movie's top and bottom moved with the z drift: they are where the
    # nuclei can be cut.
    zdrift = json.loads((output_dir / f"{stem}_z_drift_shifts.json").read_text())
    z_collagen = float(zdrift["ref_bm"])
    z_shifts = [int(v) for v in zdrift["shifts_slices_applied"]]

    # Every nucleus in every frame: its volume and the faces of the movie it touches.
    all_stats = []
    track_failures = {}  # track_id -> set of (frame, reason)

    for t in range(T):
        frame_mask = tracked[t].astype(np.int32)
        props = pd.DataFrame(regionprops_table(
            frame_mask,
            properties=("label", "area", "centroid"),
        ))
        if props.empty:
            logger.warning(f"  Frame {t}: no objects")
            continue

        props["time_index"] = t
        props["volume_um3"] = props["area"] * vox2um3

        # The faces of the movie. The bottom counts when a nucleus lies on both of the last two slices.
        top, bottom = max(0, -z_shifts[t]), min(Z - 1, Z - 1 - z_shifts[t])
        labels_in = lambda part: set(np.unique(part)) - {0}                                   # noqa: E731
        z_top_set = labels_in(frame_mask[:top + 1])
        z_bottom_set = labels_in(frame_mask[bottom:]) & labels_in(frame_mask[bottom - 1])
        y_min_set = set(np.unique(frame_mask[:, 0, :])) - {0}
        y_max_set = set(np.unique(frame_mask[:, -1, :])) - {0}
        x_min_set = set(np.unique(frame_mask[:, :, 0])) - {0}
        x_max_set = set(np.unique(frame_mask[:, :, -1])) - {0}

        props["touch_z_top"] = props["label"].isin(z_top_set)
        props["touch_z_bottom"] = props["label"].isin(z_bottom_set)
        props["touch_y_min"] = props["label"].isin(y_min_set)
        props["touch_y_max"] = props["label"].isin(y_max_set)
        props["touch_x_min"] = props["label"].isin(x_min_set)
        props["touch_x_max"] = props["label"].isin(x_max_set)
        props["touch_border"] = props[[
            "touch_z_top", "touch_z_bottom",
            "touch_y_min", "touch_y_max",
            "touch_x_min", "touch_x_max",
        ]].any(axis=1)

        _face_cols = ["touch_z_top", "touch_z_bottom", "touch_y_min", "touch_y_max",
                      "touch_x_min", "touch_x_max"]
        _face_names = ["z_top", "z_bottom", "y_min", "y_max", "x_min", "x_max"]
        parts = [np.where(props[c], n, "") for c, n in zip(_face_cols, _face_names)]
        props["touch_border_faces"] = pd.Series(
            ["; ".join(p for p in row if p) for row in zip(*parts)], index=props.index,
        )

        props["volume_ok"] = props["volume_um3"].between(THR_UM3_LO, THR_UM3_HI)

        all_stats.append(props.copy())

        for _, row in props.iterrows():
            tid = int(row["label"])  # the labels of the tracked masks are the tracks
            if row["touch_border"]:
                track_failures.setdefault(tid, set()).add((t, "border"))
            if not row["volume_ok"]:
                track_failures.setdefault(tid, set()).add((t, "volume"))

    df_all = pd.concat(all_stats, ignore_index=True) if all_stats else pd.DataFrame()

    all_track_ids = set(tracks_df["track_id"].unique()) if not tracks_df.empty else set()
    track_frame_counts = tracks_df.groupby("track_id")["time_index"].nunique()
    persistent_tracks = set(track_frame_counts[track_frame_counts == T].index)
    logger.info(f"Persistent tracks (all {T} frames): {len(persistent_tracks)} / {len(all_track_ids)} total")

    depth_rows = []
    if persistent_tracks:
        for tid in sorted(persistent_tracks):
            track_data = tracks_df[tracks_df["track_id"] == tid]
            avg_cz = track_data["centroid_z"].mean()
            depth_rows.append({
                "track_id": tid,
                "avg_centroid_z_vox": avg_cz,
            })
        depth_df = pd.DataFrame(depth_rows)
        depth_df["collagen_surface_variant"] = COLLAGEN_SURFACE
        depth_df["depth_calculation"] = "scalar_zdrift_ref_bm"
        distance_above_collagen_um = (z_collagen - depth_df["avg_centroid_z_vox"]) * DZ_UM

        depth_df["distance_above_collagen_um"] = distance_above_collagen_um.values
        depth_df["too_deep"] = distance_above_collagen_um < 0

        # the most common height for the log
        if len(distance_above_collagen_um) > 1 and distance_above_collagen_um.nunique() > 1:
            grid = np.linspace(distance_above_collagen_um.min(), distance_above_collagen_um.max(), 1000)
            kde = gaussian_kde(distance_above_collagen_um)
            mode_z = grid[np.argmax(kde(grid))]
        else:
            mode_z = distance_above_collagen_um.iloc[0] if len(distance_above_collagen_um) == 1 else 0.0
        depth_df["kde_mode_um"] = mode_z
        n_negative = int((distance_above_collagen_um < 0).sum())
        logger.info(
            f"collagen-referenced distance_above_collagen_um: mode={mode_z:.2f} µm, "
            f"{n_negative}/{len(distance_above_collagen_um)} cells below collagen"
        )

        for _, row in depth_df.iterrows():
            if row["too_deep"]:
                track_failures.setdefault(int(row["track_id"]), set()).add((-1, "too_deep"))
    else:
        depth_df = pd.DataFrame(depth_rows)

    # A track is kept when it is there in every frame and no frame fails.
    failed_tracks = set(track_failures.keys())
    non_persistent = all_track_ids - persistent_tracks
    keep_tracks = persistent_tracks - failed_tracks
    logger.info(
        f"Track-level filtering: {len(all_track_ids)} total, "
        f"{len(non_persistent)} non-persistent, "
        f"{len(failed_tracks & persistent_tracks)} persistent-but-failed, "
        f"{len(keep_tracks)} kept"
    )

    filtered_masks = np.zeros_like(tracked, dtype=np.uint16)
    for t in range(T):
        frame = tracked[t]
        if keep_tracks:
            keep_arr = np.array(sorted(keep_tracks), dtype=np.int32)
            mask_keep = np.isin(frame, keep_arr)
            filtered_masks[t] = np.where(mask_keep, frame, 0).astype(np.uint16)

    atomic_tiff_write(out_filtered, filtered_masks, compression="zlib")
    logger.info(f"[SAVE] {out_filtered.name}")

    # the shape of every kept nucleus in the middle frame
    if keep_tracks:
        mid_frame = T // 2
        frame_mask = filtered_masks[mid_frame].astype(np.int32)
        labels_in_frame = np.array(sorted(
            keep_tracks & (set(np.unique(frame_mask)) - {0})
        ), dtype=np.int32)
        if len(labels_in_frame) > 0:
            logger.info(f"[MORPHO] Extracting features for {len(labels_in_frame)} "
                        f"tracks from frame {mid_frame}")
            morpho_df = shape_features(frame_mask, labels_in_frame)
            morpho_df = morpho_df.rename(columns={"label": "track_id"})
            depth_df = depth_df.merge(morpho_df, on="track_id", how="left")
            logger.info(f"[MORPHO] Done — {len(morpho_df)} features computed")

    del filtered_masks

    if not df_all.empty:
        df_filt = df_all[df_all["label"].isin(keep_tracks)].copy()
    else:
        df_filt = pd.DataFrame()
    atomic_csv_write(out_stats, df_all)
    atomic_csv_write(out_stats_filt, df_filt)

    atomic_csv_write(out_depths, depth_df)
    logger.info(f"[SAVE] {out_depths.name}: {len(depth_df)} tracks")

    reasons = {r: sum(1 for tid in persistent_tracks & failed_tracks if any(q == r for _, q in track_failures[tid]))
               for r in ("border", "volume", "too_deep")}
    logger.info(f"Step 5: {len(keep_tracks)} of {len(persistent_tracks)} tracks kept (dropped for {reasons})")
    return out_filtered

# =============================================================================
# STEP 6 — TRANSCRIPTION SITES
# =============================================================================

def _select_active_focus(cand_idx, zz, yy, xx, cell_med, cutoff, thr_val,
                         vol_filt, frame_mask, tid, Z, Y, X):
    """The site of one nucleus: of its three brightest voxels, the first whose ratio to the nucleus's median reaches the cutoff and
    that has enough bright neighbors. Returns (found, rank, (z, y, x), value, ratio, bright neighbors)."""
    for rank_i, ci in enumerate(cand_idx, start=1):
        z0, y0, x0 = int(zz[ci]), int(yy[ci]), int(xx[ci])
        pv = float(vol_filt[z0, y0, x0])
        pr = pv / cell_med

        if pr >= cutoff:
            rz, ry, rx = NHOOD_R_Z, NHOOD_R_XY, NHOOD_R_XY
            z_lo = max(0, z0 - rz)
            z_hi = min(Z, z0 + rz + 1)
            y_lo = max(0, y0 - ry)
            y_hi = min(Y, y0 + ry + 1)
            x_lo = max(0, x0 - rx)
            x_hi = min(X, x0 + rx + 1)

            sub = vol_filt[z_lo:z_hi, y_lo:y_hi, x_lo:x_hi]
            sub_lab = frame_mask[z_lo:z_hi, y_lo:y_hi, x_lo:x_hi] == tid
            sub_bright = sub >= thr_val
            # the voxel itself does not count
            zz_win, yy_win, xx_win = np.indices(sub.shape)
            is_center = ((zz_win == (z0 - z_lo)) &
                         (yy_win == (y0 - y_lo)) &
                         (xx_win == (x0 - x_lo)))
            nb_mask = sub_bright & sub_lab & (~is_center)
            nb_count = int(np.count_nonzero(nb_mask))

            if nb_count >= MIN_NEIGHBORS_ABOVE_THR:
                return (True, float(rank_i), (float(z0), float(y0), float(x0)),
                        pv, float(pr), float(nb_count))

    return False, np.nan, (np.nan, np.nan, np.nan), np.nan, np.nan, np.nan


def run_step6_foci(output_dir: Path, stem: str):
    """Step 6: call the transcription site of every kept nucleus in every frame."""
    logger.info("=" * 60)
    logger.info("STEP 6 — Transcription sites")
    logger.info("=" * 60)

    out_foci = output_dir / f"{stem}_foci_per_frame.csv"

    if out_foci.exists() and not OVERWRITE:
        logger.info(f"[SKIP] {out_foci.name} exists")
        return out_foci

    flat_path = output_dir / f"{stem}_flat_drift_corrected_cropped.tif"
    filtered_path = output_dir / f"{stem}_tracked_filtered_masks.tif"
    flat = tiff.imread(str(flat_path))
    if flat.ndim == 4:
        flat = flat[np.newaxis]
    T, Z, C, Y, X = flat.shape

    tracked = tiff.imread(str(filtered_path))
    if tracked.ndim == 3:
        tracked = tracked[np.newaxis]

    assert tracked.shape == (T, Z, Y, X), (tracked.shape, flat.shape)

    # the nuclei seen in every frame
    persistent_tracks = None
    for t in range(T):
        frame_labels = set(np.unique(tracked[t])) - {0}
        if persistent_tracks is None:
            persistent_tracks = frame_labels
        else:
            persistent_tracks &= frame_labels
    persistent_tracks = persistent_tracks or set()
    logger.info(f"Persistent tracks in filtered masks (all {T} frames): {len(persistent_tracks)}")

    if not persistent_tracks:
        logger.warning("No cells present in all frames. Saving empty results.")
        pd.DataFrame().to_csv(str(out_foci), index=False)
        return out_foci

    foci_rows = []
    for t in tqdm(range(T), desc="Foci calling"):
        frame_meas = flat[t, :, CH_MCP].astype(np.float32)
        frame_mask = tracked[t].astype(np.int32)

        vol_filt = median_filter(frame_meas, size=MEDIAN_SIZE, mode="nearest")
        vol_filt[frame_mask <= 0] = 0.0

        label_vox = {tid: vox for tid, vox in label_voxels(frame_mask, persistent_tracks).items() if vox[0].size > 0}

        # the cutoff of this frame: a quantile of the ratios of voxels drawn at random inside the nuclei
        null_ratios = []
        rng = np.random.default_rng(t)
        for tid, (zz, yy, xx) in label_vox.items():
            vals = vol_filt[zz, yy, xx].astype(float)
            med = np.median(vals) if vals.size else 0.0
            if med <= 0:
                continue
            n = min(NULL_MAX_SAMPLES_PER_CELL, vals.size)
            idx = rng.choice(vals.size, size=n, replace=(vals.size < n))
            r = vals[idx] / med
            r = r[np.isfinite(r) & (r >= 0)]
            if r.size:
                null_ratios.append(r)

        if null_ratios:
            null_all = np.concatenate(null_ratios)
            cutoff = float(np.clip(np.quantile(null_all, NULL_Q), NULL_HARD_MIN, NULL_HARD_MAX))
        else:
            cutoff = 2.0

        for tid in sorted(persistent_tracks):
            if tid not in label_vox:
                foci_rows.append({
                    "track_id": tid, "time_index": t,
                    "cell_median": np.nan,
                    "peak_value": np.nan,
                    "max_over_median": np.nan,
                    "is_active": False,
                    "active_rank": np.nan,
                    "active_z": np.nan, "active_y": np.nan, "active_x": np.nan,
                    "active_value": np.nan,
                    "active_over_median": np.nan,
                    "neighbor_count_bright": np.nan,
                    "peak2_value": np.nan, "peak2_ratio": np.nan,
                    "peak3_value": np.nan, "peak3_ratio": np.nan,
                    "ratio_cutoff": cutoff,
                })
                continue

            zz, yy, xx = label_vox[tid]
            vals = vol_filt[zz, yy, xx]
            cell_med = float(np.median(vals)) if vals.size else 0.0

            if cell_med <= 0:
                # the ratio is not defined
                foci_rows.append({
                    "track_id": tid, "time_index": t,
                    "cell_median": 0.0,
                    "peak_value": float(np.max(vals)),
                    "max_over_median": np.nan,
                    "is_active": False,
                    "active_rank": np.nan,
                    "active_z": np.nan, "active_y": np.nan, "active_x": np.nan,
                    "active_value": np.nan,
                    "active_over_median": np.nan,
                    "neighbor_count_bright": np.nan,
                    "peak2_value": np.nan, "peak2_ratio": np.nan,
                    "peak3_value": np.nan, "peak3_ratio": np.nan,
                    "ratio_cutoff": cutoff,
                })
                continue

            # the three brightest voxels
            k = min(3, vals.size)
            cand_idx = np.argpartition(vals, -k)[-k:]
            cand_idx = cand_idx[np.argsort(vals[cand_idx])[::-1]]

            peak1_val = float(vals[cand_idx[0]])
            peak1_ratio = peak1_val / cell_med
            peak2_val = float(vals[cand_idx[1]]) if k >= 2 else np.nan
            peak2_ratio = peak2_val / cell_med if k >= 2 else np.nan
            peak3_val = float(vals[cand_idx[2]]) if k >= 3 else np.nan
            peak3_ratio = peak3_val / cell_med if k >= 3 else np.nan
            thr_val = cutoff * cell_med

            (is_active, chosen_rank, chosen_xyz, chosen_val, chosen_ratio,
             chosen_nb_count) = _select_active_focus(
                cand_idx, zz, yy, xx, cell_med, cutoff, thr_val,
                vol_filt, frame_mask, tid, Z, Y, X)

            # peak_value and max_over_median: the brightest voxel. active_*: the site
            foci_rows.append({
                "track_id": tid, "time_index": t,
                "cell_median": float(cell_med),
                "peak_value": peak1_val,
                "max_over_median": float(peak1_ratio),
                "is_active": bool(is_active),
                "active_rank": chosen_rank,
                "active_z": chosen_xyz[0], "active_y": chosen_xyz[1], "active_x": chosen_xyz[2],
                "active_value": chosen_val,
                "active_over_median": chosen_ratio,
                "neighbor_count_bright": chosen_nb_count,
                "peak2_value": peak2_val, "peak2_ratio": peak2_ratio,
                "peak3_value": peak3_val, "peak3_ratio": peak3_ratio,
                "ratio_cutoff": cutoff,
            })

    foci_df = pd.DataFrame(foci_rows)
    atomic_csv_write(out_foci, foci_df)

    logger.info(f"[SAVE] {out_foci.name}: {len(foci_df)} rows")
    return out_foci


# =============================================================================
# STEP 7 — THE SITES' INTENSITY OVER TIME AND THE BURSTS
# =============================================================================

def runs(on):
    """The runs of True in a series as (first, one past the last)."""
    edges = np.flatnonzero(np.diff(np.concatenate([[False], on, [False]]).astype(int)))
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2])]


def run_step7_bursts(output_dir, stem):
    """Step 7: the intensity of every nucleus's site over time, its bursts (runs of frames with a site) and its off periods.

    Intensity = 100 x (ratio of the site to the nucleus's median - the frame's cutoff). It is 0 without a site."""
    logger.info("STEP 7 — Bursts")
    foci = pd.read_csv(str(output_dir / f"{stem}_foci_per_frame.csv"))
    frames = sorted(foci["time_index"].unique())
    matrix, burst_rows, off_rows = [], [], []
    for tid, cell in foci.groupby("track_id"):
        cell = cell.set_index("time_index").loc[frames]
        excess = (cell["active_over_median"] - cell["ratio_cutoff"]) * 100.0
        series = np.where(cell["is_active"], np.maximum(0.0, excess), 0.0)
        matrix.append({"track_id": tid, **{f"t{t}": v for t, v in zip(frames, series)}})
        bursts, off = runs(series > 0), runs(series == 0)
        for k, (a, b) in enumerate(bursts):
            values = series[a:b]
            area = values[0] / 2 if len(values) == 1 else float(np.trapezoid(values))
            burst_rows.append({
                "track_id": tid, "burst_index": k, "start_frame": a, "end_frame": b - 1,
                "duration_frames": b - a, "duration_min": (b - a) * FRAME_INTERVAL_MIN,
                "size_frames": area,
                "size_minutes": values[0] * FRAME_INTERVAL_MIN / 2 if len(values) == 1
                else float(np.trapezoid(values, dx=FRAME_INTERVAL_MIN)),
                "mean_amplitude": float(np.mean(values)), "max_amplitude": float(np.max(values)),
                "cell_median": float(np.median(cell["cell_median"].values[a:b])),
                # a burst already on in the first frame, or still on in the last, is longer than seen
                "onset_unobserved": a == 0, "offset_unobserved": b == len(series)})
        for k, (a, b) in enumerate(off):
            off_rows.append({"track_id": tid, "off_index": k, "start_frame": a, "end_frame": b - 1, "duration_frames": b - a,
                             "duration_min": (b - a) * FRAME_INTERVAL_MIN,
                             "leading_boundary": a == 0, "trailing_boundary": b == len(series)})
    for name, rows in (("foci_intensity_matrix", matrix), ("burst_parameters", burst_rows), ("off_periods", off_rows)):
        atomic_csv_write(output_dir / f"{stem}_{name}.csv", pd.DataFrame(rows))
    logger.info(f"  {len(burst_rows)} bursts in {len(matrix)} nuclei")


# =============================================================================
# RUN
# =============================================================================

def main():
    global OVERWRITE
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root_dir", "-r", type=Path, required=True, help="folder of one mouse with its acquisition folders")
    ap.add_argument("--phase", "-p", type=int, required=True, choices=[1, 2])
    ap.add_argument("--steps", "-s", nargs="+", type=int, default=None, help="which steps to run (default: all of the phase)")
    ap.add_argument("--model_dir", "-m", type=Path, default=MODEL_DIR, help="the Cellpose model file, or its folder")
    ap.add_argument("--overwrite", "-f", action="store_true", help="make existing outputs again")
    args = ap.parse_args()
    OVERWRITE = args.overwrite
    root, stem = args.root_dir, args.root_dir.name.replace(" ", "_")
    out = root / "timelapse_analysis"
    out.mkdir(parents=True, exist_ok=True)
    steps = set(args.steps or ((1, 2, 3) if args.phase == 1 else (3, 4, 5, 6, 7)))
    write_resolved_config(out, __file__, {
        "script": "timelapse_pipeline.py", "phase": args.phase, "steps": sorted(steps), "overwrite": OVERWRITE,
        "collagen_surface": COLLAGEN_SURFACE, "volume_band_um3": [THR_UM3_LO, THR_UM3_HI],
        "pixel_size_um": {"acquired_xy": ORIG_XY_UM, "xy": DXY_UM, "z": DZ_UM}, "frame_interval_min": FRAME_INTERVAL_MIN,
        "tracker": {"max_frame_gap": MAX_FRAME_GAP, "max_displacement_um": MAX_DISPLACEMENT_UM},
        "reference_frames": list(REFERENCE_FRAMES)})
    if args.phase == 1:
        if 1 in steps:
            run_step1_concatenation(root, out, stem)
        if 2 in steps:
            run_step2_segmentation(out, stem, args.model_dir)
        if 3 in steps and (OVERWRITE or not (out / f"{stem}_flat_zdrift.tif").exists()):
            flatten_frames(out, stem)
            correct_z_drift(out, stem)
        if 2 in steps:
            run_step2_segmentation(out, stem, args.model_dir, on_flat=True)
    else:
        if 3 in steps and (OVERWRITE or not (out / f"{stem}_flat_nucleus_masks_cropped.tif").exists()):
            correct_xy_drift(out, stem)
            crop_to_shared_rectangle(out, stem)
        if 4 in steps:
            run_step4_tracking(out, stem)
        if 5 in steps:
            run_step5_filtering(out, stem)
        if 6 in steps:
            run_step6_foci(out, stem)
        if 7 in steps:
            run_step7_bursts(out, stem)
    logger.info(f"Phase {args.phase} complete")


if __name__ == "__main__":
    main()
