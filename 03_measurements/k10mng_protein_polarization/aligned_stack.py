"""The five visits of a K10-mNeonGreen field in one frame for tracking cells manually and for the polarization index (Fig. 4 I).

    python aligned_stack.py [--out DIR]    field ROI2 of K10-mNeonGreen mouse 1, 0-48 h
        -> <DIR>/<field>_timelapse_prealign.tif   (visit, z, channel, y, x): SHG, K10-mNeonGreen, H2B-mCherry
           <DIR>/<field>_nucmask_prealign.tif     (visit, z, y, x): nuclei with a number of its own for every nucleus of every visit
           <DIR>/<field>_maps.json                {visit: {number: label in the visit's nucleus mask}}
           <DIR>/<field>_prealign_meta.json       the transforms
Settings: LIN_DATA_ROOT (the data root), --out or LIN_MEASURE_OUT. Up to 16 GB.

1. The flattened stack of each visit is carried into the frame that the image pipeline registered the visits to. The mNeonGreen
   bleed-through is taken out of the H2B-mCherry channel: H2B - ALPHA x mNeonGreen (ALPHA: ../k10mng_unmix/).
2. What movement is left between two visits is a rotation and a shift. Tiles of 128 x 128 px of the H2B channel, in three slabs 0-8, 8-16
   and 16-24 um above the collagen, are matched between the two visits in both directions (normalized cross-correlation). A robust fit
   (Tukey's biweight) to the tile shifts gives the transform. The transforms of consecutive visits are chained back to 0 h.
3. The nuclei segmented after the correction (../k10mng_unmix/) are carried along. All steps take the nearest pixel, so no value is interpolated.
4. The field is cut to the largest rectangle that all visits fill, and shifted in z so that the collagen lies in one plane."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import tifffile
from scipy.ndimage import affine_transform, binary_erosion
from skimage.feature import match_template
from skimage.transform import AffineTransform

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.settings import K10MNG, data, lab_name, out_dir  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "01_image_processing"))
from cell_stats.loader import load as load_cells  # noqa: E402
from registration_refinement import compose_coordinate_map, warp_with_coord_map  # noqa: E402

FIELD, ROI, VISITS = f"{K10MNG[1].id}_ROI2", "ROI2", ("0h", "12h", "24h", "36h", "48h")
MASKS = f"downstream/paper_inputs/{lab_name('K10MNG unmixed')}/out/unmix/masks/{FIELD}"
ALPHA = {"0h": 0.3954, "12h": 0.2283, "24h": 0.2217, "36h": 0.2281, "48h": 0.208}
XY_UM, Z_UM = 0.27, 0.50
SLABS = ((16, 0), (32, 16), (48, 32))                       # z-planes above the collagen (it lies at high z): 0-8, 8-16, 16-24 um
TILE, SEARCH, STRIDE, MIN_PEAK, BOTH_WAYS, MIN_TILES = 128, 44, 80, 0.45, 4.0, 20          # px, px, px, correlation, px, tiles


def one(folder, pattern):
    return next(iter(sorted(Path(folder).glob(pattern))))


def frame_offset(flat, nuclei, start):
    """Where the registered frame starts in the flattened stack: the place within 6 px of `start` where the bright quarter of the H2B
    projection overlaps the registered nuclei best."""
    h, w = nuclei.shape
    best = (-1.0, *start)
    for r in range(max(0, start[0] - 6), min(flat.shape[0] - h, start[0] + 6) + 1):
        for c in range(max(0, start[1] - 6), min(flat.shape[1] - w, start[1] + 6) + 1):
            win = flat[r:r + h, c:c + w]
            bright = win > np.percentile(win, 75)
            overlap = (bright & nuclei).sum() / (bright | nuclei).sum()
            if overlap > best[0]:
                best = (overlap, r, c)
    return best[1:]


def tile_shift(ref, mov, cy, cx):
    """(dy, dx) of the tile of ref at (cy, cx) in mov (None when there is no clear match)."""
    h, s = TILE // 2, SEARCH
    tile, win = ref[cy - h:cy + h, cx - h:cx + h], mov[cy - h - s:cy + h + s, cx - h - s:cx + h + s]
    if tile.std() < 1e-6:
        return None
    r = match_template(win, tile)
    y, x = np.unravel_index(int(np.argmax(r)), r.shape)
    if r[y, x] < MIN_PEAK or y in (0, 2 * s) or x in (0, 2 * s):
        return None
    return y - s, x - s


def rigid_fit(src, dst, w):
    w = w / w.sum()
    ms, md = (w[:, None] * src).sum(0), (w[:, None] * dst).sum(0)
    U, _, Vt = np.linalg.svd(((src - ms) * w[:, None]).T @ (dst - md))
    R = Vt.T @ np.diag([1.0, np.sign(np.linalg.det(Vt.T @ U.T))]) @ U.T
    return R, md - R @ ms


def movement(a, b, collagen, valid):
    """(R, t) that carries visit b onto visit a (y, x in px): dst = R src + t."""
    slabs = [[v[max(0, collagen - lo):max(0, collagen - hi)].max(0) for lo, hi in SLABS] for v in (a, b)]
    inner, edge = binary_erosion(valid, iterations=SEARCH + 8), TILE // 2 + SEARCH
    src, dst = [], []
    for cy in range(edge, valid.shape[0] - edge, STRIDE):
        for cx in range(edge, valid.shape[1] - edge, STRIDE):
            if not inner[cy, cx]:
                continue
            for sa, sb in zip(*slabs):
                there = tile_shift(sa, sb, cy, cx)
                back = tile_shift(sb, sa, cy, cx) if there else None
                if back and abs(there[0] + back[0]) <= BOTH_WAYS and abs(there[1] + back[1]) <= BOTH_WAYS:
                    src.append([cy + there[0], cx + there[1]])
                    dst.append([cy, cx])
    assert len(src) >= MIN_TILES, "too few matched tiles"
    src, dst = np.array(src, float), np.array(dst, float)
    R, t = rigid_fit(src, dst, np.ones(len(src)))
    for _ in range(15):
        res = np.hypot(*(src @ R.T + t - dst).T)
        u = np.clip(res / (4.685 * (1.4826 * np.median(res) + 1e-6)), 0, 1)
        R, t = rigid_fit(src, dst, (1 - u ** 2) ** 2)
    return R, t


def moved(plane, R, t):
    if np.allclose(R, np.eye(2)) and np.allclose(t, 0):
        return plane
    return affine_transform(plane, matrix=R.T, offset=-(R.T @ t), order=0, mode="constant", cval=0, prefilter=False)


def largest_rectangle(ok):
    """(row, column, height, width) of the largest all-True rectangle."""
    best, heights = (0, None), np.zeros(ok.shape[1] + 1, int)
    for r in range(ok.shape[0]):
        heights[:-1] = np.where(ok[r], heights[:-1] + 1, 0)
        stack = []
        for c in range(len(heights)):
            while stack and heights[stack[-1]] >= heights[c]:
                h = int(heights[stack.pop()])
                left = stack[-1] + 1 if stack else 0
                if h * (c - left) > best[0]:
                    best = (h * (c - left), (r - h + 1, left, h, c - left))
            stack.append(c)
    return best[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    out = out_dir("k10mng_protein_polarization", ap.parse_args().out)
    mouse = K10MNG[1].folder
    pipeline = data(f"snapshot/K10_pattern_revisit/K10mNG/{mouse}/hpc_analysis")
    field = pipeline / ROI
    reg = field / "registered"
    ci = json.loads((reg / f"{ROI}_crop_info.json").read_text())
    valid = np.load(reg / f"{ROI}_valid_ife.npz")["valid_ife"]
    nuclei = (tifffile.imread(one(field / VISITS[0], "*_flat_refined_matched_nucleus_masks_filtered.tif")) > 0).max(0)
    h, w = nuclei.shape
    stacks, masks, collagen, start = [], [], [], None
    for v in VISITS:
        flat = tifffile.imread(one(field / v, "*_flat_p3.tif"))                                     # (z, channel, y, x)
        start = start or frame_offset(flat[:, 2].max(0), nuclei, ci.get("wedge_free_offset") or [0, 0])
        t = ci["transforms"][v]
        local = np.load(reg / t["local_field_path"]) if t.get("has_local_field") else None
        cmap = compose_coordinate_map(AffineTransform(matrix=np.array(t["matrix"], float)), local, flat.shape[2:])
        cmap = cmap[:, start[0]:start[0] + h, start[1]:start[1] + w]
        warp = lambda s: np.stack([warp_with_coord_map(p, cmap) for p in s])                        # noqa: E731
        s = np.stack([warp(flat[:, c]) for c in range(flat.shape[1])], axis=1)
        s[:, 2] = np.clip(s[:, 2].astype(np.float32) - ALPHA[v] * s[:, 1].astype(np.float32), 0, None).astype(s.dtype)
        stacks.append(s)
        masks.append(warp(tifffile.imread(data(f"{MASKS}/{v}_unmix_nucmask.tif")).astype(np.int32)))
        c = load_cells("matched", (mouse, ROI, v), pipeline)
        z = c.matched_centroid_z_vox.astype(float) + c.distance_above_collagen_um.astype(float) / Z_UM
        collagen.append(float(np.median(z[np.isfinite(z)])))
    moves = [(np.eye(2), np.zeros(2))]
    for a, b in zip(stacks, stacks[1:]):
        R, t = movement(a[:, 2], b[:, 2], int(round(np.median(collagen))), valid)
        moves.append((moves[-1][0] @ R, moves[-1][0] @ t + moves[-1][1]))
    filled = np.all([moved(np.ones((h, w), np.float32), *m) > 0.5 for m in moves], axis=0)
    rect = largest_rectangle(filled)
    cut = np.s_[rect[0]:rect[0] + rect[2], rect[1]:rect[1] + rect[3]]
    shifts = [int(round(collagen[0] - z)) for z in collagen]
    z0, z1 = min(shifts), max(len(m) + s for m, s in zip(masks, shifts))
    nuc = np.zeros((len(VISITS), z1 - z0, rect[2], rect[3]), np.uint16)
    maps, n = {}, 0
    for k, (v, m, s) in enumerate(zip(VISITS, masks, shifts)):
        m = np.stack([moved(p, *moves[k])[cut] for p in m])
        labels = np.unique(m)[1:]
        number = np.zeros(labels.max() + 1, np.uint16)
        number[labels] = np.arange(n + 1, n + 1 + len(labels))
        maps[v] = {str(n + 1 + i): int(l) for i, l in enumerate(labels)}
        n += len(labels)
        nuc[k, s - z0:s - z0 + len(m)] = number[m]
    has = np.flatnonzero((nuc > 0).any(axis=(0, 2, 3)))                                             # the planes with nuclei at any visit
    lo, hi = int(has[0]), int(has[-1]) + 1
    tifffile.imwrite(out / f"{FIELD}_nucmask_prealign.tif", nuc[:, lo:hi], compression="zlib", metadata={"axes": "TZYX"})
    res = np.zeros((len(VISITS), z1 - z0, stacks[0].shape[1], rect[2], rect[3]), stacks[0].dtype)
    for k, (st, s) in enumerate(zip(stacks, shifts)):
        res[k, s - z0:s - z0 + len(st)] = np.stack([[moved(p, *moves[k])[cut] for p in plane] for plane in st])
    tifffile.imwrite(out / f"{FIELD}_timelapse_prealign.tif", res[:, lo:hi], imagej=True, metadata={"axes": "TZCYX", "spacing": Z_UM, "unit": "um"},
                     resolution=(1.0 / XY_UM, 1.0 / XY_UM))
    (out / f"{FIELD}_maps.json").write_text(json.dumps(maps, indent=1))
    corr = {v: dict(theta_deg=float(np.degrees(np.arctan2(R[1, 0], R[0, 0]))), t_yx_px=[float(q) for q in t]) for v, (R, t) in zip(VISITS, moves)}
    meta = dict(animal=mouse, roi=ROI, tps=VISITS, unmix_alpha=ALPHA, flat_to_matched_offset_rrc=[int(q) for q in start], corr_cumulative=corr,
                warp_common_rect=list(rect), z_range_trimmed=[z0 + lo, z0 + hi], z_shifts=shifts, bm_ref_z_slices=[round(z, 2) for z in collagen],
                xy_um=XY_UM, z_um=Z_UM, stack_shape_TZYX=[len(VISITS), hi - lo, rect[2], rect[3]])
    (out / f"{FIELD}_prealign_meta.json").write_text(json.dumps(meta, indent=1))
    print(FIELD, "stack", res[:, lo:hi].shape, "offset", start, "rectangle", rect, "z shifts", shifts, {v: len(m) for v, m in maps.items()}, flush=True)


if __name__ == "__main__":
    main()
