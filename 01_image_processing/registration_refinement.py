"""Fine registration of two visits: phase correlation of the SHG images, then a smooth local shift from matched nuclei."""
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, zoom as _zoom
from scipy.optimize import linear_sum_assignment
from skimage.measure import regionprops
from skimage.registration import phase_cross_correlation
from skimage.transform import EuclideanTransform, warp

PHASE_CORR_UPSAMPLE = 100
PHASE_CORR_MAX_ERROR = 0.9
PHASE_CORR_MAX_SHIFT_PX = 10.0
_PCC_SMOOTH_SIGMA = 1.5


def refine_phase_correlation(ref_mip, mov_mip, coarse_transform,
                             upsample_factor=PHASE_CORR_UPSAMPLE,
                             max_error=PHASE_CORR_MAX_ERROR,
                             max_shift_px=PHASE_CORR_MAX_SHIFT_PX):
    """The transform with the remaining shift between the two SHG images added (phase correlation to 1/100 px) and the correlation
    error. Unchanged when the error is above max_error or the shift above max_shift_px."""
    output_shape = ref_mip.shape
    mov_warped = warp(mov_mip.astype(np.float32), coarse_transform.inverse,
                      output_shape=output_shape, preserve_range=True, order=1)
    if ref_mip.max() == 0 or mov_warped.max() == 0:
        return coarse_transform, 1.0
    ref_smooth = gaussian_filter(ref_mip.astype(np.float64), sigma=_PCC_SMOOTH_SIGMA)
    mov_smooth = gaussian_filter(mov_warped.astype(np.float64), sigma=_PCC_SMOOTH_SIGMA)
    shift, error, _ = phase_cross_correlation(
        ref_smooth,
        mov_smooth,
        upsample_factor=upsample_factor,
        normalization=None,
    )
    if not np.isfinite(error) or not np.all(np.isfinite(shift)):
        return coarse_transform, 1.0
    if error > max_error:
        return coarse_transform, error
    dy, dx = shift
    shift_mag = np.sqrt(dx**2 + dy**2)
    if shift_mag > max_shift_px:
        return coarse_transform, error
    correction = EuclideanTransform(translation=(dx, dy))
    composed = EuclideanTransform(
        matrix=correction.params @ coarse_transform.params
    )
    return composed, error


ANCHOR_MARGIN_PERCENTILE = 50


def extract_nucleus_centroids(label_mask_3d):
    """The centers (z, y, x) of the nuclei of a 3D mask."""
    props = regionprops(label_mask_3d)
    if not props:
        return np.empty((0, 3), dtype=np.float64)
    return np.array([p.centroid for p in props], dtype=np.float64)


def match_nucleus_anchors(ref_xy, mov_xy, transform,
                          gate_percentile=97.5,
                          margin_percentile=ANCHOR_MARGIN_PERCENTILE,
                          xy_um=0.27):
    """Pairs of the same nucleus in two visits after the transform (points as x, y in pixels).

    Pairs further apart than the gate are not allowed: the gate is the 97.5th percentile of the distances of mutual nearest
    neighbors. The pairs are the assignment with the smallest total distance, and only the half with the clearest choice (the
    next possible partner much further away) is returned."""
    mov_xy_warped = transform(mov_xy)
    n_ref, n_mov = len(ref_xy), len(mov_xy_warped)
    if n_ref == 0 or n_mov == 0:
        return {"ref_idx": np.array([], int), "mov_idx": np.array([], int),
                "gate_um": 0.0, "n_total": 0, "margins": np.array([])}
    dx = ref_xy[:, 0:1] - mov_xy_warped[:, 0:1].T
    dy = ref_xy[:, 1:2] - mov_xy_warped[:, 1:2].T
    dist_px = np.sqrt(dx**2 + dy**2)
    dist_um = dist_px * xy_um

    mnn_dists = []
    for i in range(n_ref):
        j = dist_um[i].argmin()
        if dist_um[:, j].argmin() == i:
            mnn_dists.append(dist_um[i, j])
    if not mnn_dists:
        return {"ref_idx": np.array([], int), "mov_idx": np.array([], int),
                "gate_um": 0.0, "n_total": 0, "margins": np.array([])}
    gate_um = float(np.percentile(mnn_dists, gate_percentile))

    SENTINEL = 1e9
    cost = dist_um.copy()
    cost[cost > gate_um] = SENTINEL
    N = n_ref + n_mov
    padded = np.full((N, N), SENTINEL)
    padded[:n_ref, :n_mov] = cost
    within_gate = cost[cost < SENTINEL]
    bd_cost = float(np.percentile(within_gate, 90)) if len(within_gate) else gate_um
    bd_cost = max(bd_cost, within_gate.max() if len(within_gate) else gate_um)
    np.fill_diagonal(padded[:n_ref, n_mov:], bd_cost)
    np.fill_diagonal(padded[n_ref:, :n_mov], bd_cost)
    padded[n_ref:, n_mov:] = 1e-6
    row_idx, col_idx = linear_sum_assignment(padded)

    ref_matched, mov_matched, costs, margins = [], [], [], []
    for r, c in zip(row_idx, col_idx):
        if r < n_ref and c < n_mov and padded[r, c] < SENTINEL:
            ref_matched.append(r)
            mov_matched.append(c)
            costs.append(padded[r, c])
            row_costs = sorted([padded[r, j] for j in range(n_mov)
                                if j != c and padded[r, j] < SENTINEL])
            margin = row_costs[0] - padded[r, c] if row_costs else SENTINEL
            margins.append(margin)

    if not margins:
        return {"ref_idx": np.array([], int), "mov_idx": np.array([], int),
                "gate_um": gate_um, "n_total": 0, "margins": np.array([])}

    margins = np.array(margins)
    threshold = np.percentile(margins, 100 - margin_percentile)
    keep = margins >= threshold
    return {
        "ref_idx": np.array(ref_matched)[keep],
        "mov_idx": np.array(mov_matched)[keep],
        "gate_um": gate_um,
        "n_total": int(keep.sum()),
        "margins": margins[keep],
    }


TILE_SIZE_UM = 80
MIN_ANCHORS_PER_TILE = 5
TILE_SMOOTH_SIGMA_UM = 40
MAX_LOCAL_SHIFT_UM = 5.0


def build_local_field(ref_xy_px, residuals_px, output_shape,
                      tile_size_px, min_anchors=MIN_ANCHORS_PER_TILE,
                      sigma_px=None, max_shift_px=None,
                      return_metrics=False):
    """The local shift (dx, dy) of every pixel: the median shift of the pairs in tiles, filled where a tile has fewer than min_anchors
    pairs, and smoothed."""
    H, W = output_shape
    if sigma_px is None:
        sigma_px = tile_size_px / 2.0
    if max_shift_px is None:
        max_shift_px = MAX_LOCAL_SHIFT_UM / 0.27

    n_tiles_x = max(1, int(np.ceil(W / tile_size_px)))
    n_tiles_y = max(1, int(np.ceil(H / tile_size_px)))

    tile_dx = np.zeros((n_tiles_y, n_tiles_x))
    tile_dy = np.zeros((n_tiles_y, n_tiles_x))
    tile_populated = np.zeros((n_tiles_y, n_tiles_x), dtype=bool)

    for ty in range(n_tiles_y):
        for tx in range(n_tiles_x):
            x_lo, x_hi = tx * tile_size_px, (tx + 1) * tile_size_px
            y_lo, y_hi = ty * tile_size_px, (ty + 1) * tile_size_px
            in_tile = ((ref_xy_px[:, 0] >= x_lo) & (ref_xy_px[:, 0] < x_hi) &
                       (ref_xy_px[:, 1] >= y_lo) & (ref_xy_px[:, 1] < y_hi))
            if in_tile.sum() >= min_anchors:
                tile_dx[ty, tx] = np.median(residuals_px[in_tile, 0])
                tile_dy[ty, tx] = np.median(residuals_px[in_tile, 1])
                tile_populated[ty, tx] = True

    if tile_populated.any() and not tile_populated.all():
        weight = tile_populated.astype(np.float64)
        weighted_dx = tile_dx * weight
        weighted_dy = tile_dy * weight
        sigma_tiles = max(1.0, sigma_px / tile_size_px)
        smooth_w = gaussian_filter(weight, sigma=sigma_tiles)
        smooth_dx = gaussian_filter(weighted_dx, sigma=sigma_tiles)
        smooth_dy = gaussian_filter(weighted_dy, sigma=sigma_tiles)
        fill = ~tile_populated & (smooth_w > 1e-10)
        tile_dx[fill] = smooth_dx[fill] / smooth_w[fill]
        tile_dy[fill] = smooth_dy[fill] / smooth_w[fill]

    scale_y = H / n_tiles_y
    scale_x = W / n_tiles_x
    field_dx = _zoom(tile_dx, (scale_y, scale_x), order=1)[:H, :W]
    field_dy = _zoom(tile_dy, (scale_y, scale_x), order=1)[:H, :W]
    field_dx = gaussian_filter(field_dx, sigma=sigma_px)
    field_dy = gaussian_filter(field_dy, sigma=sigma_px)
    field = np.stack([field_dx, field_dy]).astype(np.float32)

    if return_metrics:
        magnitudes = np.sqrt(tile_dx**2 + tile_dy**2)
        flagged = int((magnitudes > max_shift_px).sum())
        underpopulated = int((~tile_populated).sum())
        metrics = {
            "n_tiles": int(n_tiles_x * n_tiles_y),
            "underpopulated_tiles": underpopulated,
            "flagged_tiles": flagged,
            "magnitude_median_px": float(np.median(magnitudes[tile_populated])) if tile_populated.any() else 0.0,
            "magnitude_p95_px": float(np.percentile(magnitudes[tile_populated], 95)) if tile_populated.any() else 0.0,
        }
        return field, metrics
    return field


def compose_coordinate_map(global_rigid, local_field, output_shape):
    """For every pixel of the reference frame its place (row, column) in the moving image: the transform, then the local shift."""
    H, W = output_shape
    yy, xx = np.meshgrid(np.arange(H, dtype=np.float64),
                         np.arange(W, dtype=np.float64), indexing='ij')
    out_xy = np.column_stack([xx.ravel(), yy.ravel()])
    src_xy = global_rigid.inverse(out_xy)
    src_x = src_xy[:, 0].reshape(H, W)
    src_y = src_xy[:, 1].reshape(H, W)
    if local_field is not None:
        src_x += local_field[0]
        src_y += local_field[1]
    return np.array([src_y, src_x])


def warp_with_coord_map(source_2d, coord_map, cval=0):
    """An image sampled at the given places by nearest neighbor: values and labels stay as they are."""
    dtype = source_2d.dtype
    result = map_coordinates(source_2d, coord_map, order=0, mode='constant', cval=cval)
    return result.astype(dtype)
