"""The collagen surface: the height of the top of the dermal collagen in every column of the image.

1. shg_edge_surface: in every column of the second-harmonic (SHG) channel, the first strong rise of the signal from the top.
   Columns with a weak rise count less, columns far from their surroundings are left out, and the surface is smoothed.
2. nucleus_floor: the bottom edge of the dense layer of epidermal nuclei in the 3D nucleus masks.
3. join: where the SHG signal is weak (shg_confidence), the SHG surface is moved toward the nucleus floor by at most 8 slices. Where the signal
   is strong it stays.
collagen_surface() runs the three. All heights are in slices from the top of the stack.

A limit of step 1: in a column with very low contrast the first noise peak can be taken for the collagen.
"""
import numpy as np
from scipy.ndimage import binary_dilation, gaussian_filter, median_filter

# the confidence of the SHG signal
MEDIAN_XY = 5
COARSE_XY, COARSE_Z, FINE_XY, FINE_Z = 12.0, 2.5, 6.0, 1.5      # smoothing (px, slices): first search, second search
WINDOW = 7                  # the second search looks this far (slices) from the first one's edge
SKIP_TOP = 0.25             # this top share of the stack is skipped (autofluorescence)
EDGE_CENTER, EDGE_SLOPE = 0.3, 4.0      # sigmoid of the edge strength
UNIQUE_RATIO = 2.0          # an edge less than twice as strong as the next one counts less
# the SHG surface
EDGE_FRACTION = 0.70        # a rise counts when it reaches this fraction of the column's strongest rise
TOP_BUFFER = 4              # the top slices are ignored (air, mounting medium)
CONF_GATE_PCT = 20.0        # the weakest columns (percent) do not count
SIGMA_INIT, SIGMA_FINAL, SIGMA_POLISH = 6.0, 15.0, 8.0      # smoothing (px): while outliers are sought, last pass, after it
MAD_K = 3.5                 # a column further than this many scaled MADs from the surface is an outlier
DILATE_PX = 4               # outliers are widened by this (px)
N_ITER = 2
# joining the two surfaces
JOIN = dict(cscale=0.12, w0=3.0, lam=2.0, tol=2.0, n_iter=200, conf_floor=0.05, support_floor=0.35, ramp_width=0.07, cap=8.0)


def shg_confidence(shg_raw):
    """How clear the collagen's edge is in every column of the SHG volume (0 to 1).

    The edge is the strongest rise of the signal. It is searched in a strongly smoothed volume and again near that height in a less
    smoothed one. It is clear when it is strong and when no other rise is nearly as strong. The weakest 5% of columns get 0."""
    Z, Y, X = shg_raw.shape

    shg_c = median_filter(shg_raw, size=(1, MEDIAN_XY, MEDIAN_XY))
    shg_c = gaussian_filter(shg_c, sigma=(0.0, COARSE_XY, COARSE_XY))
    shg_c = gaussian_filter(shg_c, sigma=(COARSE_Z, 0.0, 0.0))

    z_zero_end = max(1, int(Z * SKIP_TOP))
    z_buffer = int(np.ceil(3 * COARSE_Z))
    z_start = max(z_zero_end + z_buffer, int(Z * SKIP_TOP))

    search_c = shg_c[z_start:]
    log_c = np.log1p(np.maximum(search_c, 0))
    grad_c = np.maximum(np.diff(log_c, axis=0), 0)
    k_coarse = np.argmax(grad_c, axis=0)
    z_coarse = z_start + k_coarse

    shg_f = median_filter(shg_raw, size=(1, MEDIAN_XY, MEDIAN_XY))
    shg_f = gaussian_filter(shg_f, sigma=(0.0, FINE_XY, FINE_XY))
    shg_f = gaussian_filter(shg_f, sigma=(FINE_Z, 0.0, 0.0))

    log_f = np.log1p(np.maximum(shg_f, 0))
    grad_f = np.maximum(np.diff(log_f, axis=0), 0)

    win_lo = np.clip(z_coarse - WINDOW, z_start, Z - 2).astype(np.int32)
    win_hi = np.clip(z_coarse + WINDOW, z_start, Z - 2).astype(np.int32)
    z_idx = np.arange(grad_f.shape[0])[:, None, None]
    in_window = (z_idx >= win_lo[None]) & (z_idx <= win_hi[None])
    grad_w = np.where(in_window, grad_f, 0.0)

    k_fine = np.argmax(grad_w, axis=0).astype(np.int32)
    k_safe = np.clip(k_fine, 1, grad_f.shape[0] - 2)
    yy, xx = np.mgrid[:Y, :X]
    g_peak = grad_f[k_safe, yy, xx]

    grad_copy = grad_w.copy()
    for delta in range(-3, 4):
        idx = np.clip(k_safe + delta, 0, grad_copy.shape[0] - 1)
        grad_copy[idx, yy, xx] = 0.0
    second_peak = grad_copy.max(axis=0)

    prominence = g_peak / (second_peak + 1e-10)
    prominence_conf = np.clip(1.0 - 1.0 / np.maximum(prominence, 1.0 + 1e-10), 0, 1)

    edge_pos = g_peak[g_peak > 0]
    edge_q90 = np.percentile(edge_pos, 90) if edge_pos.size else 1.0
    edge_norm = g_peak / (edge_q90 + 1e-6)
    edge_conf = 1.0 / (
        1.0
        + np.exp(
            -(edge_norm - EDGE_CENTER) * EDGE_SLOPE
        )
    )

    confidence = (
        edge_conf ** 0.5
        * prominence_conf ** 0.5
    )
    uniq_scale = np.where(
        prominence < UNIQUE_RATIO,
        (prominence / UNIQUE_RATIO) ** 2.0,
        1.0,
    )
    confidence *= np.clip(uniq_scale, 0, 1)

    col_max = shg_f[z_start:].max(axis=0)
    no_signal = col_max < np.percentile(col_max, 5)
    confidence[no_signal] = 0.0

    return confidence.astype(np.float32)


def _step_to_local_max(grad_pos, k, window=6):
    """The nearest local maximum within `window` slices below index k: the threshold is crossed on the rise before the peak."""
    Zg, Y, X = grad_pos.shape
    yy, xx = np.mgrid[0:Y, 0:X]
    z_offsets = np.arange(window, dtype=np.int32)
    z_window = np.minimum(k[None] + z_offsets[:, None, None], Zg - 1)
    vals = grad_pos[z_window, yy[None], xx[None]]  # (window, Y, X)
    return (k + vals.argmax(axis=0).astype(np.int32)).astype(np.int32)


def _parabolic_subvoxel(grad_pos, k):
    """Index k moved to the top of the parabola through its three samples (no move when k is not a local maximum)."""
    Zg, Y, X = grad_pos.shape
    k_safe = np.clip(k, 1, Zg - 2)
    yy, xx = np.mgrid[0:Y, 0:X]
    s0 = grad_pos[k_safe - 1, yy, xx]
    s1 = grad_pos[k_safe, yy, xx]
    s2 = grad_pos[k_safe + 1, yy, xx]
    den = s0 - 2.0 * s1 + s2
    is_local_max = (s1 >= s0) & (s1 >= s2)
    off = np.zeros_like(s1, dtype=np.float32)
    valid = (np.abs(den) > 1e-6) & is_local_max
    off[valid] = 0.5 * (s0[valid] - s2[valid]) / den[valid]
    return np.clip(off, -0.75, 0.75).astype(np.float32) + k_safe.astype(np.float32)


def _first_edges(shg):
    """Per column the height of the first strong rise of the SHG signal and its confidence (0-1)."""
    Z, Y, X = shg.shape
    vol = gaussian_filter(shg, sigma=(2.0, 2.0, 2.0))
    vol = np.where(np.isfinite(vol), vol, 0.0)
    # a floor at the 25th percentile of the signal, so that the step from empty (zero) slices is not taken for collagen
    nz = vol[vol > 0]
    floor_val = float(np.percentile(nz, 25.0)) if nz.size else 0.0
    vol = np.maximum(vol, floor_val)

    log_v = np.log1p(np.maximum(vol, 0.0))
    grad = np.diff(log_v, axis=0)
    grad_pos = np.maximum(grad, 0.0).astype(np.float32)
    grad_pos[:TOP_BUFFER] = 0.0

    col_max = grad_pos.max(axis=0, keepdims=True)
    safe_max = np.where(col_max > 1e-6, col_max, 1.0)
    above = grad_pos >= (safe_max * EDGE_FRACTION)
    first_idx = np.argmax(above, axis=0).astype(np.int32)
    has_signal = above.any(axis=0)
    peak_idx = _step_to_local_max(grad_pos, first_idx)
    z_first = _parabolic_subvoxel(grad_pos, peak_idx)

    yy = np.arange(Y)[:, None].repeat(X, axis=1)
    xx = np.arange(X)[None, :].repeat(Y, axis=0)
    peak_val = grad_pos[peak_idx, yy, xx]
    q90 = float(np.percentile(peak_val[has_signal], 90)) if has_signal.any() else 1e-6
    if q90 < 1e-6:
        q90 = max(1e-6, float(peak_val.max()))
    conf = np.clip(peak_val / q90, 0.0, 1.0)
    conf[~has_signal] = 0.0
    return z_first, conf


def _smooth_with_mask(z_clip, w, mask, sigma):
    """Weighted Gaussian smoothing without the masked columns. Columns without any support take the nearest value."""
    w = np.where(mask, 0.0, w)
    num = gaussian_filter(z_clip * w, sigma=sigma, mode="nearest")
    den = gaussian_filter(w, sigma=sigma, mode="nearest")
    supported = den > 1e-6
    with np.errstate(invalid="ignore", divide="ignore"):
        result = np.where(supported, num / den, 0.0)
    if not supported.all() and supported.any():
        from scipy.interpolate import griddata
        ys, xs = np.where(supported)
        ya, xa = np.where(~supported)
        result[~supported] = griddata((ys, xs), result[supported], (ya, xa), method="nearest")
    return result


def _outliers(z_collagen, surf):
    resid = z_collagen - surf
    med = float(np.median(resid))
    mad = float(np.median(np.abs(resid - med)))
    return np.abs(resid - med) > MAD_K * 1.4826 * (mad + 1e-3)


def shg_edge_surface(shg_3d):
    """The collagen surface (Y, X) from the SHG volume (Z, Y, X)."""
    shg = np.asarray(shg_3d, dtype=np.float32)
    shg = np.where(np.isfinite(shg), shg, 0.0)
    z_collagen, conf = _first_edges(shg)

    good = conf >= float(np.percentile(conf, CONF_GATE_PCT))
    z_good = z_collagen[good] if good.any() else z_collagen.ravel()
    z_clip = np.clip(z_collagen, float(np.percentile(z_good, 2.0)), float(np.percentile(z_good, 98.0)))
    weight = np.where(good, conf.astype(np.float32) ** 2, 0.0)

    mask = np.zeros_like(z_collagen, dtype=bool)
    surf = _smooth_with_mask(z_clip, weight, mask, sigma=SIGMA_INIT)
    for i in range(1, N_ITER + 1):
        mask = binary_dilation(mask | _outliers(z_collagen, surf), structure=np.ones((2 * DILATE_PX + 1,) * 2, dtype=bool))
        surf = _smooth_with_mask(z_clip, weight, mask, sigma=SIGMA_FINAL if i == N_ITER else SIGMA_INIT)
    surf = gaussian_filter(surf, sigma=SIGMA_POLISH, mode="nearest")
    return median_filter(surf, size=3).astype(np.float32)


def _nucleus_density(nuc_masks, sig_xy=8, sig_z=1.5):
    return gaussian_filter((nuc_masks > 0).astype(np.float32), sigma=(sig_z, sig_xy, sig_xy))


def nucleus_floor(dens, frac=0.35):
    """Per column the deepest height reached downward from the density peak while the density stays at least frac of the peak: the bottom edge of the
    dense epidermal layer (single nuclei below it do not count). Smoothed."""
    Z, Y, X = dens.shape
    peakz = np.argmax(dens, axis=0)
    above = dens >= (frac * np.maximum(np.max(dens, axis=0), 1e-6))[None]
    floor = peakz.astype(np.float32).copy()
    done = np.zeros((Y, X), bool)
    for z in range(Z):
        at = z >= peakz
        drop = at & (~above[z]) & (~done)
        floor = np.where(at & above[z] & (~done), z, floor)
        done = done | drop
    return gaussian_filter(median_filter(floor, size=15), 12)


def nucleus_support(dens, z_cell):
    """The nucleus density at the floor (1 where the layer is dense)."""
    zi = np.clip(np.rint(np.nan_to_num(z_cell, nan=0)).astype(int), 0, dens.shape[0] - 1)
    samp = np.take_along_axis(dens, zi[None], axis=0)[0]
    ref = np.percentile(samp[np.isfinite(z_cell)], 75) if np.isfinite(z_cell).any() else 1.0
    return (samp / max(ref, 1e-6)).astype(np.float32)


def _neighbor_sum(z):
    s = np.zeros_like(z)
    s[1:, :] += z[:-1, :]; s[0, :] += z[0, :]
    s[:-1, :] += z[1:, :]; s[-1, :] += z[-1, :]
    s[:, 1:] += z[:, :-1]; s[:, 0] += z[:, 0]
    s[:, :-1] += z[:, 1:]; s[:, -1] += z[:, -1]
    return s


def join(z_shg, conf, z_cell, support, cscale, w0, lam, tol, n_iter, conf_floor, support_floor, ramp_width, cap):
    """The SHG surface moved toward the nucleus floor where the SHG confidence is low: the smooth surface that balances both.

    The floor's usual distance from the collagen is its median distance where the confidence is at least 0.5. The floor counts only
    where it lies deeper than the SHG surface, where the nuclei at the floor are dense (support), and where the confidence is
    above conf_floor. No column moves by more than cap slices."""
    z_shg = np.asarray(z_shg, np.float32)
    z_cell = np.asarray(z_cell, np.float32)
    finite = np.isfinite(z_cell)
    z_cell = np.where(finite, z_cell, z_shg)
    c = np.clip(conf, 0, 1).astype(np.float32)
    sure = conf >= 0.5
    delta = float(np.median(z_shg[sure] - z_cell[sure])) if sure.any() else 0.0
    target_cell = z_cell + delta
    w_shg = (c / cscale) ** 2
    gate = np.clip((target_cell - z_shg) / max(tol, 1e-6), 0, 1)
    w_cell = (1 - c) * gate * w0
    w_cell = w_cell * np.clip(np.asarray(support, np.float32) / max(support_floor, 1e-6), 0, 1)
    w_cell = w_cell * np.clip((c - conf_floor) / ramp_width, 0, 1)
    w_cell = np.where((c < conf_floor) | (~finite), 0.0, w_cell)
    W = w_shg + w_cell
    b = w_shg * z_shg + w_cell * target_cell
    z = z_shg.copy()
    for _ in range(n_iter):
        z = (b + lam * _neighbor_sum(z)) / (W + 4 * lam)
    z = z_shg + np.clip(z - z_shg, -cap, cap)
    return z.astype(np.float32), float((w_cell > 0.05).mean())


def collagen_surface(shg, nuc_masks):
    """(surface, the SHG surface alone, share of columns moved by the nucleus floor) of one stack from its SHG channel and its 3D
    nucleus masks."""
    z_shg = shg_edge_surface(shg)
    dens = _nucleus_density(nuc_masks)
    z_cell = nucleus_floor(dens)
    z, fired = join(z_shg, shg_confidence(shg), z_cell, nucleus_support(dens, z_cell), **JOIN)
    return z, z_shg, fired
