"""Is channel 0 of a stack the second-harmonic (SHG) signal of the collagen? Checked before a stack is flattened.

The collagen lies below the epidermis, so SHG is the channel whose signal lies deepest: by the center of its profile over depth, and
by its peak unless the center leads clearly. A deep channel with the texture of packed nuclei or keratin, or without texture, is
refused. When the depths are too close the check refuses to decide, and the stack is left out.
CHANNEL_GUARD=0 turns the check off. run_settings/by_hand.json lists those of the paper's visits that were processed without it.

A limit: the texture tells collagen from nuclei and keratin only. Another deep channel without that texture would pass.
"""
import logging
import os

import numpy as np

logger = logging.getLogger(__name__)

MARGIN_SLICES = 3.0            # the center must lie this much (slices) below the next channel's
PEAK_OVERRIDE_MARGIN = 6.0     # with a lead larger than this the peak need not agree: one bright spot can move a peak
FIBCOV_MAX = 0.40              # more oriented texture than this: nuclei or keratin
GLCM_MIN = 20.0                # less contrast than this: no texture
_K_SLICES = 8                  # the texture is measured on the channel's 8 brightest slices at a width of at most 640 px
_MAX_SIDE = 640
EPS = 1e-8


def guard_enabled() -> bool:
    """False with CHANNEL_GUARD=0."""
    return os.environ.get("CHANNEL_GUARD", "1") != "0"


class ChannelValidationError(RuntimeError):
    """Channel 0 is not SHG, or it cannot be decided."""


def _zprofile(chan_zyx):
    return np.asarray(chan_zyx, dtype=np.float64).mean(axis=(1, 2))


def _depth_features(chan_zyx):
    """The slice of the peak and of the center of a channel's mean profile over depth."""
    prof = _zprofile(chan_zyx)
    z = prof.shape[0]
    if z == 0 or prof.max() <= prof.min():
        return float("nan"), float("nan")
    peak_z = float(np.argmax(prof))
    centroid_z = float(np.sum(np.arange(z) * prof) / (prof.sum() + EPS))
    return peak_z, centroid_z


def _signal_band(chan_zyx, k):
    """The k brightest slices of a channel."""
    prof = _zprofile(chan_zyx)
    z = prof.shape[0]
    if z == 0:
        return np.array([], dtype=int)
    return np.sort(np.argsort(prof)[::-1][: int(min(k, z))])


def _norm01(img2d):
    img = np.asarray(img2d, dtype=np.float32)
    lo, hi = np.percentile(img, 1), np.percentile(img, 99)
    if hi <= lo:
        return np.zeros_like(img)
    return np.clip((img - lo) / (hi - lo), 0.0, 1.0)


def _downsample(img2d, max_side):
    h, w = img2d.shape
    if max(h, w) <= max_side:
        return img2d
    from skimage.transform import resize
    s = max_side / max(h, w)
    return resize(img2d, (int(round(h * s)), int(round(w * s))),
                  order=1, anti_aliasing=True, preserve_range=True).astype(np.float32)


def _fiber_coverage(img01, mask, sigma=2.0, coh_thr=0.5):
    """The share of the bright pixels whose surroundings are oriented (structure tensor)."""
    if mask.sum() < 16:
        return float("nan")
    from skimage.feature import structure_tensor, structure_tensor_eigenvalues
    Axx, Axy, Ayy = structure_tensor(img01.astype(np.float32), sigma=sigma,
                                     mode="reflect", order="rc")
    l1, l2 = structure_tensor_eigenvalues([Axx, Axy, Ayy])
    coh = (l1 - l2) / (l1 + l2 + EPS)
    return float((coh[mask] > coh_thr).mean())


def _glcm_contrast(img01, mask, levels=32):
    """The contrast of the bright pixels' texture (gray-level co-occurrence)."""
    if mask.sum() < 64:
        return float("nan")
    from skimage.feature import graycomatrix, graycoprops
    q = (np.clip(img01, 0, 1) * (levels - 1)).astype(np.uint8)
    q[~mask] = 0
    glcm = graycomatrix(q, distances=[1],
                        angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
                        levels=levels, symmetric=True, normed=True)
    return float(graycoprops(glcm, "contrast").mean())


def guard_features(vol_zcyx, k_slices=_K_SLICES, max_side=_MAX_SIDE):
    """Depth and texture of every channel (median over its brightest slices)."""
    vol = np.asarray(vol_zcyx)
    feats = {}
    for c in range(vol.shape[1]):
        chan = vol[:, c].astype(np.float32)
        peak_z, centroid_z = _depth_features(chan)
        fc, gl = [], []
        for zi in _signal_band(chan, k_slices):
            img = _norm01(_downsample(chan[zi], max_side))
            thr = np.percentile(img, 70)
            m = img > max(thr, 1e-3)
            fc.append(_fiber_coverage(img, m))
            gl.append(_glcm_contrast(img, m))
        fc = np.asarray(fc, float); gl = np.asarray(gl, float)
        feats[c] = {
            "peak_z": peak_z, "centroid_z": centroid_z,
            "fiber_coverage": float(np.nanmedian(fc)) if np.isfinite(fc).any() else float("nan"),
            "glcm_contrast": float(np.nanmedian(gl)) if np.isfinite(gl).any() else float("nan"),
        }
    return feats


def _rank(feats, key):
    items = [(c, f.get(key, np.nan)) for c, f in feats.items()]
    items = [(c, v) for c, v in items if np.isfinite(v)]
    items.sort(key=lambda t: t[1], reverse=True)
    return items


def predict_shg(feats):
    """The channel that is SHG, or abstain with the reason."""
    if len(feats) < 2:
        return {"pred_ch": None, "abstain": True, "reason": "need >=2 channels",
                "confidence": 0.0, "detail": {}}
    cz, pz = _rank(feats, "centroid_z"), _rank(feats, "peak_z")
    if not cz or not pz:
        return {"pred_ch": None, "abstain": True, "reason": "no depth profile",
                "confidence": 0.0, "detail": {}}
    cand = cz[0][0]
    margin = cz[0][1] - (cz[1][1] if len(cz) > 1 else cz[0][1])
    detail = {"cand": cand,
              "centroid": {c: round(v, 1) for c, v in cz},
              "peak": {c: round(v, 0) for c, v in pz},
              "centroid_margin": round(float(margin), 1),
              "fiber_coverage_cand": round(float(feats[cand].get("fiber_coverage", np.nan)), 3),
              "glcm_contrast_cand": round(float(feats[cand].get("glcm_contrast", np.nan)), 1)}
    if margin < MARGIN_SLICES:
        return {"pred_ch": None, "abstain": True, "confidence": 0.0, "detail": detail,
                "reason": f"shallow depth margin {margin:.1f} < {MARGIN_SLICES} slices"}
    peak_agrees = pz[0][0] == cand
    if not peak_agrees and margin < PEAK_OVERRIDE_MARGIN:
        return {"pred_ch": None, "abstain": True, "confidence": 0.0, "detail": detail,
                "reason": f"depth disagreement (centroid->ch{cand}, peak->ch{pz[0][0]}) "
                          f"with borderline centroid margin {margin:.1f} < "
                          f"{PEAK_OVERRIDE_MARGIN} -> no dominantly-deep channel"}
    fibcov = feats[cand].get("fiber_coverage", np.nan)
    fibcov = 0.0 if not np.isfinite(fibcov) else fibcov
    if fibcov > FIBCOV_MAX:
        return {"pred_ch": None, "abstain": True, "confidence": 0.0, "detail": detail,
                "reason": f"deepest ch{cand} is nucleus/keratin-like "
                          f"(fiber_coverage {fibcov:.2f} > {FIBCOV_MAX}) -> not collagen"}
    glcm = feats[cand].get("glcm_contrast", np.nan)
    if np.isfinite(glcm) and glcm < GLCM_MIN:
        return {"pred_ch": None, "abstain": True, "confidence": 0.0, "detail": detail,
                "reason": f"deepest ch{cand} lacks collagen texture "
                          f"(glcm_contrast {glcm:.1f} < {GLCM_MIN})"}
    conf = (0.6 * float(np.clip(margin / 10.0, 0, 1))
            + 0.4 * float(np.clip((FIBCOV_MAX - fibcov) / FIBCOV_MAX, 0, 1)))
    reason = "ok"
    if not peak_agrees:
        conf *= 0.7
        reason = f"ok (centroid-led; peak->ch{pz[0][0]} from a deep spike)"
    return {"pred_ch": int(cand), "abstain": False, "reason": reason,
            "confidence": round(conf, 3), "detail": detail}


def validate_channel_order(vol_zcyx, shg_ch=0):
    """(is channel shg_ch SHG, the features, the reason)."""
    vol = np.asarray(vol_zcyx)
    if vol.ndim != 4 or vol.shape[1] < 3:
        return False, {}, f"expected (Z,C>=3,Y,X), got {vol.shape}"
    feats = guard_features(vol)
    pred = predict_shg(feats)
    scores = {f"ch{c}": feats[c] for c in feats}
    scores["_pred"] = pred
    if pred["abstain"]:
        return False, scores, f"abstain: {pred['reason']}"
    if pred["pred_ch"] != shg_ch:
        return False, scores, (f"ch{shg_ch} is not SHG; SHG looks like "
                               f"ch{pred['pred_ch']} ({pred['reason']})")
    return True, scores, "ok"


def assert_shg_channel(vol_zcyx, shg_ch=0, label=""):
    """Raise ChannelValidationError unless channel shg_ch is SHG. The caller leaves the stack out."""
    if not guard_enabled():
        logger.info(f"[CHANNEL-GUARD] {label}: DISABLED (CHANNEL_GUARD=0)")
        return {}
    ok, scores, reason = validate_channel_order(vol_zcyx, shg_ch)
    pred = scores.get("_pred", {}) if isinstance(scores, dict) else {}
    if not ok:
        msg = f"[CHANNEL-GUARD] {label}: {reason}"
        logger.error(msg + f" | detail={pred.get('detail', {})}")
        raise ChannelValidationError(msg)
    logger.info(f"[CHANNEL-GUARD] {label}: OK (SHG=ch{pred.get('pred_ch')}, "
                f"conf={pred.get('confidence')}) | {pred.get('detail', {})}")
    return scores
