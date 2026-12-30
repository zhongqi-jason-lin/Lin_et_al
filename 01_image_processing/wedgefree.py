"""Crop the registered stacks of a field to the largest rectangle that all visits share.

After registration each visit's stack has empty wedges at its edges. Step 6 finds the largest rectangle without any
(rect_bounds in <field>_valid_ife.npz). Here everything is cut to it:
    registered/<field>_crop_<visit>_p3.tif                       the registered stacks (blue SHG, green reporter, magenta H2B)
    <visit>/*_flat_refined_matched_nucleus_masks.tif             their nucleus masks
    registered/<field>_valid_ife.npz, <field>_crop_info.json     the masks of the shared region and the record of the crop
A field that was already cropped is left as it is.
"""
import glob
import json
from pathlib import Path

import numpy as np
import tifffile

CROP_SUFFIX = "_p3.tif"                    # the name of the collagen surface the stacks were flattened with


def resolve_crop_tif(reg, roi, tp):
    """The registered stack of one visit: cropped if it exists, else as registered, else None."""
    for path in (Path(reg) / f"{roi}_crop_{tp}{CROP_SUFFIX}", Path(reg) / f"{roi}_crop_{tp}.tif"):
        if path.exists():
            return path
    return None


def _lut(color):
    r = np.arange(256, dtype=np.uint8); z = np.zeros(256, dtype=np.uint8)
    return {"blue": np.stack([z, z, r]), "green": np.stack([z, r, z]), "magenta": np.stack([r, z, r])}[color]


def crop_to_shared_rectangle(roi_dir, roi, tps):
    """Crop one field's registered data. Returns (what was done, its numbers)."""
    roi_dir = Path(roi_dir)
    reg = roi_dir / "registered"
    crop_paths = {tp: p for tp, p in ((tp, resolve_crop_tif(reg, roi, tp)) for tp in tps) if p is not None}
    if not crop_paths:
        return "no stacks", None
    ci_path = reg / f"{roi}_crop_info.json"
    ci = json.loads(ci_path.read_text())
    if ci.get("crop_style") == "wedgefree_fullframe":
        return "already cropped", None
    ife = reg / f"{roi}_valid_ife.npz"
    masks = dict(np.load(ife))
    r0, c0, h, w = (int(v) for v in masks["rect_bounds"])
    r1, c1 = r0 + h, c0 + w

    for tp, path in crop_paths.items():
        vol = tifffile.imread(path)
        orig_shape = list(vol.shape[-2:])
        clean = vol[..., r0:r1, c0:c1].astype(np.uint16)
        ranges = []
        for ch in range(clean.shape[1]):
            lo, hi = np.percentile(clean[:, ch], [2, 99.7]); ranges += [float(lo), float(hi)]
        out_path = reg / f"{roi}_crop_{tp}{CROP_SUFFIX}"
        tifffile.imwrite(out_path, clean, imagej=True, metadata={
            "axes": "ZCYX", "mode": "composite",
            "Labels": ["SHG (blue)", "reporter (green)", "H2B (magenta)"] * clean.shape[0],
            "Ranges": tuple(ranges),
            "LUTs": [_lut("blue"), _lut("green"), _lut("magenta")]})
        if path != out_path:
            path.unlink()

    nmask = 0
    for tp in tps:
        for mp in glob.glob(str(roi_dir / tp / "*_flat_refined_matched_nucleus_masks.tif")):
            tifffile.imwrite(mp, tifffile.imread(mp)[..., r0:r1, c0:c1], compression="zlib")
            nmask += 1

    for k in ("valid_ife", "common_valid", "follicle_union", "rect_mask"):
        masks[k] = masks[k][r0:r1, c0:c1]
    masks["ref_shape"] = np.asarray([h, w], dtype=np.int64)
    masks["rect_bounds"] = np.asarray([0, 0, h, w], dtype=np.int64)
    np.savez_compressed(str(ife), **masks)

    ci.update(wedge_free_offset=[r0, c0], original_ref_shape=ci.get("ref_shape", orig_shape), ref_shape=[h, w],
              crop_style="wedgefree_fullframe", rect_row_start=0, rect_col_start=0)
    ci_path.write_text(json.dumps(ci, indent=2))
    return "done", {"rect": [r0, c0, h, w], "orig": orig_shape, "masks": nmask}
