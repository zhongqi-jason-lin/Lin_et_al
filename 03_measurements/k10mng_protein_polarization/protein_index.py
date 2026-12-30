"""Polarization index of the K10 protein (K10-mNeonGreen) around single nuclei (Methods, "Transcript and protein polarization"; Fig. 4 H'
and I).

    python protein_index.py visit K [--out DIR]    every nucleus of field ROI2 of mouse 1 at visit K = 0-4 (0-48 h)
        -> <DIR>/pi_allcells_<field>_<visit>.csv: native_label (label in the visit's nucleus mask), PI_ungated_amp
    python protein_index.py picks K [--out DIR]    the nuclei classified by eye at 0 h in field K = 0-2
        -> <DIR>/<field>_pick_benchmark.csv: type (1 = polarized, 5 = uniform), PI_ungated_amp, cell_valid
Settings: LIN_DATA_ROOT (the data root), --out or LIN_MEASURE_OUT. The aligned stacks: aligned_stack.py.

The index (PI_ungated_amp): in the maximum projection of the three z-planes around the largest cross-section of the nucleus, 72 rays leave
its center in steps of 5 degrees. The protein along a ray is read from the edge of the nucleus to 4 um beyond it and smoothed over 0.4 um.
a_k is the peak-to-trough amplitude of ray k and u_k its direction: PI = |sum(a_k u_k)| / sum(a_k). All rays count, and no background is
subtracted. A cell is polarized when its index exceeds 0.222.
- The index does not change when the whole neighborhood is brighter or dimmer. The imaged fields are unevenly bright.
- It measures contrast along a ray. A ray whose protein fills the whole 4 um evenly scores low.
- Limit: the cutoff comes from calls by eye on the same images, so the agreement between the two is no independent test.

cell_valid: the nucleus is interfollicular, has 50-500 um3 (in the aligned stack and in the visit's own mask), lies above the collagen, is
not cut by the top, the bottom or a side of the stack, and is one piece (at least 90% of its outline in the three planes around its
largest cross-section)."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.settings import K10MNG, data, lab_name, out_dir  # noqa: E402

XY_UM, Z_UM = 0.27, 0.50
RAYS, REACH_UM, STEP_UM, SMOOTH = 72, 4.0, XY_UM / 2, 3
SURFACE_UM = 0.81                                          # the edge of the nucleus is looked for this far beyond its extent
MIN_UM3, MAX_UM3 = 50.0, 500.0
VISITS = ("0h", "12h", "24h", "36h", "48h")
STACKS = "downstream/K10patterning_singlecell_tracking/protein"
UNMIXED, MASKS = f"downstream/paper_inputs/{lab_name('K10MNG unmixed')}/out", "downstream/paper_inputs/k10mng_unmixed_masks"
FIELDS = {   # field: (folder of its aligned stack, folder of its nucleus masks with one mask per visit)
    f"{K10MNG[2].id}_ROI1": (f"{STACKS}/{K10MNG[2].id}_ROI1", f"{MASKS}/masks/{K10MNG[2].id}_ROI1"),
    f"{K10MNG[3].id}_ROI1": (f"{STACKS}/{K10MNG[3].id}_ROI1", f"{MASKS}/masks/{K10MNG[3].id}_ROI1"),
    f"{K10MNG[1].id}_ROI2": (f"{UNMIXED}/protein/{K10MNG[1].id}_ROI2", f"{UNMIXED}/unmix/masks/{K10MNG[1].id}_ROI2")}
DIRECTIONS = np.deg2rad(np.arange(0, 360, 360.0 / RAYS))


def sample(image, cy, cx, r, a, outside):
    return ndimage.map_coordinates(image, np.vstack([cy + r / XY_UM * np.sin(a), cx + r / XY_UM * np.cos(a)]), order=1, mode="constant", cval=outside)


def protein_index(mask, protein, label, box):
    """PI_ungated_amp of one nucleus. box = its bounding box in the mask (z, y, x slices)."""
    z, y, x = box
    counts = (mask[box] == label).sum(axis=(1, 2))
    mid = z.start + int(np.argmax(counts))
    pad = int(np.ceil((REACH_UM + SURFACE_UM + 2.0) / XY_UM)) + 3
    win = np.s_[max(0, mid - 1):mid + 2, max(0, y.start - pad):y.stop + pad, max(0, x.start - pad):x.stop + pad]
    image, nucleus = protein[win].max(axis=0).astype(np.float64), (mask[win] == label).any(axis=0)
    cy, cx = (float(np.mean(v)) for v in np.where(nucleus))
    inner = np.arange(0.0, max(y.stop - y.start, x.stop - x.start) * XY_UM - XY_UM + SURFACE_UM + 1e-9, STEP_UM)
    amplitude = np.zeros(RAYS)
    for k, a in enumerate(DIRECTIONS):
        inside = sample(nucleus.astype(np.float64), cy, cx, inner, a, 0.0) >= 0.5
        edge = 0.0
        if inside[0]:
            edge = float(inner[np.argmin(inside)]) if not inside.all() else float(inner[-1])
        p = sample(image, cy, cx, np.arange(edge, edge + REACH_UM + 1e-9, STEP_UM), a, np.nan)
        p = p[np.isfinite(p)]
        if p.size >= SMOOTH:
            p = ndimage.uniform_filter1d(p, SMOOTH, mode="nearest")
        if p.size:
            amplitude[k] = p.max() - p.min()
    total = float(np.sum(amplitude))
    return float(np.hypot(np.sum(np.cos(DIRECTIONS) * amplitude) / total, np.sum(np.sin(DIRECTIONS) * amplitude) / total)) if total > 0 else np.nan


class Visit:
    """One visit of an aligned field: nuclei (own numbers), K10 protein, and the labels of the visit's nucleus mask."""

    def __init__(self, field, k):
        folder, masks = (data(f) for f in FIELDS[field])
        self.meta = json.loads((folder / f"{field}_prealign_meta.json").read_text())
        self.corr = self.meta["corr_cumulative"][VISITS[k]]
        stack = folder / f"{field}_timelapse_prealign.tif"
        nz, nc = tifffile.TiffFile(stack).series[0].shape[1:3]
        self.protein = tifffile.imread(stack, key=range(k * nz * nc + 1, (k + 1) * nz * nc, nc))
        self.mask = tifffile.imread(folder / f"{field}_nucmask_prealign.tif", key=range(k * nz, (k + 1) * nz))
        self.label = {int(n): v for n, v in json.loads((folder / f"{field}_maps.json").read_text())[VISITS[k]].items()}
        self.boxes = ndimage.find_objects(self.mask)
        self.native = masks / f"{VISITS[k]}_unmix_nucmask.tif"

    def index(self, n):
        return protein_index(self.mask, self.protein, n, self.boxes[n - 1])

    def valid(self, numbers):
        """cell_valid of the given nuclei."""
        m, reg = self.meta, data(f"snapshot/K10_pattern_revisit/K10mNG/{self.meta['animal']}/hpc_analysis/{self.meta['roi']}/registered")
        ife = np.load(reg / f"{m['roi']}_valid_ife.npz")["valid_ife"]
        shift = np.subtract(m["flat_to_matched_offset_rrc"], json.loads((reg / f"{m['roi']}_crop_info.json").read_text()).get("wedge_free_offset") or [0, 0])
        native = tifffile.imread(self.native)
        size, voxel = np.bincount(native.ravel()), XY_UM * XY_UM * Z_UM
        cut = set(np.unique(native[0])) | (set(np.unique(native[-1])) & set(np.unique(native[-2])))
        collagen = m["bm_ref_z_slices"][0] + m["z_shifts"][0] - m["z_range_trimmed"][0]
        a = np.radians(self.corr["theta_deg"])
        R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        res = []
        for n in numbers:
            box, label = self.boxes[n - 1], self.label[n]
            zyx = np.argwhere(self.mask[box] == n) + [s.start for s in box]
            z, *yx = zyx.mean(axis=0)
            row, col = np.rint((np.array(yx) + m["warp_common_rect"][:2] - self.corr["t_yx_px"]) @ R + shift).astype(int)     # in the registered frame
            mid = int(np.argmax(np.bincount(zyx[:, 0])))
            outline = (self.mask[max(0, mid - 1):mid + 2] == n).any(axis=0)
            pieces = np.bincount(ndimage.label(outline, structure=np.ones((3, 3)))[0].ravel())[1:]
            side = box[1].start == 0 or box[2].start == 0 or box[1].stop == self.mask.shape[1] or box[2].stop == self.mask.shape[2]
            res.append(all(MIN_UM3 <= v * voxel <= MAX_UM3 for v in (len(zyx), size[label])) and label not in cut and collagen - z >= 0 and not side
                       and bool(ife[np.clip(row, 0, ife.shape[0] - 1), np.clip(col, 0, ife.shape[1] - 1)]) and pieces.max() >= 0.9 * outline.sum())
        return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["visit", "picks"])
    ap.add_argument("k", type=int)
    ap.add_argument("--out")
    a = ap.parse_args()
    out = out_dir("k10mng_protein_polarization", a.out)
    if a.step == "visit":
        field = f"{K10MNG[1].id}_ROI2"
        v = Visit(field, a.k)
        t = pd.DataFrame([dict(native_label=label, PI_ungated_amp=v.index(n)) for n, label in v.label.items()])
        path = out / f"pi_allcells_{field}_{VISITS[a.k]}.csv"
    else:
        field = list(FIELDS)[a.k]
        v = Visit(field, 0)
        picks = pd.read_csv(data(FIELDS[field][0]) / f"CellCounter_{field}_intensity_prealign.csv")       # one click per nucleus in Fiji
        n = v.mask[picks["Z-pos"].to_numpy() - 1, picks.Y.to_numpy(), picks.X.to_numpy()]
        assert (n > 0).all(), "a click outside every nucleus"
        first = ~pd.Series(n).duplicated().to_numpy()
        t = pd.DataFrame(dict(type=picks.Type[first].to_numpy(), PI_ungated_amp=[v.index(int(q)) for q in n[first]], cell_valid=v.valid([int(q) for q in n[first]])))
        path = out / f"{field}_pick_benchmark.csv"
    t.to_csv(path, index=False)
    print(path.name, len(t), "nuclei", flush=True)


if __name__ == "__main__":
    main()
