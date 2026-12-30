"""Fig. S4D: the nuclei of the four K14MS2/+ mice of Fig. 4B and C per layer (interfollicular nuclei, the K14-transcribing ones and their share, per
field, per mouse and the mean of the four mice with each mouse counting once) and the image: one crop of field ROI1 of mouse 4, per layer
the MCP-GFP and H2B maximum projections, the called transcription sites and their nuclei. d_k14.py calls build().

Inputs (processed images of the lab that are not in this repository; Methods):
  <source>/<ROI>/0h/   the pipeline's output for the mouse: *_flat_p3.tif (planes, channels SHG / MCP-GFP / H2B-mCherry,
                       0.5-um planes, flattened to the collagen), *_toseg_nucleus_flattened_masks_p3_filtered.tif (the
                       nuclei), *_flat_p3_roi_stats.csv and *_flat_p3_roi_stats_filtered.csv (all and QC nuclei),
                       *_flat_p3_per_cell_brightest.csv (the site call per nucleus at SITE_CALL, as
                       pipeline/derive/S4/d_k14.py recomputes it), DEPTH_from_zref.csv (distance from the collagen per
                       nucleus);
  <ife>/<ROI>.csv      per QC nucleus (label) in_valid_ife: its center lies outside every hair follicle outlined manually
                       and outside the 10-um border around it (the pipeline's interfollicular rule as for the K10 mice);
  <others>/<field>/ROI1/0h/<stack>_k14_nuclei_k14pilot.csv   mice 1, 2 and 3: the field of each in Figure 4 B/C,
                       per nucleus its distance from the
                       collagen (distance_above_collagen_um), in_valid_ife (the same rule) and its call in Figure 4 B/C
                       (is_active_k23_census) at the same setting.
The site calls are those of Figure 4 B and C: SITE_CALL has the cutoff quantile 0.99 and at least 23 neighbors.
A nucleus of mouse 4 counts when it passed QC and lies in the interfollicular epidermis; one of the other mice when
it lies in the interfollicular epidermis. Layers: plot_style.LAYER_BOUNDARIES (basal
0-8.5 um above the collagen, spinous 8.5-13.5).

The crop is FIXED: field ROI1, center (y, x) = (254, 234) px, half-width 94 px (50 um at the acquired 0.266667 um per
pixel). It was chosen as the 20-px grid window whose basal % transcribing was closest to the field's. No nucleus in it lies in
a follicle zone, so the interfollicular rule leaves the image unchanged."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(Path(__file__).resolve().parents[3] / d) for d in ("code/styling", "code")]
import plot_style as ps  # noqa: E402
from lab_names import K14MS2  # noqa: E402

ROIS = ("ROI1", "ROI2")
MOUSE = K14MS2[4].words           # the imaged mouse: both its fields (ROIS)
OTHERS = {K14MS2[1].words: K14MS2[1].field, K14MS2[2].words: K14MS2[2].field,     # the field of each in Figure 4 B/C
          K14MS2[3].words: K14MS2[3].field}
SITE_CALL = "0.99 / 23"               # Figure 4 B/C's K14 site-call setting: quantile / neighbors
CROP_ROI = "ROI1"
CROP_CENTER_YX = (254, 234)           # the paper's crop
CROP_HALF_PX = 94                     # = round(50 um / 0.266667 / 2)
CH_MCP, CH_H2B = 1, 2                 # flat_p3 channel order (SHG, MCP-GFP, H2B-mCherry)
DZ = 0.5                              # um per plane
UM_PER_PX = 0.266667                  # acquired (raw OME PhysicalSizeX); the flat_p3 TIFF tag says 0.27 (rounded)


def layers():
    """(name, lower and upper limit in um above the collagen) of the two layers"""
    return tuple((name, *ps.LAYER_BOUNDARIES[name]) for name in ("Basal", "Spinous"))


def field(source, roi):
    return Path(source) / roi / "0h"


def qc_ife(source, ife, roi):
    """The QC nuclei of the field that lie in the interfollicular epidermis."""
    qc = set(pd.read_csv(next(field(source, roi).glob("*_flat_p3_roi_stats_filtered.csv")))["label"])
    f = pd.read_csv(Path(ife) / f"{roi}.csv")
    assert set(f.label) == qc, f"{roi}: the IFE flags are not one row per QC nucleus"
    return set(f.label[f.in_valid_ife.astype(bool)])


def per_cell(source, roi):
    """The site call per QC nucleus of a field of mouse 4; stops when the table holds another setting's calls."""
    pc = pd.read_csv(next(field(source, roi).glob("*_flat_p3_per_cell_brightest.csv")))
    assert "site_call" in pc and set(pc.site_call) == {SITE_CALL}, f"{roi}: not the calls at {SITE_CALL}"
    return pc


def counts(m, whole):
    """Per layer the nuclei of m and those with a called site; left-open layers (basal starts at the collagen)."""
    h, rows = m.distance_above_collagen_um, []
    for name, lo, hi in whole:
        s = m[((h >= lo) if lo == 0 else (h > lo)) & (h <= hi)]
        rows.append(dict(layer=name, n_nuclei=len(s), n_active=int(s.is_active.astype(bool).sum())))
    return rows


def field_counts(source, ife, roi, whole):
    """A field of mouse 4: its interfollicular QC nuclei per layer."""
    d = field(source, roi)
    pc = per_cell(source, roi)
    m = pc[pc.label.isin(qc_ife(source, ife, roi))].merge(pd.read_csv(d / "DEPTH_from_zref.csv"), on="label")
    return counts(m, whole)


def other_counts(others, mouse, whole):
    """The field of one of the other three mice: its interfollicular nuclei per layer."""
    table, = field(Path(others) / OTHERS[mouse], "ROI1").glob("*_k14_nuclei_k14pilot.csv")
    n = pd.read_csv(table)
    return counts(n[n.in_valid_ife.astype(bool)].assign(is_active=n.is_active_k23_census), whole)


def pct_table(source, ife, others, whole):
    """Rows per field, per mouse (its fields pooled) and the mean of the four mice (each mouse once; the mean row's n
    columns are the totals over the mice)."""
    rows = [dict(mouse=MOUSE, field=roi, **r) for roi in ROIS for r in field_counts(source, ife, roi, whole)]
    rows += [dict(mouse=mo, field="ROI1", **r) for mo in OTHERS for r in other_counts(others, mo, whole)]
    f = pd.DataFrame(rows).assign(level="field")
    f["pct_active"] = 100 * f.n_active / f.n_nuclei
    m = f.groupby(["mouse", "layer"], sort=False)[["n_nuclei", "n_active"]].sum().reset_index()
    m["pct_active"] = 100 * m.n_active / m.n_nuclei
    m = m.assign(level="mouse", field="all")
    assert (m.groupby("layer").size() == 1 + len(OTHERS)).all()
    mean = m.groupby("layer", sort=False).agg(n_nuclei=("n_nuclei", "sum"), n_active=("n_active", "sum"),
                                              pct_active=("pct_active", "mean")).reset_index()
    mean = mean.assign(level="mean", mouse=f"mean of {1 + len(OTHERS)} mice", field="all")
    cols = ["level", "mouse", "field", "layer", "n_nuclei", "n_active", "pct_active"]
    return pd.concat([f[cols], m[cols], mean[cols]], ignore_index=True).to_csv(index=False)


def collagen_plane(source, roi):
    """The plane where the distance from the collagen is 0. It is fitted from DEPTH_from_zref.csv v the flattened centroids."""
    d = field(source, roi)
    r = pd.read_csv(next(d.glob("*_flat_p3_roi_stats.csv")))
    m = r.merge(pd.read_csv(d / "DEPTH_from_zref.csv"), on="label", suffixes=("", "_ref"))
    m = m.dropna(subset=["distance_above_collagen_um_ref"])
    slope, icpt = np.polyfit(m["centroid-0"], m["distance_above_collagen_um_ref"], 1)
    assert abs(slope + DZ) < 1e-6, slope
    return icpt / DZ


def whole_in_crop(masks, labels, y0, x0, size):
    """For each nucleus label: does its WHOLE mask (every plane) lie inside the size x size crop at (y0, x0)? A nucleus
    is contiguous, so one with any voxel outside the crop has one in the 2-px ring around it."""
    m = 2
    sub = np.asarray(masks[:, y0 - m:y0 + size + m, x0 - m:x0 + size + m])
    inside = np.zeros(sub.shape[1:], bool)
    inside[m:m + size, m:m + size] = True
    out = []
    for L in labels:
        foot = (sub == L).any(0)
        out.append(bool(foot[inside].any() and not foot[~inside].any()))
    return np.array(out, bool)


def build(source, ife, others):
    """The table (CSV text) and the image arrays."""
    import tifffile
    whole = layers()
    table = pct_table(source, ife, others, whole)
    d = field(source, CROP_ROI)
    a = tifffile.memmap(next(d.glob("*_flat_p3.tif")), mode="r")
    zc = collagen_plane(source, CROP_ROI)
    Z, _, Y, X = a.shape
    (yc, xc), half = CROP_CENTER_YX, CROP_HALF_PX
    pc = per_cell(source, CROP_ROI)
    pcs = pc[pc.is_active & pc.label.isin(qc_ife(source, ife, CROP_ROI))].dropna(subset=["active_z", "active_y", "active_x"])
    sites, site_labels = pcs[["active_z", "active_y", "active_x"]].to_numpy(float), pcs.label.to_numpy()
    masks = tifffile.imread(next(d.glob("*_toseg_nucleus_flattened_masks_p3_filtered.tif")))
    zi, yi, xi = sites.round().astype(int).T
    assert (np.asarray([masks[z, y, x] for z, y, x in zip(zi, yi, xi)]) == site_labels).all(), "site not in its nucleus"
    arrays = {}
    for name, lo, hi in whole:
        z0, z1 = max(int(np.ceil(zc - hi / DZ)), 0), min(int(np.floor(zc - lo / DZ)), Z - 1)
        for ch, tag in ((CH_MCP, "mcp"), (CH_H2B, "h2b")):
            arrays[f"{name}_{tag}"] = np.asarray(a[z0:z1 + 1, ch, yc - half:yc + half, xc - half:xc + half]).max(0)
        k = (sites[:, 0] >= z0) & (sites[:, 0] <= z1) & (np.abs(sites[:, 1] - yc) < half) & (np.abs(sites[:, 2] - xc) < half)
        arrays[f"{name}_sites"] = sites[k][:, 1:] - [yc - half, xc - half]
        arrays[f"{name}_site_labels"] = site_labels[k]
        arrays[f"{name}_site_whole"] = whole_in_crop(masks, site_labels[k], yc - half, xc - half, 2 * half)
        fp = np.zeros((2 * half, 2 * half), np.int32)                    # the site nuclei's footprints over the slab
        sub = np.asarray(masks[z0:z1 + 1, yc - half:yc + half, xc - half:xc + half])
        for L in site_labels[k]:
            fp[(sub == L).any(0)] = L
        arrays[f"{name}_site_masks"] = fp
    return table, arrays


