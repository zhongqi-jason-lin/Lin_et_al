"""S4 D: the K14 transcription per layer of the four K14MS2/+ mice of Figure 4 B/C (per field, per mouse and the mean of
the four with each mouse once) and the image crop of K14MS2 mouse 4. The rule is
_k14_layers.py build(). It runs here on the pipeline's outputs for mouse 4 (two fields) with each QC nucleus flagged interfollicular by the
pipeline's rule on manually drawn follicle outlines (common/hf_zone) and on the per-nucleus tables of the other three mice (check_other(): their
calls and interfollicular flags are recomputed here from the stacks and outlines and must equal the tables, or the script stops).

The site calls are those of Figure 4 B and C (Fig4/_k14.py): cutoff quantile NULL_Q 0.99 and MIN_NEIGHBORS 23 (the K10 mice:
0.99 / 20). They are recomputed here from the flattened stack and the nucleus masks with the rule of the image pipeline
(01_image_processing/revisit_pipeline.py), which also gives the sites the image marks. Every nucleus must have its call of
Figure 4, or the script stops. RERUN_DIFF names the only exceptions: three nuclei of the other mice with a site in Figure 4
and none on these masks, where a few voxels differ. They keep the call of Figure 4."""
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from scipy.ndimage import median_filter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Fig4"))
import _k14  # noqa: E402
import _k14_layers as layers  # noqa: E402
from common import hf_zone  # noqa: E402
from common.paths import K14MS2, inp, lab_name, out  # noqa: E402

OUTPUTS = ["tables/D/S4C_k14_pct_by_layer.csv", "images/D/S4C_k14_projections.npz"]
SOURCE = f"downstream/paper_inputs/k14_pipeline_output/raw/{K14MS2[4].id}/hpc_analysis"                    # the pipeline's output for the mouse
OUTLINES = f"downstream/paper_inputs/k14_follicle_outlines/follicle_files/{K14MS2[4].id}"  # manual follicle outlines
NULL_Q, MIN_NEIGHBORS = 0.99, 23                        # the K14 setting of Figure 4 (see above)
SITE_CALL = f"{NULL_Q} / {MIN_NEIGHBORS}"                # written beside the calls: _k14_layers.py takes no other setting's
RERUN_DIFF = {K14MS2[1].field: {1754}, K14MS2[3].field: {578, 1078}}       # re-run labels (see above)
CH_MCP, MEDIAN_SIZE, NR_Z, NR_XY = 1, (2, 2, 2), 2, 1      # the pipeline's constants: MCP channel, its median filter, window
NULL_MAX, HARD_MIN, HARD_MAX, NULL_SEED = 1000, 1, 8, 0    # null sampling: voxels per nucleus, cutoff clip, RNG seed
# The other three K14MS2 mice (S4 D prints the mean of all four mice with equal weight): the field that Fig 4 B
# and C use (pipeline/derive/Fig4/_k14.py FIELDS) with the inputs of 03_measurements/k14_s4d_inputs.
OTHER = f"downstream/paper_inputs/{lab_name('fig. S4D inputs')}/k14_s4d"
OTHER_OUTLINES = "downstream/paper_inputs/k14_follicle_outlines/follicle_files"


def voxel_lists(mask):
    """{label: (z, y, x)} in np.where (C) order."""
    flat = mask.ravel()
    order = np.argsort(flat, kind="stable")
    labs, starts = np.unique(flat[order], return_index=True)
    ends = np.r_[starts[1:], flat.size]
    return {int(l): np.unravel_index(order[s:e], mask.shape) for l, s, e in zip(labs, starts, ends) if l > 0}


def null_cutoff(vf, vox, labels_in_order):
    """The field's cutoff: per nucleus NULL_MAX random voxels / its median, pooled; quantile NULL_Q, clipped."""
    rng = np.random.default_rng(NULL_SEED)
    out = []
    for lab in labels_in_order:
        vals = vf[vox[lab]].astype(float, copy=False)
        med = np.median(vals) if vals.size else 0.0
        if med <= 0:
            continue
        n = min(NULL_MAX, vals.size)
        r = vals[rng.choice(vals.size, size=n, replace=(vals.size < n))] / med
        out.append(r[np.isfinite(r) & (r >= 0)])
    return float(np.clip(np.quantile(np.concatenate(out), NULL_Q), HARD_MIN, HARD_MAX))


def call(vf, mask, vox, lab, cutoff):
    """A nucleus transcribes when one of its 3 brightest voxels is >= cutoff x its median with >= MIN_NEIGHBORS voxels of
    the same nucleus >= cutoff x median in its z+-2, y+-1, x+-1 window (center excluded). Returns (active, site)."""
    zz, yy, xx = vox[lab]
    vals = vf[zz, yy, xx]
    med = float(np.median(vals))
    k = int(min(3, vals.size))
    cand = np.argpartition(vals, -k)[-k:]
    cand = cand[np.argsort(vals[cand])[::-1]]
    Z, Y, X = vf.shape
    for i in cand:
        z0, y0, x0 = int(zz[i]), int(yy[i]), int(xx[i])
        if vf[z0, y0, x0] / med < cutoff:
            continue
        sl = (slice(max(0, z0 - NR_Z), min(Z, z0 + NR_Z + 1)), slice(max(0, y0 - NR_XY), min(Y, y0 + NR_XY + 1)),
              slice(max(0, x0 - NR_XY), min(X, x0 + NR_XY + 1)))
        b = (vf[sl] >= cutoff * med) & (mask[sl] == lab)
        b[z0 - sl[0].start, y0 - sl[1].start, x0 - sl[2].start] = False
        if int(np.count_nonzero(b)) >= MIN_NEIGHBORS:
            return True, (z0, y0, x0)
    return False, None


def census_of(mdir, roi):
    """The Figure 4 B/C census table of a field (its call: is_active_in_observed_region, label: native_label)."""
    name, = [n for _, n, rel in _k14.FIELDS if rel.startswith(f"{mdir}/{roi}/")]
    return pd.read_csv(inp(f"{_k14.CENSUS}/{name}.csv"))


def recomputed_calls(roi):
    """The stored per-cell table with is_active, active_z/y/x and ratio_cutoff_adaptive recomputed from the stack; stops
    unless every nucleus has its census call. The census leaves out only nuclei whose center lies below the collagen, which
    no layer counts."""
    d = f"{SOURCE}/{roi}/0h/*"
    pc = pd.read_csv(inp(f"{d}_flat_p3_per_cell_brightest.csv"))
    mask = tifffile.imread(inp(f"{d}_toseg_nucleus_flattened_masks_p3_filtered.tif"))
    raw = tifffile.imread(inp(f"{d}_flat_p3.tif"))
    vf = median_filter(raw[:, CH_MCP].astype(np.float32), size=MEDIAN_SIZE, mode="nearest"); del raw
    vf[mask <= 0] = 0.0
    vox = voxel_lists(mask)
    qc = set(map(int, pc["label"]))          # the QC (calibration) nuclei iterated as the pipeline iterates its set
    cut = null_cutoff(vf, vox, list(qc))
    res = [call(vf, mask, vox, int(l), cut) for l in pc.label]
    act = np.array([a for a, _ in res])
    site = np.array([s if s else (np.nan,) * 3 for _, s in res], float)
    c = census_of(K14MS2[4].id, roi)
    census = c.set_index("native_label", verify_integrity=True).is_active_in_observed_region.astype(bool)
    mine = pd.Series(act, index=pc.label)
    assert set(census.index) <= qc and (mine[census.index] == census).all(), (roi, "calls differ from the census")
    h = pd.read_csv(inp(f"{SOURCE}/{roi}/0h/DEPTH_from_zref.csv")).set_index("label").distance_above_collagen_um
    assert (h[sorted(qc - set(census.index))] < 0).all(), (roi, "a counted nucleus is not in the census")
    new = pc.copy()
    new["is_active"], new["ratio_cutoff_adaptive"], new["site_call"] = act, cut, SITE_CALL
    new[["active_z", "active_y", "active_x"]] = site
    print(f"{roi}: cutoff {cut:.6f} (NULL_Q {NULL_Q}), {int(act.sum())}/{len(act)} active (MIN_NEIGHBORS {MIN_NEIGHBORS}), "
          f"calls = the census ({len(census)} nuclei)", flush=True)
    return new


def check_other(mouse, mdir):
    """One field of _k14_layers.OTHERS: the cutoff and every nucleus's call recomputed from the stack (stops
    unless they equal the pipeline's stored cutoff and the census call, which _k14_layers.py counts; RERUN_DIFF excepted),
    and the interfollicular flag recomputed from the manually drawn follicle outline (stops unless equal)."""
    d = f"{OTHER}/{mdir}/ROI1/0h/*"
    nuc = pd.read_csv(inp(f"{d}_k14_nuclei_k14pilot.csv"))
    assert (nuc.label > 0).all(), (mouse, "census nuclei without a re-run nucleus")
    c = census_of(mdir, "ROI1")
    census = c.is_active_in_observed_region.astype(bool).to_numpy()[nuc.census_row]
    assert sorted(nuc.census_row) == list(range(len(c))) and \
        np.array_equal(nuc.is_active_k23_census.astype(bool), census), (mouse, "the input table's calls are not the census's")
    cal = pd.read_csv(inp(f"{d}_rerun_cells_k14pilot.csv"))
    mask = tifffile.imread(inp(f"{d}_toseg_nucleus_flattened_masks_p3_filtered.tif"))
    raw = tifffile.imread(inp(f"{d}_flat_p3.tif"))
    vf = median_filter(raw[:, CH_MCP].astype(np.float32), size=MEDIAN_SIZE, mode="nearest"); del raw
    vf[mask <= 0] = 0.0
    vox = voxel_lists(mask)
    calib = set(map(int, sorted(cal.loc[cal.in_calibration_set.astype(bool), "label"])))   # built from ascending labels as in the pipeline
    cut = null_cutoff(vf, vox, list(calib))
    stored = cal.ratio_cutoff_default_store                  # the re-run's own cutoff at the pipeline's quantile (0.99)
    assert stored.nunique() == 1 and abs(cut - float(stored.iloc[0])) <= 1e-9, (mouse, cut, stored.iloc[0])
    res = [call(vf, mask, vox, int(l), cut) for l in nuc.label]
    act = np.array([a for a, _ in res])
    bad = set(nuc.label[act != census])
    assert bad == RERUN_DIFF.get(mdir, set()) and census[nuc.label.isin(bad)].all(), (mouse, "calls differ", sorted(bad))
    z = np.load(inp(f"{OTHER_OUTLINES}/{mdir}/ROI1/0h/*_follicle_data.npz"), allow_pickle=True)
    assert bool(z["manual"]), mouse
    ife = hf_zone.in_valid_ife(hf_zone.follicle_zone(z["mask"]), nuc.centroid_y, nuc.centroid_x)
    assert np.array_equal(np.asarray(ife, bool), nuc.in_valid_ife.astype(bool).to_numpy()), (mouse, "IFE flags")
    print(f"{mouse}: cutoff {cut:.6f}, {int(census.sum())}/{len(act)} nuclei active, {int(np.sum(ife))} interfollicular; "
          f"calls = the census but {len(bad)}, IFE flags = the input table", flush=True)



def main(out_dir):
    with tempfile.TemporaryDirectory() as ife, tempfile.TemporaryDirectory() as src:
        for roi in layers.ROIS:                              # the source with the recomputed calls (other files linked)
            d = Path(src) / roi / "0h"; d.mkdir(parents=True)
            for f in inp(f"{SOURCE}/{roi}/0h").iterdir():
                if not f.name.endswith("_per_cell_brightest.csv"):
                    (d / f.name).symlink_to(f)
            recomputed_calls(roi).to_csv(d / "calls_flat_p3_per_cell_brightest.csv", index=False)
        for roi in layers.ROIS:
            st = pd.read_csv(inp(f"{SOURCE}/{roi}/0h/*_flat_p3_roi_stats_filtered.csv"))
            z = np.load(inp(f"{OUTLINES}/{roi}/0h/*_follicle_data.npz"), allow_pickle=True)
            assert bool(z["manual"]), roi
            zone = hf_zone.follicle_zone(z["mask"])
            pd.DataFrame({"label": st.label, "in_valid_ife": hf_zone.in_valid_ife(zone, st["centroid-1"], st["centroid-2"])}
                         ).to_csv(Path(ife) / f"{roi}.csv", index=False)
        for mouse, mdir in layers.OTHERS.items():
            check_other(mouse, mdir)
        table, arrays = layers.build(src, ife, inp(OTHER))
    out(out_dir, OUTPUTS[0]).write_text(table)
    np.savez_compressed(out(out_dir, OUTPUTS[1]), **arrays)


if __name__ == "__main__":
    main(sys.argv[1])
