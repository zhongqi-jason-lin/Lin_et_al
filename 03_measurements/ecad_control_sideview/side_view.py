"""Control side views of Fig. 5 B: one line through three EDU columns of E-cadherin mouse 1. They are the same three on day 3 and day 17.

    python side_view.py [--out DIR]   -> <DIR>/control_sideview.npz: per visit (0h = day 3, 2weeks = day 17) 's' = SHG (collagen), 'h' =
                                         H2B-mCherry (nuclei), 'p' = empty rows added on top. pipeline/derive/Fig5/b_tiles.py reads it.
Settings: LIN_DATA_ROOT (the data root), --out or LIN_MEASURE_OUT.

The columns: the manually corrected EDU-column caps of the field in the registered frame.
  - a column is the same at both visits when its caps are mutual nearest neighbors within 7 um
  - all six cap positions (three columns at two visits) lie within 3.5 um of one line
  - neighboring columns are 15-32 um apart along the line, the outer two at most 60 um
  - the footprint of the side view (71.7 um along the line, 12 um across) lies in the valid interfollicular area
Of the sets that pass, the one closest to its line is shown.
The side view: a maximum projection across a band of 12.15 um with 269 px of 0.27 um along the line. It is centered at each visit on its own
three caps, and z is resampled to 0.27 um. It has 133 rows with the collagen surface at the height it has in the Ecad-homo side views (Fiji exports)."""
import argparse
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.settings import ECAD, data, lab_name, out_dir  # noqa: E402

CAPS = f"downstream/column_annotator/ecad_revisit/corrected/CTR_{ECAD[1].dash}_{lab_name('field')}_{{}}_caps_corrected.csv"
REGISTERED = f"snapshot/Ecad/suprabasal_ablation/CTR/hpc_analysis/{ECAD[1].folder}/{lab_name('field1')}/registered"
HOMO_DAY3 = f"downstream/paper_inputs/ecad_control_side_view/panel/{lab_name('Fig. 5B views')}/source/{lab_name('Fig. 5B Ecad-homo day 3')}"
VISITS = ("0h", "2weeks")
MATCH_UM, LINE_UM, GAP_MIN, GAP_MAX, SPAN_UM, WIDTH_UM, ACROSS_UM = 7.0, 3.5, 15.0, 32.0, 60.0, 71.7, 12.0
PX, W_PX, BAND_PX, ROWS, Z_ROWS = 0.27, 269, 45, 133, 0.5 / 0.27        # um per pixel, width, band and rows of the view, rows per z plane


def same_columns(a, b):
    """Pairs (column on day 3, column on day 17)."""
    d = np.hypot(a[:, None, 0] - b[None, :, 0], a[:, None, 1] - b[None, :, 1])
    i, j = d.argmin(1), d.argmin(0)
    return [(p, i[p]) for p in range(len(a)) if j[i[p]] == p and d[p, i[p]] <= MATCH_UM]


def inside(valid, cx, cy, th):
    u, v = np.meshgrid(np.arange(-WIDTH_UM / 2, WIDTH_UM / 2 + 1), np.arange(-ACROSS_UM / 2, ACROSS_UM / 2 + 1))
    x = np.round((cx + u * np.cos(th) - v * np.sin(th)) / PX).astype(int)
    y = np.round((cy + u * np.sin(th) + v * np.cos(th)) / PX).astype(int)
    return min(x.min(), y.min()) >= 0 and x.max() < valid.shape[1] and y.max() < valid.shape[0] and valid[y, x].all()


def three_columns():
    """(angle of the line in degrees, the three caps at each visit) of the set closest to its line."""
    a, b = (pd.read_csv(data(CAPS.format(v)))[["x_um", "y_um"]].to_numpy() for v in VISITS)
    z = np.load(data(f"{REGISTERED}/{lab_name('field1')}_valid_ife.npz"))
    valid = z[z.files[0]].astype(bool)
    found = []
    for three in itertools.combinations(same_columns(a, b), 3):
        d3, d17 = a[[p for p, _ in three]], b[[q for _, q in three]]
        six = np.vstack([d3, d17])
        c = six.mean(0)
        along = np.linalg.svd(six - c)[2][0]
        th = np.arctan2(along[1], along[0])
        off = np.abs((six - c) @ np.array([-np.sin(th), np.cos(th)])).max()
        s = np.sort((d3 - c) @ along)
        gaps = np.diff(s)
        if off <= LINE_UM and gaps.min() >= GAP_MIN and gaps.max() <= GAP_MAX and s[-1] - s[0] <= SPAN_UM and inside(valid, *c, th):
            found.append((round(float(off), 2), round(float(np.hypot(*(d3 - d17).T).max()), 2), round(float(np.degrees(th)) % 180, 1),
                          d3.round(2), d17.round(2)))
    best = min(found, key=lambda f: f[:2])
    return best[2], dict(zip(VISITS, best[3:]))


def surface_row(shg, h2b):
    """The collagen surface: down from the brightest nuclear row, the first row where the SHG profile reaches half its height over the
    rows between."""
    sp, hp = ndi.gaussian_filter1d(shg.astype(float), 2), ndi.gaussian_filter1d(h2b.astype(float), 2)
    start = int(hp.argmax())
    peak = start + int(sp[start:start + 70].argmax())
    lo = sp[start:peak + 1].min()
    return start + int(np.argmax(sp[start:peak + 1] >= lo + 0.5 * (sp[peak] - lo)))


def slab(stack, center, th):
    """(z, W_PX) maximum projections across the band of SHG (channel 0) and H2B-mCherry (channel 2)."""
    u, v = np.meshgrid(np.arange(W_PX) - (W_PX - 1) / 2, np.arange(BAND_PX) - (BAND_PX - 1) / 2)
    x, y = center[0] / PX + u * np.cos(th) - v * np.sin(th), center[1] / PX + u * np.sin(th) + v * np.cos(th)
    view = lambda c: np.stack([ndi.map_coordinates(p[c].astype(np.float32), [y, x], order=1).max(0) for p in stack])  # noqa: E731
    return view(0), view(2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    out = out_dir("ecad_control_sideview", ap.parse_args().out)
    homo = tifffile.imread(data(HOMO_DAY3)).astype(float)
    below = homo.shape[0] - 1 - surface_row((homo[..., 2] - homo[..., 0]).clip(0).mean(1), homo[..., 0].mean(1))    # rows below the collagen surface
    angle, caps = three_columns()
    res = {}
    for v in VISITS:
        s, h = (ndi.zoom(a, (Z_ROWS, 1), order=1) for a in slab(tifffile.imread(data(f"{REGISTERED}/{lab_name('field1')}_crop_{v}_p3.tif")), caps[v].mean(0), np.radians(angle)))
        bottom = surface_row(s.mean(1), h.mean(1)) + below
        top = bottom - ROWS + 1
        assert bottom < len(s), (top, bottom, s.shape)
        pad = max(-top, 0)                                  # the stack ends above the tissue: empty rows there
        for name, a in (("s", s), ("h", h)):
            res[f"{v}|{name}"] = np.vstack([np.full((pad, W_PX), np.percentile(a, 1), a.dtype), a[max(top, 0):bottom + 1]])
        res[f"{v}|p"] = np.array(pad)
    np.savez_compressed(out / "control_sideview.npz", **res)
    print(f"line at {angle} degrees, empty rows {[int(res[f'{v}|p']) for v in VISITS]}")


if __name__ == "__main__":
    main()
