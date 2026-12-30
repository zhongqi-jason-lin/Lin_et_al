"""Fig. 5B: the side views of the live epidermis with nuclei (K14-H2BmCh) in magenta and collagen (SHG) in blue: Fig5B_<genotype>_<day>.png is 269 px
of 0.27 um wide.

Ecad-homo (E-cadherin mouse 2): side views that were manually exported from Fiji, cropped and leveled.
Control (E-cadherin mouse 1): the side view of 03_measurements/ecad_control_sideview/side_view.py. Per channel, one linear range for both days
maps its 1st and 99.8th percentiles to those of the Ecad-homo exports, then one linear map for both days sets the levels in and between
the nuclei to those of the Ecad-homo images (levels). The rows above the highest nucleus are cut to the mean margin of the Ecad-homo
images (nucleus_top)."""
import sys
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image
from scipy import ndimage as ndi
from skimage.filters import gaussian, threshold_otsu
from skimage.measure import label, regionprops
from skimage.morphology import disk, white_tophat

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.paths import inp, lab_name, out  # noqa: E402

OUTPUTS = ["images/B/Fig5B_CTR_day3.png", "images/B/Fig5B_CTR_day17.png", "images/B/Fig5B_homo_day3.png", "images/B/Fig5B_homo_day17.png"]
DAYS = {lab_name("D3"): "day3", lab_name("D17"): "day17"}                            # the visits in the source files
PI = "downstream/paper_inputs"
HOMO_TILES = f"{PI}/ecad_crop_tiles/b_check/pick4_crop_tiles.npz"
CTR_VIEW = f"{PI}/{lab_name('E-cadherin tables')}/control_sideview.npz"
FIJI = f"{PI}/ecad_control_side_view/panel/{lab_name('Fig. 5B views')}/source"
TPS = ("0h", "2weeks")


def surface_row(s_prof, h_prof):
    sp, hp = ndi.gaussian_filter1d(s_prof.astype(float), 2), ndi.gaussian_filter1d(h_prof.astype(float), 2)
    start = int(hp.argmax())
    peak = start + int(sp[start:start + 70].argmax())
    lo = sp[start:peak + 1].min()
    return start + int(np.argmax(sp[start:peak + 1] >= lo + 0.5 * (sp[peak] - lo)))


def homo_refs():
    d3, d17 = tifffile.imread(inp(f"{FIJI}/{lab_name('Fig. 5B Ecad-homo day 3')}")), tifffile.imread(inp(f"{FIJI}/{lab_name('Fig. 5B Ecad-homo day 17')}"))
    surf = surface_row((d3[..., 2].astype(float) - d3[..., 0]).clip(0).mean(1), d3[..., 0].astype(float).mean(1))
    h = np.concatenate([d3[..., 0].ravel(), d17[..., 0].ravel()]).astype(float)
    s = np.concatenate([(d3[..., 2].astype(float) - d3[..., 0]).clip(0).ravel(), (d17[..., 2].astype(float) - d17[..., 0]).clip(0).ravel()])
    return dict(shg_rows_from_bottom=int(d3.shape[0] - 1 - surf), h=np.percentile(h, [1, 99.8]), s=np.percentile(s, [1, 99.8]))


def ctr_pair(refs):
    z = np.load(inp(CTR_VIEW))
    hp, sp = (np.concatenate([z[f"{tp}|{c}"].ravel() for tp in TPS]) for c in "hs")
    hlo, hhi = np.percentile(hp, [1, 99.8]); slo, shi = np.percentile(sp, [1, 99.8])
    f = lambda a, lo, hi, c: np.clip(c[0] + (a - lo) / (hi - lo) * (c[1] - c[0]), 0, 255)  # noqa: E731
    pad = int(max(z[f"{tp}|p"] for tp in TPS))
    res = []
    for tp in TPS:
        h, s = f(z[f"{tp}|h"], hlo, hhi, refs["h"]), f(z[f"{tp}|s"], slo, shi, refs["s"])
        res.append(np.dstack([h, np.zeros_like(h), np.clip(h + s, 0, 255)]).astype(np.uint8)[pad:])
    return res


def nucleus_top(rgb):
    r = gaussian(rgb[..., 0].astype(float), 1, preserve_range=True)
    m = white_tophat(r, disk(15)) > 40
    edges = []
    for p in regionprops(label(m)):
        r0, c0, r1, c1 = p.bbox
        if p.area < 80 or r1 - r0 < 10:
            continue
        cx, q = int(p.centroid[1]), max((c1 - c0) // 4, 2)
        prof = r[:, max(cx - q, 0):cx + q + 1].mean(1)
        a0 = max(r0 - 15, 0); bg = prof[a0:r0 + 1].min(); y_bg = a0 + int(np.argmin(prof[a0:r0 + 1]))
        pk = prof[r0:r0 + 16].max(); half = (bg + pk) / 2
        y = y_bg
        while prof[y] < half:
            y += 1
        edges.append((y, cx))
    edges.sort()
    return edges[0][0]


def levels(tiles):
    h = np.concatenate([t[..., 0].astype(float)[:-24].ravel() for t in tiles]); th = threshold_otsu(h)
    return float(np.median(h[h <= th])), float(np.median(h[h > th]))


def main(out_dir):
    ctr = dict(zip(DAYS, ctr_pair(homo_refs())))
    exports = np.load(inp(HOMO_TILES))
    homo = {day: exports[f"homo|{day}"] for day in DAYS}
    margin = int(round(np.mean([nucleus_top(v) for v in homo.values()])))
    (between, within), (between_homo, within_homo) = levels(ctr.values()), levels(homo.values())
    for day, name in DAYS.items():
        nuclei = ctr[day][..., 0].astype(float)
        shg = np.clip(ctr[day][..., 2].astype(float) - nuclei, 0, None)
        nuclei = np.clip((nuclei - between) * (within_homo - between_homo) / (within - between) + between_homo, 0, 255)
        view = np.dstack([nuclei, np.zeros_like(nuclei), np.clip(nuclei + shg, 0, 255)]).round().astype(np.uint8)
        view = view[max(0, nucleus_top(ctr[day]) - margin):]
        Image.fromarray(view).save(out(out_dir, f"images/B/Fig5B_CTR_{name}.png"))
        Image.fromarray(homo[day]).save(out(out_dir, f"images/B/Fig5B_homo_{name}.png"))


if __name__ == "__main__":
    main(sys.argv[1])
