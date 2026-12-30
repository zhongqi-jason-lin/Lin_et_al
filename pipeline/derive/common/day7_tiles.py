"""The day-7 side views of K10 and K14 protein in control and HRas G12V skin (Fig. 3D, fig. S3B) and the collagen line drawn
under their basal cells.

Sources (all made manually in Fiji): for K10, the 16-bit crops of a control and an HRas mouse (STAINED mice 1 and 2). For K14
(a control and an HRas mouse, STAINED mice 3 and 4), the rotated maximum projections, the 289 x 182 px crops cut from them and the crops' RGB exports. All
are at 0.27 um per pixel with the channels K10 or K14, H2B and SHG.

Collagen line: collagen_line.py on each 16-bit tile. The K14 tiles are first moved up or down so that their
collagen lies in the same row as in the K10 tile of the same mouse group: the collagen row of a tile is where its SHG averaged
per row overtakes its H2B, plus the mean distance between that row and the straight line drawn manually on the two K10
tiles in the Illustrator file."""
import hashlib

import fitz
import numpy as np
import tifffile

from .collagen_line import collagen_line
from .paths import STAINED, inp

FOLDER = "downstream/paper_inputs/hras_display_crops/wt/Main_figures/Fig2/data/D"
UM_PER_PX = 0.27
K10 = {"CTR": (f"CTR_{STAINED[1].tag}_K10_crop1-1_16bit.tif", "84dba9d2350694eb78bbdd8cd147bfbd"),       # file, md5
       "HRas": (f"HRas_{STAINED[2].tag}_K10_crop1-1_16bit.tif", "5161ec20b5539d265646a5d3d2600d6e")}
K10_RGB_EXPORT = (f"HRas_{STAINED[2].tag}_K10_crop1-1_RGB_export.tif", "81190868c1c6a2e78b75a6ffabf4b026")
K10_RANGE = (700.0, 1400.0)                                                               # display range, 16-bit
K14_RGB = {"CTR": ("k14_from_S3C/S3C_K14_day7_CTR.tif", "1b84c43452b9e43a5f03791f975123e2"),
           "HRas": ("k14_from_S3C/S3C_K14_day7_HRas.tif", "f18f131102d22961c9f4e02bcaa965dd")}
K14_WINDOW = {   # the projection, the crop, and where the crop lies in the projection (rotation in degrees, corner in px)
    "CTR": dict(parent=(f"MAX_{STAINED[3].tag}_control_K14_crop 1.tif", "03b61e0e9ebfb5300fea0e6780de7acd"),
                crop=(f"MAX_{STAINED[3].tag}_control_K14_crop 1-1.tif", "3476f1f9018d7f4ca323d52126e9222c"),
                theta=-17.011, x0=238.585, y0=183.572, whole_rows=False),
    "HRas": dict(parent=(f"MAX_{STAINED[4].tag}_Hras_K14_crop1.tif", "a93b39727ba3904576a062d4c79e220b"),
                 crop=(f"MAX_{STAINED[4].tag}_Hras_K14_crop1-1.tif", "96043753d530d59af838ad6ffb135e27"),
                 theta=5.0, x0=230.4055, y0=103.0605, whole_rows=True)}
ART_XREF = {"CTR": 260, "HRas": 261}                                                      # the K10 tiles in the Illustrator file


def pinned(ref, md5):
    p = inp(ref)
    if hashlib.md5(p.read_bytes()).hexdigest() != md5:
        raise ValueError(f"{ref}: md5 is not {md5}")
    return p


def with_ranges(path):
    """(array, the display ranges saved in the ImageJ file)"""
    with tifffile.TiffFile(path) as t:
        r = t.imagej_metadata["Ranges"]
        return t.asarray(), [(r[0], r[1]), (r[2], r[3]), (r[4], r[5])]


def k10_tile(tag):
    """The K10 tile, 16 bit, and its saved ranges"""
    a, ranges = with_ranges(pinned(f"{FOLDER}/cat_crop_for_demo/{K10[tag][0]}", K10[tag][1]))
    if tuple(ranges[0]) != K10_RANGE:
        raise ValueError(f"{K10[tag][0]}: K10 range {ranges[0]}")
    return a, ranges


def composite(a, ranges):
    """uint8 RGB of (stain, H2B, SHG) as green, magenta and blue at the given ranges summed and capped as in ImageJ"""
    k, h, b = (np.clip(np.round((a[c].astype(float) - lo) / (hi - lo) * 255), 0, 255) for c, (lo, hi) in enumerate(ranges))
    return np.stack([h, k, np.clip(h + b, 0, 255)], -1).astype(np.uint8)


def collagen_row(rgb):
    """Row where the row means of SHG overtake those of H2B below the H2B peak (both scaled to 0-1)"""
    a = rgb[..., :3].astype(float)
    r, b = a[..., 0], a[..., 2]
    shg, h2b = np.clip(b - r, 0, None).mean(1), np.minimum(r, b).mean(1)
    shg, h2b = (shg - shg.min()) / (shg.max() - shg.min()), (h2b - h2b.min()) / (h2b.max() - h2b.min())
    diff = shg - h2b
    i = next(k for k in range(int(np.argmax(h2b)) + 1, len(diff)) if diff[k] >= 0)
    return i - 1 + (0.0 - diff[i - 1]) / (diff[i] - diff[i - 1])


def art_lines(page):
    """The two straight collagen lines drawn manually on the K10 tiles: {tag: y}"""
    lines = []
    for d in page.get_drawings():
        if d["type"] == "s" and d.get("dashes") and d["dashes"].strip() not in ("[] 0", "[]0") and d.get("color") == (1.0, 1.0, 1.0):
            r = d["rect"]
            if all(it[0] == "l" for it in d["items"]) and r.height < 0.01 and 190 < r.y0 < 310 and r.x0 < 40 and r.width > 80:
                lines.append(r.y0)
    if len(lines) != 2:
        raise ValueError(f"expected two dashed lines, found {lines}")
    return dict(zip(("CTR", "HRas"), sorted(lines)))


def tile_box(page, xref):
    """Where a tile lies on the Illustrator page (pt)"""
    return next(fitz.Rect(i["bbox"]) for i in page.get_image_info(xrefs=True) if i["xref"] == xref)


def _window(tag, dv):
    """The K14 tile moved dv rows along its own vertical axis (nearest pixel of the projection) and its saved ranges"""
    w = K14_WINDOW[tag]
    a = tifffile.imread(pinned(f"{FOLDER}/window_src/{w['parent'][0]}", w["parent"][1]))
    crop, ranges = with_ranges(pinned(f"{FOLDER}/window_src/{w['crop'][0]}", w["crop"][1]))
    c, s = np.cos(np.radians(w["theta"])), np.sin(np.radians(w["theta"]))
    v, u = np.mgrid[0:crop.shape[1], 0:crop.shape[2]].astype(float)
    take = lambda d: a[:, np.floor(w["y0"] + u * s + (v + d) * c + 0.5).astype(int),          # noqa: E731
                       np.floor(w["x0"] + u * c - (v + d) * s + 0.5).astype(int)]
    same = float((take(0.0) == crop).all(0).mean())
    win = take(dv)
    if w["whole_rows"]:                                        # keep the crop's own pixels and take only the new rows
        k = int(dv)
        if k <= 0 or same < 0.99:
            raise ValueError(f"K14 {tag}: moved {dv} rows and crop reproduced to {same:.4f}")
        win = np.concatenate([crop[:, k:], win[:, -k:]], 1)
    return win, ranges


def k14_tiles(doc, page, digits=9):
    """{tag: (pixels, 16 bit, moved; display ranges)}. digits: the K10 tiles' rows are rounded to this many decimals (3 for the
    image of Fig. 3D)"""
    k10 = {}
    for tag, y in art_lines(page).items():
        box, pm = tile_box(page, ART_XREF[tag]), fitz.Pixmap(doc, ART_XREF[tag])
        drawn = (y - box.y0) / box.height * pm.h
        row = collagen_row(np.frombuffer(pm.samples, np.uint8).reshape(pm.h, pm.w, pm.n))
        k10[tag] = round(drawn, digits), round(drawn - row, digits)
    offset = float(np.mean([v[1] for v in k10.values()]))
    tiles = {}
    for tag in K14_RGB:
        with tifffile.TiffFile(pinned(f"{FOLDER}/{K14_RGB[tag][0]}", K14_RGB[tag][1])) as t:
            xr = t.pages[0].tags["XResolution"].value
            rgb = np.ascontiguousarray(t.pages[0].asarray()[..., :3])
        if abs(xr[1] / xr[0] - UM_PER_PX) > 1e-4:
            raise ValueError(f"{K14_RGB[tag][0]}: {xr[1] / xr[0]:.6f} um per pixel")
        row = float(collagen_row(rgb)) + offset                 # where the manually drawn line would lie in this tile
        dv = row - k10[tag][0]
        dv = float(round(dv)) if K14_WINDOW[tag]["whole_rows"] else dv
        tiles[tag] = _window(tag, dv)
    return tiles


def line_of(tile, k14):
    """The collagen line of a 16-bit tile: its row in every pixel column"""
    a = tile.astype(float)
    return collagen_line(a[1], a[2], UM_PER_PX, **(dict(cell_marker=a[0]) if k14 else {}))
