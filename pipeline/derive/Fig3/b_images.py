"""Images of Fig. 3B: Fig3B_images.png has the four side views (control and HRas at day 7, nuclei magenta, collagen blue) cut from the
Illustrator file (_art.py). Its images hold the K10 transcripts in their green channel, which is set to 0 here. The space between the
two columns is widened to 11.5 pt on the page and its arrows are taken out: the figure code draws them. Fig3B_images.json: the dashed
collagen lines and the arrows as [x0, x1, y] in fractions of the picture."""
import json
import sys
from pathlib import Path

import fitz
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _art  # noqa: E402
from common.paths import out  # noqa: E402

OUTPUTS = ["images/B/Fig3B_images.png", "images/B/Fig3B_images.json"]
RECT = fitz.Rect(_art.B_RECT)
ROWS = ((78.6, 118.5), (122.8, 171.0))                       # top and bottom of the two rows
GAP = (250.0, 300.0)                                         # the space between the columns lies in here
SCALE, GAP_PT = 0.9758 * 1.0897567849686849, 11.5            # size on the page of the figure, width of the space there


def white_margin(a, white=250):
    """True on the all-white rows and columns at the edges of an image"""
    full = a.min(axis=2) >= white
    margin = np.zeros(full.shape, bool)
    for whole, rows in ((full.all(axis=1), True), (full.all(axis=0), False)):
        inside = np.flatnonzero(~whole)
        edge = np.ones(len(whole), bool)
        edge[inside[0]:inside[-1] + 1] = False
        margin |= edge[:, None] if rows else edge[None, :]
    return margin


def without_green(doc, page):
    for info in page.get_image_info(xrefs=True):
        if fitz.Rect(info["bbox"]).intersects(RECT):
            pix = fitz.Pixmap(doc, info["xref"])
            a = np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, 3).copy()
            a[..., 1] = np.where(white_margin(a), a[..., 1], 0)
            _art.replace_image(doc, page, info["xref"], a)


def without_arrows(a):
    """The picture without its two arrows and the space around each: [(left, right, y of the arrow)] on the page"""
    a = a.copy()
    kx, ky = a.shape[1] / RECT.width, a.shape[0] / RECT.height
    c0, c1 = (int(round((x - RECT.x0) * kx)) for x in GAP)
    arrows = []
    for top, bottom in ROWS:
        rows = slice(int(round((top - RECT.y0) * ky)), int(round((bottom - RECT.y0) * ky)))
        white = np.flatnonzero((a[rows, c0:c1].min(axis=2) >= 245).mean(axis=0) > 0.6) + c0
        g0, g1 = white.min(), white.max() + 1
        ink = np.flatnonzero(a[rows, g0:g1].max(axis=2).min(axis=1) < 100)
        arrows.append((RECT.x0 + g0 / kx, RECT.x0 + g1 / kx, RECT.y0 + (rows.start + (ink.min() + ink.max() + 1) / 2) / ky))
        a[rows, g0:g1] = 255
    return a, arrows


def main(out_dir):
    page = _art.art_page(without_green)
    a, arrows = without_arrows(_art.render(page, _art.B_RECT, _art.crop_dpi(_art.B_RECT)))
    kx = a.shape[1] / RECT.width
    gap = min(right - left for left, right, _ in arrows)
    split = (max(left for left, _, _ in arrows) + min(right for _, right, _ in arrows)) / 2
    n = int(np.ceil((GAP_PT / SCALE - gap) * kx))
    a = np.insert(a, [int(round((split - RECT.x0) * kx))] * n, 255, axis=1)
    width = RECT.width + n / kx

    def fraction(x0, x1, y):
        x0, x1 = ((x + (n / kx if x > split else 0.0) - RECT.x0) / width for x in (x0, x1))
        return [x0, x1, (y - RECT.y0) / RECT.height]
    images = [fitz.Rect(i["bbox"]) for i in page.get_image_info() if fitz.Rect(i["bbox"]).intersects(RECT)]
    lines = []
    for y, x0, x1 in _art.b_lines():
        lines += sorted(fraction(round(max(x0, r.x0), 4), round(min(x1, r.x1), 4), y) for r in images
                        if r.y0 <= y <= r.y1 and min(x1, r.x1) > max(x0, r.x0))
    _art.save_png(a, out(out_dir, OUTPUTS[0]))
    out(out_dir, OUTPUTS[1]).write_text(json.dumps(dict(lines=lines, arrows=[fraction(*r) for r in arrows]), indent=1) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
