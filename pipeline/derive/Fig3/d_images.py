"""Fig. 3D: side views of K10 and K14 protein (green) with nuclei (magenta) and collagen (blue) in control and HRas G12V skin at day
7 (common/day7_tiles.py) as they lie in panel D of the Illustrator file (_art.py).
  Fig3D_K10.png  K10. The control tile is composed from its 16-bit crop at the display range saved in the file, by
      the rule ImageJ uses (checked on the HRas tile: within 2 of 255 levels of ImageJ's own export). The HRas tile is the one
      placed in the file. On both the K10 black point is then raised to 30 of 255
  Fig3D_K14.png  K14 in the same boxes with its dashed collagen lines
  Fig3D_K10_lines.json  the collagen lines of the K10 tiles as [x, y] per pixel column in fractions of the picture
"""
import json
import sys
from pathlib import Path

import fitz
import numpy as np
import tifffile

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
import _art  # noqa: E402
from common import day7_tiles as T  # noqa: E402
from common.paths import out  # noqa: E402

OUTPUTS = ["images/D/Fig3D_K10.png", "images/D/Fig3D_K14.png", "images/D/Fig3D_K10_lines.json"]
K10_BLACK = 30
LINE = dict(width=0.976, dashes="[2.928 1.952] 0")              # prints as 1 pt, 3 on, 2 off


def on_page(line_rows, box, shape):
    """A line (one row per pixel column, pixel edges from the tile's top) as points on the Illustrator page"""
    h, w = shape
    xs = box.x0 + (np.arange(w) + 0.5) / w * box.width
    ys = box.y0 + np.asarray(line_rows) / h * box.height
    return [fitz.Point(float(x), float(y)) for x, y in zip(xs, ys)]


def k10(dpi):
    """(image, {tag: collagen line})"""
    tiles = {tag: T.k10_tile(tag) for tag in T.K10}
    export = tifffile.imread(T.pinned(f"{T.FOLDER}/cat_crop_for_demo/{T.K10_RGB_EXPORT[0]}", T.K10_RGB_EXPORT[1]))
    d = np.abs(T.composite(*tiles["HRas"]).astype(int) - export.astype(int))
    if d.max() > 2 or d.mean() > 0.5:
        raise ValueError(f"the composite is not ImageJ's (max {d.max()}, mean {d.mean():.3f})")
    page = _art.art_page(lambda doc, page: _art.replace_image(doc, page, T.ART_XREF["CTR"], T.composite(*tiles["CTR"])))
    r = fitz.Rect(_art.D_RECT)
    lines = {tag: [[(round(p.x, 4) - r.x0) / r.width, (round(p.y, 4) - r.y0) / r.height]
                   for p in on_page(T.line_of(a, False), T.tile_box(page, T.ART_XREF[tag]), a.shape[1:])] for tag, (a, _) in tiles.items()}
    a = _art.render(page, _art.D_RECT, dpi).astype(float)
    o, white = a.copy(), a.min(2) >= 250
    o[..., 1] = np.clip((a[..., 1] - K10_BLACK) / (255.0 - K10_BLACK), 0, 1) * 255
    o[white] = a[white]
    return np.round(o).astype(np.uint8), lines


def k14(dpi):
    lines = []

    def tiles(doc, page):
        for tag, (a, ranges) in T.k14_tiles(doc, page, digits=3).items():
            lines.append(on_page(T.line_of(a, True), T.tile_box(page, T.ART_XREF[tag]), a.shape[1:]))
            _art.replace_image(doc, page, T.ART_XREF[tag], T.composite(a, ranges))
    page = _art.art_page(tiles)
    page.add_redact_annot(fitz.Rect(_art.D_RECT))              # what is drawn on the K10 tiles
    page.apply_redactions(images=fitz.PDF_REDACT_IMAGE_NONE, graphics=fitz.PDF_REDACT_LINE_ART_REMOVE_IF_TOUCHED,
                          text=fitz.PDF_REDACT_TEXT_REMOVE)
    shape = page.new_shape()
    for line in lines:
        shape.draw_polyline(line)
        shape.finish(color=(1, 1, 1), closePath=False, lineCap=0, **LINE)
    shape.commit()
    return _art.render(page, _art.D_RECT, dpi)


def main(out_dir):
    dpi = _art.crop_dpi(_art.D_RECT)
    image, lines = k10(dpi)
    _art.save_png(image, out(out_dir, OUTPUTS[0]))
    _art.save_png(k14(dpi), out(out_dir, OUTPUTS[1]))
    out(out_dir, OUTPUTS[2]).write_text(json.dumps(lines, indent=1) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
