"""The images of Fig. 3 B, D and G are cut from page 2 of the authors' Illustrator file of the main figures ("the art").

art_page() opens the page as the crops need it: without its text, axis keys, collagen lines and scale bar of panel B, which the figure code
draws. A crop is rendered at the highest resolution of the images inside it (600 to 4500 px per inch). Rectangles are in points of the
page with y down."""
import re
import sys
from pathlib import Path

import fitz
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.paths import inp  # noqa: E402

ART = "downstream/paper_inputs/main_figures_art/work/src/main_figures_*.ai"
B_LINES = rb"q 1 0 0 1 (179\.9\d*) ([\d.]+) cm\n0 0 m\n([\d.]+) 0 l\n([\d.]+) 0 l\n([\d.]+) 0 l\nS\nQ"      # one line per row of panel B
B_BAR = rb"q 1 0 0 1 361\.3327 624\.9359 cm\n0 0 m\n13\.076 0 l\nB\nQ"
D_LINES = rb"0\.549 w 0 j 0 J \[1\.197 1\.592\]0 d"                       # the dash of panel D's two lines
CROP_CAP_DPI = 4500
B_RECT = (179.9, 78.5, 377.2, 171.0)
D_RECT = (37.1, 196.7, 124.0, 307.7)
G_RECT = (130.0, 336.24, 591.2, 521.8)
G_TILE_XREFS = {("suprabasal", "0h"): 284, ("basal", "0h"): 262, ("xz", "0h"): 263,
                ("suprabasal", "4h"): 264, ("basal", "4h"): 265, ("xz", "4h"): 266,
                ("suprabasal", "12h"): 267, ("basal", "12h"): 268, ("xz", "12h"): 269,
                ("suprabasal", "24h"): 270, ("basal", "24h"): 271, ("xz", "24h"): 272}
G_TILE_W = 70.598                                   # width of a top-view tile
KEY_ARMS = ((183.04, 157.65, 183.04, 168.92), (182.32, 167.93, 192.97, 168.08),            # the axis keys' strokes: B, D and
            (40.35, 294.45, 40.35, 305.72), (39.62, 304.73, 50.27, 304.87),                # G's basal and side views
            (293.86, 468.36, 293.86, 477.33), (293.20, 476.48, 301.68, 476.60),
            (294.11, 510.14, 294.11, 519.10), (293.45, 518.26, 301.94, 518.37))


def art_path():
    return inp(ART)


def replaced(content, pattern, count, new=b""):
    """The page's drawing commands with the pattern replaced, which must occur count times"""
    content, n = re.subn(pattern, new, content)
    if n != count:
        raise ValueError(f"{pattern}: {n} matches, expected {count}")
    return content


def without_key_arms(content, page_height):
    def arm(m):
        x, y, dx, dy = (float(v) for v in m.groups())
        box = (min(x, x + dx), page_height - max(y, y + dy), max(x, x + dx), page_height - min(y, y + dy))
        found = any(max(abs(u - v) for u, v in zip(key, box)) < 0.02 for key in KEY_ARMS)
        return b"" if found else m.group(0)
    return re.sub(rb"q 1 0 0 1 ([\d.]+) ([\d.]+) cm\n0 0 m\n(-?[\d.]+) (-?[\d.]+) l\nS\nQ", arm, content)


def redact_text(page):
    for b in page.get_text("dict")["blocks"]:
        for line in b.get("lines", []):
            for s in line["spans"]:
                if s["text"].strip():
                    page.add_redact_annot(fitz.Rect(s["bbox"]))
    page.apply_redactions(images=fitz.PDF_REDACT_IMAGE_NONE, graphics=fitz.PDF_REDACT_LINE_ART_NONE,
                          text=fitz.PDF_REDACT_TEXT_REMOVE)


def art_page(edit=None):
    """The page. edit(document, page) changes its images"""
    doc = fitz.open(art_path())
    page = doc[1]
    stream = page.get_contents()[0]
    content = replaced(doc.xref_stream(stream), B_LINES, 2)
    content = replaced(content, B_BAR, 1)
    content = replaced(content, D_LINES, 2, b"0.549 w 0 j 0 J [0 1000]0 d")            # panel D's lines: kept but not visible
    doc.update_stream(stream, without_key_arms(content, page.mediabox.y1))
    if edit is not None:
        edit(doc, page)
    redact_text(page)
    return page


def replace_image(doc, page, xref, rgb):
    page.replace_image(xref, pixmap=fitz.Pixmap(fitz.csRGB, rgb.shape[1], rgb.shape[0], np.ascontiguousarray(rgb).tobytes(), False))


def b_lines():
    """Panel B's two collagen lines from the top row down: [(y, x0, x1)]"""
    doc = fitz.open(art_path())
    page = doc[1]
    rows = re.findall(B_LINES, doc.xref_stream(page.get_contents()[0]))
    return sorted((round(page.mediabox.y1 - float(y), 4), round(float(x), 4), round(float(x) + float(end), 4)) for x, y, _, _, end in rows)


def native_ppi(rect):
    """The highest native resolution (px per inch as placed) of the images inside rect."""
    page = fitz.open(art_path())[1]
    return max([i["width"] / fitz.Rect(i["bbox"]).width * 72 for i in page.get_image_info()
                if fitz.Rect(i["bbox"]).intersects(fitz.Rect(rect))], default=0.0)


def crop_dpi(rect):
    return int(min(CROP_CAP_DPI, max(600.0, np.ceil(native_ppi(rect)))))


def render(page, rect, dpi):
    pix = page.get_pixmap(dpi=dpi, clip=fitz.Rect(rect), alpha=False)
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, pix.n)


def save_png(a, path):
    from PIL import Image
    Image.fromarray(np.ascontiguousarray(a)).save(path)
