"""The last steps of a main figure's page on its SVG: the panels of a row 6 pt apart and the row as wide as the page (pack_rows), and the rows
4 pt apart (set_row_gaps).

A panel = the page's group with the panel's letter as id, the groups <letter>_..., and other elements of the page that belong to it
(attach). A row = the panels whose letters stand on one line. Distances are measured between inks on renders of the page.

Only the transforms of the drawn elements change. When a row is scaled, type keeps its size, lines keep their width and dashes, texts set
end to end stay together, and a y title keeps its distance from the numbers of its axis."""
import copy
import math
import re
import xml.etree.ElementTree as ET

import fitz
import numpy as np
from matplotlib.font_manager import FontProperties
from matplotlib.textpath import TextToPath

SVG = "{http://www.w3.org/2000/svg}"
ET.register_namespace("", SVG[1:-1])
ET.register_namespace("xlink", "http://www.w3.org/1999/xlink")
MARGIN_PT = 14.4                                                 # 0.2 inch between the ink and the edge of the page
GAP_PT, ROW_GAP_PT = 6.0, 4.0                                    # between panels, between rows
LETTER_PT = 14.3                                                 # panel letters
PX = 72 / 216                                                    # pt per pixel of the renders
UNIT = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)


# ── transforms: (a, b, c, d, e, f), x' = a x + c y + e, y' = b x + d y + f ────────────────────────────────────────

def product(m, n):
    """n first, then m"""
    return (m[0] * n[0] + m[2] * n[1], m[1] * n[0] + m[3] * n[1], m[0] * n[2] + m[2] * n[3], m[1] * n[2] + m[3] * n[3],
            m[0] * n[4] + m[2] * n[5] + m[4], m[1] * n[4] + m[3] * n[5] + m[5])


def inverse(m):
    a, b, c, d, e, f = m
    det = a * d - b * c
    return d / det, -b / det, -c / det, a / det, (c * f - d * e) / det, (b * e - a * f) / det


def transform_of(e):
    m = UNIT
    for name, args in re.findall(r"(matrix|translate|scale|rotate)\s*\(([^)]*)\)", e.get("transform") or ""):
        v = [float(x) for x in args.replace(",", " ").split()]
        if name == "matrix":
            n = tuple(v)
        elif name == "translate":
            n = (1.0, 0.0, 0.0, 1.0, v[0], v[1] if len(v) > 1 else 0.0)
        elif name == "scale":
            n = (v[0], 0.0, 0.0, v[1] if len(v) > 1 else v[0], 0.0, 0.0)
        else:
            cos, sin = math.cos(math.radians(v[0])), math.sin(math.radians(v[0]))
            n = (cos, sin, -sin, cos, 0.0, 0.0)
            if len(v) == 3:                                      # about a point
                n = product(product((1, 0, 0, 1, v[1], v[2]), n), (1, 0, 0, 1, -v[1], -v[2]))
        m = product(m, n)
    return m


def drawn(e, above=UNIT):
    """(element, the transform of the groups around it) of everything drawn in a group"""
    for c in e:
        if c.tag == SVG + "g":
            yield from drawn(c, product(above, transform_of(c)))
        elif c.tag not in (SVG + "defs", SVG + "clipPath", SVG + "title", SVG + "metadata", SVG + "style"):
            yield c, above


def on_page(e, above):
    return product(above, transform_of(e))


def put(e, above, m):
    """Give an element the transform m on the page"""
    own = product(inverse(above), m)
    e.set("transform", "matrix(" + " ".join(f"{v:.6g}" if i < 4 else f"{v:.4f}" for i, v in enumerate(own)) + ")")


def move(e, above, dx, dy):
    put(e, above, product((1, 0, 0, 1, dx, dy), on_page(e, above)))


# ── texts ─────────────────────────────────────────────────────────────────────────────────────────────────────────

def anchor(e, above):
    m, x, y = on_page(e, above), float(e.get("x", 0) or 0), float(e.get("y", 0) or 0)
    return m[0] * x + m[2] * y + m[4], m[1] * x + m[3] * y + m[5]


def width(e, m):
    """None for a text whose size is not in its style"""
    style = e.get("style", "")
    size = re.search(r"font-size: ?([\d.]+)", style)
    if not size:
        return None
    font = FontProperties(family="Arial", weight="bold" if "700" in style or "bold" in style else "normal", size=float(size[1]))
    return TextToPath().get_text_width_height_descent("".join(e.itertext()), font, ismath=False)[0] * math.hypot(m[0], m[1])


def level(m):
    return abs(m[1]) <= 1e-6 and abs(m[2]) <= 1e-6


def number_columns(texts):
    """The columns of numbers beside y axes: [(one member, x from, x to, y from, y to, alignment)]"""
    columns = {}
    for e, above in texts:
        m, style = on_page(e, above), e.get("style", "")
        if not level(m) or "text-anchor: middle" in style or width(e, m) is None:
            continue
        side = "end" if "text-anchor: end" in style else "start"
        x, y = anchor(e, above)
        key = next((k for k in columns if k[0] == side and abs(k[1] - x) <= 0.3), (side, x))
        columns.setdefault(key, []).append((e, width(e, m), y))
    out = []
    for (side, x), members in columns.items():
        if len(members) > 1:
            widest, ys = max(w for _, w, _ in members), [y for _, _, y in members]
            out.append((members[0][0], *((x - widest, x) if side == "end" else (x, x + widest)), min(ys) - 8.0, max(ys), side))
    return out


def numbers_of(e, above, columns):
    """One of the numbers an upright title stands beside (None for any other text)"""
    m = on_page(e, above)
    w = width(e, m)
    if abs(m[0]) > 1e-3 or abs(abs(m[1]) - 1) > 1e-3 or w is None:
        return None
    x, y = anchor(e, above)
    near = []
    for member, x0, x1, y0, y1, side in columns:
        d = x0 - x if side == "end" else x - x1
        if -1.0 <= d <= 25.0 and y1 >= y - w and y0 <= y + w:
            near.append((d, len(near), member))
    return min(near)[2] if near else None


def first_of_run(texts):
    """{id of a text: id of the first text of its run}: texts set end to end on a line"""
    items = []
    for e, above in texts:
        m = on_page(e, above)
        w, style = width(e, m), e.get("style", "")
        if level(m) and w is not None:
            x, y = anchor(e, above)
            left = x - w / 2 if "middle" in style else x - w if "text-anchor: end" in style else x
            items.append((y, left, left + w, id(e)))
    items.sort(key=lambda v: (round(v[0] / 4.0), v[1]))
    ends, first = {}, {}
    for y, left, right, i in sorted(items, key=lambda v: v[1]):
        before = next((k for k, (y_, right_) in ends.items() if abs(y_ - y) <= 3.5 and -0.3 <= left - right_ <= 0.8), None)
        first[i] = i if before is None else before
        ends[first[i]] = (y if before is None else ends[before][0], right)
    return first


# ── panels ────────────────────────────────────────────────────────────────────────────────────────────────────────

class Panel:
    def __init__(self, root, page, letter, members):
        self.root, self.page, self.letter, self.members = root, page, letter, members

    def drawn(self):
        for e in self.members:
            if e.tag == SVG + "g":
                yield from drawn(e, transform_of(e))
            else:
                yield e, UNIT

    def letter_at(self):
        """(y, x) of the panel's letter"""
        return next(anchor(e, above)[::-1] for e, above in self.drawn() if e.tag == SVG + "text" and "".join(e.itertext()).strip() == self.letter)

    def render(self, dpi=216, clip=None):
        """Where the panel has ink on a render of it alone"""
        root = copy.deepcopy(self.root)
        page, mine = next(c for c in root if c.tag == SVG + "g"), {id(e) for e in self.members}
        for e, of_page in zip(list(page), list(self.page)):
            if id(of_page) not in mine and e.tag != SVG + "defs":
                page.remove(e)
        pixels = fitz.open(stream=ET.tostring(root), filetype="svg")[0].get_pixmap(dpi=dpi, alpha=True, clip=clip)
        return np.frombuffer(pixels.samples, np.uint8).reshape(pixels.h, pixels.w, pixels.n)[..., -1] > 0

    def bottom(self):
        """The panel's lowest ink on a fine render"""
        x0, _, x1, y1 = box(self.render())
        w, h = (float(v) for v in self.root.get("viewBox").split()[2:])
        strip = fitz.Rect(x0 - 1, y1 - 3, x1 + 1, y1 + 2) & fitz.Rect(0, 0, w, h)
        rows = np.nonzero(self.render(576, strip).any(1))[0]
        return strip.y0 + (rows.max() + 1) * 72 / 576 if len(rows) else y1

    def move(self, dx, dy=0.0):
        for e, above in list(self.drawn()):
            move(e, above, dx, dy)

    def scale(self, k):
        """Scale the panel about the top left corner of its ink"""
        x0, y0 = box(self.render())[:2]
        scaling = (k, 0.0, 0.0, k, x0 - k * x0, y0 - k * y0)
        elements = list(self.drawn())
        texts = [(e, above) for e, above in elements if e.tag == SVG + "text"]
        first, at = first_of_run(texts), {id(e): anchor(e, above) for e, above in texts}
        by = {}                                                  # how far each text moves: as the first of its run
        for e, _ in texts:
            x, y = at[first.get(id(e), id(e))]
            by[id(e)] = (scaling[0] * x + scaling[4] - x, scaling[3] * y + scaling[5] - y)
        columns = number_columns(texts)
        beside = {id(e): numbers_of(e, above, columns) for e, above in texts}
        for e, above in elements:
            if e.tag == SVG + "text":
                dx, dy = by[id(e)]
                move(e, above, dx if beside[id(e)] is None else by[id(beside[id(e)])][0], dy)
                continue
            put(e, above, product(scaling, on_page(e, above)))
            if e.get("style"):
                thin = lambda v: f"{float(v) / k:.4g}"           # noqa: E731
                style = re.sub(r"stroke-width: ?([\d.eE+-]+)(px)?", lambda m: f"stroke-width: {thin(m[1])}", e.get("style"))
                e.set("style", re.sub(r"stroke-dasharray: ?([\d., eE+-]+)", lambda m: "stroke-dasharray: " + ",".join(
                    thin(v) for v in m[1].replace(",", " ").split()), style))


def box(ink):
    """(left, top, right, bottom) of a render's ink (pt)"""
    columns, rows = np.nonzero(ink.any(0))[0], np.nonzero(ink.any(1))[0]
    return columns.min() * PX, rows.min() * PX, (columns.max() + 1) * PX, (rows.max() + 1) * PX


def distance(left, right):
    """Between the inks of two neighbors. Where their boxes overlap (a title that runs under the next panel's letter), the closest approach at
    the heights they share"""
    d = box(right)[0] - box(left)[2]
    if d > 0:
        return d
    shared = np.nonzero(left.any(1) & right.any(1))[0]
    if len(shared) >= 0.25 * min(left.any(1).sum(), right.any(1).sum()):
        end, start = left.shape[1] - 1 - np.argmax(left[shared][:, ::-1], axis=1), np.argmax(right[shared], axis=1)
        if (end < start).any():
            return float((start - end - 1)[end < start].min() * PX)
    return d


def panels_of(root, attach):
    page, members = next(c for c in root if c.tag == SVG + "g"), {}
    for e in page:
        name = re.fullmatch(r"([A-Z][′']?)(_.*)?", e.get("id") or "")
        if e.tag == SVG + "g" and name:
            members.setdefault(name[1], []).append(e)
    for letter, elements in (attach(page) if attach else {}).items():
        members[letter].extend(elements)
    return {letter: Panel(root, page, letter, m) for letter, m in members.items()}


def rows_of(panels):
    """The panels of each row from left to right"""
    at = {letter: p.letter_at() for letter, p in panels.items()}
    rows = []
    for letter in sorted(at, key=at.get):
        row = next((r for r in rows if abs(at[r[0]][0] - at[letter][0]) < 2.0), None)
        if row:
            row.append(letter)
        else:
            rows.append([letter])
    return [[panels[letter] for letter in sorted(r, key=lambda n: at[n][1])] for r in rows]


def grow(root, by):
    """Make the page higher"""
    view = [float(v) for v in root.get("viewBox").split()]
    view[3] += by
    root.set("viewBox", " ".join(f"{v:g}" for v in view))
    root.set("height", f"{view[3]:g}pt")


def as_bytes(root):
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


# ── the steps ─────────────────────────────────────────────────────────────────────────────────────────────────────

def pack_rows(svg, together=(), attach=None):
    """Move the panels of each row until GAP_PT lies between them, and scale the row until it ends at the page's right margin. The rows below keep
    their distance. together: rows (by their letters) whose plots are to keep one scale: the smallest of them. attach: function of the page
    that gives {letter: elements outside the panel's group that belong to it}"""
    root = ET.fromstring(svg)
    panels = panels_of(root, attach)
    rows = rows_of(panels)
    bottoms = [max(p.bottom() for p in row) for row in rows]
    right_margin = float(root.get("viewBox").split()[2]) - MARGIN_PT
    scale = {}
    for row in (r for r in rows if len(r) > 1):
        total = 1.0
        for _ in range(6):
            ink = [p.render() for p in row]
            by = MARGIN_PT - box(ink[0])[0]
            if abs(by) > 0.01:
                row[0].move(by)
                ink[0] = row[0].render()
            for i in range(1, len(row)):
                by = GAP_PT - distance(ink[i - 1], ink[i])
                if abs(by) > 0.01:
                    row[i].move(by)
                    ink[i] = row[i].render()
            boxes = [box(v) for v in ink]
            over = max(b[2] for b in boxes) - right_margin
            if abs(over) < 0.1:
                break
            k = 1.0 - over / sum(b[2] - b[0] for b in boxes)
            for p in row:
                p.scale(k)
            total *= k
        scale["".join(p.letter for p in row)] = total
    for row in rows:
        name = "".join(p.letter for p in row)
        if name in together and abs(min(scale[n] for n in together) / scale[name] - 1.0) > 1e-12:
            for p in row:
                p.scale(min(scale[n] for n in together) / scale[name])
    by = 0.0
    for row, bottom in zip(rows, bottoms):
        if abs(by) > 1e-6:
            for p in row:
                p.move(0.0, by)
        by = max(p.bottom() for p in row) - bottom
    for _ in range(4):                                           # repeated because a render ends at the page's edge
        over = max(box(p.render())[3] for p in panels.values()) - (float(root.get("viewBox").split()[3]) - MARGIN_PT)
        if over <= 0.01:
            break
        grow(root, over)
    return as_bytes(root)


def ink(page, clip):
    """The box of the ink inside clip (None without ink)"""
    pixels = page.get_pixmap(dpi=600, alpha=False, clip=clip)
    dark = (np.frombuffer(pixels.samples, np.uint8).reshape(pixels.h, pixels.w, pixels.n) < 245).any(2)
    ys, xs = np.nonzero(dark)
    if len(xs):
        return fitz.Rect(clip.x0 + xs.min() * 72 / 600, clip.y0 + ys.min() * 72 / 600, clip.x0 + (xs.max() + 1) * 72 / 600, clip.y0 + (ys.max() + 1) * 72 / 600)


def letters(page):
    """[(top, letter)] of the panel letters on a rendered page"""
    out = []
    for span in (s for block in page.get_text("dict")["blocks"] for line in block.get("lines", []) for s in line["spans"]):
        text = span["text"].strip()
        if abs(span["size"] - LETTER_PT) <= 0.6 and re.fullmatch(r"[A-Z][′'″]?", text):
            (x0, _, x1, _), base = span["bbox"], span["origin"][1]
            glyph = ink(page, fitz.Rect(x0, base - 0.716 * span["size"] - 0.5, x1, base + 0.25 * span["size"]))
            if glyph is not None:
                out.append((glyph.y0, text))
    return sorted(out, key=lambda v: v[0])


def row_gaps(root):
    """[(letters of a row, distance of their tops from the lowest ink above)] from the second row down"""
    with fitz.open(stream=ET.tostring(root), filetype="svg") as document:
        page, rows = document[0], []
        for top, letter in letters(page):
            if rows and top - rows[-1][1] <= 3.0:
                rows[-1][0].append(letter)
            else:
                rows.append(([letter], top))
        return [(row, round(top - ink(page, fitz.Rect(0, above, page.rect.width, top - 0.3)).y1, 2))
                for (_, above), (row, top) in zip(rows, rows[1:])]


def set_row_gaps(svg, attach=None):
    """Move the rows up or down until ROW_GAP_PT lies between them, and end the page as far below the last row as before"""
    root = ET.fromstring(svg)
    panels, moved = panels_of(root, attach), 0.0
    while True:
        gaps = row_gaps(root)
        wrong = next((i for i, (_, gap) in enumerate(gaps) if abs(ROW_GAP_PT - gap) > 0.05), None)
        if wrong is None:
            break
        by = ROW_GAP_PT - gaps[wrong][1]
        for row, _ in gaps[wrong:]:
            for letter in row:
                panels[letter].move(0.0, by)
        moved += by
    grow(root, moved)
    return as_bytes(root)
