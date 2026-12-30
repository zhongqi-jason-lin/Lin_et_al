"""What the figures share to draw panels and put them on a page.

A page = parts (each a matplotlib figure at its place) and drawings (SVG files in page coordinates). The places and sizes
are in drawings/layout.json (points): page_pt, title_id, parts (panel, part, x, y, and for a plot the figure's size, the axes and
where the titles of its axes stand), texts (the figure's name and the panel letters)."""
import base64
import copy
import io
import itertools
import re
import sys
import xml.etree.ElementTree as ET
from contextlib import contextmanager

import matplotlib._mathtext as mathtext_layout
import matplotlib.mathtext as mathtext
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle
from matplotlib.text import Text
from matplotlib.textpath import TextToPath
from PIL import Image

import plot_style as ps
import svg_twin

SVG, HREF = "{http://www.w3.org/2000/svg}", "{http://www.w3.org/1999/xlink}href"
ET.register_namespace("", SVG[1:-1])
ET.register_namespace("xlink", HREF[1:-5])
IMAGE_DASH = dict(color="white", lw=1.0, ls=(0, (3.0, 2.0)), dash_capstyle="butt")


# ── drawing ───────────────────────────────────────────────────────────────────────────────────────────────────────

class CenteredLines(Text):
    """An axis title of several lines whose lines an SVG keeps as centered texts"""

    def draw(self, renderer):
        draw_text = renderer.draw_text

        def of_this_text(gc, x, y, s, prop, angle, ismath=False, mtext=None):
            return draw_text(gc, x, y, s, prop, angle, ismath=ismath, mtext=self)
        renderer.draw_text = of_this_text
        try:
            super().draw(renderer)
        finally:
            renderer.draw_text = draw_text


def key_dash():
    """The dashes of a key's line of KEY_LINE_PT: two equal ones with a gap in the middle"""
    on, off = plt.rcParams["lines.dashed_pattern"]
    return on + off / 2 - ps.KEY_LINE_PT / 2, (on, off)


def text_width(s, size):
    return TextToPath().get_text_width_height_descent(s, FontProperties(family="Arial", weight="bold", size=size), ismath=False)[0]


def plot_figure(part):
    """The figure of a plot and its axes at their size on the page (a part of layout.json)"""
    f = plt.figure(figsize=[v / 72 for v in part["size"]])
    axes = [f.add_axes(box) for box in part["axes"]]
    if "y_title_pad" in part:
        axes[0].yaxis.labelpad = part["y_title_pad"]
    for name in "xy":
        for ax, place in zip(axes, part.get(f"{name}_titles", ())):
            if place:
                getattr(ax, f"{name}axis").set_label_coords(*place)
    return f, axes


def plot_area(ax):
    """Width and height of a plot (pt)"""
    return [a * b * 72 for a, b in zip(ax.get_position().size, ax.figure.get_size_inches())]


class Canvas:
    """A figure of w x h pt drawn on in pt with y down"""

    def __init__(self, w, h):
        self.fig = plt.figure(figsize=(w / 72, h / 72))
        self.fig.patch.set_visible(False)
        self.w, self.h = w, h
        self.ax = self.fig.add_axes([0, 0, 1, 1], zorder=5)
        self.ax.set_xlim(0, w)
        self.ax.set_ylim(h, 0)
        self.ax.set_axis_off()

    def tile(self, x, y, w, h, image=None):
        ax = self.fig.add_axes([x / self.w, 1 - (y + h) / self.h, w / self.w, h / self.h], zorder=1)
        ax.set_axis_off()
        if image is not None:
            ax.imshow(image, interpolation="none", aspect="auto", extent=(0, 1, 0, 1))
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
        return ax

    def text(self, x, y, s, size, color="black", ha="left", va="baseline", rotation=0, weight="bold", **kw):
        return self.ax.text(x, y, s, fontsize=size, color=color, ha=ha, va=va, rotation=rotation, weight=weight, rotation_mode="anchor",
                            linespacing=1.1, **kw)

    def words(self, x, y, parts, size=ps.font_pt("legend")):
        """Words side by side in their colors: [(text, color)]. Returns their right end"""
        for s, color in parts:
            t = self.text(x, y, s, size, color=color)
            x = t.get_window_extent(self.fig.canvas.get_renderer()).x1 * 72 / self.fig.dpi
        return x

    def scale_bar(self, right, bottom, length):
        """The scale bar of an image whose right and bottom edges are given"""
        x, y = right - ps.SCALE_BAR_INSET_PT, bottom - ps.SCALE_BAR_INSET_PT - ps.SCALE_BAR_PT / 2
        self.ax.plot([x - length, x], [y, y], color="white", lw=ps.SCALE_BAR_PT, solid_capstyle="butt", zorder=6)

    def dashed_line(self, points, key=None):
        """A white dashed line. key: the box of an axis key, which the line stops short of"""
        gap = ps.AXIS_KEY_LINE_GAP_PT
        if key is not None and any(x < key[2] + gap and key[1] - gap <= y <= key[3] + gap for x, y in points):
            start = key[2] + gap
            cut = []
            for (xa, ya), (xb, yb) in zip(points, points[1:]):
                if xa < start <= xb:
                    cut.append((start, ya + (yb - ya) * (start - xa) / (xb - xa)))
                if xb >= start:
                    cut.append((xb, yb))
            points = cut
        self.ax.plot(*zip(*points), zorder=6, **IMAGE_DASH)


def repeated(image, across, down=None, ppi=300):
    """An image with every pixel repeated until it is printed at 300 pixels per inch or more. across, down: size of a pixel on the page (pt)"""
    fx, fy = (max(1, int(np.ceil(ppi * v / 72 - 1e-9))) for v in (across, down or across))
    return np.repeat(np.repeat(image, fy, axis=0), fx, axis=1)


def mask_image(labels, fill):
    """The nuclei of a label image in one gray with a black outline on black"""
    from skimage.segmentation import find_boundaries
    image = np.zeros(labels.shape + (3,), np.uint8)
    image[labels > 0] = [round(v * 255) for v in to_rgb(fill)]
    image[find_boundaries(labels, mode="inner")] = 0
    return image


@contextmanager
def superscripts(floor_pt, size_of_label=False, share=0.7):
    """A superscript is share (0.7) of the size of its text, and at least floor_pt. matplotlib measures a label at another size than it prints it.
    size_of_label: the printed size counts in the measurement too"""
    parse, layout, draw, usual = mathtext.MathTextParser.parse, Text._get_layout, Text.draw, mathtext_layout.SHRINK_FACTOR
    label = [None]

    def parse_with_floor(self, s, dpi=72, prop=None, *, antialiased=None):
        factor = max(share, floor_pt / (label[0] or prop.get_size_in_points()))
        if factor != mathtext_layout.SHRINK_FACTOR:
            mathtext.MathTextParser._parse_cached.cache_clear()
            mathtext_layout.SHRINK_FACTOR = factor
        return parse(self, s, dpi, prop, antialiased=antialiased)

    def of_label(method):
        def run(self, *args, **kw):
            outer, label[0] = label[0], self.get_fontsize()
            try:
                return method(self, *args, **kw)
            finally:
                label[0] = outer
        return run
    mathtext.MathTextParser.parse = parse_with_floor
    if size_of_label:
        Text._get_layout, Text.draw = of_label(layout), of_label(draw)
    try:
        yield
    finally:
        mathtext.MathTextParser.parse, Text._get_layout, Text.draw, mathtext_layout.SHRINK_FACTOR = parse, layout, draw, usual


@contextmanager
def superscript_letters(floor_pt):
    """Like superscripts, but only the letters are larger: they stay where a superscript of 0.7 of the size of its text stands"""
    usual = mathtext_layout.Char.shrink

    def shrink(letter):
        mathtext_layout.Node.shrink(letter)
        if letter.size < mathtext_layout.NUM_SIZE_LEVELS:
            k = min(1.0, max(mathtext_layout.SHRINK_FACTOR, floor_pt / letter.fontsize))
            for name in ("fontsize", "width", "height", "depth"):
                setattr(letter, name, getattr(letter, name) * k)
    mathtext_layout.Char.shrink = shrink
    mathtext.MathTextParser._parse_cached.cache_clear()
    try:
        yield
    finally:
        mathtext_layout.Char.shrink = usual
        mathtext.MathTextParser._parse_cached.cache_clear()


@contextmanager
def style(title_pt=None, scripts=None):
    """The figures' matplotlib settings. title_pt: the size of all titles when it is not the main figures'. scripts: how superscripts are set
    (superscripts or superscript_letters)"""
    sizes = dict(ps.FONT_PT)
    if title_pt:
        ps.FONT_PT.update(axis_title=title_pt, panel_title=title_pt, suptitle=title_pt)
    try:
        with plt.rc_context(), scripts or superscripts(ps.SUPERSCRIPT_PT, size_of_label=bool(title_pt)):
            ps.apply_prism_style()
            yield
    finally:
        ps.FONT_PT.update(sizes)


# ── page ──────────────────────────────────────────────────────────────────────────────────────────────────────────

def text_figure(page):
    """The figure's name and the panel letters on a figure of the size of the page"""
    f = plt.figure(figsize=[v / 72 for v in page["page_pt"]])
    f.patch.set_visible(False)
    for t in page["texts"]:
        f.text(t["x"], t["y"], t["text"], fontsize=t["size"], weight=t["weight"])
    return f


def gray_picture():
    """A gray pixel as the image of an SVG"""
    png = io.BytesIO()
    Image.new("L", (1, 1), 224).save(png, format="PNG")
    return "data:image/png;base64," + base64.b64encode(png.getvalue()).decode()


def missing(image, w, h, box=None):
    """A gray box in place of an image that is not in this repository. box: its left, top, right and bottom (pt). Without box it fills the whole
    figure"""
    print(f"not in this repository: {image}")
    c = Canvas(w, h)
    x0, y0, x1, y1 = box or (0, 0, w, h)
    c.ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, color="0.88", lw=0))
    c.text((x0 + x1) / 2, (y0 + y1) / 2, "image not in\nthis repository", 5, color="0.4", ha="center", va="center", weight="normal")
    return c.fig


def draw(function, size, box=None):
    """The figure that a function draws, or when an image is missing a gray box of its size or at box (nothing when it has no size)"""
    try:
        return function()
    except FileNotFoundError as error:
        plt.close("all")
        return missing(error.filename, *size, box) if size else Canvas(1, 1).fig


def draw_parts(page, functions):
    """{(panel, part): figure} for write_page"""
    size = {(p["panel"], p["part"]): p.get("size") for p in page["parts"]}
    return {key: draw(function, size[key]) for key, function in functions.items()}


def write_page(path, page, figures, drawings=()):
    """The page's SVG. figures: {(panel, part): figure}. drawings: [(panel, SVG file or a function that returns its root, place among the panel's
    elements)], or for a drawing in several layers {the layer's id in the file: its place} from the lowest up"""
    parts = [(figures[p["panel"], p["part"]], p["x"], p["y"], p["panel"]) for p in page["parts"]]
    svg_twin.write(path, tuple(page["page_pt"]), parts + [(text_figure(page), 0.0, 0.0, None)], page["title_id"])
    if drawings:
        root = ET.parse(path).getroot()
        for panel, drawing, place in drawings:
            group = next((g for g in root.iter(SVG + "g") if g.get("id") == panel), None)
            if group is None:                                    # a panel of drawings only: groups stand in the order of their names
                group, names = ET.Element(SVG + "g", {"id": panel}), [g.get("id") or "" for g in root[0]]
                root[0].insert(next(i for i, name in enumerate(names) if name > panel), group)
            try:
                drawn = drawing() if callable(drawing) else ET.parse(drawing).getroot()
            except FileNotFoundError as error:
                x, y, w, h = page["drawings"][panel]
                drawn = svg_elements(missing(error.filename, w, h), x, y)
            for layer, first in place.items() if isinstance(place, dict) else ((None, place),):
                for k, element in enumerate(drawn if layer is None else next(g for g in drawn if g.get("id") == layer)):
                    group.insert(first + k, element)
        ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def numbers(text):
    return [float(v) for v in re.findall(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:e[-+]?\d+)?", text)]


def svg_elements(f, x=0.0, y=0.0, move=(0.0, 0.0), line_breaks=False):
    """What a figure draws as SVG elements of the page: the figure's top left corner at (x, y), then moved by move (coordinates rounded to
    1e-4 pt before and after). line_breaks: keep those between the elements"""
    out = io.BytesIO()
    w, h = (v * 72 for v in f.get_size_inches())
    svg_twin.write(out, (w, h), [(f, x, y, "figure")], "page")
    plt.close(f)
    elements = list(ET.fromstring(out.getvalue())[0][0])
    short = lambda v: f"{v:.4f}".rstrip("0").rstrip(".")                         # noqa: E731
    for e in elements:
        if not line_breaks:
            e.tail = None
        if any(move):
            if e.tag == SVG + "path":
                turn = itertools.cycle(move)
                e.set("d", re.sub(r"-?[\d.]+", lambda m: short(float(m[0]) + next(turn)), e.get("d")))
            else:
                a, b, c, d, dx, dy = numbers(e.get("transform"))
                e.set("transform", "matrix(" + " ".join(short(v) for v in (a, b, c, d, dx + move[0], dy + move[1])) + ")")
    return elements


def shift_element(e, by):
    """Moves an SVG element by its transform"""
    if by:
        a, b, c, d, dx, dy = numbers(e.get("transform") or "1 0 0 1 0 0")
        e.set("transform", f"matrix({a:.6g} {b:.6g} {c:.6g} {d:.6g} {dx + by[0]:.4f} {dy + by[1]:.4f})")


def pictures(f, x, y):
    """The images on a figure placed at (x, y) as they are written into an SVG"""
    return [e.get(HREF) for e in svg_elements(f, x, y) if e.tag == SVG + "image"]


def ink_box(root):
    """The box of what an SVG draws measured on a render of it"""
    import fitz
    pixels = fitz.open(stream=ET.tostring(root), filetype="svg")[0].get_pixmap(dpi=288, alpha=True)
    a = np.frombuffer(pixels.samples, np.uint8).reshape(pixels.h, pixels.w, pixels.n)[..., -1]
    ys, xs = np.nonzero(a)
    return xs.min() / 4, ys.min() / 4, (xs.max() + 1) / 4, (ys.max() + 1) / 4


def cut_panels(page_svg, file_of, beside={}):
    """One SVG file_of(panel) per panel: its group of the page (and the groups named <panel>_...) without its letter with a margin of 2 pt.
    beside: {panel: number of the page's first paths that belong to it}"""
    root = ET.parse(page_svg).getroot()
    for panel in [g.get("id") for g in root[0] if g.tag == SVG + "g" and "_" not in g.get("id")]:
        one = copy.deepcopy(root)
        page = one[0]
        group = next(e for e in page if e.get("id") == panel)
        keep = [e for e in page if (e.get("id") or "").split("_")[0] == panel] + [e for e in page if e.tag == SVG + "path"][:beside.get(panel, 0)]
        for e in list(page):
            if e not in keep:
                page.remove(e)
        for e in list(group):
            if e.tag == SVG + "text" and "".join(e.itertext()).strip() == panel:
                group.remove(e)
        x0, y0, x1, y1 = ink_box(one)
        x, y, w, h = x0 - 2, y0 - 2, x1 - x0 + 4, y1 - y0 + 4
        one.set("width", f"{w:.2f}pt")
        one.set("height", f"{h:.2f}pt")
        one.set("viewBox", f"{x:.2f} {y:.2f} {w:.2f} {h:.2f}")
        ET.ElementTree(one).write(file_of(panel), encoding="utf-8", xml_declaration=True)


def arial_or_exit():
    """Stop when matplotlib cannot find Arial (README, Redraw a figure)"""
    from matplotlib import font_manager
    for weight in ("normal", "bold"):
        try:
            font_manager.findfont(FontProperties(family="Arial", weight=weight), fallback_to_default=False)
        except ValueError:
            sys.exit(f"Arial ({weight}) is not installed, or matplotlib's font list predates it: see README, Redraw a figure.")
