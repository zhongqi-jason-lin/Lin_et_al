"""A page as one SVG that Illustrator opens as plain, editable objects.

    svg_twin.write(file, (width, height), [(figure, x, y, "A"), ..., (texts, 0, 0, None)], "Figure_S4")

Each figure is saved by matplotlib as an SVG with live text and put with its top left corner at (x, y) (pt, y down). Its paths, texts and images
are written flat in page coordinates into one group per panel without clipping, symbols or nested groups: a path or an image that matplotlib
clips is cut at the clip's edge. The figure without a panel holds the page's texts: a panel letter goes into its panel's group. The others stand
before the groups."""
import base64
import copy
import io
import math
import re
import xml.etree.ElementTree as ET

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

SVG, HREF = "{http://www.w3.org/2000/svg}", "{http://www.w3.org/1999/xlink}href"
ET.register_namespace("", SVG[1:-1])
ET.register_namespace("xlink", HREF[1:-5])
UNIT = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)


def number(v):
    s = f"{v:.4f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


# ── transforms (a, b, c, d, e, f): x' = a x + c y + e, y' = b x + d y + f ─────────────────────────────────────────

def product(a, b):
    """a first, then b"""
    return (a[0] * b[0] + a[1] * b[2], a[0] * b[1] + a[1] * b[3], a[2] * b[0] + a[3] * b[2], a[2] * b[1] + a[3] * b[3],
            a[4] * b[0] + a[5] * b[2] + b[4], a[4] * b[1] + a[5] * b[3] + b[5])


def apply(m, x, y):
    return m[0] * x + m[2] * y + m[4], m[1] * x + m[3] * y + m[5]


def transform_of(e):
    m = UNIT
    for name, args in re.findall(r"(\w+)\s*\(([^)]*)\)", e.get("transform") or ""):
        v = [float(x) for x in re.split(r"[\s,]+", args.strip()) if x]
        if name == "matrix":
            t = tuple(v)
        elif name == "translate":
            t = (1, 0, 0, 1, v[0], v[1] if len(v) > 1 else 0.0)
        elif name == "scale":
            t = (v[0], 0, 0, v[1] if len(v) > 1 else v[0], 0, 0)
        elif name == "rotate":
            cos, sin = math.cos(math.radians(v[0])), math.sin(math.radians(v[0]))
            t = (cos, sin, -sin, cos, 0, 0)
            if len(v) == 3:
                t = product(product((1, 0, 0, 1, -v[1], -v[2]), t), (1, 0, 0, 1, v[1], v[2]))
        m = product(t, m)                                        # the last one named comes first
    return m


# ── paths: [(segments, closed)], a segment = its 2 (line) or 4 (Bezier curve) points ──────────────────────────────

def read_path(d, m):
    """The path data that matplotlib writes on the page"""
    paths, i, at, start = [], 0, None, None
    parts = re.findall(r"[MLHVCQZz]|-?[\d.]+(?:e-?\d+)?", d)
    place = lambda p: apply(m, *(float(f"{v:.4f}") for v in p))  # noqa: E731
    while i < len(parts):
        if parts[i].isalpha():
            command = parts[i]
            i += 1
        if command in "Zz":
            if paths[-1][0] and place(at) != place(start):
                paths[-1][0].append((place(at), place(start)))
            paths[-1][1], at = True, start
            continue
        n = {"M": 2, "L": 2, "H": 1, "V": 1, "C": 6, "Q": 4}[command]
        v = [float(p) for p in parts[i:i + n]]
        i += n
        if command == "M":
            paths.append([[], False])
            at = start = tuple(v)
            command = "L"
            continue
        if command in "HV":
            v = [v[0], at[1]] if command == "H" else [at[0], v[0]]
        if command == "Q":
            v = [at[0] + 2 / 3 * (v[0] - at[0]), at[1] + 2 / 3 * (v[1] - at[1]), v[2] + 2 / 3 * (v[0] - v[2]), v[3] + 2 / 3 * (v[1] - v[3]), *v[2:]]
        points = [tuple(v[k:k + 2]) for k in range(0, len(v), 2)]
        paths[-1][0].append((place(at), *map(place, points)))
        at = points[-1]
    return [(segments, closed) for segments, closed in paths if segments]


def path_data(paths):
    out = []
    for segments, closed in paths:
        out.append("M " + " ".join(number(v) for v in segments[0][0]))
        out += [("L " if len(s) == 2 else "C ") + " ".join(number(v) for p in s[1:] for v in p) for s in segments]
        if closed:
            out.append("Z")
    return " ".join(out)


def between(a, b, t):
    return a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t


def split(s, places):
    """A segment cut at places (its parameters from 0 to 1)"""
    out, before = [], 0.0
    for t in places:
        u, rows = (t - before) / (1 - before), [list(s)]
        while len(rows[-1]) > 1:                                 # de Casteljau
            rows.append([between(a, b, u) for a, b in zip(rows[-1], rows[-1][1:])])
        out.append(tuple(r[0] for r in rows))
        s, before = tuple(r[-1] for r in reversed(rows)), t
    return [*out, s]


def crossings(s, clip):
    """Where a segment meets the four lines of a clip"""
    out = []
    for k, edges in ((0, (clip[0], clip[2])), (1, (clip[1], clip[3]))):
        p = [q[k] for q in s]
        for edge in edges:
            if len(s) == 2:
                roots = [(edge - p[0]) / (p[1] - p[0])] if abs(p[1] - p[0]) > 1e-9 else []
            else:
                c = [-p[0] + 3 * p[1] - 3 * p[2] + p[3], 3 * p[0] - 6 * p[1] + 3 * p[2], -3 * p[0] + 3 * p[1], p[0] - edge]
                roots = [float(r.real) for r in np.roots(c) if abs(r.imag) < 1e-9] if any(abs(v) > 1e-9 for v in c[:3]) else []
            out += [t for t in roots if 1e-9 < t < 1 - 1e-9]
    out.sort()
    return [t for i, t in enumerate(out) if i == 0 or t - out[i - 1] > 1e-9]


def middle(s):
    return between(*s, 0.5) if len(s) == 2 else tuple(0.125 * s[0][k] + 0.375 * s[1][k] + 0.375 * s[2][k] + 0.125 * s[3][k] for k in (0, 1))


def length(s):
    if len(s) == 2:
        return math.dist(*s)
    p = np.array(s, float)
    x, w = np.polynomial.legendre.leggauss(16)
    t = (x + 1) / 2
    speed = (3 * ((1 - t) ** 2)[:, None] * (p[1] - p[0]) + 6 * ((1 - t) * t)[:, None] * (p[2] - p[1]) + 3 * (t ** 2)[:, None] * (p[3] - p[2]))
    return float(np.sum(w * np.linalg.norm(speed, axis=1)) / 2)


def within(b, clip):
    return b[0] >= clip[0] - 1e-6 and b[1] >= clip[1] - 1e-6 and b[2] <= clip[2] + 1e-6 and b[3] <= clip[3] + 1e-6


def cut_fill(paths, clip):
    """A filled path cut to the clip: the parts outside are folded onto its edge"""
    fold = lambda p: (min(max(p[0], clip[0]), clip[2]), min(max(p[1], clip[1]), clip[3]))        # noqa: E731
    out = []
    for segments, _ in paths:
        folded = [tuple(map(fold, q)) for s in segments for q in split(s, crossings(s, clip))]
        folded = [s for s in folded if any(abs(p[k] - s[0][k]) > 1e-9 for p in s[1:] for k in (0, 1))]
        if folded:
            out.append((folded, True))
    return out


def cut_stroke(paths, clip):
    """The parts of a line inside the clip: [(path, its distance from the line's start)]"""
    out = []
    for segments, closed in paths:
        pieces = [q for s in segments for q in split(s, crossings(s, clip))]
        kept = [within((*middle(s), *middle(s)), clip) for s in pieces]
        if all(kept):
            out.append(((pieces, closed), 0.0))
            continue
        runs, distance = [], 0.0
        for i, s in enumerate(pieces):
            if kept[i]:
                if i == 0 or not kept[i - 1]:
                    runs.append(([], distance))
                runs[-1][0].append(s)
            distance += length(s)
        if closed and kept[0] and kept[-1]:                      # the last part runs on into the first
            runs[0] = (runs.pop()[0] + runs[0][0], 0.0)
        out += [((run, False), at) for run, at in runs]
    return out


# ── the elements of a figure ──────────────────────────────────────────────────────────────────────────────────────

def element(tag, **attributes):
    return ET.Element(SVG + tag, attributes)


def style_of(e):
    return {k.strip(): v.strip() for k, v in re.findall(r"([\w-]+)\s*:\s*([^;]+)", e.get("style", ""))}


def style_text(style):
    return "; ".join(f"{k}: {v}" for k, v in style.items())


class Drawn:
    """What a figure's SVG draws: elements = [(tag, element, transform to the page, clip or None, style, path data)]"""

    def __init__(self, svg, x, y):
        self.by_id = {e.get("id"): e for e in svg.iter() if e.get("id")}
        self.elements = []
        self.read(svg, (1, 0, 0, 1, x, y), None, {})

    def clip_of(self, e, m, around):
        """The clip of an element (always a rectangle) within the clip around it"""
        shape = self.by_id[re.match(r"url\(#([^)]+)\)", e.get("clip-path"))[1]][0]
        if shape.tag == SVG + "rect":
            x, y, w, h = (float(number(float(shape.get(k)))) for k in ("x", "y", "width", "height"))
            corners = [apply(m, x, y), apply(m, x + w, y + h)]
        else:
            corners = [p for segments, _ in read_path(shape.get("d"), m) for s in segments for p in s]
        xs, ys = zip(*corners)
        clip = min(xs), min(ys), max(xs), max(ys)
        return clip if around is None else (max(clip[0], around[0]), max(clip[1], around[1]), min(clip[2], around[2]), min(clip[3], around[3]))

    def read(self, e, m, clip, style):
        tag = e.tag.split("}")[-1]
        if tag in ("defs", "clipPath", "metadata", "style", "title"):
            return
        m, style = product(transform_of(e), m), {**style, **style_of(e)}
        if e.get("clip-path"):
            clip = self.clip_of(e, m, clip)
        if tag == "use":                                         # a marker
            shape = self.by_id[e.get(HREF).lstrip("#")]
            m = product(transform_of(shape), product((1, 0, 0, 1, float(e.get("x", 0)), float(e.get("y", 0))), m))
            self.elements.append(("path", e, m, clip, {**style_of(shape), **style}, shape.get("d")))
        elif tag in ("path", "image", "text"):
            self.elements.append((tag, e, m, clip, style, e.get("d")))
        else:
            for child in e:
                self.read(child, m, clip, style)


def flat_path(m, clip, style, d):
    paths, style = read_path(d, m), dict(style)
    scale = math.sqrt(abs(m[0] * m[3] - m[1] * m[2]))
    if "stroke-width" in style:
        style["stroke-width"] = number(float(style["stroke-width"]) * scale)
    if style.get("stroke-dasharray", "none") != "none":
        style["stroke-dasharray"] = ",".join(number(float(v) * scale) for v in re.split(r"[\s,]+", style["stroke-dasharray"]) if v)
    if "opacity" in style:
        opacity = float(style.pop("opacity"))
        for k in ("fill-opacity", "stroke-opacity"):
            style[k] = number(opacity * float(style.get(k, 1)))
    fill, stroke = style.get("fill", "black") != "none", style.get("stroke", "none") != "none"
    if not paths or not (fill or stroke):
        return []
    xs, ys = zip(*(p for segments, _ in paths for s in segments for p in s))
    if clip is None or within((min(xs), min(ys), max(xs), max(ys)), clip):
        return [element("path", d=path_data(paths), style=style_text(style))]
    out, inside = [], cut_fill(paths, clip) if fill else []
    if inside:
        out.append(element("path", d=path_data(inside), style=style_text({**style, "stroke": "none"})))
    if stroke:
        parts, style = cut_stroke(paths, clip), {**style, "fill": "none"}
        if style.get("stroke-dasharray", "none") != "none":      # every part goes on where the dashes of the whole line are
            start = float(style.get("stroke-dashoffset", 0))
            out += [element("path", d=path_data([p]), style=style_text({**style, "stroke-dashoffset": number(start + at)})) for p, at in parts]
        elif parts:
            out.append(element("path", d=path_data([p for p, _ in parts]), style=style_text(style)))
    return out


def flat_text(e, m, style):
    e = copy.deepcopy(e)
    e.attrib.pop("clip-path", None)
    e.attrib.pop("transform", None)
    e.set("transform", f"matrix({' '.join(map(number, m))})")
    e.set("style", re.sub(r"font-family:[^;]+", "font-family: Arial", style_text(style)))
    return [e]


def flat_image(e, m, clip, style):
    x, y, w, h = float(e.get("x", 0)), float(e.get("y", 0)), float(e.get("width")), float(e.get("height"))
    (xa, ya), (xb, yb) = apply(m, x, y), apply(m, x + w, y + h)
    x0, x1, y0, y1 = min(xa, xb), max(xa, xb), min(ya, yb), max(ya, yb)
    image = Image.open(io.BytesIO(base64.b64decode(e.get(HREF).split(",", 1)[1])))
    if yb < ya:
        image = image.transpose(Image.FLIP_TOP_BOTTOM)
    w, h = image.size
    if clip is not None and not within((x0, y0, x1, y1), clip):  # whole pixels
        left, right = (int(round((v - x0) / (x1 - x0) * w)) for v in (max(x0, clip[0]), min(x1, clip[2])))
        top, bottom = (int(round((v - y0) / (y1 - y0) * h)) for v in (max(y0, clip[1]), min(y1, clip[3])))
        if (left, top, right, bottom) != (0, 0, w, h):
            image = image.crop((left, top, right, bottom))
            width, height = x1 - x0, y1 - y0
            x0, y0 = x0 + left / w * width, y0 + top / h * height
            x1, y1 = x0 + (right - left) / w * width, y0 + (bottom - top) / h * height
    png = io.BytesIO()
    image.save(png, format="PNG")
    out = element("image", x=number(x0), y=number(y0), width=number(x1 - x0), height=number(y1 - y0), preserveAspectRatio="none")
    if style:
        out.set("style", style_text({k: v for k, v in style.items() if k.startswith("image") or k == "opacity"}))
    out.set(HREF, "data:image/png;base64," + base64.b64encode(png.getvalue()).decode())
    return [out]


def flat_elements(figure, x, y):
    """[(tag, matplotlib's element, the elements for the page)]"""
    with plt.rc_context({"svg.fonttype": "none", "svg.hashsalt": "twin", "svg.image_inline": True}):
        svg = io.BytesIO()
        figure.savefig(svg, format="svg", transparent=True, metadata={"Date": None})
    for tag, e, m, clip, style, d in Drawn(ET.fromstring(svg.getvalue()), x, y).elements:
        yield tag, e, flat_path(m, clip, style, d) if tag == "path" else flat_text(e, m, style) if tag == "text" else flat_image(e, m, clip, style)


def write(file, page_pt, parts, page_id):
    w, h = map(number, page_pt)
    svg, page = element("svg", width=f"{w}pt", height=f"{h}pt", viewBox=f"0 0 {w} {h}", version="1.1"), element("g", id=page_id)
    svg.append(page)
    groups = {}
    for figure, x, y, panel in parts:
        for tag, e, elements in flat_elements(figure, x, y):
            text = "".join(e.itertext()).strip()
            name = panel or (text if tag == "text" and re.fullmatch(r"[A-Z]′?", text) else None)
            (page if name is None else groups.setdefault(name, element("g", id=name))).extend(elements)
    page.extend(groups[name] for name in sorted(groups))
    ET.ElementTree(svg).write(file, encoding="utf-8", xml_declaration=True)
