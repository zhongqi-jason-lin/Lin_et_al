"""Drawing over the 3D movies (2 and 4): the camera, shapes with smooth edges, and the axis key as the camera sees it.

World (um): x = image columns (right), y = image rows (down), z = up. The camera is orthographic: tilt 0 looks straight down, tilt 90 looks
from the side (from +y), and the azimuth turns it about the vertical axis."""
import numpy as np
from PIL import Image, ImageColor, ImageDraw, ImageFont

import movie_common as mc

FINE = 4                                                    # shapes are drawn this many times larger and averaged down
STROKE, ARM, LETTER = 6, 33, 38                             # the axis key, px


def camera(tilt, azimuth):
    """Screen right, screen up and view direction in the world (degrees)."""
    th, ph = np.radians(tilt), np.radians(azimuth)
    r = np.array([1.0, 0.0, 0.0])
    u = np.array([0.0, -np.cos(th), np.sin(th)])
    turn = np.array([[np.cos(ph), -np.sin(ph), 0], [np.sin(ph), np.cos(ph), 0], [0, 0, 1]])
    return turn @ r, turn @ u, turn @ np.cross(r, u)


def project(points, tilt, azimuth, size, um_px, center):
    """World points -> (x px, y px, depth um) on a (height, width) screen whose middle shows `center`."""
    r, u, d = camera(tilt, azimuth)
    q = np.asarray(points, float) - np.array(center)
    return np.c_[(size[1] - 1) / 2 + q @ r / um_px, (size[0] - 1) / 2 - q @ u / um_px, q @ d]


class Draw:
    """ImageDraw with smooth edges: each pixel takes a shape's color by the share of the pixel the shape covers. Text goes to PIL as it is."""

    def __init__(self, im):
        self.im, self.pil = im, ImageDraw.Draw(im)
        self.text = self.pil.text

    def line(self, points, fill, width):
        p, w = np.asarray([tuple(q)[:2] for q in points], float), max(float(width), 1.0)
        joint = "curve" if len(p) > 2 else None
        self._paint(lambda d, x, y: d.line(self._fine(p, x, y), fill=255, width=max(1, int(round(w * FINE))), joint=joint), self._around(p, w), fill)

    def polygon(self, points, fill):
        p = np.asarray([tuple(q)[:2] for q in points], float)
        self._paint(lambda d, x, y: d.polygon(self._fine(p, x, y), fill=255), self._around(p, 1), fill)

    def rectangle(self, box, fill=None, outline=None, width=1):
        self._box("rectangle", box, fill, outline, width)

    def ellipse(self, box, fill=None, outline=None, width=1):
        self._box("ellipse", box, fill, outline, width)

    @staticmethod
    def _fine(p, x, y):                                     # a pixel's center -> the center of its FINE x FINE block
        return [((q[0] - x + 0.5) * FINE - 0.5, (q[1] - y + 0.5) * FINE - 0.5) for q in p]

    @staticmethod
    def _around(p, w):
        return p[:, 0].min() - w, p[:, 1].min() - w, p[:, 0].max() + w, p[:, 1].max() + w

    def _box(self, shape, box, fill, outline, width):
        """As in PIL the box (x0, y0, x1, y1) covers the pixels x0..x1 and y0..y1."""
        x0, y0, x1, y1 = (float(v) for v in box)

        def paint(ink, **how):
            self._paint(lambda d, x, y: getattr(d, shape)(((x0 - x) * FINE, (y0 - y) * FINE, (x1 + 1 - x) * FINE - 1, (y1 + 1 - y) * FINE - 1), **how),
                        (x0 - 1, y0 - 1, x1 + 2, y1 + 2), ink)
        if fill is not None:
            paint(fill, fill=255, outline=None)
        if outline is not None:
            paint(outline, fill=None, outline=255, width=max(1, int(round(width * FINE))))

    def _paint(self, shape, around, ink):
        im, (w, h) = self.im, self.im.size
        x0, y0 = max(int(np.floor(around[0])) - 2, 0), max(int(np.floor(around[1])) - 2, 0)
        x1, y1 = min(int(np.ceil(around[2])) + 3, w), min(int(np.ceil(around[3])) + 3, h)
        if x1 <= x0 or y1 <= y0:
            return
        fine = Image.new("L", ((x1 - x0) * FINE, (y1 - y0) * FINE), 0)
        shape(ImageDraw.Draw(fine), x0, y0)
        cover = np.asarray(fine.reduce(FINE), np.float32)[..., None] / 255.0
        if not cover.any():
            return
        ink = ImageColor.getrgb(ink) if isinstance(ink, str) else ink
        ink = np.array([float(v) for v in ink] + [255.0] * (4 - len(ink)), np.float32)
        old = np.asarray(im.crop((x0, y0, x1, y1)), np.float32)
        a_old, a_ink = old[..., 3:4] / 255.0, ink[3] / 255.0
        a = cover * a_ink + (1 - cover) * a_old
        new = np.concatenate([(cover * a_ink * ink[:3] + (1 - cover) * a_old * old[..., :3]) / np.maximum(a, 1e-6), a * 255.0], -1)
        im.paste(Image.fromarray(np.clip(np.round(np.where(cover > 0, new, old)), 0, 255).astype(np.uint8), im.mode), (x0, y0))


def ease(t):
    """0 -> 1 with a soft start and a soft end."""
    t = float(min(max(t, 0.0), 1.0))
    return t * t * (3 - 2 * t)


def ramp(t, a, b):
    return ease((t - a) / (b - a))


def _angle(a, b):
    return float(np.arctan2(a[0] * b[1] - a[1] * b[0], a @ b))


def axes_seen(tilt, azimuth):
    """The x, y (up in the top view) and z axes on the screen as [(vector, name, opacity)]. A foreshortened axis fades (gone at 0.30 of its
    length, full at 0.55), and of two axes closer than 40 degrees the shorter one fades (gone at 18 degrees)."""
    r, u, _ = camera(tilt, azimuth)
    vs = [np.array([a @ r, -(a @ u)]) for a in (np.array([1, 0, 0]), np.array([0, -1, 0]), np.array([0, 0, 1]))]
    length = [float(np.hypot(*v)) for v in vs]
    shown, out = [ramp(n, 0.30, 0.55) for n in length], []
    for i, v in enumerate(vs):
        a = shown[i]
        for j, w in enumerate(vs):
            if j != i and length[i] > 1e-9 and length[j] > 1e-9:
                close = 1 - ramp(np.degrees(abs(_angle(v, w))), 18.0, 40.0)
                a *= 1 - close * ramp(length[j] - length[i], -0.20, 0.20) * shown[j]
        out.append((v, "xyz"[i], a))
    return out


def axis_key(im, corner, axes, scale=1.0, alpha=1.0):
    """Draw axes [(vector, name, opacity)] from `corner` (px): a bar each with its letter beyond the tip. Where two bars leave a corner open on the
    outside, the corner is filled up to their miter. A letter shows once its axis is at least half opaque."""
    axes = [a for a in axes if a[2] > 0.004 and np.hypot(*a[0]) > 1e-6]
    if alpha <= 0 or not axes:
        return
    w, arm, f = STROKE * scale, ARM * scale - STROKE * scale / 2, ImageFont.truetype(mc.FONT_B, int(round(LETTER * scale * FINE)))
    o = np.asarray(corner, float)
    unit, tips, op = [v / np.hypot(*v) for v, _, _ in axes], [o + v * arm for v, _, _ in axes], [a for _, _, a in axes]
    shapes = []                                                                  # (corners, opacity)
    for u, tip, a in zip(unit, tips, op):
        n = np.array([-u[1], u[0]]) * w / 2
        shapes.append(([o + n, tip + n, tip - n, o - n], a))
    for i in range(len(axes)):
        for j in range(i + 1, len(axes)):
            ui, uj = unit[i], unit[j]
            if np.hypot(*(ui + uj)) < 1e-3:                                      # opposite bars have no corner
                continue
            angle = abs(_angle(ui, uj))
            covered = [m for m in range(len(axes)) if m not in (i, j)
                       and not (np.sign(_angle(ui, unit[m])) == np.sign(_angle(ui, uj)) and abs(_angle(ui, unit[m])) < angle)]
            a = min(op[i], op[j]) * float(np.prod([1 - op[m] for m in covered]))
            if a <= 0.004:
                continue
            out = -(ui + uj) / np.hypot(*(ui + uj))
            reach = min((w / 2) / max(np.sin(angle / 2), 1e-6), (w / 2) * np.sqrt(2))
            p = [o]
            for u, other in ((ui, uj), (uj, ui)):
                n = np.array([-u[1], u[0]])
                edge = o + (-n if n @ other > 0 else n) * w / 2
                p += [edge, edge - u * max((out @ (edge - o) - reach) / min(out @ u, -1e-6), 0.0)]
            shapes.append(([p[0], p[1], p[2], p[4], p[3]], a))
    letters = []
    for (_, name, a), tip, u in zip(axes, tips, unit):
        b = f.getbbox(name)
        letters.append((name, tip + u * (3.0 + abs(u[0]) * (b[2] - b[0]) / FINE / 2 + abs(u[1]) * (b[3] - b[1]) / FINE / 2), b, ramp(a, 0.5, 1.0)))
    p = np.array([q for s, _ in shapes for q in s] + [q for _, q, _, _ in letters])
    x0, y0 = np.floor(p.min(0) - 40).astype(int)
    x1, y1 = np.ceil(p.max(0) + 40).astype(int)
    clear = np.ones(((y1 - y0) * FINE, (x1 - x0) * FINE), np.float32)

    def lay(paint, a):
        m = Image.new("L", (clear.shape[1], clear.shape[0]), 0)
        paint(ImageDraw.Draw(m))
        return 1 - a * np.asarray(m, np.float32) / 255
    for s, a in shapes:
        clear *= lay(lambda d: d.polygon([((q[0] - x0) * FINE, (q[1] - y0) * FINE) for q in s], fill=255), a)
    for name, q, b, a in letters:
        clear *= lay(lambda d: d.text(((q[0] - x0) * FINE - (b[0] + b[2]) / 2, (q[1] - y0) * FINE - (b[1] + b[3]) / 2), name, font=f, fill=255), a)
    cover = np.asarray(Image.fromarray(np.round((1 - clear) * 255).astype(np.uint8)).reduce(FINE), np.float32) * alpha
    tile = np.full(cover.shape + (4,), 255, np.uint8)
    tile[..., 3] = np.clip(np.round(cover), 0, 255).astype(np.uint8)
    im.alpha_composite(Image.fromarray(tile), (int(x0), int(y0)))
