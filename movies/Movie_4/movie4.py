"""Movie S4: one EDU in 3D in the ablated field of Fig. 3 G (K10MS2 mouse 9, 0 h after the ablation).

    python movie4.py render <input_dir> <frames_dir>        2106 frames, 1440 x 810 (GPU, or a slow CPU)
    python movie4.py encode <frames_dir> <out_dir>          60 fps, three times -> Movie_4.mp4, Movie_4.mov
Environment: LIN_FONT_DIR (Arial.ttf, Arial Bold.ttf), LIN_FFMPEG (default: imageio-ffmpeg's FFmpeg 7.0.2).

<input_dir> holds the files prepare.py writes. Left: Fig. 3 G's drawing of the epidermis, then the EDU drawing of Fig. 4 D. Right: the imaged
field. The 30 um circle around the laser's aim is drawn on both sides, and both sides move together.
  opening   the whole field (maximum projection of K14-H2BmCh) zooms into the 50 um window of Fig. 3 G and the drawing into one EDU.
  3D        the window tilts into 3D, the fluorescence gives way to the nuclear masks, and the circle grows down into the EDU's cylinder. Nuclei
            outside it turn faint and suprabasal nuclei inside it cyan. The camera goes to the side, once around, and back to the top.
  switch    MCP-GFP comes on, the circle is now the ablated region, and the projection narrows to one plane 15 um above the collagen.
  pass      down through the single planes to 4 um below the collagen with a stop at 12 um, where the ablation spot is brightest: an arrow points
            to it and the view zooms in on it twofold."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageFont
from scipy import ndimage as ndi

DRAWINGS = Path(__file__).resolve().parents[1] / "drawings"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import movie_common as mc  # noqa: E402
from overlay import Draw, axes_seen, axis_key, camera, ease, project, ramp  # noqa: E402

FPS = 60
UM, DZ = 0.27, 0.5                                                      # um per pixel, per plane
# ---- the layout, px
W, H, SQ, INSET, LINE = 1440, 810, 714, 25, 4
IMAGE = np.array([588, 14])                                             # the square image at the top left
VIEW_X, VIEW_W = 470, 950                                               # the 3D view is wider than the square and as high
KEY_X, KEY_Y = 945, 762                                                 # the channel key's middle
COLUMN_X, COLUMN_W, DRAWING_W = 80, 430, 330                            # the left column and the EDU drawing in it
WHITE, GRAY = (255, 255, 255), (179, 179, 179)
CHANNELS = (("reporter", [("K10MS2", mc.GREEN), ("/+", mc.GREEN, "sup"), ("; MCP-GFP", mc.GREEN)]), ("h2b", [("K14-H2BmCh", mc.MAGENTA)]),
            ("shg", [("SHG", mc.SHG_BLUE)]))
MASK_KEY = [("Nuclear masks", GRAY)]
LAYER_KEY = [("Suprabasal", (0, 217, 255)), ("; ", WHITE), ("Basal", GRAY), ("; ", WHITE), ("Outside the EDU", (128, 128, 128))]
# ---- the linear display: black and white of every channel
WINDOW = 186                                                            # px, Fig. 3 G's 50 um
PROJECTION = {"h2b": (1700.0, 15000.0), "reporter": (2800.0, 11000.0)}
PLANE = {"shg": (180.0, 1100.0), "reporter": (1400.0, 7000.0), "h2b": (600.0, 12000.0)}
VOLUME = (1400.0, 13000.0)                                              # K14-H2BmCh in 3D
# ---- 3D (um from the middle of the circle and from the collagen)
BOX = (-30.0, 30.0, -30.0, 30.0, -3.0, 28.0)
AIM = (0.0, 0.0, 9.0)
SUPRABASAL, NUCLEUS, OUTSIDE = (0.0, 0.85, 1.0), (0.70, 0.70, 0.70), (0.55, 0.55, 0.55)
MASK_OPACITY, OUTSIDE_OPACITY = 8.0, 0.07                               # per um
RADIUS, TOP, BOTTOM = 15.0, 16.0, -3.0                                  # the cylinder: from above the highest nucleus to below the lowest
TILT, TURN, UM_NEAR, UM_TOP = 60.0, 30.0, 0.072, WINDOW * UM / SQ       # the first tilt, um per px after it and in the top view
# ---- the pass
FIRST, STOP, LAST = 15.0, 12.0, -4.0                                    # planes (um above the collagen)
ZOOM, ZOOM_AT, SPOT = 2.0, (90.5, 85.0), (90.5, 76.5)                   # px in the window: the zoom's middle, the ablation spot
ALL_PLANES = (0.0, 24.5)
# ---- the time table, s
OPENING, VOLUME_S, GREEN_ON = 4.4, 15.6, 15.0
GREEN_LEAD = VOLUME_S - GREEN_ON
NARROW, NARROW_S = 2.4, 2.6
SWITCH = NARROW + NARROW_S - GREEN_LEAD
DOWN_1, ARROW_S, ZOOM_S, DOWN_2, HOLD, FADE = 1.6, 0.9, 2.6, 4.6, 0.5, 0.5
PASS = DOWN_1 + ARROW_S + ZOOM_S + DOWN_2 + HOLD + FADE
LENGTH = OPENING + VOLUME_S + SWITCH + PASS


def bold(px):
    return ImageFont.truetype(mc.FONT_B, px)


NAME, LABEL = bold(mc.TEXT["label_px"]), bold(mc.TEXT["title_px"])
KEY, KEY_SUP = bold(mc.TEXT["key_px"]), bold(round(mc.TEXT["key_px"] * mc.TEXT["sup"]))
ARROW_TEXT = "Subnuclear ablation"
ARROW_TEXT_AT = (SQ - INSET - LABEL.getlength(ARROW_TEXT), INSET - 6)


def remember(store, key, draw):
    """Reuse a drawing whose rounded arguments came before."""
    if key not in store:
        if len(store) > 300:
            store.clear()
        store[key] = draw()
    return store[key]


def layer(size=(W, H)):
    return Image.new("RGBA", size, (0, 0, 0, 0))


# ---- dashed outlines
def distance(p, a, b):
    """Of points p (n, 2) to the segment a-b."""
    ab = b - a
    t = np.clip(((p - a) @ ab) / max(float(ab @ ab), 1e-12), 0.0, 1.0)
    return np.hypot(*(p - (a + t[:, None] * ab)).T)


def dashed_ring(d, curve, color, n=28, clear_of=()):
    """The closed curve(angle) in n dashes. clear_of = [(a, b, distance)]: a dash breaks off that far from a segment a-b."""
    half = 0.6 * np.pi / n
    for k in range(n):
        c = 2 * np.pi * k / n
        if not clear_of:
            d.line(curve(np.linspace(c - half, c + half, 6)), color, LINE)
            continue
        p = curve(np.linspace(c - half, c + half, 25))
        free = np.min([distance(p, np.asarray(a, float), np.asarray(b, float)) - r for a, b, r in clear_of], axis=0)
        run = []
        for i in range(len(p)):
            edge = p[i - 1] + (p[i] - p[i - 1]) * free[i - 1] / (free[i - 1] - free[i]) if i and (free[i] >= 0) != (free[i - 1] >= 0) else None
            if free[i] >= 0:
                run += [p[i]] if edge is None else [edge, p[i]]
            elif run:
                d.line(run + [edge], color, LINE)
                run = []
        if len(run) >= 2:
            d.line(run, color, LINE)


def dashed_side(d, a, b, color, period):
    """The straight line a-b in dashes that stay at their distance from a while b moves."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    length = float(np.hypot(*(b - a)))
    k = 0
    while length > 0 and (k + 0.2) * period < length:
        u = (b - a) / length
        d.line([a + u * (k + (1 - 0.6) / 2) * period, a + u * min((k + (1 + 0.6) / 2) * period, length)], color, LINE)
        k += 1


# ---- the left column: drawings with the circle, the cylinder and the plane on them
class Column:
    """The EDU drawing is 330 px wide. Heights on it: 18 um above the collagen is the middle of its top face, 8.5 um the top of its basal cells, 0 their
    bottom. The circle is drawn in the perspective of the top face and the plane along the rows of basal cells."""
    HEIGHTS = ((18.0, 70.0), (8.5, 165.0), (0.0, 265.0))                 # um above the collagen, px down the drawing
    PLANE_AT, PLANE = 167.2, 1.6 * np.array([[126.4, -6.2], [-16.1, 69.1], [-126.4, 6.1], [16.1, -69.1]])        # its corners: right, front, left, back
    FACE = np.array([515.0, 219.0]), np.array([378.0, 61.0]), np.array([99.3, -216.5])     # of the top face in px of the original: center, two axes
    FACE_AT, SCALE = np.array([514.0, 198.0]), 0.537                    # where Fig. 3 G's EDU lies under the EDU drawing, and their size ratio
    CORNERS = np.array([[702.0, 323.0], [903.0, 352.0], [960.0, 472.0], [813.0, 555.0], [608.0, 526.0], [553.0, 408.0]])      # of this EDU's top face
    DASHES = 18

    def __init__(self):
        self.edu = Image.open(DRAWINGS / "edu.png").convert("RGBA")
        w, h = self.edu.size
        self.k = DRAWING_W / w
        self.h = round(h * DRAWING_W / w)
        self.x, self.y = (COLUMN_W - DRAWING_W) // 2, (H - self.h) // 2 - 30
        self.lowest = self.y + self.h + 72 + NAME.getbbox("EDU")[1] - 6 - self.PLANE[1][1]
        self.still = layer((COLUMN_W, H))
        self.still.alpha_composite(self.edu.resize((DRAWING_W, self.h), Image.LANCZOS), (self.x, self.y))
        self.name(Draw(self.still), 255)
        self.epidermis = np.asarray(Image.open(DRAWINGS / "epidermis.png").convert("RGBA")).astype(np.float32)
        middle = self.CORNERS.mean(0)
        self.target = middle - self.FACE_AT * self.SCALE                 # the EDU drawing's top left on the epidermis
        self.target_size = np.array([w, h]) * self.SCALE
        self.zooms, self.outlines = {}, {}

    def name(self, d, alpha):
        for i, s in enumerate(("Epidermal differentiation unit", "(EDU)")):
            d.text(((COLUMN_W - NAME.getlength(s)) / 2, self.y + self.h + 72 + i * round(NAME.size * 1.25)), s, font=NAME, fill=WHITE + (int(alpha),))

    def place(self, u):
        """Scale and position of the epidermis at zoom u."""
        h, w = self.epidermis.shape[:2]
        k0, k1 = (COLUMN_W - 20) / w, DRAWING_W / (self.edu.width * self.SCALE)
        k = np.exp(np.log(k0) + (np.log(k1) - np.log(k0)) * u)
        t = (1 / k0 - 1 / k) / (1 / k0 - 1 / k1)                        # the target moves on the screen as in the image
        middle = (self.target + (self.target + self.target_size)) / 2
        a = np.array([10.0, (H - h * k0) / 2 - 30])
        start, end = a + middle * k0, np.array([self.x, self.y]) + np.array(self.edu.size) * DRAWING_W / self.edu.width / 2
        return k, start + (end - start) * t - middle * k, a[1] + h * k0

    def box(self, u):
        """The target box at zoom u."""
        k, o, _ = self.place(u)
        return np.r_[self.target * k + o, (self.target + self.target_size) * k + o]

    def zoom(self, u, epidermis, edu):
        """The epidermis zooming into the EDU (u 0 -> 1). epidermis, edu: the opacity of the two names."""
        if u >= 1 and edu >= 1:
            return self.still
        return remember(self.zooms, (round(u, 4), round(epidermis, 3), round(edu, 3)), lambda: self._zoom(u, epidermis, edu))

    def _zoom(self, u, epidermis, edu):
        k, o, bottom = self.place(u)
        lay, x = layer((COLUMN_W, H)), ramp(u, 0.5, 1.0)

        def onto(im, k, o):
            return im.transform(lay.size, Image.AFFINE, (1 / k, 0, -o[0] / k, 0, 1 / k, -o[1] / k), resample=Image.BICUBIC)
        if x < 1:
            a = self.epidermis.copy()
            a[..., 3] *= (1 - x)
            lay.alpha_composite(onto(Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)), k, o))
        if x > 0:
            a = np.asarray(onto(self.edu, k * self.SCALE, o + self.target * k)).copy()
            a[..., 3] = (a[..., 3] * x).astype(np.uint8)
            lay.alpha_composite(Image.fromarray(a))
        d = Draw(lay)
        if epidermis > 0:
            d.text(((COLUMN_W - NAME.getlength("Epidermis")) / 2, bottom + 14), "Epidermis", font=NAME, fill=WHITE + (int(255 * epidermis),))
        if edu > 0:
            self.name(d, 255 * edu)
        return lay

    def y_of(self, z):
        (z2, y2), (z1, y1), (z0, y0) = self.HEIGHTS
        z = max(z, LAST)
        y = y0 + (z0 - z) * (y0 - y1) / (z1 - z0) if z <= z1 else y1 + (z1 - z) * (y1 - y2) / (z2 - z1)
        return min(self.y + y, self.lowest)

    def outline(self, bottom, top, cylinder, planes=None, alpha=1.0, circle=1.0):
        """The circle at height `top`, the cylinder down to `bottom` (its opacity), and a box around the shown planes (its opacity)."""
        key = (round(bottom, 2), round(top, 2), round(cylinder, 2), planes and (*(round(z, 2) for z in planes), round(alpha, 3)), round(circle, 2))
        return remember(self.outlines, key, lambda: self._outline(bottom, top, cylinder, planes, alpha, circle))

    def _outline(self, bottom, top, cylinder, planes, alpha, circle):
        lay = layer((COLUMN_W, H))
        if planes is not None and alpha > 0:
            self.slab(Draw(lay), self.y_of(planes[1]), self.y_of(planes[0]), alpha)
        center, u, v = self.FACE
        cx, u, v = self.x + self.k * center[0], 0.84 * self.k * u, 0.84 * self.k * v
        y1, y0 = self.y_of(bottom), self.y_of(top)

        def ring(y):
            return lambda t: np.array([cx, y]) + np.cos(t)[:, None] * u + np.sin(t)[:, None] * v
        t = np.arctan2(v[0], u[0])
        e = np.cos(t) * u + np.sin(t) * v
        sides = [((cx + s * e[0], y0 + s * e[1]), (cx + s * e[0], y1 + s * e[1])) for s in (-1, 1)]
        depth = ramp(y1 - y0, 0.0, 8.0) if cylinder > 0 else 0.0          # the bottom ring grows out of the top one
        clear = [(a, b, 7.0 * depth) for a, b in sides] if depth > 0 else ()
        low, high = layer(lay.size), layer(lay.size)
        if depth > 0:
            d, color = Draw(low), WHITE + (int(255 * cylinder * depth),)
            dashed_ring(d, ring(y1), color, self.DASHES, clear)
            p = np.array([cx, y0]) + np.cos(np.linspace(0, 2 * np.pi, 361))[:, None] * u + np.sin(np.linspace(0, 2 * np.pi, 361))[:, None] * v
            full, dash = self.y_of(0.0) - self.y_of(18.0), float(np.hypot(*np.diff(p, axis=0).T).sum()) / self.DASHES
            for a, b in sides:
                dashed_side(d, a, b, color, full / max(1, round(full / dash)))
        if circle > 0:
            dashed_ring(Draw(high), ring(y0), WHITE + (int(255 * circle),), self.DASHES, clear)
        lay.alpha_composite(low)
        lay.alpha_composite(high)
        return lay

    def slab(self, d, y0, y1, alpha):
        """The box of planes from y0 (top) down to y1, or one plane."""
        x = self.x + self.PLANE_AT
        t, b = [[tuple(np.array([x, y]) + o) for o in self.PLANE] for y in (y0, y1)]

        def white(a):
            return WHITE + (int(a * alpha),)
        if y1 - y0 > 0.5:
            d.polygon([t[3], t[0], b[0], b[1], b[2], t[2]], white(40))
            d.line([t[3], b[3]], white(90), LINE)
            d.line([b[2], b[3], b[0]], white(90), LINE)
            for i in (0, 1, 2):
                d.line([t[i], b[i]], white(255), LINE)
            d.line([b[0], b[1], b[2]], white(255), LINE)
        d.polygon(t, white(55))
        d.line(t + [t[0]], white(255), LINE)


# ---- the 3D view: rays marched through the volume
class Grid:
    """Values on the voxel grid (channel, z, y, x) with their place in the world."""

    def __init__(self, values, meta, device):
        self.v = torch.from_numpy(values[None].astype(np.float32)).to(device)
        n, (cx, cy) = meta["win_n_px"], np.array(meta["center_crop_px"]) - np.array(meta["win_origin_crop_px"])
        self.x, self.y = [(-(c + 0.5) * UM, (n - c - 0.5) * UM) for c in (cx, cy)]
        self.k, self.collagen = (-0.5, values.shape[1] - 0.5), meta["collagen_plane"]

    def at(self, p):
        """The values at world points p (..., 3)."""
        g = [2 * (q - lo) / (hi - lo) - 1 for q, (lo, hi) in ((p[..., 0], self.x), (p[..., 1], self.y), (self.collagen - p[..., 2] / DZ, self.k))]
        return F.grid_sample(self.v, torch.stack(g, -1)[None], mode="bilinear", padding_mode="zeros", align_corners=False)[0]


def march(tilt, turn, um_px, step, sample, device, color=()):
    """Along every ray that meets BOX: sample(points, inside) -> (opacity, color) of 24 steps at a time from front to back. -> image (SQ, VIEW_W, 3)."""
    size = (SQ, VIEW_W)
    r, u, d = (torch.tensor(v, dtype=torch.float32, device=device) for v in camera(tilt, turn))
    p = project([[x, y, z] for x in BOX[:2] for y in BOX[2:4] for z in BOX[4:]], tilt, turn, size, um_px, AIM)
    x0, x1 = max(0, int(np.floor(p[:, 0].min())) - 2), min(size[1], int(np.ceil(p[:, 0].max())) + 3)
    y0, y1 = max(0, int(np.floor(p[:, 1].min())) - 2), min(size[0], int(np.ceil(p[:, 1].max())) + 3)
    ys = (torch.arange(y0, y1, device=device, dtype=torch.float32) - (size[0] - 1) / 2) * um_px
    xs = (torch.arange(x0, x1, device=device, dtype=torch.float32) - (size[1] - 1) / 2) * um_px
    start = torch.tensor(AIM, dtype=torch.float32, device=device) + xs[None, :, None] * r - ys[:, None, None] * u
    reach = 0.5 * float(np.sqrt((BOX[1] - BOX[0]) ** 2 + (BOX[3] - BOX[2]) ** 2 + (BOX[5] - BOX[4]) ** 2)) + 1.0
    low, high = torch.tensor(BOX[0::2], device=device), torch.tensor(BOX[1::2], device=device)
    steps = torch.arange(-reach, reach, step, device=device)
    light, through = torch.zeros(y1 - y0, x1 - x0, 3, device=device), torch.ones(y1 - y0, x1 - x0, device=device)
    for i in range(0, len(steps), 24):
        q = start[None] + steps[i:i + 24][:, None, None, None] * d
        opacity, color = sample(q, ((q >= low) & (q <= high)).all(-1))
        for a, c in zip(opacity, color):
            light += (through * a)[..., None] * c
            through = through * (1 - a)
        if float(through.max()) < 1e-3:
            break
    out = np.zeros((*size, 3), np.float32)
    out[y0:y1, x0:x1] = light.cpu().numpy()
    return out


class Scene:
    """Fluorescence and nuclear masks in 3D."""

    def __init__(self, inp, meta, device):
        lo, hi = VOLUME
        h2b = np.load(inp / "vol_0h.npy", mmap_mode="r")[:, 2].astype(np.float32)
        self.device = device
        self.h2b = Grid(np.clip((h2b - lo) / (hi - lo), 0, 1)[None], meta, device)
        masks = np.load(inp / "masks_0h.npz")
        self.region, self.outside = [Grid(self.surfaces(masks[f"{q}_suprabasal"], masks[f"{q}_basal"]), meta, device) for q in ("region", "outside")]

    @staticmethod
    def surfaces(suprabasal, basal):
        """The masks smoothed by 0.25 um and the gradient of their sum (x, y, z up)."""
        d = [ndi.gaussian_filter(m.astype(np.float32), (0.25 / DZ, 0.25 / UM, 0.25 / UM)) for m in (suprabasal, basal)]
        gz, gy, gx = np.gradient(d[0] + d[1])
        return np.stack([*d, gx / UM, gy / UM, -gz / DZ])

    def fluorescence(self, tilt, turn, um_px):
        magenta = torch.tensor(mc.MAGENTA, device=self.device).float() > 0

        def sample(p, inside):
            s = self.h2b.at(p)[0] * inside
            o = s * 0.6                                                 # absorption per um
            c = o * 1.2 * (0.25 + (1 - 0.25) * s) / o.clamp_min(1e-6)     # dim parts of a nucleus shine less
            return 1 - torch.exp(-o * 0.2), c[..., None] * magenta
        return march(tilt, turn, um_px, 0.2, sample, self.device)

    def nuclei(self, tilt, turn, um_px, cyan_above, opacity, gray):
        """The masks as lit surfaces: inside the circle opaque, suprabasal ones cyan above the height cyan_above, outside it `gray` with `opacity`."""
        r, u, d = camera(tilt, turn)
        towards = np.asarray((-0.45, 0.35, 1.0), float)                  # the light as the camera sees it: right, up, to the viewer
        towards = towards / np.linalg.norm(towards)
        light = torch.tensor(towards[0] * r + towards[1] * u - towards[2] * d, dtype=torch.float32, device=self.device)
        cyan, plain, faint = (torch.tensor(c, dtype=torch.float32, device=self.device) for c in (SUPRABASAL, NUCLEUS, gray))

        def surface(grid, p, inside):
            s = grid.at(p)
            solid = torch.clamp(((s[0] + s[1]) * inside - (0.5 - 0.15)) / 0.3, 0, 1)
            n = -s[2:5].permute(1, 2, 3, 0)
            n = n / n.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            return s, solid, 0.35 + 0.75 * torch.clamp((n * light).sum(-1), 0, 1)

        def sample(p, inside):
            s, solid, lit = surface(self.region, p, inside)
            above = torch.clamp((cyan_above - p[..., 2]) / -1.0 + 0.5, 0, 1)[..., None]
            c = (s[0][..., None] * (above * cyan + (1 - above) * plain) + s[1][..., None] * plain) / (s[0] + s[1]).clamp_min(1e-6)[..., None]
            c = c * lit[..., None]
            _, solid_2, lit_2 = surface(self.outside, p, inside)
            a, b = MASK_OPACITY * solid, opacity * solid_2
            c = (a[..., None] * c + b[..., None] * (faint * lit_2[..., None])) / (a + b).clamp_min(1e-9)[..., None]
            return 1 - torch.exp(-(a + b) * 0.12), c
        return np.clip(march(tilt, turn, um_px, 0.12, sample, self.device), 0, 1)


# ---- the movie
class Movie:
    def __init__(self, inp, device=None):
        inp = Path(inp)
        self.meta = m = json.loads((inp / "cut.json").read_text())
        self.planes = np.load(inp / "vol_0h.npy", mmap_mode="r")         # z, channel (SHG, MCP-GFP, K14-H2BmCh), y, x
        window = (389, 376)                                               # Fig. 3 G's window in the registered image (left and top in px)
        self.window = tuple(a - b for a, b in zip(window, m["win_origin_crop_px"]))
        self.window_field = (window[0] + m["wedge_free_offset_rc"][1], window[1] + m["wedge_free_offset_rc"][0])
        self.middle = np.array(m["center_crop_px"]) - np.array(window)     # the circle's in px of the window
        _, green, h2b = np.load(inp / "field0h_mip_epi.npy")
        magenta, green = self.show(h2b, PROJECTION["h2b"]), self.show(green, PROJECTION["reporter"])
        self.field = np.dstack([magenta, green, magenta])
        self.scene, self.column = Scene(inp, m, device or ("cuda" if torch.cuda.is_available() else "cpu")), Column()
        share = np.linspace(0, 1, 26)
        bright = np.minimum.accumulate([self.projection(n, 1.0).mean() for n in share])
        # the projection narrows half evenly in planes and half evenly in brightness
        self.narrowing = 0.5 * share + 0.5 * (bright[0] - bright) / max(bright[0] - bright[-1], 1e-6), share
        self.frames = int(round(LENGTH * FPS))

    # ---- images of the window, (SQ, SQ, 3)
    @staticmethod
    def show(a, black_white):
        return np.clip((a.astype(np.float32) - black_white[0]) / (black_white[1] - black_white[0]), 0, 1)

    def field_view(self, u, green):
        """The field's projection from the whole field (u 0) to the window (u 1). -> image, um per px, the window's box"""
        n, (wx, wy) = self.field.shape[0], self.window_field
        s0, s1 = n / SQ, WINDOW / SQ
        s = np.exp(np.log(s0) + (np.log(s1) - np.log(s0)) * u)
        c0, c1 = np.array([n / 2, n / 2]), np.array([wx + WINDOW / 2, wy + WINDOW / 2])
        c = c0 + (c1 - c0) * ((s0 - s) / (s0 - s1))
        x, y = c[0] - s * SQ / 2, c[1] - s * SQ / 2
        im = np.clip(cv2.warpAffine(self.field, np.array([[s, 0, x], [0, s, y]], np.float32), (SQ, SQ),
                                    flags=cv2.INTER_LANCZOS4 | cv2.WARP_INVERSE_MAP, borderValue=(0, 0, 0)), 0, 1)
        im[..., 1] *= green
        return im, s * UM, ((wx - x) / s, (wy - y) / s, (wx - x) / s + WINDOW / s, (wy - y) / s + WINDOW / s)

    def slab(self, low, high):
        """The maximum projection of the recorded planes between two heights (um). A plane partly inside counts by its share. A single height lies between two planes."""
        a, (x, y), n = self.planes, self.window, len(self.planes)

        def recorded(k):
            return np.asarray(a[k, :, y:y + WINDOW, x:x + WINDOW]).astype(np.float32)

        def index(z):
            return min(max(self.meta["collagen_plane"] - z / DZ, 0.0), n - 1.0)

        def between(k):
            k0 = int(np.floor(k + 1e-9))
            f = k - k0
            return recorded(k0) if f < 1e-6 or k0 + 1 >= n else (1 - f) * recorded(k0) + f * recorded(k0 + 1)
        top, bottom = index(high), index(low)
        if bottom - top < 1e-6:
            return between(top)
        i, j = int(np.ceil(top - 1e-9)), int(np.floor(bottom + 1e-9))
        if j < i:
            return np.maximum(between(top), between(bottom))
        p = np.asarray(a[i:j + 1, :, y:y + WINDOW, x:x + WINDOW]).max(axis=0).astype(np.float32)
        for k, share in ((i - 1, i - top), (j + 1, bottom - j)):
            if share > 1e-6 and 0 <= k < n:
                p = np.maximum(p, share * recorded(k))
        return p

    def enlarge(self, im, zoom=1.0, at=(WINDOW / 2, WINDOW / 2)):
        s = SQ / WINDOW * zoom
        m = np.array([[1 / s, 0, (0.5 - SQ / 2) / s + at[0] - 0.5], [0, 1 / s, (0.5 - SQ / 2) / s + at[1] - 0.5]], np.float32)
        return np.clip(cv2.warpAffine(im, m, (SQ, SQ), flags=cv2.INTER_LANCZOS4 | cv2.WARP_INVERSE_MAP, borderValue=(0, 0, 0)), 0, 1)

    def plane(self, z, zoom, at):
        shg, green, h2b = self.slab(z, z)
        m, g, s = self.show(h2b, PLANE["h2b"]), self.show(green, PLANE["reporter"]), self.show(shg, PLANE["shg"])
        return self.enlarge(np.dstack([m, g, np.clip(m + s, 0, 1)]), zoom, at)

    @staticmethod
    def narrowed(share):
        return tuple(z + (FIRST - z) * share for z in ALL_PLANES)

    def projection(self, share, green):
        """The projection narrowed by `share` towards the first plane of the pass with its display range on the way to the pass's."""
        shg, g, m = self.slab(*self.narrowed(share))
        back = 1 - share
        m, g = (self.show(a, np.array(PLANE[c]) + (np.array(PROJECTION[c]) - np.array(PLANE[c])) * back) for a, c in ((m, "h2b"), (g, "reporter")))
        return self.enlarge(np.dstack([m, g * green, np.clip(m + self.show(shg, PLANE["shg"]) * share * (1 - back), 0, 1)]))

    # ---- words and marks
    @staticmethod
    def scale_bar(d, um, um_px, alpha=1.0):
        x, y = IMAGE + SQ - INSET
        d.rectangle((x - um / um_px, y - LINE, x - 1, y - 1), fill=WHITE + (int(255 * alpha),))

    @staticmethod
    def words(d, runs):
        """One centered line from [(text, color, opacity)]."""
        x, cap = KEY_X - sum(KEY.getlength(t) for t, _, _ in runs) / 2, KEY.getbbox("K")
        for t, color, a in runs:
            d.text((x, KEY_Y - (cap[1] + cap[3]) / 2), t, font=KEY, fill=color + (int(255 * a),))
            x += KEY.getlength(t)

    def nuclei_key(self, d, a):
        """K14-H2BmCh alone: its place opens first, then the name comes."""
        if a <= 0.001:
            return
        (text, color), cap = CHANNELS[1][1][0], KEY.getbbox("K")
        if ease(2 * a - 1) > 0:
            d.text((KEY_X - KEY.getlength(text) * ease(2 * a) / 2, KEY_Y - (cap[1] + cap[3]) / 2), text, font=KEY, fill=color + (int(255 * ease(2 * a - 1)),))

    @staticmethod
    def channel_key(d, **opacity):
        """All three channels at their places."""
        runs, before = [], None
        for name, parts in CHANNELS:
            a = float(np.clip(opacity.get(name, 0.0), 0, 1))
            runs += [("; ", WHITE, False, min(a, before))] if before is not None else []
            runs += [(p[0], p[1], len(p) > 2, a) for p in parts]
            before = a
        x, cap = KEY_X - sum((KEY_SUP if s else KEY).getlength(t) for t, _, s, _ in runs) / 2, KEY.getbbox("K")
        for t, color, s, a in runs:
            if a > 0:
                d.text((x, KEY_Y - (cap[1] + cap[3]) / 2 - (mc.TEXT["sup_raise"] * mc.TEXT["key_px"] if s else 0)), t, font=KEY_SUP if s else KEY,
                       fill=color + (int(255 * a),))
            x += (KEY_SUP if s else KEY).getlength(t)

    @staticmethod
    def key_corner():
        return IMAGE + np.array([INSET + 3.0, SQ - INSET - 3.0])

    def flat_key(self, im):
        axis_key(im, self.key_corner(), [(np.array([1.0, 0.0]), "x", 1.0), (np.array([0.0, -1.0]), "y", 1.0)])

    def marks(self, circle, edu=0.0, region=0.0, arrow=None, line=1.0, zoom=1.0, at=(WINDOW / 2, WINDOW / 2)):
        """On the image: the circle with its name, and the arrow, `arrow` seconds after its start. The arrow's name comes, the arrow shoots from it
        a little too far towards the spot and settles."""
        s, at = SQ / WINDOW * zoom, np.asarray(at, float)
        low, high = layer((SQ, SQ)), layer((SQ, SQ))
        if circle > 0:
            c, r, d = (np.asarray(self.middle, float) - at) * s + SQ / 2, RADIUS / UM * s, Draw(low)
            dashed_ring(d, lambda t: np.c_[c[0] + r * np.cos(t), c[1] + r * np.sin(t)], WHITE + (int(255 * circle),), clear_of=self.kept_free())
            for text, a, f in (("EDU", edu, NAME), ("Ablated region", region, LABEL)):
                if int(255 * a * circle) > 0:
                    d.text((c[0] - f.getlength(text) / 2, c[1] + r + 10), text, font=f, fill=WHITE + (int(255 * a * circle),))
        if arrow is not None:
            d, (tx, ty) = Draw(high), ARROW_TEXT_AT
            spot, start = (np.asarray(SPOT, float) - at) * s + SQ / 2, np.array([tx + 40, ty + LABEL.size + 14])
            back = (start - spot) / np.linalg.norm(start - spot)
            d.text((tx, ty), ARROW_TEXT, font=LABEL, fill=WHITE + (int(255 * ease(arrow / 0.3)),))
            if arrow > 0.15 and line > 0:
                rest = spot + 40 * back
                if arrow < 0.55:
                    p = start + (rest - 9.0 * back - start) * (1 - (1 - (arrow - 0.15) / (0.55 - 0.15)) ** 3)
                else:
                    p = rest - 9.0 * back * (1 - ease((arrow - 0.55) / (0.9 - 0.55)))
                head, color, side = ease((arrow - 0.15) / 0.12), WHITE + (int(255 * line),), np.array([-back[1], back[0]])
                if np.linalg.norm(p - start) > 1:
                    d.line([start, p], color, LINE)
                d.polygon([p - 22 * head * back, p + 10 * head * side, p - 10 * head * side], color)
        out = layer((SQ, SQ))
        out.alpha_composite(low)
        out.alpha_composite(high)
        return out

    @staticmethod
    def kept_free():
        """Where the zoomed circle's dashes break: 8 px around the arrow's name, the x/y key and the scale bar."""
        (tx, ty), b = ARROW_TEXT_AT, LABEL.getbbox(ARROW_TEXT)
        half = ((ty + b[3]) - (ty + b[1])) / 2
        o, reach, e = np.array([INSET + 3.0, SQ - INSET - 3.0]), 33 - 3.0 + 3 + 14, SQ - INSET
        return [(np.array([tx + b[0] + half, ty + b[1] + half]), np.array([tx + b[2] - half, ty + b[1] + half]), half + 8.0),
                (o, o + [reach, 0], 14 + 8.0), (o, o + [0, -reach], 14 + 8.0), (np.array([e - 300.0, e - 2.0]), np.array([e, e - 2.0]), 2.0 + 8.0)]

    def cylinder(self, ov, tilt, turn, um_px, depth, name):
        """The circle and, `depth` um below it, the cylinder's other end. The dashes stay where they are on the screen while the tissue turns."""
        def on_screen(p):
            return project(p, tilt, turn, (SQ, VIEW_W), um_px, AIM)[:, :2] + [VIEW_X, IMAGE[1]]

        def ring(z):
            return lambda t: on_screen(np.c_[RADIUS * np.cos(t + np.radians(turn)), RADIUS * np.sin(t + np.radians(turn)), np.full_like(t, z)])
        t, end = np.linspace(0, 2 * np.pi, 181), TOP - max(depth, 0.0)
        top, bottom, axis = ring(TOP)(t), ring(end)(t), on_screen([[0, 0, TOP], [0, 0, end]])
        shown = ramp(float(np.hypot(*(axis[1] - axis[0]))), 0.0, 8.0) if depth > 0 else 0.0
        r, _, _ = camera(tilt, turn)
        sides = [on_screen([[s * RADIUS * r[0], s * RADIUS * r[1], TOP], [s * RADIUS * r[0], s * RADIUS * r[1], end]]) for s in (-1, 1)]
        clear = [(a, b, 7.0 * shown) for a, b in sides] if shown > 0 else ()
        body, low, high = (layer() for _ in range(3))
        if shown > 0:
            d, faint = Draw(body), WHITE + (int(0.14 * 255 * shown),)
            for p in (bottom, top, [sides[0][0], sides[0][1], sides[1][1], sides[1][0]]):
                d.polygon(p, faint)
            d, color = Draw(low), WHITE + (int(255 * shown),)
            dashed_ring(d, ring(end), color, clear_of=clear)
            for a, b in sides:
                dashed_side(d, a, b, color, np.hypot(*(b - a)) * ((TOP - BOTTOM) / 5) / (TOP - end))
        dashed_ring(Draw(high), ring(TOP), WHITE + (255,), clear_of=clear)
        for lay in (body, low, high):
            ov.alpha_composite(lay)
        if name > 0:
            y = max(top[:, 1].max(), bottom[:, 1].max())
            Draw(ov).text((top[:, 0].mean() - NAME.getlength("EDU") / 2, y + 10), "EDU", font=NAME, fill=WHITE + (int(255 * name),))

    @staticmethod
    def picture(im, x=IMAGE[0]):
        out = Image.new("RGBA", (W, H), (0, 0, 0, 255))
        out.paste(Image.fromarray((np.clip(im, 0, 1) * 255).astype(np.uint8)), (int(x), int(IMAGE[1])))
        return out

    # ---- the four parts (t = s since their start)
    def opening(self, t):
        u = ramp(t, 1.6, 4.0)
        view, um_px, box = self.field_view(u, 0.0)
        im, ov, circle = self.picture(view), layer(), ramp(t, 3.8, 4.4)
        d = Draw(ov)
        for um, a in ((50, 1 - ramp(t, 1.6, 2.8)), (10, ramp(t, 2.8, 4.0))):
            if a > 0:
                self.scale_bar(d, um, um_px, a)
        self.nuclei_key(d, 1.0)
        self.flat_key(ov)
        ov.alpha_composite(self.marks(circle), tuple(IMAGE))
        im.alpha_composite(ov)
        im.alpha_composite(self.column.zoom(u, 1 - ramp(t, 1.6, 2.0), ramp(t, 3.6, 4.2)), (COLUMN_X, 0))
        if circle > 0:
            im.alpha_composite(self.column.outline(18.0, 18.0, 0.0, circle=circle), (COLUMN_X, 0))
        im = im.convert("RGB").convert("RGBA")
        drawn, a = ramp(t, 0.4, 1.2) if t > 0.4 else 0.0, 1 - ramp(t, 3.6, 4.2)
        if drawn > 0 and a > 0:                                         # the box around the target draws itself on both sides
            lay = layer()
            for b in (np.array(box) + np.r_[IMAGE, IMAGE], self.column.box(u) + [COLUMN_X, 0, COLUMN_X, 0]):
                self.trace(Draw(lay), b, drawn, WHITE + (int(255 * a),))
            im.alpha_composite(lay)
        return im

    @staticmethod
    def trace(d, box, share, color):
        """A share of a box's outline clockwise from its top left corner."""
        x0, y0, x1, y1 = (float(v) for v in box)
        x1, y1 = x1 + 1, y1 + 1
        w, h = x1 - x0, y1 - y0
        s = share * 2 * (w + h)
        for a, b, c, e in ((x0, y0, x0 + min(s, w), y0 + LINE), (x1 - LINE, y0, x1, y0 + np.clip(s - w, 0, h)),
                           (x1 - np.clip(s - w - h, 0, w), y1 - LINE, x1, y1), (x0, y1 - np.clip(s - 2 * w - h, 0, h), x0 + LINE, y1)):
            if c - a > 0.05 and e - b > 0.05:
                d.polygon([(a - 0.5, b - 0.5), (c - 0.5, b - 0.5), (c - 0.5, e - 0.5), (a - 0.5, e - 0.5)], color)

    def volume(self, t):
        down, back = ramp(t, 0.0, 2.0), ramp(t, 12.4, 14.4)
        tilt = TILT * down + (90.0 - TILT) * ramp(t, 4.8, 6.4) - 90.0 * back
        turn = TURN * down + (360.0 - TURN) * ramp(t, 5.6, 13.6)
        um_px = UM_TOP + (UM_NEAR - UM_TOP) * down + (UM_TOP - UM_NEAR) * back
        grown, green = ramp(t, 2.8, 5.2), ramp(t, GREEN_ON, GREEN_ON + 1.0)
        masks = ramp(t, 1.0, 3.0) * (1 - ramp(t, 13.8, 15.2))
        flat = (1 - ramp(t, 0.0, 0.6)) + ramp(t, GREEN_ON, VOLUME_S)     # the projection before and after
        view = np.zeros((SQ, VIEW_W, 3), np.float32)
        if masks < 1:
            view += (1 - masks) * self.scene.fluorescence(tilt, turn, um_px)
        if masks > 0:
            a, b = np.array(NUCLEUS), np.array(OUTSIDE)
            view += masks * self.scene.nuclei(tilt, turn, um_px, TOP - (TOP - BOTTOM) * grown if t < 5.2 else -99.0,
                                              float(np.exp(np.log(MASK_OPACITY) + (np.log(OUTSIDE_OPACITY) - np.log(MASK_OPACITY)) * grown)),
                                              tuple(a + (b - a) * grown))
        square = slice(IMAGE[0] - VIEW_X, IMAGE[0] - VIEW_X + SQ)
        beside = ease(min(1.0, max(0.0, tilt / 40.0)))                   # beside the square nothing shows in the top view
        if beside < 1:
            m = np.full((SQ, VIEW_W), beside, np.float32)
            m[:, square] = 1
            view *= m[..., None]
        x = np.arange(VIEW_W, dtype=np.float32)
        view *= np.clip(np.minimum(x + 1, VIEW_W - x) / 100.0, 0, 1)[None, :, None]
        if flat > 0:
            p = np.zeros_like(view)
            p[:, square] = self.field_view(1.0, green)[0]
            view = p * flat + view * (1 - flat)
        im, ov = self.picture(view, VIEW_X), layer()
        self.cylinder(ov, tilt, turn, um_px, (TOP - BOTTOM) * grown, ramp(t, 4.5, 5.1))
        axis_key(ov, self.key_corner(), axes_seen(tilt, turn))
        d = Draw(ov)
        self.scale_bar(d, 10, um_px)
        fixed = t > 10.0                                                # the key of the next part with its names at their places
        if flat > 0:
            self.channel_key(d, reporter=green, h2b=1.0) if fixed else self.nuclei_key(d, 1.0)
        else:
            layers = ramp(t, 2.8, 4.0)
            if masks < 1:
                a = 1 - ease(2 * masks)
                self.channel_key(d, h2b=a) if fixed else self.nuclei_key(d, a)
            for runs, a in ((MASK_KEY, ease(2 * masks - 1) * (1 - ease(2 * layers))), (LAYER_KEY, ease(2 * layers - 1) * ease(2 * masks - 1))):
                if a > 0:
                    self.words(d, [(s, c, a) for s, c in runs])
        im.alpha_composite(ov)
        im.alpha_composite(self.column.still, (COLUMN_X, 0))
        box = ramp(t - GREEN_ON, 0.0, GREEN_LEAD)
        im = im.convert("RGB").convert("RGBA")
        im.alpha_composite(self.column.outline(18.0 - 18.0 * grown, 18.0, 1.0 if grown > 0 else 0.0, ALL_PLANES if box > 0 else None, box), (COLUMN_X, 0))
        return im

    def flat(self, view, marks, um_px, key, left):
        """A frame of the last two parts."""
        im, ov = self.picture(view), layer()
        d = Draw(ov)
        self.scale_bar(d, 10, um_px)
        self.channel_key(d, **key)
        self.flat_key(ov)
        ov.alpha_composite(marks, tuple(IMAGE))
        im.alpha_composite(ov)
        im.alpha_composite(self.column.still, (COLUMN_X, 0))
        im.alpha_composite(left, (COLUMN_X, 0))
        return im

    def switch(self, t):
        t = t + GREEN_LEAD
        green, whole = ramp(t, 0.0, 1.0), 1 - ramp(t, NARROW, NARROW + 0.3)
        n = float(np.interp(ramp(t, NARROW, NARROW + NARROW_S), *self.narrowing))
        view = self.field_view(1.0, green)[0]
        if whole < 1:
            narrow = self.projection(n, green)
            view = view * whole + narrow * (1 - whole) if whole > 0 else narrow
        planes, renamed = self.narrowed(n), ramp(t, 0.6, 1.1)
        return self.flat(view, self.marks(1.0, edu=1 - renamed, region=renamed), UM_TOP, dict(reporter=green, h2b=1.0),
                         self.column.outline(planes[0], min(planes[1], 18.0), 1.0, planes))

    @staticmethod
    def descent(t):
        """From STOP to LAST: a soft start, an even speed and a soft end."""
        t, start, end = min(max(t, 0.0), DOWN_2), 0.6, 0.9
        v = 1.0 / (DOWN_2 - start / 2 - end / 2)
        if t < start:
            f = 0.5 * v / start * t * t
        elif t < DOWN_2 - end:
            f = 0.5 * v * start + v * (t - start)
        else:
            f = 1 - 0.5 * v / end * (DOWN_2 - t) ** 2
        return STOP + (LAST - STOP) * f

    def reaches(self, z):
        """When the descent reaches a height (found by halving)."""
        a, b = 0.0, DOWN_2
        for _ in range(40):
            m = (a + b) / 2
            a, b = (m, b) if self.descent(m) > z else (a, m)
        return (a + b) / 2

    def passing(self, t):
        zoomed, name, line, shg = 0.0, 1.0, 1.0, 0.0
        if t < DOWN_1:
            z = FIRST + (STOP - FIRST) * ease(t / DOWN_1)
        elif t < DOWN_1 + ARROW_S + ZOOM_S:
            z, s = STOP, t - DOWN_1 - ARROW_S
            if s >= 0:
                zoomed, name = ramp(s, 0.2, 1.0) * (1 - ramp(s, 1.6, 2.4)), 1 - ramp(s, 0.0, 0.4) + ramp(s, 2.2, 2.6)
        else:
            s = t - DOWN_1 - ARROW_S - ZOOM_S
            z, spot, collagen = self.descent(min(s, DOWN_2)), self.reaches(10.5), self.reaches(2.0)
            line, shg = 1 - ramp(s, spot, spot + 0.4), ramp(s, collagen, collagen + 0.5)       # the spot has left the plane and the collagen nears
        zoom, middle = 1 + (ZOOM - 1) * zoomed, np.array((WINDOW / 2, WINDOW / 2))
        at = middle + (np.array(ZOOM_AT) - middle) * zoomed
        marks = self.marks(1.0, region=name, arrow=t - DOWN_1 if t >= DOWN_1 else None, line=line, zoom=zoom, at=at)
        return self.flat(self.plane(float(z), zoom, at), marks, WINDOW * UM / SQ / zoom, dict(reporter=1.0, h2b=1.0, shg=shg),
                         self.column.outline(z, z, 0.0, (z, z)))

    def frame(self, i):
        t = i / FPS
        if t < OPENING:
            im = self.opening(t)
        elif t < OPENING + VOLUME_S:
            im = self.volume(t - OPENING)
        elif t < OPENING + VOLUME_S + SWITCH:
            im = self.switch(t - OPENING - VOLUME_S)
        else:
            im = self.passing(t - OPENING - VOLUME_S - SWITCH)
        seen = 1 - ramp(t, LENGTH - FADE, LENGTH)
        if seen < 1:
            im = Image.blend(Image.new("RGBA", im.size, (0, 0, 0, 255)), im, seen)
        return im.convert("RGB")


if __name__ == "__main__":
    task, source, target = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    target.mkdir(parents=True, exist_ok=True)
    if task == "render":
        movie = Movie(source)
        for i in range(movie.frames):
            movie.frame(i).save(target / f"f{i:04d}.png")
    elif task == "encode":
        for name in ("Movie_4.mp4", "Movie_4.mov"):
            mc.encode(source / "f%04d.png", FPS, target / name, loops=3, crf=20)
