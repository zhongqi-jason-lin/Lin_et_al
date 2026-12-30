"""Movie S2: from the recorded z-stack to the paper's counts in the field of Fig. 1 B (K10MS2 mouse 1, 0-h visit).

    python movie2.py render <input_dir> <frames_dir>        2151 frames, 1440 x 810 (GPU, or a slow CPU)
    python movie2.py encode <frames_dir> <out_dir>          60 fps, three times -> Movie_2.mp4, Movie_2.mov
Environment: LIN_FONT_DIR (Arial.ttf, Arial Bold.ttf), LIN_FFMPEG (default: imageio-ffmpeg's FFmpeg 7.0.2).

<input_dir> holds the files prepare.py writes. Everything shown comes from the image pipeline's output. The 3D view of K14-H2BmCh is smoothed and
sharpened for display.
  z-stack       the planes of the 90 um block from the top down with a stop in each layer beside Fig. 1 A's drawing. The planes then build up
                into the volume, which tips over.
  raw image     K14-H2BmCh and the collagen (SHG) in 3D.
  segmentation  a front moves down. Above it every nucleus is its mask in its own color.
  side view     two cutting planes close in on one x-z section while the camera comes down to the side. A line wipes the section from masks to raw
                image and back. Then the planes open again.
  MCP-GFP       the masks turn into gray shells around the median-filtered MCP-GFP in the nuclei (maximum along the ray), and rings mark the
                transcription sites.
  whole field   the view widens to the part of the field without hair follicles. The counters count the cells that the paper analyzes in this field as
                the view reaches them."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageFont
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import movie_common as mc  # noqa: E402
from overlay import Draw, axes_seen, axis_key, camera, ease, project, ramp  # noqa: E402

FPS = 60
UM, DZ = 0.27, 0.5                                                      # um per pixel, per plane
# ---- the layout, px
W, H, IMAGE_H = 1440, 810, 730                                          # the channel key stands below the image
MIDDLE, KEY_Y, INSET, BAR = 403.75, 768, 25.0, 4.0                      # the views' middle lies halfway between title and channel key
STACK, STACK_SHIFT, DRAWING_GAP = 520.0, 164.0, 50.0                    # the z-stack: its side, its way right of the middle, the gap to the drawing
# ---- colors and linear display: black and white of every channel
WHITE, GRAY, RING, SITES = (255, 255, 255), (205, 205, 205), (60, 255, 60), (77, 255, 107)
SHELL = (0.50, 0.50, 0.52)
SHG, NUCLEI, NUCLEI_PLANE, MCP = (250, 1100), (2500, 10500), (1100, 7000), (1500, 15000)
# ---- 3D, um
SMOOTH = (0.6 / DZ, 0.25 / UM, 0.25 / UM)                               # of the masks in voxels
FLOOR, CEILING, MASK_CEILING = -5.2, 24.0, 26.0
SLAB, CUT_EDGE, SHG_SLAB = 0.15, 0.25, 2.5                              # half the section left between the cutting planes, their softness
RING_RADIUS = 1.7
# ---- the time table, s. The z-stack runs on `now` (0 = the first frame) and everything after it on t = now - Z_STACK
Z_STACK = 10.25
LENGTH = 25.6 + Z_STACK
STOPS = ((15.0, 1.4, 2.1, "Granular layer"), (10.5, 3.4, 4.1, "Spinous layer"), (3.5, 5.7, 6.4, "Basal stem cell layer"),
         (-5.0, 7.9, 8.6, "Collagen"))                                  # height, arrival and departure (counted from STACK_START)
STACK_START, STACK_TOP, CENTERED, TO_3D, BUILD, TIP = 0.7, 20.0, (9.0, 9.7), (9.7, 10.25), (9.95, 12.55), (10.05, 12.65)
SIDE, SECTION, WIPE = (6.1, 7.6, 11.9, 13.85), (8.2, 8.4, 11.9, 12.125), (9.1, 10.1, 10.9, 11.7)
CUT_FRONT, CUT_BACK, CUT_OPEN, CUT_FLAT = (6.325, 8.1), (6.625, 8.2), (12.16, 13.85), (7.95, 8.25, 11.975, 12.2)
RINGS, WHOLE, WIDEN = (15.3, 16.6), (17.3, 18.1), (18.1, 22.5)
TITLES = (("Z-stack, top to bottom", WHITE, 0.2 - Z_STACK, 9.55 - Z_STACK), ("Raw image", WHITE, 0.2, 2.3),
          ("3D segmented epidermal nuclei", WHITE, 3.25, 5.85), ("Side view of epidermis", WHITE, 6.6, 11.95),
          ("Median-filtered MCP-GFP in nuclei", WHITE, 12.95, 14.6), ("Pipeline identified transcription sites", SITES, 15.35, 99.0))
KEYS = ((("K14-H2BmCh", mc.MAGENTA), ("; ", WHITE), ("SHG", mc.SHG_BLUE)), (("K10MS2", GRAY), ("/+", GRAY, "sup"), ("; MCP-GFP", GRAY)))


def bold(px):
    return ImageFont.truetype(mc.FONT_B, px)


TITLE, COUNTER, KEY, KEY_SUP = (bold(px) for px in (mc.TEXT["title_px"], mc.TEXT["label_px"], mc.TEXT["key_px"], round(mc.TEXT["key_px"] * mc.TEXT["sup"])))


def even(t, a, b, soft=0.2):
    """0 -> 1 from a to b at a steady speed with a soft start and end over the first and last fifth."""
    x, v = min(max((t - a) / (b - a), 0.0), 1.0), 1.0 / (1.0 - soft)
    if x < soft:
        return 0.5 * v * x * x / soft
    if x > 1 - soft:
        return 1.0 - 0.5 * v * (1 - x) ** 2 / soft
    return 0.5 * v * soft + v * (x - soft)


def gentle(t, a, b):
    """As ramp but softer at both ends."""
    x = min(max((t - a) / (b - a), 0.0), 1.0)
    return x * x * x * (x * (6 * x - 15) + 10)


def between(a, b, u):
    return a + (b - a) * u


def between_log(a, b, u):
    return float(np.exp(between(np.log(a), np.log(b), u)))


def clear():
    return Image.new("RGBA", (W, H), (0, 0, 0, 0))


def outlined(d, at, text, font, color, alpha):
    """A word that stays readable on the tissue."""
    d.text(at, text, font=font, fill=color + (int(255 * alpha),), stroke_width=2, stroke_fill=(0, 0, 0, int(230 * alpha)))


# ---- the volumes
class Grid:
    """Named channels on the voxel grid ("color" and "normal" have three) with their place in the world: x and y from the block's middle, z up from
    the collagen (um)."""

    def __init__(self, names, values, middle, collagen):
        self.names, self.v = names, values
        nz, ny, nx = values.shape[2:]
        self.x, self.y = (((-0.5 - m) * UM, (n - 0.5 - m) * UM) for m, n in zip(middle, (nx, ny)))
        self.z, self.collagen = (-0.5, nz - 0.5), collagen

    def at(self, p):
        """{channel: its values at the world points p (..., 3)}, colors and normals with their three values last"""
        g = [2 * (q - lo) / (hi - lo) - 1 for q, (lo, hi) in ((p[..., 0], self.x), (p[..., 1], self.y), (self.collagen - p[..., 2] / DZ, self.z))]
        s = F.grid_sample(self.v, torch.stack(g, -1)[None].to(self.v.dtype), mode="bilinear", padding_mode="zeros", align_corners=False)[0].float()
        out, i = {}, 0
        for name in self.names:
            wide = name in ("color", "normal")
            out[name] = s[i:i + 3].permute(1, 2, 3, 0) if wide else s[i]
            i += 3 if wide else 1
        return out


def show(a, black_white):
    """The display range for arrays and tensors."""
    v = (a - black_white[0]) / (black_white[1] - black_white[0])
    return torch.clamp(v, 0, 1) if torch.is_tensor(v) else np.clip(v, 0, 1)


class Block:
    """The 90 um block with whole nuclei: raw image, masks in their colors, MCP-GFP in the nuclei."""

    def __init__(self, inp, geometry, cells, device):
        x0, y0, n = geometry["window_px"]
        raw = np.load(inp / "window.npy").astype(np.float32)             # z, channel (SHG, K14-H2BmCh), y, x
        cut = np.s_[:len(raw), y0:y0 + n, x0:x0 + n]
        labels, sites = (np.load(inp / f, mmap_mode="r")[cut] for f in ("masks.npy", "sites.npy"))
        labels = np.where(np.isin(labels, cells.label), labels, 0)
        self.middle, self.n, self.collagen, self.device = (n - 1) / 2, n, geometry["collagen_plane"], device
        inside = labels > 0
        # the nuclei in 3D: smoothed a little, then sharpened where they are brighter than black
        nuclei = ndi.gaussian_filter(raw[:, 1], (0.4 / DZ, 0.2 / UM, 0.2 / UM))
        nuclei = nuclei + 0.6 * np.clip((nuclei - NUCLEI[0]) / 2000.0, 0, 1) * (nuclei - ndi.gaussian_filter(nuclei, (1.5 / DZ, 0.6 / UM, 0.6 / UM)))
        color = np.zeros((int(labels.max()) + 1, 3), np.float32)
        for k, c in geometry["colors"].items():
            if int(k) < len(color):
                color[int(k)] = c
        solid = ndi.gaussian_filter(inside.astype(np.float32), SMOOTH)
        gz, gy, gx = np.gradient(solid)
        values = [show(raw[:, 0], SHG), show(nuclei, NUCLEI), show(sites.astype(np.float32), MCP) * inside, solid,
                  *(ndi.gaussian_filter(color[labels][..., i] * inside, SMOOTH) for i in range(3)), gx / UM, gy / UM, -gz / DZ]
        names = ("shg", "nuclei", "mcp", "solid", "color", "normal")
        self.grid = Grid(names, self.tensor(np.stack(values).astype(np.float32)[None]), (self.middle, self.middle), self.collagen)
        flat = np.stack([show(raw[:, 1], NUCLEI_PLANE), show(raw[:, 0], SHG)])
        self.planes = Grid(("nuclei", "shg"), self.tensor(flat[None]), (self.middle, self.middle), self.collagen)
        # the section of the side view
        section = labels[:, geometry["side_view"]["row"], :]
        shown = np.unique(section[section > 0])
        self.section = self.tensor(np.stack([ndi.gaussian_filter((section == k).astype(np.float32), (0.6, 1.0)) for k in shown])[:, None])
        self.section_colors, self.section_raw = self.tensor(color[shown]), self.tensor(flat[None][:, :, :, geometry["side_view"]["row"]])

    def tensor(self, a):
        return torch.from_numpy(a).to(self.device)

    def plane(self, tilt, turn, um_px, center, z, half):
        """One recorded plane of the block seen by the camera."""
        r, u, _ = (torch.tensor(v, dtype=torch.float32, device=self.device) for v in camera(tilt, turn))
        y = (torch.arange(IMAGE_H, device=self.device, dtype=torch.float32) - (IMAGE_H - 1) / 2) * um_px
        x = (torch.arange(W, device=self.device, dtype=torch.float32) - (W - 1) / 2) * um_px
        p = torch.tensor(center, dtype=torch.float32, device=self.device) + x[None, :, None] * r - y[:, None, None] * u
        p = torch.cat([p[..., :2], torch.full_like(p[..., :1], z)], -1)
        s = {k: v[0] for k, v in self.planes.at(p[None]).items()}
        im = self.flat(s["nuclei"], s["shg"]) * ((p[..., 0].abs() <= half) & (p[..., 1].abs() <= half)).float()[..., None]
        return im.clamp(0, 1).cpu().numpy()

    def flat(self, nuclei, shg):
        return nuclei[..., None] * self.tensor(np.array(mc.MAGENTA, np.float32)) / 255 + shg[..., None] * self.tensor(np.array((0, 0, 1), np.float32)) * 0.9

    def side(self, center, um_px, wipe):
        """The section: masks left of the px `wipe` and the raw image with the masks' outlines right of it."""
        i, k = (torch.arange(n, device=self.device, dtype=torch.float32) for n in (W, IMAGE_H))
        column = (center[0] + (i - (W - 1) / 2) * um_px) / UM + self.middle
        row = self.collagen - (center[2] - (k - (IMAGE_H - 1) / 2) * um_px) / DZ
        g = torch.stack([(2 * (column + 0.5) / self.n - 1)[None, :].expand(IMAGE_H, W),
                         (2 * (row + 0.5) / self.section.shape[2] - 1)[:, None].expand(IMAGE_H, W)], -1)[None]
        how = dict(mode="bilinear", padding_mode="zeros", align_corners=False)
        share, which = F.grid_sample(self.section, g.expand(len(self.section), IMAGE_H, W, 2), **how)[:, 0].max(0)
        inside = share > 0.5
        nucleus = torch.where(inside, which, torch.full_like(which, -1))
        edge = torch.zeros(IMAGE_H, W, dtype=torch.bool, device=self.device)
        dx, dy = nucleus[:, 1:] != nucleus[:, :-1], nucleus[1:, :] != nucleus[:-1, :]
        edge[:, 1:] |= dx
        edge[:, :-1] |= dx
        edge[1:, :] |= dy
        edge[:-1, :] |= dy
        edge = F.max_pool2d(edge.float()[None, None], 3, 1, 1)[0, 0] > 0
        near = torch.where(inside, which, F.max_pool2d(nucleus.float()[None, None], 5, 1, 2)[0, 0].long())
        nuclei, shg = F.grid_sample(self.section_raw, g, **how)[0]
        masks = torch.where(inside[..., None], self.section_colors[which.clamp_min(0)] * 0.92, self.flat(torch.zeros_like(shg), shg))
        masks = torch.where(edge[..., None], torch.full_like(masks, 0.95), masks)
        raw = torch.where((edge & (near >= 0))[..., None], torch.clamp(self.section_colors[near.clamp_min(0)] * 1.15, 0, 1), self.flat(nuclei, shg))
        return torch.where((i[None, :] < wipe).expand(IMAGE_H, W)[..., None], masks, raw).clamp(0, 1).cpu().numpy()


def smooth(v, sigma):
    """Gaussian blur on the device with sigma in voxels (z, y, x)."""
    for axis, s in enumerate(sigma):
        r = int(4 * s + 0.5)
        k = torch.exp(-0.5 * (torch.arange(-r, r + 1, device=v.device, dtype=torch.float32) / s) ** 2)
        k = (k / k.sum()).view([1, 1] + [len(k) if a == axis else 1 for a in range(3)])
        pad = [0] * 6
        pad[2 * (2 - axis)] = pad[2 * (2 - axis) + 1] = r
        v = F.conv3d(F.pad(v[None, None], pad, mode="replicate"), k)[0, 0]
    return v


def whole_field(inp, geometry, cells, in_block, device):
    """MCP-GFP in the nuclei of the whole field, the masks, and which of them the paper counts or belong to the block."""
    labels = torch.from_numpy(np.load(inp / "masks.npy").astype(np.int64)).to(device)
    v = torch.zeros((1, 7, *labels.shape), dtype=torch.float16, device=device)
    inside = (labels > 0).float()
    v[0, 0] = (show(torch.from_numpy(np.load(inp / "sites.npy").astype(np.float32)).to(device), MCP) * inside).half()
    solid = smooth(inside, SMOOTH)
    gz, gy, gx = torch.gradient(solid)
    for i, a in enumerate((solid, gx / UM, gy / UM, -gz / DZ)):
        v[0, 1 + i] = a.half()
    del solid, gz, gy, gx, a
    for i, kept in ((5, cells.label), (6, cells.label[in_block])):
        lut = torch.zeros(int(labels.max()) + 1, device=device)
        lut[torch.tensor(kept.to_numpy(np.int64), device=device)] = 1.0
        v[0, i] = smooth(lut[labels], SMOOTH).half()
    return Grid(("mcp", "solid", "normal", "counted", "own"), v, geometry["block_middle_px"], geometry["collagen_plane"])


def march(grid, tilt, turn, um_px, center, box, mask_box, look, step):
    """Rays through the volume: the raw channels below look["front"] and the lit masks above it absorb and shine. MCP-GFP adds its maximum along
    the ray. box = (x0, x1, y0, y1, z0, z1) of the raw image, mask_box of the masks. look:
      shg          how much of the collagen shows
      front        the height of the segmentation front, um
      opacity      of the masks, per um
      gray         how far the masks have lost their colors
      mcp          how much of MCP-GFP shows
      top          the volume is built up to this height (None: all)
      cut          (y, behind, before): the two cutting planes (None: open)
      flat         how far the lighting has gone in the thin section
      uncounted    how far the nuclei without a count have faded (whole field only)
      own          how much the rim around the box still shows only the block's nuclei (whole field only)"""
    device = grid.v.device
    seen = camera(tilt, turn)
    r, u, d = (torch.tensor(v, dtype=torch.float32, device=device) for v in seen)
    towards = np.asarray((-0.45, 0.35, 1.0), float)                      # the light as the camera sees it: right, up, to the viewer
    towards /= np.linalg.norm(towards)
    light = torch.tensor(towards[0] * seen[0] + towards[1] * seen[1] - towards[2] * seen[2], dtype=torch.float32, device=device)
    corners = np.array([[x, y, z] for x in mask_box[:2] for y in mask_box[2:4] for z in mask_box[4:]], float)
    p = project(corners, tilt, turn, (IMAGE_H, W), um_px, center)
    x0, x1 = max(0, int(np.floor(p[:, 0].min())) - 2), min(W, int(np.ceil(p[:, 0].max())) + 3)
    y0, y1 = max(0, int(np.floor(p[:, 1].min())) - 2), min(IMAGE_H, int(np.ceil(p[:, 1].max())) + 3)
    out = np.zeros((IMAGE_H, W, 3), np.float32)
    ys = (torch.arange(y0, y1, device=device, dtype=torch.float32) - (IMAGE_H - 1) / 2) * um_px
    xs = (torch.arange(x0, x1, device=device, dtype=torch.float32) - (W - 1) / 2) * um_px
    start = torch.tensor(center, dtype=torch.float32, device=device) + xs[None, :, None] * r - ys[:, None, None] * u
    depth = (corners - np.asarray(center, float)) @ np.asarray(seen[2], float)
    steps = torch.arange(float(depth.min()) - 0.5, float(depth.max()) + 0.5, step, device=device)
    (low, high), (mask_low, mask_high) = [[torch.tensor(b[i::2], device=device) for i in (0, 1)] for b in (box, mask_box)]
    shell = torch.tensor(SHELL, device=device)
    cut, flat = look["cut"], look["flat"]

    def opened(dy, behind, before):
        return torch.clamp((before - dy) / CUT_EDGE + 0.5, 0, 1) * torch.clamp((behind + dy) / CUT_EDGE + 0.5, 0, 1)

    def rays(start):
        shine, through = torch.zeros(*start.shape[:2], 3, device=device), torch.ones(start.shape[:2], device=device)
        brightest = torch.zeros(start.shape[:2], device=device)
        for i in range(0, len(steps), 16):
            p = start[None] + steps[i:i + 16][:, None, None, None] * d
            z = p[..., 2]
            raw, solid = ((p >= low) & (p <= high)).all(-1).float(), ((p >= mask_low) & (p <= mask_high)).all(-1).float()
            if cut is not None:
                dy, behind, before = p[..., 1] - cut[0], cut[1], cut[2]
                face = torch.clamp(1 - torch.minimum(before - dy, behind + dy) / 0.8, 0, 1)
                raw = raw * torch.clamp((max(before, SHG_SLAB) - dy) / CUT_EDGE + 0.5, 0, 1) * torch.clamp((max(behind, SHG_SLAB) + dy) / CUT_EDGE + 0.5, 0, 1)
                solid = solid * opened(dy, behind, before)
            s = grid.at(p)
            if look["top"] is not None:
                raw = raw * torch.clamp((look["top"] - z) / 0.6 + 0.5, 0, 1)
            above = torch.clamp((z - look["front"]) / 6.0 + 0.5, 0, 1)
            counted = 1.0
            if "counted" in s:
                counted = 1 - look["uncounted"] * (1 - torch.clamp(s["counted"] * 1.5, 0, 1))
                if look["own"] > 0:
                    solid = solid * (1 - look["own"] * (1 - raw) * (1 - torch.clamp(1.5 * s["own"], 0, 1)))
            if look["mcp"] > 0:
                brightest = torch.maximum(brightest, (s["mcp"] * solid * (0.12 + 0.88 * counted)).amax(0))
            opacity = look["opacity"] * (torch.clamp((s["solid"] - (0.35 + 0.15 * flat)) / (0.3 - 0.22 * flat), 0, 1) * above * solid) * (0.1 + 0.9 * counted)
            n = -s["normal"]
            n = n / n.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            lit = 0.35 + 0.75 * torch.clamp((n * light).sum(-1), 0, 1)
            if cut is not None:                                          # a cut nucleus shows an opaque, evenly lit face
                opacity = opacity * (1 + 2 * face)
                lit = (1 - face) * lit + face * 0.90
            if flat > 0:
                lit = (1 - flat) * lit + flat * 0.92
            if "color" in s:
                color = torch.clamp(s["color"] / s["solid"].clamp_min(1e-3)[..., None], 0, 1)
                color = (1 - look["gray"]) * color + look["gray"] * shell
                blue, magenta = s["shg"] * 0.8 * (look["shg"] * raw), s["nuclei"] * 1.2 * (1.0 * raw * (1 - above))
                red = magenta * 1.2 * (0.25 + (1 - 0.25) * s["nuclei"])
                c = torch.stack([red, torch.zeros_like(red), blue * 1.3 * (0.25 + (1 - 0.25) * s["shg"]) + red], -1) + (opacity * lit)[..., None] * color
                opacity = blue + magenta + opacity
            else:
                c = (opacity * lit)[..., None] * shell
            stops = 1 - torch.exp(-opacity * step)
            c = c / opacity.clamp_min(1e-6)[..., None]
            for a, q in zip(stops, c):
                shine += (through * a)[..., None] * q
                through = through * (1 - a)
            if look["mcp"] <= 0 and float(through.max()) < 1e-3:
                break
        return shine + (look["mcp"] * brightest)[..., None]
    rows = max(4, int(6e5 // max(x1 - x0, 1)))                           # at a time (limited by the GPU's memory)
    out[y0:y1, x0:x1] = torch.cat([rays(start[i:i + rows]) for i in range(0, y1 - y0, rows)], 0).clamp(0, 1).cpu().numpy()
    return out


# ---- the movie
class Movie:
    def __init__(self, inp, device=None):
        inp, device = Path(inp), device or ("cuda" if torch.cuda.is_available() else "cpu")
        g = self.geometry = json.loads((inp / "geometry.json").read_text())
        cells = pd.read_csv(inp / "cells.csv")
        self.half = half = g["block_half_um"]
        self.in_block = ((cells.x.abs() <= half) & (cells.y.abs() <= half)).to_numpy()
        self.block, self.field = Block(inp, g, cells[self.in_block], device), whole_field(inp, g, cells, self.in_block, device)
        self.drawing = Image.open(Path(__file__).resolve().parents[1] / "drawings/tissue.png").convert("RGBA")
        self.cells_z = cells.z.to_numpy()
        active, columns = cells[cells.transcribing], ["site_x", "site_y", "site_z"]
        self.sites, self.block_sites = active[columns].to_numpy(float), cells[cells.transcribing & self.in_block][columns].to_numpy(float)
        # when the widening view reaches a cell, and in the block when a site's ring lands: the highest first
        self.cell_time, self.site_time = self.reached(cells[["x", "y"]].to_numpy(float)), self.reached(active[["x", "y"]].to_numpy(float))
        order, rank = np.argsort(-self.block_sites[:, 2]), np.empty(len(self.block_sites))
        rank[order] = np.arange(len(order)) / max(1, len(order) - 1)
        self.ring_time = RINGS[0] + rank * (RINGS[1] - RINGS[0] - 0.5)
        self.frames = int(round(LENGTH * FPS))

    # ---- what moves, `now` = s since the first frame, t = now - Z_STACK
    def shown(self, u):
        """The shown part (x0, x1, y0, y1) from the block (u 0) to the last view (u 1)."""
        (x0, x1), (y0, y1), h = self.geometry["last_view"]["x"], self.geometry["last_view"]["y"], self.half
        return between(-h, x0, u), between(h, x1, u), between(-h, y0, u), between(h, y1, u)

    def reached(self, xy):
        when = np.full(len(xy), np.inf)
        for t in np.linspace(*WIDEN, 4401):
            x0, x1, y0, y1 = self.shown(ramp(t, *WIDEN))
            when[np.isinf(when) & (xy[:, 0] >= x0) & (xy[:, 0] <= x1) & (xy[:, 1] >= y0) & (xy[:, 1] <= y1)] = t
        return when

    @staticmethod
    def stack_height(now):
        """The plane of the z-stack: from stop to stop with each move from rest to rest."""
        t, z0, t0 = now - STACK_START, STACK_TOP, 0.0
        if t <= 0:
            return z0
        for z, arrive, leave, _ in STOPS:
            if t < arrive:
                return between(z0, z, ease((t - t0) / (arrive - t0)))
            if t <= leave:
                return z
            z0, t0 = z, leave
        return z0

    def camera(self, now):
        """-> tilt, turn, um per px, the point in the picture's middle"""
        t, side = now - Z_STACK, self.geometry["side_view"]
        (x0, x1), (y0, y1) = self.geometry["last_view"]["x"], self.geometry["last_view"]["y"]
        block = (0.0, 0.0, 5.6), 0.122, 60.0
        section = (side["x_um"] + 6.2, self.section_y(), 8.5), 0.042, 90.0
        field = ((x0 + x1) / 2, (y0 + y1) / 2, 9.4), (y1 - y0) / 600.0, 0.0
        keys = [(0.0, *block), (SIDE[0], *block), (SIDE[1], *section), (SIDE[2], *section), (SIDE[3], *block), (WIDEN[0], *block), (WIDEN[1], *field)]
        middle, um_px, tilt = block if t <= 0 else field
        for (a, p, up, tp), (b, q, uq, tq) in zip(keys, keys[1:]):
            if 0 < t <= b:
                u = ramp(t, a, b)
                middle, um_px, tilt = tuple(between(i, j, u) for i, j in zip(p, q)), between_log(up, uq, u), between(tp, tq, u)
                break
        if now < TIP[1]:                                                # from the top view with the block at most 620 px high while it tips
            u = ramp(now, *TIP)
            middle, um_px, tilt = tuple(between(a, b, u) for a, b in zip((0.0, 0.0, 9.4), middle)), between_log(0.15, um_px, u), between(0.0, tilt, u)
            um_px = max(um_px, float((2 * self.half * np.cos(np.radians(tilt)) + 29.2 * np.sin(np.radians(tilt))) / 620.0))
        turn = 0.0                                                      # it sways and comes back, so x runs to the right in every still view
        for a, b, sway in ((TIP[0], Z_STACK + SIDE[1], 20.0), (Z_STACK + SIDE[2], Z_STACK + WIDEN[1], 60.0)):
            if a <= now <= b:
                turn = sway * float(np.sin(np.pi * (now - a) / (b - a))) ** 2
                break
        up = camera(tilt, turn)[1]
        return tilt, turn, um_px, tuple(np.array(middle, float) + (MIDDLE - (IMAGE_H - 1) / 2) * um_px * np.asarray(up, float)), np.array(middle, float)

    def section_y(self):
        return (self.geometry["side_view"]["row"] - self.block.middle) * UM

    def look(self, now):
        t = now - Z_STACK
        gray, opening, built = ramp(t, 12.65, 13.55), even(t, *CUT_OPEN), gentle(now, *BUILD)
        before, behind = even(t, *CUT_FRONT) * (1 - opening), even(t, *CUT_BACK) * (1 - opening)
        y, reach = self.section_y(), self.half + self.geometry["margin_um"] + 1.0
        return dict(shg=between(1.0, 0.0, ramp(t, 12.5, 13.1)), front=between(28.0, -6.0, even(t, 3.3, 5.9)), opacity=between_log(8.0, 0.10, gray), gray=gray,
                    mcp=ramp(t, 12.8, 13.7), top=None if built >= 1 else between(-2.3, 24.6, built),
                    cut=(y, between(y + reach, SLAB, behind), between(reach - y, SLAB, before)) if max(before, behind) > 1e-4 else None,
                    flat=ramp(t, *CUT_FLAT[:2]) * (1 - ramp(t, *CUT_FLAT[2:])))

    def square(self, now):
        """The top view's square: beside the drawing during the z-stack, then in the middle. -> x0, y0, x1, y1 px"""
        u = ramp(now, *CENTERED)
        h = between_log(STACK, 2 * self.half / 0.15, u) / 2
        x, y = (W - 1) / 2 + STACK_SHIFT * (1 - u), MIDDLE
        return x - h, y - h, x + h, y + h

    # ---- the frame
    def frame(self, i):
        now = i / FPS
        t = now - Z_STACK
        tilt, turn, um_px, center, middle = self.camera(now)
        look, half, rim = self.look(now), self.half, self.geometry["margin_um"]
        im = np.zeros((H, W, 3), np.float32)
        plane, volume, whole, widened = 1 - ramp(now, *TO_3D), ramp(now, *TO_3D), ramp(t, *WHOLE), ramp(t, *WIDEN)
        if plane > 0:
            x0, y0, x1, y1 = self.square(now)
            r, u, _ = camera(tilt, turn)
            s = 2 * half / (x1 - x0)
            dx, dy = (x0 + x1) / 2 - (W - 1) / 2, (y0 + y1) / 2 - (IMAGE_H - 1) / 2
            im[:IMAGE_H] += plane * self.block.plane(tilt, turn, s, tuple(middle - (dx * r - dy * u) * s), self.stack_height(now), half)
        section = ramp(t, *SECTION[:2]) * (1 - ramp(t, *SECTION[2:]))
        if section < 1 and volume > 0 and whole < 1:
            box = (-half, half, -half, half, FLOOR, CEILING)
            mask_box = (-half - rim, half + rim, -half - rim, half + rim, FLOOR, MASK_CEILING)
            im[:IMAGE_H] += volume * (1 - whole) * march(self.block.grid, tilt, turn, um_px, center, box, mask_box, look, 0.15)
        if whole > 0:
            (x0, x1, y0, y1), m = self.shown(widened), rim * (1 - widened)
            look = dict(look, uncounted=0.7 * whole, own=1.0 - widened)
            im[:IMAGE_H] += whole * march(self.field, tilt, turn, um_px, center, (x0, x1, y0, y1, FLOOR, CEILING),
                                          (x0 - m, x1 + m, y0 - m, y1 + m, FLOOR, MASK_CEILING), look, max(0.15, 0.5 * um_px))
        if section > 0:
            im[:IMAGE_H] = (1 - section) * im[:IMAGE_H] + section * self.block.side(center, um_px, self.wipe(t))
        im = Image.fromarray(np.round(im * 255).astype(np.uint8)).convert("RGBA")
        im.alpha_composite(self.overlay(now, tilt, turn, um_px, center, section, look["front"]))
        seen = ramp(now, 0.0, 0.5) * (1 - ramp(now, LENGTH - 1.0, LENGTH))
        return Image.fromarray(np.round(np.asarray(im.convert("RGB"), np.float32) * seen).astype(np.uint8))

    @staticmethod
    def wipe(t):
        """The px of the line between masks (left) and raw image (right)."""
        edge = W / 2 + 2
        x = between(edge, -edge, ramp(t, *WIPE[:2])) if t < WIPE[2] else between(-edge, edge, ramp(t, *WIPE[2:]))
        return (W - 1) / 2 + x

    def overlay(self, now, tilt, turn, um_px, center, section, front):
        t, ov, shown = now - Z_STACK, clear(), ramp(now, 0.0, 0.5)
        self.rings(ov, t, tilt, turn, um_px, center)
        d = Draw(ov)
        wiping = ramp(t, WIPE[0] - 0.4, WIPE[0]) * (1 - ramp(t, WIPE[3], WIPE[3] + 0.4))
        if section > 0 and wiping > 0:
            x = self.wipe(t)
            d.line([(x, 0), (x, IMAGE_H)], WHITE + (int(220 * wiping * section),), 2)
        if wiping > 0:
            d.text((INSET + 10, 22), "Segmented", font=TITLE, fill=WHITE + (int(255 * wiping),))
            d.text((W - INSET - 10 - TITLE.getlength("Raw"), 22), "Raw", font=TITLE, fill=mc.MAGENTA + (int(255 * wiping),))
        if now < TO_3D[1]:
            x0, y0, _, _ = self.square(now)
            for _, arrive, leave, name in STOPS:
                a = gentle(now, STACK_START + arrive - 0.05, STACK_START + arrive + 0.35) * (1 - gentle(now, STACK_START + leave, STACK_START + leave + 0.4))
                if a > 0.003:
                    outlined(d, (x0 + INSET, y0 + INSET - 6), name, TITLE, WHITE, a)
            self.tissue(ov, now)
        self.counters(d, t, front)
        for text, color, a, b in TITLES:
            if a - 0.01 <= t <= b + 0.71:
                seen = gentle(t, a, a + 0.7) * (1 - gentle(t, b, b + 0.7))
                if seen > 0.003:
                    outlined(d, (W / 2 - TITLE.getlength(text) / 2, 22), text, TITLE, color, min(seen, 1.0))
        if shown > 0.003:
            u = ramp(t, 12.85, 13.45)
            self.channels(d, KEYS[0], shown * (1 - ramp(u, 0.0, 0.5)))
            self.channels(d, KEYS[1], shown * ramp(u, 0.4, 1.0))
        corner, end, s = self.marks_at(now, um_px)
        if shown > 0:
            d.rectangle((end[0] - 10.0 / s, end[1] - BAR, end[0], end[1]), fill=WHITE + (int(255 * shown),))
            axis_key(ov, corner, [(v, name, a * shown) for v, name, a in axes_seen(tilt, turn)])
        return ov

    @staticmethod
    def channels(d, runs, alpha):
        if alpha <= 0.003:
            return
        cap, x = KEY.getbbox("K"), W / 2 - sum((KEY_SUP if len(r) > 2 else KEY).getlength(r[0]) for r in runs) / 2
        for r in runs:
            sup, f = len(r) > 2, KEY_SUP if len(r) > 2 else KEY
            d.text((x, KEY_Y - (cap[1] + cap[3]) / 2 - (mc.TEXT["sup_raise"] * mc.TEXT["key_px"] if sup else 0)), r[0], font=f, fill=r[1] + (int(255 * alpha),))
            x += f.getlength(r[0])

    def marks_at(self, now, um_px):
        """The x/y key's corner, the scale bar's lower right end and its um per px: inside the z-stack's square, then the picture's corners, then the
        last view's."""
        u, v, (x0, y0, x1, y1) = ramp(now, *TIP), ramp(now - Z_STACK, *WIDEN), self.square(now)
        corner, end = np.array([x0 + INSET, y1 - INSET]), np.array([x1 - INSET, y1 - INSET])
        corner = corner + (np.array([90.0, IMAGE_H - 36.0]) - corner) * u
        end = end + (np.array([W - 75.0, IMAGE_H - 36.0]) - end) * u
        s = (2 * self.half / (x1 - x0)) * (1 - u) + um_px * u
        if v > 0:
            (a, b), (c, e) = self.geometry["last_view"]["x"], self.geometry["last_view"]["y"]
            w, h = (b - a) / ((e - c) / 600.0), (e - c) / ((e - c) / 600.0)
            corner = corner + (np.array([W / 2 - w / 2 + INSET, MIDDLE + h / 2 - INSET]) - corner) * v
            end = end + (np.array([W / 2 + w / 2 - INSET, MIDDLE + h / 2 - INSET]) - end) * v
        return corner, end, s

    def tissue(self, ov, now):
        """Fig. 1 A's drawing left of the z-stack, the collagen under it, and a line at the plane's height."""
        a = ramp(now, 0.0, 0.5) * (1 - ramp(now, CENTERED[0], CENTERED[0] + 0.45))
        if a <= 0.003:
            return
        x0, y0, x1, y1 = self.square(now)
        w = (x1 - x0) * 0.5
        h = w * self.drawing.height / self.drawing.width
        x, y = x0 - DRAWING_GAP - w, (y0 + y1) / 2 - h * 1.1 / 2
        lay, line = clear(), clear()
        Draw(lay).rectangle((x, y + h + 2, x + w, y + h * 1.1), fill=mc.SHG_BLUE + (215,))
        lay.alpha_composite(self.drawing.resize((int(round(w)), int(round(h))), Image.LANCZOS), (int(round(x)), int(round(y))))
        height = y + float(np.interp(self.stack_height(now), (-9.0, 0.0, 8.5, 13.5, 21.0), (1.1, 1.0, 0.65, 0.283, 0.0))) * h
        Draw(line).line([(x + 6, height), (x + w + 12, height)], WHITE + (255,), 3.5)
        lay.alpha_composite(line)
        axis_key(lay, (x - 18, y + h * 1.1 + 4), [(np.array([1.0, 0.0]), "x", 1.0), (np.array([0.0, -1.0]), "z", 1.0)], scale=0.75)
        if a < 1:
            p = np.asarray(lay).copy()
            p[..., 3] = (p[..., 3].astype(np.float32) * a).astype(np.uint8)
            lay = Image.fromarray(p)
        ov.alpha_composite(lay)

    def rings(self, ov, t, tilt, turn, um_px, center):
        """A shrinking ring lands on every site with a short flash."""
        if t < RINGS[0]:
            return
        if ramp(t, *WHOLE) >= 0.5:
            sites, a = self.sites, np.where(self.site_time <= WIDEN[0], 1.0, np.clip((t - self.site_time) / 0.5, 0, 1))
            a = a * a * (3 - 2 * a)
        else:
            sites, a = self.block_sites, np.array([ramp(t, s, s + 0.5) for s in self.ring_time])
        lay = Image.new("RGBA", (W, IMAGE_H), (0, 0, 0, 0))
        d, r0 = Draw(lay), max(RING_RADIUS / um_px, 6.0 - 1.5 * ramp(t, *WIDEN))
        for (x, y, _), a in zip(project(sites, tilt, turn, (IMAGE_H, W), um_px, center), a):
            if a <= 0:
                continue
            r, flash = r0 * (1 + 1.2 * (1 - a)), float(np.sin(np.pi * a))
            if flash > 0.02:
                d.ellipse((x - r0, y - r0, x + r0, y + r0), fill=RING + (int(110 * flash),))
            d.ellipse((x - r, y - r, x + r, y + r), outline=RING + (int(255 * min(1.0, 1.6 * a)),), width=3.0 * (1 + 0.8 * (1 - a)))
        ov.alpha_composite(lay, (0, 0))

    def counters(self, d, t, front):
        """Top right: the block's cells as the front passes them, its sites as their rings land, then every cell the widening view reaches."""
        seen = 1 - ramp(t, CUT_FRONT[0], CUT_FRONT[0] + 0.5) * (1 - ramp(t, CUT_OPEN[1] - 0.5, CUT_OPEN[1]))
        if ramp(t, 3.2, 3.6) * seen <= 0.003:
            return
        if t < WIDEN[0]:
            cells, active = int((self.in_block & (self.cells_z >= front)).sum()), int((self.ring_time + 0.25 <= t).sum())
        else:
            cells, active = int((self.cell_time <= t).sum()), int((self.site_time <= t).sum())
        right = W - INSET - 10
        left = right - COUNTER.getlength("Active cells") - COUNTER.getlength("0000000")
        rows = (("Cells", f"{cells:,}", WHITE, ramp(t, 3.2, 3.6)), ("Active cells", f"{active:,}", RING, ramp(t, RINGS[0] - 0.2, RINGS[0] + 0.1)),
                ("Active", f"{100 * active / max(cells, 1):.0f}%", RING, ramp(t, WIDEN[1] + 0.2, WIDEN[1] + 0.6)))
        for i, (name, value, color, a) in enumerate(rows):
            if a * seen > 0.003:
                for x, text in ((left, name), (right - COUNTER.getlength(value), value)):
                    outlined(d, (x, 78 + 44 * i), text, COUNTER, color, a * seen)


if __name__ == "__main__":
    task, source, target = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    target.mkdir(parents=True, exist_ok=True)
    if task == "render":
        movie = Movie(source)
        for i in range(movie.frames):
            movie.frame(i).save(target / f"f{i:04d}.png")
    elif task == "encode":
        for name in ("Movie_2.mp4", "Movie_2.mov"):
            mc.encode(source / "f%04d.png", FPS, target / name, loops=3, crf=18)
