"""Movie S5: K10 protein (K10-mNeonGreen) in live epidermis from near its top down to the collagen (another region of the image stack of Fig. 4H).

    python movie5.py <input_dir> <out_dir>      1440 x 810, 60 fps, 27 s -> <out_dir>/Movie_5.mp4, Movie_5.mov
Environment: LIN_FONT_DIR (Arial.ttf, Arial Bold.ttf), LIN_FFMPEG (default: imageio-ffmpeg's FFmpeg 7.0.2).

<input_dir> holds the image stack (one .tif with K10-mNeonGreen and K14-H2BmCh) and the drawing of the eye (eye.pdf).

Left panel: the field at 0.1 um per px. Right panel: an enlarged view of its square POSBOX. Both show single planes in steps of 0.5 um from plane 16
(27 um above the collagen) to plane 72 (just under it) at 9.5 planes per second. The pass is shown three times. In the second pass the walk stops for
3 s in each layer and names it.
Left column: Fig 1 A's tissue drawing, a drawn eye looking down, and a line at the depth of the plane shown. The stops sit in the middle
of their layer, and the line crosses into the next layer halfway between two stops.
The picture is drawn at 1920 x 1080 and scaled to 1440 x 810. The two scale bars (20 um left, 10 um right) are drawn at 1440 x 810."""
import functools
import math
import os
import sys
from pathlib import Path

import fitz
import numpy as np
import tifffile
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import movie_common as mc  # noqa: E402

EYE = "eye.pdf"
TISSUE = Path(__file__).resolve().parents[1] / "drawings/tissue.png"
FPS, CRF = 60, 16
UM_PX, POSBOX = 0.100, (388, 378, 498)                                     # um per px of the stack | x0, y0, side (px)
GREEN_TOP = 5800.0                                                         # display top of K10-mNeonGreen
FIRST, LAST, COLLAGEN, PLANES_PER_FRAME = 16, 72, 70, 76 / 480
STOPS = ((26, "Granular layer"), (44, "Spinous layer"), (56, "Basal stem cell layer"))
HOLD, FADE = 3 * FPS, int(0.2 * FPS)                                       # frames of a stop and of its name's fade
# ---- the drawing (1920 x 1080 px)
K, W, H = 0.75, 1920, 1080
KEY_H, KEY_PX, INSET, STROKE, ARM = 120, 51, 33, 8, 44                     # the channel key's band and type, the inset of bars and x/y key
COLUMN_X, COLUMN_W, GAP = 20, 560, 20
PANEL = (W - COLUMN_X - COLUMN_W - 3 * GAP) // 2
LEFT, RIGHT, TOP = COLUMN_X + COLUMN_W + GAP, COLUMN_X + COLUMN_W + 2 * GAP + PANEL, (H - (PANEL + KEY_H)) // 2
KEY = (("K10-mNeonGreen", (0, 255, 0)), ("; ", (255, 255, 255)), ("K14-H2BmCh", (255, 0, 255)))


def bold(px):
    return ImageFont.truetype(mc.FONT_B, px)


class Movie:
    def __init__(self, inp):
        stack, = inp.glob("*.tif")
        self.stack = tifffile.memmap(stack)                                # z, channel, y, x
        with tifffile.TiffFile(stack) as t:
            md = t.imagej_metadata
        self.colors = [np.array([v[-1] for v in np.asarray(lut)], np.float32) for lut in md["LUTs"]]
        floor = [float(np.percentile(np.asarray(self.stack[LAST, c], np.float32), 25)) for c in range(2)]
        self.ranges = [(floor[0], GREEN_TOP), (floor[1], md["Ranges"][3])]
        pix = fitz.open(inp / EYE)[0].get_pixmap(dpi=4000, alpha=True)
        a = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 4)
        ink = (255 - a[..., :3].min(2).astype(int)) * a[..., 3] // 255
        self.eye = Image.fromarray(np.clip(ink * 255 // ink.max(), 0, 255).astype(np.uint8))
        art = Image.open(TISSUE).convert("RGBA")
        self.cartoon = art.crop(art.getchannel("A").getbbox())
        drawn = (np.asarray(self.cartoon.getchannel("A")) > 128).mean(1)   # the layers meet at the emptiest rows of the drawing
        n = len(drawn)
        gaps = [int(lo * n) + int(np.argmin(drawn[int(lo * n):int(hi * n)])) for lo, hi in ((0.15, 0.40), (0.55, 0.75))]
        self.edges = (0.0, gaps[0] / n, gaps[1] / n, 1.0)

    def plane(self, z, x0, y0, w):
        out = np.zeros((w, w, 3), np.float32)
        for c, (lo, hi) in enumerate(self.ranges):
            a = np.asarray(self.stack[z, c, y0:y0 + w, x0:x0 + w], np.float32)
            out += np.clip((a - lo) / (hi - lo), 0, 1)[..., None] * self.colors[c]
        return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))

    @functools.lru_cache(maxsize=None)
    def panels(self, z):
        """The two panels with the box, the x/y key and the channel key."""
        n = self.stack.shape[-1]
        x, y, side = POSBOX
        im = Image.new("RGB", (W, H), "black")
        im.paste(self.plane(z, 0, 0, n).resize((PANEL, PANEL), Image.LANCZOS), (LEFT, TOP))
        im.paste(self.plane(z, x, y, side).resize((PANEL, PANEL), Image.LANCZOS), (RIGHT, TOP))
        d, k = ImageDraw.Draw(im), PANEL / n
        d.rectangle(tuple(round(v) for v in (LEFT + x * k, TOP + y * k, LEFT + (x + side) * k, TOP + (y + side) * k)), outline="white", width=3)
        f, cx, cy = bold(KEY_PX), LEFT + INSET, TOP + PANEL - INSET
        d.rectangle((cx, cy - ARM, cx + STROKE - 1, cy - 1), fill="white")
        d.rectangle((cx, cy - STROKE, cx + ARM - 1, cy - 1), fill="white")
        bx, by, gap = f.getbbox("x"), f.getbbox("y"), round(0.6 * KEY_PX / 7.5)
        d.text((cx + ARM + gap - bx[0], cy - STROKE / 2 - (bx[1] + bx[3]) / 2), "x", font=f, fill="white")
        d.text((cx + STROKE / 2 - (by[0] + by[2]) / 2, cy - ARM - gap - by[3]), "y", font=f, fill="white")
        cap = f.getbbox("K")
        tx, ty = (LEFT + RIGHT + PANEL) / 2 - sum(d.textlength(t, font=f) for t, _ in KEY) / 2, TOP + PANEL + (KEY_H - (cap[3] - cap[1])) / 2 - cap[1]
        for t, c in KEY:
            d.text((tx, ty), t, font=f, fill=c)
            tx += d.textlength(t, font=f)
        return im

    def depth(self, z):
        """The plane's place in the cartoon as a share of its height."""
        (g, s, b), e = [z_ for z_, _ in STOPS], self.edges
        return float(np.interp(z, [FIRST, g, (g + s) / 2, s, (s + b) / 2, b, COLLAGEN],
                               [e[0], (e[0] + e[1]) / 2, e[1], (e[1] + e[2]) / 2, e[2], (e[2] + e[3]) / 2, e[3]]))

    @functools.lru_cache(maxsize=None)
    def column(self, z):
        """The left column (drawn four times larger and scaled down)."""
        q = 4
        f, lw, tick = bold(28 * q), 3 * q, 8 * q
        x_name = max(f.getlength(t) for t in ("Granular", "layer", "Spinous", "Basal stem", "cell layer", "Collagen")) + 2 * q       # right end
        x_br = x_name + 8 * q
        x_ar = x_br + tick + 12 * q
        x0 = x_ar + 14 * q
        cw = COLUMN_W * q - x0 - 4 * q
        h = int(round(cw / (7094 / 4123)))
        art = self.cartoon.resize((round(h * self.cartoon.width / self.cartoon.height), h), Image.LANCZOS)
        art = art.resize((int(cw), int(round(cw * art.height / art.width))), Image.LANCZOS)
        ch, dermis, r = art.height, 40 * q, 54 * q * 0.62
        y0 = r * 2.3 + 2 * lw + 14 * q
        lay = Image.new("RGBA", (COLUMN_W * q, int(y0 + ch + dermis + 6 * q)), (0, 0, 0, 0))
        lay.alpha_composite(art, (int(x0), int(y0)))
        d = ImageDraw.Draw(lay)
        eh = 2.3 * r - lw                                                  # the eye over the middle of the cartoon
        ew = eh * self.eye.width / self.eye.height
        d.bitmap((round((x_ar + 14 * q + COLUMN_W * q - 4 * q) / 2 - ew / 2), 2 * lw), self.eye.resize((round(ew), round(eh)), Image.LANCZOS), fill="white")
        ay0, ay1, aw, head = r * 2.3 + 2 * lw + 4 * q, y0 + ch + dermis, lw + q, 22 * q
        d.line([(x_ar, ay0), (x_ar, ay1 - head * 0.9)], fill="white", width=aw)
        d.polygon([(x_ar - head * 0.6, ay1 - head), (x_ar + head * 0.6, ay1 - head), (x_ar, ay1)], fill="white")
        g = f.getbbox("Gg")
        lh = (g[3] - g[1]) * 0.98

        def name(lines, yc):
            for j, t in enumerate(lines):
                d.text((x_name - f.getlength(t), yc - len(lines) * lh / 2 + j * lh - g[1]), t, font=f, fill="white")
        for a, b, lines in zip(self.edges, self.edges[1:], (("Granular", "layer"), ("Spinous", "layer"), ("Basal stem", "cell layer"))):
            ya, yb = y0 + a * ch + 3 * q, y0 + b * ch - 3 * q
            d.line([(x_br, ya), (x_br, yb)], fill="white", width=lw)
            for y in (ya, yb):
                d.line([(x_br - lw / 2, y), (x_br + tick, y)], fill="white", width=lw)
            name(lines, (ya + yb) / 2)
        name(("Dermis",), y0 + ch + dermis / 2)
        y = y0 + self.depth(z) * ch if z <= COLLAGEN else y0 + ch + dermis * 0.7 * (z - COLLAGEN) / (LAST - COLLAGEN)
        d.line([(x0 - 6 * q, y), (x0 + cw + 6 * q, y)], fill="white", width=round(lw * 1.4))
        return lay.resize((COLUMN_W, round(lay.height / q)), Image.LANCZOS)

    def frame(self, z, name="", alpha=0.0):
        im = self.panels(z).convert("RGBA")
        lay = Image.new("RGBA", im.size, (0, 0, 0, 0))
        if name:
            ImageDraw.Draw(lay).text((LEFT + 30, TOP + 24), name, font=bold(round(mc.TEXT["title_px"] / K)), fill=(255, 255, 255, round(255 * alpha)))
        im = Image.alpha_composite(im, lay)
        col = self.column(z)
        im.alpha_composite(col, (COLUMN_X, int(TOP + (PANEL - col.height) / 2)))
        im = im.convert("RGB").resize((round(W * K), round(H * K)), Image.LANCZOS)
        d = ImageDraw.Draw(im)
        for x, px, um in ((LEFT, self.stack.shape[-1], 20), (RIGHT, POSBOX[2], 10)):
            right, bottom, length = round((x + PANEL - INSET) * K), round((TOP + PANEL - INSET) * K), round(round(um / (px * UM_PX) * PANEL) * K)
            d.rectangle((right - length, bottom - 4, right - 1, bottom - 1), fill="white")
        return im


def sequence():
    """What every frame shows: (plane, layer name, its opacity)."""
    planes = [FIRST + int(k * PLANES_PER_FRAME) for k in range(math.ceil((LAST - FIRST + 1) / PLANES_PER_FRAME))]
    seq, stops = [], dict(STOPS)
    for loop in range(3):
        for z, before in zip(planes, [None] + planes):
            if loop == 1 and z in stops and z != before:
                seq += [(z, stops[z], round(min(1.0, (h + 1) / FADE, (HOLD - h) / FADE), 3)) for h in range(HOLD)]
            seq.append((z, "", 0.0))
    return seq


def main(inp, out):
    inp, out = Path(inp), Path(out)
    drawn, frames = out / "build" / "drawn", out / "build" / "frames"
    for d in (drawn, frames):
        d.mkdir(parents=True, exist_ok=True)
    movie, seq = Movie(inp), sequence()
    file = {}
    for i, what in enumerate(seq):
        if what not in file:
            file[what] = drawn / f"u{len(file):04d}.png"
            movie.frame(*what).save(file[what])
        link = frames / f"f{i:04d}.png"
        link.unlink(missing_ok=True)
        os.symlink(file[what].resolve(), link)
    for name in ("Movie_5.mp4", "Movie_5.mov"):
        mc.encode(frames / "f%04d.png", FPS, out / name, crf=CRF)
    print(len(seq), "frames,", len(file), "different")


if __name__ == "__main__":
    main(*sys.argv[1:3])
