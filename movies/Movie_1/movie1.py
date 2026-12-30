"""Movie S1: K10MS2 in live epidermis in 61 frames 5 min apart with three layers side by side.

    python movie1.py <input_dir> <out_dir>      1440 x 810, 24 frames per second, three times -> <out_dir>/Movie_1.mp4, Movie_1.mov
Environment: LIN_FONT_DIR (Arial.ttf, Arial Bold.ttf), LIN_FFMPEG (default: imageio-ffmpeg's FFmpeg 7.0.2).

<input_dir> holds one RGB stack per layer: max projections made in Fiji (../README.md) of planes 52-62 (basal stem cell layer), 41-49 (spinous) and
32-40 (granular) of the stack from one_surface_stack.py. Green is MCP-GFP and magenta the nuclei.
The tissue drifts in x and y. The drift between two frames is the median shift of the basal nuclei (each matched to its nearest neighbor
both ways within 8 um). It is summed over time and rounded to whole pixels. The three panels are cut out along it, so no pixel is resampled.
The panels are laid out on 4096 x 2304 and scaled to 1440 x 810. The words, the 20 um bar and the x/y key are drawn after that."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage
from skimage.filters import threshold_otsu

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import movie_common as mc  # noqa: E402

LAYERS = (("Basal stem cell layer", "basal52-62"), ("Spinous layer", "spinous41-49"), ("Granular layer", "granular32-40"))
UM, FPS, LOOPS = 0.13, 24, 3
W, H, S = 1440, 810, 1440 / 4096
KEY = [("K10MS2", mc.GREEN), ("/+", mc.GREEN, "sup"), ("; MCP-GFP", mc.GREEN), ("; ", mc.WHITE), ("K14-H2BmCh", mc.MAGENTA)]
COLOR = "scale=out_color_matrix=bt709:out_range=tv:flags=accurate_rnd+full_chroma_int,format="
TAGS = ["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709"]


def nuclei(plane):
    """Centers of the nuclei (x, y) in um."""
    g = ndimage.gaussian_filter(plane.astype(float), 3)
    m = g > threshold_otsu(g)
    lab, n = ndimage.label(m)
    area = ndimage.sum(m, lab, range(1, n + 1))
    return np.array(ndimage.center_of_mass(m, lab, np.nonzero(area * UM ** 2 >= 6)[0] + 1))[:, ::-1] * UM


def drift(basal):
    """The tissue's position in every frame (x, y) in whole pixels from the first one."""
    pos, before = [np.zeros(2)], nuclei(np.asarray(basal[0])[..., 2])
    for t in range(1, len(basal)):
        now = nuclei(np.asarray(basal[t])[..., 2])
        d = np.hypot(*(before[:, None, :] - now[None, :, :]).transpose(2, 0, 1))
        to, back = d.argmin(1), d.argmin(0)
        step = np.median([now[to[i]] - before[i] for i in range(len(before)) if back[to[i]] == i and d[i, to[i]] <= 8.0], 0)
        pos.append(pos[-1] + [round(float(v), 2) for v in step])
        before = now
    return np.round(np.array(pos) / UM).astype(int)


class Movie:
    def __init__(self, inp):
        files = [tifffile.TiffFile(next(Path(inp).glob(f"RGB_MAX_*_{k}.tif"))) for _, k in LAYERS]
        self.stacks = [f.series[0].asarray(out="memmap") for f in files]                    # time, y, x, rgb
        self.shift = drift(self.stacks[0])
        self.margin = m = int(np.abs(self.shift).max()) + 1
        _, y, x, _ = self.stacks[0].shape
        self.w, self.h = x - 2 * m, y - 2 * m
        gap = max(min(48, (4096 - 3 * x) // 4), 16)
        self.x = [(4096 - 3 * self.w - 2 * gap) // 2 + i * (self.w + gap) for i in range(3)]
        self.y = (2160 - (140 + self.h + gap + 112)) // 2 + 140 + 72
        self.font = ImageFont.truetype(mc.FONT_B, mc.TEXT["title_px"])
        # the names' capitals end where 24 px type on the line at y - 100 would end, the key's capitals start where 22 px type would start
        self.name_y = (self.y - 100) * S + ImageFont.truetype(mc.FONT_B, 24).getbbox("K")[3] - self.font.getbbox("K")[3]
        self.words = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(self.words)
        for (name, _), px in zip(LAYERS, self.x):
            d.text((px * S, self.name_y), name, fill=mc.WHITE + (255,), font=self.font)
        mc.key_line(d, [(r[0], r[1] + (255,)) + r[2:] for r in KEY], W / 2,
                    (self.y + self.h + gap + 12) * S + ImageFont.truetype(mc.FONT_B, 22).getbbox("K")[1])
        res = files[0].pages[0].tags["XResolution"].value                                   # pixels per um
        inset = mc.bar(d, self.box(2), self.w / mc.FIELD_PT * S, 20.0 * res[0] / res[1] * S, thickness_px=4)
        x0, _, _, y1 = self.box(0)
        mc.xy_key(d, x0 + inset, y1 - inset)

    def box(self, i):
        return tuple(round(v * S) for v in (self.x[i], self.y, self.x[i] + self.w, self.y + self.h))

    def frame(self, t):
        big, m, (dx, dy) = Image.new("RGB", (4096, 2304), "black"), self.margin, self.shift[t]
        for stack, px in zip(self.stacks, self.x):
            big.paste(Image.fromarray(np.ascontiguousarray(stack[t][m + dy:m + dy + self.h, m + dx:m + dx + self.w])), (px, self.y))
        im = big.resize((W, H), Image.LANCZOS)
        d, clock = ImageDraw.Draw(im), f"{t * 5} min"
        d.text(((self.x[2] + self.w) * S - d.textlength(clock, font=self.font), self.name_y), clock, fill=mc.WHITE, font=self.font)
        im.paste(self.words, (0, 0), self.words)
        return im


def main(inp, out):
    out = Path(out)
    (out / "build").mkdir(parents=True, exist_ok=True)
    movie, master, once = Movie(inp), out / "build" / "frames.mkv", out / "build" / "once.mp4"
    read = [mc.FFMPEG, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-"]
    to = [subprocess.Popen(read + ["-c:v", "ffv1", "-level", "3", "-pix_fmt", "bgr0", "-an", str(master)], stdin=subprocess.PIPE),
          subprocess.Popen(read + ["-vf", COLOR + "yuv420p", "-c:v", "libx264", "-threads", "1", "-pix_fmt", "yuv420p", "-crf", "16", "-preset", "slow",
                                   "-profile:v", "high", *TAGS, "-color_range", "tv", "-movflags", "+faststart", "-an", str(once)], stdin=subprocess.PIPE)]
    for t in range(len(movie.stacks[0])):
        b = movie.frame(t).tobytes()
        for p in to:
            p.stdin.write(b)
    for p in to:
        p.stdin.close()
        assert p.wait() == 0
    loop = [mc.FFMPEG, "-v", "error", "-y", "-stream_loop", str(LOOPS - 1), "-i"]
    subprocess.run(loop + [str(once), "-c", "copy", "-movflags", "+faststart", str(out / "Movie_1.mp4")], check=True)
    subprocess.run(loop + [str(master), "-vf", COLOR + "yuv444p12le", "-c:v", "prores_ks", "-profile:v", "4", "-qscale:v", "2", "-pix_fmt", "yuv444p12le",
                           "-r", str(FPS), *TAGS, "-an", str(out / "Movie_1.mov")], check=True)


if __name__ == "__main__":
    main(*sys.argv[1:3])
