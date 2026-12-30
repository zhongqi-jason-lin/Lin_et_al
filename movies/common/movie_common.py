"""What the movies share: the type, the channel key, the scale bar, the x/y key and the encoding.

- Type: Arial Bold. Titles, names and the time stamp 34 px, small labels 30 px, the channel key 38 px on one centered line with superscripts
  at 72 % raised by 0.36 of the size (px on the 1440 x 810 frame). The names in the tissue drawing of Movie 5 are the one exception (21 px).
- Bar: plain white without end caps or label. Its distance from the picture's edges is that of the figures (3 pt) scaled by the width a
  field has in the figures (FIELD_PT, Fig. 1A).
- x/y key: a white L without arrowheads, stroke 6 px, arms 33 px, letters 38 px (SPEC_GLYPH_K x the figures' 1.2, 6.5 and 7.5 pt).
- Encoding: BT.709, limited range, yuv420p, H.264 High. x264 runs on one thread, because its thread count changes the bytes.
- ffmpeg is $LIN_FFMPEG or imageio-ffmpeg's own (7.0.2). The fonts are Arial.ttf and Arial Bold.ttf in $LIN_FONT_DIR."""
import os
import subprocess
from pathlib import Path

from PIL import ImageFont


def _ffmpeg():
    if os.environ.get("LIN_FFMPEG"):
        return os.environ["LIN_FFMPEG"]
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


FFMPEG = _ffmpeg()
FONT_B = str(Path(os.environ["LIN_FONT_DIR"]) / "Arial Bold.ttf")
INSET_PT = 3.0
GLYPH = dict(stroke_pt=1.2, arm_pt=6.5, letter_pt=7.5)
FIELD_PT = 99.0
TEXT = dict(title_px=34, label_px=30, key_px=38, sup=0.72, sup_raise=0.36)
GREEN, MAGENTA, SHG_BLUE, WHITE = (0, 253, 0), (253, 0, 253), (20, 70, 255), (255, 255, 255)
SPEC_GLYPH_K = TEXT["key_px"] / GLYPH["letter_pt"]


def key_line(d, runs, cx, y_cap_top):
    """Draw the channel key on one line centered at cx with the capitals' top at y_cap_top. runs = [(text, color) or (text, color, "sup")].
    Returns the box of its ink (x0, y0, x1, y1)."""
    px = TEXT["key_px"]
    f, fs = ImageFont.truetype(FONT_B, px), ImageFont.truetype(FONT_B, round(px * TEXT["sup"]))
    widths = [(fs if len(r) > 2 else f).getlength(r[0]) for r in runs]
    x, base, boxes = cx - sum(widths) / 2, y_cap_top - f.getbbox("K")[1], []
    for r, w in zip(runs, widths):
        font, y = (fs, base - TEXT["sup_raise"] * px) if len(r) > 2 else (f, base)
        d.text((x, y), r[0], fill=r[1], font=font)
        boxes.append(d.textbbox((x, y), r[0], font=font))
        x += w
    return (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))


def bar(d, box, k, length_px, thickness_px):
    """Draw the scale bar at the bottom right of the picture box (x0, y0, x1, y1) at k px per figure pt. Returns its distance from the edges."""
    inset = round(INSET_PT * k)
    x, y = box[2] - inset, box[3] - inset
    d.rectangle((x - round(length_px), y - thickness_px, x - 1, y - 1), fill=WHITE)
    return inset


def xy_key(d, x, y):
    """Draw the x/y key with the corner of its L at (x, y)."""
    k = SPEC_GLYPH_K
    s, arm, gap, f = round(GLYPH["stroke_pt"] * k), round(GLYPH["arm_pt"] * k), round(0.6 * k), ImageFont.truetype(FONT_B, TEXT["key_px"])
    d.rectangle((x, y - arm, x + s - 1, y - 1), fill=WHITE)
    d.rectangle((x, y - s, x + arm - 1, y - 1), fill=WHITE)
    bx, by = f.getbbox("x"), f.getbbox("y")
    d.text((x + arm + gap - bx[0], y - s / 2 - (bx[1] + bx[3]) / 2), "x", fill=WHITE, font=f)
    d.text((x + s / 2 - (by[0] + by[2]) / 2, y - arm - gap - by[3]), "y", fill=WHITE, font=f)


def encode(frames, fps, out, loops=1, crf=None):
    """PNG frames -> H.264 (.mp4, with crf) or ProRes 4444 (.mov) played `loops` times."""
    pixels, codec = (("yuv420p", ["-c:v", "libx264", "-profile:v", "high", "-crf", str(crf), "-preset", "slow", "-movflags", "+faststart"])
                     if Path(out).suffix == ".mp4" else ("yuv444p12le", ["-c:v", "prores_ks", "-profile:v", "4", "-qscale:v", "2"]))
    subprocess.run([FFMPEG, "-v", "error", "-y", "-stream_loop", str(loops - 1), "-framerate", str(fps), "-i", str(frames),
                    "-vf", "scale=out_color_matrix=bt709:out_range=tv:flags=accurate_rnd+full_chroma_int,format=" + pixels,
                    *codec, "-pix_fmt", pixels, "-threads", "1", "-r", str(fps), "-colorspace", "bt709", "-color_primaries", "bt709",
                    "-color_trc", "bt709", "-color_range", "tv", "-an", str(out)], check=True)
