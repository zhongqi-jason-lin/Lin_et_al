"""Movie S3: three basal stem cells side by side (cells 1-3 of Fig. 1F) with one frame every 5 min. The clip is played three times.

    python movie3.py <Movie_3.pptx> <out_dir>      1440 x 810, 24 fps -> <out_dir>/Movie_3.mp4
Environment: LIN_FONT_DIR (Arial.ttf, Arial Bold.ttf), LIN_FFMPEG (default: imageio-ffmpeg's FFmpeg 7.0.2).

The authors' slides hold the three clips (68 x 60 px, 61 frames): media1 = cell 1, media3 = cell 2, media2 = cell 3. Each row of Fig. 1F is four
frames of one clip 20 min apart (frames 20-32, 33-45 and 13-25). The clips are enlarged 8 times without smoothing and placed on a
1920 x 1080 frame, which is scaled to 1440 x 810. The words, the 5 um bar and the x/y key are drawn after that. The x/y key sits under the
first cell outside the pictures as in Fig. 1F."""
import subprocess
import sys
import zipfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import movie_common as mc  # noqa: E402

CLIPS, FRAMES = ("media1", "media3", "media2"), 61
LEFT, STEP, TOP, W, H = 84, 604, 230, 544, 480                              # the tiles at 1920 x 1080: first x, distance, y, size
K = 0.75                                                                    # 1920 x 1080 -> 1440 x 810
BAR_W, BAR_H = round(5.0 / 0.1357 * 8 * K), 4                               # 5 um at 0.1357 um per px of the clips
TITLE_TOP, NAME_BOTTOM, KEY_TOP = 80 * K, 209 * K, 887 * K                  # of the capitals
KEY = [("K10MS2", mc.GREEN), ("/+", mc.GREEN, "sup"), ("; MCP-GFP", mc.GREEN), ("; ", mc.WHITE), ("K14-H2BmCh", mc.MAGENTA)]


def clip_frames(pptx, work):
    with zipfile.ZipFile(pptx) as z:
        for c in CLIPS:
            (work / c).mkdir(parents=True, exist_ok=True)
            mov = work / f"{c}.mov"
            mov.write_bytes(z.read(f"ppt/media/{c}.mov"))
            subprocess.run([mc.FFMPEG, "-v", "error", "-y", "-i", str(mov), str(work / c / "f%03d.png")], check=True)
    files = [sorted((work / c).glob("f*.png")) for c in CLIPS]
    assert {len(f) for f in files} == {FRAMES}
    return files


def frame(i, files):
    im = Image.new("RGB", (1920, 1080), "black")
    for j, f in enumerate(files):
        im.paste(Image.open(f[i]).convert("RGB").resize((W, H), Image.NEAREST), (LEFT + j * STEP, TOP))
    im = im.resize((1440, 810), Image.LANCZOS)
    d, f = ImageDraw.Draw(im), ImageFont.truetype(mc.FONT_B, mc.TEXT["title_px"])
    cap = f.getbbox("K")

    def word(s, x, y):                                                      # x = the share of the word's width left of it
        d.text((x[0] - x[1] * d.textlength(s, font=f), y), s, fill=mc.WHITE, font=f)
    word("Basal stem cell layer", (720, 0.5), TITLE_TOP - cap[1])
    for j in range(3):
        word(f"Cell {j + 1}", ((LEFT + j * STEP + W / 2) * K, 0.5), NAME_BOTTOM - cap[3])
    right = (LEFT + 2 * STEP + W) * K
    word(f"{i * 5} min", (right, 1.0), NAME_BOTTOM - cap[3])
    bottom = round(mc.key_line(d, KEY, 720, KEY_TOP)[3])                    # the bar stands on the key's lowest pixel row
    d.rectangle((round(right) - BAR_W, bottom - BAR_H, round(right) - 1, bottom - 1), fill=mc.WHITE)
    k = mc.SPEC_GLYPH_K
    y = ImageFont.truetype(mc.FONT_B, round(mc.GLYPH["letter_pt"] * k)).getbbox("y")
    corner = round((TOP + H) * K) + 9 + round(mc.GLYPH["arm_pt"] * k) + round(0.6 * k) + y[3] - y[1]           # the key starts 9 px under the tile
    mc.xy_key(d, round(LEFT * K), corner)
    return im


def main(pptx, out):
    work = Path(out) / "build"
    files = clip_frames(pptx, work)
    for i in range(FRAMES):
        frame(i, files).save(work / f"c{i:03d}.png")
    mc.encode(work / "c%03d.png", 24, Path(out) / "Movie_3.mp4", loops=3, crf=16)


if __name__ == "__main__":
    main(*sys.argv[1:3])
