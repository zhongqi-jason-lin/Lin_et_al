"""Figure 6.

    python3 -B code/fig6.py <folder with Data S1 to S10> out        # out/Fig6-page.svg

The page is a drawing (drawings/Fig6_drawing.svg). One of its plots holds data, and this script draws it into its place
(alone when the drawing is not in this copy of the repository): the bursting modalities by distance from the collagen under 'Nascent
transcripts' as the shares of low, mid and high among the ever-active cells of Fig. 2B (Data S2). No font is needed to build."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[3] / "code" / "styling"))
import data_s

PLACE = '<g transform="translate(-130 -92.1)">'            # the plot's group in the drawing: its frame and layer bar follow
Y0, HEIGHT = 350.325, 52.2                                 # 0 % and the height of 100 % in the drawing's points
X = ((2.5, 8.5, 163.2, 205.6), (8.5, 13.5, 205.6, 232.4), (13.5, 20.5, 232.4, 269.5))     # distance (um) from, to -> x from, to
SHARES = (("High", "#17541D", 0.8), ("Mid", "#368B3A", 0.7), ("Low", "#98D19A", 0.85))    # from the bottom up


def number(v):
    return f"{v:.3f}".rstrip("0").rstrip(".")


def x_of(height):
    a, b, x0, x1 = next(s for s in X if height <= s[1])
    return x0 + (height - a) / (b - a) * (x1 - x0)


def modality_bands():
    """Stacked shares of the three modalities by distance from the collagen as SVG paths"""
    t = data_s.sheet("Fig. 2B")
    share = t.pivot(index="Window center, distance from collagen (µm)", columns="Modality", values="Ever-active cells in this modality, mean of 4 mice (%)")
    heights, total = share.index, share.sum(axis=1)
    lower, out = [0.0] * len(heights), []
    for name, color, opacity in SHARES:
        upper = [low + v for low, v in zip(lower, share[name])]
        points = [f"{number(x_of(h))} {number(Y0 - v / t * HEIGHT)}" for h, v, t in zip(heights, upper, total)]
        points += [f"{number(x_of(h))} {number(Y0 - v / t * HEIGHT)}" for h, v, t in reversed(list(zip(heights, lower, total)))]
        out.append(f'<path d="M {" L ".join(points)} Z" style="fill: {color}; fill-opacity: {opacity}; stroke: #ffffff; stroke-width: 0.4" />')
        lower = upper
    return "".join(out)


def main(folder, out):
    data_s.FOLDER = folder
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    drawing = HERE.parents[1] / "drawings" / "Fig6_drawing.svg"
    if drawing.exists():
        before, after = drawing.read_text(encoding="utf-8").split(PLACE, 1)
    else:
        print("not in this repository: figures/Fig6/drawings/Fig6_drawing.svg (only the plot is drawn)")
        before, after = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="30 203 113 58" width="452" height="232">', "</g></svg>"
    (out / "Fig6-page.svg").write_text(before + PLACE + modality_bands() + after, encoding="utf-8")


if __name__ == "__main__":
    main(*sys.argv[1:])
