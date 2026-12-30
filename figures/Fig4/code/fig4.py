"""Figure 4.

    python3 -B code/fig4.py <folder with Data S1 to S10> out        # out/Fig4-page.svg and one SVG per panel (Fig4A.svg ... Fig4I.svg, H′: Fig4Hprime.svg)

drawings/Fig4_drawing.svg holds what is not drawn from data: letters, words, schematics, scale bars and the dashed circles on the images.
This script draws the plots (B to G, H′) from the paper's Data S4 (Excel) and puts them and the images of A, H and I (images/<panel>/) at their
places in the drawing (drawings/layout.json). Then each row is set to one gap between its panels. Sizes and places are in points."""
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

CODE = Path(__file__).resolve().parent
FIG_DIR = CODE.parent
DRAWINGS = FIG_DIR / "drawings"
IMAGES = FIG_DIR / "images"
STYLING = next((c for c in (CODE / "styling", FIG_DIR.parents[1] / "code" / "styling") if (c / "plot_style.py").is_file()), None)
if STYLING is None:
    sys.exit("code/styling not found: run from a figure folder, or from figures/Fig4 in the repository")
sys.path.insert(0, str(STYLING))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tifffile
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgb
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Rectangle
from matplotlib.textpath import TextPath
from matplotlib.transforms import Affine2D, offset_copy
from scipy import stats

import data_s
import page_layout as pl
import panel_tools as pt
import plot_style as ps

LAYOUT = json.loads((DRAWINGS / "layout.json").read_text())
PLOTS = LAYOUT["plots"]
CUTOFF, PROTEIN_CUTOFF = 0.2238957, 0.222                        # polarization index of the transcripts and of the protein above which a cell is polarized
POLARIZED, UNIFORM, NEITHER = ps.BOTANICAL_TERRA, ps.BOTANICAL_FERN, "#b0a999"
TITLE_PT, TICK_PT, KEY_PT, STAR_PT = ps.font_pt("axis_title"), ps.font_pt("tick"), ps.font_pt("legend"), ps.STAR_PT
TICK, MINOR = 6.2, 3.1                                           # length of the ticks


# ── A figure of the size of the page ──────────────────────────────────────────────────────────────────────────────

class PageFigure:
    """A figure of the size of the page. page: the transform of points on the page counted from its top left corner"""

    def __init__(self):
        w, h = LAYOUT["page_pt"]
        self.fig = plt.figure(figsize=(w / 72, h / 72), dpi=72)
        self.page = Affine2D().scale(1 / 72, -1 / 72).translate(0, h / 72) + self.fig.dpi_scale_trans

    def plot(self, box, xlim, ylim):
        """Axes that fill box = (x0, y0, x1, y1)"""
        w, h = LAYOUT["page_pt"]
        x0, y0, x1, y1 = box
        ax = self.ax = self.fig.add_axes([x0 / w, 1 - y1 / h, (x1 - x0) / w, (y1 - y0) / h])
        ax.patch.set_visible(False)
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.spines[["top", "right"]].set_visible(False)
        self.per_x = (x1 - x0) / (xlim[1] - xlim[0])                 # points per unit of x
        self.x = lambda v: x0 + (v - xlim[0]) * self.per_x           # a value's place on the page
        self.y = lambda v: y1 - (v - ylim[0]) / (ylim[1] - ylim[0]) * (y1 - y0)
        return ax

    def text(self, x, y, s, size, ha="center", color="black", rotation=0, **kw):
        return self.fig.text(x, y, s, transform=self.page, fontsize=size, ha=ha, va="baseline", color=color, rotation=rotation,
                             rotation_mode="anchor", **kw)

    def words(self, x, y, s, size, ha="center", color="black", rotation=0, **kw):
        """Text that is drawn with the axes"""
        return self.ax.text(x, y, s, transform=self.page, fontsize=size, ha=ha, va="baseline", color=color, rotation=rotation,
                            rotation_mode="anchor", **kw)

    def line(self, xs, ys, color="black", lw=1.0, **kw):
        """A line that is drawn with the axes"""
        self.ax.plot(xs, ys, transform=self.page, color=color, lw=lw, clip_on=False, scalex=False, scaley=False,
                     **{"solid_capstyle": "butt", **kw})

    def cutoff_key(self, x, y, baseline):
        self.line([x, x + ps.KEY_LINE_PT], [y, y], color=ps.LAYER_BORDER_COLOR, ls=pt.key_dash())
        self.words(x + ps.KEY_LINE_PT + ps.KEY_GAP_PT, baseline, "Polarization cutoff", KEY_PT, ha="left")


def minor_ticks(panel):
    """The ticks between the numbered ones"""
    f = PageFigure()
    for name, ticks in PLOTS[panel].items():
        if name.startswith("minor"):
            for v in ticks["at"]:
                x, y = ([v, v], [ticks["y"], ticks["y"] + MINOR]) if name == "minor_x" else ([ticks["x"], ticks["x"] - MINOR], [v, v])
                f.fig.add_artist(Line2D(x, y, transform=f.page, color="black", lw=0.75, solid_capstyle="butt"))
    return pt.svg_elements(f.fig)


def drawn(f, panel, dx=0.0):
    """A panel's figure as SVG elements at its place. dx: moved to the right"""
    at = PLOTS[panel]
    mx, my = at.get("move", (0.0, 0.0))
    return pt.svg_elements(f, at.get("x", 0.0), at.get("y", 0.0), (mx + dx, my))


def star_ink(mark):
    return TextPath((0, 0), mark, prop=FontProperties(family="Arial", weight="bold", size=STAR_PT)).get_extents()


def violin(ax, x, values, color, per_x, width, **outline):
    """A violin (pt wide) with the quartiles as a bar and the median as a dot"""
    y = np.linspace(values.min(), values.max(), 400)
    kde = stats.gaussian_kde(values)
    kde.set_bandwidth(0.6 * kde.scotts_factor())
    half = width / 2 / per_x * kde(y) / kde(y).max()
    ax.fill_betweenx(y, x - half, x + half, facecolor=tuple(1 - 0.35 * (1 - np.array(to_rgb(color)))), edgecolor=color, lw=0.9, zorder=3, **outline)
    low, median, high = np.percentile(values, [25, 50, 75], method="weibull")
    ax.add_patch(Rectangle((x - 1.7 / per_x, low), 3.4 / per_x, high - low, facecolor=color, edgecolor="none", zorder=4))
    ax.plot([x], [median], marker="o", ms=2.8, mfc="white", mec="white", mew=0, ls="none", zorder=5)


# ── Panel B ───────────────────────────────────────────────────────────────────────────────────────────────────────

B_GROUPS = (("K10 polarized", "Polarized", "#b7462a"), ("K10 uniform", "Uniform", "#497b58"), ("K10 random", "Random", "#4f6d8f"),
            ("K14 random", "Random", "#808285"))


def tukey_test():
    """P of each pair of groups in the order of B_GROUPS: one-way ANOVA with Tukey's test for multiple comparisons"""
    cells = data_s.sheet("Fig. 4B").groupby("Group")["Polarization index (unitless)"]
    return stats.tukey_hsd(*(cells.get_group(group) for group, _, _ in B_GROUPS)).pvalue


def panel_B():
    """Polarization index of the transcripts of classified and of random cells. P values: Tukey's test"""
    cells = data_s.sheet("Fig. 4B").groupby("Group")["Polarization index (unitless)"]
    p = tukey_test()
    f = PageFigure()
    ax = f.plot(PLOTS["B"]["box"], (-0.35, 3.35), (0, 0.8))
    for i, (group, _, color) in enumerate(B_GROUPS):
        violin(ax, i, cells.get_group(group).to_numpy(), color, f.per_x, 15.49, clip_on=False)
    ax.plot([-0.35, 3.35], [CUTOFF, CUTOFF], color=ps.LAYER_BORDER_COLOR, ls=(0, (3.7, 1.6)), lw=1.0, zorder=3.5, clip_on=False)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8], [])
    ax.set_yticks([0.1, 0.3, 0.5, 0.7], minor=True)
    ax.set_xticks(range(4), [])
    ax.tick_params(axis="y", which="major", length=TICK, width=1.0)
    ax.tick_params(axis="y", which="minor", length=MINOR, width=0.75)
    ax.tick_params(axis="x", length=3, width=1.0)
    left, axis = f.x(-0.35), f.y(0)
    for v in (0, 0.2, 0.4, 0.6, 0.8):
        f.words(left - 8.1, f.y(v) + 2.867, f"{v:.1f}", TICK_PT, ha="right")
    f.words(306.984674, (f.y(0) + f.y(0.8)) / 2, "Polarization Index", TITLE_PT, rotation=90)
    for i, (_, word, _) in enumerate(B_GROUPS):
        f.words(f.x(i), axis + 10.27, word, KEY_PT)
    for first, last, word in ((0, 2, "K10"), (3, 3, "K14")):
        f.line([f.x(first - 0.3), f.x(last + 0.3)], [axis + 13.62] * 2)
        f.words((f.x(first) + f.x(last)) / 2, axis + 22.42, word, TICK_PT)
    f.cutoff_key(353.60826, axis + 29.05, axis + 31.73)
    tops = [f.y(cells.get_group(group).max()) - 0.45 for group, _, _ in B_GROUPS]
    gap = ps.SIG_GAP_PT + ps.SIG_TICK_PT
    y = min(tops) - gap                                          # a bracket: over the cells, and over the marks below it
    for pairs in (((0, 1), (2, 3)), ((1, 3),)):
        for i, j in pairs:
            value = p[i, j]
            mark, size = (ps.stars(value), STAR_PT) if value < 0.05 else (f"{value:.3f}", ps.font_pt("significance"))
            ink = TextPath((0, 0), mark, prop=FontProperties(family="Arial", weight="bold", size=size)).get_extents()
            x0, x1 = f.x(i) + 1.95, f.x(j) - 1.95
            f.line([x0, x0, x1, x1], [y + ps.SIG_TICK_PT, y, y, y + ps.SIG_TICK_PT], solid_joinstyle="miter")
            f.words((x0 + x1) / 2, y - ps.STAR_GAP_PT + ink.y0, mark, size)
        y -= ps.STAR_GAP_PT + ink.height + gap
    return drawn(f.fig, "B")


# ── Panel C ───────────────────────────────────────────────────────────────────────────────────────────────────────

def height_test():
    """P of the difference between the lines: Welch's t-test on each mouse's slope of polarized (0 or 1) on the distance from the collagen between 5
    and 19 um"""
    slopes = data_s.sheet("Fig. 4C slopes").groupby("Reporter line")["Slope of polarized (1) or not (0) on distance (fraction per 10 µm)"]
    return stats.ttest_ind(slopes.get_group("K10MS2"), slopes.get_group("K14MS2"), equal_var=False).pvalue


def panel_C():
    """Mean and SEM of the mice per 1 um of distance from the collagen. Both are smoothed over 3 bins. A mouse counts in a bin where it has 5 nuclei.
    A bin counts where it has 3 mice"""
    f, (ax,) = pt.plot_figure(PLOTS["C"])
    t = data_s.sheet("Fig. 4C")
    t = t[t["Drawn (>=3 mice counted)"]].set_index("Bin center (µm)")
    t = t.rename(columns={"Line: 3-bin rolling mean (%)": "mean", "Band: 3-bin rolling SEM (%)": "sem"})
    curves = [t[t["Reporter line"] == line] for line in ("K10MS2", "K14MS2")]
    for curve, color, name, z in zip(curves, (POLARIZED, "#808285"), ("K10", "K14"), (4, 3)):
        ax.fill_between(curve.index, curve["mean"] - curve["sem"], curve["mean"] + curve["sem"], color=color, alpha=0.2, lw=0, zorder=z - 2)
        ax.plot(curve.index, curve["mean"], color=color, lw=ps.DATA_LW_PT, marker="o", ms=2.6, mfc="white", mew=0.8, label=name, zorder=z)
    ax.set_xlim(0, 20)
    ax.set_ylim(0, 100)
    ax.set_xticks(range(0, 21, 5))
    ax.set_yticks(range(0, 101, 20))
    ax.set_xlabel("Distance from collagen (µm)")
    ax.set_ylabel("Nuclei with polarized\ntranscript (%)")
    ps.draw_layer_row(ax, fontsize=KEY_PT)
    w, h = pt.plot_area(ax)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -28.74 / h), handlelength=ps.KEY_LINE_PT / KEY_PT, handletextpad=ps.KEY_GAP_PT / KEY_PT,
              borderaxespad=0, borderpad=0, fontsize=KEY_PT, columnspacing=1.0, ncols=2, frameon=False)
    ps.standard_axis_ticks(f)
    mark = ps.stars(height_test())
    x = curves[0].index[-1] + (2.1 + ps.SIG_GAP_PT) * 20 / w      # beside the last dots
    tick, (y0, y1) = x - ps.SIG_TICK_PT * 20 / w, (c["mean"].iloc[-1] for c in curves)
    ax.plot([tick, x, x, tick], [y0, y0, y1, y1], color="black", lw=1.0, clip_on=False, solid_capstyle="butt", scalex=False, scaley=False)
    ink = star_ink(mark)
    ax.text(x, (y0 + y1) / 2, mark, fontsize=STAR_PT, rotation=90, rotation_mode="anchor", ha="left", va="baseline", clip_on=False,
            transform=offset_copy(ax.transData, fig=f, x=ps.STAR_GAP_PT + ink.y1, y=-(ink.x0 + ink.x1) / 2, units="points"))
    return drawn(f, "C")


# ── Panel D ───────────────────────────────────────────────────────────────────────────────────────────────────────

def distance_test():
    """P of the trend: one-sample t-test against 0 on the slope of each mouse's mean polarization index over the bins"""
    t = data_s.sheet("Fig. 4D per mouse")
    bins = t.pivot(index="Mouse", columns="Bin start (µm)", values="PI, mean (unitless)")
    return stats.ttest_1samp([np.polyfit(bins.columns, row, 1)[0] for row in bins.to_numpy()], 0).pvalue


def panel_D():
    """Mean and SD of the mice per 2 um from the nearest EDU center"""
    t = data_s.sheet("Fig. 4D")
    x, pi, sd = (t[name] for name in ("Distance from EDU center, mean across mice (µm)", "Mean PI, mean across mice (unitless)", "Mean PI, SD across mice (unitless)"))
    f = PageFigure()
    ax = f.plot(PLOTS["D"]["box"], (0, 14), (0.15, 0.35))
    ax.axvline(10, color="#000000", ls="--", lw=0.5, alpha=0.6, zorder=1)
    ax.axhline(CUTOFF, color=ps.LAYER_BORDER_COLOR, ls="--", lw=1.0, zorder=3.5)
    ax.plot(x, pi, color=POLARIZED, lw=ps.DOT_ERROR_LW_PT, zorder=4)
    ax.errorbar(x, pi, yerr=sd, fmt="none", ecolor=POLARIZED, elinewidth=ps.DOT_ERROR_LW_PT, capsize=0, zorder=4)
    ax.plot(x, pi, ls="none", color=POLARIZED, markeredgecolor=POLARIZED, zorder=5, **ps.OPEN_CIRCLE)
    ax.set_xticks([0, 4, 8, 12], [])
    ax.set_yticks([0.15, 0.20, 0.25, 0.30, 0.35], [])
    ax.tick_params(length=TICK, width=1.0)
    for v in (0, 4, 8, 12):
        f.words(f.x(v), 299.08225, f"{v}", TICK_PT)
    for v in (0.15, 0.20, 0.25, 0.30, 0.35):
        f.words(f.x(0) - 8.1, f.y(v) + 2.863125, f"{v:.2f}", TICK_PT, ha="right")
    f.words(21.7525, 236.715972, "Mean PI", TITLE_PT, rotation=90)
    f.words((f.x(0) + f.x(14)) / 2, 182.436, "EDU centered", TITLE_PT)
    f.words(32.84, 309.55, "Distance from center (µm)", TITLE_PT, ha="left")
    for word, y in (("EDU", 191.5444), ("border", 199.477)):
        f.words(102.084, y, word, KEY_PT, ha="left", color="#58595b")
    f.cutoff_key(47.397, 318.065, 320.75)
    x0, x1, y = 53.9021, 116.8079, 207.58
    f.line([x0, x0, x1, x1], [y + ps.SIG_TICK_PT, y, y, y + ps.SIG_TICK_PT], solid_joinstyle="miter", zorder=0.6)
    f.words(78.7393, 212.655, ps.stars(distance_test()), STAR_PT, ha="left", zorder=0.7)
    return minor_ticks("D") + drawn(f.fig, "D")


# ── Panel E ───────────────────────────────────────────────────────────────────────────────────────────────────────

PEAK_PI = "Peak PI over 0, 12, 24 hours (unitless)"


def pi_and_track_length():
    """(Spearman correlation of the cells' highest polarization index with the length of their tracks, P) for the legend"""
    t = data_s.sheet("Fig. 4E")
    return stats.spearmanr(t[PEAK_PI], t["0-24 hours track length (µm)"])


def panel_E():
    """Tracks of cells around the center of their EDU over 24 h (dot: 24 h) split at the median of the cells' highest polarization index.
    Dashed: 10 um from the center"""
    at = PLOTS["E"]
    cells = data_s.sheet("Fig. 4E")
    high = cells[PEAK_PI] > cells[PEAK_PI].median()
    elements, words = {}, PageFigure()
    for side, (name, tracks, color, x, y) in enumerate((("High", cells[high], POLARIZED, 217.15001, 159.71014),
                                                        ("Low", cells[~high], UNIFORM, 348.467756, 159.82164))):
        f = PageFigure()
        ax = f.plot(at["boxes"][side], (-20, 20), (-20, 20))
        ax.set_xticks(range(-20, 21, 10))
        ax.set_xlabel("dx (µm)")
        if side == 0:
            ax.set_yticks(range(-20, 21, 10))
            ax.set_ylabel("dy (µm)", labelpad=3.080000047683714)
        else:
            ax.set_yticks([])
            ax.spines["left"].set_visible(False)
        axes = drawn(f.fig, "E")
        f = PageFigure()
        ax = f.plot(at["boxes"][1 - side], (-20, 20), (-20, 20))
        ax.set_axis_off()
        paths = tracks[[f"{axis} at {hours} hours (µm)" for hours in (0, 12, 24) for axis in "XY"]].to_numpy().reshape(-1, 3, 2)
        ax.add_collection(LineCollection(paths, colors=color, linewidths=0.9, alpha=0.8))
        ax.scatter(*paths[:, 2].T, color=color, s=6.5, edgecolor="0.2", linewidth=0.14, zorder=3)
        ax.add_patch(Circle((0, 0), 10, fill=False, color="0.5", lw=1.0, ls=(0, (3, 2))))
        elements[side] = axes, drawn(f.fig, "E", at["tracks_dx"] * (1 if side else -1))
        words.text(x, y, f"{name} PI cells tracks", TITLE_PT)
        words.text(x, 168.80004, f"n = {len(tracks)}", TITLE_PT)
    (left, left_tracks), (right, right_tracks) = elements.values()
    return minor_ticks("E") + left + left_tracks + right_tracks + right + pt.svg_elements(words.fig)


# ── Panel F ───────────────────────────────────────────────────────────────────────────────────────────────────────

def panel_F():
    """Share of the tracked cells that stay polarized, change and stay uniform with the SEM of the mice"""
    colors = {"Stable polarized": POLARIZED, "Dynamic": NEITHER, "Stable uniform": UNIFORM}
    t = data_s.sheet("Fig. 4F").set_index(["Interval", "Class"])
    f = PageFigure()
    ax = f.plot(PLOTS["F"]["box"], (-0.6, 1.6), (0, 1.06))
    for x, interval in enumerate(("12 h", "24 h")):
        bottom = 0.0
        for kind in colors:
            v, sem = t.loc[(interval, kind.lower()), ["Fraction of cells, pooled (fraction)", "SEM across mice (fraction)"]]
            ax.bar(x, v, bottom=bottom, color=colors[kind], width=0.62, edgecolor="white", lw=0.5)
            ax.text(x, bottom + v / 2, f"{v:.0%}", ha="center", va="center", color="white", fontsize=ps.font_pt("annotation"))
            bottom += v
            ax.errorbar(x, bottom, yerr=sem, fmt="none", ecolor="black", zorder=6, **ps.ERRORBAR_KW)
    ax.set_xticks([0, 1], ["12 h", "24 h"])
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    words = PageFigure()
    words.text(362.537419, 261.3492, "Fraction of", TITLE_PT, ha="left", rotation=90)
    words.text(371.515819, 265.1444, "tracked cells", TITLE_PT, ha="left", rotation=90)
    words.text(390.120489, 298.981947, "Interval", TICK_PT, ha="right")
    words.text(432.839114, 190.526, "PI dynamics", TITLE_PT)
    for kind, y in zip(colors, (308.0205, 316.7439, 325.5658)):
        words.fig.add_artist(Rectangle((390.1205, y), ps.KEY_LINE_PT, -5.25, transform=words.page, facecolor=colors[kind], edgecolor=colors[kind],
                                       lw=plt.rcParams["patch.linewidth"]))
    for kind, y in zip(colors, (308.020462, 316.7439, 325.565775)):
        words.text(403.620489, y, kind, KEY_PT, ha="left")
    return minor_ticks("F") + drawn(f.fig, "F") + pt.svg_elements(words.fig)


# ── Panel G ───────────────────────────────────────────────────────────────────────────────────────────────────────

def panel_G():
    """Share of the cells that change within 12 h per 3 um from the EDU center: mean and SEM of the mice"""
    f = PageFigure()
    ax = f.plot(PLOTS["G"]["box"], (1.9, 15.1), (0.15, 0.70))
    dots = dict(marker="o", ms=3.21, mew=0.643)
    curves = data_s.sheet("Fig. 4G").set_index("Bin center (µm)").groupby("Conversion")
    words = PageFigure()
    border = 552.7363520454545
    for word, y in (("EDU", 207.9744), ("border", 215.907)):
        words.text(border + 1.0, y, word, KEY_PT, ha="left", color="#58595b")
    words.text(544.100016, 323.2402415322842, "Distance from center (µm)", TITLE_PT)
    words.text(544.100016, 198.99, "EDU centered", TITLE_PT)
    for change, color, word, y, baseline in (("uniform to polarized", POLARIZED, "Become polarized", 331.3160415322842, 333.9410185322842),
                                             ("polarized to uniform", UNIFORM, "Become uniform", 340.0394415322842, 342.6644565322842)):
        curve = curves.get_group(f"{change} ({word})")
        mean, sem = curve["12-h conversion rate, mean across mice (fraction of steps)"], curve["SEM across mice (fraction of steps)"]
        ax.plot(mean.index, mean, color=color, lw=ps.DATA_LW_PT, **dots)
        ax.fill_between(mean.index, mean - sem, mean + sem, color=color, alpha=ps.BAND_ALPHA, lw=0)
        words.fig.add_artist(Line2D([512.861, 516.611, 520.361], [y] * 3, transform=words.page, color=color, lw=ps.DATA_LW_PT))
        words.fig.add_artist(Line2D([516.6114], [y], transform=words.page, ls="none", color=color, **dots))
        words.text(523.361365, baseline, word, KEY_PT, ha="left")
    ax.axvline(10, color="#000000", ls="--", lw=0.643, alpha=0.6)
    ax.set_xlim(1.9, 15.1)
    ax.set_ylim(0.15, 0.70)
    ax.set_xticks(range(2, 17, 4))
    ax.set_yticks([0.2, 0.3, 0.4, 0.5, 0.6, 0.7])
    ax.set_ylabel("12-h conversion rate", labelpad=1.5893748474121052)
    return minor_ticks("G") + drawn(f.fig, "G") + pt.svg_elements(words.fig)


# ── Panel H′ ──────────────────────────────────────────────────────────────────────────────────────────────────────

def protein_index():
    """(the protein's polarization index of the polarized and of the uniform cells, P): unpaired t-test"""
    cells = data_s.sheet("Fig. 4H′").groupby("Class")["Protein polarization index (unitless)"]
    values = [cells.get_group(name).to_numpy() for name in ("polarized", "uniform")]
    return values, stats.ttest_ind(*values).pvalue


def panel_Hprime():
    values, p = protein_index()
    f = PageFigure()
    ax = f.plot(PLOTS["H′"]["box"], (-0.4, 1.4), (0, 0.5))
    for x, v, color in zip((0, 1), values, ("#b7462a", "#497b58")):
        violin(ax, x, v, color, f.per_x, 15.491, transform=ax.transData + Affine2D().translate(0, 1.2969546276053734e-05))
    ax.axhline(PROTEIN_CUTOFF, color=ps.LAYER_BORDER_COLOR, ls="--", lw=1.0, zorder=3.5)
    ax.set_xticks([0, 1], [])
    ax.set_yticks([0, 0.1, 0.2, 0.3, 0.4, 0.5], [])
    ax.tick_params(length=TICK, width=1.0)
    for x, word in enumerate(("Polarized", "Uniform")):
        ax.text(f.x(x), f.y(0) + TICK + 1.5, word, transform=f.page, ha="right", va="top", rotation=45, rotation_mode="anchor", fontsize=TICK_PT)
    for v in (0, 0.1, 0.2, 0.3, 0.4, 0.5):
        f.words(f.x(-0.4) - 8.1, f.y(v) + 2.863125, f"{v:.1f}", TICK_PT, ha="right")
    f.words(158.841884, 407.678922, "Polarization Index", TITLE_PT, rotation=90)
    f.cutoff_key(151.25, 497.4337602850823, 500.11877328508234)
    ax.set_ylim(0, 0.5)
    ps.sig_bracket(ax, ps.stars(p), mode="pair")
    return minor_ticks("H′") + drawn(f.fig, "H′")


# ── Images of panels A, H and I ───────────────────────────────────────────────────────────────────────────────────

def image_canvas(panel):
    canvas = pt.Canvas(*LAYOUT["pictures"][panel]["canvas"])
    canvas.ax.set_visible(False)
    return canvas


def cell_images(panel):
    """{id in the drawing: (image of a cell of panel A or H, None)}"""
    at, c = LAYOUT["pictures"][panel], image_canvas(panel)
    for image in at["images"]:
        pixels = tifffile.imread(IMAGES / panel / image["file"])
        pixels[..., 1] = (pixels[..., 1] * image.get("green", 1.0)).astype(np.uint8)
        ax = c.fig.add_axes(image["axes"], zorder=1)
        ax.imshow(pixels, interpolation="lanczos", aspect="auto")
        ax.set_axis_off()
    return {image["id"]: (picture, None) for image, picture in zip(at["images"], pt.pictures(c.fig, *at["at"]))}


def followed_images():
    """{id in the drawing: (image, polarization index)} of the two cells of panel I at three visits: K10 (green) and H2B (magenta) dimmed
    from 4 um outside the nucleus"""
    at, c = LAYOUT["pictures"]["I"], image_canvas("I")
    cells = json.loads((IMAGES / "I/followed_cells.json").read_text())
    pixels = np.load(IMAGES / "I/followed_tiles.npz")
    limits = {"k": (1000.0, 12000.0, 1.02), "h": (*json.loads((IMAGES / "I/tile_display_range.json").read_text())["h2b"], 1.3)}          # low, high, gain
    n, um = cells["side"], 0.27
    y, x = np.mgrid[:n, :n]
    index = {}
    for row, (cell, name) in enumerate(((cells["top"], "Integrating"), (cells["uniform"], "Integrated"))):
        for column, visit in enumerate(cells["visits"]):
            seen = cells["visit"][f"{cell}|{visit}"]
            k10, h2b = (np.clip((pixels[f"{cell}|{visit}|{k}"].astype(float) - low) / (high - low) * gain, 0, 1) for k, (low, high, gain) in limits.items())
            cx, cy, a, b, turn = seen["oval"]                    # the nucleus: center, half axes, angle
            u, v = (x - cx) * np.cos(turn) + (y - cy) * np.sin(turn), (cx - x) * np.sin(turn) + (y - cy) * np.cos(turn)
            outside = np.maximum(0, (np.hypot(u / a, v / b) - 1) * np.sqrt(a * b)) * um
            light = 0.4 + 0.6 * np.exp(-(np.maximum(outside - 4, 0) / 7) ** 2)
            ax = c.tile(at["x"][column], at["y"][row], at["size"], at["size"])
            ax.imshow(np.dstack([h2b, k10, h2b]) * light[..., None], interpolation="nearest", extent=(0, n, n, 0))
            index[f"I_img_{4 * row + column + 1}_{name}_{visit}"] = f"PI {seen['pi']:.2f}"
    return {key: (image, words) for (key, words), image in zip(index.items(), pt.pictures(c.fig, *at["at"]))}


# ── Page ──────────────────────────────────────────────────────────────────────────────────────────────────────────

PANELS = {"B": panel_B, "C": panel_C, "D": panel_D, "E": panel_E, "F": panel_F, "G": panel_G, "H′": panel_Hprime}


def zoom_lines(page, of_panel_D):
    """The lines from the box on panel D (the page's first paths) to panel E's left plot"""
    box, *lines = of_panel_D
    k, _, _, _, dx, dy = pt.numbers(box.get("transform"))
    xs, ys = pt.numbers(box.get("d"))[0::2], pt.numbers(box.get("d"))[1::2]
    right, top, bottom = k * max(xs) + dx, k * min(ys) + dy, k * max(ys) + dy
    k, _, _, _, dx, dy = pt.numbers(next(e for e in page.iter(pt.SVG + "g") if e.get("id") == "E").find(pt.SVG + "path").get("transform"))
    x0, y0, x1, y1 = PLOTS["E"]["boxes"][0]
    left, axis = k * round(PLOTS["E"]["x"] + x0, 4) + dx, k * round(PLOTS["E"]["y"] + y1 + PLOTS["E"]["move"][1], 4) + dy
    for line, start, end in zip(lines, (top, bottom), (axis - k * (x1 - x0), axis)):
        line.attrib.pop("transform", None)
        line.set("d", f"M {right:.4f} {start:.4f} L {left - 22.72 * k:.4f} {end:.4f}")


def write_page(path):
    root = ET.parse(DRAWINGS / "Fig4_drawing.svg").getroot()
    groups = {g.get("id"): g for g in root.iter(pt.SVG + "g")}
    with pt.style():
        for panel, draw in PANELS.items():
            place = next(e for e in groups[panel] if (e.get("id") or "").startswith("plot"))
            at = list(groups[panel]).index(place)
            groups[panel].remove(place)
            for k, element in enumerate(draw()):
                pt.shift_element(element, PLOTS[panel].get("shift"))
                groups[panel].insert(at + k, element)
        images = {}
        for show in (lambda: cell_images("A"), lambda: cell_images("H"), followed_images):
            try:
                images.update(show())
            except FileNotFoundError as error:
                print(f"not in this repository: {error.filename}")
        for key, (image, words) in images.items():
            groups[key].find(pt.SVG + "image").set(pt.HREF, image)
            if words:
                groups[key].find(pt.SVG + "text").text = words
    for image in (e for e in root.iter(pt.SVG + "image") if not e.get(pt.HREF)):
        image.set(pt.HREF, pt.gray_picture())
    of_panel_D = lambda page, n=3: [e for e in page if e.tag == pt.SVG + "path"][:n]                                  # noqa: E731
    root = ET.fromstring(pl.pack_rows(ET.tostring(root), attach=lambda page: {"D": of_panel_D(page, 1)}))
    zoom_lines(root[0], of_panel_D(root[0]))
    path.write_bytes(pl.set_row_gaps(ET.tostring(root), attach=lambda page: {"D": of_panel_D(page)}))


def main(folder, out):
    data_s.FOLDER = folder
    pt.arial_or_exit()
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    write_page(out / "Fig4-page.svg")
    pt.cut_panels(out / "Fig4-page.svg", lambda panel: out / f"Fig4{'Hprime' if panel == 'H′' else panel}.svg", beside={"D": 3})
    print(f"wrote {out}: Fig4-page.svg and one SVG per panel")


if __name__ == "__main__":
    main(*sys.argv[1:])
