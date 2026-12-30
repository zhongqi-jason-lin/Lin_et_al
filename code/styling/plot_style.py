"""The look all figures share: type sizes, strokes, colors, the layers' boundaries, matplotlib's settings (apply_prism_style), minor ticks,
significance marks, and the small marks on images (scale bars, axis keys, revisit arrows, color keys). Sizes are in points on the page."""
import itertools
import math
import os
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms
import numpy as np
from matplotlib import font_manager
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Ellipse, Polygon
from matplotlib.textpath import TextPath, TextToPath
from matplotlib.ticker import AutoMinorLocator, Locator, LogLocator, NullLocator

# ── colors ────────────────────────────────────────────────────────────────────────────────────────────────────────

LAYER_COLORS = {"Basal": "#7ecfa0", "Spinous": "#ef4237", "Granular": "#1a5632"}
# bursting modalities: the burst-size gradient of Fig. 1 (#c8e6c9 to #0a3010) at each modality's median burst size (log10)
BASAL_CLUSTER_COLORS = {"low": "#98D19A", "mid": "#368B3A", "high": "#17541D"}
CONTROL_BLUE = "#4878cf"
BOTANICAL_FERN, BOTANICAL_MARIGOLD, BOTANICAL_TERRA, BOTANICAL_CREAM = "#4a7c59", "#f9a620", "#b7472a", "#f5f3ed"
CHANNEL_GREEN = "#008a00"                                        # words that name the green channel
VISIT_GRAY_RAMP, VISIT_HIGHLIGHT = ("#b4b4b4", "#787878", "#3c3c3c"), "#fc5951"              # 0, 12 and 24 h, 7 days
EDU_COLORS = [tuple(0.65 * np.array([int(c[i:i + 2], 16) / 255 for i in (1, 3, 5)]) + 0.35) for c in (
    "#4a7c59", "#b7472a", "#5a8a7a", "#8b7aab", "#7a5a48", "#c9784d", "#7a8c54", "#a05d6b")]
MASK_GRAY = "#484848"                                            # nuclei in the maps of segmented nuclei

# distance from the collagen (um). A boundary belongs to the lower layer
LAYER_BOUNDARIES = {"Basal": (0.0, 8.5), "Spinous": (8.5, 13.5), "Granular": (13.5, None)}

# ── type and strokes ──────────────────────────────────────────────────────────────────────────────────────────────

FONT_PT = {"axis_title": 8.5, "tick": 8, "legend": 7.5, "annotation": 7.5, "panel_title": 8.5, "suptitle": 8.5, "significance": 8}
AXIS_LW_PT, DATA_LW_PT, ERRORBAR_LW_PT, DOT_ERROR_LW_PT = 1.0, 1.18, 1.18, 1.45
ERRORBAR_KW = dict(elinewidth=ERRORBAR_LW_PT, capthick=ERRORBAR_LW_PT, capsize=0.0)
OPEN_CIRCLE = dict(marker="o", markersize=5.5, markeredgewidth=1.0, markerfacecolor="white")                # a mean
LAYER_BORDER_COLOR, LAYER_BORDER_LW, LAYER_BORDER_LINESTYLE = "#6d6e71", 1.0, "--"
REF_LINE_KW = dict(color=LAYER_BORDER_COLOR, linewidth=LAYER_BORDER_LW, linestyle=LAYER_BORDER_LINESTYLE)   # dashed guides
KEY_LINE_PT, KEY_GAP_PT = 7.5, 3.0                               # the line in a key and the gap from it to its words
BAND_ALPHA = 0.20                                                # SD and SEM bands
MINOR_LEN_K, MINOR_W_K = 0.5, 0.75                               # length and width of a minor tick as shares of the major one's


def font_pt(role):
    return FONT_PT[role]


def register_fonts():
    """Make the font files in the folder LIN_FONT_DIR known to matplotlib"""
    if os.environ.get("LIN_FONT_DIR"):
        for f in sorted(Path(os.environ["LIN_FONT_DIR"]).glob("*.tt[fc]")):
            font_manager.fontManager.addfont(str(f))


register_fonts()


def apply_prism_style():
    """Set matplotlib: bold Arial in the sizes of FONT_PT, open axes, ticks outside. Ticks and distances follow the size of the titles"""
    plt.style.use("default")
    k = FONT_PT["axis_title"] / 18
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "Helvetica", "DejaVu Sans"], "font.weight": "bold",
        "font.size": FONT_PT["annotation"], "axes.labelsize": FONT_PT["axis_title"], "figure.labelsize": FONT_PT["axis_title"],
        "axes.titlesize": FONT_PT["panel_title"], "figure.titlesize": FONT_PT["suptitle"], "xtick.labelsize": FONT_PT["tick"],
        "ytick.labelsize": FONT_PT["tick"], "legend.fontsize": FONT_PT["legend"], "legend.title_fontsize": FONT_PT["legend"],
        "axes.labelweight": "bold", "axes.titleweight": "bold", "figure.labelweight": "bold", "figure.titleweight": "bold",
        "mathtext.fontset": "custom", "mathtext.rm": "sans:bold", "mathtext.it": "sans:italic:bold", "mathtext.bf": "sans:bold",
        "mathtext.sf": "sans:bold", "mathtext.cal": "sans:bold",
        "text.color": "#000000", "axes.edgecolor": "#000000", "axes.labelcolor": "#000000", "xtick.color": "#000000", "ytick.color": "#000000",
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": AXIS_LW_PT, "axes.facecolor": "none",
        "axes.titlepad": round(10 * k, 1), "axes.labelpad": round(6 * k, 1), "xtick.direction": "out", "ytick.direction": "out",
        "xtick.major.width": AXIS_LW_PT, "ytick.major.width": AXIS_LW_PT, "xtick.major.size": round(13.1 * k, 1), "ytick.major.size": round(13.1 * k, 1),
        "xtick.minor.size": 0, "ytick.minor.size": 0, "xtick.major.pad": round(4 * k, 1), "ytick.major.pad": round(4 * k, 1),
        "legend.frameon": False, "legend.framealpha": 0, "legend.loc": "upper right", "legend.borderpad": 0.4, "legend.handlelength": 1.5,
        "lines.linewidth": DATA_LW_PT, "lines.markersize": round(6 * k, 1), "scatter.edgecolors": "none", "patch.linewidth": round(0.5 * k, 2), "errorbar.capsize": 0.0,
        "figure.dpi": 150, "savefig.dpi": 300, "savefig.edgecolor": "none", "savefig.transparent": True, "pdf.fonttype": 42, "ps.fonttype": 42})


# ── axes ──────────────────────────────────────────────────────────────────────────────────────────────────────────

class BetweenMajors(Locator):
    """One minor tick midway between the majors and none before the first or after the last one"""

    def __init__(self):
        self.middle = AutoMinorLocator(2)

    def set_axis(self, axis):
        super().set_axis(axis)
        self.middle.set_axis(axis)

    def __call__(self):
        lo, hi = sorted(self.axis.get_view_interval())
        near = 1e-9 * max(1.0, abs(hi - lo))
        majors = [m for m in self.axis.get_majorticklocs() if lo - near <= m <= hi + near]
        return [m for m in self.middle() if min(majors) - near <= m <= max(majors) + near] if len(majors) > 1 else []


def labels_words(axis):
    """Whether the tick labels of an axis are words and not numbers"""
    def number(s):
        try:
            float(s.replace("\u2212", "-").replace(",", "").replace("%", "").replace("$", ""))
            return True
        except ValueError:
            return False
    labels = [t.get_text().strip() for t in axis.get_ticklabels()]
    return not all(number(s) for s in labels if s)


def standard_axis_ticks(fig):
    """Minor ticks on every plot of a figure: midway between the majors of a linear axis, 2 to 9 on a log axis, none where the labels are words"""
    fig.canvas.draw()                                            # there are no tick labels before
    for ax in [a for parent in fig.axes for a in (parent, *parent.child_axes)]:
        if not ax.axison or getattr(ax, "_colorbar", None) is not None:
            continue
        for name, axis in (("x", ax.xaxis), ("y", ax.yaxis)):
            log = axis.get_scale() == "log"
            if not len(axis.get_majorticklocs()) or (not log and axis.get_scale() != "linear") or (log and axis._scale.base != 10):
                continue
            tick = axis.get_major_ticks()[0]
            line = tick.tick1line if tick.tick1line.get_visible() else tick.tick2line
            if not log and (not line.get_visible() or line.get_markersize() <= 0):
                continue
            if not log and labels_words(axis):
                axis.set_minor_locator(NullLocator())
                continue
            axis.set_minor_locator(LogLocator(base=10, subs=tuple(range(2, 10)), numticks=99) if log else BetweenMajors())
            ax.tick_params(axis=name, which="minor", direction="out", length=line.get_markersize() * MINOR_LEN_K,
                           width=line.get_markeredgewidth() * MINOR_W_K, color=line.get_markeredgecolor())


def format_axis_for_prism(ax):
    """The settings' tick lengths and open axes on axes made before them"""
    ax.tick_params(axis="both", which="major", direction="out", length=plt.rcParams["xtick.major.size"], width=plt.rcParams["xtick.major.width"])
    ax.spines[["top", "right"]].set_visible(False)


def angled_xticklabels(ax):
    """Words under an axis at 45 degrees with their right end under the tick"""
    for t in ax.get_xticklabels():
        t.set(rotation=45, horizontalalignment="right", rotation_mode="anchor")


def draw_layer_row(ax, fontsize=None):
    """Over a plot against the distance from the collagen: the layers' names, each over a bar along its layer, and dashed lines at the two boundaries. Names stand at least
    4 pt apart and end 6 pt inside the figure"""
    size = fontsize or plt.rcParams["legend.fontsize"]
    b1, b2 = LAYER_BOUNDARIES["Basal"][1], LAYER_BOUNDARIES["Spinous"][1]
    (low, high), (first, last) = ax.get_xlim(), ax.dataLim.intervalx
    layers = (("basal", max(low, 0.0, float(first)), b1), ("spinous", b1, b2), ("granular", b2, min(high, float(last))))
    over = mtransforms.blended_transform_factory(ax.transData, ax.transAxes)
    for _, a, b in layers:
        ax.plot([a + 0.8, b - 0.8], [1.0, 1.0], transform=mtransforms.offset_copy(over, fig=ax.figure, x=0, y=2.0, units="points"),
                color=plt.rcParams["axes.edgecolor"], lw=1.0, clip_on=False, solid_capstyle="butt", zorder=5, label="_layer_bar")
    font = FontProperties(size=size, weight=plt.rcParams["font.weight"])
    widths = [TextPath((0, 0), name, prop=font).get_extents().width for name, _, _ in layers]
    fig, names = ax.figure, []

    def centers():
        """Each name's center (display px) when the figure is drawn"""
        k = fig.dpi / 72.0
        at = [ax.transData.transform((name.xy[0], 0.0))[0] for name in names]
        w, gap, edge = [v * k for v in widths], 4.0 * k, 6.0 * k
        at[0] = min(at[0], at[1] - w[1] / 2 - gap - w[0] / 2)
        at[2] = max(at[2], at[1] + w[1] / 2 + gap + w[2] / 2)
        shift = min(at[2] + w[2] / 2 - (fig.bbox.x1 - edge), max(at[0] - w[0] / 2 - (fig.bbox.x0 + edge), 0.0))
        return [x - max(shift, 0.0) for x in at]
    for i, (name, a, b) in enumerate(layers):
        names.append(ax.annotate(
            name, xy=((a + b) / 2, 1.0), xycoords=over, xytext=(0, 0), ha="center", va="bottom", fontsize=size, annotation_clip=False,
            textcoords=lambda _, i=i: mtransforms.Bbox.from_bounds(centers()[i], ax.bbox.y1 + 4.5 * fig.dpi / 72.0, 0, 0)))
    for boundary in (b1, b2):
        ax.axvline(boundary, **REF_LINE_KW)


def center_key_dashes(legend):
    """The dashed lines of a key as two equal dashes with a gap in the middle"""
    for line in legend.get_lines():
        _, dashes = line._unscaled_dash_pattern
        if dashes:
            k = line.get_linewidth() if plt.rcParams["lines.scale_dashes"] else 1.0
            x = line.get_xdata()
            on, off = dashes[0] * k, dashes[1] * k
            line.set_linestyle((((on - (float(x[-1] - x[0]) - off) / 2.0) % (sum(dashes) * k)) / k, tuple(dashes)))


# ── significance marks ────────────────────────────────────────────────────────────────────────────────────────────

STAR_PT, SUPERSCRIPT_PT = 17.0, 6.5
SIG_GAP_PT, STAR_GAP_PT, SIG_TICK_PT = 2.0, 1.5, 2.0             # from the data to a bracket, from it to its mark, its end ticks


def stars(p):
    """* P < 0.05, ** < 0.01, *** < 0.001, **** < 0.0001, 'ns' otherwise"""
    return "ns" if p >= 0.05 else "*" if p >= 0.01 else "**" if p >= 0.001 else "***" if p >= 1e-4 else "****"


def marks_reach(ax, x):
    """How far (pt) the markers, lines and error bars at x reach right of it"""
    reach = [0.0]
    for line in ax.lines:
        if np.any(np.isclose(np.asarray(line.get_xdata(), float), x)):
            if line.get_marker() not in (None, "None", "none", ""):
                reach.append(line.get_markersize() / 2 + line.get_markeredgewidth() / 2)
            if line.get_linestyle() not in ("None", "none", ""):
                reach.append(line.get_linewidth() / 2)
    for bars in ax.collections:
        if hasattr(bars, "get_segments") and any(len(s) and np.any(np.isclose(np.asarray(s)[:, 0], x)) for s in bars.get_segments()):
            reach.append(max(np.atleast_1d(bars.get_linewidths())) / 2)
    return max(reach)


def sig_bracket(ax, mark, mode="condition"):
    """A bracket and its mark. mode "condition": beside the last means of two lines with the mark turned upright. "pair": over two groups at x = 0
    and 1.
    Returns the mark"""
    size = STAR_PT if set(mark) == {"*"} else FONT_PT["significance"]
    ink = TextPath((0, 0), mark, prop=FontProperties(family=plt.rcParams["font.family"], weight="bold", size=size)).get_extents()
    f = ax.figure
    f.canvas.draw()
    to_pt = lambda x, y: ax.transData.transform((x, y)) * 72 / f.dpi                             # noqa: E731
    to_data = lambda x, y: ax.transData.inverted().transform(np.array([x, y]) * f.dpi / 72)      # noqa: E731
    line = dict(color=ax.spines["left"].get_edgecolor(), lw=ax.spines["left"].get_linewidth(), clip_on=False, solid_capstyle="butt", scalex=False,
                scaley=False)
    text = dict(va="baseline", fontsize=size, weight="bold", color=line["color"], clip_on=False)
    if mode == "pair":
        drawn = f.canvas.get_renderer()
        top = max(a.get_window_extent(drawn).y1 * 72 / f.dpi for a in [*ax.lines, *ax.collections]) + SIG_GAP_PT + SIG_TICK_PT
        y, low = to_data(0.0, top)[1], to_data(0.0, top - SIG_TICK_PT)[1]
        ax.plot([0, 0, 1, 1], [low, y, y, low], **line)
        above = mtransforms.offset_copy(ax.transData, fig=f, x=0.0, y=STAR_GAP_PT - ink.y0, units="points")
        return ax.text(0.5, y, mark, transform=above, ha="center", **text)
    means = [v for v in ax.lines if len(v.get_xdata()) >= 3 and v.get_linestyle() not in ("None", "none", "")]
    last = max(float(np.max(v.get_xdata())) for v in means)
    x = to_pt(last, 0)[0] + marks_reach(ax, last) + SIG_GAP_PT
    ends = [to_pt(last, y)[1] for y in sorted(float(v.get_ydata()[-1]) for v in means)]
    (right, y0), (_, y1), (left, _) = to_data(x, ends[0]), to_data(x, ends[1]), to_data(x - SIG_TICK_PT, ends[0])
    ax.plot([left, right, right, left], [y0, y0, y1, y1], **line)
    beside = mtransforms.offset_copy(ax.transData, fig=f, x=STAR_GAP_PT + ink.y1, y=-(ink.x0 + ink.x1) / 2, units="points")
    return ax.text(right, (y0 + y1) / 2, mark, transform=beside, ha="left", rotation=90, rotation_mode="anchor", **text)


# ── marks on images drawn on axes in pt with y down ──────────────────────────────────────────────────────────────

SCALE_BAR_INSET_PT, SCALE_BAR_PT = 3.0, 1.5                      # from the image's right and bottom edges, the bar's stroke
AXIS_KEY_LINE_GAP_PT = 1.5                                       # a dashed line in the image stops this far short of the axis key
REVISIT_ARROW_LEN_PT, REVISIT_ARROW_GAP_PT = 8.3, 11.5           # the arrow, and the gap between the images it needs


def draw_revisit_arrow(ax, x_left, x_right, y, zorder=None):
    """An arrow from an image to the same field at the next visit in the middle of the gap between them"""
    if x_right - x_left < REVISIT_ARROW_GAP_PT - 1e-6:
        raise ValueError(f"the gap of {x_right - x_left:.3f} pt is too narrow for the arrow")
    tail, tip = ((x_left + x_right + d * REVISIT_ARROW_LEN_PT) / 2 for d in (-1, 1))
    order = {} if zorder is None else {"zorder": zorder}
    ax.plot([tail, tip - 3.0 + 0.05], [y, y], color="black", lw=1.0, solid_capstyle="butt", **order)
    ax.add_patch(Polygon([(tip - 3.0, y - 1.5), (tip, y), (tip - 3.0, y + 1.5)], closed=True, fc="black", ec="none", **order))


def view_axis_dirs(elevation, azimuth):
    """The directions on the page (x right, y down) of the axes of a 3D plot of matplotlib"""
    e, a = np.radians(elevation), np.radians(azimuth)
    right, up = np.array([-np.sin(a), np.cos(a), 0.0]), np.array([-np.cos(a) * np.sin(e), -np.sin(a) * np.sin(e), np.cos(e)])
    return {k: (float(v @ right), -float(v @ up)) for k, v in zip("xyz", np.eye(3))}


def axis_key_parts(arms, x0, y1, arm=6.5, side={}, lw=1.2):
    """An axis key 2.5 pt inside the bottom left corner (x0, y1) of an image. arms: {letter: direction}. side: {letter: "above" or "right" of its
    arm's tip}. The others stand beyond the tip. Returns [(letter, (x, y of the corner, x, y of the tip), (x, y of the letter))] and the key's box"""
    gap, inset, tips, boxes = 0.6, 2.5, {}, []
    font = FontProperties(family="Arial", weight="bold", size=FONT_PT["annotation"])
    for letter, (dx, dy) in arms.items():
        tx, ty, length = arm * dx, arm * dy, max(np.hypot(dx, dy), 1e-9)
        ink = TextPath((0, 0), letter, prop=font).get_extents()
        h = ink.y1 - ink.y0
        if side.get(letter) == "above":
            cx, cy = tx, ty - gap - h / 2 - lw / 2
        elif side.get(letter) == "right":
            cx, cy = tx + gap + ink.width / 2 + lw / 2, ty
        else:
            cx, cy = tx + (gap + ink.width / 2) * dx / length, ty + (gap + h / 2) * dy / length
        tips[letter] = (tx, ty, cx, cy + (ink.y1 + ink.y0) / 2)
        boxes += [(min(0, tx) - lw / 2, min(0, ty) - lw / 2, max(0, tx) + lw / 2, max(0, ty) + lw / 2),
                  (cx - ink.width / 2, cy - h / 2, cx + ink.width / 2, cy + h / 2)]
    left, top, right, bottom = min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)
    ox, oy = x0 + inset - left, y1 - inset - bottom
    parts = [(letter, (ox, oy, ox + tx, oy + ty), (ox + cx, oy + cy)) for letter, (tx, ty, cx, cy) in tips.items()]
    return parts, (ox + left, oy + top, ox + right, oy + bottom)


def axis_key(ax, arms, x0, y1, arm=6.5, side={}, color="black", lw=1.2):
    """Draw an axis key (axis_key_parts): the two arms with the widest angle between them as one line and a third one from their corner. Returns its
    box"""
    parts, box = axis_key_parts(arms, x0, y1, arm, side, lw)
    ox, oy = parts[0][1][:2]
    tips = [p[1][2:] for p in parts]

    def angle(pair):
        a, b = (math.atan2(tips[i][1] - oy, tips[i][0] - ox) for i in pair)
        return min(abs(a - b) % (2 * math.pi), 2 * math.pi - abs(a - b) % (2 * math.pi))
    i, j = max(itertools.combinations(range(len(tips)), 2), key=angle)
    lines = [[tips[i], (ox, oy), tips[j]]]
    for k in set(range(len(tips))) - {i, j}:
        (tx, ty), n = tips[k], math.hypot(tips[k][0] - ox, tips[k][1] - oy)
        lines.append([(ox - (tx - ox) / n * lw / 2, oy - (ty - oy) / n * lw / 2), (tx, ty)])
    for line in lines:
        ax.plot(*zip(*line), color=color, lw=lw, solid_capstyle="butt", solid_joinstyle="miter", zorder=8)
    for letter, _, (x, y) in parts:
        ax.text(x, y, letter, color=color, fontsize=FONT_PT["annotation"], family="Arial", weight="bold", ha="center", va="baseline", zorder=8)
    return box


def swatch_key(ax, x, baseline, entries, fontsize):
    """A key on one line: entries = [(colors, word)] with one oval per color"""
    h = 0.72 * fontsize
    w = 1.35 * h
    font = FontProperties(family=plt.rcParams["font.family"], weight="bold", size=fontsize)
    for colors, word in entries:
        for k, color in enumerate(colors):
            ax.add_patch(Ellipse((x + k * (w + 0.6) + w / 2, baseline - h / 2), w, h, fc=color, ec="none"))
        x += len(colors) * w + (len(colors) - 1) * 0.6 + 3.0
        ax.text(x, baseline, word, fontsize=fontsize, weight="bold", ha="left", va="baseline")
        x += TextToPath().get_text_width_height_descent(word, font, ismath=False)[0] + 8.0
