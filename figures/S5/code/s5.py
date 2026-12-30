"""Figure S5: further measurements on E-cadherin loss in the epidermis.

    python3 -B code/s5.py <folder with Data S1 to S10> out        # out/S5-page.svg and one SVG per panel (S5A.svg ... S5E.svg)

The plots are drawn from the paper's Data S10 (Excel) and panel C from images/C/. Every part is put at its place on the page (drawings/layout.json).
The cells in the key of panel D are a drawing (drawings/S5D_key.svg). Sizes and places are in points."""
import itertools
import json
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parent
FIG_DIR = CODE.parent
DRAWINGS = FIG_DIR / "drawings"
IMAGES = FIG_DIR / "images"
STYLING = next((c for c in (CODE / "styling", FIG_DIR.parents[1] / "code" / "styling") if (c / "plot_style.py").is_file()), None)
if STYLING is None:
    sys.exit("code/styling not found: run from a figure folder, or from figures/S5 in the repository")
sys.path.insert(0, str(STYLING))
import matplotlib
matplotlib.use("Agg")
import matplotlib.ticker as ticker
import matplotlib.transforms as mtransforms
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.textpath import TextPath
from scipy import ndimage as ndi
from scipy import stats
from skimage.segmentation import find_boundaries

import data_s
import panel_tools as pt
import plot_style as ps

PAGE = json.loads((DRAWINGS / "layout.json").read_text())
TITLE_PT, KEY_PT, MARK_PT = 8.0, ps.font_pt("legend"), ps.font_pt("significance")
GENOTYPES = {"CTR": "#4878cf", "Ecad-het": ps.BOTANICAL_MARIGOLD, "Ecad-homo": ps.BOTANICAL_TERRA}
SHORT = {"CTR": "CTR", "Ecad-het": "het", "Ecad-homo": "homo"}             # in the images' file
RANDOM_LINE = dict(ps.REF_LINE_KW, zorder=1)


def plot(panel):
    """The figure and axes of a panel's plots with their titles at their distance"""
    part = next(p for p in PAGE["parts"] if p["panel"] == panel)
    f, axes = pt.plot_figure(part)
    for ax, pad in zip(axes, part["title_pads"]):
        ax.set_title("", pad=pad)
        ax._autotitlepos = False
    return f, axes


def groups(ax, values, width=1.0):
    """The mice of each genotype with their mean and SD. width: of the dots' spread and the mean's line in genotypes"""
    for i, (genotype, color) in enumerate(GENOTYPES.items()):
        v = values[genotype]
        mean, sd = v.mean(), v.std(ddof=1)
        ax.plot([i, i], [mean - sd, mean + sd], color=color, lw=ps.ERRORBAR_LW_PT, solid_capstyle="butt", zorder=2)
        ax.scatter(i + width * np.linspace(-0.1, 0.1, len(v)), v, color=color, zorder=3, s=4.2 ** 2, alpha=0.5, edgecolors="white", linewidths=0.3)
        ax.plot([i - 0.24 * width, i + 0.24 * width], [mean, mean], color=color, lw=ps.DATA_LW_PT, solid_capstyle="butt", zorder=4)
    ax.set_xticks(range(3), GENOTYPES)
    ps.angled_xticklabels(ax)


def of_mice(sheet, column):
    """({genotype: one value per mouse}, {pair of genotypes: P}): two-sided Welch's t-tests without adjustment"""
    values = {genotype: t.to_numpy() for genotype, t in data_s.sheet(sheet).groupby("Genotype")[column]}
    return values, {pair: stats.ttest_ind(*(values[g] for g in pair), equal_var=False).pvalue for pair in itertools.combinations(GENOTYPES, 2)}


def highest(values):
    return max(max(v.max(), v.mean() + v.std(ddof=1)) for v in values.values())


def mark(p):
    return ps.stars(p) if p < 0.05 else f"{p:.3f}"


def mark_ink(s):
    size = ps.STAR_PT if "*" in s else MARK_PT
    return size, TextPath((0, 0), s, prop=FontProperties(family="Arial", weight="bold", size=size)).get_extents()


def pair_brackets(ax, y, p, step=None):
    """The tests of the three pairs of genotypes, p = {pair: P}: two brackets side by side at y and the third above them (step pt higher or just
    clear of their marks)"""
    p = [p[pair] for pair in (("CTR", "Ecad-het"), ("Ecad-het", "Ecad-homo"), ("CTR", "Ecad-homo"))]
    per_pt = np.diff(ax.get_ylim())[0] / pt.plot_area(ax)[1]
    if step is None:
        step = ps.STAR_GAP_PT + max(mark_ink(mark(v))[1].height for v in p[:2]) + ps.SIG_GAP_PT + ps.SIG_TICK_PT
    for x0, x1, level, v in ((0, 0.95, y, p[0]), (1.05, 2, y, p[1]), (0, 2, y + step * per_pt, p[2])):
        low = level - ps.SIG_TICK_PT * per_pt
        ax.plot([x0, x0, x1, x1], [low, level, level, low], color="black", lw=ax.spines["left"].get_linewidth(), clip_on=False,
                solid_capstyle="butt", scalex=False, scaley=False)
        size, ink = mark_ink(mark(v))
        over = mtransforms.offset_copy(ax.transData, fig=ax.figure, y=ps.STAR_GAP_PT - ink.y0, units="points")
        ax.text((x0 + x1) / 2, level, mark(v), transform=over, ha="center", va="baseline", fontsize=size, clip_on=False)


# ── Panels A and B ────────────────────────────────────────────────────────────────────────────────────────────────

AB = {"A": ("Change in epidermal thickness, day 3 to day 17 (µm)", "Δ epidermal thickness (µm)", (-6, 15), 5),
      "B": ("Change in basal cell number (nuclei up to 8.5 µm above collagen), day 3 to day 17 (%)", "Δ basal cell number (%)", (-20, 40), 20)}


def change(panel):
    return of_mice(f"fig. S5{panel}", AB[panel][0])


def panel_AB(panel):
    """Each mouse's change in epidermal thickness (A) or in the number of basal cells (B) from day 3 to day 17"""
    _, label, (low, high), step = AB[panel]
    values, p = change(panel)
    f, (ax,) = plot(panel)
    groups(ax, values)
    ax.axhline(0, **RANDOM_LINE)
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylim(low, high)
    ax.yaxis.set_major_locator(ticker.MultipleLocator(step))
    ax.set_ylabel(label)
    per_pt = (high - low) / pt.plot_area(ax)[1]
    pair_brackets(ax, highest(values) + (ps.SIG_GAP_PT + ps.SIG_TICK_PT) * per_pt, p)
    ax.title.set_text("Day 17 vs Day 3")
    ps.standard_axis_ticks(f)
    return f


# ── Panel C ───────────────────────────────────────────────────────────────────────────────────────────────────────

TILE_UM, UM_PER_PX = 100.0, 0.27
OTHER_GRAY = (0.85, 0.85, 0.85)


def edu_colors(footprints):
    """{EDU: number of its color}: EDUs less than 12 um apart get different colors. Each gets the least used one that is free"""
    grown = {e: ndi.binary_dilation(m, iterations=round(6.0 / UM_PER_PX)) for e, m in footprints.items()}
    near = {e: [o for o in grown if o != e and (grown[e] & grown[o]).any()] for e in grown}
    color = {}
    for e in sorted(grown, key=lambda e: (-len(near[e]), e)):
        used = list(color.values())
        free = set(range(len(ps.EDU_COLORS))) - {color.get(o) for o in near[e]}
        color[e] = min(free, key=lambda c: (used.count(c), c))
    return color


def top_view(tiles, genotype, visit):
    """The nuclei seen from above in the colors of their EDUs and gray outside the EDUs. Each has a white line inside its edge"""
    key = next(k for k in tiles if k.startswith(f"{SHORT[genotype]}|") and k.endswith(f"|{visit}|top"))[:-len("top")]
    top = tiles[key + "top"]
    edu_of = np.full(top.max() + 1, -2)
    edu_of[tiles[key + "labels"]] = tiles[key + "column"]
    edu_of[0] = -2
    edu = edu_of[top]                                            # -1: in no EDU, -2: no nucleus
    footprints = {e: edu == e for e in np.unique(edu[edu >= 0])}
    image = np.ones(top.shape + (3,))
    image[edu == -1] = OTHER_GRAY
    for e, c in edu_colors(footprints).items():
        image[footprints[e]] = ps.EDU_COLORS[c]
    image[find_boundaries(top, mode="inner")] = 1.0
    return image


def panel_C():
    size, left, top, gap = 69.0, 12.625, 23.0, 3.0
    c = pt.Canvas(225.625, 178.5)
    c.text(119.125, 8.5, "Top-down view, all epidermal cells", TITLE_PT, ha="center")
    tiles = dict(np.load(IMAGES / "C/tiles.npz", allow_pickle=True))
    for j, genotype in enumerate(GENOTYPES):
        x = left + j * (size + gap)
        c.text(x + size / 2, 20.0, genotype, TITLE_PT, ha="center")
        for i, (visit, day) in enumerate((("0h", "Day 3"), ("2weeks", "Day 17"))):
            y = top + i * (size + gap)
            c.tile(x, y, size, size, top_view(tiles, genotype, visit))
            c.ax.add_patch(Rectangle((x, y), size, size, fill=False, ec="0.6", lw=0.5))
            if j == 0:
                c.text(6.205, y + size / 2, day, TITLE_PT, ha="center", rotation=90)
    y += size
    bar = left + size - ps.SCALE_BAR_INSET_PT
    c.ax.plot([bar - 20 / TILE_UM * size, bar], [y - ps.SCALE_BAR_INSET_PT - ps.SCALE_BAR_PT / 2] * 2, color="black", lw=ps.SCALE_BAR_PT,
              solid_capstyle="butt")
    ps.axis_key(c.ax, {"y": (0.0, -1.0), "x": (1.0, 0.0)}, left, y)
    ps.swatch_key(c.ax, left, 175.5, [([ps.EDU_COLORS[k] for k in (0, 3, 7)], "EDU columns"), ([OTHER_GRAY], "Other cells")], KEY_PT)
    return c.fig


# ── Panel D ───────────────────────────────────────────────────────────────────────────────────────────────────────

def stacking():
    return of_mice("fig. S5D", "Stacking above random, day 17 (% of maximum)")


def panel_D():
    """Stacking of the suprabasal nuclei above random packing at day 17. The key right of the data is a drawing"""
    values, p = stacking()
    values = {genotype: np.sort(v) for genotype, v in values.items()}
    f, (ax,) = plot("D")
    groups(ax, values)
    ax.set_xlim(-0.5, 4.946070878274268)
    ax.set_ylim(-110, 110)
    ax.plot([-0.5, 3.22229], [0, 0], **RANDOM_LINE)
    per_pt = 220 / pt.plot_area(ax)[1]
    pair_brackets(ax, highest(values) + 5.625 * per_pt, p, step=16.875)
    ax.set_yticks(range(-100, 101, 50))
    ax.spines["left"].set_bounds(-100, 110)
    ax.set_ylabel("Stacking above random\n(% of maximum)")
    ax.title.set_text("Day 17")
    ps.standard_axis_ticks(f)
    return f


# ── Panel E ───────────────────────────────────────────────────────────────────────────────────────────────────────

X, Y = "Stacking above random (% of maximum)", "Polarized nuclei in suprabasal layer (%)"


def density(ax, t):
    """The density of each genotype's mice as a tint (Gaussian kernels, Scott's rule) from 5 % of its peak up"""
    x, y = np.meshgrid(np.linspace(*ax.get_xlim(), 240), np.linspace(*ax.get_ylim(), 240))
    for i, (genotype, color) in enumerate(GENOTYPES.items()):
        z = stats.gaussian_kde(t.loc[t["Genotype"] == genotype, [X, Y]].to_numpy().T)(np.vstack([x.ravel(), y.ravel()])).reshape(x.shape)
        tint = LinearSegmentedColormap.from_list("tint", [(*to_rgb(color), 0.0), (*to_rgb(color), 0.4)], N=256)
        ax.contourf(x, y, z / z.max(), levels=np.linspace(0.05, 1.0, 25), cmap=tint, vmin=0.0, vmax=1.0, zorder=0.5 + 0.01 * i, antialiased=True)


def correlation(day):
    """(Spearman's correlation of the 17 mice at day 3 or 17, P). The P comes from random permutations and is read from the sheet of the P values"""
    t = data_s.p_values("fig. S5E")
    test = t[t["Comparison"].str.endswith(f"day {day}")].iloc[0]
    return test["Statistic value"], test["P"]


def panel_E():
    """Stacking against the polarized suprabasal nuclei with one point per mouse"""
    f, axes = plot("E")
    circle = {g: {**ps.OPEN_CIRCLE, "color": c, "markeredgecolor": c, "ls": "none"} for g, c in GENOTYPES.items()}
    for ax, (day, t) in zip(axes, data_s.sheet("fig. S5E").groupby("Day (days after last tamoxifen injection)")):
        rho, p = correlation(day)
        ax.axvline(0, **RANDOM_LINE)
        for genotype in GENOTYPES:
            mice = t[t["Genotype"] == genotype]
            ax.plot(mice[X], mice[Y], zorder=3, **circle[genotype])
        ax.set_xlim(-30, 115)
        ax.set_xticks([0, 50, 100])
        ax.set_ylim(15, 80)
        ax.set_yticks([20, 40, 60, 80])
        ax.title.set_text(f"Day {day}")
        ax.text(0.98, 0.03, f"$\\mathit{{r}}_\\mathit{{s}}$ = {rho:.3f}\nP = {p:.4f}", transform=ax.transAxes, va="bottom",
                ha="right", fontsize=KEY_PT, bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8, edgecolor="#ced4da", lw=0.5), zorder=5)
        density(ax, t)
    axes[0].set_ylabel("Polarized nuclei (%)\nin suprabasal layer")
    axes[0].text(1.1152542372881353, -0.16478342749529193, "Stacking above random\n(% of maximum)", transform=axes[0].transAxes, ha="center",
                 va="top", fontsize=TITLE_PT)
    axes[0].legend(handles=[Line2D([], [], label=g, **circle[g]) for g in GENOTYPES], loc="upper left", ncol=3, columnspacing=1.0,
                   bbox_to_anchor=(0.4716101694915251, -0.3682156308851225), handlelength=1.0, handletextpad=0.5, borderaxespad=0.0, borderpad=0.0,
                   frameon=False)
    ps.standard_axis_ticks(f)
    return f


# ── Page ──────────────────────────────────────────────────────────────────────────────────────────────────────────

PARTS = {("A", "plot"): lambda: panel_AB("A"), ("B", "plot"): lambda: panel_AB("B"), ("C", "images"): panel_C, ("D", "plot"): panel_D,
         ("E", "plots"): panel_E}
KEY_LAYERS = {"colors": 1, "words": 53, "cells": 62}


def write_page(path):
    with pt.style(title_pt=TITLE_PT):
        pt.write_page(path, PAGE, pt.draw_parts(PAGE, PARTS), [("D", DRAWINGS / "S5D_key.svg", KEY_LAYERS)])


def main(folder, out):
    data_s.FOLDER = folder
    pt.arial_or_exit()
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    write_page(out / "S5-page.svg")
    pt.cut_panels(out / "S5-page.svg", lambda panel: out / f"S5{panel}.svg")
    print(f"wrote {out}: S5-page.svg and one SVG per panel")


if __name__ == "__main__":
    main(*sys.argv[1:])
