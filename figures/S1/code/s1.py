"""Figure S1: the image analysis and how well it finds nuclei and transcription sites.

    python3 -B code/s1.py <folder with Data S1 to S10> out        # out/S1-page.svg and one SVG per panel (S1A.svg ... S1E.svg)

The plots are drawn from the paper's Data S6 (Excel) and put at their places on the page (drawings/layout.json). Panel A and the icons of panels C,
D and E are drawings (drawings/S1<panel>_drawing.svg). Sizes and places are in points."""
import json
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parent
FIG_DIR = CODE.parent
DRAWINGS = FIG_DIR / "drawings"
STYLING = next((c for c in (CODE / "styling", FIG_DIR.parents[1] / "code" / "styling") if (c / "plot_style.py").is_file()), None)
if STYLING is None:
    sys.exit("code/styling not found: run from a figure folder, or from figures/S1 in the repository")
sys.path.insert(0, str(STYLING))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Ellipse, Patch, Rectangle
from scipy.optimize import brentq

import data_s
import panel_tools as pt
import plot_style as ps

PAGE = json.loads((DRAWINGS / "layout.json").read_text())
TITLE_PT, KEY_PT = 8.0, ps.font_pt("legend")
NUCLEUS, NUCLEUS_RIM, BY_HAND = "#c08aa8", "#9a6585", "#5B6070"
STACKS = {"native": ("Native", ps.BOTANICAL_TERRA), "downsampled": ("Down-sampled", "#5a8a7a")}


def plot(panel):
    """The figure and axes of a panel's plot"""
    part = next(p for p in PAGE["parts"] if p["panel"] == panel)
    f, (ax,) = pt.plot_figure(part)
    return f, ax


# ── Panel B: annotated and segmented nuclei ───────────────────────────────────────────────────────────────────────

def overlap(r1, r2, d):
    """Area that two circles with their centers d apart share"""
    a = r1 ** 2 * np.arccos((d ** 2 + r1 ** 2 - r2 ** 2) / (2 * d * r1)) + r2 ** 2 * np.arccos((d ** 2 + r2 ** 2 - r1 ** 2) / (2 * d * r2))
    return a - 0.5 * np.sqrt((-d + r1 + r2) * (d + r1 - r2) * (d - r1 + r2) * (d + r1 + r2))


def panel_B():
    """Circles and overlap to scale"""
    t = data_s.sheet("fig. S1B stacks")
    n = {"eligible": t["Annotated nuclei, eligible (count)"].sum(), "retained": t["Segmented nuclei kept for analysis (count)"].sum(),
         "matched": t["Matched pairs (count)"].sum()}
    c = pt.Canvas(*next(p for p in PAGE["parts"] if p["panel"] == "B")["size"])
    c.ax.set_ylim(0, c.h)                                        # y up
    middle, r = c.w / 2, 42.1266579
    r_hand, r_segmented = r * np.sqrt(n["eligible"] / n["retained"]), r
    d = brentq(lambda d: overlap(r_hand, r_segmented, d) - np.pi * r ** 2 * n["matched"] / n["retained"], r_segmented - r_hand + 1e-9, r_segmented + r_hand - 1e-9)
    rows = 119.74, 111.0861538
    c.ax.add_patch(Ellipse((28.5096815, rows[1]), 8.6538462, 6.4615385, facecolor=NUCLEUS, edgecolor=NUCLEUS_RIM, lw=1.1))
    c.ax.plot([28.5096815], [rows[0]], marker="x", markersize=6.3462, markeredgewidth=1.5, color=BY_HAND, ls="none")
    y = 61.4594959
    for cx, radius, color, edge in ((middle - d / 2, r_hand, BY_HAND, BY_HAND), (middle + d / 2, r_segmented, NUCLEUS, NUCLEUS_RIM)):
        c.ax.add_patch(Circle((cx, y), radius, facecolor=color, alpha=0.45, edgecolor=edge, lw=0.6))
    c.text(middle, c.h - 3, "Nucleus matching", TITLE_PT, ha="center", va="top")
    for row, word in zip(rows, ("Manual annotation", "Segmentation")):
        c.text(34.855835, row, word, KEY_PT, va="center")
    c.ax.text(middle, y, f"{n['matched']:,} matched\n({100 * n['matched'] / n['eligible']:.1f}% of\nannotated)", fontsize=KEY_PT, ha="center", va="center",
              linespacing=1.15)
    return c.fig


# ── Panel C: distance between annotation and nucleus center ───────────────────────────────────────────────────────

MEDIAN = 0.828822                                       # of the distances (um): the only drawn value of fig. S1 that Data S6 does not hold


def panel_C():
    f, ax = plot("C")
    t = data_s.sheet("fig. S1C")
    ax.hist(t["Bin start (µm)"], bins=[*t["Bin start (µm)"], t["Bin end (µm)"].max()], weights=t["Matched pairs (count)"], color=ps.BOTANICAL_TERRA, edgecolor="white", linewidth=0.3, alpha=0.85, zorder=2)
    ax.axvline(MEDIAN, color="black", ls="--", lw=ps.DATA_LW_PT, zorder=3, label="Median")
    ax.set_xlim(0, 4.5)
    ax.set_ylim(0, 3000)
    ax.set_xticks(range(5))
    ax.set_yticks(range(0, 3001, 500))
    ax.set_xlabel("3D centroid distance (µm)")
    ax.set_ylabel("Matched pairs")
    ax.set_title("Centroid distance")
    ps.center_key_dashes(ax.legend(loc="upper right", handlelength=ps.KEY_LINE_PT / KEY_PT, handletextpad=ps.KEY_GAP_PT / KEY_PT,
                                   borderaxespad=0.1, borderpad=0.2))
    ps.standard_axis_ticks(f)
    return f


# ── Panel D: settings of the transcription-site detector ──────────────────────────────────────────────────────────

SCORE_COLORS = LinearSegmentedColormap.from_list("scores", ["#1a2a1e", "#2d5040", ps.BOTANICAL_FERN, "#5a8a7a", ps.BOTANICAL_CREAM, ps.BOTANICAL_MARIGOLD])


def panel_D():
    """Harmonic mean of precision and recall (each the mean of 16 image stacks). Outlined: the settings used"""
    f, ax = plot("D")
    scores = data_s.sheet("fig. S1D").pivot(index="Minimum bright neighbors N (voxels)", columns="Null cutoff quantile Q", values="Harmonic score (%)")
    q, n, best = scores.columns.to_numpy(), scores.index.to_numpy(), scores.to_numpy().max()
    cells = ax.pcolormesh(q, n, scores, cmap=SCORE_COLORS, vmin=80, vmax=best, shading="nearest", edgecolors="face", lw=0.3, antialiased=False)
    bar = f.colorbar(cells, cax=ax.inset_axes([1.04, 0.075, 0.05, 0.85]))
    ticks = np.arange(80, best, 2)
    bar.set_ticks(ticks, labels=["≤80"] + [f"{t:g}" for t in ticks[1:]])
    bar.set_label("Harmonic score (%)", labelpad=2.969994)
    bar.ax.tick_params(length=0.5 * plt.rcParams["ytick.major.size"])
    bar.outline.set_linewidth(plt.rcParams["axes.linewidth"])
    settings = []
    for name, least, dash in (("Snapshot", 20, "-"), ("Time-lapse", 16, (0, (2.0, 1.2)))):
        look = dict(facecolor="none", edgecolor="black", linewidth=1.1, linestyle=dash)
        ax.add_patch(Rectangle((0.99 - 0.0025, least - 1), 0.005, 2, zorder=4, **look))
        settings.append(Patch(label=f"{name} (Q = 0.99, N ≥ {least})", **look))
    ax.legend(handles=settings, loc="lower left", bbox_to_anchor=(0, 1), frameon=False, handlelength=1, handleheight=1, handletextpad=0.4,
              borderaxespad=0, borderpad=0, bbox_transform=mtransforms.offset_copy(ax.transAxes, fig=f, y=4, units="points"))
    ax.set_xticks([0.90, 0.93, 0.96, 0.99])
    ax.xaxis.set_major_formatter("{x:.2f}")
    ax.set_yticks(range(4, 45, 8))
    ax.set_xlabel("Null cutoff quantile (Q)", labelpad=5.7)
    ax.set_ylabel("Min neighbors (N)")
    ax.xaxis.label.set_x(0.4048706240487063)                     # title and icon together are centered on the axis
    ax.yaxis.label.set_y(0.42792022792022794)
    ps.standard_axis_ticks(f)
    return f


# ── Panel E: agreement of the calls with the manual ones ──────────────────────────────────────────────────────────

def panel_E():
    """Mean and SD of 8 image stacks. Dots: stacks"""
    f, ax = plot("E")
    t = data_s.sheet("fig. S1E stacks")
    rng = np.random.default_rng(42)                              # the dots' order across a bar
    look = dict(alpha=0.85, zorder=3)
    for i, measure in enumerate(("Precision", "Recall", "F1")):
        for x, (kind, (_, color)) in zip((i - 0.175, i + 0.175), STACKS.items()):
            v = t.loc[t["Series"] == kind, f"{measure} (%)"]
            ax.bar(x, v.mean(), width=0.35, color=color, alpha=0.45, edgecolor=color, lw=0.6, zorder=2)
            ax.scatter(x + rng.permutation(np.linspace(-0.14, 0.14, len(v))), v, s=10, color=color, edgecolors="white", linewidths=0.3, **look)
            ax.errorbar(x, v.mean(), yerr=v.std(), fmt="none", color="black", ecolor="black", zorder=4, **ps.ERRORBAR_KW)
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylim(0, 105)
    ax.set_xticks(range(3), ["Precision", "Recall", "F1"])
    ps.angled_xticklabels(ax)
    ax.set_yticks(range(0, 101, 20))
    ax.set_ylabel("Score (%)")
    ax.legend(handles=[Line2D([], [], marker="o", ls="none", markersize=10 ** 0.5, markerfacecolor=color, alpha=0.85, markeredgecolor="white",
                              markeredgewidth=0.3, label=name) for name, color in STACKS.values()],
              loc="upper left", bbox_to_anchor=(1, 1), handletextpad=0.2, borderaxespad=0, borderpad=0.2, labelspacing=0.3)
    ps.standard_axis_ticks(f)
    return f


# ── Page ──────────────────────────────────────────────────────────────────────────────────────────────────────────

PARTS = {("B", "venn"): panel_B, ("C", "plot"): panel_C, ("D", "plot"): panel_D, ("E", "plot"): panel_E}


def write_page(path):
    with pt.style(title_pt=TITLE_PT):
        pt.write_page(path, PAGE, pt.draw_parts(PAGE, PARTS), [(panel, DRAWINGS / f"S1{panel}_drawing.svg", place)
                                                               for panel, place in (("A", 0), ("C", 53), ("D", 452), ("E", 80))])


def main(folder, out):
    data_s.FOLDER = folder
    pt.arial_or_exit()
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    write_page(out / "S1-page.svg")
    pt.cut_panels(out / "S1-page.svg", lambda panel: out / f"S1{panel}.svg")
    print(f"wrote {out}: S1-page.svg and one SVG per panel")


if __name__ == "__main__":
    main(*sys.argv[1:])
