"""Figure 1.

    python3 -B code/fig1.py <folder with Data S1 to S10> out        # out/Fig1-page.svg and one SVG per panel (Fig1A.svg ... Fig1I.svg)

The plots are drawn from the paper's Data S1 (Excel) and put at their places on the page (drawings/layout.json). Panels A, B and F are
drawings and images (drawings/Fig1<panel>_drawing.svg). Sizes and places are in points."""
import json
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parent
FIG_DIR = CODE.parent
DRAWINGS = FIG_DIR / "drawings"
STYLING = next((c for c in (CODE / "styling", FIG_DIR.parents[1] / "code" / "styling") if (c / "plot_style.py").is_file()), None)
if STYLING is None:
    sys.exit("code/styling not found: run from a figure folder, or from figures/Fig1 in the repository")
sys.path.insert(0, str(STYLING))
import matplotlib
matplotlib.use("Agg")
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.transforms import blended_transform_factory, offset_copy
from scipy import stats

import data_s
import panel_tools as pt
import plot_style as ps
from plot_templates import density_scatter

PAGE = json.loads((DRAWINGS / "layout.json").read_text())
TITLE_PT, KEY_PT = ps.font_pt("suptitle"), ps.font_pt("legend")
CLASSES = ("low", "mid", "high")                                 # burst classes
DOT = 25 * (1.207 / 2.5) ** 2                                    # area of a cell's dot
SIZE = "Cumulative burst size (a.u.·min)"


def plot(panel):
    return pt.plot_figure(next(p for p in PAGE["parts"] if p["panel"] == panel))


def words(f, x, y, s, size, ha="center"):
    """Text at a place on a figure (pt from its top left corner)"""
    w, h = (v * 72 for v in f.get_size_inches())
    f.text(x / w, 1 - y / h, s, ha=ha, va="baseline", fontsize=size)


# ── Panel C ───────────────────────────────────────────────────────────────────────────────────────────────────────

def panel_C():
    """Every ever-active cell"""
    f, (ax,) = plot("C")
    t = data_s.sheet("Fig. 1C").sort_values(SIZE)
    ax.scatter(t["Distance from collagen (µm)"], t[SIZE], c="#1a1a1a", alpha=0.6, s=DOT, linewidths=0, clip_on=False)
    ax.set_yscale("log")
    ax.set_xlim(0, 25)
    ax.set_ylim(34.30452056, 229020.30003)
    ax.set_xticks(range(0, 26, 5))
    ps.draw_layer_row(ax)
    ax.set_xlabel("Distance from collagen (µm)")
    ax.set_ylabel("Cumulative burst size (a.u.·min)")
    ps.standard_axis_ticks(f)
    return f


# ── Panel D ───────────────────────────────────────────────────────────────────────────────────────────────────────

def panel_D():
    """Fold change along the basal stem cell layer from its bottom on a log2 axis"""
    f, (ax,) = plot("D")
    t = data_s.sheet("Fig. 1D")
    x = t["Window center, position along the basal stem cell layer (0 = bottom, 1 = delamination)"]
    lines = {"Live imaging (burst size)": ("Live imaging, cumulative burst size (log2 fold change from first window)", dict(solid_capstyle="butt")),
             "scRNA-seq (mRNA)": ("scRNA-seq, Krt10 mRNA (log2 fold change from first window)", dict(ls=(0, (3.0, 2.0)), dash_capstyle="butt"))}
    for column, look in lines.values():
        ax.plot(x, 2 ** t[column], color="black", lw=ps.DATA_LW_PT, zorder=3, **look)
    ax.set_yscale("log", base=2)
    ax.set_xlim(0, 1)
    ax.set_ylim(2 ** t[[c for c, _ in lines.values()]].min().min() * 2 ** -0.25, 32)
    ax.set_xticks([])
    ax.set_yticks([1, 2, 4, 8, 16, 32], ["1", "2", "4", "8", "16", "32"])
    ax.set_xlabel("Differentiation and delamination")
    ax.set_ylabel("Fold change from the\nbottom of the layer")
    below = offset_copy(ax.transAxes, fig=f, y=-4, units="points")
    ax.annotate("", (1, 0), (0, 0), xycoords=below, textcoords=below, annotation_clip=False,
                arrowprops=dict(arrowstyle="-|>,head_width=0.18,head_length=0.35", color="black", lw=1.0, shrinkA=0, shrinkB=0))
    on, off = 3.0, 2.0
    in_key = [Line2D([], [], color="black", lw=ps.DATA_LW_PT, solid_capstyle="butt"),
              Line2D([], [], color="black", lw=ps.DATA_LW_PT, ls=(on + off / 2 - ps.KEY_LINE_PT / 2 / ps.DATA_LW_PT, (on, off)), dash_capstyle="butt")]
    ax.legend(in_key, lines, loc="upper left", bbox_to_anchor=(0, 1), bbox_transform=offset_copy(ax.transAxes, fig=f, x=3.5, y=2.64, units="points"),
              frameon=False, fontsize=KEY_PT, handlelength=ps.KEY_LINE_PT / KEY_PT, handletextpad=ps.KEY_GAP_PT / KEY_PT, borderaxespad=0, borderpad=0,
              labelspacing=0.2)
    words(f, 124.447, 46.710789, "Basal stem cell layer", TITLE_PT)
    ps.standard_axis_ticks(f)
    return f


# ── Panel E ───────────────────────────────────────────────────────────────────────────────────────────────────────

E_MEASURES = (("Mean burst amplitude (a.u.)", "Burst amplitude\n(a.u.)", (0, 800), (0, 400, 800)),
              ("Total burst duration (min)", "Total duration\n(min)", (0, 190), (0, 60, 120, 180)),
              ("Burst frequency (bursts/h)", "Burst frequency\n(bursts/h)", (0.3243243243243243, 3.243243243243243), (1, 2, 3)))


def size_and(measure):
    """(measure, cumulative burst size, their Spearman correlation and its P) of all ever-active cells"""
    t = data_s.sheet("Fig. 1E cells")
    t = t.assign(number=t["Cell ID"].str.extract(r"(\d+)$", expand=False).astype(int)).sort_values(["Mouse", "number"])          # later dots lie on top
    x, size = t[measure].to_numpy(), t[SIZE].to_numpy()
    return x, size, *stats.spearmanr(x, size)


def panel_E():
    f, axes = plot("E")
    f.set_dpi(300)
    for ax, (measure, name, xlim, ticks) in zip(axes, E_MEASURES):
        x, size, r, p = size_and(measure)
        density_scatter(ax, x, size, DOT, log=True)
        ax.set_yscale("log")
        ax.text(0.98, 0.05, f"$r_s$ = {r:.3f}\n" + ("P < 0.0001" if p < 1e-4 else f"P = {p:.4f}"), transform=ax.transAxes, va="bottom", ha="right",
                fontsize=ps.font_pt("annotation"), zorder=5,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8, edgecolor="#ced4da", linewidth=0.5))
        ax.set_xlim(*xlim)
        ax.set_ylim(25.286619655136107, 264026.7638622219)
        ax.set_xticks(ticks)
        ax.set_xlabel(name)
        ax.xaxis.label.__class__ = pt.CenteredLines
        if ax is axes[0]:
            ax.set_ylabel("Cumulative burst size\n(a.u.·min)", linespacing=1.0)
            ax.yaxis.label.__class__ = pt.CenteredLines
        else:
            ax.tick_params(labelleft=False)
    words(f, 165.888087, 6.715954, "All epidermal cells", TITLE_PT)
    ps.standard_axis_ticks(f)
    return f


# ── Panel G ───────────────────────────────────────────────────────────────────────────────────────────────────────

def class_shares():
    """Percent of each mouse's ever-active basal cells in each burst class"""
    return data_s.sheet("Fig. 1G mice").pivot(index="Mouse", columns="Modality", values="Share of ever-active basal cells (%)")


def panel_G():
    """Mean and SD of the mice. Dots: mice"""
    f, (ax,) = plot("G")
    shares = class_shares()
    ax.set_xlim(-0.6, 2.6)
    ax.set_ylim(0, 90)
    spread = 3.425 * 3.2 / pt.plot_area(ax)[0]
    for i, name in enumerate(CLASSES):
        v, color = shares[name].to_numpy(), ps.BASAL_CLUSTER_COLORS[name]
        ax.errorbar([i], [v.mean()], yerr=[v.std(ddof=1)], fmt="none", ecolor=color, zorder=3, **ps.ERRORBAR_KW)
        ax.plot([i], [v.mean()], ls="none", color=color, zorder=4, **{**ps.OPEN_CIRCLE, "markeredgecolor": color})
        ax.scatter(i + np.linspace(-spread, spread, len(v)), v, s=8, color=color, alpha=0.6, edgecolors="white", linewidths=0.5, zorder=5, clip_on=False)
    ax.set_xticks(range(3), [name.capitalize() for name in CLASSES], rotation=45, ha="right", rotation_mode="anchor")
    ax.set_yticks([0, 20, 40, 60, 80, 90], ["0", "20", "40", "60", "80", "100"])
    ax.set_ylabel("Ever-active cells (%)")
    ax.set_title("Basal stem\ncell layer", pad=3.58, linespacing=1.0)
    ps.standard_axis_ticks(f)
    line = ax.spines["left"]                                     # the axis is cut between 80 and 100
    line.set_bounds(0, 83)
    at = dict(transform=blended_transform_factory(ax.transAxes, ax.transData), clip_on=False, zorder=line.get_zorder())
    ax.add_line(Line2D([0, 0], [87, 90], color="black", lw=line.get_linewidth(), solid_capstyle="butt", **at))
    ax.plot([0, 0], [83, 87], ls="none", marker=[(-1, -2 / 3), (1, 2 / 3)], markersize=4.8, mec="black", mew=line.get_linewidth(), **at)
    ax.set_yticks([10, 30, 50, 70], minor=True)
    return f


# ── Panel H ───────────────────────────────────────────────────────────────────────────────────────────────────────

BURST_COLORS = LinearSegmentedColormap.from_list("bursts", ["#c8e6c9", "#81c784", "#388e3c", "#1b5e20", "#0a3010"]).with_extremes(under="#ffffff")


def panel_H():
    """Bursts of the basal cells over 180 min in the order of the sheet (hierarchical clustering). Colors: percentile among all amplitudes shown"""
    f, axes = plot("H")
    t = data_s.sheet("Fig. 1H").set_index(["Row from top (1 = top)", "Frame in analysis window (0-36)"])
    for ax, name in zip(axes, CLASSES):
        percentile = t.loc[t["Modality"] == name, "Amplitude percentile, all three modalities (%)"].unstack().to_numpy() / 100
        cells = ax.pcolormesh(np.linspace(0, 180, percentile.shape[1] + 1), np.arange(len(percentile) + 1), np.nan_to_num(percentile, nan=-1),
                              cmap=BURST_COLORS, vmin=0, vmax=1)
        ax.set_xlim(0, 180)
        ax.set_ylim(len(percentile), 0)
        ax.set_xticks([0, 60, 120, 180])
        ax.set_yticks([])
        ax.set_title(name.capitalize())
    axes[0].set_ylabel("Cells")
    axes[1].set_xlabel("Time (min)")
    bar = f.colorbar(cells, cax=axes[3], extend="min")
    bar.set_ticks([0, 0.25, 0.5, 0.75, 1], labels=["0", "25", "50", "75", "100th"])
    axes[3].yaxis.set_ticks_position("left")
    axes[3].yaxis.set_label_position("left")
    bar.set_label("Amplitude percentile")
    axes[3].yaxis.set_label_coords(*next(p for p in PAGE["parts"] if p["panel"] == "H")["y_titles"][3])
    words(f, 236.45648, 7.47664, "Basal stem cell layer", TITLE_PT)
    ps.standard_axis_ticks(f)
    return f


# ── Panel I ───────────────────────────────────────────────────────────────────────────────────────────────────────

def burst_amplitudes():
    """{group: amplitudes (a.u.) of all bursts of its cells}: the basal classes and the spinous cells"""
    return {group.split()[-1]: t["Burst amplitude (a.u.)"].to_numpy() for group, t in data_s.sheet("Fig. 1I bursts").groupby("Group")}


def panel_I():
    """Densities (Gaussian kernels) and, below, the range from the lowest to the 98th percentile"""
    f, (ax, ranges) = plot("I")
    bursts = burst_amplitudes()
    colors = {**ps.BASAL_CLUSTER_COLORS, "spinous": ps.LAYER_COLORS["Spinous"]}
    x = np.linspace(0, max(800.0, 1.05 * max(v.max() for v in bursts.values())), 512)
    for name in ("spinous", "high", "mid", "low"):
        ax.plot(x, stats.gaussian_kde(bursts[name])(x), color=colors[name], lw=ps.DATA_LW_PT, ls="--" if name == "spinous" else "-", label=name.capitalize())
    for i, name in enumerate(("low", "mid", "high", "spinous")):
        low, high = np.percentile(bursts[name], [0, 98])
        ranges.plot([low, high], [-i, -i], color=colors[name], lw=ps.DATA_LW_PT, ls="--" if name == "spinous" else "-", solid_capstyle="butt")
        ranges.plot([high], [-i], marker="|", ms=3.6, mew=0.83, color=colors[name], ls="none")
    for a in (ax, ranges):
        a.set_xlim(-15, 830)
        a.set_xticks(range(0, 801, 200))
    ax.tick_params(labelbottom=False)
    ax.set_ylim(-0.0010217910898278324, 0.02145761288638448)
    ax.set_yticks([0, 0.005, 0.010, 0.015])
    ax.set_ylabel("Density")
    ps.center_key_dashes(ax.legend(loc="lower left", bbox_to_anchor=(0.5006704311247377, 0.6355170938764766), bbox_transform=f.transFigure, borderaxespad=0,
                                   handlelength=ps.KEY_LINE_PT / KEY_PT, handletextpad=ps.KEY_GAP_PT / KEY_PT))
    ranges.set_ylim(-3.8, 0.8)
    ranges.set_yticks([])
    ranges.spines["left"].set_visible(False)
    ranges.set_xlabel("Burst amplitude (a.u.)")
    ranges.set_ylabel("Dynamic\nrange", rotation=0, ha="center", va="center", multialignment="center")
    ranges.yaxis.label.__class__ = pt.CenteredLines
    w, h = (v * 72 for v in f.get_size_inches())
    f.add_artist(Line2D([117.192 / w] * 2, [1 - 52.81656 / h, 1 - 31.07656 / h], color="black", lw=0.845, solid_capstyle="butt"))
    words(f, 119.342, 43.82656, "Basal", KEY_PT, ha="left")
    words(f, 103.844, 7.5, "All bursts", TITLE_PT)
    ps.standard_axis_ticks(f)
    return f


# ── Page ──────────────────────────────────────────────────────────────────────────────────────────────────────────

PLOTS = {"C": panel_C, "D": panel_D, "E": panel_E, "G": panel_G, "H": panel_H, "I": panel_I}


def write_page(path):
    with pt.style(scripts=pt.superscript_letters(ps.SUPERSCRIPT_PT)):
        pt.write_page(path, PAGE, pt.draw_parts(PAGE, {(panel, "plot"): draw for panel, draw in PLOTS.items()}),
                      [(panel, DRAWINGS / f"Fig1{panel}_drawing.svg", 0) for panel in "ABF"])


def main(folder, out):
    data_s.FOLDER = folder
    pt.arial_or_exit()
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    write_page(out / "Fig1-page.svg")
    pt.cut_panels(out / "Fig1-page.svg", lambda panel: out / f"Fig1{panel}.svg")
    print(f"wrote {out}: Fig1-page.svg and one SVG per panel")


if __name__ == "__main__":
    main(*sys.argv[1:])
