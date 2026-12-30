"""Figure S2: K10 transcription over time by layer and by burst class.

    python3 -B code/s2.py <folder with Data S1 to S10> out        # out/S2-page.svg and one SVG per panel (S2A.svg ... S2F.svg)

Every panel is drawn from the paper's Data S7 (Excel) and put at its place on the page (drawings/layout.json). Sizes and places are in points."""
import json
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parent
FIG_DIR = CODE.parent
DRAWINGS = FIG_DIR / "drawings"
STYLING = next((c for c in (CODE / "styling", FIG_DIR.parents[1] / "code" / "styling") if (c / "plot_style.py").is_file()), None)
if STYLING is None:
    sys.exit("code/styling not found: run from a figure folder, or from figures/S2 in the repository")
sys.path.insert(0, str(STYLING))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms
import numpy as np
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.textpath import TextPath
from scipy import stats

import data_s
import panel_tools as pt
import plot_style as ps
from plot_templates import density_scatter

PAGE = json.loads((DRAWINGS / "layout.json").read_text())
TITLE_PT, KEY_PT = 8.0, ps.font_pt("legend")
CLASSES = ("low", "mid", "high")                                 # burst classes


def plot(panel):
    return pt.plot_figure(next(p for p in PAGE["parts"] if p["panel"] == panel))


# ── Panels A and B: cells that have transcribed ───────────────────────────────────────────────────────────────────

TIME = "Time in the analysis window (min)"
EVER_ACTIVE = {"Ever-active cells, mean of 4 mice (%)": "mean", "SD across mice (%)": "std"}


def ever_active_plot(panel, curves, colors):
    """Percent of the cells that have transcribed at least once by each time: mean and SD of the mice"""
    f, (ax,) = plot(panel)
    for group, t in curves.items():
        ax.fill_between(t.index, t["mean"] - t["std"], t["mean"] + t["std"], color=colors[group], alpha=ps.BAND_ALPHA, lw=0, zorder=1)
        ax.plot(t.index, t["mean"], lw=ps.DATA_LW_PT, color=colors[group], zorder=3)
    ax.set_xlim(-5, 185)
    ax.set_ylim(0, 100)
    ax.set_xticks([0, 60, 120, 180])
    ax.set_yticks(range(0, 101, 25))
    ax.set_xlabel("Time (min)")
    ax.set_ylabel("Ever-active\ncells (%)")
    ps.standard_axis_ticks(f)
    return f, ax


def panel_A():
    """All epidermal cells"""
    t = data_s.sheet("fig. S2A").set_index(TIME).rename(columns=EVER_ACTIVE)
    f, ax = ever_active_plot("A", {"All cells": t}, {"All cells": "black"})
    top = (t["mean"] + t["std"]).loc[125:].max()                 # of the band under the words
    ax.text(180, top, "All cells", ha="right", va="baseline", fontsize=KEY_PT, transform=mtransforms.offset_copy(ax.transData, fig=f, y=2, units="points"))
    return f


def panel_B():
    """The three layers with their names at the ends of their curves"""
    curves = {layer: t.set_index(TIME).rename(columns=EVER_ACTIVE) for layer, t in data_s.sheet("fig. S2B").groupby("Layer", sort=False)}
    f, ax = ever_active_plot("B", curves, {"Basal": "#8b7aab", "Spinous": ps.LAYER_COLORS["Spinous"], "Granular": "#7a5a48"})
    bold = FontProperties(weight="bold", size=KEY_PT)
    capital, tail = TextPath((0, 0), "H", prop=bold).get_extents().height, -TextPath((0, 0), "gjpqy", prop=bold).get_extents().y0
    height = pt.plot_area(ax)[1]
    y, last = {}, np.inf
    for layer in sorted(curves, key=lambda g: -curves[g]["mean"].iloc[-1]):
        end = curves[layer]["mean"].iloc[-1]
        y[layer] = last = min(end / 100 * height - capital / 2, height - capital, last - (capital + tail + 2))
    for layer in curves:
        ax.annotate(layer, (180, 0), xytext=(3, y[layer]), textcoords="offset points", ha="left", va="baseline", fontsize=KEY_PT, annotation_clip=False)
    return f


# ── Panel C ───────────────────────────────────────────────────────────────────────────────────────────────────────

def panel_C():
    """Mean and SD of the mice in windows of 3 um"""
    f, (ax,) = plot("C")
    t = data_s.sheet("fig. S2C")
    height, mean, sd = (t[name] for name in ("Window center, distance from collagen (µm)", "Normalized entropy, mean of 4 mice", "SD across mice"))
    ax.fill_between(height, mean - sd, mean + sd, color="black", alpha=ps.BAND_ALPHA, lw=0, zorder=1)
    ax.plot(height, mean, color="black", lw=ps.DATA_LW_PT, zorder=2)
    ax.set_xlim(0, 25)
    ax.set_ylim(0.2, 1)
    ax.set_xticks(range(0, 26, 5))
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1], ["0.2", "0.4", "0.6", "0.8", "1"])
    ax.set_xlabel("Distance from collagen (µm)")
    ax.set_ylabel("Normalized entropy")
    ps.draw_layer_row(ax)
    ax.set_title("Shannon's entropy", pad=15.1)
    ps.standard_axis_ticks(f)
    return f


# ── Panel D ───────────────────────────────────────────────────────────────────────────────────────────────────────

def panel_D():
    """Cumulative burst size of the ever-active basal cells with the natural breaks between the burst classes, and the fit by number of groups"""
    f, (ax,) = plot("D")
    t = data_s.sheet("fig. S2D cells")
    size = t["log10 cumulative burst size"].to_numpy()
    low, mid, high = (t.loc[t["Modality"] == name.capitalize(), "log10 cumulative burst size"] for name in CLASSES)
    breaks = [(low.max() + mid.min()) / 2, (mid.max() + high.min()) / 2]
    edges = np.linspace(size.min() - 0.05, size.max() + 0.05, 31)
    n, _ = np.histogram(size, edges)
    limits = [-np.inf, *breaks, np.inf]
    for left, right, height in zip(edges[:-1], edges[1:], n):
        for a, b, name in zip(limits[:-1], limits[1:], CLASSES):
            if min(right, b) > max(left, a) and height:
                ax.bar(max(left, a), height, width=min(right, b) - max(left, a), align="edge", color=ps.BASAL_CLUSTER_COLORS[name], lw=0, zorder=1)
    ax.bar(edges[:-1], n, width=np.diff(edges), align="edge", facecolor="none", edgecolor="black", lw=0.4 * ps.DATA_LW_PT, zorder=1.5)
    for x in breaks:
        ax.axvline(x, zorder=2, **ps.REF_LINE_KW)
    top = 1.05 * n.max()
    ends = [edges[0], *breaks, edges[-1]]
    names = [ax.text((a + b) / 2, top, name.capitalize(), ha="center", va="bottom", fontsize=KEY_PT) for a, b, name in zip(ends[:-1], ends[1:], CLASSES)]
    ax.set_xlim(edges[0], edges[-1])
    ax.set_ylim(0, 1.12 * top)
    ax.set_xticks([2, 3, 4, 5])
    ax.xaxis.set_major_formatter(lambda v, _: f"$10^{{{v:.0f}}}$")
    ax.set_yticks([0, 20, 40])
    ax.set_xlabel("Cumulative burst size (a.u.·min)")
    ax.set_ylabel("Cells")

    fits = ax.inset_axes([0, -109.656 / 61.8, 1, 58.8 / 61.8])
    values, green = data_s.sheet("fig. S2D BIC")["BIC"], ps.BASAL_CLUSTER_COLORS["high"]
    fits.plot(range(1, 6), values, color=green, lw=ps.DATA_LW_PT, clip_on=False, zorder=3, **ps.OPEN_CIRCLE)
    fits.plot([3], [values[2]], ls="none", color=green, clip_on=False, zorder=4, **{**ps.OPEN_CIRCLE, "markerfacecolor": green})
    low, high = 100 * np.floor(min(values) / 100), 100 * np.ceil(max(values) / 100)
    fits.set_xlim(0.7, 5.3)
    fits.set_ylim(low, high)
    fits.set_xticks(range(1, 6))
    fits.set_yticks([low, high])
    fits.set_xlabel("Number of groups")
    fits.set_ylabel("BIC")
    fits.yaxis.set_label_coords(-26.72 / 110, 0.5)
    fits.set_title("Fit by number of groups", pad=3.352502)
    ps.standard_axis_ticks(f)
    ax.set_xticks([k + np.log10(m) for k in range(1, 6) for m in range(2, 10) if edges[0] <= k + np.log10(m) <= edges[-1]], minor=True)
    ax.tick_params(axis="x", which="minor", length=ps.MINOR_LEN_K * plt.rcParams["xtick.major.size"], width=ps.MINOR_W_K * plt.rcParams["xtick.major.width"])
    f.canvas.draw()
    words = max(name.get_window_extent().height for name in names) * 72 / f.dpi
    line = Line2D([], [], **{**ps.REF_LINE_KW, "linestyle": pt.key_dash()})
    ax.legend([line], ["Natural breaks"], loc="lower center", bbox_to_anchor=(0.5, top), frameon=False, borderaxespad=0, borderpad=0,
              bbox_transform=mtransforms.offset_copy(mtransforms.blended_transform_factory(ax.transAxes, ax.transData), fig=f, y=words + 1.4, units="points"),
              handlelength=ps.KEY_LINE_PT / KEY_PT, handletextpad=ps.KEY_GAP_PT / KEY_PT)
    return f


# ── Panel E ───────────────────────────────────────────────────────────────────────────────────────────────────────

def panel_E():
    """The burst measures of the three classes. Dashed: median, dotted: quartiles"""
    f, axes = plot("E")
    t = data_s.sheet("fig. S2E")
    for ax, (measure, name, ticks) in zip(axes, (
            ("Mean burst amplitude (a.u.)", "Mean burst amplitude\nper cell (a.u.)", range(0, 801, 200)),
            ("Mean burst duration (min)", "Mean burst duration\nper cell (min)", range(0, 201, 50)),
            ("Burst frequency (bursts/h)", "Burst frequency\n(bursts/h)", np.arange(0, 3.1, 0.5)),
            ("Burst interval (min)", "Burst interval (min)", range(0, 201, 50)))):
        for i, name_of_class in enumerate(CLASSES):
            values = t.loc[t["Modality"] == name_of_class.capitalize(), measure].dropna().to_numpy(float)
            y = np.linspace(values.min(), values.max(), 400)
            kde = stats.gaussian_kde(values)
            kde.set_bandwidth(0.6 * kde.scotts_factor())
            half = 0.32 * kde(y) / kde(y).max()
            ax.fill_betweenx(y, i - half, i + half, facecolor=ps.BASAL_CLUSTER_COLORS[name_of_class], edgecolor="black", lw=0.9, zorder=3)
            low, median, high = np.percentile(values, [25, 50, 75], method="weibull")
            for q, dash, lw in ((median, (4.0, 2.0), 1.4), (low, (1.0, 1.4), 0.9), (high, (1.0, 1.4), 0.9)):
                w = np.interp(q, y, half)
                ax.plot([i - w, i + w], [q, q], color="black", ls=(0, dash), lw=lw, dash_capstyle="butt", zorder=4)
        ax.set_xlim(-0.45, 2.45)
        ax.set_xticks(range(3), [c.capitalize() for c in CLASSES], fontsize=7.5)
        ax.tick_params(axis="x", length=3)
        ax.set_ylim(0, ticks[-1])
        ax.set_yticks(ticks)
        ax.set_ylabel(name)
    ps.standard_axis_ticks(f)
    return f


# ── Panel F ───────────────────────────────────────────────────────────────────────────────────────────────────────

F_MEASURES = (("mean burst amplitude (a.u.)", "Mean burst amplitude\nper cell (a.u.)", (0, 200, 400)),
              ("mean burst duration (min)", "Mean burst duration\nper cell (min)", (0, 40, 80, 120)),
              ("burst frequency (bursts/h)", "Burst frequency (bursts/h)", (0, 0.5, 1, 1.5, 2)),
              ("mean burst size (a.u.·min)", "Mean burst size\nper cell (a.u.·min)", (1e3, 1e4, 1e5)))


def test_of_cells(measure):
    """(mean Spearman correlation of the mice, P): a cell's share of time spent transcribing v its burst measure with a one-sample t-test
    of the mice's correlations against 0"""
    t = data_s.sheet("fig. S2F spearman")
    r = t.loc[t["Measure"] == measure, "Spearman r_s, single ever-active cells"]
    return r.mean(), stats.ttest_1samp(r, 0).pvalue


def panel_F():
    """Burst measures v share of transcribing cells in random groups of cells (100 of 30 cells per mouse). Dotted: LOWESS"""
    f, axes = plot("F")
    groups = data_s.sheet("fig. S2F groups")
    for ax, (measure, name, ticks) in zip(axes, F_MEASURES):
        x = groups["K10-transcribing cells, mean over the frames of the window (%)"].to_numpy()
        y = groups[f"{measure[0].upper() + measure[1:]}, mean of the group's ever-active cells"].to_numpy()
        log = measure.startswith("mean burst size")
        density_scatter(ax, x, y, 20, log)
        r, p = test_of_cells(measure)
        ax.annotate(f"$r_s$ = {r:.3f}\n" + ("P < 0.0001" if p < 1e-4 else f"P = {p:.4f}"), (1, 0), xycoords="axes fraction", xytext=(-2.7, 2.7),
                    textcoords="offset points", ha="right", va="bottom", fontsize=KEY_PT, zorder=5,
                    bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.8, edgecolor="#ced4da", linewidth=0.5))
        if log:
            ax.set_yscale("log")
        else:
            ax.set_yticks(ticks, [f"{t:g}" for t in ticks])
        ax.set_xlim(0, 50)
        ax.set_ylim(ticks[0], ticks[-1])
        ax.set_xticks([0, 25, 50])
        ax.set_ylabel(name)
    axes[1].set_xlabel("K10-transcribing cells (%)")
    left, second, right = (axes[k].get_position() for k in (0, 1, 3))
    axes[1].xaxis.label.set_x(((left.x0 + right.x1) / 2 - second.x0) / second.width)
    ps.standard_axis_ticks(f)
    return f


# ── Page ──────────────────────────────────────────────────────────────────────────────────────────────────────────

PANELS = {"A": panel_A, "B": panel_B, "C": panel_C, "D": panel_D, "E": panel_E, "F": panel_F}


def write_page(path):
    with pt.style(TITLE_PT, pt.superscripts(ps.SUPERSCRIPT_PT, share=0)):
        pt.write_page(path, PAGE, pt.draw_parts(PAGE, {(panel, "plot"): draw for panel, draw in PANELS.items()}))


def main(folder, out):
    data_s.FOLDER = folder
    pt.arial_or_exit()
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    write_page(out / "S2-page.svg")
    pt.cut_panels(out / "S2-page.svg", lambda panel: out / f"S2{panel}.svg")
    print(f"wrote {out}: S2-page.svg and one SVG per panel")


if __name__ == "__main__":
    main(*sys.argv[1:])
