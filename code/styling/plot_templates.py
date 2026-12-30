"""The kinds of plots that several figures share: line_envelope (mean line with its band), dot_error (mean and SD per group), over_time
(mean and SD of two groups at successive visits), density_scatter (dots over their density) and the plots against fractional distance from the collagen (fraction_*)."""
import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.font_manager import FontProperties
from matplotlib.textpath import TextToPath
from matplotlib.ticker import AutoMinorLocator, FormatStrFormatter, MultipleLocator

import plot_style as ps
from plot_style import DATA_LW_PT, DOT_ERROR_LW_PT, ERRORBAR_KW, OPEN_CIRCLE, format_axis_for_prism


def _minor_ticks(ax, axis="both"):
    """One minor tick midway between the majors"""
    for a in (ax.xaxis, ax.yaxis) if axis == "both" else (ax.yaxis,):
        if a.get_scale() == "linear":
            a.set_minor_locator(AutoMinorLocator(2))
    ax.tick_params(axis=axis, which="minor", direction="out", length=plt.rcParams["xtick.major.size"] * 0.5,
                   width=plt.rcParams["xtick.major.width"] * 0.75)


def line_envelope(ax, x, y_mean, y_err, color=None, label=None, linewidth=DATA_LW_PT, envelope_alpha=0.2):
    """The mean line of one group and its band y_mean +/- y_err (SEM or SD)"""
    x, y_mean, y_err = (np.asarray(v) for v in (x, y_mean, y_err))
    ax.plot(x, y_mean, color=color, linewidth=linewidth, label=label, zorder=3)
    ax.fill_between(x, y_mean - y_err, y_mean + y_err, color=color, alpha=envelope_alpha, zorder=2)
    ax.set_ylim(bottom=0)
    _minor_ticks(ax)


def dot_error(ax, groups, color="black", group_colors=None, dots=None, line_width=DOT_ERROR_LW_PT, marker_size=OPEN_CIRCLE["markersize"],
              markeredgewidth=OPEN_CIRCLE["markeredgewidth"]):
    """Mean and SD of each group as an open circle with an error bar. The means are joined by a line.
    groups: {label: one value per mouse}. group_colors: {label: color of its circle and bar}. dots: dict(color, size, alpha, spread) also
    draws every mouse evenly spread in the order of the values."""
    xs, means = [], []
    for i, (label, values) in enumerate(groups.items()):
        values = np.asarray(values, dtype=float)
        values = values[np.isfinite(values)]
        if dots:
            at = np.linspace(-dots["spread"], dots["spread"], len(values)) if len(values) > 1 else np.zeros(len(values))
            ax.scatter(i + at, values, s=dots["size"], color=dots["color"], alpha=dots["alpha"], edgecolors="white", linewidths=0.4, zorder=4.2)
        if not len(values):
            continue
        xs.append(i)
        means.append(np.mean(values))
        c = (group_colors or {}).get(label, color)
        ax.errorbar(i, means[-1], yerr=np.std(values, ddof=1) if len(values) > 1 else 0, fmt="none", ecolor=c,
                    **{**ERRORBAR_KW, "elinewidth": line_width, "capthick": line_width}, zorder=4)
        ax.plot(i, means[-1], "o", color=c, markersize=marker_size, markerfacecolor="white", markeredgecolor=c,
                markeredgewidth=markeredgewidth, zorder=4.1)
    if len(xs) > 1:
        ax.plot(xs, means, color=color, linewidth=line_width, linestyle="-", zorder=3)
    ax.set_ylim(bottom=0)
    ax.set_xticks(range(len(groups)), list(groups))
    ax.set_xlim(-0.6, len(groups) - 0.4)
    format_axis_for_prism(ax)
    _minor_ticks(ax, "y")


def over_time(ax, table, groups, visits):
    """Mean and SD of the mice of each group at each visit with the means joined. table: columns condition, sample (visit), y. groups:
    {condition: (color, name)}. Returns the handles of the key"""
    from matplotlib.lines import Line2D
    handles = []
    for group, (color, name) in groups.items():
        marker = {**OPEN_CIRCLE, "markeredgecolor": color}
        values = [table.loc[(table["condition"] == group) & (table["sample"] == visit), "y"].to_numpy() for visit in visits]
        means = [np.mean(v) for v in values]
        for i, v in enumerate(values):
            ax.errorbar(i, means[i], yerr=np.std(v, ddof=1), fmt="none", ecolor=color, zorder=4, **ERRORBAR_KW)
            ax.plot([i], [means[i]], linestyle="none", color=color, zorder=4.1, **marker)
        ax.plot(range(len(means)), means, color=color, linestyle="-", zorder=3)
        handles.append(Line2D([0], [0], color=color, label=name, **marker))
    ax.set_xlim(-0.6, len(visits) - 0.4)
    return handles


FRACTION_LAYERS = {"basal": 0.40, "spinous": 0.65, "granular": None}        # top of each layer as a fraction of the thickness


def fraction_axes(ax, thickness, size):
    """The axes of a plot against fractional distance: 0 to 1 and 0 to 100 %, a dashed line at the top of the basal and the spinous layer, and
    the layers over the plot: a bar per layer that stops 0.8 um short of its ends (thickness of the tissue in um) and its name at size pt"""
    tops = [t for t in FRACTION_LAYERS.values() if t]
    for x in tops:
        ax.axvline(x, color=ps.LAYER_BORDER_COLOR, linestyle=ps.LAYER_BORDER_LINESTYLE, linewidth=ps.LAYER_BORDER_LW)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 100)
    ax.xaxis.set_major_locator(MultipleLocator(0.2))
    ax.xaxis.set_major_formatter(FormatStrFormatter("%g"))
    ax.yaxis.set_major_locator(MultipleLocator(20))
    ends = (max(0.0, ax.dataLim.x0), *tops, min(1.0, ax.dataLim.x1))
    centers = [(a + b) / 2 for a, b in zip(ends, ends[1:])]
    per_pt = 1 / (ax.get_position().width * ax.figure.get_size_inches()[0] * 72)
    font = FontProperties(family="Arial", weight="bold", size=size)
    width = [TextToPath().get_text_width_height_descent(name, font, ismath=False)[0] * per_pt for name in FRACTION_LAYERS]
    centers[0] = min(centers[0], centers[1] - (width[0] + width[1]) / 2 - 4 * per_pt)          # names at least 4 pt apart
    centers[2] = max(centers[2], centers[1] + (width[1] + width[2]) / 2 + 4 * per_pt)
    over = mtransforms.blended_transform_factory(ax.transData, ax.transAxes)
    bar, word = (mtransforms.offset_copy(over, fig=ax.figure, y=y, units="points") for y in (2.0, 4.5))
    for name, a, b, center in zip(FRACTION_LAYERS, ends, ends[1:], centers):
        ax.plot([a + 0.8 / thickness, b - 0.8 / thickness], [1, 1], transform=bar, color="black", lw=1.0, clip_on=False,
                solid_capstyle="butt", zorder=5, label="_layer")
        ax.text(center, 1, name, transform=word, ha="center", va="bottom", fontsize=size, clip_on=False)


DENSITY_COLORS = LinearSegmentedColormap.from_list("density", ["#ffffff", "#e8f5e9", "#a5d6a7", "#66bb6a", "#388e3c", "#1b5e20"])
DOT_COLORS = LinearSegmentedColormap.from_list("dots", ["#777777", "#444444", "#111111"])


def density_scatter(ax, x, y, size, log=False):
    """Dots (area size in pt^2) that are darker where they are denser, drawn over their density (smoothed Gaussian kernels of bandwidth 0.3)
    and with their dotted LOWESS line. log: density and line of log10 y"""
    from scipy.ndimage import gaussian_filter
    from scipy.stats import gaussian_kde
    from statsmodels.nonparametric.smoothers_lowess import lowess
    v, shown = (np.log10(y), lambda v: 10 ** v) if log else (y, lambda v: v)
    kde = gaussian_kde([x, v], bw_method=0.3)
    gx, gy = np.meshgrid(np.linspace(x.min(), x.max(), 200), np.linspace(v.min(), v.max(), 200))
    density = gaussian_filter(kde([gx.ravel(), gy.ravel()]).reshape(gx.shape), 2.5)
    ax.contourf(gx, shown(gy), density, levels=100, cmap=DENSITY_COLORS, alpha=0.85, zorder=1, antialiased=True)
    at_dots = kde([x, v])
    ax.scatter(x, y, s=size, alpha=0.4, c=DOT_COLORS(Normalize(*np.percentile(at_dots, [5, 95]))(at_dots)), edgecolor="none", zorder=2, rasterized=True)
    order = np.argsort(x)
    line = lowess(v[order], x[order], frac=0.4)
    ax.plot(line[:, 0], shown(line[:, 1]), color=ps.LAYER_COLORS["Spinous"], ls=":", lw=ps.DATA_LW_PT, alpha=0.9, zorder=4, dash_capstyle="round")
