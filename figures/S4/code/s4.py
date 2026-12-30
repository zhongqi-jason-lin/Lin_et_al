"""Figure S4: further measurements on transcript polarization.

    python3 -B code/s4.py <folder with Data S1 to S10> out        # out/S4-page.svg and one SVG per panel (S4A.svg ... S4J.svg)

The plots are drawn from the paper's Data S9 (Excel) and the images from images/<panel>/. Panels A, C and I are drawings
(drawings/S4<panel>_drawing.svg).
Every part is put at its place on the page (drawings/layout.json). Sizes and places are in points."""
import json
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parent
FIG_DIR = CODE.parent
DRAWINGS = FIG_DIR / "drawings"
IMAGES = FIG_DIR / "images"
STYLING = next((c for c in (CODE / "styling", FIG_DIR.parents[1] / "code" / "styling") if (c / "plot_style.py").is_file()), None)
if STYLING is None:
    sys.exit("code/styling not found: run from a figure folder, or from figures/S4 in the repository")
sys.path.insert(0, str(STYLING))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Circle, Ellipse, Rectangle
from matplotlib.textpath import TextPath
from scipy import stats
from skimage.segmentation import find_boundaries

import data_s
import panel_tools as pt
import plot_style as ps

PAGE = json.loads((DRAWINGS / "layout.json").read_text())
TITLE_PT, KEY_PT, STAR_PT = 8.0, ps.font_pt("legend"), ps.STAR_PT
GREEN, MAGENTA = ps.CHANNEL_GREEN, "#c000c0"
POLARIZED, UNIFORM = ps.BOTANICAL_TERRA, ps.BOTANICAL_FERN
CUTOFF = 0.2238957                                               # polarization index above which a cell is polarized
UM_PER_PX = 0.266667                                             # at acquisition
Y_X = {"y": (0.0, -1.0), "x": (1.0, 0.0)}                        # an axis key's arrows


def plot(panel):
    """The figure and axes of a panel's plot with its title at its distance"""
    part = next(p for p in PAGE["parts"] if (p["panel"], p["part"]) == (panel, "plot"))
    f, (ax,) = pt.plot_figure(part)
    for pad in part.get("title_pads", ()):
        ax.set_title("", pad=pad)
    return f, ax


def star_ink(mark):
    return TextPath((0, 0), mark, prop=FontProperties(family="Arial", weight="bold", size=STAR_PT)).get_extents()


def scale_bar(c, right, bottom, length, color):
    x, y = right - ps.SCALE_BAR_INSET_PT, bottom - ps.SCALE_BAR_INSET_PT - ps.SCALE_BAR_PT / 2
    c.ax.plot([x - length, x], [y, y], color=color, lw=ps.SCALE_BAR_PT, solid_capstyle="butt")


# ── Panel B ───────────────────────────────────────────────────────────────────────────────────────────────────────

def picked_cells():
    """(polarized, uniform): the polarization index of the cells classified manually"""
    t = data_s.sheet("fig. S4B").groupby("Class")["Polarization index (unitless)"]
    return [t.get_group(name).to_numpy() for name in ("polarized", "uniform")]


def crossover(polarized, uniform):
    """(grid, density of the polarized, density of the uniform cells, the index where the polarized density overtakes the uniform one)"""
    x = np.linspace(min(polarized.min(), uniform.min()), max(polarized.max(), uniform.max()), 400)
    p, u = stats.gaussian_kde(polarized)(x), stats.gaussian_kde(uniform)(x)
    over = p - u
    i = max((i for i in range(len(x) - 1) if over[i] <= 0 < over[i + 1]), key=lambda i: min(p[i], u[i]))
    return x, p, u, float(x[i] - (x[i + 1] - x[i]) * over[i] / (over[i + 1] - over[i]))


def panel_B():
    f, ax = plot("B")
    polarized, uniform = picked_cells()
    x, p, u, cut = crossover(polarized, uniform)
    handles = {}
    for name, cells, density, color in (("Uniform", uniform, u, UNIFORM), ("Polarized", polarized, p, POLARIZED)):
        ax.hist(cells, bins=np.linspace(x[0], x[-1], 30), density=True, color=color, alpha=0.28, lw=0)
        handles[name], = ax.plot(x, density, color=color, lw=ps.DATA_LW_PT, label=name)
    ax.axvline(cut, zorder=2, **ps.REF_LINE_KW)
    ax.text(cut, 1.0, f"Crossover {cut:.3f}", fontsize=KEY_PT, ha="center", va="bottom", transform=ax.get_xaxis_transform())
    ax.set_xlim(-0.023351438300678345, 0.651557481305149)
    ax.set_xticks(np.arange(0, 0.61, 0.2))
    ax.set_ylim(0, 5.213933108403256)
    ax.set_yticks(range(6))
    ax.set_xlabel("Polarization index")
    ax.set_ylabel("Density")
    ax.legend(handles=[handles["Polarized"], handles["Uniform"]], loc="upper center", bbox_to_anchor=(0.5, -0.5), ncol=2, frameon=False,
              handlelength=ps.KEY_LINE_PT / KEY_PT, handletextpad=ps.KEY_GAP_PT / KEY_PT, columnspacing=1.0, borderaxespad=0.0, borderpad=0.0)
    ps.standard_axis_ticks(f)
    return f


# ── Panel D ───────────────────────────────────────────────────────────────────────────────────────────────────────

D_WINDOW = (slice(0, 142), slice(46, 188))                       # the part of the stored images that is shown
D_LINE = dict(lw=0.75, ls=(0, (2.0, 1.5)))                       # the outline of a transcribing nucleus
D_CUT_BUT_SHOWN = {"Basal": (909,)}                              # a site near the edge of the images is outlined too


def panel_D():
    """K14 transcripts in the basal and the spinous layer and the share of transcribing nuclei (mean and SD of 4 mice)"""
    share = data_s.sheet("fig. S4D").groupby("Layer")["Nuclei with a K14 transcription site (%)"]
    images = np.load(IMAGES / "D/S4C_k14_projections.npz")
    limits = {k: np.percentile(images[f"Basal_{k}"], q) for k, q in (("mcp", (25.0, 97.0)), ("h2b", (1.0, 98.5)))}
    c = pt.Canvas(197.2512, 146.2756)
    size, top = 97.1256, 10.5
    _, key = ps.axis_key_parts(Y_X, 0.0, top + size)
    for x, layer in zip((0.0, 100.1256), ("Basal", "Spinous")):
        mcp, h2b = (np.clip((images[f"{layer}_{k}"].astype(float)[D_WINDOW] - low) / (high - low), 0, 1) for k, (low, high) in limits.items())
        n = len(mcp)
        ax = c.tile(x, top, size, size)
        ax.imshow(pt.repeated(np.dstack([h2b, mcp, h2b]), size / n), interpolation="none", extent=(0, n, n, 0))
        ax.set_xlim(0, n)
        ax.set_ylim(n, 0)
        labels = images[f"{layer}_site_labels"]
        masks = images[f"{layer}_site_masks"][D_WINDOW]
        for label in labels[images[f"{layer}_site_whole"] | np.isin(labels, D_CUT_BUT_SHOWN.get(layer, ()))]:
            if (masks == label).any():
                outline(ax, masks == label, None if x else [v / size * n for v in (key[0], key[1] - top, key[2], key[3] - top)], n / size)
        c.text(x + size / 2, top - 3.78, layer.lower(), TITLE_PT, ha="center")
        c.text(x + size / 2, 115.5256, f"{share.mean()[layer]:.0f} ± {share.std(ddof=1)[layer]:.0f}% active", KEY_PT, ha="center")
    scale_bar(c, x + size, top + size, 20.0 / UM_PER_PX / n * size, "white")
    ps.axis_key(c.ax, Y_X, 0.0, top + size, color="white")
    y, x = 127.0256, pt.text_width("K14MS2", KEY_PT)
    c.text(0, y, "K14MS2", KEY_PT, color=GREEN)
    c.text(x + 0.017 * KEY_PT, y - 0.7 * KEY_PT, "/+", ps.SUPERSCRIPT_PT, color=GREEN)
    x += 0.077 * KEY_PT + pt.text_width("/+", ps.SUPERSCRIPT_PT)
    for word, color in (("; ", "black"), ("MCP-GFP", GREEN), ("; ", "black"), ("K14-H2BmCh", MAGENTA)):
        c.text(x, y, word, KEY_PT, color=color)
        x += pt.text_width(word, KEY_PT)
    y += 1.15 * KEY_PT
    c.ax.add_patch(Rectangle((0.3, y - 5.9), 7.6, 6.4, fc="black", ec="none"))
    c.ax.add_patch(Ellipse((4.1, y - 2.7), 5.6, 4.4, fill=False, ec="white", **D_LINE))
    c.text(9.9, y, "Active cell", KEY_PT)
    return c.fig


def outline(ax, mask, key, px_per_pt):
    """A dashed line around a nucleus. key: the box of the axis key, which the line stops short of"""
    at = np.arange(len(mask)) + 0.5
    drawn = ax.contour(at, at, mask.astype(float), [0.5], colors="white", linewidths=D_LINE["lw"], linestyles=[D_LINE["ls"]], zorder=6)
    if key is None:
        return
    gap = ps.AXIS_KEY_LINE_GAP_PT * px_per_pt
    in_key = lambda v: ((key[0] - gap <= v[:, 0]) & (v[:, 0] <= key[2] + gap) & (key[1] - gap <= v[:, 1]) & (v[:, 1] <= key[3] + gap))          # noqa: E731
    lines = [p.vertices for p in drawn.get_paths() if len(p.vertices)]
    if any(in_key(v).any() for v in lines):
        drawn.remove()
        for v in lines:
            for piece in np.split(v, np.flatnonzero(np.diff(in_key(v).astype(int))) + 1):
                if len(piece) > 1 and not in_key(piece).any():
                    ax.plot(*piece.T, color="white", dash_capstyle="butt", zorder=6, **D_LINE)


# ── Panels E and F: the EDUs of one field ─────────────────────────────────────────────────────────────────────────

OTHER_GRAY = (0.85, 0.85, 0.85)
E_TOP_VIEW = (173.07317473629436, 16.2431829463984, 136.02682526370563, 100.28113964753298)       # x, y, w, h


def panel_E():
    """The EDUs in 3D and from above with one color each"""
    view = json.loads((IMAGES / "E/S4D_edu_3d.json").read_text())
    c = pt.Canvas(309.1, 136.26750554032975)
    x3, y3, w3, h3 = 0.0, 10.5, 165.0731747362888, 111.76750554032975
    picture = plt.imread(IMAGES / "E/S4D_edu_3d.png")
    c.tile(x3, y3, w3, h3, picture[..., :3] * picture[..., 3:] + (1 - picture[..., 3:]))
    cells = pd.read_csv(IMAGES / "E/S4D_edu_cells.csv").set_index("label")
    labels = np.load(IMAGES / "E/S4D_edu_xy.npz")["label"]
    image = np.ones(labels.shape + (3,))
    for label in np.unique(labels[labels > 0]):
        color = cells.loc[label, "color"]
        image[labels == label] = ps.EDU_COLORS[color] if color >= 0 else OTHER_GRAY
    image[find_boundaries(labels, mode="inner") & (labels > 0)] = 1.0
    x, y, w, h = E_TOP_VIEW
    c.tile(x, y, w, h, np.repeat(np.repeat(image, 3, axis=0), 3, axis=1))
    c.ax.add_patch(Rectangle((x, y), w, h, fill=False, ec="0.6", lw=0.5))
    scale_bar(c, x + w, y + h, 20.0 / UM_PER_PX / labels.shape[1] * w, "black")
    ps.axis_key(c.ax, Y_X, x, y + h)
    ps.axis_key(c.ax, ps.view_axis_dirs(view["elevation"], view["azimuth"]), x3, y3 + h3, arm=9.0, side={"z": "above", "y": "right"})
    c.text(x3 + w3 / 2, 8.5, "3D view", TITLE_PT, ha="center")
    c.text(x + w / 2, 8.5, "Top-down view, all epidermal cells", TITLE_PT, ha="center")
    ps.swatch_key(c.ax, 0, 133.76750554032975, [([ps.EDU_COLORS[k] for k in (0, 3, 7)], "EDU columns"), ([OTHER_GRAY], "Other cells")], KEY_PT)
    return c.fig


def window_F():
    """(label image, um per pixel, corner and center of the window in um)"""
    z = np.load(IMAGES / "F/S4F_window_top.npz")
    return z["top"], float(z["dxy"]), z["origin_um"], z["center_um"]


def panel_F():
    """The nuclei around one EDU (dashed circles: EDUs of 10 um in radius). Each has the color of the mean polarization index at its distance from
    the nearest EDU center (rings of 2 um, mean of 4 mice)"""
    labels, um, (x0, y0), _ = window_F()
    x1, y1 = x0 + len(labels) * um, y0 + len(labels) * um
    colors, scale = LinearSegmentedColormap.from_list("pi", [ps.BOTANICAL_CREAM, ps.BOTANICAL_TERRA]), Normalize(0.15, 0.30)
    image = np.ones(labels.shape + (3,))
    image[labels > 0] = OTHER_GRAY
    for label, value in data_s.sheet("fig. S4F nuclei").set_index("Nucleus")["Color value: the ring's mean PI (unitless)"].dropna().items():
        image[labels == label] = colors(scale(value))[:3]
    image[find_boundaries(labels, mode="inner") & (labels > 0)] = 0.25
    f, ax = plot("F")
    ax.imshow(image.repeat(4, axis=0).repeat(4, axis=1), extent=(x0, x1, y1, y0), interpolation="none", zorder=1, clip_on=False)
    angle = np.linspace(0, 2 * np.pi, 7200)
    for _, _, dx, dy in data_s.sheet("fig. S4F columns").itertuples():
        x, y = dx + 10 * np.cos(angle), dy + 10 * np.sin(angle)
        inside = (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)
        ax.plot(np.where(inside, x, np.nan), np.where(inside, y, np.nan), ls=(0, (3, 2)), color="#231F20", lw=1.0, zorder=6, clip_on=False)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y1, y0)
    ax.set_aspect("equal")
    ax.set_xticks(range(-20, 21, 10))
    ax.set_yticks(range(-20, 21, 10))
    ax.set_xlabel("dx (µm)")
    ax.set_ylabel("dy (µm)")
    frame = ax.spines["left"]
    ax.plot([x0, x1, x1], [y0, y0, y1], color=frame.get_edgecolor(), lw=frame.get_linewidth(), solid_joinstyle="miter",
            solid_capstyle="projecting", zorder=8, clip_on=False)
    side = 97.92
    key = ax.inset_axes([1 + 3.4 / side, 0.0, 4.0 / side, 64.8 / side])
    bar = f.colorbar(plt.cm.ScalarMappable(norm=scale, cmap=colors), cax=key)
    bar.set_ticks([0.15, 0.20, CUTOFF, 0.25, 0.30], labels=["0.15", "0.20", "Cutoff", "0.25", "0.30"])
    key.tick_params(labelsize=KEY_PT, length=1.5, pad=1)
    bar.outline.set_linewidth(0.4)
    key.set_title("Mean PI", fontsize=KEY_PT, pad=5.0, loc="left")
    ps.standard_axis_ticks(f)
    return f


ZOOM_GAPS = ((347.4724, 362.5337), (352.0409, 362.5337))         # where the upper and the lower line would cross F's words (x, pt)


def zoom():
    """The window of panel F as a box on panel E's top view, and lines from its right corners to F's plot that are cut where they would cross a word"""
    at = {(p["panel"], p["part"]): p for p in PAGE["parts"]}
    e, plot_f = at["E", "images"], at["F", "plot"]
    labels, um, origin, center = window_F()
    view = json.loads((IMAGES / "E/S4D_edu_3d.json").read_text())
    x, y, w, h = E_TOP_VIEW
    pt_per_px = w / view["size_px"][0], h / view["size_px"][1]
    corner = [round((origin[k] + center[k]) / um) - view["origin_px"][k] for k in (0, 1)]
    left, top = e["x"] + x + corner[0] * pt_per_px[0], e["y"] + y + corner[1] * pt_per_px[1]
    right, bottom = left + len(labels) * pt_per_px[0], top + len(labels) * pt_per_px[1]
    c = pt.Canvas(*PAGE["page_pt"])
    line = dict(color="#231F20", lw=0.5)
    c.ax.add_patch(Rectangle((left, top), right - left, bottom - top, fill=False, ec=line["color"], lw=line["lw"], joinstyle="miter", clip_on=False))
    (width, height), (bx, by, _, bh) = plot_f["size"], plot_f["axes"][0]
    to_x, to_y = plot_f["x"] + bx * width, [plot_f["y"] + (1 - by - v) * height for v in (bh, 0)]
    for y_from, y_to, (a, b) in zip((top, bottom), to_y, ZOOM_GAPS):
        u = np.linspace(0, 1, 4001)
        xs, ys = right + u * (to_x - right), y_from + u * (y_to - y_from)
        word = (xs > a) & (xs < b)
        c.ax.plot(np.where(word, np.nan, xs), np.where(word, np.nan, ys), ls=(0, (2.8, 0.47)), solid_capstyle="butt", clip_on=False, **line)
    return c.fig


# ── Panels G and H ────────────────────────────────────────────────────────────────────────────────────────────────

def track_lengths():
    """(lengths of the tracks (um) of the cells with a high, with a low peak polarization index, P): Mann-Whitney test"""
    t = data_s.sheet("fig. S4G").groupby("Peak-PI group")["0-24 hours track length (µm)"]
    high, low = (t.get_group(name).to_numpy() for name in ("high PI", "low PI"))
    return high, low, stats.mannwhitneyu(high, low, alternative="two-sided").pvalue


def panel_G():
    """Share of the integrating cells whose track is longer than x"""
    f, ax = plot("G")
    high, low, p = track_lengths()
    for lengths, color in ((low, UNIFORM), (high, POLARIZED)):
        longer = 100 * (1 - np.arange(1, len(lengths) + 1) / len(lengths))
        ax.step(np.r_[0, np.sort(lengths)], np.r_[100, longer], where="post", color=color, lw=ps.DATA_LW_PT, zorder=3, solid_joinstyle="miter")
    ax.set_xlim(0, 15)
    ax.set_xticks([0, 5, 10, 15])
    ax.set_ylim(0, 100)
    ax.set_yticks(range(0, 101, 25))
    ax.set_ylabel("Cells (%) (1 − CDF)")
    ax.set_xlabel("Track length (µm)")
    ax.title.set_text("Integrating cells")
    ax.patch.set_visible(False)
    x, per_pt = 9.159321732954545, 15 / pt.plot_area(ax)[0]
    for y, word, color in ((97, "High PI", POLARIZED), (81, "Low PI", UNIFORM)):
        ax.plot([x, x + ps.KEY_LINE_PT * per_pt], [y, y], color=color, lw=ps.DATA_LW_PT, solid_capstyle="butt", zorder=4, clip_on=False)
        ax.text(x + (ps.KEY_LINE_PT + ps.KEY_GAP_PT) * per_pt, y, word, va="center", ha="left", fontsize=KEY_PT)
    mark, x = ps.stars(p), 14.398412642045455
    tick = x - ps.SIG_TICK_PT * per_pt
    ax.plot([tick, x, x, tick], [81, 81, 97, 97], color="black", lw=ax.spines["left"].get_linewidth(), clip_on=False, solid_capstyle="butt")
    ink = star_ink(mark)
    beside = mtransforms.offset_copy(ax.transData, fig=f, x=ps.STAR_GAP_PT + ink.y1, y=-(ink.x0 + ink.x1) / 2, units="points")
    ax.text(x, 89, mark, transform=beside, ha="left", va="baseline", fontsize=STAR_PT, rotation=90, rotation_mode="anchor", clip_on=False)
    ps.standard_axis_ticks(f)
    return f


H_BARS = {"Noise alone": dict(facecolor="white"), "Observed": dict(facecolor="#b0a999"), "Random": dict(facecolor="white", ls=(0, (2.0, 1.2)))}


def dynamic_cells(interval):
    """(percent of dynamic cells per mouse: from noise alone, observed, random, [P of observed v noise alone, v random]): paired t-tests"""
    t = data_s.sheet("fig. S4H")
    t = t[t["Interval"] == interval].pivot(index="Mouse", columns="Value", values="Dynamic cells (%)").loc[t["Mouse"].unique()]
    values = t[list(H_BARS)].to_numpy()
    return values, [stats.ttest_rel(values[:, 1], values[:, k]).pvalue for k in (0, 2)]


def panel_H():
    """Cells that change between polarized and uniform as observed and as expected from noise alone or from random switching: mean of 4 mice and
    the mice"""
    f, ax = plot("H")
    look = dict(edgecolor="#b0a999", lw=ps.AXIS_LW_PT)
    ax.set_xlim(-0.6, 6.0)
    ax.set_ylim(0, 100)
    w, h = pt.plot_area(ax)
    groups = [(x0 + np.arange(3), *dynamic_cells(interval)) for x0, interval in ((0.0, "12 h"), (3.4, "24 h"))]
    for x, values, _ in groups:
        for xb, mean, bar in zip(x, values.mean(axis=0), H_BARS.values()):
            ax.bar(xb, mean, width=0.72, zorder=2, **look, **bar)
        for mouse in values:
            ax.plot(x, mouse, color="0.25", lw=0.5, zorder=3)
            ax.scatter(x, mouse, s=4.0, color="black", lw=0, zorder=4)
    for x, values, tests in groups:
        above = 0.0                                              # pt: a bracket starts over the dots and over the mark below it
        for k, p in enumerate(tests):
            foot = max(values[:, k:k + 2].max() * h / 100 + 2.0 + ps.SIG_GAP_PT, above)
            above = foot + ps.SIG_TICK_PT + ps.STAR_GAP_PT + star_ink(ps.stars(p)).y1 + ps.SIG_GAP_PT
            y = (foot + ps.SIG_TICK_PT) * 100 / h
            ax.plot([x[k], x[k], x[k + 1], x[k + 1]], [foot * 100 / h, y, y, foot * 100 / h], color="black", lw=ax.spines["left"].get_linewidth(),
                    clip_on=False, solid_capstyle="butt")
            over = mtransforms.offset_copy(ax.transData, fig=f, y=ps.STAR_GAP_PT - star_ink(ps.stars(p)).y0, units="points")
            ax.text(x[k] + 0.5, y, ps.stars(p), transform=over, ha="center", va="baseline", fontsize=STAR_PT, clip_on=False)
    ax.set_xticks([1.0, 4.4], ["12 h", "24 h"])
    ax.tick_params(axis="x", length=0)
    ax.set_yticks(range(0, 101, 25))
    ax.set_ylabel("Dynamic cells (%)")
    ax.title.set_text("Figure 4F against noise and random")
    ax.patch.set_visible(False)
    ux, uy = 6.6 / w, 100 / h
    for k, (word, bar) in enumerate(H_BARS.items()):
        x, y = 6.0 + 10 * ux, 100 - (4 + 11 * k) * uy
        ax.add_patch(Rectangle((x, y - 3.5 * uy), ps.KEY_LINE_PT * ux, 7 * uy, clip_on=False, **look, **bar))
        ax.text(x + (ps.KEY_LINE_PT + ps.KEY_GAP_PT) * ux, y, word, va="center", ha="left", fontsize=KEY_PT, clip_on=False)
    ps.standard_axis_ticks(f)
    return f


# ── Panel J ───────────────────────────────────────────────────────────────────────────────────────────────────────

J_UM_PER_PX = 0.27


def panel_J():
    """The two cells of Fig. 4I over time without the dimming of their neighbors and with the polarization index of their K10 protein"""
    cells = json.loads((IMAGES / "J/followed_cells.json").read_text())
    images = np.load(IMAGES / "J/followed_tiles.npz")
    limits = {"k": (1000.0, 12000.0, 1.02), "h": (*json.loads((IMAGES / "J/tile_display_range.json").read_text())["h2b"], 1.3)}     # low, high, gain
    n, size, xs, ys = cells["side"], 51.97, (10.18, 73.65, 137.12), (18.58, 75.8)
    c = pt.Canvas(210.36, 159.96)
    c.text(4.34, 5.75, "Figure 4I repeated without dimming", TITLE_PT)
    for x, visit in zip(xs, cells["visits"]):
        c.text(x + size / 2, 15.34, f"{visit[:-1]} h", TITLE_PT, ha="center")
    for y, cell, name in zip(ys, (cells["top"], cells["uniform"]), ("Integrating", "Integrated")):
        c.text(5.77, y + size / 2, name, TITLE_PT, ha="center", rotation=90)
        for j, (x, visit) in enumerate(zip(xs, cells["visits"])):
            seen = cells["visit"][f"{cell}|{visit}"]
            k10, h2b = (np.clip((images[f"{cell}|{visit}|{k}"].astype(float) - low) / (high - low) * gain, 0, 1)
                        for k, (low, high, gain) in limits.items())
            ax = c.tile(x, y, size, size)
            ax.imshow(pt.repeated(np.dstack([h2b, k10, h2b]), size / n), interpolation="none", extent=(0, n, n, 0))
            edu_circle(ax, seen["circle"], seen["oval"], n / size)
            if y == ys[0] and j == 2:
                right, bottom = n - ps.SCALE_BAR_INSET_PT * n / size, n - (ps.SCALE_BAR_INSET_PT + ps.SCALE_BAR_PT / 2) * n / size
                ax.plot([right - 10 / J_UM_PER_PX, right], [bottom, bottom], color="white", lw=ps.SCALE_BAR_PT, solid_capstyle="butt")
            ax.set_xlim(0, n)
            ax.set_ylim(n, 0)
            c.text(x + 2.5, y + 2.5 + 0.716 * KEY_PT, f"PI {seen['pi']:.2f}", KEY_PT, color="white", weight="normal", zorder=10)
            if j < 2:
                ps.draw_revisit_arrow(c.ax, x + size, xs[j + 1], y + size / 2)
    ps.axis_key(c.ax, Y_X, xs[0], ys[1] + size, color="white")
    x, y = 2.35, 143.12
    for word, color in (("K10-mNeonGreen", GREEN), ("; ", "black"), ("K14-H2BmCh", MAGENTA)):
        c.text(x, y, word, KEY_PT, color=color)
        x += pt.text_width(word, KEY_PT)
    x, middle = x + 8, y - 0.36 * KEY_PT
    c.ax.add_patch(Rectangle((x, middle - KEY_PT / 2), KEY_PT, KEY_PT, facecolor="#141414", edgecolor="none", zorder=6))
    c.ax.add_patch(Circle((x + KEY_PT / 2, middle), 0.34 * KEY_PT, fill=False, ec="white", lw=0.8, ls=(0, (1.2, 0.8)), zorder=7))
    c.text(x + KEY_PT + 2.5, y, "EDU", KEY_PT)
    return c.fig


def edu_circle(ax, center, oval, px_per_pt):
    """The dashed circle of the EDU (10 um in radius), which fades out from 6 to 2.5 um from the nucleus (an oval: center, half axes, angle)"""
    radius = 10 / J_UM_PER_PX
    on, off = 3 * px_per_pt / radius, 2 * px_per_pt / radius     # dash and gap as angles
    pieces, alpha = [], []
    start = 0.0
    cx, cy, a, b, turn = oval
    while start < 2 * np.pi - 1e-9:
        end = min(start + on, 2 * np.pi)
        t = np.linspace(start, end, 7)
        p = np.c_[center[0] + radius * np.cos(t), center[1] + radius * np.sin(t)]
        dx, dy = ((p[:-1] + p[1:]) / 2 - (cx + 0.5, cy + 0.5)).T
        u, v = dx * np.cos(turn) + dy * np.sin(turn), -dx * np.sin(turn) + dy * np.cos(turn)
        outside = np.maximum(0.0, (np.hypot(u / a, v / b) - 1) * np.sqrt(a * b)) * J_UM_PER_PX          # um from the nucleus
        x = np.clip((outside - 2.5) / 3.5, 0, 1)
        pieces += [p[k:k + 2] for k in range(len(p) - 1)]
        alpha += list(x * x * (3 - 2 * x))
        start = end + off
    ax.add_collection(LineCollection(pieces, colors=[(1, 1, 1, v) for v in alpha], linewidths=1.0, capstyle="butt", zorder=4))


# ── Page ──────────────────────────────────────────────────────────────────────────────────────────────────────────

PARTS = {("B", "plot"): panel_B, ("D", "images"): panel_D, ("E", "images"): panel_E, ("F", "plot"): panel_F, ("G", "plot"): panel_G,
         ("H", "plot"): panel_H, ("J", "images"): panel_J, ("E", "zoom"): zoom}


def write_page(path):
    with pt.style(title_pt=TITLE_PT):
        pt.write_page(path, PAGE, pt.draw_parts(PAGE, PARTS), [(panel, DRAWINGS / f"S4{panel}_drawing.svg", 0) for panel in "ACI"])


def main(folder, out):
    data_s.FOLDER = folder
    pt.arial_or_exit()
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    write_page(out / "S4-page.svg")
    pt.cut_panels(out / "S4-page.svg", lambda panel: out / f"S4{panel}.svg")
    print(f"wrote {out}: S4-page.svg and one SVG per panel")


if __name__ == "__main__":
    main(*sys.argv[1:])
