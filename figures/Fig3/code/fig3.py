"""Figure 3.

    python3 -B code/fig3.py <folder with Data S1 to S10> out        # out/Fig3-page.svg and one SVG per panel (Fig3A.svg ... Fig3Hprime.svg)

The plots are drawn from the paper's Data S3 (Excel) and the images and maps from images/<panel>/. Panel A and the left part of panel G are
drawings (drawings/). Every part is put at its place on the page (drawings/layout.json). Sizes and places are in points."""
import json
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parent
FIG_DIR = CODE.parent
DRAWINGS = FIG_DIR / "drawings"
IMAGES = FIG_DIR / "images"
STYLING = next((c for c in (CODE / "styling", FIG_DIR.parents[1] / "code" / "styling") if (c / "plot_style.py").is_file()), None)
if STYLING is None:
    sys.exit("code/styling not found: run from a figure folder, or from figures/Fig3 in the repository")
sys.path.insert(0, str(STYLING))
import matplotlib
matplotlib.use("Agg")
import matplotlib.ticker as ticker
import matplotlib.transforms as mtransforms
import numpy as np
import pandas as pd
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Polygon, Rectangle
from matplotlib.textpath import TextPath
from PIL import Image
from scipy import stats

import data_s
import page_layout as pl
import panel_tools as pt
import plot_style as ps
from kenward_roger import condition_test
from panel_tools import Canvas
from plot_templates import dot_error, fraction_axes, line_envelope, over_time

PAGE = json.loads((DRAWINGS / "layout.json").read_text())
FILE = {"G′": "Gprime", "H′": "Hprime"}                         # name of a primed panel in the files
LABEL_PT, KEY_PT = ps.font_pt("panel_title"), ps.font_pt("legend")
GREEN, MAGENTA, BLUE = "#008a00", "#c000c0", "#1a00bf"
HRAS = r"HRas$^{\mathrm{G12V/}{+}}$"
GROUPS = {"CTR": (ps.CONTROL_BLUE, "CTR"), "HRasG12V/+": (ps.BOTANICAL_TERRA, HRAS)}
VISITS = {"Pre-induction": "#56b4e9", "Day 3": "#e8a838", "Day 7": "#c45a4a"}
HOURS = ("0 h", "4 h", "12 h", "24 h")
REGION = dict(fc=(1.0, 0.95, 0.3, 0.30), ec="white", lw=1.0, ls=(0, (3.0, 2.0)))        # the ablated region
BAR_UM = 20.0 / 0.266667 * 0.27                                  # 20 um at the acquired pixel size in the images' um
KEY = dict(frameon=False, labelspacing=0.25, borderpad=0.0, borderaxespad=0.0)
Z_X, Y_X = {"z": (0.0, -1.0), "x": (1.0, 0.0)}, {"y": (0.0, -1.0), "x": (1.0, 0.0)}      # the axis keys' arrows


# ── Tests ─────────────────────────────────────────────────────────────────────────────────────────────────────────

def test_table(panel):
    """The values tested in panels B and C (change from preinduction at days 3 and 7) and E (level at all three visits)"""
    t = hras_table(panel)
    return t if panel == "E" else t[t["sample"] != "Pre-induction"]


def distance_test(panel):
    """(P, slopes) of panels G′ and H′: each mouse's mean of 4, 12 and 24 h per band, a line through the bands' middles, one-sample
    t-test of the mice's slopes against 0"""
    t = bands(panel)
    t = t[t["time"] != "0 h"].assign(middle=lambda d: (d["low"] + d["high"]) / 2)
    means = t.groupby(["mouse", "middle"])["percent"].mean().unstack("middle")
    slopes = np.array([np.polyfit(means.columns.to_numpy(float), row.to_numpy(float), 1)[0] for _, row in means.iterrows()])
    return float(stats.ttest_1samp(slopes, 0.0).pvalue), slopes


def picture(name):
    return np.asarray(Image.open(IMAGES / name).convert("RGB"))


# ── Panels B, C, E, F: HRas G12V and control mice ─────────────────────────────────────────────────────────────────

HRAS_PLOTS = {   # the column of the sheet, and the y axis: title, lowest, highest, step
    "B": ("Change in epidermal thickness from pre-induction (µm)", "Δ epidermal thickness (µm)", (-6, 8, 2)),
    "C": ("Change in suprabasal cell number from pre-induction (%)", "Δ suprabasal\ncell number (%)", (-40, 60, 20)),
    "E": ("K10-transcribing cells (%)", "K10-transcribing cells (%)", (0, 60, 20))}


def hras_table(panel):
    """One row per mouse and visit: animal, condition, sample (visit), y"""
    return data_s.sheet(f"Fig. 3{panel}").rename(columns={"Mouse": "animal", "Group": "condition", "Visit": "sample", HRAS_PLOTS[panel][0]: "y"})


def plot(panel):
    """The figure and axes of a panel's plot"""
    return pt.plot_figure(next(p for p in PAGE["parts"] if (p["panel"], p["part"]) == (panel, "plot")))


def panel_BCE(panel):
    """Mean and SD of the mice of each genotype over time. B and C: change from preinduction with the P of the genotype"""
    f, (ax,) = plot(panel)
    _, label, (low, high, step) = HRAS_PLOTS[panel]
    handles = over_time(ax, hras_table(panel), GROUPS, VISITS)
    if panel != "E":
        ax.axhline(0, zorder=1, **ps.REF_LINE_KW)
    ax.set_xticks(range(3), ["Pre", "Day 3", "Day 7"])
    ps.angled_xticklabels(ax)
    ax.set_ylim(low, high)
    ax.yaxis.set_major_locator(ticker.MultipleLocator(step))
    ax.set_ylabel(label)
    w, h = pt.plot_area(ax)
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(1 / w, 1 / h), handlelength=ps.KEY_LINE_PT / KEY_PT,
              handletextpad=ps.KEY_GAP_PT / KEY_PT, **KEY)
    if panel == "E":
        ax.set_title("All epidermal\ncells", fontsize=LABEL_PT, linespacing=1.0, pad=9.31)
    else:
        ps.sig_bracket(ax, ps.stars(condition_test(test_table(panel))[0]), "condition")
    ps.standard_axis_ticks(f)
    return f


def panel_F():
    """K10-transcribing cells by distance from the collagen as a fraction of the thickness of the field: mean and SEM of the mice in bins of 0.05. Both
    are smoothed over 3 bins"""
    t = data_s.sheet("Fig. 3F curve")
    thickness = data_s.sheet("Fig. 3B").groupby("Group")["Epidermal thickness (µm)"].mean()["CTR"]
    f, axes = plot("F")
    for ax, (group, (_, genotype)) in zip(axes, GROUPS.items()):
        for visit, color in VISITS.items():
            curve = t[(t["Group"] == group) & (t["Visit"] == visit)]
            line_envelope(ax, curve["Fractional distance from collagen (bin center)"], curve["Plotted line: mean, 3-bin rolling (%)"],
                          curve["Plotted band: SEM, 3-bin rolling (%)"], color=color, label=visit.replace("-", ""))
        fraction_axes(ax, thickness, KEY_PT)
        ax.set_title(genotype, pad=14.0)
    left, right = axes
    left.set_ylabel("K10-transcribing cells (%)")
    right.tick_params(axis="y", which="both", left=False, labelleft=False)
    boxes = [ax.get_position() for ax in axes]
    middle = 1 + (boxes[1].x0 - boxes[0].x1) / boxes[0].width / 2          # of the two plots in widths of the left one
    under = lambda d: left.transAxes + mtransforms.ScaledTranslation(0, -d / 72, f.dpi_scale_trans)          # noqa: E731
    left.text(middle, 0, "Fractional distance from collagen", transform=under(16.47), ha="center", va="top", fontsize=LABEL_PT, weight="bold")
    left.legend(*left.get_legend_handles_labels(), loc="upper center", ncol=3, bbox_to_anchor=(middle, 0), bbox_transform=under(24.73),
                handlelength=1.0, handletextpad=0.4, columnspacing=1.2, **{**KEY, "borderpad": 0.2})
    ps.standard_axis_ticks(f)
    return f


# ── Panels B, D: images ───────────────────────────────────────────────────────────────────────────────────────────

def images_B():
    x, y, w, h = 12.0, 12.0, 210.1884200945459, 98.36308204645096
    c = Canvas(224.1884200945459, 124.98808204645096)
    c.tile(x, y, w, h, picture("B/Fig3B_images.png"))
    marks = json.loads((IMAGES / "B/Fig3B_images.json").read_text())
    for x0, x1, at in marks["arrows"]:
        ps.draw_revisit_arrow(c.ax, x + x0 * w, x + x1 * w, y + at * h, zorder=6)
    for at, name in ((61.87274105922757, "Preinduction (Pre)"), (171.4649712987004, "Day 7")):
        c.text(at, y - 4, name, LABEL_PT, ha="center")
    for at, name in ((33.26769341544886, "CTR"), (88.88271169684762, HRAS)):
        c.text(x - 3, at, name, LABEL_PT, ha="center", va="bottom", rotation=90)
    key = ps.axis_key(c.ax, Z_X, 12.104211697735684, 109.89200263729876, color="white")
    for x0, x1, at in marks["lines"]:
        c.dashed_line([(x + x0 * w, y + at * h), (x + x1 * w, y + at * h)], key)
    c.scale_bar(222.22051347842003, 109.92759998229062, 28.262325517749375)
    c.words(x, 120.36308204645096 + 1.8, [("K14-H2BmCh", MAGENTA), ("; ", "black"), ("SHG", BLUE)])
    return c.fig


def images_D(stain):
    """The K10 or K14 images with control above HRas"""
    w, h = 92.72758196788782, 118.44374681744013
    x, y = 12.0, 24.871 if stain == "K10" else 12.0
    c = Canvas(*((203.45516393577563, 166.56474681744012) if stain == "K10" else (106.72758196788782, 145.06874681744011)))
    c.tile(x, y, w, h, picture(f"D/Fig3D_{stain}.png"))
    if stain == "K10":
        c.ax.plot([x, 201.45516393577563], [11.785, 11.785], color="black", lw=0.6, solid_capstyle="butt")
        c.text(106.72758196788782, 8.0, "Day 7", LABEL_PT, ha="center")
    c.text(x + w / 2, y - 4, stain, LABEL_PT, ha="center")
    keys = [[(f"anti-{stain} protein", GREEN)]]
    if stain == "K10":
        for at, name in ((54.10846543061135, "CTR"), (114.0772813868288, HRAS)):
            c.text(x - 3, at, name, LABEL_PT, ha="center", va="bottom", rotation=90)
        key = ps.axis_key(c.ax, Z_X, 12.04588361363198, 143.198437192187, color="white")
        for line in json.loads((IMAGES / "D/Fig3D_K10_lines.json").read_text()).values():
            c.dashed_line([(x + px * w, y + py * h) for px, py in line], key)
        keys = [keys[0] + [(";", "black")], [("K14-H2BmCh", MAGENTA), ("; ", "black"), ("SHG", BLUE)]]
    else:
        c.scale_bar(104.70837487380932, 130.327437192187, 23.750478344272)
    for i, words in enumerate(keys):
        c.words(x, y + h + 10.0 + i * 1.15 * KEY_PT, words)
    return c.fig


# ── Panels G, G′, H, H′: laser ablation of one EDU ────────────────────────────────────────────────────────────────

BAND_COLORS = {0: ps.LAYER_COLORS["Spinous"], 20: "#f0a030", 60: ps.CONTROL_BLUE}           # by the band's lower end (um)
RING_COLORS = (ps.LAYER_COLORS["Spinous"], "#ffa500", ps.CONTROL_BLUE)
G_X, G_TILE = (9.302110366778168, 66.91166334233989, 124.5212163179016, 182.1372937396929), 46.06128549134735       # left edges, side
G_PICTURE_X, G_PT_PER_PX = (9.278650633750843, 66.91484769380486, 124.49579182324803, 182.0767359526912), 46.13619706005401 / 835
G_TOP, G_HEIGHT = 13.290561616067922, 120.34961369025956
G_ROWS = {"suprabasal": 36.32120436174158, "basal": 83.65606175709625, "Reslice": 120.82159103676939}               # centers


def bands(panel):
    """One row per mouse, time and band of distance from the ablated region: its ends (um), its name and the percent of 0 h"""
    quantity = {"G′": "Basal cell density", "H′": "K10-transcribing cells"}[panel]
    return data_s.sheet(f"Fig. 3{panel}").rename(columns={"Mouse": "mouse", "Time after ablation": "time", "Distance band from the ablated-region edge": "band",
                                                         "Band inner edge (µm)": "low", "Band outer edge (µm)": "high",
                                                         f"{quantity} (% of the mouse's 0 hours)": "percent"})


def tiles_G():
    """Top and side views of the ablated region over time"""
    geometry = json.loads((IMAGES / "G/Fig3G_tiles.json").read_text())
    c = Canvas(230.21293301274517, 147.15028343561383)
    pixels, x = picture("G/Fig3G_tiles.png"), 0
    for left, width in zip(G_PICTURE_X, geometry["columns_px"]):
        c.tile(left, G_TOP, width * G_PT_PER_PX, G_HEIGHT, pixels[:, x:x + width])
        x += width
    for k in range(3):
        for y in (36.294514852411695, 83.6279792546845, 120.79883286347052):
            ps.draw_revisit_arrow(c.ax, G_PICTURE_X[k + 1] - ps.REVISIT_ARROW_GAP_PT, G_PICTURE_X[k + 1], y, zorder=6)
    for x, visit in zip(G_X, HOURS):
        c.text(x + G_TILE / 2, 10.929738171108482, visit, LABEL_PT, ha="center")
    for name, y in G_ROWS.items():
        c.text(G_X[0] - 3, y, name, KEY_PT, ha="center", va="bottom", rotation=90)
    bottom = 133.65028343561383                                  # of the side views
    ps.axis_key(c.ax, Y_X, G_X[0], 106.68670450276996, color="white")
    key = ps.axis_key(c.ax, Z_X, G_X[0], bottom, color="white")
    x = c.words(9.304850429670342, bottom + 8.5, [("Max projection", "black"), (";  ", "black"), ("K14-H2BmCh", MAGENTA), ("; ", "black"),
                                                  ("SHG", BLUE), (";  ", "black")])
    w, h = 8.330363055570528, 8.450509229295374
    ax = c.tile(x, 135.30002882096613, w, h)
    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)
    ax.add_patch(Rectangle((0, 0), w, h, fc="black", ec="none", zorder=0))
    ax.add_patch(Circle((w / 2, h / 2), 0.44 * w, zorder=1, **REGION))
    c.text(x + w + 2, bottom + 8.5, "Ablated region", KEY_PT)
    length = BAR_UM / geometry["tile_um"] * G_TILE
    c.scale_bar(G_X[3] + G_TILE, bottom, length)
    # the collagen and the two edges of the ablated region in the side views
    low, high = geometry["side_view_um"]
    height = bottom - 107.99289863792498
    collagen = bottom + low / (high - low) * height
    for x in G_X:
        end = G_X[3] + G_TILE - ps.SCALE_BAR_INSET_PT - length - 1.5 if x == G_X[3] else x + G_TILE
        c.dashed_line([(x, collagen), (end, collagen)], key if x == G_X[0] else None)
    for x in G_X:
        for side in (-1, 1):
            edge = x + (geometry["circle_center_um"][0] + side * geometry["circle_radius_um"]) / geometry["tile_um"] * G_TILE
            start = 127.10555687311384 if (x, side) == (G_X[0], -1) else collagen                # above the axis key
            c.dashed_line([(edge, start), (edge, bottom - height)])
    return c.fig


def map_Gprime():
    """The basal nuclei around the ablated region by distance from its edge"""
    size, top = 128.1856230305, 11.34
    m = json.loads((IMAGES / "Gprime/Fig3Gprime_map.json").read_text())
    side = m["field_um"]
    c = Canvas(size + 2, top + size + 1)
    ax = c.tile(1.0, top, size, size)
    square(ax, picture("Gprime/Fig3Gprime_map.png"), side)
    ax.add_patch(Circle(m["center_um"], m["circle_radius_um"], zorder=5, **REGION))
    map_bar(ax, side, size)
    c.text(1 + size / 2, 8.5 - 0.9, "Basal stem cell layer", LABEL_PT, ha="center")
    ps.axis_key(c.ax, Y_X, 1.0, top + size, color="white")
    return c.fig


def square(ax, image, side, **kw):
    ax.set_xlim(0, side)
    ax.set_ylim(side, 0)
    ax.patch.set_visible(False)
    shown = ax.imshow(image, extent=(0, side, side, 0), interpolation="none", zorder=1, **kw)
    shown.set_clip_path(Rectangle((0, 0), side, side, transform=ax.transData))


def map_bar(ax, side, size):
    """The scale bar of a map of side um drawn size pt wide"""
    x, y = side - ps.SCALE_BAR_INSET_PT * side / size, side - (ps.SCALE_BAR_INSET_PT + ps.SCALE_BAR_PT / 2) * side / size
    ax.plot([x - BAR_UM, x], [y, y], color="white", lw=ps.SCALE_BAR_PT, solid_capstyle="butt", zorder=6)


H_SCALE = 1.05572937280614
H_TILE, H_X = 105.61 * H_SCALE, tuple(x * H_SCALE for x in (0.0, 113.03, 226.05, 339.08))
H_DOT_PT = 1.43 * 1.5 * 105.61 / (231.66 * 122.2 / 230.0) * H_SCALE


def maps_H():
    """All nuclei of the ablated field over time and the transcribing ones. In the ablated region only live nuclei count: ablated tissue
    is autofluorescent"""
    m = json.loads((IMAGES / "H/Fig3H_map.json").read_text())
    sites = pd.read_csv(IMAGES / "H/Fig3H_sites.csv")
    sites = sites[sites["in_square"]]
    side, top = m["side_um"], 14.0
    c = Canvas(444.69 * H_SCALE + 2, 163.99557906205644)
    for j, visit in enumerate(HOURS):
        ax = c.tile(H_X[j], top, H_TILE, H_TILE)
        labels = np.load(IMAGES / f"H/Fig3H_nuclei_{visit.replace(' ', '')}.npz")["labels"]
        square(ax, pt.mask_image(labels, ps.MASK_GRAY), side, resample=False)
        s = sites[sites["tp"] == visit.replace(" ", "")]
        for shown, zorder in ((s[~s["in_region"]], 3), (s[s["in_region"] & s["live"]], 6)):
            if zorder == 3 or j:
                ax.scatter(shown["x_um"], shown["y_um"], s=H_DOT_PT ** 2, c="#00ff00", lw=0, zorder=zorder)
        for distance, color in zip((20, 60, 100), RING_COLORS):
            ax.add_patch(Circle(m["center_um"], m["r_um"] + distance, fill=False, ec=color, lw=ps.DOT_ERROR_LW_PT, zorder=4))
        ax.add_patch(Circle(m["center_um"], m["r_um"], zorder=5, **REGION))
        if j == 3:
            map_bar(ax, side, H_TILE)
        if j:
            left = (0.0, 113.03, 226.05)[j - 1] + 105.61         # the arrow from the map before
            x0, tip, y = (left + 1.03) * H_SCALE, (left + 6.55) * H_SCALE, top + 53.88 * H_SCALE
            base, half = tip - (6.55 - 4.15) * H_SCALE * 1.5, 2.04 * H_SCALE * 1.5 / 2
            c.ax.plot([x0, base + 0.05], [y, y], color="black", lw=H_SCALE, solid_capstyle="butt")
            c.ax.add_patch(Polygon([(base, y - half), (tip, y), (base, y + half)], closed=True, fc="black", ec="none"))
    for x, visit in zip(H_X, HOURS):
        c.text(x + H_TILE / 2, top + H_TILE + 2 + LABEL_PT * 0.75, visit, LABEL_PT, ha="center")
    ps.axis_key(c.ax, Y_X, 0.0, top + H_TILE, color="white")
    middle = 444.69 * H_SCALE / 2
    c.text(middle, 8.0, "All epidermal cells", LABEL_PT, ha="center")
    c.ax.plot([H_TILE / 2, 444.69 * H_SCALE - H_TILE / 2], [11.0, 11.0], color="black", lw=0.6)
    y = top + H_TILE + 20.5
    x = c.words(0, y, [("Active transcription site", "#3cb43c"), ("; ", "black"), ("Epidermal nuclei masks", "#808080")]) + 10
    for name, color in zip(("0–20 µm", "20–60 µm", "60–100 µm"), RING_COLORS):
        c.ax.plot([x + 0.5, x + 0.5 + ps.KEY_LINE_PT], [y - 0.3 * KEY_PT] * 2, color=color, lw=ps.DATA_LW_PT)
        c.ax.plot([x + 0.5 + ps.KEY_LINE_PT / 2], [y - 0.3 * KEY_PT], marker="o", ms=4.0, mfc="#ffffff", mec=color, mew=1.0)
        x += 0.5 + ps.KEY_LINE_PT + ps.KEY_GAP_PT
        c.text(x, y, name, KEY_PT)
        x += pt.text_width(name, KEY_PT) + 8
    c.text(x - 5, y, "from ablation", KEY_PT)
    return c.fig


def plot_bands(panel):
    """Density of basal cells (G′) or K10-transcribing cells (H′) by distance from the ablated region relative to 0 h: mean and SD of
    4 mice"""
    f, (ax,) = plot(panel)
    ax.axhline(100, zorder=1, **ps.REF_LINE_KW)
    handles = []
    for low, t in bands(panel).groupby("low"):
        color = BAND_COLORS[low]
        dot_error(ax, {time: t.loc[t["time"] == time, "percent"].to_numpy() for time in HOURS}, color=color)
        handles.append(Line2D([0], [0], color=color, marker="o", linestyle="-", markersize=4, markerfacecolor="white",
                              markeredgecolor=color, label=t["band"].iloc[0].replace("-", "–")))
    ax.set_ylim(0, 150)
    ax.set_yticks(range(0, 151, 25))
    ax.set_ylabel("K10-transcribing cells (% of 0 h)" if panel == "H′" else "Basal cell density\n(% of 0 h)")
    if panel == "H′":
        ax.set_title("All epidermal\ncells", fontsize=LABEL_PT, linespacing=1.0, pad=9.31)
    ps.angled_xticklabels(ax)
    under = lambda d: ax.transAxes + mtransforms.ScaledTranslation(0, -d / 72, f.dpi_scale_trans)          # noqa: E731
    key = dict(loc="upper center", bbox_to_anchor=(0.37887282384184123, 0), handlelength=1.0, handletextpad=0.4, **{**KEY, "borderpad": 0.2})
    first = ax.legend(handles=handles[:2], bbox_transform=under(26.476593052280442), ncol=2, columnspacing=0.8, **key)
    ax.add_artist(first)
    ax.legend(handles=handles[2:], bbox_transform=under(35.196593052280434), **key)
    distance_mark(ax, distance_test(panel)[0])
    ps.standard_axis_ticks(f)
    return f


def distance_mark(ax, p):
    """The mark of the test: a bracket right of the last visit from the lowest to the highest band. The line at 100 % ends before it"""
    if p >= 0.05:
        return
    f = ax.figure
    f.canvas.draw()
    curves = [line for line in ax.lines if len(line.get_xdata()) == len(HOURS)]
    last = max(line.get_xdata()[-1] for line in curves)
    ends = [line.get_ydata()[-1] for line in curves]
    to_pt = lambda x, y: ax.transData.transform((x, y)) * 72 / f.dpi          # noqa: E731
    to_data = lambda x, y: ax.transData.inverted().transform(np.array([x, y]) * f.dpi / 72)          # noqa: E731
    right = to_pt(last, 0)[0] + ps.marks_reach(ax, last)
    x, low = to_data(right + ps.SIG_GAP_PT, to_pt(last, min(ends))[1])
    tick, high = to_data(right + ps.SIG_GAP_PT - ps.SIG_TICK_PT, to_pt(last, max(ends))[1])
    line = dict(color=ax.spines["left"].get_edgecolor(), lw=ax.spines["left"].get_linewidth())
    ax.plot([tick, x, x, tick], [low, low, high, high], clip_on=False, solid_capstyle="butt", scalex=False, scaley=False, **line)
    mark = ps.stars(p)
    ink = TextPath((0, 0), mark, prop=FontProperties(family="Arial", weight="bold", size=ps.STAR_PT)).get_extents()
    at = mtransforms.offset_copy(ax.transData, fig=f, x=ps.STAR_GAP_PT + ink.y1, y=-(ink.x0 + ink.x1) / 2, units="points")
    ax.text(x, (low + high) / 2, mark, transform=at, ha="left", va="baseline", fontsize=ps.STAR_PT, weight="bold", color=line["color"],
            rotation=90, rotation_mode="anchor", clip_on=False)
    reference = next(line for line in ax.lines if line.get_linestyle() == "--")
    end = reference.get_transform().inverted().transform(((right - 1.5) * f.dpi / 72, 0))[0]
    reference.set_xdata([reference.get_xdata()[0], end])


# ── Page ──────────────────────────────────────────────────────────────────────────────────────────────────────────

PARTS = {("B", "plot"): lambda: panel_BCE("B"), ("C", "plot"): lambda: panel_BCE("C"), ("E", "plot"): lambda: panel_BCE("E"),
         ("F", "plot"): panel_F, ("H′", "plot"): lambda: plot_bands("H′"), ("B", "images"): images_B,
         ("D", "K10"): lambda: images_D("K10"), ("D", "K14"): lambda: images_D("K14"), ("G", "tiles"): tiles_G, ("H", "maps"): maps_H,
         ("G′", "map"): map_Gprime, ("G′", "plot"): lambda: plot_bands("G′")}


def write_page(path):
    with pt.style():
        pt.write_page(path, PAGE, pt.draw_parts(PAGE, PARTS), [(panel, DRAWINGS / f"Fig3{panel}_drawing.svg", 0) for panel in "AG"])
    path.write_bytes(pl.pack_rows(path.read_bytes()))


def main(folder, out):
    data_s.FOLDER = folder
    pt.arial_or_exit()
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    write_page(out / "Fig3-page.svg")
    pt.cut_panels(out / "Fig3-page.svg", lambda panel: out / f"Fig3{FILE.get(panel, panel)}.svg")
    print(f"wrote {out}: Fig3-page.svg and one SVG per panel")


if __name__ == "__main__":
    main(*sys.argv[1:])
