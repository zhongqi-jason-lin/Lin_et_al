"""Figure 2.

    python3 -B code/fig2.py <folder with Data S1 to S10> out        # out/Fig2-page.svg and one SVG per panel (Fig2A.svg ... Fig2G.svg, E′: Fig2Eprime.svg)

The plots are drawn from the paper's Data S2 (Excel) and panel E from the images (images/E/). The sketch of panel A and panel G are drawings
(drawings/). In panel G this script draws two parts from the data of A and B. All are put at their places on the page (drawings/layout.json),
and each row is then set to one gap between its panels. Sizes and places are in points."""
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
    sys.exit("code/styling not found: run from a figure folder, or from figures/Fig2 in the repository")
sys.path.insert(0, str(STYLING))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse, Rectangle
from matplotlib.transforms import offset_copy
from skimage.segmentation import find_boundaries

import data_s
import page_layout as pl
import panel_tools as pt
import plot_style as ps
from plot_templates import dot_error, line_envelope

PAGE = json.loads((DRAWINGS / "layout.json").read_text())
TITLE_PT, KEY_PT = ps.font_pt("axis_title"), ps.font_pt("legend")
CLASSES = ("low", "mid", "high")                                 # burst classes
KEY = dict(frameon=False, handlelength=ps.KEY_LINE_PT / KEY_PT, handletextpad=ps.KEY_GAP_PT / KEY_PT)


def plot(panel):
    return pt.plot_figure(next(p for p in PAGE["parts"] if p["panel"] == panel))


def words(f, x, y, s, size=TITLE_PT, ha="center"):
    """Text at a place on a figure (pt from its top left corner)"""
    w, h = (v * 72 for v in f.get_size_inches())
    f.text(x / w, 1 - y / h, s, ha=ha, va="baseline", fontsize=size)


# ── Panel A ───────────────────────────────────────────────────────────────────────────────────────────────────────

def map_cells():
    """The basal cells of one movie: x, y (um) and label, their burst class or inactive"""
    t = data_s.sheet("Fig. 2A map")
    return t[["X (µm)", "Y (µm)"]].set_axis(["x", "y"], axis=1).assign(label=t["Modality"].str.lower())


def panel_A_map():
    """Dashed: the cells whose neighbors up to 30 um away lie in the field"""
    f, (ax,) = plot("A")
    cells = map_cells()
    handles = [ax.scatter(*cells.loc[cells["label"] == name, ["x", "y"]].to_numpy().T, c=color, s=size, edgecolor="none", label=name.capitalize(), zorder=z)
               for name, color, size, z in (("inactive", "#d0d0d0", 3.2, 1), *((name, ps.BASAL_CLUSTER_COLORS[name], 6.3, 2) for name in CLASSES))]
    (x0, y0), (x1, y1) = cells[["x", "y"]].min() + 30, cells[["x", "y"]].max() - 30
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, lw=1.0, edgecolor="#555555", facecolor="none", ls=(0, (3, 2)), zorder=3))
    ax.set_xlim(-4.181895591663355, 172.44345190310187)
    ax.set_ylim(-3.856752612932854, 173.7112076872943)
    ax.set_xticks(range(0, 151, 50))
    ax.set_yticks(range(0, 151, 25))
    ax.set_xlabel("X (µm)")
    ax.set_ylabel("Y (µm)")
    ax.xaxis.label.set(x=0.4822054534101195, va="center")
    ax.yaxis.label.set(y=0.47902661171396466, va="center")
    f.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.0085645058, 0.0236135946), ncol=4, frameon=False, handlelength=1.0, handletextpad=0.3,
             columnspacing=0.6, borderaxespad=0)
    words(f, 78.435844, 9.986653, "Basal stem cell layer")
    ps.standard_axis_ticks(f)
    return f


def panel_A_ripley():
    """Ripley's dL of the cells of a class, or of one class around another: mean of 4 mice scaled so that shuffled labels stay within -1 and 1
    (global envelope). A curve starts where a mouse has a pair of cells. Dagger: significant with the mouse as the unit. Lines: distances of the
    first, second and third neighbor"""
    f, axes = plot("A_part3")
    t = data_s.sheet("Fig. 2A ripley")
    alike = {name.capitalize(): color for name, color in ps.BASAL_CLUSTER_COLORS.items()}
    between = {"Low × Mid": ps.BOTANICAL_FERN, "Low × High": ps.BOTANICAL_MARIGOLD, "Mid × High": ps.BOTANICAL_TERRA}
    for ax, title, curves, key_x in zip(axes, ("Homotypic", "Heterotypic"), (alike, between), (0.4194441239977194, 0.7241216616165196)):
        for name, color in curves.items():
            c = t[t["Curve"] == name]
            ax.plot(c["Distance r (µm)"], c["Normalized ΔL"], color=color, lw=1.15, label=name + (" †" if (c["Marked †"] == "yes").all() else ""), zorder=3)
        ax.axhspan(-1, 1, color="#9e9e9e", alpha=0.12, zorder=0)
        for y in (1, -1):
            ax.axhline(y, color="#555", ls="--", lw=1.0)
        ax.axhline(0, **ps.REF_LINE_KW)
        ax.set_xlim(2.91, 31.29)
        ax.set_ylim(-1.2324652747859524, 2.838489655947356)
        ax.set_xticks([10, 20, 30])
        ax.set_yticks([-1, -0.5, 0, 0.5, 1], ["-1.0", "-0.5", "0.0", "0.5", "1.0"])
        ax.set_xlabel("Distance r (µm)")
        ax.set_title(title, pad=8.789184)
        ax.legend(loc="lower left", bbox_to_anchor=(key_x, 0.6734888697709313), bbox_transform=f.transFigure, labelspacing=0.25, borderaxespad=0, **KEY)
        for r, word, dx, side in ((10, "1°", 0.91, "left"), (20, "2°", 0.91, "left"), (30, "3°", -0.91, "right")):
            top = 1 + 6.75 / pt.plot_area(ax)[1] * np.ptp(ax.get_ylim())
            ax.plot([r, r], [ax.get_ylim()[0], top], color="black", alpha=GUIDE_ALPHA, lw=0.5, ls=(0, (5, 2.16)), zorder=1, scaley=False)
            ax.text(r, 1, word, transform=offset_copy(ax.transData, fig=f, x=dx, y=4, units="points"), ha=side, va="baseline", fontsize=KEY_PT, alpha=0.6)
        ax.text(10, 1, "neighbor", transform=offset_copy(ax.transData, fig=f, x=14.668740, y=15.26, units="points"), ha="right", va="baseline",
                fontsize=KEY_PT, alpha=0.6)
    axes[0].set_ylabel("Normalized Ripley's ΔL")
    words(f, 129.749871, 4.514536, "Basal stem cell layer")
    ps.standard_axis_ticks(f)
    return f


GUIDE_ALPHA = 0.5


# ── Panels B and D: by distance from the collagen ──────────────────────────────────────────────────────────────────

def modality_shares():
    """{burst class: percent of the ever-active cells by distance from the collagen (mean and SEM of the mice)}"""
    t = data_s.sheet("Fig. 2B").set_index("Window center, distance from collagen (µm)")
    columns = {"Ever-active cells in this modality, mean of 4 mice (%)": "mean", "SEM across mice (%)": "sem"}
    return {name: t.loc[t["Modality"] == name.capitalize(), list(columns)].rename(columns=columns) for name in CLASSES}


def height_axes(ax, name):
    ax.set_xlim(0, 25)
    ax.set_ylim(0, 100)
    ax.set_xticks(range(0, 26, 5))
    ax.set_yticks(range(0, 101, 20))
    ax.set_xlabel("Distance from collagen (µm)")
    ax.set_ylabel(name)
    ps.draw_layer_row(ax)


def panel_B():
    f, (ax,) = plot("B")
    for name, t in modality_shares().items():
        color = ps.BASAL_CLUSTER_COLORS[name]
        ax.fill_between(t.index, t["mean"] - t["sem"], t["mean"] + t["sem"], color=color, alpha=0.2, linewidth=0)
        ax.plot(t.index, t["mean"], color=color, label=name.capitalize(), linewidth=1.21)
    height_axes(ax, "Ever-active cells (%)")
    ax.xaxis.label.set_x(0.48989430649743854)
    for layer in ax.texts:
        layer.xy = layer.xy[0] + 0.719473 / (pt.plot_area(ax)[0] / 25), layer.xy[1]
    ax.legend(loc="upper right", bbox_to_anchor=(1.1186172467503603, 1.0), borderaxespad=0.4, labelspacing=0.3, **KEY)
    ps.standard_axis_ticks(f)
    return f


def panel_D():
    """Mean of 4 mice in each frame of the movies (every 5 min)"""
    f, (ax,) = plot("D")
    for _, t in data_s.sheet("Fig. 2D").groupby("Time in the analysis window (min)"):
        ax.plot(t["Window center, distance from collagen (µm)"], t["K10-transcribing cells, mean of 4 mice (%)"], color="#444444", alpha=0.4, linewidth=0.5,
                zorder=3)
    height_axes(ax, "K10-transcribing cells (%)")
    ax.legend([Line2D([], [], color="#444444", linewidth=1.16)], ["5 min"], loc="upper left", bbox_to_anchor=(1, 1), borderaxespad=0, labelspacing=0.3,
              bbox_transform=offset_copy(ax.transAxes, fig=f, x=-40.65, y=-0.75, units="points"), **KEY)
    ps.standard_axis_ticks(f)
    return f


# ── Panels C and E′: all epidermal cells ──────────────────────────────────────────────────────────────────────────

def share_over_time(panel, groups):
    """Mean and SD of the mice. Dots: mice"""
    f, (ax,) = plot(panel)
    dot_error(ax, groups, dots=dict(size=9.0, alpha=0.9, spread=0.2, color="#4d4d4d"), marker_size=4.6, line_width=0.9, markeredgewidth=0.9)
    ax.set_xlim(-0.6626591230551626, 3.6867043847241865)
    ax.set_ylim(0, 60)
    ax.set_xticks(range(len(groups)), list(groups), rotation=45, ha="right", rotation_mode="anchor")
    ax.tick_params(axis="x", pad=plt.rcParams["xtick.major.pad"] - 1.352)
    ax.set_yticks([0, 20, 40, 60])
    ax.set_ylabel("K10-transcribing cells (%)")
    ax.set_title("All epidermal\ncells", linespacing=1.0)
    ps.standard_axis_ticks(f)
    return f


def panel_C():
    share = data_s.sheet("Fig. 2C").groupby("Time in the analysis window (min)")["K10-transcribing cells (%)"]
    return share_over_time("C", {f"{minutes} min": of_mice for minutes, of_mice in share})


VISITS = ("0 h", "12 h", "24 h", "7 days")


def panel_Eprime():
    share = data_s.sheet("Fig. 2E′").groupby("Visit")["K10-transcribing cells (%)"]
    return share_over_time("E′", {visit: share.get_group(visit) for visit in VISITS})


# ── Panel F ───────────────────────────────────────────────────────────────────────────────────────────────────────

def panel_F():
    """Mean and SEM of the mice per 1 um of distance from the collagen. Both are smoothed over 3 bins"""
    f, (ax,) = plot("F")
    curves = data_s.sheet("Fig. 2F").groupby("Visit")
    for visit, color in zip(VISITS, (*ps.VISIT_GRAY_RAMP, ps.VISIT_HIGHLIGHT)):
        t = curves.get_group(visit)
        line_envelope(ax, t["Bin center, distance from collagen (µm)"], t["K10-transcribing cells, mean of 3 mice, 3-bin rolling mean (%)"],
                      t["SEM across mice, 3-bin rolling mean (%)"], color=color, label=visit, linewidth=1.16)
    height_axes(ax, "K10-transcribing cells (%)")
    ax.legend(loc="upper right", borderaxespad=0.1, labelspacing=0.15, **KEY)
    ps.standard_axis_ticks(f)
    return f


# ── Panel E ───────────────────────────────────────────────────────────────────────────────────────────────────────

E_PX, E_TILE = 254, 72.2519                                      # a tile: pixels, pt
FOLLOWED = np.array(to_rgb("#40e0d0"))                           # the same cells across revisits
INK, SITE = "#231f20", "#03f403"


def panel_E():
    """Images (top) and the nuclei with their transcription sites (bottom) of the basal stem cell layer at four visits"""
    c = pt.Canvas(344.4744, 199.3438)
    xs, rows = [16.92 + k * 83.7519 for k in range(4)], (15.24, 102.0919)
    sites = pd.read_csv(IMAGES / "E/Fig2E_sites.csv")
    followed = json.loads((IMAGES / "E/Fig2E_followed_cells.json").read_text())
    for x, visit, name in zip(xs, ("0h", "12h", "24h", "168h"), VISITS):
        image = np.asarray(plt.imread(IMAGES / f"E/Fig2E_image_{visit}.png"))[..., :3].astype(float)
        nuclei = np.load(IMAGES / f"E/Fig2E_nuclei_{visit}.npz")
        same = np.isin(nuclei["map"], followed.get(visit, []))
        h2b, mcp = image[..., 0], image[..., 1]
        image[same] = np.dstack([h2b * FOLLOWED[0], np.maximum(h2b * FOLLOWED[1], mcp), h2b * FOLLOWED[2]])[same]
        masks = pt.mask_image(nuclei["map"], ps.MASK_GRAY)
        masks[same & ~find_boundaries(nuclei["map"], mode="inner")] = np.round(FOLLOWED * 255)
        axes = []
        for y, pixels in zip(rows, (np.round(image * 255).astype(np.uint8), masks)):
            ax = c.tile(x, y, E_TILE, E_TILE)
            ax.imshow(pixels, extent=(-0.5, E_PX - 0.5, E_PX - 0.5, -0.5), interpolation="none", resample=False)
            axes.append(ax)
        t = sites[sites["visit"] == visit]
        for label in sorted(t["label"]):
            axes[0].contour(nuclei[f"f{label}"].astype(float), [0.5], colors="white", linewidths=0.75, linestyles=[(0, (2.0, 1.5))], zorder=6)
        axes[1].scatter(t["x"], t["y"], s=2.4 ** 2, c=SITE, edgecolors=INK, lw=0.4, zorder=3)
        c.text(x + E_TILE / 2, 12.64, name, TITLE_PT, ha="center")
        if x > xs[0]:
            for y in rows:
                ps.draw_revisit_arrow(c.ax, x - ps.REVISIT_ARROW_GAP_PT, x, y + E_TILE / 2)
    right, bottom, length = xs[-1] + E_TILE - ps.SCALE_BAR_INSET_PT, rows[1] + E_TILE - ps.SCALE_BAR_INSET_PT - ps.SCALE_BAR_PT / 2, 20 / 0.266667 * E_TILE / E_PX
    c.ax.plot([right - length, right], [bottom, bottom], color="white", lw=ps.SCALE_BAR_PT, solid_capstyle="butt")
    ps.axis_key(c.ax, {"y": (0.0, -1.0), "x": (1.0, 0.0)}, xs[0], rows[1] + E_TILE, color="white")
    c.text(10.9, (rows[0] + rows[1] + E_TILE) / 2, "Basal stem cell layer", TITLE_PT, ha="center", va="center", rotation=90)
    y = 97.0919
    c.text(16.62, y, "K10MS2", KEY_PT, color=ps.CHANNEL_GREEN)
    c.text(45.84, y - 2.6, "/+", ps.SUPERSCRIPT_PT, color=ps.CHANNEL_GREEN)
    for x, word, color in ((51.42, "; MCP-GFP", ps.CHANNEL_GREEN), (90.84, "; ", INK), (95.46, "K14-H2BmCh", "#ff00ff"), (143.52, "; ", INK),
                           (156.34, "Active cell", INK)):
        c.text(x, y, word, KEY_PT, color=color)
    c.ax.add_patch(Rectangle((147.94, y - 5.9), 7.6, 6.4, fc="black", ec="none"))
    c.ax.add_patch(Ellipse((151.74, y - 2.7), 5.6, 4.4, fill=False, ec="white", lw=0.75, ls=(0, (2.0, 1.5))))
    y = 183.9438
    for x, word, color in ((16.62, "Active transcription site", "#3cb43c"), (102.24, "; ", "black"), (106.86, "Nuclei masks", "#808080"), (154.86, "; ", "black"),
                           (167.68, "The same cells across revisits", INK)):
        c.text(x, y, word, KEY_PT, color=color)
    c.ax.add_patch(Rectangle((159.28, y - 5.9), 7.6, 6.4, fc="black", ec="none"))
    c.ax.add_patch(Ellipse((163.08, y - 2.7), 6.6, 5.2, fc=FOLLOWED, ec="none"))
    return c.fig


# ── Panel G ───────────────────────────────────────────────────────────────────────────────────────────────────────

G_AT = 263.58, 393.6888                                          # the drawing's top left corner on the page


def number(v, digits=3):
    return f"{v:.{digits}f}".rstrip("0").rstrip(".")


def cells_around(spheres):
    """The cells of panel A's map around one high cell (56 x 56 um) as spheres: {label: sphere of the drawing's key}"""
    per_um = 48.025 / 56
    size = 4.6 * per_um / 0.85
    cells = map_cells()
    high = cells[cells["label"] == "high"]
    middle = (np.hypot(high["x"] - 79.8, high["y"] - 82.0)).idxmin()
    dx, dy = cells["x"] - cells["x"][middle], cells["y"] - cells["y"][middle]
    half = 28 - size / 2 / per_um
    near = cells[(dx.abs() <= half) & (dy.abs() <= half)]
    out = []
    for q in (*near.index[near["label"] == "inactive"], *near.index[near["label"] != "inactive"]):
        label = near["label"][q]
        w = size * (0.72 if label == "inactive" else 1.15 if q == middle else 1.0)
        h = w * {"inactive": 1.04702, "low": 1.0357, "mid": 1.0482, "high": 1.0471}[label]
        x, y = (round(v, 3) for v in (208.2125 + dx[q] * per_um - w / 2, 33.0125 - dy[q] * per_um - h / 2))
        out.append(ET.Element(pt.SVG + "image", {"x": number(x + G_AT[0], 4), "y": number(y + G_AT[1], 4), "width": number(w), "height": number(h),
                                                 "preserveAspectRatio": "none", pt.HREF: spheres[label].get(pt.HREF)}))
    return out


def stacked_modalities():
    """Panel B's modalities by distance from the collagen as stacked shares on the drawing's layers"""
    shares = {name: t["mean"] for name, t in modality_shares().items()}
    total = sum(shares.values())
    layers = ((2.5, 8.5, 163.2, 205.6), (8.5, 13.5, 205.6, 232.4), (13.5, 20.5, 232.4, 269.5))         # distance (um) from, to -> x from, to

    def edge(share):
        for height, v in share.items():
            a, b, x0, x1 = next(q for q in layers if height <= q[1])
            x, y = round(x0 + (height - a) / (b - a) * (x1 - x0), 3), round(350.325 - v * 52.2, 3)
            x, y = round(205.67 + 0.85 * (x - 163.2), 3), round(117.395 + 0.85 * (y - 350.325), 3)
            yield f"{number(x + G_AT[0], 4)} {number(y + G_AT[1], 4)}"
    lower, out = 0 * total, []
    for name, color, opacity in (("high", "#17541D", 0.8), ("mid", "#368B3A", 0.7), ("low", "#98D19A", 0.85)):
        upper = lower + shares[name]
        points = [*edge(upper / total), *edge((lower / total)[::-1])]
        out.append(ET.Element(pt.SVG + "path", {"d": f"M {' L '.join(points + points[:1])} Z",
                                                "style": f"fill: {color}; fill-opacity: {opacity}; stroke: #ffffff; stroke-width: 0.340"}))
        lower = upper
    return out


def panel_G():
    root = ET.parse(DRAWINGS / "Fig2G_drawing.svg").getroot()
    spheres = dict(zip(("low", "high", "mid", "high", "inactive"), [e for e in root if e.tag == pt.SVG + "image"][-5:]))
    for name, elements in (("cells", cells_around(spheres)), ("modalities", stacked_modalities())):
        place = next(e for e in root if e.get("id") == name)
        at = list(root).index(place)
        root.remove(place)
        for k, element in enumerate(elements):
            root.insert(at + k, element)
    return root


# ── Page ──────────────────────────────────────────────────────────────────────────────────────────────────────────

PARTS = {("A", "plot"): panel_A_map, ("A_part3", "plot"): panel_A_ripley, ("B", "plot"): panel_B, ("C", "plot"): panel_C, ("D", "plot"): panel_D,
         ("E", "images"): panel_E, ("E′", "plot"): panel_Eprime, ("F", "plot"): panel_F}


def write_page(path):
    with pt.style():
        pt.write_page(path, PAGE, pt.draw_parts(PAGE, PARTS), [("A_part2", DRAWINGS / "Fig2A_drawing.svg", 0), ("G", panel_G, 0)])
    path.write_bytes(pl.pack_rows(path.read_bytes(), together=("CDE", "E′FG")))


def main(folder, out):
    data_s.FOLDER = folder
    pt.arial_or_exit()
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    write_page(out / "Fig2-page.svg")
    pt.cut_panels(out / "Fig2-page.svg", lambda panel: out / f"Fig2{'Eprime' if panel == 'E′' else panel}.svg")
    print(f"wrote {out}: Fig2-page.svg and one SVG per panel")


if __name__ == "__main__":
    main(*sys.argv[1:])
