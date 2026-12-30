"""Figure S3: further measurements on HRas G12V and laser ablation.

    python3 -B code/s3.py <folder with Data S1 to S10> out        # out/S3-page.svg and one SVG per panel (S3A.svg ... S3F.svg)

The plots are drawn from the paper's Data S8 (Excel) and the images from images/<panel>/. Every part is put at its place on the page
(drawings/layout.json). The cells in the key of panel F are a drawing (drawings/S3F_key.svg). Sizes and places are in points."""
import json
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parent
FIG_DIR = CODE.parent
DRAWINGS = FIG_DIR / "drawings"
IMAGES = FIG_DIR / "images"
STYLING = next((c for c in (CODE / "styling", FIG_DIR.parents[1] / "code" / "styling") if (c / "plot_style.py").is_file()), None)
if STYLING is None:
    sys.exit("code/styling not found: run from a figure folder, or from figures/S3 in the repository")
sys.path.insert(0, str(STYLING))
import matplotlib
matplotlib.use("Agg")
import matplotlib.ticker as ticker
import matplotlib.transforms as mtransforms
import numpy as np
from matplotlib.font_manager import FontProperties
from matplotlib.markers import MarkerStyle
from matplotlib.patches import Circle
from matplotlib.path import Path as Outline
from matplotlib.textpath import TextPath
from PIL import Image
from scipy import stats

import data_s
import panel_tools as pt
import plot_style as ps
from kenward_roger import condition_test
from plot_templates import dot_error, fraction_axes, line_envelope, over_time

PAGE = json.loads((DRAWINGS / "layout.json").read_text())
TITLE_PT, KEY_PT, MARK_PT = 8.0, ps.font_pt("legend"), ps.font_pt("significance")
HRAS = r"HRas$^{\mathrm{G12V/}{+}}$"
GROUPS = {"CTR": (ps.CONTROL_BLUE, "CTR"), "HRasG12V/+": (ps.BOTANICAL_TERRA, HRAS)}
HOURS = ("0 h", "4 h", "12 h", "24 h")
KEY = dict(frameon=False, handlelength=1.0, handletextpad=0.4)
Z_X, Y_X = {"z": (0.0, -1.0), "x": (1.0, 0.0)}, {"y": (0.0, -1.0), "x": (1.0, 0.0)}      # the axis keys' arrows
IMAGE_PT = (86.0, 42.0)                                          # width of an image, height of a side view in panel F


def plot(panel):
    """The figure and axes of a panel's plots with their titles at their distance"""
    part = next(p for p in PAGE["parts"] if p["panel"] == panel and p["part"].startswith("plot"))
    f, axes = pt.plot_figure(part)
    for ax, pad in zip(axes, part.get("title_pads", ())):
        ax.set_title("", pad=pad)
        ax._autotitlepos = False
    return f, axes


def show(ax, image, extent, rows_shown=None):
    w, h = (v / ax.figure.dpi * 72 for v in ax.bbox.size)
    ax.imshow(pt.repeated(image, w / image.shape[1], h / (rows_shown or image.shape[0])), extent=extent, interpolation="none", aspect="auto")


def p_text(p):
    """Stars, or the number of a P value of 0.05 or more"""
    return ps.stars(p) if p < 0.05 else f"{p:.3f}".rstrip("0").rstrip(".")


def text_ink(s, size):
    return TextPath((0, 0), s, prop=FontProperties(family="Arial", weight="bold", size=size)).get_extents()


def bracket(ax, x0, x1, y, p):
    """A bracket from x0 to x1 at y with its ends 2 pt down and the mark of the test 1.5 pt over it"""
    color, lw = ax.spines["left"].get_edgecolor(), ax.spines["left"].get_linewidth()
    line = dict(clip_on=False, scalex=False, scaley=False)
    ax.plot([x0, x1], [y, y], color=color, lw=lw, solid_capstyle="projecting", **line)
    end = MarkerStyle(Outline([(0, 0), (0, -1)]), capstyle="butt")
    ax.plot([x0, x1], [y, y], ls="none", marker=end, ms=2 * ps.SIG_TICK_PT, mew=lw, mec=color, mfc="none", **line)
    mark = p_text(p)
    size = ps.STAR_PT if "*" in mark else MARK_PT
    over = mtransforms.offset_copy(ax.transData, fig=ax.figure, y=ps.STAR_GAP_PT - text_ink(mark, size).y0, units="points")
    ax.text((x0 + x1) / 2, y, mark, transform=over, ha="center", va="baseline", fontsize=size, color=color, clip_on=False)


# ── Panel A ───────────────────────────────────────────────────────────────────────────────────────────────────────

def basal_change():
    """Each mouse's change in the number of basal cells from preinduction (%): animal, condition, sample (visit), y"""
    return data_s.sheet("fig. S3A").rename(columns={"Mouse": "animal", "Group": "condition", "Visit": "sample",
                                                    "Change in basal cell number from pre-induction (%)": "y"})


def panel_A():
    f, (ax,) = plot("A")
    t = basal_change()
    handles = over_time(ax, t, GROUPS, ("Pre-induction", "Day 3", "Day 7"))
    ax.axhline(0, zorder=1, **ps.REF_LINE_KW)
    ax.set_xticks(range(3), ["Preinduction", "Day 3", "Day 7"])
    ps.angled_xticklabels(ax)
    ax.set_ylim(-40, 60)
    ax.yaxis.set_major_locator(ticker.MultipleLocator(20))
    ax.set_ylabel("Δ basal cell number (%)")
    ax.legend(handles=handles, loc="upper left", borderaxespad=0.15, borderpad=0.2, **KEY)
    mark = ps.sig_bracket(ax, p_text(condition_test(t[t["sample"] != "Pre-induction"])[0]), "condition")
    mark.set_bbox(dict(boxstyle="square,pad=0.08", facecolor="white", edgecolor="none"))
    ps.standard_axis_ticks(f)
    return f


# ── Panel B ───────────────────────────────────────────────────────────────────────────────────────────────────────

def panel_B():
    """Side views of K10 and K14 protein with the collagen line"""
    w, h = IMAGE_PT[0], IMAGE_PT[0] * 182 / 289
    left, top, green = 20.0, 26.957, ps.CHANNEL_GREEN
    xs, ys = (left, left + w + 4), (top, top + h + 3)
    c = pt.Canvas(200.0, ys[1] + h + 12)
    lines = json.loads((IMAGES / "B/S3B_collagen_lines.json").read_text())
    for x, stain in zip(xs, ("K10", "K14")):
        for y, genotype in zip(ys, ("CTR", "HRas")):
            ax = c.tile(x, y, w, h)
            image = np.asarray(Image.open(IMAGES / f"B/S3B_{stain}_{genotype}.png"))
            show(ax, np.dstack([0 * image, image, 0 * image]), (0, w, 0, h))
            line = np.asarray(lines[f"{stain}_{genotype}"])
            at = (np.arange(len(line)) + 0.5) / len(line) * w
            shown = at >= (key_end("z") + ps.AXIS_KEY_LINE_GAP_PT if (stain, genotype) == ("K10", "HRas") else 0)
            ax.plot(at[shown], (h - line / image.shape[0] * h)[shown], solid_joinstyle="round", **pt.IMAGE_DASH)
            if (stain, genotype) == ("K14", "HRas"):
                scale_bar(ax, w - ps.SCALE_BAR_INSET_PT, 20.0 / (289 * 0.27) * w, ps.SCALE_BAR_INSET_PT + ps.SCALE_BAR_PT / 2)
            ax.set_xlim(0, w)
            ax.set_ylim(0, h)
        c.text(x + w / 2, top - 4, stain, TITLE_PT, ha="center")
        c.text(x, ys[1] + h + 8, f"anti-{stain} protein", KEY_PT, color=green)
    ps.axis_key(c.ax, Z_X, xs[0], ys[1] + h, color="white")
    c.ax.plot([left, xs[1] + w], [13.871, 13.871], color="black", lw=0.6, solid_capstyle="butt")
    c.text((left + xs[1] + w) / 2, 10.086, "Day 7", TITLE_PT, ha="center")
    for y, genotype in zip(ys, ("CTR", HRAS)):
        c.text(left - 3, y + h / 2, genotype, TITLE_PT, ha="center", va="bottom", rotation=90)
    return c.fig


def key_end(up):
    """Right end of an axis key from the left edge of its image (pt)"""
    width = [text_ink(letter, ps.font_pt("annotation")).width for letter in (up, "x")]
    return 2.5 + max(1.2, width[0]) / 2 + 6.5 + 0.6 + width[1]


def scale_bar(ax, right, length, y):
    ax.plot([right - length, right], [y, y], color="white", lw=ps.SCALE_BAR_PT, solid_capstyle="butt")


# ── Panel C ───────────────────────────────────────────────────────────────────────────────────────────────────────

def k10_protein(layer):
    """({group: K10 protein in the cells of this layer in 3 mice}, P): Welch's t-test"""
    t = data_s.sheet("fig. S3C").groupby(["Layer", "Group"])["K10 protein mean fluorescence intensity (a.u.)"]
    values = {group: t.get_group((layer, group)).to_numpy() for group in GROUPS}
    return values, stats.ttest_ind(values["HRasG12V/+"], values["CTR"], equal_var=False).pvalue


def panel_C():
    """Mean, SD and the mice"""
    f, axes = plot("C")
    for ax, layer, title, y in zip(axes, ("basal stem cell layer", "suprabasal layers"), ("Basal stem\ncell layer", "Suprabasal"), (296.5720629446176, 418.05556231076264)):
        values, p = k10_protein(layer)
        for i, (group, (color, _)) in enumerate(GROUPS.items()):
            v = values[group]
            ax.errorbar([i], [v.mean()], yerr=[v.std(ddof=1)], fmt="none", ecolor=color, zorder=3, **ps.ERRORBAR_KW)
            ax.plot([i], [v.mean()], ls="none", color=color, zorder=4, **{**ps.OPEN_CIRCLE, "markeredgecolor": color})
            ax.scatter(i + np.array([-0.11, 0.0, 0.11]), v, s=8, color=color, alpha=0.6, edgecolors="white", linewidths=0.5, zorder=5)
        ax.set_xlim(-0.6, 1.6)
        ax.set_ylim(0, 400)
        ax.set_yticks(range(0, 401, 100))
        ax.set_xticks([0, 1], ["CTR", HRAS])
        ps.angled_xticklabels(ax)
        ax.title.set(text=title, linespacing=1.0)
        bracket(ax, 0, 1, y, p)
    axes[0].set_ylabel("K10 protein MFI (a.u.)")
    axes[1].tick_params(axis="y", labelleft=False)
    ps.standard_axis_ticks(f)
    return f


# ── Panel D ───────────────────────────────────────────────────────────────────────────────────────────────────────

def cells_back():
    """({visit: the 4 mice's live nuclei in the ablated region (% of 0 h)}, {visit: P}): one-sample t-tests against 100 %, Holm's correction"""
    t = data_s.sheet("fig. S3D").groupby("Time after ablation")["Live cells (% of the region's 0 hours nuclei)"]
    values = {visit: v.to_numpy() for visit, v in t}
    p = {visit: stats.ttest_1samp(values[visit], 100.0).pvalue for visit in HOURS[1:]}
    adjusted, highest = {}, 0.0
    for k, visit in enumerate(sorted(p, key=p.get)):
        highest = max(highest, min(1.0, (len(p) - k) * p[visit]))
        adjusted[visit] = highest
    return values, adjusted


def panel_D():
    f, (ax,) = plot("D")
    values, p = cells_back()
    ax.axhline(100, zorder=1, **ps.REF_LINE_KW)
    dot_error(ax, {visit: values[visit] for visit in HOURS})
    for a in [*ax.lines[1:], *ax.collections]:                   # the point of 0 h lies on the x axis
        a.set_clip_on(False)
        a.set_zorder(max(a.get_zorder(), 3))
    ps.angled_xticklabels(ax)
    for i, visit in enumerate(HOURS[1:], start=1):
        y = values[visit].mean() + values[visit].std(ddof=1) + 10
        y = 106 if 92 <= y <= 106 else y                         # clear of the line at 100 %
        mark = p_text(p[visit])
        if "*" in mark:
            ax.annotate(mark, (i, y), xytext=(0, -0.3 * ps.STAR_PT), textcoords="offset points", ha="center", va="bottom", fontsize=ps.STAR_PT)
        else:
            over = mtransforms.offset_copy(ax.transData, fig=f, y=2.2 - text_ink(mark, MARK_PT).y0, units="points")
            ax.text(i, y, mark, transform=over, ha="center", va="baseline", fontsize=MARK_PT, clip_on=False)
    ax.set_ylim(0, 150)
    ax.set_yticks(range(0, 151, 25))
    ax.set_ylabel("Cell number (% of 0 h)")
    ax.title.set_text("Ablated region")
    ps.standard_axis_ticks(f)
    return f


# ── Panel E ───────────────────────────────────────────────────────────────────────────────────────────────────────

def panel_E():
    """K10-transcribing cells near and far from the ablated region by distance from the collagen as a fraction of the thickness of the field: mean
    and SEM of 4 mice in bins of 0.05. Both are smoothed over 3 bins"""
    t = data_s.sheet("fig. S3E curve")
    fields = data_s.sheet("fig. S3F")
    thickness = fields.loc[fields["Time after ablation"] == "0 h", "Epidermal thickness of the field (µm)"].mean()
    f, axes = plot("E")
    for ax, band in zip(axes, ("0-60 µm", "60-100 µm")):
        for visit, color in zip(HOURS, ("#8fae80", "#e8a838", "#c45a4a", "#4a6fa0")):
            curve = t[(t["Distance band from the ablated-region edge"] == band) & (t["Time after ablation"] == visit)]
            line_envelope(ax, curve["Fractional distance from collagen (bin center)"], curve["Plotted line: mean, 3-bin rolling (%)"],
                          curve["Plotted band: SEM, 3-bin rolling (%)"], color=color, label=visit)
        fraction_axes(ax, thickness, 6.5)
        ax.title.set_text(f"{band.replace('-', '–')} from ablation")
    axes[0].set_ylabel("K10-transcribing cells (%)")
    axes[1].tick_params(axis="y", labelleft=False)
    middle = 0.5488504744540306
    f.supxlabel("Fractional distance from collagen", x=middle, y=0.121229535674459)
    axes[0].legend(loc="lower center", ncol=4, bbox_to_anchor=(middle, 0.006841395918423194), bbox_transform=f.transFigure, **KEY)
    ps.standard_axis_ticks(f)
    return f


# ── Panel F ───────────────────────────────────────────────────────────────────────────────────────────────────────

SUPRABASAL, BASAL, OUTSIDE = "#009ecc", "#8c8c8c", "#c000c0"


def images_F():
    """The ablated region at 0 and 24 h from above and from the side"""
    g = json.loads((IMAGES / "F/S3F_tiles.json").read_text())
    side, radius, (low, high) = g["tile_um"], g["region_radius_um"], g["side_view_shown_um"]
    (w, h), left, top = IMAGE_PT, 20.0, 12.0
    h_top = (g["top_view_um"][1] - g["top_view_um"][0]) * w / side
    y_side = top + h_top + 2
    c = pt.Canvas(208.0, y_side + h + 25)
    c.text(left - 3, top + h_top / 2, "Top view", TITLE_PT, ha="center", va="bottom", rotation=90)
    c.text(left - 3, y_side + h / 2, "Reslice", TITLE_PT, ha="center", va="bottom", rotation=90)
    for i, visit in enumerate(("0h", "24h")):
        x = left + i * (w + 12)
        cx, cy = g["region_center_um"][visit]
        c.text(x + w / 2, top - 4, f"{visit[:-1]} h", TITLE_PT, ha="center")
        ax = c.tile(x, y_side, w, h)
        image, (z0, z1) = np.asarray(Image.open(IMAGES / f"F/S3F_side_view_{visit}.png")), g["side_view_um"]
        show(ax, image, (0, side, z0, z1), rows_shown=image.shape[0] * (high - low) / (z1 - z0))
        for edge in (cx - radius, cx + radius):
            ax.plot([edge, edge], [max(low, 0.0), high], **pt.IMAGE_DASH)
        start = 0.0 if i else (key_end("z") + ps.AXIS_KEY_LINE_GAP_PT) * side / w
        ax.plot([start, side], [0, 0], **pt.IMAGE_DASH)          # the collagen
        if i:
            scale_bar(ax, side - 6 * side / w, 20.0 / 0.266667 * 0.27, -3.25 * side / w)
        ax.set_xlim(0, side)
        ax.set_ylim(low, high)
        ax = c.tile(x, top, w, h_top)
        y0, y1 = g["top_view_um"]
        show(ax, np.asarray(Image.open(IMAGES / f"F/S3F_top_view_{visit}.png")), (0, side, y1, y0))
        ax.add_patch(Circle((cx, cy), radius, fill=False, edgecolor="white", lw=1.0, ls=(0, (3, 2)), zorder=4))
        ax.set_xlim(0, side)
        ax.set_ylim(y1, y0)
    for y in (top + h_top / 2, y_side + h / 2):
        ps.draw_revisit_arrow(c.ax, left + w, left + w + 12, y)
    ps.axis_key(c.ax, Y_X, left, top + h_top, color="white")
    ps.axis_key(c.ax, Z_X, left, y_side + h, color="white")
    x = left
    for word, color in (("Ablated region: ", "black"), ("Suprabasal", SUPRABASAL), ("; ", "black"), ("Basal", BASAL)):
        c.text(x, y_side + h + 8, word, KEY_PT, color=color)
        x += pt.text_width(word, KEY_PT)
    c.text(left, y_side + h + 17, "Nuclei outside ablated region", KEY_PT, color=OUTSIDE)
    return c.fig


def exposed_area():
    """{group: (the mice's values at 0 and 24 h, P)}: paired t-test on the logarithms"""
    groups = {}
    for name, region in (("Unablated", "unablated EDUs"), ("Ablated", "ablated region")):
        t = data_s.sheet("fig. S3F").query("Region == @region")
        v = t.pivot(index="Mouse", columns="Time after ablation", values="Suprabasal area exposed relative to random (ratio)")[["0 h", "24 h"]].to_numpy()
        groups[name] = v, stats.ttest_rel(*np.log2(v).T).pvalue
    return groups


def plot_F():
    """Exposed area relative to random packing: the mice, the mean of the logarithms and the test of 0 h v 24 h"""
    f, (ax,) = plot("F")
    ax.set_yscale("log", base=2)
    ax.set_xlim(-0.6, 8.5505859375)                              # the key lies right of the bars
    ax.set_ylim(0.5, 2)
    ax.plot([0, 191.5 / pt.plot_area(ax)[0]], [1, 1], transform=ax.get_yaxis_transform(), zorder=1, **ps.REF_LINE_KW)
    names = mtransforms.offset_copy(ax.get_xaxis_transform(), fig=f, y=-26.93, units="points")
    groups = exposed_area()
    for j, (group, (values, _)) in enumerate(groups.items()):
        for x, mean in zip((2 * j, 2 * j + 1), 2 ** np.log2(values).mean(axis=0)):
            ax.plot([x - 0.24, x + 0.24], [mean, mean], color="black", lw=1.5, solid_capstyle="butt", zorder=2)
        for pair in values:
            ax.plot([2 * j, 2 * j + 1], pair, color=SUPRABASAL, alpha=0.5, lw=ps.DATA_LW_PT, zorder=3)
            for x, y in zip((2 * j, 2 * j + 1), pair):
                ax.plot([x], [y], ls="none", zorder=4, **{**ps.OPEN_CIRCLE, "markeredgecolor": SUPRABASAL})
        ax.annotate(group, (2 * j + 0.5, 0), xycoords=("data", "axes fraction"), xytext=(0, -30), textcoords="offset points", ha="center",
                    va="top", fontsize=ps.font_pt("tick"))
        ax.plot([2 * j - 0.3, 2 * j + 1.3], [0, 0], color="black", lw=1.0, solid_capstyle="butt", clip_on=False, transform=names)
    for j, (_, p) in enumerate(groups.values()):
        bracket(ax, 2 * j, 2 * j + 1, 2 ** 0.35, p)
    ax.set_xticks(range(4), ["0 h", "24 h"] * 2)
    ps.angled_xticklabels(ax)
    ax.set_yticks((0.5, 1, 2), ("0.5", "1", "2"))
    ax.yaxis.set_minor_locator(ticker.NullLocator())
    ax.set_ylabel("Suprabasal area exposed\n(relative to random)")
    ps.standard_axis_ticks(f)
    return f


# ── Page ──────────────────────────────────────────────────────────────────────────────────────────────────────────

PARTS = {("A", "plot"): panel_A, ("B", "images"): panel_B, ("C", "plots"): panel_C, ("D", "plot"): panel_D, ("E", "plots"): panel_E,
         ("F", "images"): images_F, ("F", "plot"): plot_F}


def write_page(path):
    with pt.style(title_pt=TITLE_PT):
        pt.write_page(path, PAGE, pt.draw_parts(PAGE, PARTS), [("F", DRAWINGS / "S3F_key.svg", 91)])


def main(folder, out):
    data_s.FOLDER = folder
    pt.arial_or_exit()
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    write_page(out / "S3-page.svg")
    pt.cut_panels(out / "S3-page.svg", lambda panel: out / f"S3{panel}.svg")
    print(f"wrote {out}: S3-page.svg and one SVG per panel")


if __name__ == "__main__":
    main(*sys.argv[1:])
