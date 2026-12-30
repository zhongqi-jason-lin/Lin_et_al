"""Figure 5.

    python3 -B code/fig5.py <folder with Data S1 to S10> out        # out/Fig5-page.svg and one SVG per panel (Fig5A.svg ... Fig5G.svg)

The plots are drawn from the paper's Data S5 (Excel) and panels A and B from images (images/<panel>/). Every panel is put at its place on the page
(drawings/layout.json). Sizes and places are in points."""
import io
import itertools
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
    sys.exit("code/styling not found: run from a figure folder, or from figures/Fig5 in the repository")
sys.path.insert(0, str(STYLING))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms
import numpy as np
from matplotlib import ticker
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.textpath import TextPath
from scipy import stats

import data_s
import page_layout as pl
import panel_tools as pt
import plot_style as ps
from plot_templates import fraction_axes, line_envelope

PAGE = json.loads((DRAWINGS / "layout.json").read_text())
PLACE = {p["panel"]: p for p in PAGE["panels"]}
GENOTYPES = {"CTR": "#4878cf", "Ecad-het": ps.BOTANICAL_MARIGOLD, "Ecad-homo": ps.BOTANICAL_TERRA}
K10_COLORS = {**GENOTYPES, "Ecad-het": "#f0a030"}                # panels E to G
NAMES = {"CTR": "CTR", "homo": "Ecad-homo"}                      # genotype in the file names of the images: as printed
DAY = "Day (days after last tamoxifen injection)"
CONTROL_THICKNESS = 19.5607                                      # mean thickness of the epidermis of the control mice (um) for the bars of the layers in F and G
KEY = dict(handlelength=1.0, handletextpad=0.4, borderaxespad=0.0, borderpad=0.2, labelspacing=0.25, frameon=False)
Z_X = {"z": (0.0, -1.0), "x": (1.0, 0.0)}


def plot(panel):
    """The figure and axes of a panel's plots with their titles at their distance"""
    f, axes = pt.plot_figure(PLACE[panel])
    for ax, pad in zip(axes, PLACE[panel]["title_pads"]):
        ax.set_title("", pad=pad)
        ax._autotitlepos = False
    return f, axes


def per_genotype(sheet, column):
    """{genotype: one value per mouse}"""
    return {genotype: t.to_numpy() for genotype, t in data_s.sheet(sheet).groupby("Genotype")[column]}


def welch_tests(values):
    """{pair of genotypes: P} of Welch's t-tests (two-sided, not adjusted) on one value per mouse"""
    return {pair: stats.ttest_ind(*(values[g] for g in pair), equal_var=False).pvalue for pair in itertools.combinations(GENOTYPES, 2)}


def mark(p):
    return ps.stars(p) if p < 0.05 else f"{p:.3f}".rstrip("0")


def mark_ink(s):
    size = ps.STAR_PT if "*" in s else ps.font_pt("significance")
    return size, TextPath((0, 0), s, prop=FontProperties(family="Arial", weight="bold", size=size)).get_extents()


# ── Panels A and B ────────────────────────────────────────────────────────────────────────────────────────────────

A_WIDTH, A_GAP, UM = 91.44, 2.48, 91.44 / (269 * 0.27)           # of an image, between the two days, 1 um
A_ROWS = {"CTR": (59.4508, 100.5732, {"day3": 37.68, "day18": 39.12}), "homo": (117.2644, 165.8712, {"day3": 45.36, "day18": 52.32})}


def panel_A():
    """The E-cadherin staining in side view. Images: pipeline/derive/Fig5/a_tiles.py"""
    lines = json.loads((IMAGES / "A/Fig5A_collagen_lines.json").read_text())
    w, h = PLACE["A"]["size"]
    f = plt.figure(figsize=(w / 72, h / 72))

    def word(x, y, s, size, **kw):
        f.text(x / w, 1 - y / h, s, va="baseline", fontsize=size, family="Arial", weight="bold", **kw)
    for j, day in enumerate(("Day 3", "Day 18")):
        word(j * (A_WIDTH + A_GAP) + A_WIDTH / 2, 47.3608, day, 8.5, ha="center")
    for name, (y, _, _) in A_ROWS.items():
        word(0, y, NAMES[name], 8.5, ha="left")
    for name, (_, bottom, heights) in A_ROWS.items():
        for j, (day, height) in enumerate(heights.items()):
            image = plt.imread(IMAGES / f"A/Fig5A_{name}_{day}.png")
            ax = f.add_axes([j * (A_WIDTH + A_GAP) / w, 1 - bottom / h, A_WIDTH / w, height / h])
            ax.set_axis_off()
            ax.imshow((image * 255).round().astype(np.uint8), interpolation="none", extent=(0, A_WIDTH, height, 0), aspect="auto")
            ax.set_xlim(0, A_WIDTH)
            ax.set_ylim(height, 0)
            x = (np.arange(image.shape[1]) + 0.5) * A_WIDTH / image.shape[1]
            line = np.array(lines[f"{name}_{day}"]) * height / image.shape[0]
            if (name, day) == ("homo", "day3"):                  # the line stops short of the axis key
                shown = x >= ps.axis_key(ax, Z_X, 0.0, height, color="white")[2] + ps.AXIS_KEY_LINE_GAP_PT
                x, line = x[shown], line[shown]
            ax.plot(x, line, color="white", lw=1.0, ls=(0, (3, 2)), solid_capstyle="butt", dash_capstyle="butt", solid_joinstyle="round")
            if (name, day) == ("homo", "day18"):
                ax.plot([A_WIDTH - 3.1294 - 20 * UM, A_WIDTH - 3.1294], [height - 3.75] * 2, color="white", lw=1.5, solid_capstyle="butt")
    for x, s, color in ((0, "anti-E-cadherin protein", ps.CHANNEL_GREEN), (81.99, "; ", "#000000"), (86.58, "K14-H2BmCh/SiR-DNA", "#c000c0"),
                        (167.67, "; ", "#000000"), (172.26, "SHG", "#1a00bf")):
        word(x, 174.8712, s, 7.5, color=color, ha="left")
    for ax in f.axes:
        for artist in ax.get_children():
            artist.set_clip_on(False)
    return f


B_LEFT, B_WIDTH, B_LINE = 40.9508, 97.26250256 - ps.REVISIT_ARROW_GAP_PT / 2, 3.635         # B_LINE: rows from the collagen's edge to the line
B_BOTTOM = {"CTR": 61.4508 + 115 / 269 * B_WIDTH, "homo": 74.35866 + (115 + 154) / 269 * B_WIDTH}


# where the images and the words over them stand in panels A and B (left, top, right, bottom): a gray box without the images
IMAGE_BOX = {"A": (0.0, 41.0, 2 * A_WIDTH + A_GAP, A_ROWS["homo"][1]),
             "B": (B_LEFT, 41.0, B_LEFT + 2 * B_WIDTH + ps.REVISIT_ARROW_GAP_PT, B_BOTTOM["homo"])}


def collagen_row(rgb):
    """The row where, going down, the collagen signal overtakes that of the nuclei (both as means of the rows scaled 0 to 1)"""
    nuclei, both = (rgb[..., c].astype(float) for c in (0, 2))
    shg, h2b = np.clip(both - nuclei, 0, None).mean(1), np.minimum(nuclei, both).mean(1)
    shg, h2b = ((v - v.min()) / (v.max() - v.min()) for v in (shg, h2b))
    d = shg - h2b
    i = next(k for k in range(int(np.argmax(h2b)) + 1, len(d)) if d[k] >= 0)
    return i - 1 - d[i - 1] / (d[i] - d[i - 1])


def panel_B():
    """The live epidermis of one mouse per genotype in side view at both visits. Images: pipeline/derive/Fig5/b_tiles.py"""
    c = pt.Canvas(*PLACE["B"]["size"])
    x = {"day3": B_LEFT, "day17": B_LEFT + B_WIDTH + ps.REVISIT_ARROW_GAP_PT}
    image = {(name, day): (plt.imread(IMAGES / f"B/Fig5B_{name}_{day}.png") * 255).round().astype(np.uint8) for day in x for name in B_BOTTOM}
    top = {(name, day): B_BOTTOM[name] - B_WIDTH * len(v) / 269 for (name, day), v in image.items()}
    for (name, day), v in image.items():
        c.tile(x[day], top[name, day], B_WIDTH, B_BOTTOM[name] - top[name, day]).imshow(v, interpolation="lanczos", aspect="auto")
    for day, s in zip(x, ("Day 3", "Day 17")):
        c.text(x[day] + B_WIDTH / 2, 47.3608, s, 8.5, ha="center")
    above = top["CTR", "day3"] - 59.4508
    for name in B_BOTTOM:
        c.text(B_LEFT, top[name, "day3"] - above, NAMES[name], 8.5)
        ps.draw_revisit_arrow(c.ax, B_LEFT + B_WIDTH, x["day17"], (B_BOTTOM[name] + max(top[name, day] for day in x)) / 2)          # the same mouse
    key = ps.axis_key(c.ax, Z_X, B_LEFT, B_BOTTOM["homo"], color="white")
    for (name, day), v in image.items():
        y = top[name, day] + round(float(collagen_row(v)) + B_LINE, 3) / len(v) * (B_BOTTOM[name] - top[name, day])
        start = key[2] + ps.AXIS_KEY_LINE_GAP_PT if (name, day) == ("homo", "day3") else x[day]
        c.ax.plot([start, x[day] + B_WIDTH], [y, y], color="white", lw=1.0, dashes=(3.0, 2.0), solid_capstyle="butt", dash_capstyle="butt", zorder=6)
    end = x["day17"] + B_WIDTH - 3.0
    c.ax.plot([end - 20 / (269 * 0.27) * B_WIDTH, end], [B_BOTTOM["homo"] - 3.75] * 2, color="white", lw=1.5, solid_capstyle="butt", zorder=6)
    at = B_LEFT
    for s, color in (("K14-H2BmCh", "#c000c0"), ("; ", "black"), ("SHG", "#1a00bf")):
        c.text(at, B_BOTTOM["homo"] + 9.0, s, 7.5, color=color)
        at += pt.text_width(s, 7.5)
    return c.fig


# ── Panels C and D ────────────────────────────────────────────────────────────────────────────────────────────────

def groups(ax, values):
    """One dot per mouse with the mean and SD of each genotype"""
    for i, (genotype, color) in enumerate(GENOTYPES.items()):
        v = values[genotype]
        mean, sd = v.mean(), v.std(ddof=1)
        ax.plot([i, i], [mean - sd, mean + sd], color=color, lw=ps.ERRORBAR_LW_PT, solid_capstyle="butt", zorder=2)
        ax.scatter(i + np.linspace(-0.1, 0.1, len(v)), v, color=color, zorder=3, s=4.2 ** 2, alpha=0.5, edgecolors="white", linewidths=0.3)
        ax.plot([i - 0.24, i + 0.24], [mean, mean], color=color, lw=ps.DATA_LW_PT, solid_capstyle="butt", zorder=4)
    ax.set_xticks(range(3), GENOTYPES)
    ps.angled_xticklabels(ax)
    ax.set_xlim(-0.5, 2.5)


def brackets(ax, y, levels, gap):
    """The tests of the pairs of genotypes: levels = [{(left, right): P}] from the lowest up. The first is at y and each next one just clear of the
    marks below. gap: pt between a bracket and its mark"""
    per_pt = np.diff(ax.get_ylim())[0] / pt.plot_area(ax)[1]
    for level in levels:
        for (x0, x1), p in level.items():
            low = y - ps.SIG_TICK_PT * per_pt
            ax.plot([x0, x0, x1, x1], [low, y, y, low], color="black", lw=ax.spines["left"].get_linewidth(), clip_on=False, solid_capstyle="butt",
                    scalex=False, scaley=False)
            size, ink = mark_ink(mark(p))
            over = mtransforms.offset_copy(ax.transData, fig=ax.figure, y=gap - ink.y0, units="points")
            ax.text((x0 + x1) / 2, y, mark(p), transform=over, ha="center", va="baseline", fontsize=size, clip_on=False)
        y += (gap + max(mark_ink(mark(p))[1].height for p in level.values()) + ps.SIG_GAP_PT + ps.SIG_TICK_PT) * per_pt


def suprabasal_change():
    """({genotype: each mouse's change in the number of suprabasal cells from day 3 to day 17 (%)}, {pair of genotypes: P})"""
    values = per_genotype("Fig. 5C", "Change in suprabasal cell number, day 3 to day 17 (%)")
    return values, welch_tests(values)


def panel_C():
    values, p = suprabasal_change()
    f, (ax,) = plot("C")
    groups(ax, values)
    ax.axhline(0, zorder=1, **ps.REF_LINE_KW)
    ax.set_ylim(-50, 200)
    ax.yaxis.set_major_locator(ticker.MultipleLocator(50))
    ax.set_ylabel("Δ suprabasal\ncell number (%)")
    ax.title.set_text("Day 17 vs Day 3")
    top = max(max(v.max(), v.mean() + v.std(ddof=1)) for v in values.values())
    brackets(ax, top + (ps.SIG_GAP_PT + ps.SIG_TICK_PT) * 250 / pt.plot_area(ax)[1],
             [{(0, 0.95): p["CTR", "Ecad-het"], (1.05, 2): p["Ecad-het", "Ecad-homo"]}, {(0, 2): p["CTR", "Ecad-homo"]}], ps.STAR_GAP_PT)
    return f


def edu_density():
    """({genotype: each mouse's EDUs per 10,000 um2 of interfollicular epidermis at day 17}, {pair of genotypes: P})"""
    values = per_genotype("Fig. 5D", "EDU density, day 17 (EDUs per 10,000 µm² of interfollicular epidermis)")
    return values, welch_tests(values)


def panel_D():
    values, p = edu_density()
    f, (ax,) = plot("D")
    groups(ax, values)
    ax.set_ylim(0, 20)
    ax.set_yticks(range(0, 21, 5))
    ax.set_ylabel("EDUs per 10,000 µm²")
    ax.title.set_text("Day 17")
    brackets(ax, max(v.max() for v in values.values()) + 1.25,
             [{(1.05, 2): p["Ecad-het", "Ecad-homo"]}, {(0, 0.95): p["CTR", "Ecad-het"]}, {(0, 2): p["CTR", "Ecad-homo"]}],
             ax.spines["left"].get_linewidth() / 2 + 1.0)
    return f


# ── Panel E ───────────────────────────────────────────────────────────────────────────────────────────────────────

def panel_E():
    """K10-transcribing cells at both visits (mean and SD of the mice)"""
    percent = data_s.sheet("Fig. 5E").groupby(["Genotype", DAY])["K10-transcribing cells (%)"]
    f, (ax,) = plot("E")
    handles = []
    for (genotype, color), aside in zip(K10_COLORS.items(), (-0.12, 0.0, 0.12)):
        look = {**ps.OPEN_CIRCLE, "color": color, "markeredgecolor": color}
        values = [percent.get_group((genotype, day)) for day in (3, 17)]
        for i, v in enumerate(values):
            ax.errorbar(i + aside, v.mean(), yerr=v.std(ddof=1), fmt="none", ecolor=color, zorder=4, **ps.ERRORBAR_KW)
            ax.plot([i + aside], [v.mean()], ls="none", zorder=4.1, **look)
        ax.plot([aside, 1 + aside], [v.mean() for v in values], color=color, zorder=3)
        handles.append(Line2D([0], [0], label=genotype, **look))
    ax.set_xticks([0, 1], ["Day 3", "Day 17"])
    ax.set_xlim(-0.6, 1.6)
    ps.angled_xticklabels(ax)
    ax.set_ylabel("K10-transcribing cells (%)")
    ax.set_ylim(0, 60)
    ax.yaxis.set_major_locator(ticker.MultipleLocator(20))
    ax.title.set(text="All epidermal\ncells", linespacing=1.0)
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5277114597544337, 0.3226094968376298), **KEY)
    return f


# ── Panels F and G ────────────────────────────────────────────────────────────────────────────────────────────────

def curves_by_height(panel):
    """The curves of F or G (mean and sem of the mice by day, genotype and fractional distance from the collagen)"""
    t = data_s.sheet(f"Fig. 5{panel}").set_axis(["genotype", "day", "height", "mean", "sem", "mice", "nuclei"], axis=1)
    return t.set_index(["day", "genotype", "height"]).sort_index()


def two_days(panel, y_title, draw, handles=None):
    """A plot per visit against the fractional distance from the collagen with one x title and one key below them. draw(axes, day) draws a plot"""
    f, axes = plot(panel)
    for ax, day in zip(axes, (3, 17)):
        draw(ax, day)
        fraction_axes(ax, CONTROL_THICKNESS, 6.5)
        ax.title.set_text(f"Day {day}")
    axes[1].tick_params(axis="y", which="both", left=False, labelleft=False)
    axes[0].set_ylabel(y_title)
    middle = 1 + 15.78 / 93.5 / 2                                # of the two plots (15.78 pt apart)
    axes[0].text(middle, -0.20487586669648852, "Fractional distance from collagen", transform=axes[0].transAxes, ha="center", va="top",
                 fontsize=ps.font_pt("axis_title"))
    axes[0].legend(handles or axes[0].get_legend_handles_labels()[0], GENOTYPES, loc="upper center", ncol=3, bbox_to_anchor=(middle, -0.3046298367255649),
                   columnspacing=1.2, **KEY)
    return f, axes[1]


def side_bracket(ax, x, y0, y1, s):
    """A bracket between two curves x pt right of the axis with its mark turned upright to its right"""
    per_pt = 1 / pt.plot_area(ax)[0]
    left, right = (x - ps.SIG_TICK_PT) * per_pt, x * per_pt
    ax.plot([left, right, right, left], [y0, y0, y1, y1], color="black", lw=ax.spines["left"].get_linewidth(), clip_on=False, solid_capstyle="butt",
            scalex=False, scaley=False)
    size, ink = mark_ink(s)
    beside = mtransforms.offset_copy(ax.transData, fig=ax.figure, x=ps.STAR_GAP_PT + ink.y1, y=-(ink.x0 + ink.x1) / 2, units="points")
    ax.text(right, (y0 + y1) / 2, s, transform=beside, ha="left", va="baseline", fontsize=size, rotation=90, rotation_mode="anchor", clip_on=False)


def center_of_mass_tests():
    """{pair of genotypes: P} of each mouse's change (day 17 - day 3) in the center of mass of its curve over the bins 0.075-0.875"""
    return welch_tests(per_genotype("Fig. 5F test", "Change in center of mass, day 3 to day 17 (fraction of thickness)"))


def panel_F():
    """K10-transcribing cells by distance from the collagen (mean and SEM of the mice)"""
    curves = curves_by_height("F")

    def draw(ax, day):
        for genotype, color in K10_COLORS.items():
            t = curves.loc[(day, genotype)]
            line_envelope(ax, t.index, t["mean"], t["sem"], color=color, label=genotype)
    f, ax = two_days("F", "K10-transcribing cells (%)", draw)
    het, homo = (curves.loc[(17, g), "mean"] for g in ("Ecad-het", "Ecad-homo"))
    side_bracket(ax, 0.725 * pt.plot_area(ax)[0] + ps.SIG_TICK_PT, homo[0.725], het[0.725], mark(center_of_mass_tests()["Ecad-het", "Ecad-homo"]))
    return f


def slope_tests():
    """{pair of genotypes: P} of each mouse's change in slope"""
    return welch_tests(per_genotype("Fig. 5G test", "Change in slope, day 3 to day 17 (percentage points per 0.1 of thickness)"))


def panel_G():
    """Nuclei with polarized K10 transcript by distance from the collagen (mean and SEM of the mice)"""
    curves = curves_by_height("G")

    def draw(ax, day):
        for genotype, color in K10_COLORS.items():
            t = curves.loc[(day, genotype)]
            ax.fill_between(t.index, t["mean"] - t["sem"], t["mean"] + t["sem"], color=color, alpha=0.2, lw=0, zorder=3)
            ax.plot(t.index, t["mean"], color=color, lw=ps.DATA_LW_PT, marker="o", ms=2.4, mfc="white", mec=color, mew=0.7, zorder=4)
    handles = [Line2D([0], [0], **{**ps.OPEN_CIRCLE, "color": c, "markeredgecolor": c}) for c in K10_COLORS.values()]
    f, ax = two_days("G", "Nuclei with polarized\ntranscript (%)", draw, handles)
    ends = {g: curves.loc[(17, g), "mean"].dropna().tail(1) for g in GENOTYPES}
    end = {g: v.item() for g, v in ends.items()}
    marks = {mark(p) for pair, p in slope_tests().items() if "Ecad-homo" in pair}
    if len(marks) > 1:
        raise ValueError(f"one bracket stands for both tests, but their marks differ: {marks}")
    side_bracket(ax, max(v.index[0] for v in ends.values()) * pt.plot_area(ax)[0] + (2.4 + 0.7) / 2 + ps.SIG_GAP_PT, end["Ecad-homo"],
                 (end["CTR"] + end["Ecad-het"]) / 2, marks.pop())
    return f


# ── Page ──────────────────────────────────────────────────────────────────────────────────────────────────────────

PANELS = {"A": panel_A, "B": panel_B, "C": panel_C, "D": panel_D, "E": panel_E, "F": panel_F, "G": panel_G}


def with_groups(f):
    """What a figure draws as matplotlib's own SVG groups it"""
    out = io.BytesIO()
    with plt.rc_context({"svg.fonttype": "none"}):
        f.savefig(out, format="svg", transparent=True)
    plt.close(f)
    figure = next(e for e in ET.fromstring(out.getvalue()) if e.tag == pt.SVG + "g")
    for image, name in zip(figure.iter(pt.SVG + "image"), PAGE["image_ids"]):                    # matplotlib's are random
        image.set("id", name)
    return list(figure)


def write_page(path):
    w, h = PAGE["page_pt"]
    svg = ET.Element(pt.SVG + "svg", {"width": f"{w}pt", "height": f"{h}pt", "viewBox": f"0 0 {w} {h}", "version": "1.1"})
    page = ET.SubElement(svg, pt.SVG + "g", {"id": "Figure_5"})
    text = "font-weight: {}; font-size: {}px; font-family: Arial; text-anchor: start".format
    ET.SubElement(page, pt.SVG + "text", {"style": text(700, 11), "x": PAGE["name"]["x"], "y": PAGE["name"]["y"]}).text = PAGE["name"]["text"]
    for panel, draw in PANELS.items():
        place = PLACE[panel]
        group = ET.SubElement(page, pt.SVG + "g", {"id": panel})
        letter = {"style": text(400, 14.3), "x": place["letter_xy"][0], "y": place["letter_xy"][1]}
        ET.SubElement(group, pt.SVG + "text", letter).text = panel
        body = ET.SubElement(group, pt.SVG + "g", {"transform": f"translate({place['moved'][0]} {place['moved'][1]})"})
        with pt.style():
            f = pt.draw(draw, place["size"], IMAGE_BOX.get(panel))
            if panel == "A":
                body.extend(with_groups(f))
            else:
                ps.standard_axis_ticks(f)
                body.extend(pt.svg_elements(f, place["x"], place["y"], line_breaks=True))
    ET.ElementTree(svg).write(path, encoding="utf-8", xml_declaration=True)
    path.write_bytes(pl.set_row_gaps(pl.pack_rows(path.read_bytes())))


def main(folder, out):
    data_s.FOLDER = folder
    pt.arial_or_exit()
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    write_page(out / "Fig5-page.svg")
    pt.cut_panels(out / "Fig5-page.svg", lambda panel: out / f"Fig5{panel}.svg")
    print(f"wrote {out}: Fig5-page.svg and one SVG per panel")


if __name__ == "__main__":
    main(*sys.argv[1:])
