"""Fig. S4E: the EDUs of one field in 3D and from above: K10MS2 mouse 8, ROI1, 0 h in a window of 190 x 140 um. The columns were
corrected manually.

  S4D_edu_cells.csv  every nucleus in the window: position, distance from the collagen, column, top cell of the column or not, number of its EDU (from top
                     to bottom, left to right, -1 = in none) and number of the EDU's color (no two neighboring EDUs alike)
  S4D_edu_xy.npz     the view from above: the label of the highest nucleus in each pixel with nuclei in EDUs over the others
  S4D_edu_3d.png     the 3D view: the surfaces of the nuclei in an orthographic view cut to what is drawn
  S4D_edu_3d.json    the direction of the 3D view and the window (corner and size in pixels, pixel size)"""
import json
import sys
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LightSource, to_rgb
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy import ndimage as ndi
from skimage.measure import marching_cubes

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.paths import K10MS2, inp, out  # noqa: E402

OUTPUTS = ["images/E/S4D_edu_cells.csv", "images/E/S4D_edu_xy.npz", "images/E/S4D_edu_3d.png", "images/E/S4D_edu_3d.json"]
ANNOTATED = "downstream/K10patterning_singlecell_tracking/pi_dynamics/column_annotator"
WINDOW_UM = (56.0, 72.0, 190.0, 140.0)                                                       # x, y, width, height
UM_PER_PX = 0.266667                                                                         # as acquired
COLORS = [np.array(to_rgb(c)) for c in ("#4a7c59", "#b7472a", "#5a8a7a", "#8b7aab", "#7a5a48", "#c9784d", "#7a8c54", "#a05d6b")]
COLORS = [c + (1 - c) * 0.35 for c in COLORS]                                                # lighter
GRAY, EDU_ALPHA, GRAY_ALPHA = (0.85, 0.85, 0.85), 0.95, 0.55
NEIGHBOR_UM = 12.0                                                                           # EDUs this close need two colors
SMOOTH, MESH_STEP = (0.6, 1.0, 1.0), 3                                                       # voxels
ELEVATION, AZIMUTH, ZOOM, WIDTH_PT, DPI = 42, -68, 0.92, 288.06399999999996, 600
SCALE_BAR_UM, SCALE_BAR_PT = 20.0, 1.5


def color_numbers(footprints, px_um):
    """A color per EDU so that no two within NEIGHBOR_UM have the same: the EDUs with the most neighbors first. Each gets the free color
    used least."""
    grow = ndi.generate_binary_structure(2, 1), max(1, int(round(NEIGHBOR_UM / 2 / px_um)))
    grown = {e: ndi.binary_dilation(f, *grow) for e, f in sorted(footprints.items())}
    neighbors = {e: {o for o in grown if o != e and (grown[e] & grown[o]).any()} for e in grown}
    color = {}
    for e in sorted(grown, key=lambda k: (-len(neighbors[k]), k)):
        free = set(range(len(COLORS))) - {color.get(o) for o in neighbors[e]}
        color[e] = min(free, key=lambda c: (list(color.values()).count(c), c))
    return color


def cut(picture):
    """The picture without its empty margin but for 1 pt"""
    rows, columns = np.nonzero(picture[..., 3] > 0.002)
    pad = int(round(DPI / 72))
    return picture[max(rows.min() - pad, 0):rows.max() + 1 + pad, max(columns.min() - pad, 0):columns.max() + 1 + pad]


def view_3d(cells, surfaces, size):
    """The 3D view as an RGBA image. surfaces = {label: (vertices as voxels, triangles)}"""
    slope, height_0 = map(float, np.polyfit(cells.z_vox, cells.depth_um, 1))
    colors, triangles = [], []
    for cell in cells.itertuples():
        v, t = surfaces[cell.label]
        at = np.column_stack([v[:, 2] * UM_PER_PX, (size[1] - v[:, 1]) * UM_PER_PX, height_0 + slope * v[:, 0]])
        triangles.append(at[t])
        colors.append(np.tile([*COLORS[cell.color], EDU_ALPHA] if cell.color >= 0 else [*GRAY, GRAY_ALPHA], (len(t), 1)))
    triangles, colors = np.concatenate(triangles), np.concatenate(colors)
    normal = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    normal /= np.linalg.norm(normal, axis=1, keepdims=True) + 1e-12
    light = LightSource(azdeg=315.0, altdeg=60.0).shade_normals(normal, fraction=1.0)[:, None]
    colors[:, :3] = np.clip(colors[:, :3] * (0.72 + 0.30 * light) + 0.25 * (1 - colors[:, :3]) * light ** 4, 0, 1)
    fig = plt.figure(figsize=(WIDTH_PT / 72, WIDTH_PT / 72))
    fig.patch.set_alpha(0)
    ax = fig.add_axes([0, 0, 1, 1], projection="3d")
    ax.add_collection3d(Poly3DCollection(triangles, facecolors=colors, edgecolors="none"))
    width, depth = size[0] * UM_PER_PX, size[1] * UM_PER_PX
    bottom, top = float(triangles[..., 2].min()), float(triangles[..., 2].max())
    ax.set(xlim=(0, width), ylim=(0, depth), zlim=(bottom - 1, top + 1))
    ax.set_box_aspect((width, depth, top - bottom + 2), zoom=ZOOM)
    ax.set_proj_type("ortho")
    ax.view_init(elev=ELEVATION, azim=AZIMUTH)
    ax.set_axis_off()
    ax.patch.set_alpha(0)
    ax.plot([width - 2 - SCALE_BAR_UM, width - 2], [0, 0], [bottom, bottom], color="black", lw=SCALE_BAR_PT, solid_capstyle="butt")
    with tempfile.TemporaryDirectory() as tmp:
        fig.savefig(Path(tmp) / "view.png", dpi=DPI, transparent=True)
        picture = plt.imread(Path(tmp) / "view.png")
    return cut(picture)


def main(out_dir):
    field = np.load(inp(f"{ANNOTATED}/bundles/{K10MS2[8].tag}_bundle.npz"), allow_pickle=True)
    whole = pd.read_csv(inp(f"{ANNOTATED}/corrected/{K10MS2[8].tag}_columns_corrected.csv"))
    px_um = float(field["dxy"])
    x0, y0, width, height = WINDOW_UM
    cells = whole[(whole.x_um >= x0) & (whole.x_um < x0 + width) & (whole.y_um >= y0) & (whole.y_um < y0 + height)].copy()
    left, top, nx, ny = (int(round(v / px_um)) for v in WINDOW_UM)
    masks = field["mask"][:, top:top + ny, left:left + nx]
    edus = cells.column_id[(cells.column_id > 0) & (cells.column_id < 60000)]
    centers = whole[whole.column_id.isin(edus)].groupby("column_id")[["x_um", "y_um"]].mean()
    number = {c: i for i, c in enumerate(centers.sort_values(["y_um", "x_um"]).index)}
    cells["edu"] = cells.column_id.map(number).fillna(-1).astype(int)
    cells = cells[cells.label.isin(np.unique(masks))]

    boxes = ndi.find_objects(masks)
    one = lambda label: masks[boxes[label - 1]] == label  # noqa: E731
    footprints, surfaces, planes = {}, {}, []
    for label, edu in cells[["label", "edu"]].itertuples(index=False):
        box = boxes[label - 1]
        if edu >= 0:
            footprints.setdefault(edu, np.zeros((ny, nx), bool))[box[1:]] |= one(label).any(0)
        smooth = ndi.gaussian_filter(np.pad(one(label).astype(np.float32), 2), SMOOTH)
        v, t, _, _ = marching_cubes(smooth, 0.5, step_size=MESH_STEP, allow_degenerate=False)
        surfaces[label] = (v - 2 + [s.start for s in box]).astype(np.float32), t
        planes.append(ndi.center_of_mass(one(label))[0] + box[0].start)
    cells["color"] = cells.edu.map(color_numbers(footprints, px_um)).fillna(-1).astype(int)

    from_above = np.zeros((ny, nx), np.int32)
    for label in cells.assign(in_edu=cells.color >= 0).sort_values(["in_edu", "depth_um"]).label:
        from_above[boxes[label - 1][1:]][one(label).any(0)] = label
    cells[["label", "x_um", "y_um", "depth_um", "column_id", "is_cap", "edu", "color"]].to_csv(out(out_dir, OUTPUTS[0]), index=False)
    np.savez_compressed(out(out_dir, OUTPUTS[1]), label=from_above)
    plt.imsave(out(out_dir, OUTPUTS[2]), view_3d(cells.assign(z_vox=planes), surfaces, (nx, ny)))
    out(out_dir, OUTPUTS[3]).write_text(json.dumps(dict(
        elevation=ELEVATION, azimuth=AZIMUTH, origin_px=[left, top], size_px=[nx, ny], um_per_px=px_um), indent=1) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
