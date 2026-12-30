"""The registered stacks of the ablated field of K10MS2 mouse 9 as Fig. 3G shows them: 12 tiles of 50 um around the ablation center
(suprabasal and basal top views and the side view at 0, 4, 12 and 24 h). Nuclei are magenta and collagen is blue in the side views.
Both are displayed linearly. The registered images lie in the frame of the 0 h visit."""
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import tifffile  # noqa: E402
from matplotlib.patches import Circle  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import ablation as A  # noqa: E402
from common.paths import K10MS2  # noqa: E402

MOUSE = K10MS2[9].folder
CHANNEL = {"collagen": 0, "nuclei": 2}
TILE_UM = 50.0
BASAL_UM = 5.0                                 # basal top view: up to 5 um above the collagen
SUPRABASAL_UM = (10.0, 14.5)                   # suprabasal top view: 10 to 14.5 um above it
SIDE_UM = (-4.0, 24.0)                         # side view: 4 um below to 24 um above it,
SIDE_DEPTH_UM = 10.0                           # maximum over 10 um through the center
PERCENTILES = (1.0, 98.5)                      # display range from the 0 h tiles
BRIGHTER = 1.6                                 # the nuclei's white point is 1.6 times nearer to the black point
TILE_PT, PNG_DPI = 100.0, 600


def planes(um):
    return int(round(um / A.Z_UM))


def center():
    """The ablation center of 0 h in the registered images (x, y)"""
    row0, col0 = json.loads(A.file(MOUSE, "registered/ablated_crop_info.json").read_text())["wedge_free_offset"]
    x, y = A.centers()[MOUSE, "0h"]
    return x - col0, y - row0


def window(field_um):
    """Square around the center: its corner (x0, y0) and side in pixels"""
    half = int(round(field_um / 2 / A.XY_UM))
    x, y = center()
    return int(round(x - half)), int(round(y - half)), 2 * half


def collagen_z(visit):
    """Median height of the collagen surface in the stack (planes)"""
    return float(np.nanmedian(np.load(A.file(MOUSE, f"{visit}/*_z_p3.npy"))))


def stack(visit, channel, x0, y0, n):
    with tifffile.TiffFile(A.file(MOUSE, f"registered/ablated_crop_{visit}_p3.tif")) as tf:
        nz, nc = tf.series[0].shape[:2]
        return np.stack([tf.pages[k * nc + CHANNEL[channel]].asarray()[y0:y0 + n, x0:x0 + n] for k in range(nz)])


def display_range(image):
    return tuple(np.percentile(image[image > 0].astype(float), PERCENTILES))


def scaled(image, limits):
    return np.clip((image.astype(float) - limits[0]) / (limits[1] - limits[0]), 0, 1)


def views(visit, x0, y0, n):
    """{view: maximum projection of the nuclei}, and the collagen of the side view"""
    z = collagen_z(visit)
    below, nearest = int(np.floor(z)), int(round(z))              # the plane under the surface, the plane nearest to it
    nuclei = stack(visit, "nuclei", x0, y0, n)
    y = center()[1] - y0
    half = int(round(SIDE_DEPTH_UM / 2 / A.XY_UM))
    slab = (slice(max(below - planes(SIDE_UM[1]), 0), below + planes(-SIDE_UM[0]) + 1), slice(int(round(y - half)), int(round(y + half))))
    return dict(basal=nuclei[below - planes(BASAL_UM) + 1:below + 1].max(0),
                suprabasal=nuclei[max(nearest - planes(SUPRABASAL_UM[1]), 0):nearest - planes(SUPRABASAL_UM[0]) + 1].max(0),
                xz=nuclei[slab].max(1)), stack(visit, "collagen", x0, y0, n)[slab].max(1), nuclei, below


def rgb(nuclei, limits, collagen=None, collagen_limits=None):
    m = scaled(nuclei, limits)
    b = m if collagen is None else np.clip(m + scaled(collagen, collagen_limits), 0, 1)
    return np.dstack([m, np.zeros_like(m), b])


def page_image(size_pt, extent, image, circle=None):
    """The tile as a picture at 600 px per inch with the ablated region's dashed circle"""
    fig = plt.figure(figsize=(size_pt[0] / 72, size_pt[1] / 72))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_axis_off()
    ax.imshow(image, extent=extent, interpolation="none", aspect="equal" if circle else "auto")
    if circle:
        ax.add_patch(circle)
    ax.set_xlim(*extent[:2]); ax.set_ylim(*extent[2:])
    fig.set_dpi(PNG_DPI); fig.canvas.draw()
    a = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return a


def tiles(circle_style):
    """{(view, visit): RGB}, and the geometry of the tiles"""
    x0, y0, n = window(TILE_UM)
    side = n * A.XY_UM
    cx, cy = ((c - o) * A.XY_UM for c, o in zip(center(), (x0, y0)))
    images, limits = {}, None
    for visit in A.VISITS:
        view, collagen, nuclei, below = views(visit, x0, y0, n)
        if limits is None:                        # display range: 0 h, basal view and 10.5 to 16 um above the collagen
            suprabasal = nuclei[below - planes(16.0):below - planes(10.5) + 1].max(0)
            lo, hi = display_range(np.maximum(suprabasal, view["basal"]))
            limits = (lo, lo + (hi - lo) / BRIGHTER), display_range(collagen)
        for name in ("suprabasal", "basal"):
            circle = Circle((cx, cy), A.RADIUS_UM, **circle_style)
            images[name, visit] = page_image((TILE_PT, TILE_PT), (0, side, side, 0), rgb(view[name], limits[0]), circle)
        height = TILE_PT * (SIDE_UM[1] - SIDE_UM[0]) / side
        images["xz", visit] = page_image((TILE_PT, height), (0, side, *SIDE_UM), rgb(view["xz"], limits[0], collagen, limits[1]))
    return images, dict(tile_um=side, circle_center_um=[cx, cy], circle_radius_um=A.RADIUS_UM, side_view_um=list(SIDE_UM))
