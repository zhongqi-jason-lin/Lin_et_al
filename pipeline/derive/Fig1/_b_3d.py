"""Fig. 1B's two 3D pictures rendered in napari 0.5: a box of one field (K10MS2 mouse 1, ROI2, 0 h, rows 226-330,
columns 461-731, all planes) seen from behind and slightly from above.

  nuclei3D.png  every segmented nucleus as a surface smoothed with a Gaussian of 0.3 um and cut at the box. Its color is one of
                napari's label map
  sites.png     maximum projection of MCP-GFP inside the nuclei displayed linearly in inverted gray with a green sphere at each
                transcription site

    LIN_NAPARI_PYTHON=<python with napari 0.5> python -B pipeline/derive/Fig1/_b_3d.py <out_dir>

Run in the derive environment, which reads the image and the table of nuclei. It starts itself again with LIN_NAPARI_PYTHON for the
drawing under xvfb-run with Mesa's software OpenGL (_b_3d_env.txt lists the packages used). About 2 min and 8 GB. run.py leaves it out
(its name starts with "_"), because it needs napari."""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[3] / "code"))
from lab_names import K10MS2  # noqa: E402

FIELD = f"snapshot/WT_revisits/{K10MS2[1].folder}/hpc_analysis"
STACK = f"{FIELD}/ROI2/0h/*_flat_p3.tif"                                                      # z, channel, y, x (SHG, MCP-GFP, H2B)
MASKS = f"{FIELD}/ROI2/0h/*_toseg_nucleus_flattened_masks_p3.tif"
CELLS = f"{FIELD}/_stats/native/ROI2/0h.19015504_686534066fdf41af.parquet"
ROWS, COLUMNS = (226, 330), (461, 731)
VOXEL = np.array([0.5, 0.27, 0.27])                              # um (z, y, x)
SMOOTH_UM = 0.3
AZIMUTH, ELEVATION = np.deg2rad(2), np.deg2rad(5)
# label: number of its color in napari's label map. The other nuclei have napari's own color for their label.
COLORS = {56: 17, 66: 22, 93: 46, 170: 30, 215: 1, 229: 11, 299: 17, 446: 45, 448: 23, 452: 0, 453: 1, 503: 12, 504: 36, 508: 45,
          512: 22, 515: 28, 604: 33, 606: 23, 612: 46, 613: 24, 704: 17, 707: 20, 807: 23, 810: 30, 813: 26, 1041: 46, 1044: 34,
          1051: 39, 1057: 8, 1164: 11, 1166: 4, 1171: 0, 1175: 13, 1177: 18, 1297: 4, 1302: 34, 1306: 1, 1310: 31, 1419: 22,
          1420: 45, 1530: 7, 1533: 1, 1534: 1, 1675: 39, 1676: 17, 1682: 33}
NUCLEI_OPACITY = 0.82                                            # over white
MCP_WHITE = 14886.468161653895                                   # black = 0
SPHERE_UM, SPHERE_OPACITY = 2.5, 0.4
CANVAS = (640, 260)                                              # px before enlargement
# enlargement of the canvas, then scale, shift and size of the picture (px), and its printed width (inches)
NUCLEI = dict(enlarge=6.4, scale=0.8141423793597706, shift=(-767.514094601051, -236.33803153368365), size=(1783, 610), inches=1.602)
SITES = dict(enlarge=6, scale=0.8654139156932453, shift=(-778.5657694261047, -245.93219908583035), size=(1758, 589), inches=1.579)
OUTPUTS = ["images/B/nuclei3D.png", "images/B/sites.png"]


def smoothed(labels, margin):
    """The masks after the Gaussian without the margin around them."""
    from scipy import ndimage as ndi
    f = ndi.gaussian_filter(labels.astype(np.float32), SMOOTH_UM / VOXEL, mode="constant")
    return f[tuple(slice(m, n - m) for m, n in zip(margin, f.shape))]


def nuclei_surfaces(masks):
    """(vertices in um, triangles, label of each vertex) of the nuclei in the box."""
    from scipy import ndimage as ndi
    from skimage.measure import marching_cubes
    margin = [int(np.ceil(3 * s)) + 2 for s in SMOOTH_UM / VOXEL]
    boxes = ndi.find_objects(masks)
    vertices, triangles, labels, n = [], [], [], 0
    for label in np.unique(masks[:, slice(*ROWS), slice(*COLUMNS)])[1:]:
        lo = [max(0, s.start - m) for s, m in zip(boxes[label - 1], margin)]
        hi = [min(size, s.stop + m) for s, m, size in zip(boxes[label - 1], margin, masks.shape)]
        one = (masks[tuple(slice(a, b) for a, b in zip(lo, hi))] == label).astype(np.float32)
        one = ndi.gaussian_filter(one, SMOOTH_UM / VOXEL)
        y, x = np.arange(lo[1], hi[1])[None, :, None], np.arange(lo[2], hi[2])[None, None, :]
        one = one * ((y >= ROWS[0]) & (y < ROWS[1]) & (x >= COLUMNS[0]) & (x < COLUMNS[1]))
        one = np.pad(one, 1)
        if one.max() <= 0.5:
            continue
        v, t, _, _ = marching_cubes(one, 0.5, spacing=tuple(VOXEL))
        vertices.append(v + (np.array(lo) - 1) * VOXEL); triangles.append(t + n); labels.append(np.full(len(v), label)); n += len(v)
    return np.concatenate(vertices), np.concatenate(triangles), np.concatenate(labels)


def mcp_in_nuclei(mcp, masks, fine=(4, 2, 2)):
    """(MCP-GFP inside the smoothed nuclei of the box on a finer grid, its voxel size, the position of its first voxel; um)."""
    from scipy import ndimage as ndi
    margin = [0] + [int(np.ceil(3 * s)) + 2 for s in SMOOTH_UM / VOXEL[1:]]
    around = masks[:, ROWS[0] - margin[1]:ROWS[1] + margin[1], COLUMNS[0] - margin[2]:COLUMNS[1] + margin[2]] > 0
    inside, mcp = np.pad(smoothed(around, margin), 1), np.pad(mcp[:, slice(*ROWS), slice(*COLUMNS)].astype(np.float32), 1)
    fine = np.array(fine)
    grid = np.meshgrid(*[((np.arange(n * k) + 0.5) / k - 0.5).astype(np.float32) for n, k in zip(inside.shape, fine)], indexing="ij")
    volume = ndi.map_coordinates(mcp, grid, order=1, mode="nearest") * (ndi.map_coordinates(inside, grid, order=1, mode="constant") > 0.5)
    return volume.astype(np.float32), VOXEL / fine, (np.array([0, ROWS[0], COLUMNS[0]]) - 1 + (0.5 / fine - 0.5)) * VOXEL


def site_positions(masks):
    """The transcription sites in the box (um)."""
    import pandas as pd
    from common.paths import inp
    cells = pd.read_parquet(inp(CELLS)).set_index("label")
    cells = cells.loc[np.unique(masks[:, slice(*ROWS), slice(*COLUMNS)])[1:]]
    zyx = cells[cells.is_active_in_observed_region == True][[f"native_active_{a}_vox" for a in "zyx"]].to_numpy(float)   # noqa: E712
    return zyx[(zyx[:, 1] >= ROWS[0]) & (zyx[:, 1] < ROWS[1]) & (zyx[:, 2] >= COLUMNS[0]) & (zyx[:, 2] < COLUMNS[1])] * VOXEL


def draw(folder):
    """In napari: the two views as arrays in folder."""
    import napari
    from napari.utils.colormaps.colormap_utils import label_colormap
    d = np.load(folder / "scene.npz")
    viewer = napari.Viewer(show=True, ndisplay=3)
    window = viewer.window._qt_window
    window.resize(CANVAS[0] + 200, CANVAS[1] + 200)
    viewer.theme = "light"
    for panel in ("dockLayerControls", "dockLayerList"):
        getattr(viewer.window._qt_viewer, panel).hide()
    toward = np.array([np.sin(ELEVATION), -np.cos(ELEVATION) * np.cos(AZIMUTH), np.cos(ELEVATION) * np.sin(AZIMUTH)])
    up = np.array([-1.0, 0, 0])                                  # the skin's surface is up
    up = up - toward * (up @ toward)
    up /= np.linalg.norm(up)

    def picture(enlarge):
        camera = viewer.camera
        camera.set_view_direction(tuple(toward), tuple(up))
        camera.perspective = 0.0
        camera.center = tuple(d["center"])
        camera.zoom = 0.85 * CANVAS[0] / ((COLUMNS[1] - COLUMNS[0]) * VOXEL[2])
        for layer in viewer.layers:
            if layer._type_string == "surface":                  # light from the camera after it was moved
                qt = viewer.window._qt_viewer
                light = (getattr(qt, "layer_to_visual", None) or qt.canvas.layer_to_visual)[layer].node.shading_filter
                light.light_dir = tuple(toward[::-1])
                light.ambient_light, light.diffuse_light, light.specular_light = (1, 1, 1, 0.2), (1, 1, 1, 1.0), (1, 1, 1, 0.0)
        shot = viewer.screenshot(canvas_only=True, size=(int(CANVAS[1] * enlarge), int(CANVAS[0] * enlarge)), flash=False)
        return shot[..., :3].astype(np.float32) / 255

    palette = label_colormap(49, 0.5).colors
    colors = np.ones((len(d["labels"]), 4), palette.dtype)
    colors[:, :3] = palette[[COLORS.get(label, (label - 1) % 49 + 1) for label in d["labels"].tolist()], :3]
    viewer.add_surface((d["vertices"], d["triangles"]), vertex_colors=colors, shading="smooth", blending="opaque")
    np.save(folder / "nuclei.npy", picture(NUCLEI["enlarge"]))
    viewer.layers.clear()
    viewer.add_image(d["mcp"], scale=d["mcp_voxel"], translate=d["mcp_origin"], colormap="gray_r", rendering="mip",
                     blending="translucent", contrast_limits=(0, MCP_WHITE))
    viewer.add_points(d["sites"], size=SPHERE_UM, face_color="green", opacity=SPHERE_OPACITY, ndim=3, blending="translucent_no_depth")
    np.save(folder / "sites.npy", picture(SITES["enlarge"]))


def save(view, place, path):
    """The view scaled and shifted into the picture on white."""
    from PIL import Image
    from scipy import ndimage as ndi
    k, (dx, dy), (w, h) = place["scale"], place["shift"], place["size"]
    view = ndi.gaussian_filter(view, (0.45 / k, 0.45 / k, 0))
    view = np.stack([ndi.affine_transform(view[..., c], [1 / k, 1 / k], offset=[-dy / k, -dx / k], output_shape=(h, w), order=1,
                                          cval=1.0) for c in range(3)], -1)
    if place is NUCLEI:
        view = NUCLEI_OPACITY * view + (1 - NUCLEI_OPACITY)
    Image.fromarray((np.clip(view, 0, 1) * 255 + 0.5).astype(np.uint8)).save(path, dpi=(w / place["inches"],) * 2)


def main(out_dir):
    import tifffile
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from common.paths import inp, out
    masks = tifffile.imread(inp(MASKS))
    mcp = np.asarray(tifffile.memmap(inp(STACK), mode="r")[:, 1])
    vertices, triangles, labels = nuclei_surfaces(masks)
    volume, voxel, origin = mcp_in_nuclei(mcp, masks)
    box = np.array([[0, ROWS[0], COLUMNS[0]], [masks.shape[0], ROWS[1], COLUMNS[1]]])
    with tempfile.TemporaryDirectory(prefix="b3d_") as tmp:
        np.savez(Path(tmp) / "scene.npz", vertices=vertices, triangles=triangles, labels=labels, mcp=volume, mcp_voxel=voxel,
                 mcp_origin=origin, sites=site_positions(masks), center=box.mean(0) * VOXEL)
        env = dict(os.environ, XDG_RUNTIME_DIR=tmp, LP_NUM_THREADS="1", __GLX_VENDOR_LIBRARY_NAME="mesa",
                   __EGL_VENDOR_LIBRARY_FILENAMES="/usr/share/glvnd/egl_vendor.d/50_mesa.json")
        subprocess.run(["xvfb-run", "-a", "-s", "-screen 0 2400x1400x24", os.environ["LIN_NAPARI_PYTHON"], "-B", __file__, "--draw",
                        tmp], env=env, check=True)
        save(np.load(Path(tmp) / "nuclei.npy"), NUCLEI, out(out_dir, OUTPUTS[0]))
        save(np.load(Path(tmp) / "sites.npy"), SITES, out(out_dir, OUTPUTS[1]))


if __name__ == "__main__":
    draw(Path(sys.argv[2])) if sys.argv[1] == "--draw" else main(sys.argv[1])
