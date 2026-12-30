"""The images of cells in Fig. 4A and H: maximum over some planes of a field. Each channel is displayed linearly from its black to its white
point, and the image is rotated about the field's center and cut.

A: polarized and uniform transcript in K10MS2 mice and uniform transcript in a K14MS2 mouse: nuclei (H2B) magenta, MCP-GFP green. The K10 images are
   resampled to 241 x 241 px. The K14 image is sampled on its grid.
   The MCP-GFP of these three stacks was median-filtered (3 x 3 pixels) in Fiji before this script (Process > Noise > Despeckle).
H: polarized and uniform protein in a K10-mNeonGreen mouse: K10-mNeonGreen green, H2B magenta."""
import sys
from pathlib import Path

import numpy as np
import tifffile
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.paths import inp, out  # noqa: E402

IMAGES = "downstream/paper_inputs/fig4_source_crops/inputs"
K10_POLARIZED = f"{IMAGES}/src_3B/t17/day0_FLAT_desp_selZ_region.tif"                        # z, channel, y, x. 1 = MCP-GFP, 2 = H2B
K10_UNIFORM = f"{IMAGES}/src_3B/full/*_flat_xy_corrected.tif"                                       # pages z x channel
PROTEIN = f"{IMAGES}/*/*_region_z15-31_x0_y1300.tif"                                         # z, channel, y, x. 1 = K10-mNeonGreen, 2 = H2B
K14 = "downstream/paper_inputs/processed_images/*K14MS2/*flat despeckled.tif"
OUTPUTS = ["images/A/k10_polarized_tile_pair.tif", "images/A/k10_uniform_tile_pair.tif", "images/A/k14_uniform_tile.tif",
           "images/H/polarized_tile.tif", "images/H/uniform_tile.tif"]


def shown(image, black, white):
    return np.clip((image.astype(float) - black) / (white - black), 0, 1) * 255


def cut(green, magenta, degrees, x, y, side):
    """The field as RGB, turned counterclockwise, and a square of it"""
    rgb = np.stack([magenta, green, magenta], -1).round()
    turned = np.stack([ndi.rotate(rgb[..., c], degrees, reshape=True, order=3) for c in range(3)], -1).clip(0, 255)
    return turned[y:y + side, x:x + side]


def resampled(image, side):
    return np.stack([ndi.zoom(image[..., c], side / len(image), order=3) for c in range(3)], -1)[:side, :side].clip(0, 255)


def k10_images():
    field = tifffile.imread(inp(K10_POLARIZED))[26:31].max(0)[:, ::-1, ::-1]
    polarized = cut(shown(field[1], 1493.6216481389094, 6525.561825407881), shown(field[2], 117.83846151926939, 23646.317805695635), -66.36, 369, 93, 210)
    with tifffile.TiffFile(inp(K10_UNIFORM)) as t:
        h2b, mcp = (np.max([t.pages[3 * z + c].asarray()[617:1698, :876] for z in range(29, 40)], 0) for c in (0, 1))
    uniform = cut(shown(mcp, 1066.8963213316483, 4990.539569375509), shown(h2b, -369.38183057444246, 30141.76653937895), -127.42, 659, 492, 210)
    return [resampled(v, 241).round() for v in (polarized, uniform)]


def k14_image():
    """465 x 441 px of 1/27.76 um about the nucleus and turned so that its long axis stands as in the K10 images"""
    field = np.asarray(tifffile.memmap(inp(K14))[49:58, :, 172:847, 383:1058]).max(0).astype(float)
    y, x = np.meshgrid((np.arange(465) + 0.5 - 465 / 2) / 27.76 / 0.08, (np.arange(441) + 0.5 - 441 / 2) / 27.76 / 0.08, indexing="ij")
    cy, cx, turn = 335.1915966386555, 340.30450725744845, np.radians(56.41083827292056)
    at = [cy + y * np.cos(turn) - x * np.sin(turn), cx + y * np.sin(turn) + x * np.cos(turn)]
    mcp, h2b = (np.clip((ndi.map_coordinates(field[c], at, order=3) - black) / (white - black) * 255, 0, 255)
                for c, black, white in ((1, 1850.0, 6500.0), (2, 378.0, 9397.919843597263)))
    return np.dstack([h2b, mcp, h2b]).round()


def protein_images():
    field = tifffile.imread(inp(PROTEIN))
    for planes, k10, h2b_white, place in ((slice(7, 10), (2616.7585106991346, 5749.676384220966), 10991.348190982404, (63.63, 411, 665, 191)),
                                          (slice(9, 12), (2298.2599861069016, 6034.308190844765), 11742.38185319491, (-26.81, 334, 566, 191))):
        view = field[planes].max(0)
        yield np.floor(cut(shown(view[1], *k10), shown(view[2], 1200.0, h2b_white), *place))


def main(out_dir):
    for rel, image in zip(OUTPUTS, [*k10_images(), k14_image(), *protein_images()]):
        tifffile.imwrite(out(out_dir, rel), image.astype(np.uint8))


if __name__ == "__main__":
    main(sys.argv[1])
