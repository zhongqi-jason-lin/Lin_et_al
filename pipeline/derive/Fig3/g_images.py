"""Images of Fig. 3G: Fig3G_tiles.png has the 12 tiles of the ablated field (_ablation_images.py) put in their places on the Illustrator page
(_art.py) and rendered at 850 px per inch. One column per visit (0, 4, 12 and 24 h) with the suprabasal, basal and side views. The four
columns are joined without a gap. Fig3G_tiles.json: the columns' widths (px), the side of a tile, the circle of the ablated region and the
heights that the side views span."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _ablation_images as I  # noqa: E402
import _art  # noqa: E402
from common.paths import out  # noqa: E402

OUTPUTS = ["images/G/Fig3G_tiles.png", "images/G/Fig3G_tiles.json"]
PRINTED = 0.9758 * 0.7121 * _art.G_TILE_W / I.TILE_PT              # size of a tile on the page of the figure
CIRCLE = dict(facecolor=(1.0, 0.95, 0.3, 0.30), edgecolor="white", lw=1.0 / PRINTED, ls=(0, (3.0, 2.0)))       # prints 1 pt wide
COLUMNS, BOTTOM = ((1898, 2733), (2803, 3637), (3707, 4541), (4611, 5446)), 2179       # the tiles in the rendered rectangle (px)


def main(out_dir):
    tiles, geometry = I.tiles(CIRCLE)

    def place(doc, page):
        for key, xref in _art.G_TILE_XREFS.items():
            _art.replace_image(doc, page, xref, tiles[key][::-1])            # the page holds these images upside down
    a = _art.render(_art.art_page(place), _art.G_RECT, _art.crop_dpi(_art.G_RECT))
    _art.save_png(np.concatenate([a[:BOTTOM, x0:x1] for x0, x1 in COLUMNS], axis=1), out(out_dir, OUTPUTS[0]))
    geometry["columns_px"] = [x1 - x0 for x0, x1 in COLUMNS]
    out(out_dir, OUTPUTS[1]).write_text(json.dumps(geometry, indent=1) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
