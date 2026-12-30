"""Fig. 1B's side view: maximum projection of a slab 11 um thick through one field (K10MS2 mouse 1, ROI2, 0 h). It is
resampled to 1890 x 658 px (Lanczos) and displayed linearly: H2B in magenta, MCP-GFP in green, collagen (SHG) in blue. Seconds."""
import sys
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.paths import K10MS2, inp, out  # noqa: E402

STACK = f"snapshot/WT_revisits/{K10MS2[1].folder}/hpc_analysis/ROI2/0h/*_flat_p3.tif"     # z, channel, y, x (SHG, MCP-GFP, H2B)
PLANES, ROWS, COLUMNS = slice(17, 68), slice(254, 295), slice(461, 731)
SIZE, INCHES = (1890, 658), 1.610                                # px, printed width
BLACK_WHITE = ((264.78299956361013, 1308.457584694006), (1094.5849900119163, 10926.859992008121), (911.2570503658395, 7660.823621261921))
OUTPUTS = ['images/B/side_view.png']


def main(out_dir):
    slab = np.asarray(tifffile.memmap(inp(STACK), mode="r")[PLANES, :, ROWS, COLUMNS]).astype(np.float32).max(axis=2)
    collagen, mcp, h2b = (
        np.clip((np.asarray(Image.fromarray(slab[:, c]).resize(SIZE, Image.LANCZOS)) - black) / (white - black), 0, 1)
        for c, (black, white) in enumerate(BLACK_WHITE))
    picture = np.stack([h2b, mcp, np.clip(h2b + collagen, 0, 1)], -1)
    dpi = SIZE[0] / INCHES
    Image.fromarray((picture * 255 + 0.5).astype(np.uint8)).save(out(out_dir, OUTPUTS[0]), dpi=(dpi, dpi))


if __name__ == "__main__":
    main(sys.argv[1])
