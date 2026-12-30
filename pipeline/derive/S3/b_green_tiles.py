"""Fig. S3B: K10 and K14 protein in control and HRas G12V skin at day 7 in the green channel of the images of Fig. 3D (common/day7_tiles.py).

K10: 16-bit values 700-1400 shown as 0-255, then the black point raised to 30 and the rest stretched to 255. K14: the display range saved in
the file. S3B_collagen_lines.json: the collagen line of each image as its row (pixel edges from the top) in every pixel column."""
import json
import sys
from pathlib import Path

import fitz
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import day7_tiles as T  # noqa: E402
from common.paths import inp, out  # noqa: E402

OUTPUTS = ["images/B/S3B_K10_CTR.png", "images/B/S3B_K14_CTR.png", "images/B/S3B_K10_HRas.png", "images/B/S3B_K14_HRas.png",
           "images/B/S3B_collagen_lines.json"]
ART = "downstream/paper_inputs/main_figures_art/work/src/main_figures_*.ai"
K10_BLACK = 30


def main(out_dir):
    doc = fitz.open(inp(ART))
    k14 = T.k14_tiles(doc, doc[1])
    lines = {}
    for tag in ("CTR", "HRas"):
        a, ranges = T.k10_tile(tag)
        green = T.composite(a, ranges)[..., 1].astype(float)
        green = np.round(np.clip((green - K10_BLACK) / (255.0 - K10_BLACK), 0, 1) * 255).astype(np.uint8)
        b, b_ranges = k14[tag]
        for stain, image, line in (("K10", green, T.line_of(a, False)), ("K14", T.composite(b, b_ranges)[..., 1], T.line_of(b, True))):
            Image.fromarray(np.ascontiguousarray(image)).save(out(out_dir, f"images/B/S3B_{stain}_{tag}.png"))
            lines[f"{stain}_{tag}"] = [round(float(v), 2) for v in line]
    out(out_dir, OUTPUTS[-1]).write_text(json.dumps(lines, indent=1) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
