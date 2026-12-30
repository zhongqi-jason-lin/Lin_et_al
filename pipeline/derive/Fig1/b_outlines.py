"""The outlines of the nuclei in Fig. 1B's picture of the transcription sites (images/B/sites_outlines.json) from a render of the
segmentation by the same camera in which each nucleus has one flat color (napari on white). Lines in fractions of the picture's width and
height. Seconds."""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from skimage.measure import find_contours
from skimage.segmentation import expand_labels

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.paths import inp, out  # noqa: E402

RENDER = "downstream/paper_inputs/fig1b_site_ids/work/b_ids"
OUTPUTS = ['images/B/sites_outlines.json']


def nuclei(picture, colors):
    """The nucleus seen at each pixel by the nearest color. Its largest piece with holes filled and grown over the blended pixels between nuclei"""
    pixels = picture.reshape(-1, 3)
    distance = ((pixels[:, None] - colors[None]) ** 2).sum(-1)
    seen = distance.argmin(1) + 1
    seen[(pixels.min(1) > 0.97) | (distance.min(1) > 0.004)] = 0
    seen = seen.reshape(picture.shape[:2])
    whole = np.zeros_like(seen)
    for label in np.unique(seen[seen > 0]):
        pieces, _ = ndi.label(seen == label)
        size = np.bincount(pieces.ravel())[1:]
        if size.max() >= 60:
            whole[ndi.binary_fill_holes(pieces == size.argmax() + 1)] = label
    return expand_labels(whole, 3) * (seen > 0)


def outlines(labels):
    h, w = labels.shape
    for label in np.unique(labels[labels > 0]):
        smooth = np.pad(ndi.gaussian_filter((labels == label).astype(float), 1.2), 1)
        for line in find_contours(smooth, 0.5):
            if len(line) >= 25:
                yield [[round(float((x - 0.5) / w), 6), round(float((y - 0.5) / h), 6)] for y, x in line]


def main(out_dir):
    colors = np.array([c for _, _, c in json.loads(inp(f"{RENDER}/sites_ids.json").read_text())["labels"]], float) / 255
    labels = nuclei(np.load(inp(f"{RENDER}/sites_idcolour.npy")), colors)
    out(out_dir, OUTPUTS[0]).write_text(json.dumps(dict(shape=labels.shape, nuclei=len(np.unique(labels)) - 1, lines=list(outlines(labels)))))


if __name__ == "__main__":
    main(sys.argv[1])
