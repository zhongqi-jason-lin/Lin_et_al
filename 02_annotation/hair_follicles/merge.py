#!/usr/bin/env python
"""Hair follicles (step 4): write the drawings (<packet>/results/) into the mice's *_follicle_data.npz files.

    python merge.py --cohort-dir <folder of mice> --packet <packet folder>

Step 4 of 01_image_processing/revisit_pipeline.py reads these files. The SHG image in the file (mip) stays. The drawing becomes the
follicles: holes enclosed by paint are filled, and every connected piece is one follicle with a number from 1 to N.
"""
import argparse
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from packet import enumerate_cohort, slugify


def canonicalize_labels(painted):
    """(labels 1..N, centers (N, 2) as row, column) of a drawing. A center outside its own follicle (a C shape) moves to its
    nearest pixel."""
    mask = ndi.binary_fill_holes(np.asarray(painted) > 0)
    labels, n = ndi.label(mask)
    labels = labels.astype(np.int32)
    centroids = np.zeros((n, 2), np.float64)
    if n:
        for i, (cy, cx) in enumerate(ndi.center_of_mass(mask, labels, index=list(range(1, n + 1)))):
            comp = labels == i + 1
            ry, rx = int(round(cy)), int(round(cx))
            if not (0 <= ry < comp.shape[0] and 0 <= rx < comp.shape[1] and comp[ry, rx]):
                ys, xs = np.nonzero(comp)
                j = int(np.argmin((ys - cy) ** 2 + (xs - cx) ** 2))
                cy, cx = float(ys[j]), float(xs[j])
            centroids[i] = cy, cx
    return labels, centroids


def save_follicle_npz(path, mip, painted):
    """Write a follicle file from a drawing (manual=True). Returns the number of follicles."""
    labels, centroids = canonicalize_labels(painted)
    np.savez_compressed(str(path), mip=np.asarray(mip, dtype=np.float32), mask=labels > 0, centroids=centroids, labels=labels,
                        manual=np.array(True))
    return int(labels.max())


def merge_results(packet, cohort_dir):
    by_slug = {slugify(it["key"]): it for it in enumerate_cohort(cohort_dir)}
    for res in sorted((Path(packet) / "results").glob("*.npz")):
        item = by_slug[res.stem]
        n = save_follicle_npz(item["npz"], np.load(item["npz"])["mip"], np.load(res)["labels"])
        print(f"  {item['key']}: {n} follicles")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cohort-dir", required=True, type=Path)
    ap.add_argument("--packet", required=True, type=Path)
    a = ap.parse_args()
    merge_results(a.packet, a.cohort_dir)
