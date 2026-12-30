#!/usr/bin/env python
"""Hair follicles (step 2): a small folder with the images to draw on. It is copied to a computer with napari.

    python packet.py --cohort-dir <folder of mice> --cohort <name> --out-dir <folder> [--sample <mouse>] [--no-seed]

Writes <out-dir>/hf_packet_<name>/: items/<mouse>__<field>__<visit>.npz (the SHG image, the H2B image, the candidate outlines of
candidates.py), manifest.csv and a copy of draw.py. The SHG image shown is the maximum from the collagen to 6 slices below it, so
that the edges of the follicles are clear.
"""
import argparse
import csv
import shutil
from pathlib import Path

import numpy as np
import tifffile


def enumerate_cohort(cohort_dir):
    """Every visit below cohort_dir that has a *_follicle_data.npz: its key <mouse>/<field>/<visit> and paths."""
    items = []
    for npz in sorted(Path(cohort_dir).rglob("*_follicle_data.npz")):
        sample, roi, tp = npz.relative_to(cohort_dir).parts[0], npz.parent.parent.name, npz.parent.name
        items.append({"key": f"{sample}/{roi}/{tp}", "sample": sample, "roi": roi, "tp": tp, "npz": npz})
    return items


def slugify(key):
    return key.replace("/", "__").replace(" ", "_")


def projection(flat_path, z_ref, ch, below):
    """The maximum of a channel of the flattened stack (Z, C, Y, X) from slice z_ref to `below` slices deeper."""
    with tifffile.TiffFile(flat_path) as tf:
        Z, C = tf.series[0].shape[:2]
        z0 = max(0, int(round(z_ref)))
        planes = [tf.pages[z * C + ch].asarray() for z in range(z0, min(Z, z0 + below + 1))] if len(tf.pages) > 1 else None
    if planes is None:                                        # an ImageJ stack larger than 4 GB is stored as one page
        planes = tifffile.memmap(flat_path)[z0:min(Z, z0 + below + 1), ch]
    return np.asarray(planes).max(axis=0).astype(np.float32)


def build_packet(cohort_dir, cohort, out_dir, samples=None, with_seed=True):
    items = [it for it in enumerate_cohort(cohort_dir) if not samples or it["sample"] in samples]
    pkt = Path(out_dir) / f"hf_packet_{cohort}"
    (pkt / "items").mkdir(parents=True, exist_ok=True)
    (pkt / "results").mkdir(exist_ok=True)
    rows = []
    for it in items:
        flat = Path(str(it["npz"]).replace("_follicle_data.npz", "_flat_p3.tif"))
        z_ref = float(np.median(np.load(str(it["npz"]).replace("_follicle_data.npz", "_z_p3.npy"))))
        seed = np.load(it["npz"])["labels"].astype(np.int32)
        if not with_seed:
            seed[:] = 0
        slug = slugify(it["key"])
        np.savez_compressed(pkt / "items" / f"{slug}.npz", key=np.array(it["key"]), shg_mip=projection(flat, z_ref, 0, 6),
                            h2b_mip=projection(flat, z_ref, 2, 2), seed_labels=seed)
        rows.append({"slug": slug, "key": it["key"], "n_seed": int(seed.max())})
        print("  packed", it["key"])
    with (pkt / "manifest.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["slug", "key", "n_seed"])
        w.writeheader()
        w.writerows(rows)
    shutil.copy2(Path(__file__).parent / "draw.py", pkt / "draw.py")
    print(f"packet: {pkt} ({len(rows)} images)")
    return pkt


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cohort-dir", required=True, type=Path)
    ap.add_argument("--cohort", required=True)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--sample", action="append", default=None, help="only this mouse (repeatable)")
    ap.add_argument("--no-seed", action="store_true", help="start from an empty image instead of the candidates")
    a = ap.parse_args()
    build_packet(a.cohort_dir, a.cohort, a.out_dir, samples=a.sample, with_seed=not a.no_seed)
