"""The analyzed nuclei of one imaged field and visit from the image pipeline's tables of matched nuclei."""
from pathlib import Path

from . import paths, store

SURFACE = {"matched_collagen_surface_variant": "p3", "matched_depth_calculation": "scalar_median_flattened_bm"}


def fields(mouse_dir):
    """[(field, visit)] with a table for a mouse's folder (relative to the data root)."""
    root = paths.resolve(f"{mouse_dir}/hpc_analysis/_stats/matched")
    return [(d.name, visit) for d in sorted(p for p in root.iterdir() if p.is_dir())
            for visit in sorted({m.name.split(".")[0] for m in d.glob("*.manifest.json")})]


def table(mouse_dir, field, visit):
    """One row per nucleus of 50-500 um3 inside the area imaged at every visit. Heights are um above the collagen
    (distance_above_collagen_um). All are measured from the same kind of collagen surface."""
    cells = store.load("matched", (Path(mouse_dir).name, field, visit), f"{mouse_dir}/hpc_analysis")
    for column, value in SURFACE.items():
        if set(cells[column]) != {value}:
            raise ValueError(f"{mouse_dir} {field} {visit}: {column} is not {value}")
    return cells
