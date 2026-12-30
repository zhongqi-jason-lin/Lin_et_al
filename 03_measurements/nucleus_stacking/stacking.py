"""Nucleus stacking in the suprabasal layers of the E-cadherin mice as observed and under random packing (fig. S5 D and E, Methods).

    python stacking.py <k> [--out DIR]     one imaged field at one visit, k = 0-55 (../common/ecad_mice.py)
        -> <DIR>/<visit>/field_<mouse>_<field>.json: n_cells (suprabasal nuclei of the cell table), real (share of them that is
           stacked), floor (the mean of this share over 5 chains of random packing), floor_chains
Settings: LIN_DATA_ROOT (the data root), --out or LIN_MEASURE_OUT. pipeline/derive/S5/de_stacking.py reads the results.

A nucleus is suprabasal when it lies more than 8.5 um above the collagen. Two nuclei overlap when their outlines, projected on the plane
of the skin, share at least 25% of the smaller outline. A suprabasal nucleus is stacked when
  - a suprabasal nucleus 2-10 um higher overlaps it, or
  - nothing more than 2 um higher overlaps it (it is the top of its column) and a suprabasal nucleus 2-10 um lower does.

Random packing: the suprabasal nuclei move sideways at random. Each keeps its own segmented shape and height and never moves into
another nucleus. The basal nuclei and those cut by the edge of the image stay in place. In one sweep every nucleus tries one step of up to
3 um in x and y. A chain starts from the observed arrangement, runs 300 sweeps and is read every 10 sweeps over the last 100. If the
share still drifts by more than 0.02 over these 100 sweeps, 200 more follow and the last 100 are read instead.

All segmented nuclei take part including those that the pipeline's quality rules left out of the cell table. The distance of such a nucleus from the
collagen follows from its z position in the flattened stack by a straight-line fit through the nuclei of the cell table.
"""
import argparse
import json
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from numba import njit
from skimage.measure import regionprops_table

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.ecad_mice import FIELDS, MICE  # noqa: E402
from common.settings import data, lab_name, out_dir  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "01_image_processing"))
from cell_stats.loader import load as load_cells  # noqa: E402

BASAL_UM = 8.5                                     # distance from the collagen that separates basal from suprabasal nuclei
DZ_MIN, DZ_MAX, MIN_OVERLAP = 2.0, 10.0, 0.25
XY_UM = 0.27
STEP = int(round(3.0 / XY_UM))                     # pixels
CHAINS, SWEEPS, EXTRA_SWEEPS, READ_SWEEPS, READ_EVERY, MAX_DRIFT = 5, 300, 200, 100, 10, 0.02
CELL = 64                                          # side of a square of the search grid in pixels


# ---- compiled: the stacking rule and the moves. A nucleus is a label. Its outline is a bitmap at (by, bx) of size (bh, bw) ----

@njit(cache=True)
def shared_pixels(a, b, oy, ox, by, bx, bh, bw, start, bitmap):
    """Pixels that the outlines of labels a and b share after each is moved by its (oy, ox)."""
    ya, xa, yb, xb = by[a] + oy[a], bx[a] + ox[a], by[b] + oy[b], bx[b] + ox[b]
    n = 0
    for y in range(max(ya, yb), min(ya + bh[a], yb + bh[b])):
        ra, rb = start[a] + (y - ya) * bw[a] - xa, start[b] + (y - yb) * bw[b] - xb
        for x in range(max(xa, xb), min(xa + bw[a], xb + bw[b])):
            if bitmap[ra + x] and bitmap[rb + x]:
                n += 1
    return n


@njit(cache=True)
def stacked(cells, h, supra, area, oy, ox, by, bx, bh, bw, start, bitmap, count, items, ncy, ncx, maxh, maxw):
    """The rule of the module's head for every label of cells."""
    out = np.zeros(len(cells), np.bool_)
    for k in range(len(cells)):
        q = cells[k]
        above, top, below = False, True, False
        y0, x0 = by[q] + oy[q], bx[q] + ox[q]
        for cy in range(max(0, (y0 - maxh + 1) // CELL), min(ncy - 1, (y0 + bh[q] - 1) // CELL) + 1):
            for cx in range(max(0, (x0 - maxw + 1) // CELL), min(ncx - 1, (x0 + bw[q] - 1) // CELL) + 1):
                c = cy * ncx + cx
                for t in range(count[c]):
                    j = items[c, t]
                    dz = h[j] - h[q]
                    if j == q or not (dz > DZ_MIN or (supra[j] and DZ_MIN <= abs(dz) <= DZ_MAX)):
                        continue
                    if shared_pixels(q, j, oy, ox, by, bx, bh, bw, start, bitmap) / min(area[q], area[j]) >= MIN_OVERLAP:
                        if supra[j] and DZ_MIN <= dz <= DZ_MAX:
                            above = True
                        if dz > DZ_MIN:
                            top = False
                        if supra[j] and DZ_MIN <= -dz <= DZ_MAX:
                            below = True
        out[k] = above or (top and below)
    return out


@njit(cache=True)
def is_free(k, ny, nx, occupied, first, vz, vy, vx, by, bx, bh, bw):
    """Whether label k, moved to (ny, nx), stays inside the image and touches no voxel of another nucleus."""
    Z, Y, X = occupied.shape
    if by[k] + ny < 0 or by[k] + ny + bh[k] > Y or bx[k] + nx < 0 or bx[k] + nx + bw[k] > X:
        return False
    for t in range(first[k], first[k + 1]):
        o = occupied[vz[t], vy[t] + ny, vx[t] + nx]
        if o != 0 and o != k:
            return False
    return True


@njit(cache=True)
def move(k, ny, nx, occupied, first, vz, vy, vx, oy, ox, by, bx, count, items, where, ncx):
    for t in range(first[k], first[k + 1]):
        occupied[vz[t], vy[t] + oy[k], vx[t] + ox[k]] = 0
    for t in range(first[k], first[k + 1]):
        occupied[vz[t], vy[t] + ny, vx[t] + nx] = k
    c0 = ((by[k] + oy[k]) // CELL) * ncx + (bx[k] + ox[k]) // CELL
    c1 = ((by[k] + ny) // CELL) * ncx + (bx[k] + nx) // CELL
    if c0 != c1:
        last = items[c0, count[c0] - 1]
        items[c0, where[k]] = last; where[last] = where[k]; count[c0] -= 1
        if count[c1] >= items.shape[1]:
            raise ValueError("grid cell full")
        items[c1, count[c1]] = k; where[k] = count[c1]; count[c1] += 1
    oy[k] = ny; ox[k] = nx


@njit(cache=True)
def chain(seed, n_sweeps, movable, cells, occupied, first, vz, vy, vx, h, supra, area, oy, ox, by, bx, bh, bw, start, bitmap, count, items,
          where, ncy, ncx, maxh, maxw):
    """n_sweeps sweeps from the current arrangement. Returns the stacked share as read every READ_EVERY sweeps over the last READ_SWEEPS."""
    np.random.seed(seed)
    reads = []
    for s in range(n_sweeps + 1):
        if s >= n_sweeps - READ_SWEEPS and (s - n_sweeps + READ_SWEEPS) % READ_EVERY == 0:
            reads.append(stacked(cells, h, supra, area, oy, ox, by, bx, bh, bw, start, bitmap, count, items, ncy, ncx, maxh, maxw).mean())
        if s == n_sweeps:
            break
        for k in np.random.permutation(movable):
            ny = oy[k] + np.random.randint(-STEP, STEP + 1); nx = ox[k] + np.random.randint(-STEP, STEP + 1)
            if is_free(k, ny, nx, occupied, first, vz, vy, vx, by, bx, bh, bw):
                move(k, ny, nx, occupied, first, vz, vy, vx, oy, ox, by, bx, count, items, where, ncx)
    return np.array(reads)


# ---- one field -------------------------------------------------------------------------------------------------------

def heights(mask, cells):
    """Height above the collagen (um) of every label of the mask: the cell table's, or from z for a label that is not in the table."""
    t = pd.DataFrame(regionprops_table(mask, properties=("label", "centroid"))).set_index("label")["centroid-0"]
    known = t[t.index.isin(cells.index)]
    slope, offset = np.polyfit(cells.loc[known.index].to_numpy(), known.to_numpy(), 1)
    h = (t - offset) / slope
    h[known.index] = cells.loc[known.index]
    return h


class Field:
    """The segmented nuclei of one field and their current sideways positions."""

    def __init__(self, mouse, field, day):
        _, root, name, _, visits = MICE[mouse]
        root = data(root)
        c = load_cells("matched", (name, field, visits[day]), root)
        c = c[c.passes_matched_selection.astype(bool)]
        cells = pd.Series(c.distance_above_collagen_um.astype(float).to_numpy(), index=c.label.astype(int).to_numpy())
        masks = list((root / field / visits[day]).glob("*_flat_refined_matched_nucleus_masks.tif"))
        assert len(masks) == 1, masks
        mask = tifffile.imread(masks[0]).astype(np.int32)
        self.shape, n = mask.shape, int(mask.max()) + 1
        self.h = np.full(n, -1e9)
        h = heights(mask, cells); self.h[h.index] = h
        self.cells = cells.index[cells > BASAL_UM].to_numpy(np.int64)

        # voxels of every label and its outline (all planes projected) as a bitmap
        z, y, x = np.nonzero(mask); label = mask[z, y, x]
        o = np.argsort(label, kind="stable")
        self.vz, self.vy, self.vx, self.vlabel = (a[o].astype(np.int32) for a in (z, y, x, label))
        self.first = np.searchsorted(self.vlabel, np.arange(n + 1)).astype(np.int64)
        Y, X = self.shape[1:]
        lab, pixel = np.divmod(np.unique(label.astype(np.int64) * (Y * X) + y.astype(np.int64) * X + x), Y * X)
        py, px = np.divmod(pixel, X)
        self.area = np.bincount(lab, minlength=n).astype(np.int64)
        self.present = self.area > 0
        lo, hi = np.full((2, n), Y * X), np.full((2, n), -1)
        for i, p in enumerate((py, px)):
            np.minimum.at(lo[i], lab, p); np.maximum.at(hi[i], lab, p)
        lo[:, ~self.present] = 0; hi[:, ~self.present] = -1
        self.by, self.bx, self.bh, self.bw = lo[0], lo[1], hi[0] - lo[0] + 1, hi[1] - lo[1] + 1
        self.start = np.concatenate([[0], np.cumsum(self.bh * self.bw)])
        self.bitmap = np.zeros(self.start[-1], np.bool_)
        self.bitmap[self.start[lab] + (py - self.by[lab]) * self.bw[lab] + px - self.bx[lab]] = True
        self.supra = self.present & (self.h > BASAL_UM)
        edge = (lo[0] == 0) | (lo[1] == 0) | (hi[0] == Y - 1) | (hi[1] == X - 1)
        self.movable = np.flatnonzero(self.supra & ~edge)
        self.reset()

    def reset(self):
        """Back to the observed arrangement."""
        n = len(self.h)
        self.oy, self.ox = np.zeros(n, np.int64), np.zeros(n, np.int64)
        self.occupied = np.zeros(self.shape, np.int32)
        self.occupied[self.vz, self.vy, self.vx] = self.vlabel
        self.ncy, self.ncx = (self.shape[1] + CELL - 1) // CELL, (self.shape[2] + CELL - 1) // CELL
        labels = np.flatnonzero(self.present)
        square = (self.by[labels] // CELL) * self.ncx + self.bx[labels] // CELL
        in_square = np.bincount(square, minlength=self.ncy * self.ncx)
        self.items = np.zeros((self.ncy * self.ncx, max(256, 4 * int(in_square.max()))), np.int64)
        self.count, self.where = np.zeros(self.ncy * self.ncx, np.int64), np.zeros(n, np.int64)
        for k, c in zip(labels, square):
            self.items[c, self.count[c]] = k; self.where[k] = self.count[c]; self.count[c] += 1

    def geometry(self):
        return (self.h, self.supra, self.area, self.oy, self.ox, self.by, self.bx, self.bh, self.bw, self.start, self.bitmap, self.count, self.items)

    def size(self):
        return self.ncy, self.ncx, int(self.bh.max()), int(self.bw.max())

    def share(self):
        return float(stacked(self.cells, *self.geometry(), *self.size()).mean())

    def sweep(self, seed, n_sweeps):
        reads = chain(seed, n_sweeps, self.movable, self.cells, self.occupied, self.first, self.vz, self.vy, self.vx, *self.geometry(), self.where, *self.size())
        at = self.occupied[self.vz, self.vy + self.oy[self.vlabel], self.vx + self.ox[self.vlabel]]
        assert (at == self.vlabel).all() and (self.occupied > 0).sum() == len(at), "two nuclei share a voxel"
        return reads


def seed_of(mouse, field, what, k):
    return int(np.random.default_rng([20261113, zlib.crc32(f"real|{mouse}|{field}|{what}|{k}".encode())]).integers(0, 2 ** 31 - 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("k", type=int)
    ap.add_argument("--out")
    a = ap.parse_args()
    mouse, field, day = FIELDS[a.k]
    f = Field(mouse, field, day)
    real, chains = f.share(), []
    for c in range(CHAINS):
        f.reset()
        reads = f.sweep(seed_of(mouse, field, "floor", c), SWEEPS)
        if abs(np.polyfit(np.arange(len(reads)) * READ_EVERY, reads, 1)[0] * READ_SWEEPS) > MAX_DRIFT:
            reads = f.sweep(seed_of(mouse, field, "floor_ext", c), EXTRA_SWEEPS)
        chains.append(float(reads.mean()))
    res = dict(genotype=MICE[mouse][0], mouse=mouse.replace("-", " "), field=field, n_cells=len(f.cells), real=real, floor=float(np.mean(chains)), floor_chains=chains)
    out = out_dir("nucleus_stacking", a.out) / lab_name(f"Day{day}")
    out.mkdir(exist_ok=True)
    (out / f"field_{mouse}_{field}.json").write_text(json.dumps(res, indent=1))
    print(mouse, field, f"Day {day}: {len(f.cells)} nuclei, stacked {real:.3f}, random packing {res['floor']:.3f}", flush=True)


if __name__ == "__main__":
    main()
