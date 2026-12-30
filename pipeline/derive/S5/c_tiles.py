"""Fig. S5C: the segmented nuclei from above in a window of 100 x 100 um on day 3 and day 17 in one mouse per genotype (E-cadherin mice 1,
control, 11, Ecad-het, and 17, Ecad-homo).

top = the label of the highest nucleus in each pixel, labels = the labels in the window, column = the EDU column of each (-1 = none) by
the rule in common/edu.py. The windows were picked manually on day 3. On day 17 the window shows the same tissue: it is moved
by the median shift of the EDU tops within 20 um of it."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import edu as E  # noqa: E402
from common.paths import ECAD, out  # noqa: E402

OUTPUTS = ["images/C/tiles.npz"]
SHOWN = [("CTR", ECAD[1].dash, "bundle", "CTR", ECAD[1].folder, (80.0, 35.0)),
         ("het", ECAD[11].dash, "bundle", "Ecad_het", ECAD[11].folder, (115.0, 110.0)),
         ("homo", ECAD[17].dash, "loader", "Ecad_cKO", ECAD[17].folder, (110.0, 60.0))]


def main(out_dir):
    tiles = {}
    for geno, an, src, gf, samp, (ox, oy) in SHOWN:
        F = {tp: E.load(geno, an, src, gf, samp, tp) for tp in E.TPS}
        tops = {tp: E.edu_tops(F[tp][0], F[tp][1]) for tp in E.TPS}
        c0, c2 = F["0h"][0][tops["0h"]], F["2weeks"][0][tops["2weeks"]]
        c2w = E.warp(E.rigid(c2, c0), c0)
        near = np.hypot(c2w[:, 0] - (ox + E.WIN / 2), c2w[:, 1] - (oy + E.WIN / 2)) <= E.WIN / 2 + 20
        sh = np.median(c2[near] - c2w[near], axis=0)
        for tp, o in (("0h", (ox, oy)), ("2weeks", (ox + sh[0], oy + sh[1]))):
            xy, d, lab = F[tp]
            col = E.grow_columns(xy, d, tops[tp], np.full(len(xy), 4.5))
            top = E.crop(E.field_top(E.mask_of(geno, an, src, gf, samp, tp), d, lab), o)
            u = np.unique(top[top > 0]); lab2col = {int(a): int(b) for a, b in zip(lab, col)}
            k = f"{geno}|{an}|{tp}"
            tiles[k + "|top"] = top; tiles[k + "|labels"] = u.astype(np.int32)
            tiles[k + "|column"] = np.array([lab2col.get(int(lb), -1) for lb in u], np.int32)
    np.savez_compressed(out(out_dir, OUTPUTS[0]), **tiles)


if __name__ == "__main__":
    main(sys.argv[1])
