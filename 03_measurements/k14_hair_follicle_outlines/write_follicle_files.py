"""K14 control fields (step 2): the hair follicles drawn manually (the packet's results/) as follicle files,
<out>/follicle_files/<mouse>/<field>/0h/<stem>_follicle_data.npz, and <out>/follicle_files/REPORT.json (number and area).
Fig. 4 B, 4 C and S4 D leave out the cells inside these outlines and within 10 um of them.

    LIN_DATA_ROOT=<data root> python write_follicle_files.py --drawings <folder> --detector <folder> --out <out>

  LIN_DATA_ROOT   the data root. --drawings and --detector are named relative to it
  --drawings      the folder of the drawings (<n>_<sample>__<field>__0h.npz: key, labels)
  --detector      the folder of the candidates written by build_packet.py (their mip is kept)
  --out / LIN_OUT the output folder
"""
import os, sys, json, glob, argparse
from pathlib import Path
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[2] / d) for d in ("02_annotation/hair_follicles", "code")]
from lab_names import K14MS2
from merge import save_follicle_npz


def _data_root():
    v = os.environ.get("LIN_DATA_ROOT")
    if not v:
        raise SystemExit("LIN_DATA_ROOT is not set: point it at the data root (the lab's analysis/ directory)")
    if not Path(v).is_dir():
        raise SystemExit(f"LIN_DATA_ROOT={v} is not a directory")
    return Path(v)


def _rel(root, ref):
    if ref.startswith("/") or ".." in Path(ref).parts:
        raise SystemExit(f"{ref!r}: name it relative to LIN_DATA_ROOT")
    return root / ref


ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument("--drawings", required=True, help="directory of the saved outlines relative to LIN_DATA_ROOT")
ap.add_argument("--detector", required=True, help="folder of the candidates (cohort/K14_controls) relative to LIN_DATA_ROOT")
ap.add_argument("--out", default=os.environ.get("LIN_OUT"), help="output directory (default: $LIN_OUT)")
a = ap.parse_args()
if not a.out:
    raise SystemExit("give --out or set LIN_OUT")
root = _data_root()
DRAW, DET, OUT = _rel(root, a.drawings), _rel(root, a.detector), Path(a.out)

ROOT = {f"1_{K14MS2[2].id}": K14MS2[2].field, f"2_{K14MS2[4].id}_ROI1": K14MS2[4].id, f"3_{K14MS2[3].id}": K14MS2[3].field,
        f"4_{K14MS2[1].id}": K14MS2[1].field, f"5_{K14MS2[4].id}_ROI2": K14MS2[4].id}
rep = {}
for f in sorted(DRAW.glob("*.npz")):
    u = np.load(f); key = str(u["key"]); sample, roi, tp = key.split("/")
    det = glob.glob(str(DET / sample / roi / tp / "*_follicle_data.npz"))[0]
    d = np.load(det); stem = Path(det).name.replace("_follicle_data.npz", "")
    assert u["labels"].shape == d["mip"].shape
    out = OUT / "follicle_files" / ROOT[sample] / roi / tp; out.mkdir(parents=True, exist_ok=True)
    n = save_follicle_npz(out / f"{stem}_follicle_data.npz", d["mip"], u["labels"])
    r = np.load(out / f"{stem}_follicle_data.npz")
    rep[key] = dict(file=str((out / f"{stem}_follicle_data.npz").relative_to(OUT)), n_follicles=n,
                    manual=bool(r["manual"]),
                    area_um2=[round(float((r["labels"] == i).sum()) * 0.27 ** 2, 1) for i in range(1, n + 1)])
    print(key, rep[key], flush=True)
json.dump(rep, open(OUT / "follicle_files/REPORT.json", "w"), indent=1)
