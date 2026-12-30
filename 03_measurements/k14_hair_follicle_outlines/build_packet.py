"""K14 control fields (step 1): candidate outlines of the hair follicles and the packet to draw on (02_annotation/hair_follicles).

For each of the 5 fields of the 4 K14MS2 mice, <out>/cohort/K14_controls/<n>_<mouse>/<field>/0h/<stem>_follicle_data.npz (mip,
mask, centroids, labels) from the flattened stack. Links to the stack and its collagen surface are beside it. Then the packet
<out>/review/hf_packet_K14_controls. The outlines were edited manually there. write_follicle_files.py reads the drawings.

    LIN_DATA_ROOT=<data root> python build_packet.py --flats <folder> --surfaces <folder> --pi3d <folder> --out <out>

  LIN_DATA_ROOT   the data root. --flats, --surfaces and --pi3d are named relative to it
  --flats         folder holding <field>/hpc_analysis/ROI1/0h/<stem>_flat_p3.tif of K14MS2 mice 1, 2 and 3
  --surfaces      folder holding <stem>_z_p3.npy of those three fields in one folder each
  --pi3d          the hpc_analysis folder of K14MS2 mouse 4 (ROI1/0h, ROI2/0h: flat_p3.tif and z_p3.npy)
  --out / LIN_OUT the output folder
  --fields        only these sample folders (default: all five)
  --no-packet     candidates only
"""
import sys, os, shutil, argparse
from pathlib import Path
import numpy as np, tifffile
_repo = Path(__file__).resolve().parents[2]                           # <repo>/03_measurements/<analysis>/this file
sys.path[:0] = [str(_repo / "02_annotation" / "hair_follicles"), str(_repo / "code")]
from lab_names import K14MS2
from candidates import follicle_candidates
from packet import build_packet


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
ap.add_argument("--flats", required=True)
ap.add_argument("--surfaces", required=True)
ap.add_argument("--pi3d", required=True)
ap.add_argument("--out", default=os.environ.get("LIN_OUT"))
ap.add_argument("--fields", nargs="*", default=None)
ap.add_argument("--no-packet", action="store_true")
a = ap.parse_args()
if not a.out:
    raise SystemExit("give --out or set LIN_OUT")
root = _data_root()
S = Path(a.out)
IMG, M, PI3D = _rel(root, a.flats), _rel(root, a.surfaces), _rel(root, a.pi3d)
FIELDS = [  # (sample folder, roi, folder of the flattened stack, folder of its collagen surface) with one stack and one surface in each
    (f"1_{K14MS2[2].id}", "ROI1", IMG / f"{K14MS2[2].field}/hpc_analysis/ROI1/0h", M / f"k14_{K14MS2[2].tag}_validife/in"),
    (f"2_{K14MS2[4].id}_ROI1", "ROI1", PI3D / "ROI1/0h", PI3D / "ROI1/0h"),
    (f"3_{K14MS2[3].id}", "ROI1", IMG / f"{K14MS2[3].field}/hpc_analysis/ROI1/0h", M / f"k14_{K14MS2[3].tag}_validife/in"),
    (f"4_{K14MS2[1].id}", "ROI1", IMG / f"{K14MS2[1].field}/hpc_analysis/ROI1/0h", M / f"k14_{K14MS2[1].tag}_validife/in"),
    (f"5_{K14MS2[4].id}_ROI2", "ROI2", PI3D / "ROI2/0h", PI3D / "ROI2/0h"),
]
if a.fields is not None:
    FIELDS = [f for f in FIELDS if f[0] in a.fields]
coh = S / "cohort/K14_controls"
if coh.exists(): shutil.rmtree(coh)
for sample, roi, images, surfaces in FIELDS:
    flat, = images.glob("*_flat_p3.tif")
    zp, = surfaces.glob("*_z_p3.npy")
    stem = flat.name.removesuffix("_flat_p3.tif")
    d = coh / sample / roi / "0h"; d.mkdir(parents=True)
    os.symlink(flat, d / f"{stem}_flat_p3.tif"); shutil.copy2(zp, d / f"{stem}_z_p3.npy")
    vol = tifffile.memmap(str(flat))
    found = follicle_candidates(vol, float(np.median(np.load(str(zp)))))
    np.savez_compressed(str(d / f"{stem}_follicle_data.npz"), **found)
    print(sample, len(found["centroids"]), "candidates", flush=True)
    del vol
if not a.no_packet:
    out = S / "review"
    pk = out / "hf_packet_K14_controls"
    if pk.exists(): shutil.rmtree(pk)
    build_packet(coh, "K14_controls", out)
    print("PACKET_DONE", flush=True)
