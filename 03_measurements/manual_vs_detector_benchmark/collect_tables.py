"""The input tables of fig. S1: 16 image stacks scored manually (every nucleus marked transcribing, Type 2, or not, Type 5. Type 8 = a
corner marker) and by the detector at 420 settings (minimum number of bright neighbors 4-44 in steps of 2, null quantile
0.900-0.995 in steps of 0.005).

    python collect_tables.py --detector <folder of the detector runs> --manual <folder of the native manual scoring> --out <out>

<detector>/nn<neighbors>_q<quantile>/<stack folder>/ holds <stem>_active_sites.csv, <stem>_roi_stats.csv, <stem>_roi_stats_filtered.csv
and, for the down-sampled stacks, the manual scoring '*Results_rescaled_xy0.10to0.27.csv'. <manual>/<stack folder>/ holds
'*Results.csv' with the manual scoring of the native stacks. The script checks that the nuclei are the same at every setting.

In STACKS, CTR, D0, D0.5 and so on are names of the folders (16 stacks in all).

Writes under <out>:
  B-E/stacks.csv                             one row per stack
  B-E/manual/<stack>.csv                     X, Y, Z-pos, Type of every manually scored row
  B-E/segmentation/<stack>_roi_stats.csv     label, volume, center, touch_border of every segmented nucleus, and benchmark_kept:
                                             volume 100-500 um3 and not touching the border of the stack
  D-E/sweep_calls.csv.gz                     stack, min_neighbors, null_q, label of every nucleus the detector called"""
import argparse
import gzip
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[2] / "code"))
from lab_names import K10MS2  # noqa: E402

STACKS = [("native", mouse, visit, f"{mouse}/{field}/{visit}")
          for mouse, field, visits in ((K10MS2[14].tag, "CTR", ("0h", "12h", "24h")), (K10MS2[15].tag, "CTR", ("0h", "12h")),
                                       (K10MS2[16].tag, "CTR ROI", ("0h", "12h", "24h"))) for visit in visits]
STACKS += [("downsampled", mouse, visit, f"autodetect/{mouse}/{visit}") for mouse in (K10MS2[17].tag, K10MS2[18].tag) for visit in ("D0", "D0.5", "D1", "D7")]
SCALE = {"native": "0.27 um native", "downsampled": "0.1 um down-sampled"}
SETTING = re.compile(r"^nn(\d+)_q(0\.\d+)$")


def same_in_all(files):
    """The first of several files after checking that all hold the same bytes"""
    files = [f for f in sorted(files) if f.stat().st_size]
    if len({f.read_bytes() for f in files}) != 1:
        raise ValueError(f"expected one content, found {files}")
    return files[0]


def hand_scoring(path):
    d = pd.read_csv(path, float_precision="round_trip")
    d["Type"] = d["Type"].astype(int)
    if not set(d["Type"]) <= {2, 5, 8} or (d["Z-pos"] < 1).any():
        raise ValueError(f"{path}: unexpected Type or Z-pos")
    return d[["X", "Y", "Z-pos", "Type"]]


def segmentation(path):
    d = pd.read_csv(path, float_precision="round_trip")
    d = d[["label", "volume_um3", "centroid-0", "centroid-1", "centroid-2", "touch_border"]]
    kept = set(pd.read_csv(path.with_name(path.name.replace("_roi_stats.csv", "_roi_stats_filtered.csv")))["label"])
    d = d.assign(touch_border=d["touch_border"].astype(bool), benchmark_kept=d["label"].isin(kept))
    if not (d["benchmark_kept"] == (d["volume_um3"].between(100, 500) & ~d["touch_border"])).all():
        raise ValueError(f"{path}: the kept nuclei are not those of 100-500 um3 off the border")
    return d


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("detector", "manual", "out"):
        ap.add_argument(f"--{name}", type=Path, required=True)
    a = ap.parse_args()
    settings = [d for d in a.detector.iterdir() if SETTING.match(d.name)]
    tables = a.out / "B-E"
    for d in (tables / "manual", tables / "segmentation", a.out / "D-E"):
        d.mkdir(parents=True, exist_ok=True)
    rows, calls = [], []
    for series, mouse, visit, folder in STACKS:
        stack = f"{series}-{mouse}-{visit}"
        nuclei = same_in_all(f for s in settings for f in (s / folder).glob("*_roi_stats.csv"))
        stem = nuclei.name[:-len("_roi_stats.csv")]
        scored = same_in_all((a.manual / folder).glob("*Results.csv") if series == "native" else
                             (f for s in settings for f in (s / folder).glob("*Results_rescaled_xy0.10to0.27.csv")))
        hand, seg = hand_scoring(scored), segmentation(nuclei)
        hand.to_csv(tables / "manual" / f"{stack}.csv", index=False)
        seg.to_csv(tables / "segmentation" / f"{stack}_roi_stats.csv", index=False)
        rows.append(dict(stack=stack, scale=SCALE[series], series=series, mouse=mouse, timepoint=visit, detector_stem=stem,
                         manual_rows=len(hand), segmented=len(seg), benchmark_kept=int(seg["benchmark_kept"].sum())))
        for s in settings:
            neighbors, q = SETTING.match(s.name).groups()
            calls.append(pd.read_csv(s / folder / f"{stem}_active_sites.csv", usecols=["label"]).astype(int).assign(
                stack=stack, min_neighbors=int(neighbors), null_q=round(float(q), 3)))
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(tables / "stacks.csv", index=False)
    calls = pd.concat(calls).sort_values(["min_neighbors", "null_q", "stack", "label"])[["stack", "min_neighbors", "null_q", "label"]]
    with gzip.GzipFile(a.out / "D-E/sweep_calls.csv.gz", "wb", mtime=0) as f:                 # without a time stamp the same table gives the same bytes
        f.write(calls.to_csv(index=False).encode())
    print(len(settings), "settings,", len(calls), "calls")


if __name__ == "__main__":
    main()
