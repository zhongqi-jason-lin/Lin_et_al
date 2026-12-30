"""Polarization census of the E-cadherin mice (Fig. 5 E-G, fig. S5 E): distance from the collagen, polarization index of the K10
transcripts and transcription call of every interfollicular nucleus on day 3 and day 17.

    python census.py field K [--out DIR]     one field at one visit, K = 0-55 -> <DIR>/fields/<mouse>_<field>_Day<day>.csv
    python census.py table [--out DIR]       all of them in one table        -> <DIR>/census.csv
Settings: LIN_DATA_ROOT (the data root), --out or LIN_MEASURE_OUT. The mice and fields: ../common/ecad_mice.py. The measurement:
../common/census.py."""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.ecad_mice import FIELDS, MICE  # noqa: E402
from common.settings import data, lab_name, out_dir  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["field", "table"])
    ap.add_argument("k", type=int, nargs="?")
    ap.add_argument("--out")
    a = ap.parse_args()
    out = out_dir("ecad_tables", a.out)
    files = [out / "fields" / f"{mouse}_{field}_Day{day}.csv" for mouse, field, day in FIELDS]
    if a.step == "field":
        from common.census import census_field
        mouse, field, day = FIELDS[a.k]
        genotype, folder, name, _, visits = MICE[mouse]
        t = census_field(data(folder), name, field, visits[day])
        key = dict(genotype=genotype, mouse=mouse.replace("-", " "), field=field, visit=lab_name(f"Day {day}"))
        files[a.k].parent.mkdir(exist_ok=True)
        t.assign(**key)[[*key, *t.columns]].to_csv(files[a.k], index=False)
        print(mouse, field, f"Day {day}:", len(t), "nuclei", flush=True)
    else:
        t = pd.concat([pd.read_csv(f, float_precision="round_trip") for f in files], ignore_index=True)
        t.to_csv(out / "census.csv", index=False)
        print(len(files), "fields x visits,", len(t), "nuclei")


if __name__ == "__main__":
    main()
