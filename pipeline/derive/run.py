#!/usr/bin/env python3
"""Make a figure's tables and images from the image pipeline's outputs and compare the values with the paper's data files.

    LIN_DATA_ROOT=<the data root> python -B pipeline/derive/run.py <figure> <out_dir> [--data-s <folder with Data S1 to S10>] [--only <name> ...]

Each script pipeline/derive/<figure>/<name>.py (a name that starts with "_" is a helper) writes the files of its list OUTPUTS into
<out_dir>/<figure>/. Then <figure>/sheets.py computes the values of the figure's sheets from the tables, which go to <out_dir>/<figure>/sheets/
and, with --data-s, are compared with the Excel files. Exit 0: all scripts ran and all values agree."""
import argparse
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import paths, sheets  # noqa: E402


def values(figure, out):
    """{sheet: table} from <figure>/sheets.py"""
    spec = importlib.util.spec_from_file_location("figure_sheets", HERE / figure / "sheets.py")
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(HERE / figure))
    spec.loader.exec_module(module)
    return module.sheets(out / "tables")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("figure")
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--data-s", type=Path)
    ap.add_argument("--only", nargs="+")
    a = ap.parse_args()
    out = a.out_dir.resolve() / a.figure
    paths.data_root()                                    # fail early when the data root is not set
    failed = 0
    for script in sorted((HERE / a.figure).glob("[a-z]*.py")):
        if script.name != "sheets.py" and (not a.only or script.stem in a.only):
            print(f"{a.figure}/{script.name}", flush=True)
            failed += subprocess.run([sys.executable, "-B", str(script), str(out)], env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1")).returncode != 0
    if failed or a.only:
        return failed
    sheets.data_s.FOLDER = a.data_s
    (out / "sheets").mkdir(parents=True, exist_ok=True)
    for name, table in values(a.figure, out).items():
        table = paths.in_data_files(table)
        table.to_csv(out / "sheets" / f"{name}.csv", index=any(table.index.names))
        if a.data_s:
            ok, words = sheets.compare(name, table)
            failed += not ok
            print(f"  {'same' if ok else 'DIFFERENT'}  {name}: {words}")
    return failed


if __name__ == "__main__":
    sys.exit(main())
