"""Settings shared by the 03_measurements scripts: where the lab's data are read and where a run writes.

No lab path is written in the code. Two settings as environment variables:
  LIN_DATA_ROOT     the data root: the lab's analysis/ directory (the same setting as pipeline/derive). Every input is
                    named relative to it, e.g. data("snapshot/WT_revisits/...") or
                    data("downstream/paper_inputs/<folder>/<file>") for an input made by an earlier step.
  LIN_MEASURE_OUT   the folder a run writes into (one sub-folder per analysis); default: ./measure_out
A script may also take its output folder as an argument; then that wins.
The names of mice and fields (K10MS2[1], lab_name("field1")): code/lab_names.py."""
import os
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2] / "code"))
from lab_names import ECAD, HRAS, K10MNG, K10MS2, K14MS2, STAINED, lab_name  # noqa: E402, F401

DATA_ENV, OUT_ENV = "LIN_DATA_ROOT", "LIN_MEASURE_OUT"


def data_root():
    v = os.environ.get(DATA_ENV)
    if not v:
        raise SystemExit(f"{DATA_ENV} is not set: point it at the data root (the lab's analysis/ directory)")
    p = Path(v)
    if not p.is_dir():
        raise SystemExit(f"{DATA_ENV}={v} is not a directory")
    return p


def data(ref):
    """The path of an input named relative to the data root."""
    ref = str(ref)
    if ref.startswith("/") or ".." in Path(ref).parts:
        raise ValueError(f"input {ref!r}: name it relative to the data root (absolute paths and .. are not allowed)")
    return data_root() / ref


def out_dir(analysis, given=None):
    """The folder a run of <analysis> writes into (created)."""
    base = Path(given) if given else Path(os.environ.get(OUT_ENV, "measure_out")) / analysis
    base.mkdir(parents=True, exist_ok=True)
    return base
