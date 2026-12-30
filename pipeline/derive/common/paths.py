"""Where the scripts read and write.

Every input is named relative to one of two roots (lab paths are not used):
  "<path>"           the data root: the directory LIN_DATA_ROOT points to (the pipeline's outputs)
  "repo:<path>"      this repository (e.g. "repo:figures/Fig5/images/B/Fig5B_homo_day3.png" for an image of another panel)
  "font:<file>"      a font file in the directory LIN_FONT_DIR points to (Arial is licensed and not in this repository: README,
                     Redraw a figure),
                     e.g. "font:Arial.ttf"
inp() turns such a reference into a path. A * in it stands for the rest of the name of the one file or folder it matches.
The names of mice and fields (K10MS2[1], lab_name("field1")): code/lab_names.py."""
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.append(str(REPO / "code"))
from lab_names import ECAD, HRAS, K10MNG, K10MS2, K14MS2, STAINED, in_data_files, lab_name  # noqa: E402, F401

DATA_ENV = "LIN_DATA_ROOT"
FONT_ENV = "LIN_FONT_DIR"


def data_root():
    v = os.environ.get(DATA_ENV)
    if not v:
        raise SystemExit(f"{DATA_ENV} is not set: point it at the data root")
    p = Path(v)
    if not p.is_dir():
        raise SystemExit(f"{DATA_ENV}={v} is not a directory")
    return p


# Arial's files as conda-forge's mscorefonts names them
FONT_ALIASES = {"Arial.ttf": "arial.ttf", "Arial Bold.ttf": "arialbd.ttf", "Arial Italic.ttf": "ariali.ttf",
                "Arial Bold Italic.ttf": "arialbi.ttf"}


def resolve(ref):
    """The path a reference names."""
    ref = str(ref)
    if ref.startswith("repo:"):
        return REPO / ref[len("repo:"):]
    if ref.startswith("font:"):
        name = ref[len("font:"):]
        if "/" in name or not name:
            raise ValueError(f"input {ref!r}: a font is named by its file name in {FONT_ENV}")
        d = os.environ.get(FONT_ENV)
        if not d:
            raise SystemExit(f"{FONT_ENV} is not set: point it at the directory holding the figures' fonts")
        p = Path(d) / name
        alias = FONT_ALIASES.get(name)
        if not p.is_file() and alias and (Path(d) / alias).is_file():
            return Path(d) / alias
        return p
    if ref.startswith("/") or ".." in Path(ref).parts:
        raise ValueError(f"input {ref!r}: name it relative to the data root (or repo:<path>). Absolute paths and .. are not allowed")
    return data_root() / ref


def inp(ref):
    """The path of an input, which must exist (all files of a pattern: inputs())."""
    if "*" in str(ref):
        hits = inputs(ref)
        if len(hits) > 1:
            raise ValueError(f"input {ref}: {len(hits)} files match and one is needed")
        return hits[0]
    p = resolve(ref)
    if not p.exists():
        raise FileNotFoundError(f"input {ref} -> {p} does not exist")
    return p


def inputs(pattern):
    """All inputs matching a glob under the data root in sorted order (e.g. inputs("downstream/x/data/*/census.csv"))."""
    hits = sorted(data_root().glob(pattern))
    if not hits:
        raise FileNotFoundError(f"no input matches {pattern}")
    return hits


def out(out_dir, rel):
    """Where a script writes the file rel (e.g. "tables/B/cells_pi.csv"): <out_dir>/<rel>. Its folders are made."""
    p = Path(out_dir) / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    return p
