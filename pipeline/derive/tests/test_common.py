"""Tests of pipeline/derive/common.  python -B -m pytest -q -p no:cacheprovider pipeline/derive/tests"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import curves, paths, sheets  # noqa: E402


def test_inputs_lie_under_the_data_root(tmp_path, monkeypatch):
    (tmp_path / "d").mkdir()
    (tmp_path / "d" / "x.csv").write_text("a\n1\n")
    monkeypatch.setenv(paths.DATA_ENV, str(tmp_path))
    assert paths.inp("d/x.csv") == tmp_path / "d" / "x.csv"
    assert paths.inputs("d/*.csv") == paths.inputs("*/x.csv") == [paths.inp("d/*.csv")] == [tmp_path / "d" / "x.csv"]
    (tmp_path / "d" / "y.csv").write_text("a\n1\n")
    with pytest.raises(ValueError):                                  # two files for one
        paths.inp("d/*.csv")
    assert paths.resolve("repo:README.md") == paths.REPO / "README.md"
    for bad in ("/abs/path", "../outside"):
        with pytest.raises(ValueError):
            paths.resolve(bad)
    for missing in (lambda: paths.inp("d/missing.csv"), lambda: paths.inputs("d/*.tsv")):
        with pytest.raises(FileNotFoundError):
            missing()
    monkeypatch.delenv(paths.DATA_ENV)
    with pytest.raises(SystemExit):
        paths.data_root()


def test_fonts_by_either_name(tmp_path, monkeypatch):
    (tmp_path / "arial.ttf").write_bytes(b"x")
    monkeypatch.setenv(paths.FONT_ENV, str(tmp_path))
    assert paths.resolve("font:Arial.ttf") == tmp_path / "arial.ttf"
    with pytest.raises(ValueError):
        paths.resolve("font:../x.ttf")


@pytest.fixture
def workbook(tmp_path, monkeypatch):
    """A data file like the paper's: a description, an empty row, the names of the columns, the values"""
    with pd.ExcelWriter(tmp_path / "Data_S3_Fig3.xlsx") as book:
        for name, t in {"Fig. 3B": pd.DataFrame({"Mouse": ["a", "b"], "Visit": ["Day 3", "Day 3"], "Change (%)": [1.23457, np.nan]}),
                        "Fig. 3C": pd.DataFrame({"Group": ["y", "x", "x"], "PI": [0.3, 0.2, 0.1]})}.items():
            t.to_excel(book, sheet_name=name, index=False, startrow=2)
            book.sheets[name]["A1"] = "what the sheet holds"
    monkeypatch.setattr(sheets.data_s, "FOLDER", tmp_path)


def test_compare_with_a_sheet(workbook):
    t = pd.DataFrame({"Mouse": ["b", "a"], "Visit": "Day 3", "Change (%)": [np.nan, 1.2345678]}).set_index(["Mouse", "Visit"])
    assert sheets.compare("Fig. 3B", t)[0]
    assert not sheets.compare("Fig. 3B", t + 0.01)[0]
    assert not sheets.compare("Fig. 3B", t.fillna(0))[0]
    assert not sheets.compare("Fig. 3B", t.rename({"b": "c"}))[0]
    assert sheets.compare("Fig. 3C", pd.DataFrame({"Group": ["x", "x", "y"], "PI": [0.1, 0.2, 0.3]}))[0]          # a list of cells in any order
    assert not sheets.compare("Fig. 3C", pd.DataFrame({"Group": ["x", "y", "y"], "PI": [0.1, 0.2, 0.3]}))[0]


def test_fraction_curve():
    t = pd.DataFrame(dict(frac_depth=[0.1, 0.1, 0.2, 0.2, 0.3], pct=[10, 30, 50, 50, 90], cell_count=[5, 5, 9, 9, 9]))
    curve = curves.fraction_curve(t)
    assert list(curve.index) == [0.1, 0.2] and list(curve["mean"]) == [35, 35] and list(curve["sem"]) == [5, 5]          # 0.3 has 9 nuclei: left out
