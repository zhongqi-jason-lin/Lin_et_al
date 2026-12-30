"""The sheets of the paper's data files Data S1 to S10 (Excel) as tables.

FOLDER is where the reader keeps the ten files. Each one is found by its number, so any name with "Data S1", "data_s1" and so on will do. A sheet has
its description in the first row and the names of its columns in the third."""
import re
import sys
from functools import lru_cache
from pathlib import Path

import pandas as pd

FOLDER = None
NUMBER = {**{f"Fig. {k}": k for k in range(1, 6)}, **{f"fig. S{k}": k + 5 for k in range(1, 6)}}          # a figure's file


@lru_cache
def book(folder, number):
    named = re.compile(rf"(?!~).*data[ _-]*s{number}(?!\d).*\.xlsx", re.IGNORECASE)
    files = [p for p in Path(folder).iterdir() if named.fullmatch(p.name)]
    if len(files) != 1:
        sys.exit(f"{folder} holds {len(files)} files named Data S{number} (.xlsx) and one is needed")
    return pd.ExcelFile(files[0])


def sheet(name):
    """The table of a sheet, for example "Fig. 1C" or "fig. S2D cells\""""
    return book(FOLDER, NUMBER[re.match(r"[Ff]ig\. S?\d", name)[0]]).parse(name, header=2)


def p_values(panel):
    """The rows of a panel in the sheet of the P values, for example "fig. S5E\""""
    table = book(FOLDER, NUMBER[re.match(r"[Ff]ig\. S?\d", panel)[0]]).parse("P values", header=2)
    return table[table["Figure panel"] == panel]
