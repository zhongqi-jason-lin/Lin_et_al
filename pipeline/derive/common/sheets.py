"""Compare values computed from the tables with the sheets of the paper's data files Data S1 to S10 (code/styling/data_s.py reads them).

A figure's sheets.py returns {name of a sheet: table}. The table's columns are named as in the sheet. Its index holds the columns that name a row
of the sheet. Without such an index (lists of cells) both are sorted first."""
import sys

import numpy as np
from pandas.api.types import is_bool_dtype, is_numeric_dtype

from .paths import REPO

sys.path.append(str(REPO / "code" / "styling"))
import data_s  # noqa: E402

TOLERANCE = 1e-5                         # of the largest value of a column: the sheets keep 6 digits or more


def compare(name, table):
    """(do the values agree, a few words about it)"""
    sheet, columns = data_s.sheet(name), list(table)
    keys = [k for k in table.index.names if k]
    if keys:
        table, sheet = (t.reset_index()[keys + columns].round({k: 6 for k in keys}).set_index(keys) for t in (table, sheet))
        missing = ~table.index.isin(sheet.index)
        if missing.any():
            return False, f"not in the sheet: {list(table.index[missing][:3])}"
        rows, sheet = len(sheet), sheet.loc[table.index]
    else:
        rows, order = len(sheet), sorted(columns, key=lambda c: is_numeric_dtype(table[c]))
        table, sheet = table.sort_values(order), sheet.sort_values(order)
    if len(table) != len(sheet):
        return False, f"{len(table)} rows and the sheet has {len(sheet)}"
    worst = 0.0
    for column in columns:
        ours, theirs = table[column], sheet[column]
        if is_numeric_dtype(ours) and not is_bool_dtype(ours):
            ours, theirs = ours.to_numpy(float), theirs.to_numpy(float)
            if (np.isnan(ours) != np.isnan(theirs)).any():
                return False, f"{column}: empty at different rows"
            worst = max(worst, np.nanmax(np.abs(ours - theirs)) / np.nanmax(np.abs(theirs)))
        elif (ours.astype(str).to_numpy() != theirs.astype(str).to_numpy()).any():
            return False, f"{column}: other words"
    return worst < TOLERANCE, f"{len(table)} of {rows} rows (largest difference {worst:.0e} of a column's largest value)"
