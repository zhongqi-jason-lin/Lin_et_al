"""Checksums of tables, files and numbers.

A table's checksum is taken over its values. The rows are sorted by label, the columns are in alphabetical order, and floats
enter as their exact 8 bytes. It does not depend on how the file was written."""
import hashlib
import math
import struct
from pathlib import Path

import numpy as np
import pandas as pd

from cell_stats.schema import KEY_COLUMNS


def _canon_bytes(v) -> bytes:
    """One value as bytes with a letter for its type."""
    if pd.isna(v):
        return b"N"
    if isinstance(v, (bool, np.bool_)):
        return b"b1" if bool(v) else b"b0"
    if isinstance(v, (int, np.integer)):
        return b"i" + str(int(v)).encode("utf-8")
    if isinstance(v, (float, np.floating)):
        f = float(v)
        if math.isnan(f):
            return b"N"
        if f == 0.0:
            f = 0.0
        return b"f" + struct.pack(">d", f)
    return b"s" + str(v).encode("utf-8")


def _upd(h, b: bytes) -> None:
    h.update(struct.pack(">I", len(b)))
    h.update(b)


def canonical_frame_hash(df: pd.DataFrame, columns=None) -> str:
    cols = sorted(df.columns if columns is None else columns)   # column-order invariant
    key = [c for c in KEY_COLUMNS if c in cols]
    d = df[cols].sort_values(key, kind="stable").reset_index(drop=True) if key else df[cols]
    h = hashlib.sha256()
    for col in cols:
        _upd(h, col.encode("utf-8"))
        for v in d[col].tolist():
            _upd(h, _canon_bytes(v))
    return h.hexdigest()


def label_set_hash(labels) -> str:
    ints = sorted(int(x) for x in pd.Series(labels).dropna().tolist())
    h = hashlib.sha256()
    for x in ints:
        _upd(h, str(x).encode("utf-8"))
    return h.hexdigest()


def fingerprint_file(path) -> str:
    h = hashlib.sha256()
    with open(Path(path), "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fingerprint_scalar(value) -> str:
    return hashlib.sha256(_canon_bytes(value)).hexdigest()
