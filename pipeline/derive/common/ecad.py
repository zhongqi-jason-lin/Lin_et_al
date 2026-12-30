"""The E-cadherin mice of Fig 5 C-G and S5 A, B, D, E: the tables of their imaged fields and the polarization bins.

17 mice on day 3 and day 17. Six mice have three analyzed fields each (mouse 4: two). The other eleven have one (field1). A mouse's value is the mean
over its fields (Fig 5 G's slope: one fit over the nuclei of its fields), so each mouse counts once in every test.

Made by 03_measurements/ecad_tables/: per_field_visit.csv and per_field_frac_bin.csv (k10_tables.py), census.csv (census.py)."""
import numpy as np
import pandas as pd

from common.paths import ECAD, inp, lab_name

FOLDER = f"downstream/paper_inputs/{lab_name('E-cadherin tables')}"
CUT = 0.2238957                               # a nucleus with a higher polarization index is polarized (S4's crossover cutoff)
BIN = 0.05


def visits():
    """One row per field and visit: nuclei, K10-transcribing, basal and suprabasal nuclei, thickness (um)."""
    return pd.read_csv(inp(f"{FOLDER}/per_field_visit.csv"), float_precision="round_trip")


def depth_bins():
    """One row per field, visit and bin of fractional distance: nuclei and K10-transcribing nuclei."""
    return pd.read_csv(inp(f"{FOLDER}/per_field_frac_bin.csv"), float_precision="round_trip")


def census():
    """One row per interfollicular nucleus: distance from the collagen 'depth' (um), PI_3D, transcription call."""
    return pd.read_csv(inp(f"{FOLDER}/census.csv"), float_precision="round_trip")


def named(mouse):
    """The mouse's name in the data files from its name in these tables."""
    return {ECAD[n].name: ECAD[n].sheet for n in range(1, 18)}[mouse]


def change(t, value, percent=True):
    """Each mouse's change of a column from day 3 to day 17 in % of day 3 or as a difference: the mean over its fields."""
    w = t.pivot(index=["genotype", "mouse", "field"], columns="visit", values=value)
    d = (w[lab_name("Day 17")] / w[lab_name("Day 3")] - 1) * 100 if percent else w[lab_name("Day 17")] - w[lab_name("Day 3")]
    return d.groupby(level=["genotype", "mouse"]).mean()


def polarized():
    """The census with each nucleus's fractional distance 'frac' (depth / the field's thickness at that visit clipped to [0, 1]), its
    bin 'fbin' (20 right-closed bins of 0.05 that are named by their middle) and y = 1 when it is polarized."""
    key = ["mouse", "field", "visit"]
    c = census().merge(visits()[[*key, "thickness_um"]], on=key, how="left", validate="many_to_one")
    assert c.thickness_um.notna().all()
    c["frac"] = (c.depth / c.thickness_um).clip(0.0, 1.0)
    edges = np.round(np.arange(0, 1.0 + BIN, BIN), 3)
    c["fbin"] = pd.cut(c.frac, bins=edges, labels=np.round(edges[:-1] + BIN / 2, 3), include_lowest=True).astype(float)
    return c.assign(y=(c.PI_3D > CUT).astype(int))


def polarized_bins(c):
    """Per mouse, visit and bin: % polarized (the mean over its fields with nuclei there), nuclei n, and pooled_n = nuclei of the group."""
    f = c.groupby(["genotype", "mouse", "field", "visit", "fbin"]).y.agg(n="size", k="sum").reset_index()
    f["pct"] = 100 * f.k / f.n
    m = f.groupby(["genotype", "mouse", "visit", "fbin"], as_index=False).agg(pct=("pct", "mean"), n=("n", "sum"))
    m["pooled_n"] = m.groupby(["genotype", "visit", "fbin"]).n.transform("sum")
    return m.rename(columns={"fbin": "bin"})


def group_curve(q, x, gate=10):
    """A group's curve against fractional distance from its mice's bins q (columns x, pct, pooled_n): mean and SEM over the mice in
    every bin where the group has at least `gate` nuclei. On a grid without gaps, mean and SEM are each smoothed by a centered 3-bin rolling mean
    (empty bins stay empty)."""
    st = q.groupby(x).agg(mean=("pct", "mean"), std=("pct", "std"), n_animals=("pct", "count"), pooled_n=("pooled_n", "first")).reset_index()
    st["sem"] = st["std"].fillna(0) / np.sqrt(st["n_animals"])
    drawn = st[st["pooled_n"] >= gate].sort_values(x)
    f = drawn[x].to_numpy(float)
    grid = np.round(f.min() + BIN * np.arange(int(round((f.max() - f.min()) / BIN)) + 1), 3)
    g = drawn.set_index(np.round(f, 3))[["mean", "sem", "n_animals", "pooled_n"]].reindex(grid)
    empty = g["mean"].isna()
    for c in ("mean", "sem"):
        g[c] = g[c].rolling(3, center=True, min_periods=1).mean().mask(empty)
    return g.rename_axis(x).reset_index()
