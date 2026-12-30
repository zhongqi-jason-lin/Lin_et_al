"""The curves against the distance from the collagen as a fraction of the thickness (Fig. 3F, fig. S3E)."""
import numpy as np
import pandas as pd


def fraction_curve(table, min_nuclei=10):
    """Mean and SEM of the mice's % of transcribing nuclei per bin of fractional distance. Both are smoothed over 3 bins. table: columns frac_depth,
    pct, cell_count. Bins with fewer than min_nuclei nuclei are left out"""
    bins = table.groupby("frac_depth")
    curve = pd.DataFrame(dict(mean=bins["pct"].mean(), sem=bins["pct"].std().fillna(0) / np.sqrt(bins["pct"].count())))
    return curve[bins["cell_count"].sum() >= min_nuclei].rolling(3, center=True, min_periods=1).mean()
