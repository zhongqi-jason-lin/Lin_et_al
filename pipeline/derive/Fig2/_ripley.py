"""Ripley's L of the basal stem cells in the four time-lapse movies (Fig. 2A and Methods, "Time-lapse bursting analysis").

L(r) - r says how many cells lie within a distance r of a cell compared with cells placed at random. Every curve here is dL(r):
the L of a class minus the L of the inactive cells of the same field. A pair is counted only from cells at least r_max away
from the edge of the field, so no edge correction is needed. The largest radius r_max is 30 um.

Two questions with a permutation null each (49,999 permutations per field):
  active_test    Are the ever-active cells placed at random among all basal stem cells? Which cells are active is redrawn
                 among all of them. One curve (the mean of the four fields) is tested over all radii at once.
  mouse_level    Among the ever-active cells, are cells of the same class (homotypic) or of two classes (heterotypic) closer or
                 further apart than chance? The classes are shuffled among the ever-active cells and the inactive cells stay.
                 One P per mouse is combined over the four mice (the mouse is the unit) with Holm's correction over the three curves of a plot.
"""
from math import erfc, sqrt
from statistics import NormalDist

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import rankdata

from common import timelapse as T

NSIMS = 49999
ALPHA = 0.05
RMAX_CAP_UM, N_RADII = 30.0, 50
MIN_WINDOW_UM = 80                       # at r_max, a window of this side must be left inside every field
MIN_FOCAL = 3                            # fewest cells a curve is counted from
SEED, SEED_PER_FIELD = 42, 1009
FAMILIES = {"homotypic": (("high", "high"), ("low", "low"), ("mid", "mid")),          # the curves of the two plots
            "heterotypic": (("low", "high"), ("low", "mid"), ("mid", "high"))}


def curve_name(a, b):
    return a if a == b else f"{a}_x_{b}"


# ---- one field -------------------------------------------------------------------------------------------------------

def L_minus_r(K, r):
    return np.sqrt(np.clip(K, 0, None) / np.pi) - r


class Field:
    """The basal stem cells of one movie: class, distance bin of every pair, and which cells are r_max away from the edge."""

    def __init__(self, cells, r_max):
        xy, self.label = cells[["cx_um", "cy_um"]].to_numpy(), cells["label"].to_numpy()
        x0, x1, y0, y1 = bounds(xy)
        self.r = np.linspace(0, r_max, N_RADII + 1)[1:]
        self.area = (x1 - x0) * (y1 - y0)
        self.focal = ((xy[:, 0] >= x0 + r_max) & (xy[:, 0] <= x1 - r_max) & (xy[:, 1] >= y0 + r_max) & (xy[:, 1] <= y1 - r_max))
        d = cdist(xy, xy)
        assert (d > 0).sum() == len(xy) * (len(xy) - 1), "two cells at one position"
        self.bin = np.searchsorted(self.r, d)          # index of the first radius that includes the pair
        np.fill_diagonal(self.bin, N_RADII)            # a cell is not its own neighbor

    def pairs(self, anchors, others):
        """Number of (anchor, other) pairs within each radius."""
        b = self.bin[np.ix_(np.flatnonzero(anchors), np.flatnonzero(others))]
        return np.cumsum(np.bincount(b.ravel(), minlength=N_RADII + 1)[:N_RADII]).astype(float)

    def K_same(self, member):
        """K of one set of cells (NaN when fewer than MIN_FOCAL of them lie inside the edge)."""
        f, n = member & self.focal, int(member.sum())
        nf = int(f.sum())
        if nf < MIN_FOCAL:
            return np.full(N_RADII, np.nan)
        return (self.area / (nf * (n - 1))) * self.pairs(f, member)

    def pair_ratio(self, label, a, b):
        """(pairs within each radius, their number per area under randomness) of class a with class b. Two classes are counted
        from both sides. None when neither class has MIN_FOCAL cells inside the edge."""
        A, B = label == a, label == b
        fA, fB = A & self.focal, B & self.focal
        if a == b:
            if fA.sum() < MIN_FOCAL:
                return None
            return self.pairs(fA, A), int(fA.sum()) * (int(A.sum()) - 1) / self.area
        if fA.sum() < MIN_FOCAL and fB.sum() < MIN_FOCAL:
            return None
        return (self.pairs(fA, B) + self.pairs(fB, A),
                (float(int(fA.sum()) * int(B.sum())) + int(fB.sum()) * int(A.sum())) / self.area)

    def dL(self, label, a, b):
        """dL(r) of class a with class b for one labeling (NaN when it cannot be counted)."""
        got = self.pair_ratio(label, a, b)
        return np.full(N_RADII, np.nan) if got is None else L_minus_r(got[0] / got[1], self.r) - self.L_inactive

    @property
    def L_inactive(self):
        if not hasattr(self, "_L_inactive"):
            num, den = self.pair_ratio(self.label, "inactive", "inactive")
            self._L_inactive = L_minus_r(num / den, self.r)
        return self._L_inactive


def bounds(xy):
    return xy[:, 0].min(), xy[:, 0].max(), xy[:, 1].min(), xy[:, 1].max()


def load_fields(basal):
    """({movie: Field}, r_max). r_max is 30 um, or less if a field could not hold the smallest window."""
    cells = {s: T.basal_positions(s, basal) for s in T.MOVIES}
    r_max = RMAX_CAP_UM
    for d in cells.values():
        x0, x1, y0, y1 = bounds(d[["cx_um", "cy_um"]].to_numpy())
        r_max = min(r_max, (x1 - x0 - MIN_WINDOW_UM) / 2, (y1 - y0 - MIN_WINDOW_UM) / 2)
    return {s: Field(d, r_max) for s, d in cells.items()}, float(r_max)


def permutations(field, index, nsims):
    """The permutations of one field: (dL of the ever-active cells per permutation, {(a, b): dL per permutation}).
    Both nulls draw from one random stream. The ever-active null draws first."""
    rng = np.random.default_rng(SEED + SEED_PER_FIELD * index)
    active = field.label != "inactive"
    n, n_active = len(active), int(active.sum())
    act = np.empty((nsims, N_RADII))
    for k in range(nsims):
        m = np.zeros(n, dtype=bool)
        m[rng.choice(n, size=n_active, replace=False)] = True
        act[k] = L_minus_r(field.K_same(m), field.r) - L_minus_r(field.K_same(~m), field.r)
    curves = {pair: np.empty((nsims, N_RADII)) for family in FAMILIES.values() for pair in family}
    classes = field.label[active]
    label = field.label.copy()
    for k in range(nsims):
        label[active] = rng.permutation(classes)
        for (a, b), out in curves.items():
            out[k] = field.dL(label, a, b)
    return act, curves


# ---- a test over all radii at once -----------------------------------------------------------------------------------

def global_envelope(obs, sims):
    """(P, lower, upper) of the two-sided global envelope test by extreme rank length (Myllymaki et al. 2017): every curve is
    ranked at each radius by how extreme it is, the curves are ordered by their sorted ranks, and the envelope spans the curves
    outside the most extreme 5%. Curves that tie count as equally extreme."""
    curves = np.vstack([obs[None, :], sims])
    m = len(curves)
    ranks = np.column_stack([np.minimum(rankdata(c), rankdata(-c)) for c in curves.T])
    ranks.sort(axis=1)
    order = np.lexsort(ranks.T[::-1])                  # most extreme first
    s = ranks[order]
    group = np.concatenate([[0], np.cumsum(np.any(s[1:] != s[:-1], axis=1))])
    last = np.zeros(group[-1] + 1)
    np.maximum.at(last, group, np.arange(1, m + 1))
    extremeness = np.empty(m)
    extremeness[order] = last[group]
    extremeness /= m
    kept = curves[extremeness > ALPHA]
    return float(extremeness[0]), kept.min(axis=0), kept.max(axis=0)


def informative(obs, sims):
    """Radii at which the curves differ at all."""
    return np.nanstd(np.vstack([sims, obs[None, :]]), axis=0) > 1e-9


def active_test(fields, active_sims):
    """The ever-active test: rows of the observed curve (type active) and of its null (type active_null, with the global envelope
    and P). The four fields are averaged, and a permutation counts when it is defined in all of them."""
    obs = np.stack([L_minus_r(f.K_same(f.label != "inactive"), f.r) - L_minus_r(f.K_same(f.label == "inactive"), f.r)
                    for f in fields.values()])
    mean, sem = np.nanmean(obs, axis=0), np.nanstd(obs, axis=0, ddof=1) / np.sqrt(len(obs))
    sims = np.stack(active_sims)
    sims = np.mean(sims[:, np.all(np.isfinite(sims), axis=(0, 2)), :], axis=0)
    ok = informative(mean, sims)
    lo, hi = np.full(N_RADII, np.nan), np.full(N_RADII, np.nan)
    p, lo[ok], hi[ok] = global_envelope(mean[ok], sims[:, ok])
    r = next(iter(fields.values())).r
    rows = []
    for i in range(N_RADII):
        rows.append({"type": "active", "group": "active", "r": float(r[i]), "mean": float(mean[i]), "sem": float(sem[i])})
        rows.append({"type": "active_null", "group": "active", "r": float(r[i]), "mean": float(np.percentile(sims[:, i], 50)),
                     "sem": 0.0, "lo_2.5": float(np.percentile(sims[:, i], 2.5)), "hi_97.5": float(np.percentile(sims[:, i], 97.5)),
                     "global_lo": lo[i], "global_hi": hi[i], "global_p": p, "global_nsims": len(sims)})
    return pd.DataFrame(rows)


# ---- the test with the mouse as the unit -----------------------------------------------------------------------------

def area_test(obs, null, dr):
    """One mouse and one curve. The statistic is the area between the observed dL and the mean of the null summed over all radii. P is
    one-sided (greater) with half of the ties counted (mid-P), and z = the normal quantile of 1 - P."""
    mu = null.mean(axis=0)
    area = float(((obs - mu) * dr).sum())
    null_area = ((null - mu) * dr).sum(axis=1)
    tol = 1e-9 * max(1.0, abs(area))
    greater, less = int((null_area > area + tol).sum()), int((null_area < area - tol).sum())
    n = len(null)
    p = (greater + 0.5 * (n - greater - less + 1)) / (n + 1)
    return {"area_um2": area, "p_greater_mid": float(p), "z": -NormalDist().inv_cdf(float(p)), "sign": int(np.sign(area)),
            "nsims_retained": n}


def stouffer(z):
    """(Z, two-sided P) of the mice's z with equal weight per mouse."""
    Z = float(np.sum(z) / np.sqrt(len(z)))
    return Z, erfc(abs(Z) / sqrt(2.0))


def holm(p):
    """{curve: P} -> {curve: Holm-adjusted P}."""
    out, running = {}, 0.0
    for rank, (k, v) in enumerate(sorted(p.items(), key=lambda kv: kv[1])):
        running = max(running, min(1.0, v * (len(p) - rank)))
        out[k] = running
    return out


def combined_rows(per_mouse, mice):
    """The mice combined once with all of them and once without each mouse. per_mouse = {(mouse, curve): area_test}."""
    rows = []
    for subset, used in [(f"ALL{len(mice)}", mice)] + [(f"-{m}", [x for x in mice if x != m]) for m in mice]:
        for family, pairs in FAMILIES.items():
            res = {}
            for g in (curve_name(*p) for p in pairs):
                Z, P = stouffer([per_mouse[(m, g)]["z"] for m in used])
                res[g] = {"stouffer_z": Z, "p": P,
                          "n_same_sign": sum(per_mouse[(m, g)]["sign"] == int(np.sign(Z)) for m in used)}
            adj = holm({g: v["p"] for g, v in res.items()})
            rows += [{"subset": subset, "n_fields": len(used), "fields": "+".join(used), "family": family, "curve": g, **v,
                      "holm3": float(adj[g])} for g, v in res.items()]
    return rows


def dagger_rows(combined, n_mice):
    """The mark on a curve of Fig. 2A (column dagger): every mouse deviates in the same direction, the Holm-adjusted P is below
    0.05, and without any one mouse P stays below 0.05 in the same direction."""
    out = []
    c = pd.DataFrame(combined)
    for (family, curve), g in c.groupby(["family", "curve"], sort=False):
        a, drop = g[g.subset.str.startswith("ALL")].iloc[0], g[g.subset.str.startswith("-")]
        same = bool((np.sign(drop.stouffer_z) == np.sign(a.stouffer_z)).all())
        below = same and bool((drop.p < ALPHA).all())
        out.append({"family": family, "curve": curve, "fields": a.fields, "stouffer_z": float(a.stouffer_z), "p": float(a.p),
                    "holm3": float(a.holm3), "n_same_sign": int(a.n_same_sign), "n_fields": int(a.n_fields),
                    "loo_p_max": float(drop.p.max()), "loo_same_sign": same, "loo_all_lt_0_05": below,
                    "dagger": bool(a.n_same_sign == n_mice and a.holm3 < ALPHA and below)})
    return out


def equal_weight_rows(fields, sims):
    """The curves Fig. 2A draws: the mean dL of the four mice and the mean of their nulls with the global envelope of the three
    curves of a plot taken together."""
    rows, r = [], next(iter(fields.values())).r
    for family, pairs in FAMILIES.items():
        obs = {p: np.mean([f.dL(f.label, *p) for f in fields.values()], axis=0) for p in pairs}
        null = {p: np.stack([sims[m][p] for m in fields]) for p in pairs}
        valid = np.all([np.all(np.isfinite(null[p]), axis=(0, 2)) for p in pairs], axis=0)
        null = {p: null[p][:, valid, :].mean(axis=0) for p in pairs}
        ok = np.all([informative(obs[p], null[p]) for p in pairs], axis=0)
        _, lo, hi = global_envelope(np.concatenate([obs[p][ok] for p in pairs]), np.concatenate([null[p][:, ok] for p in pairs], axis=1))
        for k, p in enumerate(pairs):
            env = np.full((2, N_RADII), np.nan)
            env[:, ok] = np.array([lo, hi])[:, k * ok.sum():(k + 1) * ok.sum()]
            med, mean = np.percentile(null[p], 50, axis=0), null[p].mean(axis=0)
            low, high = np.percentile(null[p], 2.5, axis=0), np.percentile(null[p], 97.5, axis=0)
            rows += [{"r": float(r[i]), "family": family, "curve": curve_name(*p), "obs": float(obs[p][i]),
                      "null_median": float(med[i]), "null_mean": float(mean[i]), "lo_2_5": float(low[i]), "hi_97_5": float(high[i]),
                      "global_lo": float(env[0, i]), "global_hi": float(env[1, i]), "nsims_retained": int(valid.sum())}
                     for i in range(N_RADII)]
    return rows


def run(fields, r_max, nsims=NSIMS):
    """(table of the ever-active test, table of the test per mouse). The second one's column block says what a row is:
      per_mouse     one mouse and one curve (area_test)
      combined      the mice combined with all of them and without each one
      dagger        the result printed in the paper (holm3) and the mark on the curve
      equal_weight  the drawn curves."""
    mice = list(fields)
    done = {m: permutations(f, i, nsims) for i, (m, f) in enumerate(fields.items())}
    sims = {m: curves for m, (_, curves) in done.items()}
    rows, per_mouse = [], {}
    for family, pairs in FAMILIES.items():
        for m, f in fields.items():
            for p in pairs:
                null = sims[m][p]
                per_mouse[(m, curve_name(*p))] = t = area_test(f.dL(f.label, *p), null[np.all(np.isfinite(null), axis=1)], float(f.r[0]))
                rows.append({"block": "per_mouse", "field": m, "family": family, "curve": curve_name(*p), **t})
    combined = combined_rows(per_mouse, mice)
    rows += [{"block": "combined", **c} for c in combined]
    rows += [{"block": "dagger", **d} for d in dagger_rows(combined, len(mice))]
    rows += [{"block": "equal_weight", **e} for e in equal_weight_rows(fields, sims)]
    t = pd.DataFrame(rows)
    t.insert(0, "rmax_um", r_max)
    t.insert(1, "nsims", nsims)
    for c in ("sign", "nsims_retained", "n_fields", "n_same_sign"):
        t[c] = t[c].astype("Int64")
    return active_test(fields, [active for active, _ in done.values()]), t
