"""Fig. 4B: the polarization index (PI_3D) of the cells the panel draws (group, mouse, PI).

  K10 polarized, K10 uniform   the cells classified manually (fig. S4B) with 292 and 257 cells: one field each of K10MS2 mice 1, 7
                               and 8 (ROI1) and 13 (ROI2).
  K10 random                   as many nuclei drawn at random from each of these fields as cells were classified in it in each
                               layer (basal: less than 8.5 um above the collagen) without replacement: transcribing nuclei first
                               and the others only when there are not enough.
  K14 random                   from each K14MS2 mouse the mean number of classified cells per K10 field (137) in their basal to
                               suprabasal proportion drawn by the same rule (_k14.py).

Seed 20261119 in this order: the K10 fields, then the K14 mice. A drawn K14 nucleus inside a hair follicle (outlined manually) is
replaced by an interfollicular one of the same mouse and layer that is not drawn yet (transcribing nuclei first, seed 20261204)."""
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _k14  # noqa: E402
from common.paths import K10MS2, K14MS2, inp, lab_name, out  # noqa: E402

OUTPUTS = ["tables/B/cells_pi.csv"]
PD = "downstream/K10patterning_singlecell_tracking/pi_dynamics"
CENSUS_K14 = "downstream/paper_inputs/k14_census/deliver/census"
LAYERS = ("basal", "suprabasal")
FIELDS = {   # key: (mouse and region in the census, folder of the classified cells, tag, mouse as printed)
    f"{K10MS2[8].tag}_ROI1": (K10MS2[8].key, "ROI1", f"WTrev_{K10MS2[8].id}_ROI1", K10MS2[8].tag, K10MS2[8].folder),
    f"{K10MS2[1].tag}_ROI1": (K10MS2[1].key, "ROI1", f"WTrev_{K10MS2[1].id}_ROI1", K10MS2[1].tag, K10MS2[1].folder),
    f"{K10MS2[7].tag}_ROI1": (K10MS2[7].key, "ROI1", f"WTrev_{K10MS2[7].id}_ROI1", K10MS2[7].tag, K10MS2[7].folder),
    f"{K10MS2[13].tag}_ROI2": (K10MS2[13].key, "ROI2", f"{K10MS2[13].id}_ROI2", K10MS2[13].tag, K10MS2[13].name),
}
K14_SRC = {K14MS2[1].name: [f"{lab_name('K14MS2 visit')}_{K14MS2[1].id}_ROI1"], K14MS2[2].name: [f"{lab_name('K14MS2 visit')}_{K14MS2[2].id}_ROI1"],
           K14MS2[3].name: [f"{lab_name('K14MS2 visit')}_{K14MS2[3].id}_ROI1"], K14MS2[4].name: [f"unablated_0h_{K14MS2[4].id}_ROI1", f"unablated_0h_{K14MS2[4].id}_ROI2"]}
K14_MICE = list(K14_SRC)
PICTURE_SEED, IFE_SEED = 20261119, 20261204


def layer2(d):
    return np.where(np.asarray(d, float) < 8.5, "basal", "suprabasal")


def draw10(rng, pk, need):
    out_ = []
    for L, n_need in need.items():
        a, n = pk["a"][L], pk["n"][L]
        k_a = min(n_need, len(a)); k_n = n_need - k_a
        assert len(n) >= k_n, ("not enough nuclei", L)
        out_ += [a[rng.choice(len(a), size=k_a, replace=False)], n[rng.choice(len(n), size=k_n, replace=False)]]
    return np.concatenate(out_)


def picture_draw():
    census = pd.read_csv(inp(f"{PD}/data/pi_k10_0h_census.csv"))
    T, need = {}, {}
    for key, (ak, reg, roi, an, _) in FIELDS.items():
        pk = pd.read_csv(inp(f"{PD}/data/{roi}/pi_picks_0h.csv")).dropna(subset=["native_label", "PI_3D"])
        pk["native_label"] = pk.native_label.astype(int)
        c = census[(census.animal_key == ak) & (census.region == reg)].copy()
        c = c.merge(pk[["native_label", "class", "PI_3D"]].rename(columns={"PI_3D": "PI_pick"}), on="native_label", how="left")
        c["is_pick"] = c["class"].notna()
        assert int(c.is_pick.sum()) == len(pk) == int(((c.PI_3D - c.PI_pick).abs() < 1e-12).sum()), key
        c["layer"] = layer2(c.distance_above_collagen_um)
        c["act"] = c.is_active_in_observed_region.astype(bool) & c.native_activity_call_valid.astype(bool)
        T[key] = c.reset_index(drop=True)
        p = T[key][T[key].is_pick]
        need[key] = {L: int((p.layer == L).sum()) for L in LAYERS}
    pools = {k: {"a": {L: c.index[c.act & (c.layer == L)].to_numpy() for L in LAYERS},
                 "n": {L: c.index[~c.act & (c.layer == L)].to_numpy() for L in LAYERS}} for k, c in T.items()}
    tot = {L: sum(need[k][L] for k in need) for L in LAYERS}
    mix = {L: tot[L] / sum(tot.values()) for L in LAYERS}
    N14 = int(round(np.mean([sum(need[k].values()) for k in need])))
    n14 = {L: int(round(N14 * mix[L])) for L in LAYERS}; n14[LAYERS[1]] += N14 - sum(n14.values())
    K = []
    for m, stems in K14_SRC.items():
        for stem in stems:
            c = pd.read_csv(inp(f"{CENSUS_K14}/k14_census_{stem}.csv")).dropna(subset=["PI_3D"])
            c["act"] = c.is_active_in_observed_region.astype(bool) & c.native_activity_call_valid.astype(bool)
            c["mouse14"] = m; c["layer"] = layer2(c.distance_above_collagen_um); K.append(c)
    K14 = pd.concat(K, ignore_index=True)
    p14 = {m: {"a": {L: K14.index[(K14.mouse14 == m) & (K14.layer == L) & K14.act].to_numpy() for L in LAYERS},
               "n": {L: K14.index[(K14.mouse14 == m) & (K14.layer == L) & ~K14.act].to_numpy() for L in LAYERS}}
           for m in K14_MICE}
    rng = np.random.default_rng(PICTURE_SEED)
    sel = {k: draw10(rng, pools[k], need[k]) for k in T}
    i14 = np.concatenate([draw10(rng, p14[m], n14) for m in K14_MICE])
    pol = pd.concat([T[k][T[k]["class"] == "polarized"].assign(key=k) for k in T])
    uni = pd.concat([T[k][T[k]["class"] == "uniform"].assign(key=k) for k in T])
    assert len(pol) == 292 and len(uni) == 257
    mouse = {k: v[4] for k, v in FIELDS.items()}
    cells = pd.concat([
        pd.DataFrame(dict(group="K10 polarized", mouse=pol.key.map(mouse).to_numpy(), PI=pol.PI_3D.to_numpy(float))),
        pd.DataFrame(dict(group="K10 uniform", mouse=uni.key.map(mouse).to_numpy(), PI=uni.PI_3D.to_numpy(float))),
        pd.DataFrame(dict(group="K10 random", mouse=np.concatenate([np.repeat(mouse[k], len(i)) for k, i in sel.items()]),
                          PI=np.concatenate([T[k].loc[i, "PI_3D"].to_numpy(float) for k, i in sel.items()]))),
        pd.DataFrame(dict(group="K14 random", mouse=K14.loc[i14, "mouse14"].to_numpy(), PI=K14.loc[i14, "PI_3D"].to_numpy(float)))])
    # as numbers read back from a csv table
    return pd.read_csv(io.StringIO(cells.to_csv(index=False)))


def ife_redraw(b):
    Cn = _k14.census()
    Cn["uid"] = Cn.field + ":" + Cn.native_label.astype(str)
    Cn["act"] = Cn.is_active_in_observed_region.astype(bool)
    Cn["layer"] = np.where(Cn.distance_above_collagen_um <= 8.5, "basal", "supra")
    Cn["mouse_b"] = Cn.animal_key.map({K14MS2[1].key: K14MS2[1].name, K14MS2[2].key: K14MS2[2].name,
                                       K14MS2[3].key: K14MS2[3].name, K14MS2[4].key: K14MS2[4].name})
    kidx = np.flatnonzero((b.group == "K14 random").to_numpy())
    uids = []
    for i in kidx:
        cm = Cn[Cn.mouse_b == b.mouse.iloc[i]]
        hit = np.flatnonzero(np.round(cm.PI_3D.to_numpy(), 12) == round(float(b.PI.iloc[i]), 12))
        assert len(hit) == 1, (b.mouse.iloc[i], b.PI.iloc[i], len(hit))
        uids.append(cm.uid.iloc[hit[0]])
    assert len(set(uids)) == len(uids)
    kb = pd.DataFrame({"row": kidx, "uid": uids}).join(Cn.set_index("uid")[["animal_key", "layer", "in_valid_ife"]], on="uid")
    rng = np.random.default_rng(IFE_SEED)
    drawn, pis = set(kb.uid), b.PI.to_numpy(float).copy()
    for k in np.flatnonzero(~kb.in_valid_ife.to_numpy()):
        r = kb.iloc[k]
        base = Cn[(Cn.animal_key == r.animal_key) & (Cn.layer == r.layer) & Cn.in_valid_ife & ~Cn.uid.isin(drawn)]
        pool = base[base.act]
        if len(pool) == 0:
            pool = base[~base.act]
        j = int(rng.integers(len(pool)))
        drawn.add(pool.uid.iloc[j]); pis[int(r.row)] = float(pool.PI_3D.iloc[j])
    nb = b.copy(); nb["PI"] = pis
    return nb


def main(out_dir):
    ife_redraw(picture_draw()).to_csv(out(out_dir, OUTPUTS[0]), index=False)


if __name__ == "__main__":
    main(sys.argv[1])
