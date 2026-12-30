"""The transcript PI_3D of every tracked cell at 0, 12 and 24 h in the four tracked fields of Fig. 4E, F and G.

  track   made manually: a cell's label at each visit from annotations.csv (each step's parent label, and its first child label
          unless the track ends there).
  PI_3D   pi_dynamics_long.csv at (visit, label). When it is missing there, pi_direction.csv: the same index measured for
          manually tracked cells that the automatic matching of the visits had missed.
  left out  the manually excluded tracks listed in track_exclude_list.csv.

Fields: ROI1 of K10MS2 mice 1, 7 and 8, ROI2 of mouse 13."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.paths import K10MS2, inp  # noqa: E402

KT = "downstream/K10patterning_singlecell_tracking"
PI_ROOT = f"{KT}/pi_dynamics/data"
EXCLUDE_LIST = f"{KT}/pi_dynamics/audit/track_exclude_list.csv"
PACKETS = "downstream/paper_inputs/polarity_tracks/track_annotation_hybrid/_prealign_packets"   # tracks made manually
TPS = ("0h", "12h", "24h")
FIELDS = {K10MS2[8].tag: f"WTrev_{K10MS2[8].id}_ROI1", K10MS2[1].tag: f"WTrev_{K10MS2[1].id}_ROI1", K10MS2[7].tag: f"WTrev_{K10MS2[7].id}_ROI1",
          K10MS2[13].tag: f"{K10MS2[13].id}_ROI2"}
END_FATES = {"lost", "delaminated", "left_fov", "segmentation_unusable", "ambiguous", "both_lost", "delaminate"}


def _norm(v):
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return None


def resolve_chains(ann):
    """{track: {visit: label}} from the annotations."""
    chains = {}
    for gid, g in ann.groupby("gt_track_id"):
        chain = {}
        for _, r in g.sort_values("step").iterrows():
            frm, to = str(r["step"]).split("->")
            pl = _norm(r["parent_label"])
            if pl is not None:
                chain.setdefault(frm, pl)
            if str(r.get("blinded_fate", "")).strip() in END_FATES:
                continue
            kids = [k for k in str(r.get("blinded_child_labels", "")).split(";") if k not in ("", "nan")]
            if kids and _norm(kids[0]) is not None:
                chain[to] = _norm(kids[0])
        chains[gid] = chain
    return chains


def _pi_index(df, name):
    if df.duplicated(["tp", "track"]).any():
        raise SystemExit(f"{name}: duplicate (tp, track) rows")
    return {(tp, int(t)): float(p) for tp, t, p in zip(df.tp, df.track, df.PI_3D)}


def track_pi():
    """One row per tracked cell: an, gid, PI3_<visit> (NaN where no PI) without the exclusions."""
    ex = pd.read_csv(inp(EXCLUDE_LIST))
    excluded = set(zip(ex.out_name, ex.gid))
    rows = []
    for an, field in FIELDS.items():
        pidx = _pi_index(pd.read_csv(inp(f"{PI_ROOT}/{field}/pi_dynamics_long.csv")), f"{field}/pi_dynamics_long.csv")
        didx = _pi_index(pd.read_csv(inp(f"{PI_ROOT}/{field}/pi_direction.csv")), f"{field}/pi_direction.csv")
        for gid, chain in resolve_chains(pd.read_csv(inp(f"{PACKETS}/{field}/annotations.csv"))).items():
            if (field, gid) in excluded:
                continue
            rec = {"an": an, "gid": gid}
            for tp in TPS:
                lab = chain.get(tp)
                p = pidx.get((tp, lab), np.nan)
                rec[f"PI3_{tp}"] = p if np.isfinite(p) else didx.get((tp, lab), np.nan)
            rows.append(rec)
    out = pd.DataFrame(rows)
    if out.duplicated(["an", "gid"]).any():
        raise SystemExit("duplicate (an, gid) tracks")
    return out


def pi_dynamics_3tp():
    """an, gid, p0, p12, p24 (PI_3D) of every tracked cell with a PI at all three visits in the order of (an, gid)."""
    w = track_pi()[["an", "gid", "PI3_0h", "PI3_12h", "PI3_24h"]].rename(
        columns={"PI3_0h": "p0", "PI3_12h": "p12", "PI3_24h": "p24"})
    return w.dropna().sort_values(["an", "gid"]).reset_index(drop=True)


