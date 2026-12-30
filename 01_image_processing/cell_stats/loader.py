"""Read a table of the cell store: the newest run of a field and visit.

Of the manifests of the key (mouse, field, visit) the one with the highest generation number is taken whose status is served and
whose table agrees with it (versions, key columns, checksums). A damaged one is skipped. Two different tables of the same
generation are refused.
"""
from pathlib import Path

import pandas as pd

from cell_stats import schema
from cell_stats.manifest import Manifest
from cell_stats.publish import _key_dir, _safe


class NoValidCommit(RuntimeError):
    pass


class AmbiguousCommit(RuntimeError):
    pass


def _iter_manifests(root, product, key):
    _animal, roi, tp = key
    d = _key_dir(root, product, roi)
    if not d.exists():
        return
    prefix = f"{_safe(tp)}."
    for mp in sorted(d.glob(f"{_safe(tp)}.*.manifest.json")):
        if not mp.name.startswith(prefix):
            continue
        try:
            man = Manifest.from_json(mp.read_text())
        except Exception:
            continue
        yield man, mp


def _shard_for(mp: Path) -> Path:
    return mp.with_name(mp.name[: -len(".manifest.json")] + ".parquet")


def _key_matches(man: Manifest, df: pd.DataFrame, product, key):
    animal, roi, tp = key
    if man.product != product:
        return False
    if (man.animal, man.roi, man.timepoint) != (animal, roi, tp):
        return False
    for col, val in (("animal", animal), ("roi", roi), ("timepoint", tp)):
        if col in df.columns and not (df[col].astype(str) == str(val)).all():
            return False
    return True


def load_commit(product, key, root, *, statuses=None, include_rejected=False):
    """(table, manifest) of a key. product: "native" (step 3: all nuclei of the stack) or "matched" (step 7: the region all visits
    share). statuses: which ones to accept (default: schema.SERVING_DEFAULT_STATUSES). Of a matched table only the kept nuclei are
    returned unless include_rejected is set."""
    allowed = statuses or schema.SERVING_DEFAULT_STATUSES
    candidates = []
    rejected = []                                         # (id, why) of every manifest skipped
    for man, mp in _iter_manifests(root, product, key):
        aid = getattr(man, "attempt_id", "?")
        try:
            if man.status not in allowed:
                rejected.append((aid, f"status={man.status!r} not in requested {sorted(allowed)}"))
                continue
            if (man.schema_version, man.algorithm_version) != (schema.SCHEMA_VERSION, schema.ALGORITHM_VERSION):
                rejected.append((aid, f"version {man.schema_version}/{man.algorithm_version} != "
                                      f"expected {schema.SCHEMA_VERSION}/{schema.ALGORITHM_VERSION}"))
                continue
            if not mp.name.endswith(f".{man.attempt_id}.manifest.json"):
                rejected.append((aid, "attempt_id disagrees with filename"))
                continue
            sp = _shard_for(mp)
            if not sp.exists():
                rejected.append((aid, "shard parquet missing"))
                continue
            df = pd.read_parquet(sp, engine="pyarrow")
            ok, reason = man.validate_against_shard(df)
            if not ok:
                rejected.append((aid, f"shard validation failed: {reason}"))
                continue
            if not _key_matches(man, df, product, key):
                rejected.append((aid, "shard key columns do not match requested key"))
                continue
            candidates.append((man.generation_fence, man, df))
        except Exception as exc:
            rejected.append((aid, f"{type(exc).__name__}: {exc}"))
            continue
    if not candidates:
        detail = "; ".join(f"[{a}] {why}" for a, why in rejected) if rejected else "no files"
        raise NoValidCommit(f"{product} {key}: no table under {root} ({detail})")
    top = max(c[0] for c in candidates)
    top_cands = [c for c in candidates if c[0] == top]
    if len({(c[1].rows_hash, c[1].status) for c in top_cands}) > 1:
        raise AmbiguousCommit(f"{product} {key}: two different tables of generation {top}: run the field again with a higher "
                              "CELL_STATS_GENERATION")
    _fence, man, df = top_cands[0]
    if product == schema.PRODUCT_MATCHED and not include_rejected:
        out = schema.selected_view(df)
    else:
        out = df.reset_index(drop=True)
    return out, man


def load(product, key, root, *, statuses=None, include_rejected=False) -> pd.DataFrame:
    """The table alone (load_commit)."""
    return load_commit(product, key, root, statuses=statuses, include_rejected=include_rejected)[0]
