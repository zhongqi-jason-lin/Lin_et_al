"""Write a table of the cell store (<output folder>/_stats/<native or matched>/<field>/).

Every run writes new files named by the visit and a random id and never changes an old one: the table (.parquet) and its
manifest (.manifest.json: what it holds, from which files, checksums). The reader (loader.py) takes the newest run (the highest
generation number). CELL_STATS_GENERATION sets the number (default 1): raise it by one to run a field again.
"""
import filecmp
import os
import re
import uuid
from pathlib import Path


from cell_stats import schema
from cell_stats.integrity import canonical_frame_hash, label_set_hash
from cell_stats.manifest import Manifest


class ImmutableAttemptConflict(RuntimeError):
    pass


_SAFE = re.compile(r"[^A-Za-z0-9._-]")


def _safe(part: str) -> str:
    return _SAFE.sub("_", str(part))


def make_attempt_id() -> str:
    return uuid.uuid4().hex[:16]


def generation() -> int:
    return int(os.environ.get("CELL_STATS_GENERATION") or 1)


def _key_dir(root, product, roi) -> Path:
    return Path(root) / "_stats" / product / _safe(roi)


def shard_path(root, product, key, attempt_id) -> Path:
    _animal, roi, tp = key
    return _key_dir(root, product, roi) / f"{_safe(tp)}.{attempt_id}.parquet"


def manifest_path(root, product, key, attempt_id) -> Path:
    _animal, roi, tp = key
    return _key_dir(root, product, roi) / f"{_safe(tp)}.{attempt_id}.manifest.json"


def _atomic_create(path: Path, write_fn):
    """Write a new file under a temporary name, then link it to its name. A file that exists is never changed."""
    tmp = path.with_name(path.name + f".tmp.{uuid.uuid4().hex[:8]}")
    try:
        write_fn(tmp)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise
    try:
        os.link(tmp, path)
    except FileExistsError:
        same = path.exists() and filecmp.cmp(str(tmp), str(path), shallow=False)
        os.unlink(tmp)
        if not same:
            raise ImmutableAttemptConflict(f"{path} already exists with different content")
        return
    os.unlink(tmp)


def write_shard(product, key, df, *, status, input_fingerprints, root):
    """Write a table and its manifest. status must be one that comes with a table (schema.py)."""
    if status not in (schema.PRODUCT_STATUSES[product] & schema.SHARD_BEARING_STATUSES):
        raise ValueError(f"{status!r} is not a status of a {product} table")
    animal, roi, tp = key
    attempt_id = make_attempt_id()
    fence = generation()
    sp = shard_path(root, product, key, attempt_id)
    mp = manifest_path(root, product, key, attempt_id)
    sp.parent.mkdir(parents=True, exist_ok=True)
    _atomic_create(sp, lambda t: df.to_parquet(t, engine="pyarrow", index=False))
    sel = schema.selected_view(df) if product == schema.PRODUCT_MATCHED else df
    man = Manifest(
        product=product, animal=animal, roi=roi, timepoint=tp, status=status,
        schema_version=schema.SCHEMA_VERSION,
        algorithm_version=schema.ALGORITHM_VERSION,
        generation_fence=fence, attempt_id=attempt_id,
        n_labels_full=int(df.shape[0]), labels_hash_full=label_set_hash(df["label"]),
        n_labels_selected=int(sel.shape[0]), labels_hash_selected=label_set_hash(sel["label"]),
        rows_hash=canonical_frame_hash(df), input_fingerprints=dict(input_fingerprints),
    )
    _atomic_create(mp, lambda t: Path(t).write_text(man.to_json()))
    return sp, mp


def write_failure(product, key, *, status, reason="", root):
    """Record why a field and visit has no table (a manifest alone)."""
    if status not in (schema.PRODUCT_STATUSES[product] - schema.SHARD_BEARING_STATUSES):
        raise ValueError(f"{status!r} is not a status of a missing {product} table")
    animal, roi, tp = key
    attempt_id = make_attempt_id()
    fence = generation()
    mp = manifest_path(root, product, key, attempt_id)
    mp.parent.mkdir(parents=True, exist_ok=True)
    man = Manifest(
        product=product, animal=animal, roi=roi, timepoint=tp, status=status,
        schema_version=schema.SCHEMA_VERSION, algorithm_version=schema.ALGORITHM_VERSION,
        generation_fence=fence, attempt_id=attempt_id,
        input_fingerprints={"failure_reason": reason},
    )
    _atomic_create(mp, lambda t: Path(t).write_text(man.to_json()))
    return mp
