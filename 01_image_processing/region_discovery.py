#!/usr/bin/env python
"""The regions of the ablation experiments (the ablated one and the fields beside it) as fields for the revisit pipeline.

Two layouts: <mouse>/raw_files/<region>/<visit>/<time>_<visit>.tif, or <mouse>/<region>/<visit>/<time>_<visit>.tif."""
import logging
import re
import sys
from pathlib import Path
from typing import List, Optional, Tuple

sys.path.append(str(Path(__file__).resolve().parents[1] / "code"))
from lab_names import lab_name  # noqa: E402

logger = logging.getLogger(__name__)

# folders that are not regions
SKIP_NAMES = {"hpc_analysis", "hpc_processed", "pipeline_view", "other", "ome",
              "registered", "raw_files", "revisit_analysis"}


def normalize_timepoint(tp: str) -> str:
    """'0H' -> '0h', 'd7' -> 'D7', '2Weeks' -> '2weeks'."""
    if tp.lower() == "2weeks":
        return "2weeks"
    if tp[-1].lower() == "h":
        return tp.lower()
    return tp.upper()


def looks_like_timepoint(name: str) -> bool:
    """0h, 24h, D7, 2weeks and so on."""
    return bool(re.match(r"^(\d+h|D\d+|2weeks)$", name, re.IGNORECASE))


def classify_sub_region(name: str) -> Optional[str]:
    """The region a folder holds, by its name, or None."""
    lower = name.lower()
    if "ablated" in lower:
        return "ablated"
    if lab_name("field2") in lower:
        return lab_name("field2")
    if lab_name("field") in lower:
        return lab_name("field1")
    return None


def extract_timestamp_and_tp(filename: str) -> Tuple[Optional[str], Optional[str]]:
    """The acquisition time and the visit in a file's name."""
    stem = Path(filename).stem
    ts_match = re.search(r"(\d{6}_\d{2}-\d{2}-\d{2})", stem)
    timestamp = ts_match.group(1) if ts_match else None
    tp_match = re.search(r"(?:^|[\s_])(\d+h|D\d+|2weeks)(?:[\s_]|$)", stem, re.IGNORECASE)
    timepoint = normalize_timepoint(tp_match.group(1)) if tp_match else None
    return timestamp, timepoint


def raw_files_has_animals(rf_root: Path) -> bool:
    """True if raw_files/ holds mice and not regions."""
    for child in sorted(rf_root.iterdir()):
        if not child.is_dir() or child.name.startswith(".") or child.name == "ome":
            continue
        return classify_sub_region(child.name) is None
    return False


# in the names of the pipeline's own outputs
_OUTPUT_NAMES = ("_toseg", "_masks", "_nucleus", "_flat", "_matched", "_follicle", "_z_", "_depth", "_roi_stats", "_active_sites")


def _find_input_tif(tp_dir: Path) -> Optional[Path]:
    """The assembled stack (*_toanalyze.tif) or the raw one of a region and visit."""
    toanalyze = sorted(tp_dir.glob("*_toanalyze.tif"))
    toanalyze = [t for t in toanalyze if not any(tok in t.stem for tok in
                 ("_flat_", "_toseg", "_masks"))]
    if toanalyze:
        return toanalyze[0]
    cands = []
    for t in sorted(tp_dir.glob("*.tif")):
        if any(tok in t.stem for tok in _OUTPUT_NAMES):
            continue
        ts, tp = extract_timestamp_and_tp(t.name)
        if ts and tp:
            cands.append(t)
    return cands[0] if cands else None


def _scan_region_root(scan_root: Path, timepoints: List[str], roi_map: dict) -> int:
    """Add the regions and visits below a folder to roi_map."""
    want = set(timepoints)
    added = 0
    for sub in sorted(scan_root.iterdir()):
        if not sub.is_dir() or sub.name.startswith(".") or sub.name in SKIP_NAMES:
            continue
        region = classify_sub_region(sub.name)
        if region is None:
            continue
        for tp_dir in sorted(sub.iterdir()):
            if not (tp_dir.is_dir() and looks_like_timepoint(tp_dir.name)):
                continue
            tp = normalize_timepoint(tp_dir.name)
            if tp not in want:
                logger.warning(
                    f"[SKIP tp] {tp_dir} — timepoint {tp!r} not in requested set "
                    f"{sorted(want)}"
                )
                continue
            tif = _find_input_tif(tp_dir)
            if tif is None:
                continue
            ts, _ = extract_timestamp_and_tp(tif.name)
            if not ts:
                continue
            date_prefix, _, hms = ts.partition("_")
            if region in roi_map and tp in roi_map[region]:
                continue
            roi_map.setdefault(region, {})[tp] = {
                "timestamp": hms,
                "date_prefix": date_prefix,
                "tp_dir": tp_dir,
                "input_tif": tif,
                "folder": None,
                # the raw file is a whole 3-channel stack
                "consolidated": tif,
                "assignment": "ablation_region",
            }
            added += 1
    return added


def has_region_layout(root_dir: Path) -> bool:
    """True if the mouse's folder holds regions."""
    root_dir = Path(root_dir)
    rf = root_dir / "raw_files"
    if rf.is_dir() and not raw_files_has_animals(rf):
        if any(classify_sub_region(c.name) for c in rf.iterdir() if c.is_dir()):
            return True
    if root_dir.is_dir():
        if any(classify_sub_region(c.name) for c in root_dir.iterdir()
               if c.is_dir() and c.name not in SKIP_NAMES):
            return True
    return False


def discover_region_roi_mapping(root_dir: Path, timepoints: List[str],
                                fallback_root: Optional[Path] = None) -> dict:
    """{region: {visit: its stack}} in the form of revisit_pipeline.discover_roi_mapping.

    The regions of the raw files are completed from fallback_root (the outputs) where raw files are no longer there."""
    root_dir = Path(root_dir)
    roi_map: dict = {}
    rf = root_dir / "raw_files"
    if rf.is_dir() and not raw_files_has_animals(rf):
        _scan_region_root(rf, timepoints, roi_map)
    if not roi_map:
        _scan_region_root(root_dir, timepoints, roi_map)
    if fallback_root is not None:
        fb = Path(fallback_root)
        if fb.is_dir() and fb.resolve() != root_dir.resolve():
            _scan_region_root(fb, timepoints, roi_map)
    return roi_map
