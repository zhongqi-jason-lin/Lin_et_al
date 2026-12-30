"""Writes the settings of a run beside its outputs as resolved_config.json. The file holds the settings of the last run."""
import json
import subprocess
from datetime import datetime
from pathlib import Path


def git_commit(script_path):
    """The short commit of the code that ran, or "unknown" outside a git repository."""
    try:
        r = subprocess.run(["git", "-C", str(Path(script_path).resolve().parent), "rev-parse", "--short", "HEAD"],
                           capture_output=True, text=True, timeout=15)
    except Exception:
        return "unknown"
    return r.stdout.strip() if r.returncode == 0 and r.stdout.strip() else "unknown"


def write_resolved_config(out_dir, script_path, config):
    """Write <out_dir>/resolved_config.json: the time, the commit and the given settings. Returns its path."""
    path = Path(out_dir) / "resolved_config.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps({"written": datetime.now().isoformat(timespec="seconds"), "git_commit": git_commit(script_path),
                               **config}, indent=2, default=str))
    tmp.replace(path)
    return path
