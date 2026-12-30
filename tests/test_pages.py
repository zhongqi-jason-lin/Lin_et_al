"""Every page comes out as recorded in figures/<figure>/VERSION (md5). S2 has one per version of Arial. A page that shows images which are not in this
copy of the repository is skipped."""
import hashlib
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
FIGURES = sorted(p.parent.name for p in (REPO / "figures").glob("*/VERSION"))


@pytest.mark.parametrize("figure", FIGURES)
def test_page(figure, folder, tmp_path):
    out = subprocess.run([sys.executable, "-B", REPO / f"figures/{figure}/code/{figure.lower()}.py", folder, tmp_path], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr[-2000:]
    if "not in this repository" in out.stdout:
        pytest.skip("shows images that are not here")
    version = dict(line.split(None, 1) for line in (REPO / f"figures/{figure}/VERSION").read_text().splitlines() if line.strip())
    known = [value.strip() for key, value in version.items() if key.startswith("page_svg_md5")]
    assert hashlib.md5((tmp_path / f"{figure}-page.svg").read_bytes()).hexdigest() in known
