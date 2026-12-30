"""Read a table of nuclei from the image pipeline's outputs with the pipeline's own reader (01_image_processing/cell_stats). Needs pyarrow."""
import sys
from pathlib import Path

from . import paths

sys.path.append(str(Path(__file__).resolve().parents[3] / "01_image_processing"))
from cell_stats import loader  # noqa: E402


def load(product, key, root):
    """The table of key = (animal, field, visit) under root (a folder relative to the data root)."""
    return loader.load_commit(product, tuple(key), paths.resolve(root))[0]
