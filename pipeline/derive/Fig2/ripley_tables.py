"""Fig 2 A's two Ripley's L tables from the basal cells of the four movies (positions = mean over the analyzed frames) and the
P value of the ever-active cells in the Methods. Code: _ripley.py.
  Fig1-timelapse_ripley_results.csv       are the ever-active cells placed at random among all basal stem cells: the observed curve
                                          and its null, with the P value (column global_p)
  Fig1-timelapse_ripley_mouse_level.csv   low, mid and high cells among each other: the test per mouse, the four mice combined
                                          (rows block = dagger, column holm3 = the P values of Fig. 2A), and the drawn curves
49,999 permutations per field. It takes a few minutes on one core with ~4 GB."""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import timelapse  # noqa: E402
from common.paths import out  # noqa: E402

OUTPUTS = [
    'tables/A/Fig1-timelapse_ripley_results.csv',
    'tables/A/Fig1-timelapse_ripley_mouse_level.csv',
]


def main(out_dir):
    import _ripley
    fields, r_max = _ripley.load_fields(timelapse.tables()["basal_modality_clusters"])
    test = os.environ.get("LIN_DERIVE_TEST_NSIMS")       # quick test only (fewer permutations). It is not for the tables
    tables = _ripley.run(fields, r_max, **(dict(nsims=int(test)) if test else {}))
    for rel, t in zip(OUTPUTS, tables):
        t.to_csv(out(out_dir, rel), index=False)


if __name__ == "__main__":
    main(sys.argv[1])
