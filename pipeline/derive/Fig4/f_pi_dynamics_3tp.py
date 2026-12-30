"""Fig. 4F: the transcript PI_3D of every tracked cell that has one at 0, 12 and 24 h (541 cells, 4 mice). Tracks: _track_pi.py."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _track_pi  # noqa: E402
from common.paths import out  # noqa: E402

OUTPUTS = ["tables/F/pi_dynamics_3tp.csv"]


def main(out_dir):
    _track_pi.pi_dynamics_3tp().to_csv(out(out_dir, OUTPUTS[0]), index=False)


if __name__ == "__main__":
    main(sys.argv[1])
