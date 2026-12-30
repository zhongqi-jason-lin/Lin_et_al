"""python -B -m pytest -p no:cacheprovider tests --data-s <folder with Data S1 to S10>"""
import sys
from pathlib import Path

import pytest

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code" / "styling"))
import data_s  # noqa: E402


def pytest_addoption(parser):
    parser.addoption("--data-s", required=True, help="the folder with the paper's data files Data S1 to S10")


@pytest.fixture(scope="session", autouse=True)
def folder(pytestconfig):
    data_s.FOLDER = pytestconfig.getoption("--data-s")
    return data_s.FOLDER
