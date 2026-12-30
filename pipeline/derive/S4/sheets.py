"""The values of Data S9 (fig. S4) from the tables of this folder's scripts and, for G, of ../Fig4/e_tracks.py."""
import importlib.util
import tempfile
from pathlib import Path

import pandas as pd
from common.paths import K10MS2, K14MS2

HERE = Path(__file__).resolve().parents[1] / "Fig4"
MICE = {K10MS2[13].tag: K10MS2[13].id, K10MS2[7].tag: K10MS2[7].id, K10MS2[8].tag: K10MS2[8].id, K10MS2[1].tag: K10MS2[1].id}


def fig4(name):
    """A script of Fig. 4 as a module"""
    spec = importlib.util.spec_from_file_location(f"fig4_{name}", HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def track_lengths():
    """The integrating cells of Fig. 4E: length of the track over 24 h and half of the highest polarization index"""
    with tempfile.TemporaryDirectory() as folder:
        fig4("e_tracks").main(folder)
        t = fig4("sheets").track_table(pd.read_csv(Path(folder) / "tables/E/tracks.csv"))
    return t.reset_index()[["Peak-PI group", "0-24 hours track length (µm)"]]


def dynamic_cells(t):
    """Observed and expected percent of dynamic cells per mouse"""
    names = {"noise_only": "Noise alone", "observed": "Observed", "random": "Random"}
    t = t.assign(Mouse=t["mouse"].map(MICE)).rename(columns={"bar": "Interval", **names}).set_index(["Mouse", "Interval"])[list(names.values())]
    return (100 * t).stack().rename_axis(["Mouse", "Interval", "Value"]).to_frame("Dynamic cells (%)")


def sheets(tables):
    k14 = pd.read_csv(tables / "D/S4C_k14_pct_by_layer.csv").query("level == 'mouse'")
    names = {K14MS2[n].words: K14MS2[n].id for n in (1, 2, 3, 4)}
    nuclei = pd.read_csv(tables / "F/S4F_window_nuclei.csv").set_index("label").rename_axis("Nucleus")
    return {
        "fig. S4B": pd.read_csv(tables / "B/pi_picks_pooled.csv").dropna(subset=["PI_3D"])[["class", "PI_3D"]].set_axis(["Class", "Polarization index (unitless)"], axis=1),
        "fig. S4D": k14.assign(Mouse=k14["mouse"].map(names)).rename(columns={
            "layer": "Layer", "pct_active": "Nuclei with a K14 transcription site (%)"}).set_index(["Mouse", "Layer"])[["Nuclei with a K14 transcription site (%)"]],
        "fig. S4F columns": pd.read_csv(tables / "F/S4F_window_columns.csv").set_index("column_id")[["dx_um", "dy_um"]].rename_axis("EDU column").set_axis(
            ["X from the window's EDU column center (µm)", "Y from the window's EDU column center (µm)"], axis=1),
        "fig. S4F nuclei": nuclei[["fill_PI"]].set_axis(["Color value: the ring's mean PI (unitless)"], axis=1),
        "fig. S4G": track_lengths(),
        "fig. S4H": dynamic_cells(pd.read_csv(tables / "H/fig4f_dynamic_vs_noise_random.csv"))}
