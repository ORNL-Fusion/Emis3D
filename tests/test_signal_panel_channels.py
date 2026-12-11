"""
tests/test_signal_panel_channels.py

The best-fit figure numbers a camera's channels from the names of the
channels in that time's fit, which are saved with it. It used to take them
from the Emis3D object's own channel order, which is the data's whole list in
an object that only reads fits made elsewhere (a results file, or the worker
processes of a parametric run): with 32 channels in the data and 24 in the
fit, the signal panel had 32 channel numbers for 24 points and stopped.
"""

import copy
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from emis3d.emis3D import Emis3D
from emis3d.geometry import matrix_path
from emis3d.pipeline import run
from emis3d.tokamak import Tokamak
from emis3d.workspace import Workspace, set_workspace
from test_calibration import cam_info, write_workspace
from test_parallel_times import PARAMETRIC, parametric_workspace
from test_parametric import matrix_for

T = 10.0
POL_A = [str(name) for name in cam_info("POL_A")[0]]
MISSING = POL_A[:2]                                                           # in the data, not in what the fit was made with


@pytest.fixture
def reader(tmp_path):
    """An Emis3D object holding a fit made with two channels fewer than its own channel order lists, as after reading it."""
    e = Emis3D(runConfigName=str(write_workspace(tmp_path, tstart=T)))
    whole = copy.deepcopy(e.channel_order)
    e._prune_channel_order({ch for group in whole["channel_list"] for ch in group} - set(MISSING), "this test")
    e._prepare_data_for_fit(T)
    n = len(e.fitData[T]["boloData"]["POL_A"])
    e.bestFits = {T: {"synthData": {"ring": {"POL_A": np.linspace(1.0, 2.0, n).tolist()}}}}
    e.channel_order = whole                                                   # the data's whole list again
    assert len(whole["channel_list"][whole["bolometer_order"].index("POL_A")]) == n + 2
    return e


def panel(e):
    fig, (ax, resid) = plt.subplots(2, 1)
    try:
        e._plot_signal_panel(ax, "POL_A", T, "[W/m2]", legend=True, resid_ax=resid)
        return {line.get_label(): np.asarray(line.get_xdata()) for line in ax.get_lines()}
    finally:
        plt.close(fig)


def test_the_fit_keeps_its_channel_names(reader):
    assert reader.fitData[T]["boloChannels"]["POL_A"] == POL_A[2:]
    assert reader._fit_channel_names(T, "POL_A") == POL_A[2:]
    for camera, values in reader.fitData[T]["boloData"].items():
        assert len(reader.fitData[T]["boloChannels"][camera]) == len(values)


def test_the_panel_is_numbered_by_the_channels_in_the_fit(reader):
    numbers = reader._channel_numbers("POL_A", T)
    assert numbers.tolist() == list(range(3, len(POL_A) + 1))                 # not 1 to 8, and not 1 to 6
    lines = panel(reader)                                                     # used to stop: 8 channel numbers for 6 points
    assert lines["model"].tolist() == numbers.tolist()


def test_results_without_the_names_are_still_drawn(reader, caplog):
    del reader.fitData[T]["boloChannels"]                                     # saved before the names were kept
    with caplog.at_level("WARNING", logger="emis3d.emis3D"):
        numbers = reader._channel_numbers("POL_A", T)
    n = len(reader.fitData[T]["boloData"]["POL_A"])
    assert numbers.tolist() == list(range(1, n + 1))                          # nothing says which channels they are
    assert any("do not name their" in r.getMessage() for r in caplog.records)
    assert panel(reader)["model"].size == n
    # --- ... and with as many channels as this object lists, its own names are right
    reader._prune_channel_order({ch for group in reader.channel_order["channel_list"] for ch in group} - set(MISSING), "this test")
    caplog.clear()
    with caplog.at_level("WARNING", logger="emis3d.emis3D"):
        assert reader._channel_numbers("POL_A", T).tolist() == list(range(3, len(POL_A) + 1))
    assert not caplog.records


def test_camera_locations_are_those_of_the_fit(reader):
    def camera(name, phi):
        return SimpleNamespace(group_name=name, info={"CHANNEL_TAGS": cam_info(name)[0], "CAMERA_POSITION_R_Z_PHI": [2.0, 0.0, phi]})

    tok = SimpleNamespace(bolometers=[camera("POL_A", 45.0), camera("WRAP", 20.0)])
    assert reader._camera_phis(T, tok=tok) == [("WRAP", 20.0), ("POL_A", 45.0)]
    del reader.fitData[T]["boloChannels"]["WRAP"]                              # WRAP not in this time's fit, though the object lists it
    assert reader._camera_phis(T, tok=tok) == [("POL_A", 45.0)]


def parametric_run_with_channels_missing_from_the_matrix(root, **kwargs):
    cfg = parametric_workspace(root)
    ws = Workspace.resolve(workspace=root, env={}, user_config=root / "none.yaml")
    set_workspace(ws)
    try:
        tokamak = Tokamak(tokamakName="MOCK", mode="Analysis", workspace=ws)
    finally:
        set_workspace(None)
    matrix_for((None, SimpleNamespace(tokamak=tokamak), None), drop=MISSING).save(matrix_path(ws, "MOCK", "low"))
    return run(cfg, workspace=root, workers=2, **kwargs)


def test_a_parallel_parametric_run_names_its_channels(tmp_path):
    assert PARAMETRIC["matrices"] == ["low"]
    e = parametric_run_with_channels_missing_from_the_matrix(tmp_path, plots=False, save=False)
    whole = e.channel_order["channel_list"][e.channel_order["bolometer_order"].index("POL_A")]
    assert whole == POL_A                                                     # this process only read the workers' fits
    for t in e.bestFits:
        assert len(e.fitData[t]["boloData"]["POL_A"]) == len(POL_A) - 2
        assert e._channel_numbers("POL_A", t).tolist() == list(range(3, len(POL_A) + 1))


@pytest.mark.cherab
def test_its_figures_are_drawn(tmp_path):
    parametric_run_with_channels_missing_from_the_matrix(tmp_path, plots=True)
    assert len(list(tmp_path.rglob("*.png"))) == 3                             # one per time; they used to stop at the first signal panel
