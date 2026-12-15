"""
tests/test_data_units.py

data_units: the run config says what unit the measurement files are in,
and the data are brought to the unit of the models when they are loaded.

The files hold numbers only, and the program used to take them as being
in the unit of the models whatever the machine's files held. The DIII-D
saver writes a radiance [W/(m2 sr)] (and labels it so), the parametric
solver models a brightness [W/m2] = 4 pi x radiance, and nothing read the
label: the radiated power of such a run is a factor 4 pi low.
"""

import logging

import h5py
import numpy as np
import pytest
import yaml

from emis3d import units
from emis3d.cli import RUN_TEMPLATE
from emis3d.emis3D import Emis3D
from emis3d.geometry import cached_matrix, matrix_path
from emis3d.pipeline import check, run
from emis3d.results import summary
from emis3d.run_config import RunConfig
from emis3d.workspace import Workspace
from test_calibration import CAMS, TIMES, write_workspace
from test_parallel_times import parametric_workspace

FOUR_PI = 4.0 * np.pi
BASE = {"BOLOMETERS": {"A": {"dataFileName": "a.h5"}}, "shot": 1, "radDistDirectories_LocIndependent": ["x"]}
ONE = {c: 1.0 for c in CAMS}


# ---------------------------------------------------------------------------
# Reading a unit
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("text, quantity, to_si", [
    ("Brightness", "Brightness", 1.0), ("radiance", "Radiance", 1.0), ("POWER", "Power", 1.0),
    ("W", "Power", 1.0), ("mW", "Power", 1e-3), ("MW", "Power", 1e6), ("kW", "Power", 1e3), ("uW", "Power", 1e-6), ("µW", "Power", 1e-6),
    ("W/m2", "Brightness", 1.0), ("kW/m2", "Brightness", 1e3), ("MW/m^2", "Brightness", 1e6), ("W/cm2", "Brightness", 1e4),
    ("W/mm2", "Brightness", 1e6), ("W/m²", "Brightness", 1.0), ("W m-2", "Brightness", 1.0), ("mW/cm**2", "Brightness", 10.0),
    ("W / (m2 sr)", "Radiance", 1.0), ("W/m2/sr", "Radiance", 1.0), ("W m-2 sr-1", "Radiance", 1.0), ("W/(m^2*sr)", "Radiance", 1.0),
    ("W·m⁻²·sr⁻¹", "Radiance", 1.0), ("kW/(cm2 sr)", "Radiance", 1e7), (b"W / (m2 sr)", "Radiance", 1.0),
])
def test_units_are_read_as_written(text, quantity, to_si):
    unit = units.parse(text)
    assert unit.quantity == quantity
    assert unit.to_si == pytest.approx(to_si, rel=1e-12)


@pytest.mark.parametrize("text", ["", None, 3.0, "V", "w/m2", "W/sr", "W/m3", "W/m", "J/m2", "W/m2/m2", "W W/m2", "sr/W", "W m2", "W/m-2", "counts"])
def test_what_is_not_a_power_radiance_or_brightness_is_refused(text):
    with pytest.raises(ValueError, match="Power, Radiance, Brightness"):
        units.parse(text)


def test_the_label_says_the_quantity_once():
    assert units.parse("W/(m2 sr)").label == "W/(m2 sr) (Radiance)"
    assert units.parse("radiance").label == "Radiance"
    assert units.parse("W / (m2 sr)").same_as(units.parse("Radiance")) and not units.parse("kW/m2").same_as(units.parse("W/m2"))


def test_factors_between_the_three_quantities():
    etendue = np.array([1.0e-8, 4.0e-8])
    assert units.factor(units.parse("W/m2"), "Brightness") == 1.0
    assert units.factor(units.parse("W/(m2 sr)"), "Brightness") == pytest.approx(FOUR_PI)
    assert units.factor(units.parse("kW/m2"), "Radiance") == pytest.approx(1e3 / FOUR_PI)
    assert units.factor(units.parse("kW"), "Power") == 1e3
    np.testing.assert_allclose(units.factor(units.parse("mW"), "Brightness", etendue), 1e-3 * FOUR_PI / etendue)
    np.testing.assert_allclose(units.factor(units.parse("W"), "Radiance", etendue), 1.0 / etendue)
    np.testing.assert_allclose(units.factor(units.parse("W/cm2"), "Power", etendue), 1e4 * etendue / FOUR_PI)
    np.testing.assert_allclose(units.factor(units.parse("Radiance"), "Power", etendue), etendue)
    # there and back
    there = units.factor(units.parse("W"), "Brightness", etendue)
    np.testing.assert_allclose(there * units.factor(units.parse("W/m2"), "Power", etendue), 1.0)


def test_a_power_needs_the_etendue():
    assert units.needs_etendue(units.parse("W"), "Brightness") and units.needs_etendue(units.parse("W/m2"), "Power")
    assert not units.needs_etendue(units.parse("W"), "Power") and not units.needs_etendue(units.parse("W/(m2 sr)"), "Brightness")
    with pytest.raises(ValueError, match="etendue"):
        units.factor(units.parse("W"), "Brightness")
    with pytest.raises(ValueError, match="units must be one of"):
        units.factor(units.parse("W"), "Luminance")


# ---------------------------------------------------------------------------
# The run config
# ---------------------------------------------------------------------------


def test_the_run_config_takes_the_unit_for_the_run_and_for_a_camera():
    assert RunConfig.from_dict(BASE).data_units is None  # not given: the files are taken as they are, as before
    assert RunConfig.from_dict({**BASE, "data_units": "W/(m2 sr)"}).data_units == "W/(m2 sr)"
    cfg = RunConfig.from_dict({**BASE, "BOLOMETERS": {"A": {"dataFileName": "a.h5", "data_units": "kW/m2"}}})
    assert cfg.BOLOMETERS["A"]["data_units"] == "kW/m2"


def test_a_unit_the_program_cannot_read_is_refused_with_the_key_named():
    with pytest.raises(ValueError, match=r"^data_units: .*'V/m2'"):
        RunConfig.from_dict({**BASE, "data_units": "V/m2"})
    with pytest.raises(ValueError, match=r"^BOLOMETERS\.A\.data_units: .*'volts'"):
        RunConfig.from_dict({**BASE, "BOLOMETERS": {"A": {"dataFileName": "a.h5", "data_units": "volts"}}})
    with pytest.raises(ValueError, match=r"unknown key\(s\) \['units'\].*data_units"):
        RunConfig.from_dict({**BASE, "BOLOMETERS": {"A": {"dataFileName": "a.h5", "units": "W/m2"}}})


def test_the_starter_run_config_states_its_unit():
    assert RunConfig.from_dict(yaml.safe_load(RUN_TEMPLATE)).data_units == "W/m2"


# ---------------------------------------------------------------------------
# Loading: the data arrive in the unit of the models
# ---------------------------------------------------------------------------


def rewrite(root, by=None, label=None, errors=None, cams=CAMS):
    """Multiply the saved signals by by(camera) (a number, or one per channel), and add the file's own label and errors."""
    for cam in cams:
        with h5py.File(root / "measurements" / "MOCK" / "1" / f"{cam}.h5", "a") as f:
            if by is not None:
                factor = np.asarray(by(cam), dtype=float)
                f["DATA_CALIBRATED"][...] = f["DATA_CALIBRATED"][...] * (factor if factor.ndim == 0 else factor[:, None])
            if errors is not None:
                f.create_dataset("DATA_CALIBRATED_ERROR", data=np.full(f["DATA_CALIBRATED"].shape, errors, dtype=float))
            if label is not None:
                f.create_dataset("DATA_CALIBRATED_UNITS", data=label)


def observed(e, key="DATA_CALIBRATED"):
    return {cam: np.asarray(e.data["observed"][cam][key], dtype=float) for cam in CAMS}


def library(root, **config):
    """A library workspace (radDists in Brightness) whose data files hold a brightness in W/m2."""
    root.mkdir(exist_ok=True)
    return write_workspace(root, tstart=10.0, miscal=ONE, **config)


def test_without_the_key_the_numbers_are_left_alone(tmp_path):
    run_config = library(tmp_path)
    with h5py.File(tmp_path / "measurements/MOCK/1/POL_A.h5") as f:
        saved = f["DATA_CALIBRATED"][...]
    e = Emis3D(runConfigName=str(run_config))
    np.testing.assert_array_equal(observed(e)["POL_A"], saved)
    assert e.data_units["POL_A"] == {"declared": None, "file_label": None, "units": "Brightness", "factor": None}


@pytest.mark.parametrize("unit, in_file", [("W/m2", 1.0), ("Brightness", 1.0), ("W/(m2 sr)", 1.0 / FOUR_PI), ("Radiance", 1.0 / FOUR_PI),
                                           ("kW/m2", 1.0e-3), ("W/cm2", 1.0e-4), ("mW/(cm2 sr)", 0.1 / FOUR_PI)])
def test_files_in_another_unit_load_as_the_same_brightness(tmp_path, unit, in_file):
    reference = observed(Emis3D(runConfigName=str(library(tmp_path / "ref"))))
    reference_error = 2.5

    run_config = library(tmp_path / "other", data_units=unit)
    rewrite(tmp_path / "other", by=lambda cam: in_file, errors=reference_error * in_file)
    e = Emis3D(runConfigName=str(run_config))
    for cam in CAMS:
        np.testing.assert_allclose(observed(e)[cam], reference[cam], rtol=1e-12)
        np.testing.assert_allclose(observed(e, "DATA_CALIBRATED_ERROR")[cam], reference_error, rtol=1e-12)  # the errors with the data
        assert e.data_units[cam]["declared"] == unit and e.data_units[cam]["factor"] == pytest.approx(1.0 / in_file)


def test_a_cameras_own_unit_replaces_the_runs(tmp_path):
    reference = observed(Emis3D(runConfigName=str(library(tmp_path / "ref"))))
    bolos = {c: {"dataFileName": f"1/{c}.h5"} for c in CAMS}
    bolos["SKEW"]["data_units"] = "W/(m2 sr)"  # one camera saved as a radiance, the others in kW/m2
    run_config = library(tmp_path / "mixed", data_units="kW/m2", BOLOMETERS=bolos)
    rewrite(tmp_path / "mixed", by=lambda cam: 1.0 / FOUR_PI if cam == "SKEW" else 1.0e-3)
    e = Emis3D(runConfigName=str(run_config))
    for cam in CAMS:
        np.testing.assert_allclose(observed(e)[cam], reference[cam], rtol=1e-12)
    assert e.data_units["SKEW"]["declared"] == "W/(m2 sr)" and e.data_units["POL_A"]["declared"] == "kW/m2"


def test_the_scaling_factor_still_multiplies(tmp_path):
    reference = observed(Emis3D(runConfigName=str(library(tmp_path / "ref"))))
    run_config = library(tmp_path / "scaled", data_units="W/(m2 sr)", scaling={"POL_B": 2.0})
    rewrite(tmp_path / "scaled", by=lambda cam: 1.0 / FOUR_PI)
    got = observed(Emis3D(runConfigName=str(run_config)))
    np.testing.assert_allclose(got["POL_B"], 2.0 * reference["POL_B"], rtol=1e-12)
    np.testing.assert_allclose(got["POL_A"], reference["POL_A"], rtol=1e-12)


def test_the_library_in_radiance_gets_its_data_in_radiance(tmp_path):
    run_config = library(tmp_path, data_units="W/m2")
    with h5py.File(tmp_path / "measurements/MOCK/1/POL_C.h5") as f:
        saved = f["DATA_CALIBRATED"][...]
    for path in (tmp_path / "raddists/MOCK/ring").glob("*.json"):  # the same library, made in radiance
        path.write_text(path.read_text().replace('"units": "Brightness"', '"units": "Radiance"').replace('"Brightness', '"Radiance'))
    e = Emis3D(runConfigName=str(run_config))
    assert e._model_units() == "Radiance"
    np.testing.assert_allclose(observed(e)["POL_C"], saved / FOUR_PI, rtol=1e-12)


def test_the_library_solver_cannot_turn_a_power_into_a_brightness(tmp_path):
    with pytest.raises(ValueError, match="POL_A: converting its data from W \\(Power\\) to Brightness takes each channel's etendue.*solver: parametric"):
        Emis3D(runConfigName=str(library(tmp_path, data_units="W")))


def test_a_library_in_several_units_has_no_unit_to_convert_to(tmp_path):
    run_config = library(tmp_path / "given", data_units="W/m2")
    first = sorted((tmp_path / "given/raddists/MOCK/ring").glob("*.json"))[0]
    first.write_text(first.read_text().replace('"units": "Brightness"', '"units": "Radiance"').replace('"Brightness', '"Radiance'))
    with pytest.raises(ValueError, match="not all in the same unit"):
        Emis3D(runConfigName=str(run_config))


# ---------------------------------------------------------------------------
# The parametric solver: a brightness, and powers through the matrix's etendues
# ---------------------------------------------------------------------------


def test_powers_become_brightnesses_through_each_channels_etendue(tmp_path):
    reference = observed(Emis3D(runConfigName=str(parametric_workspace(tmp_path / "ref"))))

    run_config = parametric_workspace(tmp_path / "power", data_units="mW")
    ws = Workspace.resolve(workspace=tmp_path / "power", env={}, user_config=tmp_path / "none.yaml")
    G = cached_matrix(matrix_path(ws, "MOCK", "low"))
    etendue = dict(zip(G.channels, G.etendues, strict=True))

    def as_power(cam):  # what each foil would have read, in mW
        with h5py.File(tmp_path / "power/measurements/MOCK/1" / f"{cam}.h5") as f:
            tags = [t.decode() for t in f["channelOrder"][...]]
        return 1.0e3 * np.array([etendue[t] for t in tags]) / FOUR_PI

    rewrite(tmp_path / "power", by=as_power)
    e = Emis3D(runConfigName=str(run_config))
    for cam in CAMS:
        np.testing.assert_allclose(observed(e)[cam], reference[cam], rtol=1e-10)
        assert np.shape(e.data_units[cam]["factor"]) == (reference[cam].shape[0],)  # one factor per channel


def test_a_channel_without_an_etendue_cannot_be_used(tmp_path):
    run_config = parametric_workspace(tmp_path, data_units="W")
    with h5py.File(tmp_path / "measurements/MOCK/1/POL_A.h5", "a") as f:
        tags = f["channelOrder"][...]
        del f["channelOrder"]
        f.create_dataset("channelOrder", data=[b"NOT_IN_THE_MATRIX", *tags[1:]])
    e = Emis3D(runConfigName=str(run_config))
    assert "NOT_IN_THE_MATRIX" in e.data["observed"]["POL_A"]["badChannels"]
    assert np.isnan(observed(e)["POL_A"][0]).all() and np.isfinite(observed(e)["POL_A"][1:]).all()


def test_the_fit_no_longer_depends_on_the_unit_of_the_files(tmp_path):
    def total_power(root, radiance_files, **config):
        run_config = parametric_workspace(root, **config)
        if radiance_files:
            rewrite(root, by=lambda cam: 1.0 / FOUR_PI, label="W / (m2 sr)")
        e = run(run_config, workspace=root, workers=1, times=[10.0], plots=False, save=False, progress=False)
        return e.bestFits[10.0]["radiation_distribution"]["quantities"]["total_power"]

    brightness = total_power(tmp_path / "a", False, data_units="W/m2")
    radiance = total_power(tmp_path / "b", True, data_units="W/(m2 sr)")
    unstated = total_power(tmp_path / "c", True)  # as it was: the file's numbers taken as W/m2
    assert radiance == pytest.approx(brightness, rel=1e-6)
    assert unstated == pytest.approx(brightness / FOUR_PI, rel=1e-3)


# ---------------------------------------------------------------------------
# The file's own label (the DIII-D saver writes DATA_CALIBRATED_UNITS)
# ---------------------------------------------------------------------------


def warnings_of(caplog):
    return [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING and "says its data are in" in r.getMessage()]


def test_a_label_that_differs_from_the_models_is_warned_about_when_the_config_is_silent(tmp_path, caplog):
    run_config = library(tmp_path)
    rewrite(tmp_path, label="W / (m2 sr)")
    with h5py.File(tmp_path / "measurements/MOCK/1/POL_A.h5") as f:
        saved = f["DATA_CALIBRATED"][...]
    with caplog.at_level(logging.WARNING, logger="emis3d"):
        e = Emis3D(runConfigName=str(run_config))
    said = warnings_of(caplog)
    assert len(said) == len(CAMS)
    assert "POL_A: POL_A.h5 says its data are in W / (m2 sr) (Radiance), but they are read as Brightness [W/m2]" in said[0]
    assert "a factor of 12.57 in the radiated power" in said[0] and "data_units: 'W / (m2 sr)'" in said[0]
    np.testing.assert_array_equal(observed(e)["POL_A"], saved)  # said, not done: the run config is where the unit is given
    assert e.data_units["POL_A"]["file_label"] == "W / (m2 sr)"


def test_a_label_that_agrees_is_silent(tmp_path, caplog):
    run_config = library(tmp_path / "silent")
    rewrite(tmp_path / "silent", label="W/m2")
    given = library(tmp_path / "given", data_units="Radiance")
    rewrite(tmp_path / "given", label="W / (m2 sr)")
    unreadable = library(tmp_path / "unreadable")
    rewrite(tmp_path / "unreadable", label="calibrated")
    with caplog.at_level(logging.WARNING, logger="emis3d"):
        Emis3D(runConfigName=str(run_config))
        Emis3D(runConfigName=str(given))
        Emis3D(runConfigName=str(unreadable))
    assert warnings_of(caplog) == []


def test_the_run_config_wins_over_the_label_and_says_so(tmp_path, caplog):
    run_config = library(tmp_path, data_units="kW/m2")
    rewrite(tmp_path, label="W / (m2 sr)", cams=["WRAP"])
    with caplog.at_level(logging.WARNING, logger="emis3d"):
        e = Emis3D(runConfigName=str(run_config))
    assert warnings_of(caplog) == ["WRAP: WRAP.h5 says its data are in W / (m2 sr) (Radiance); the run config says kW/m2 (Brightness), which is used"]
    assert e.data_units["WRAP"]["factor"] == 1.0e3


def test_a_worker_does_not_repeat_what_the_run_said(tmp_path, caplog, monkeypatch):
    run_config = library(tmp_path)
    rewrite(tmp_path, label="W / (m2 sr)")
    monkeypatch.setattr(Emis3D, "warn_data_units", False)  # as pipeline._init_time_worker sets it in its own process
    with caplog.at_level(logging.WARNING, logger="emis3d"):
        Emis3D(runConfigName=str(run_config))
    assert warnings_of(caplog) == []


# ---------------------------------------------------------------------------
# What a run records, and what `emis3d check` reports
# ---------------------------------------------------------------------------


def test_the_results_say_what_the_power_is_in(tmp_path):
    stated = Emis3D(runConfigName=str(library(tmp_path / "stated", data_units="W/m2")))
    assert stated.units_summary() == {"signals": "Brightness [W/m2]", "total_power": "W", "data_units": {c: "W/m2" for c in CAMS}, "file_labels": {}}
    assert summary(stated)["units"]["total_power"] == "W"

    bolos = {c: {"dataFileName": f"1/{c}.h5"} for c in CAMS}
    bolos["POL_A"]["data_units"] = "W/m2"
    partly = Emis3D(runConfigName=str(library(tmp_path / "partly", BOLOMETERS=bolos)))
    said = partly.units_summary()
    assert said["total_power"] == "W if the files of POL_B, POL_C, SKEW, WRAP are in W/m2 (data_units is not given for them)"
    assert said["data_units"]["POL_A"] == "W/m2" and said["data_units"]["WRAP"] is None


def messages(run_config, level):
    return [f.message for f in check(run_config) if f.level == level and ("data_units" in f.message or "data in" in f.message or "says its data" in f.message)]


def test_check_asks_for_the_unit_when_it_is_not_given(tmp_path):
    run_config = library(tmp_path)
    rewrite(tmp_path, label="W / (m2 sr)", cams=["SKEW"])
    said = messages(run_config, "warning")
    assert len(said) == 1
    assert said[0].startswith("data_units is not given for POL_A, POL_B, POL_C, SKEW (SKEW.h5 says W / (m2 sr) (Radiance)), WRAP: the files are read as the unit the library's radDists were made in")


def test_check_reports_the_unit_and_a_label_that_disagrees(tmp_path):
    run_config = library(tmp_path, data_units="W/m2")
    rewrite(tmp_path, label="W / (m2 sr)", cams=["SKEW"])
    rewrite(tmp_path, label="W/m2", cams=["WRAP"])
    assert messages(run_config, "warning") == ["SKEW: SKEW.h5 says its data are in W / (m2 sr) (Radiance); the run config says W/m2 (Brightness), which is used"]
    assert messages(run_config, "ok") == [f"{c}: data in W/m2 (Brightness)" for c in CAMS if c != "SKEW"]


def test_the_times_axis_is_untouched(tmp_path):
    e = Emis3D(runConfigName=str(library(tmp_path, data_units="kW/m2")))
    np.testing.assert_array_equal(np.asarray(e.data["observed"]["POL_A"]["TIME"]), TIMES)
