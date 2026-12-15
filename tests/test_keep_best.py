"""
tests/test_keep_best.py

keep_best in the run config (or `emis3d run --best N`) keeps the N best fits
of each time, not only the best: the others are saved with it
(bestFits[t]["next_best"]), each has a figure of its own and one figure
compares them. With solver: parametric they are the fitted models, each
through the pipeline as the best is; with solver: library the best radDists.
The best fit itself is what it is without the option.
"""

import json
import logging
from types import SimpleNamespace

import dill
import numpy as np
import pytest

import emis3d.pipeline as pipeline
from emis3d.cli import main
from emis3d.emis3D import Emis3D
from emis3d.parametric import ParametricResult
from emis3d.pipeline import run
from emis3d.results import time_summary
from emis3d.run_config import RunConfig
from test_parallel_times import PARAMETRIC, numbers, parametric_workspace
from test_parametric import RUN as MINIMAL

T = 10.0
RUN = {**MINIMAL, "radDistDirectories_LocIndependent": ["rings"]}
TWO_MODELS = {**PARAMETRIC, "models": ["ring", "tube"]}


def bare(**info):
    """An Emis3D object with settings and nothing else."""
    e = Emis3D(initialize=False)
    e.info = {"tokamakName": "MOCK", "shot": 1, "scale_def": "exponential", "error_definition": "floor_relative", "fit_method": "least_squares", **info}
    e.config = None
    return e


def library_fit(aic, chisqr=20.0, ndata=10, nvarys=2):
    return SimpleNamespace(aic=aic, chisqr=chisqr, ndata=ndata, nvarys=nvarys)


def parametric_result(model, aic, chi2=30.0, n_params=5):
    return ParametricResult(model=model, values={"a": 1.0}, stderr={}, chi2=chi2, n_data=10, aic=aic, n_params=n_params)


# ---------------------------------------------------------------------------
# The setting
# ---------------------------------------------------------------------------

def test_keep_best_is_one_unless_set():
    assert RunConfig.from_dict(RUN).keep_best == 1
    assert RunConfig.from_dict({**RUN, "keep_best": 10}).keep_best == 10
    assert bare()._keep_best() == 1 and bare(keep_best=4)._keep_best() == 4


@pytest.mark.parametrize("value", [0, -2, 2.5, "ten", True])
def test_keep_best_must_be_a_whole_number_of_fits(value):
    with pytest.raises(ValueError, match="keep_best must be a whole number >= 1"):
        RunConfig.from_dict({**RUN, "keep_best": value})


def test_run_takes_it_over_the_run_config_and_gives_it_to_its_workers(monkeypatch):
    made = []

    class Fake:
        def __init__(self, runConfigName=None, workspace=None):
            self.info = {"keep_best": 1}
            made.append(self)

        def _perform_fits(self, evalTime=None, cleanup=None, after_each=None):
            pass

        def close(self):
            pass

    monkeypatch.setattr("emis3d.emis3D.Emis3D", Fake)
    run("run.yaml", plots=False, save=False)
    run("run.yaml", plots=False, save=False, keep_best=7)
    assert [e.info["keep_best"] for e in made] == [1, 7]
    assert pipeline._worker_settings(made[1]) == {"keep_best": 7}               # the workers read the run config themselves
    with pytest.raises(ValueError, match="keep_best must be >= 1"):
        run("run.yaml", plots=False, save=False, keep_best=0)


def test_the_run_command_has_best(monkeypatch, capsys):
    seen = {}

    def fake_run(config, **kwargs):
        seen.update(kwargs)
        return SimpleNamespace(bestFits={}, _results_dir=lambda: "results")

    monkeypatch.setattr(pipeline, "run", fake_run)
    assert main(["run", "run.yaml", "--times", "10", "--best", "10"]) == 0
    assert seen["keep_best"] == 10 and seen["times"] == [10.0]
    assert main(["run", "run.yaml"]) == 0 and seen["keep_best"] is None       # the run config's own


# ---------------------------------------------------------------------------
# Which fits are kept, and in what order
# ---------------------------------------------------------------------------

def test_the_library_fits_kept_are_the_next_by_score(monkeypatch):
    e = bare(keep_best=4)
    scores = [5.0, 1.0, np.inf, 3.0, 2.0, 4.0]                                # fit 2 failed
    e.fits = {T: {i: ({"fit": library_fit(s)} if np.isfinite(s) else {}) for i, s in enumerate(scores)}}
    e.fits[T]["scores"] = np.array(scores)
    e.bestFits = {T: {**e.fits[T][1], "bestFitID": 1}}
    best = e.bestFits[T]
    arranged = []

    def arrange(evalTime, fitID=None, announce=True):
        arranged.append((fitID, announce))
        e.bestFits[evalTime] = e.fits[evalTime][fitID]

    monkeypatch.setattr(e, "_post_process_fit_arrangement", arrange)
    monkeypatch.setattr(e, "_post_process_bolo_locations", lambda t: None)
    monkeypatch.setattr(e, "_post_process_calculations", lambda t: None)
    kept = e._next_best_library(T, 4)
    assert arranged == [(4, False), (3, False), (5, False)]                     # the next three, none announced as the best
    assert [entry["rank"] for entry in kept] == [2, 3, 4] and [entry["fit"].aic for entry in kept] == [2.0, 3.0, 4.0]
    assert e.bestFits[T] is best                                                # the best fit is back in its place
    assert len(e._next_best_library(T, 50)) == 4                                # no more than there are, the failed one left out


def test_the_library_best_fit_is_put_back_when_one_of_the_others_fails(monkeypatch):
    e = bare()
    e.fits = {T: {0: {"fit": library_fit(1.0)}, 1: {"fit": library_fit(2.0)}, "scores": np.array([1.0, 2.0])}}
    e.bestFits = {T: {**e.fits[T][0], "bestFitID": 0}}
    best = e.bestFits[T]

    def arrange(evalTime, fitID=None, announce=True):
        e.bestFits[evalTime] = e.fits[evalTime][fitID]
        raise RuntimeError("no radDist")

    monkeypatch.setattr(e, "_post_process_fit_arrangement", arrange)
    with pytest.raises(RuntimeError, match="no radDist"):
        e._next_best_library(T, 2)
    assert e.bestFits[T] is best


def test_the_parametric_models_are_evaluated_in_turn_and_the_best_adopted_again(monkeypatch, caplog):
    e = bare()
    results = [parametric_result("ring", 12.0), parametric_result("tube", 10.0), parametric_result("shell", 30.0), parametric_result("helical", 20.0)]
    e._parametric_adopted = {T: ("setup", results, "tube")}
    e.bestFits = {}
    adopted, state = [], {}

    def adopt(evalTime, setup, res, winner=None, announce=True):
        assert setup == "setup" and res is results
        adopted.append((winner, announce))
        state["model"] = winner

    def evaluate(evalTime, announce=True):
        assert not announce
        if state["model"] == "helical":
            raise ValueError("no mapping")
        e.bestFits[evalTime] = {"parametric": next(r for r in results if r.model == state["model"])}

    monkeypatch.setattr(e, "_adopt_parametric", adopt)
    monkeypatch.setattr(e, "_evaluate", evaluate)
    with caplog.at_level(logging.WARNING, logger="emis3d"):
        kept = e._next_best_parametric(T, 10)
    assert adopted == [("ring", False), ("helical", False), ("shell", False), ("tube", False)]   # by AIC after the winner, which is adopted again last
    assert [(entry["rank"], entry["parametric"].model) for entry in kept] == [(2, "ring"), (3, "shell")]
    assert "The helical model at t=10.0 is not among the fits kept: it could not be evaluated (ValueError: no mapping)" in caplog.text
    assert T not in e.bestFits                                                  # left for the best model's own evaluation

    adopted.clear()
    assert [entry["parametric"].model for entry in e._next_best_parametric(T, 2)] == ["ring"]
    assert adopted == [("ring", False), ("tube", False)]

    e._parametric_adopted[T] = ("setup", results, "shell")                      # a winner that is not the lowest AIC (the joint fit's choice)
    assert [entry["parametric"].model for entry in e._next_best_parametric(T, 3)] == ["tube", "ring"]
    assert adopted[-1] == ("shell", False)


def test_ranking_rows_and_table():
    e = bare()
    second = {"parametric": parametric_result("helical_psi", 112.5, chi2=45.0, n_params=7), "at_bounds": ["psi_width at its upper bound 0.4"]}
    e.bestFits = {T: {"parametric": parametric_result("ring", 100.0, chi2=30.0, n_params=8), "fit": library_fit(55.0), "next_best": [second]}}
    rows = e.ranking(T)
    assert [(r["rank"], r["label"], r["chi2_per_n"], r["aic"], r["delta_aic"], r["n_params"]) for r in rows] == [
        (1, "ring", 3.0, 100.0, 0.0, 8), (2, "helical_psi", 4.5, 112.5, 12.5, 7)]   # a parametric model's own AIC, not that of its amplitude fit
    assert rows[1]["at_bounds"] and not rows[0]["at_bounds"]
    table = e.ranking_table(T).splitlines()
    assert table[0].split() == ["#", "fit", "chi2/N", "AIC", "dAIC", "k"]
    assert table[1].split() == ["1", "ring", "3.00", "100.0", "0.0", "8"]
    assert table[2].split() == ["2", "helical_psi", "4.50", "112.5", "12.5", "7", "!", "at", "bounds"]

    e.bestFits = {T: {"fit": library_fit(10.0), "radDistInfo": {"radDistPath": "/lib/ring_a/R_1.7_z_0.2.h5"},
                      "next_best": [{"fit": library_fit(13.0, chisqr=40.0), "radDistInfo": {"distType": "Helical"}}]}}
    assert [(r["label"], r["delta_aic"], r["chi2_per_n"]) for r in e.ranking(T)] == [("ring_a/R_1.7_z_0.2", 0.0, 2.0), ("Helical", 3.0, 4.0)]
    e.bestFits = {T: {"fit": library_fit(10.0), "radDistInfo": {"distType": "ElongatedRing"}}}
    assert len(e.kept_fits(T)) == 1 and len(e.ranking(T)) == 1                 # without keep_best: the best alone


# ---------------------------------------------------------------------------
# The figures and the saved numbers
# ---------------------------------------------------------------------------

def test_each_kept_fit_has_a_figure_and_one_compares_them(monkeypatch):
    e = bare()
    best = {"name": "best", "next_best": [{"name": "second", "rank": 2}, {"name": "third", "rank": 3}]}
    e.bestFits = {T: best, 11.0: {"name": "alone"}}
    drawn = []
    monkeypatch.setattr(e, "_plot_bestFit_one", lambda t, save=False, **kwargs: drawn.append((t, e.bestFits[t]["name"], save, sorted(kwargs))))
    monkeypatch.setattr(e, "_plot_kept_fits", lambda t, save=False, tokamaks=None: drawn.append((t, "compared", save, e.bestFits[t]["name"])))
    e._plot_bestFit(save=True)
    assert drawn == [(T, "best", True, ["tokamaks"]), (T, "second", True, ["tokamaks"]), (T, "third", True, ["tokamaks"]), (T, "compared", True, "best"),
                     (11.0, "alone", True, [])]                                 # a time with the best alone is drawn as it always was
    assert e.bestFits[T] is best


def test_a_kept_fit_is_put_back_when_its_figure_fails(monkeypatch):
    e = bare()
    best = {"next_best": [{"rank": 2}]}
    e.bestFits = {T: best}

    def draw(t, save=False, **kwargs):
        if e.bestFits[t] is not best:
            raise RuntimeError("no wall")

    monkeypatch.setattr(e, "_plot_bestFit_one", draw)
    with pytest.raises(RuntimeError, match="no wall"):
        e._plot_bestFit(save=True)
    assert e.bestFits[T] is best


def test_the_title_says_which_of_the_kept_fits_it_is():
    e = bare()
    entry = {"parametric": parametric_result("helical_psi", 112.5), "parametric_models": [1, 2, 3], "fit": library_fit(60.0)}
    e.bestFits = {T: entry}
    first = e._figure_title(T).splitlines()
    assert "best radDist: helical_psi model (parametric, 3 compared)" in first[0]
    assert first[1].endswith("AIC = 112.5")                                     # the AIC the models are ranked by
    entry.update(rank=3, kept=10, delta_aic=12.5)
    assert "fit 3 of the 10 kept (ΔAIC = +12.5 from the best): helical_psi model" in e._figure_title(T).splitlines()[0]
    entry.update(rank=1, delta_aic=0.0)
    assert "best of the 10 fits kept: helical_psi model" in e._figure_title(T).splitlines()[0]


def test_the_summary_lists_the_next_best_in_the_same_form():
    fit = SimpleNamespace(chisqr=20.0, redchi=2.5, aic=10.0, bic=11.0, ndata=10, nvarys=2, params={})
    second = {"fit": SimpleNamespace(**{**vars(fit), "aic": 14.0}), "radDistInfo": {"distType": "Helical"}, "rank": 2, "delta_aic": 4.0,
              "radiation_distribution": {"toroidal_peaking_factor": 3.0}}
    emis = SimpleNamespace(bestFits={T: {"fit": fit, "radDistInfo": {"distType": "ElongatedRing"}, "rank": 1, "delta_aic": 0.0, "next_best": [second]}})
    out = time_summary(emis, T)
    assert out["rank"] == 1 and out["raddist"]["distType"] == "ElongatedRing"
    nxt = out["next_best"]
    assert len(nxt) == 1 and nxt[0]["rank"] == 2 and nxt[0]["delta_aic"] == 4.0
    assert nxt[0]["raddist"]["distType"] == "Helical" and nxt[0]["fit"]["aic"] == 14.0 and nxt[0]["tpf"] == 3.0
    assert "next_best" not in nxt[0] and nxt[0]["time"] == T
    del emis.bestFits[T]["next_best"], emis.bestFits[T]["rank"]
    assert "next_best" not in time_summary(emis, T) and "rank" not in time_summary(emis, T)   # a run without keep_best: as before


# ---------------------------------------------------------------------------
# A parametric run, start to finish
# ---------------------------------------------------------------------------

def one_time(root, **config):
    return parametric_workspace(root, parametric=TWO_MODELS, tstart=T, tend=T, Nt=1, **config)


def test_a_parametric_run_keeps_its_models_and_its_best_fit_is_unchanged(tmp_path, capsys):
    alone = run(one_time(tmp_path / "alone"), workspace=tmp_path / "alone", plots=False, save=False)
    assert "next_best" not in alone.bestFits[T] and "rank" not in alone.bestFits[T]
    capsys.readouterr()

    e = run(one_time(tmp_path / "kept", keep_best=10), workspace=tmp_path / "kept", plots=False)
    out = capsys.readouterr().out
    assert out.count("Best Fit") == 1                                           # the others are not reported as the best
    best = e.bestFits[T]

    # --- the best fit is the one a run without keep_best finds, to the last digit
    a, b = numbers(alone)[T], numbers(e)[T]
    assert a[0] == b[0] and a[1] == b[1] and a[2] == b[2] and np.array_equal(a[3], b[3]) and a[4] == b[4] and a[5] == b[5]

    # --- the other model, evaluated as the best is
    kept = e.kept_fits(T)
    assert len(kept) == 2 and [entry["rank"] for entry in kept] == [1, 2] and all(entry["kept"] == 2 for entry in kept)
    models = [entry["parametric"].model for entry in kept]
    assert sorted(models) == ["ring", "tube"] and models == [r.model for r in best["parametric_models"]]   # in the order of their AIC
    other = best["next_best"][0]
    assert other["delta_aic"] == pytest.approx(other["parametric"].aic - best["parametric"].aic) and other["delta_aic"] >= 0 == best["delta_aic"]
    for key in ("fit", "synthData", "radDist", "radDistInfo", "radiation_distribution", "ranges", "synthetic_dict"):
        assert key in other, key
    assert other["radDistInfo"]["parametric"]["model"] == other["parametric"].model
    assert other["radDist"] is not best["radDist"]
    signals = {name: np.concatenate([np.asarray(v, dtype=float) for v in entry["synthData"][next(iter(entry["synthData"]))].values()]) for name, entry in zip(models, kept, strict=True)}
    assert signals[models[0]].shape == signals[models[1]].shape and not np.allclose(signals[models[0]], signals[models[1]])   # each its own model signals
    assert other["radiation_distribution"]["toroidal_peaking_factor"] > 1.0

    # --- saved as the best fits are, and as plain numbers
    files = list((tmp_path / "kept").rglob("1_bestFits_*.dill"))
    assert len(files) == 1
    with open(files[0], "rb") as f:
        saved = dill.load(f)["bestFits"][T]
    assert [entry["parametric"].model for entry in saved["next_best"]] == models[1:] and saved["next_best"][0]["rank"] == 2
    result = json.loads(files[0].with_suffix(".json").read_text())["results"][0]
    assert result["rank"] == 1 and result["parametric"]["model"] == models[0]
    assert [(n["rank"], n["parametric"]["model"]) for n in result["next_best"]] == [(2, models[1])]
    assert result["next_best"][0]["cameras"].keys() == result["cameras"].keys() and "model" in result["next_best"][0]["cameras"]["POL_A"]
    assert result["next_best"][0]["delta_aic"] == pytest.approx(other["delta_aic"])


def test_worker_processes_keep_them_too(tmp_path):
    cfg = parametric_workspace(tmp_path, parametric=TWO_MODELS, tstart=9.5, tend=10.5, Nt=2)
    e = run(cfg, workspace=tmp_path, workers=2, plots=False, save=False, keep_best=2)   # not in the run config: run hands it to the workers
    assert sorted(e.bestFits) == [9.5, 10.5]
    for t in e.bestFits:
        assert [entry["rank"] for entry in e.kept_fits(t)] == [1, 2]
        assert sorted(entry["parametric"].model for entry in e.kept_fits(t)) == ["ring", "tube"]


# ---------------------------------------------------------------------------
# With the figures (ray tracing: pytest -m cherab)
# ---------------------------------------------------------------------------

@pytest.mark.cherab
def test_the_figures_of_a_parametric_run(tmp_path):
    e = run(one_time(tmp_path, keep_best=2), workspace=tmp_path, plots=True)
    second = e.bestFits[T]["next_best"][0]["parametric"].model
    assert sorted(p.name for p in tmp_path.rglob("images/*.png")) == ["1_10.0000.png", "1_10.0000_compared.png", f"1_10.0000_fit02_{second}.png"]

    # --- and again from the saved file alone, as an analysis script draws them
    reader = Emis3D(runConfigName=str(e.run_config_path), workspace=tmp_path)
    reader._load_bestFits(next(tmp_path.rglob("1_bestFits_*.dill")))
    reader._plot_bestFit(save=True)
    assert len(list(reader._results_dir().glob("images/*.png"))) == 3


@pytest.mark.cherab
def test_a_library_run_keeps_its_best_raddists(tmp_path, capsys):
    from emis3d.mock import selftest

    selftest(workdir=tmp_path, pixel_samples=20, verbose=False)
    cfg = tmp_path / "runs" / "selftest" / "run.yaml"
    before = set(tmp_path.rglob("images/*.png"))
    capsys.readouterr()                                                         # the self-test's own fit
    assert main(["run", str(cfg), "--times", "10.0", "--best", "3"]) == 0
    out = capsys.readouterr().out
    assert "the 3 best fits are kept" in out and out.count("Best Fit") == 1
    table = [line.split() for line in out.splitlines() if line.strip()[:1] in "123" and "dAIC" not in line and len(line.split()) >= 6][-3:]
    assert [row[0] for row in table] == ["1", "2", "3"] and float(table[0][4]) == 0.0 <= float(table[1][4]) <= float(table[2][4])
    new = sorted(p.name for p in set(tmp_path.rglob("images/*.png")) - before)
    assert len(new) == 4 and new[0].endswith("_10.0000.png") and new[1].endswith("_compared.png") and "_fit02_" in new[2] and "_fit03_" in new[3]

    results = sorted(tmp_path.rglob("*bestFits_10.0000.dill"))[-1]
    with open(results, "rb") as f:
        best = dill.load(f)["bestFits"][10.0]
    kept = [best, *best["next_best"]]
    scores = [entry["fit"].aic for entry in kept]
    assert len(kept) == 3 and scores == sorted(scores)
    assert "ranges" in best and all("ranges" not in entry for entry in best["next_best"])   # the ranges are the best fit's
    assert all("radiation_distribution" in entry and "radDist" in entry for entry in kept)
    paths = [entry["radDistInfo"]["radDistPath"] for entry in kept]
    assert len(set(paths)) == 3
