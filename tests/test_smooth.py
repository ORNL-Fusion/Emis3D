"""
tests/test_smooth.py

The times of a parametric run fitted together (parametric.smooth,
emis3d.smooth): the steps between neighbouring times, the sweeps on a toy
problem with two arrangements the data can hardly tell apart (a bad first
time, bad times in the middle, a real jump), and a run through Emis3D.
"""

import contextlib
import io

import numpy as np
import pytest

import emis3d.pipeline as pipeline
import emis3d.radDist as RD
from emis3d import smooth
from emis3d.parametric import ParametricFit, step_between, step_penalty, step_residuals, step_sizes
from emis3d.pipeline import run
from emis3d.run_config import RunConfig
from emis3d.workspace import Workspace, set_workspace
from test_parallel_times import PARAMETRIC, parametric_workspace
from test_parametric import BASE, RUN, TRUE, fabricate, synthetic_G


# ---------------------------------------------------------------------------
# Steps
# ---------------------------------------------------------------------------

def test_allowed_steps_are_fractions_of_the_ranges():
    bounds = {"spot_spray_s": (0.0, 2.0), "band_psi_center": (0.1, 1.1), "decay": (0.0, 2.5)}
    assert step_sizes(bounds, 0.1) == pytest.approx({"spot_spray_s": 0.2, "band_psi_center": 0.1, "decay": 0.25})
    by_name = step_sizes(bounds, 0.1, {"spray_s": 0.05, "decay": 0.2})          # a model's parameter, in whichever component
    assert by_name == pytest.approx({"spot_spray_s": 0.1, "band_psi_center": 0.1, "decay": 0.5})
    assert step_sizes(bounds, 0.1, {"spray_s": 0.05, "spot_spray_s": 0.5})["spot_spray_s"] == pytest.approx(1.0)   # the full name wins


def test_a_poloidal_angle_steps_the_short_way_round():
    full, part = {"band_theta_center": (-180.0, 180.0)}, {"band_theta_center": (0.0, 90.0)}
    assert step_between("band_theta_center", 170.0, -170.0, full) == pytest.approx(-20.0)
    assert step_between("band_theta_center", 80.0, 10.0, part) == pytest.approx(70.0)     # a narrowed range has real ends
    assert step_between("startR", 2.0, 1.5, {"startR": (1.0, 2.5)}) == pytest.approx(0.5)


def test_step_residuals_and_penalty():
    bounds, sigma = {"x": (0.0, 10.0), "y": (0.0, 1.0)}, {"x": 1.0, "y": 0.1}
    values, near = {"x": 3.0, "y": 0.5, "a": 7.0}, [{"x": 2.0, "y": 0.5}, {"x": 5.0, "y": 0.7}]
    assert step_residuals(values, near, sigma, bounds) == pytest.approx([1.0, 0.0, -2.0, -2.0])
    assert step_penalty(values, near, sigma, bounds) == pytest.approx(9.0)
    assert step_penalty(values, [], sigma, bounds) == 0.0
    assert step_penalty(values, [{"x": None, "y": 0.5}], sigma, bounds) == 0.0             # a value a neighbour does not have


@pytest.fixture(scope="module")
def ring(tmp_path_factory):
    """A ring on MOCK and a template to fit it with."""
    tmp = tmp_path_factory.mktemp("ws")
    set_workspace(Workspace.resolve(workspace=tmp, env={}, user_config=tmp / "none.yaml"))
    shape = {**BASE, "distType": "ElongatedRing", "eqFileName": None}
    with contextlib.redirect_stdout(io.StringIO()):
        truth = RD.ElongatedRing(startR=TRUE["startR"], startZ=TRUE["startZ"], config={**shape, "sigma_R": TRUE["sigma_R"], "sigma_z": TRUE["sigma_z"],
                                                                                    "rotationAngle": TRUE["rotationAngle"]})
        template = RD.ElongatedRing(startR=1.9, startZ=0.0, config={**shape, "sigma_R": 0.1, "sigma_z": 0.1, "rotationAngle": 0.0})
    yield truth, template
    set_workspace(None)


def test_refine_is_pulled_towards_its_neighbours(ring):
    truth, template = ring
    G = synthetic_G(truth)
    fit = ParametricFit("ring", template, [G], fabricate(G, truth)[0], "exponential", 225.0, bounds={"rotationAngle": (0, 90)})
    best, stage = fit.global_search(seed=0, maxiter=30)
    alone = fit.refine(G, best, stages=[stage])
    assert alone.penalty == 0.0 and alone.values["startR"] == pytest.approx(TRUE["startR"], abs=0.03) and len(alone.stages) == 2

    bounds = {n: tuple(fit.bounds[n]) for n in fit.names}
    neighbour = {**{n: alone.values[n] for n in fit.names}, "startR": alone.values["startR"] + 0.2}
    found = {}
    for step in (0.2, 0.02):
        sigma = step_sizes(bounds, step)
        res = fit.refine(G, alone.values, neighbours=[neighbour], sigma=sigma)
        found[step] = res
        assert alone.values["startR"] < res.values["startR"] < neighbour["startR"]             # between its data and its neighbour
        assert res.chi2 > alone.chi2 and res.penalty > 0                                       # chi2 is the data's alone ...
        assert res.chi2 + res.penalty == pytest.approx(float(res.fit.chisqr), rel=1e-9)        # ... and the steps are the rest
        assert res.penalty == pytest.approx(step_penalty(res.values, [neighbour], sigma, bounds))
        assert res.aic == pytest.approx(res.n_data * np.log(res.chi2 / res.n_data) + 2 * res.n_params)
    assert found[0.02].values["startR"] > found[0.2].values["startR"]                          # smaller steps pull harder


# ---------------------------------------------------------------------------
# The sweeps, on a toy problem: one parameter, two arrangements (A and B) at every time
# ---------------------------------------------------------------------------

class Toy:
    """
    chi2 at time k is the lower of two parabolas of width w: one at a[k], one
    at b[k] raised by delta[k] (how much worse B fits). The search "lands"
    where it is told to, as a global search does when delta is small; an
    update finds the minimum of chi2 + steps in the arrangement its start is in.
    """

    def __init__(self, a, b, delta, landed, step=0.05, w=0.1, models=("m",)):
        self.a, self.b, self.delta, self.landed, self.w, self.models = list(a), list(b), list(delta), landed, w, models
        self.bounds, self.sigma = {"p": (0.0, 10.0)}, {"p": step * 10.0}
        self.jobs: list = []

    def chi2(self, k, p, model="m"):
        scale, extra = (1.0, 0.0) if model == "m" else (3.0, 5.0)              # any other model fits worse
        return extra + scale * min(((p - self.a[k]) / self.w) ** 2, ((p - self.b[k]) / self.w) ** 2 + self.delta[k])

    def centre(self, k, p):
        return self.a[k] if ((p - self.a[k]) / self.w) ** 2 <= ((p - self.b[k]) / self.w) ** 2 + self.delta[k] else self.b[k]

    def run(self, kind, jobs):
        self.jobs.append((kind, len(jobs)))
        return [getattr(self, kind)(*job) for job in jobs]

    def search(self, t):
        k = int(t)
        p = self.a[k] if self.landed[k] == "A" else self.b[k]
        return {m: {"values": {"p": p}, "chi2": self.chi2(k, p, m), "aic": self.chi2(k, p, m), "n_data": 30, "n_params": 2,
                    "bounds": self.bounds, "sigma": self.sigma} for m in self.models}

    def update(self, t, model, current, neighbours, starts, level):
        k, s = int(t), self.sigma["p"]

        def total(p):
            return self.chi2(k, p, model) + sum(((p - q["p"]) / s) ** 2 for q in neighbours)

        best = ("current", current["p"])
        for label, start in starts.items():
            scale = 1.0 if model == "m" else 3.0
            weight = scale / self.w ** 2
            p = (self.centre(k, start["p"]) * weight + sum(q["p"] for q in neighbours) / s ** 2) / (weight + len(neighbours) / s ** 2)
            if total(p) < total(best[1]) - 1e-9:
                best = (label, p)
        p = best[1]
        return {"label": best[0], "values": {"p": p}, "chi2": self.chi2(k, p, model), "penalty": total(p) - self.chi2(k, p, model),
                "changed": best[0] != "current", "aic": self.chi2(k, p, model), "n_data": 30, "n_params": 2}

    def adopt(self, t, values, neighbours, winner, report):
        return (t, winner, values[winner]["p"])


def fit(toy, n, sweeps=20, fine=False, reach=None):
    said = []
    block = {"step": 0.05, "steps": {}, "sweeps": sweeps, **({"reach": reach} if reach else {})}
    out = smooth.fit_times([float(k) for k in range(n)], toy, block, fine, say=said.append)
    return out, [p for _, _, p in out["adopted"]], said


A = [2.0, 2.1, 2.2, 2.3, 2.4, 2.5]                                              # the arrangement that moves slowly, as it should
B = [8.0] * 6                                                                   # another the data fit almost as well


def test_a_bad_first_time_is_pulled_back_by_the_later_ones():
    toy = Toy(A, B, delta=[0.5] * 6, landed="BAAAAA")
    out, p, said = fit(toy, 6)
    assert p[0] == pytest.approx(A[0], abs=0.2)                                 # no longer at 8
    assert p == pytest.approx(A, abs=0.2)
    assert out["reports"][0.0]["origin"] == "later" and all(out["reports"][float(k)]["origin"] == "own" for k in range(1, 6))
    assert out["reports"][0.0]["chi2_alone"] == pytest.approx(0.5)              # what it had on its own, in the arrangement it left
    assert any("spread" in line for line in said) and any("sweep" in line for line in said)
    assert any("chosen: 1 of 6" in line for line in said)


def test_bad_times_in_the_middle_are_pulled_back_from_both_sides():
    out, p, _ = fit(Toy(A, B, delta=[0.5] * 6, landed="AABBAA"), 6)
    assert p == pytest.approx(A, abs=0.2)
    assert {out["reports"][2.0]["origin"], out["reports"][3.0]["origin"]} <= {"earlier", "later"}


def test_the_many_do_not_follow_the_few():
    out, p, _ = fit(Toy(A, B, delta=[0.5] * 6, landed="BBABBB"), 6)             # five of six landed in B, which fits worse everywhere
    assert p == pytest.approx(A, abs=0.2)                                       # the joint fit takes the better arrangement all along


def test_a_jump_the_data_ask_for_is_kept():
    here, there = A[:3] + B[3:], B[:3] + A[3:]                                  # from the fourth time on the data are at 8, clearly
    out, p, _ = fit(Toy(here, there, delta=[400.0] * 6, landed="AAAAAA"), 6)
    assert p == pytest.approx(here, abs=0.5)
    cost = {t: r["penalty"] for t, r in out["reports"].items()}
    assert min(cost[2.0], cost[3.0]) > 20 * max(cost[0.0], cost[5.0])           # the report shows where the jump is


@pytest.mark.parametrize("seed", range(8))
def test_the_objective_never_rises_and_the_sweeps_stop(seed):
    rng = np.random.default_rng(seed)
    n = 9
    toy = Toy(2.0 + np.cumsum(rng.normal(0, 0.1, n)), 8.0 + np.cumsum(rng.normal(0, 0.1, n)), rng.uniform(-2, 2, n), "".join(rng.choice(["A", "B"], n)))
    out, _, said = fit(toy, n, sweeps=50)
    history = out["history"]["m"]                                             # after the search, after choosing, after every sweep
    assert all(later <= earlier + 1e-9 for earlier, later in zip(history[:-1], history[1:], strict=True))
    assert not any("stopped after" in line for line in said)
    assert out["reports"][0.0]["converged"] and out["reports"][0.0]["sweeps"] < 50
    updates = [count for kind, count in toy.jobs if kind == "update"]
    assert updates[-2] + updates[-1] < n                                        # at the end only what a move touched is refitted


class Sloppy(Toy):
    """
    As a real fit with a poorly determined parameter: a local fit on a time's
    data alone ends somewhere along a flat valley, never twice on the same
    point (the allowed step is so small here that no two fits count as one
    arrangement).
    """

    def __init__(self, n):
        super().__init__(1.0 + 0.5 * np.arange(n), [9.5] * n, [50.0] * n, "A" * n, w=5.0, step=0.0005)
        self.rng = np.random.default_rng(1)
        self.spread = []

    def run(self, kind, jobs):
        if kind == "update" and jobs and not jobs[0][3]:                      # without neighbours: the spread stage
            self.spread.append(len(jobs))
            assert sum(self.spread) < 5000, "the spread stage is multiplying its own work"
        return super().run(kind, jobs)

    def update(self, t, model, current, neighbours, starts, level):
        res = super().update(t, model, current, neighbours, starts, level)
        if not neighbours:
            res["values"] = {"p": float(np.clip(current["p"] + self.rng.uniform(-0.4, 0.4), 0, 10))}
            res["changed"] = True
        return res


def test_an_arrangement_is_tried_once_at_each_time():
    # It used to be carried back the way it came as well; each return trip ended on a slightly different point,
    # counted as a new arrangement, and was sent out again: 10, 18, 30, 54, 95, 166, ... local fits per round,
    # doubling to no end with many times (a run of 40 never finished).
    n = 12
    toy = Sloppy(n)
    _, _, said = fit(toy, n, reach=n)
    assert toy.spread == list(range(2 * (n - 1), 0, -2))                       # each of the n arrangements one time further out, both ways
    assert sum(toy.spread) == n * (n - 1)
    assert any(f"at most {n * (n - 1)} local fits" in line for line in said)


def test_reach_limits_how_far_an_arrangement_is_carried():
    n = 12
    toy = Sloppy(n)
    _, _, said = fit(toy, n, reach=3)
    expected = sum(min(3, k) + min(3, n - 1 - k) for k in range(n))
    assert len(toy.spread) == 3 and sum(toy.spread) == expected == 60          # against 132 to every time
    assert any(f"at most {expected} local fits" in line for line in said)

    # --- what it costs: a good arrangement found at the last time only is of use where it is carried to
    landed = "BBBBBBBA"
    _, near, _ = fit(Toy(A + [2.6, 2.7], B + [8.0, 8.0], delta=[0.5] * 8, landed=landed), 8, reach=2)
    _, far, _ = fit(Toy(A + [2.6, 2.7], B + [8.0, 8.0], delta=[0.5] * 8, landed=landed), 8, reach=7)
    assert far == pytest.approx(A + [2.6, 2.7], abs=0.2)                       # carried to every time: all take it
    assert near == pytest.approx([8.0] * 8, abs=0.2)                           # carried to two: not worth a jump, the others' is kept


def test_choosing_is_exact():
    # three times, two candidates each: every way to choose, against choose_path
    rng = np.random.default_rng(3)
    sigma, bounds = {"p": 0.5}, {"p": (0.0, 10.0)}
    for _ in range(50):
        cands = [[{"values": {"p": float(rng.uniform(0, 10))}, "chi2": float(rng.uniform(0, 30))} for _ in range(2)] for _ in range(3)]
        totals = {path: smooth.objective([cands[k][i] for k, i in enumerate(path)], sigma, bounds)
                  for path in [(i, j, k) for i in range(2) for j in range(2) for k in range(2)]}
        assert totals[tuple(smooth.choose_path(cands, sigma, bounds))] == pytest.approx(min(totals.values()))


def test_sweeps_are_limited():
    out, _, said = fit(Toy(A, B, delta=[0.5] * 6, landed="BAAAAA", w=0.5), 6, sweeps=1)
    assert any("stopped after 1 sweeps" in line for line in said) and not out["reports"][0.0]["converged"]


def test_one_model_is_kept_for_every_time():
    toy = Toy(A, B, delta=[0.5] * 6, landed="AAAAAA", models=("other", "m"))
    out, _, said = fit(toy, 6, fine=True)
    assert out["winner"] == "m" and {winner for _, winner, _ in out["adopted"]} == {"m"}
    assert any("total AIC over the times" in line and "-> m" in line for line in said)
    totals = out["reports"][0.0]["total_aic"]
    assert totals["m"] < totals["other"]
    assert ("update", 6) in toy.jobs                                            # the finest matrix: every time of both models, in two halves


# ---------------------------------------------------------------------------
# The run config
# ---------------------------------------------------------------------------

def run_config(smooth_block):
    return {**RUN, "solver": "parametric", "parametric": {"models": ["ring"], "matrices": ["low"], "smooth": smooth_block}}


@pytest.mark.parametrize("block", [{"step": 0.1}, {"step": 1, "steps": {"spray_s": 0.05}, "sweeps": 5, "reach": 3}, {}, False, None])
def test_smooth_block_is_accepted(block):
    assert RunConfig.from_dict(run_config(block)).parametric["smooth"] == block
    assert (smooth.settings({"smooth": block}) is None) == (not block and block != {"step": 0.1})


@pytest.mark.parametrize("block, message", [
    (0.1, "must be a block"), ({"step": 0}, "smooth.step"), ({"step": 1.5}, "smooth.step"), ({"step": True}, "smooth.step"),
    ({"steps": {"spray_s": 2}}, "smooth.steps"), ({"steps": [0.1]}, "smooth.steps"), ({"sweeps": 0}, "smooth.sweeps"),
    ({"sweeps": 2.5}, "smooth.sweeps"), ({"window": 0.1}, "Unknown parametric.smooth options"),
    ({"reach": 0}, "smooth.reach"), ({"reach": "all"}, "smooth.reach"),
])
def test_smooth_block_is_checked(block, message):
    with pytest.raises(ValueError, match=message):
        RunConfig.from_dict(run_config(block))


def test_defaults_fill_the_block():
    assert smooth.settings({"smooth": {"step": 0.2}}) == {"step": 0.2, "steps": {}, "sweeps": 20, "reach": 5}
    assert smooth.settings({"smooth": {}}) is None and smooth.settings({}) is None


# ---------------------------------------------------------------------------
# Through Emis3D
# ---------------------------------------------------------------------------

SMOOTH = {**PARAMETRIC, "smooth": {"step": 0.05}}


def searched_values(e):
    return {t: {k: v for k, v in e.bestFits[t]["parametric"].values.items()} for t in sorted(e.bestFits)}


def test_a_run_fits_its_times_together(tmp_path, capsys):
    alone = run(parametric_workspace(tmp_path / "alone"), workspace=tmp_path / "alone", workers=1, plots=False, save=False)
    capsys.readouterr()
    e = run(parametric_workspace(tmp_path / "together", parametric=SMOOTH), workspace=tmp_path / "together", workers=1, plots=False)
    out = capsys.readouterr().out
    assert "Fitting 3 times together" in out and "Fitted together (parametric.smooth)" in out and "chi2/N alone -> together" in out

    assert sorted(e.bestFits) == [9.5, 10.0, 10.5]
    values, before = searched_values(e), searched_values(alone)
    for t in values:
        best = e.bestFits[t]
        report = best["smooth"]
        assert report["model"] == "ring" == best["parametric"].model and report["origin"] in ("own", "earlier", "later")
        assert report["converged"] and report["chi2_smoothed"] >= report["chi2_alone"] - 1e-6 * report["chi2_alone"]
        assert best["parametric"].penalty >= 0 and "toroidal_peaking_factor" in best["radiation_distribution"]
        assert values[t]["startR"] == pytest.approx(before[t]["startR"], abs=0.1)           # data this well determined hardly move
    # --- the steps between times are no larger than those of the fits made alone
    def steps(v):
        return sum(abs(v[b][n] - v[a][n]) for a, b in ((9.5, 10.0), (10.0, 10.5)) for n in ("startR", "startZ"))
    assert steps(values) <= steps(before) + 1e-9

    saved = list((tmp_path / "together").rglob("1_bestFits_*.dill"))
    assert [p.name for p in saved] == ["1_bestFits_9.5000_to_10.5000.dill"] and not list((tmp_path / "together").rglob("checkpoints"))


def test_worker_processes_give_the_same_fits(tmp_path):
    one = run(parametric_workspace(tmp_path / "one", parametric=SMOOTH), workspace=tmp_path / "one", workers=1, plots=False, save=False)
    two = run(parametric_workspace(tmp_path / "two", parametric=SMOOTH), workspace=tmp_path / "two", workers=2, plots=False, save=False)
    assert searched_values(one) == searched_values(two)
    assert {t: b["smooth"] for t, b in one.bestFits.items()} == {t: b["smooth"] for t, b in two.bestFits.items()}
    assert not list((tmp_path / "two").rglob("*.dill"))


def test_a_search_that_went_wrong_at_the_first_time_is_corrected(tmp_path, monkeypatch):
    good = run(parametric_workspace(tmp_path / "good", parametric=SMOOTH), workspace=tmp_path / "good", workers=1, plots=False, save=False)
    real = smooth.search_time

    def wrong_at_first(e, t):
        found = real(e, t)
        if t == 9.5:                                                           # as if its search had ended in a far corner
            found["ring"]["values"].update(startR=1.89, startZ=0.29, sigma_R=1.4)
            found["ring"]["chi2"] = 1e6
        return found

    monkeypatch.setattr(smooth, "search_time", wrong_at_first)
    e = run(parametric_workspace(tmp_path / "bad", parametric=SMOOTH), workspace=tmp_path / "bad", workers=1, plots=False, save=False)
    for name in ("startR", "startZ", "sigma_R"):
        assert searched_values(e)[9.5][name] == pytest.approx(searched_values(good)[9.5][name], abs=0.02), name


@pytest.mark.parametrize("config, workers, times, together", [
    ({"parametric": SMOOTH}, 1, None, True),                                    # one process is enough
    ({"parametric": SMOOTH}, 3, None, True),
    ({"parametric": SMOOTH}, 3, [10.0], False),                                 # one time has no neighbours
    ({}, 1, None, False),
])
def test_only_a_smooth_run_with_several_times_is_fitted_together(tmp_path, monkeypatch, config, workers, times, together):
    from emis3d.emis3D import Emis3D

    calls = []
    monkeypatch.setattr(pipeline, "_fit_times_together", lambda e, cfg, todo, n, keep_checkpoints: calls.append(("together", todo, n)))
    monkeypatch.setattr(pipeline, "_fit_times_in_parallel", lambda *a, **k: calls.append(("parallel",)))
    monkeypatch.setattr(Emis3D, "_perform_fits", lambda self, evalTime=None, cleanup=None, after_each=None: calls.append(("serial",)))
    run(parametric_workspace(tmp_path, **config), workspace=tmp_path, workers=workers, times=times, plots=False, save=False)
    assert calls == ([("together", [9.5, 10.0, 10.5], workers)] if together else [("serial",)])
