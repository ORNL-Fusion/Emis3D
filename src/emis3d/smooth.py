# smooth.py
"""
Fitting the times of a parametric run together (the run config's
parametric.smooth block), so that a structure cannot jump between times
without the data asking for it.

Fitted on its own, each time lands in whichever arrangement its search
finds; where the cameras cannot tell two arrangements apart, that is a
different one at every time. Here the times are fitted jointly: what is
minimised, for each model, is

    sum over times  chi2(time)  +  sum over neighbouring times, parameters  (step / allowed step)^2

with the allowed step of each parameter a fraction of its range
(parametric.step_sizes). Amplitudes are not in the second sum: how bright
a structure is may change freely. No time is the starting point. A time
whose data clearly prefer one arrangement pays a large chi2 to leave it and
holds; a time whose data cannot tell pays next to nothing and moves to
agree with its neighbours, from either side.

How it is solved (fit_times):

    1. search   every time on its own: the global search, then a local fit,
                on the coarsest matrix. Each result is an arrangement the
                data allow at that time, and what the smoothed fit is
                compared with afterwards.
    2. spread   every time's arrangement is carried outwards, one time at
                a step in each direction: a local fit from it on the next
                time's data alone, then from that result on the time after,
                up to `reach` times away (parametric.smooth.reach, default
                5), or until it meets an arrangement that is already there.
                Each time then has a short list: its own and those that
                reached it from either side. An arrangement is never carried
                back the way it came: a local fit seldom ends on exactly the
                point it started from, so every return trip would look like
                a new arrangement and the list would double at each step.
                reach sets most of the cost (about 2 x reach local fits per
                time and model) and should cover the longest run of times
                that may have landed badly: a good arrangement helps only
                where it is carried to.
    3. choose   one arrangement per time, such that the sum above is the
                lowest of all the ways to choose (exactly, by dynamic
                programming along the times). This is where a time that
                landed badly is corrected, and where a jump is kept when
                staying would cost more chi2 than the jump costs in steps.
    4. sweeps   each time is refitted locally with its two neighbours held
                and the steps counted. Even times, then odd ones: within a
                half-sweep no two fits share a term, so they can run at
                once and the sum can only go down. Repeated until nothing
                moves.
    5. finish   one model is kept for all the times, the one with the
                lowest total AIC (on the finest matrix); each time is then
                refitted on the finest matrix and goes through the normal
                pipeline (profile, TPF, ranges, saving).

Choosing first and refitting after matters: sweeps alone, started from the
separate searches, let a badly landed time drag its neighbours half-way
towards it before it is corrected, and settle there.

The functions that fit (search_time, update_time, adopt_time) take the
Emis3D object of the process they run in; fit_times only decides what to
fit next and is handed a runner that carries the jobs out, in this process
or in worker processes (emis3d.pipeline).
"""

from __future__ import annotations

import logging
import time
from types import SimpleNamespace

import numpy as np

from emis3d.parametric import CompositeFit, step_between, step_penalty, step_sizes

logger = logging.getLogger(__name__)

DEFAULTS = {"step": 0.1, "steps": {}, "sweeps": 20, "reach": 5}


def settings(parametric_cfg: dict) -> dict | None:
    """The run config's parametric.smooth block with its defaults filled in; None when it is absent or off."""
    block = (parametric_cfg or {}).get("smooth")
    if not block:
        return None
    return {**DEFAULTS, **(block if isinstance(block, dict) else {})}


# ---------------------------------------------------------------------------
# One time (run where its Emis3D object is)
# ---------------------------------------------------------------------------


def _steps(fit, smooth: dict) -> tuple[dict, dict]:
    """The bounds and the allowed steps of a fit's searched parameters."""
    bounds = {n: (float(fit.bounds[n][0]), float(fit.bounds[n][1])) for n in fit.names}
    return bounds, step_sizes(bounds, smooth["step"], smooth.get("steps"))


def _aic(chi2: float, n_data: int, n_params: int) -> float:
    return float(n_data * np.log(max(chi2, 1e-300) / n_data) + 2 * n_params)


def search_time(e, t: float) -> dict:
    """
    Every model fitted at t on its own, on the coarsest matrix: the global
    search, then a local fit. By model: the searched parameters' values,
    chi2, and what fit_times needs to compare times (bounds, allowed steps,
    number of data points and of parameters).
    """
    setup = e._parametric_setup(t)
    cfg, smooth = setup.cfg, settings(setup.cfg)
    out, found = {}, {}
    for model, fit in setup.fits.items():
        start = fit.start_from(found) if isinstance(fit, CompositeFit) else None
        best, _ = fit.global_search(seed=int(cfg.get("seed", 0)), maxiter=int(cfg.get("maxiter", 60)), popsize=int(cfg.get("popsize", 12)), start=start)
        result = fit.refine(setup.matrices[0], best)
        found[model] = SimpleNamespace(model=model, values=result.values)
        bounds, sigma = _steps(fit, smooth)
        out[model] = {"values": {n: result.values[n] for n in fit.names}, "chi2": result.chi2, "n_data": result.n_data,
                      "n_params": result.n_params, "aic": _aic(result.chi2, result.n_data, result.n_params), "bounds": bounds, "sigma": sigma}
    return out


def update_time(e, t: float, model: str, current: dict, neighbours: list, starts: dict, level: str) -> dict:
    """
    One model at t refitted locally with its neighbours held: from each
    start in `starts` (label -> values; a start equal to one already tried
    is skipped), keeping the lowest chi2 + steps, or `current` if none is
    lower. level: "coarse" (the first matrix) or "fine" (the last).
    """
    setup = e._parametric_setup(t, only=[model])
    fit = setup.fits[model]
    G = setup.matrices[0] if level == "coarse" else setup.matrices[-1]
    bounds, sigma = _steps(fit, settings(setup.cfg))

    def measure(values: dict) -> tuple[float, float]:
        chi2 = float(fit.chi2(G, values)[0])
        return chi2, step_penalty(values, neighbours, sigma, bounds)

    def same(a: dict, b: dict) -> bool:
        return all(abs(step_between(n, a[n], b[n], bounds)) <= 1e-3 * sigma[n] for n in fit.names)

    chi2, penalty = measure(current)
    best = {"label": "current", "values": dict(current), "chi2": chi2, "penalty": penalty}
    tried: list = []
    n_data = n_params = 0
    for label, start in starts.items():
        if any(same(start, other) for other in tried):
            continue
        tried.append(start)
        result = fit.refine(G, start, neighbours=neighbours, sigma=sigma)
        n_data, n_params = result.n_data, result.n_params
        values = {n: result.values[n] for n in fit.names}
        chi2, penalty = measure(values)
        if chi2 + penalty < best["chi2"] + best["penalty"] - 1e-6 * max(1.0, best["chi2"] + best["penalty"]):
            best = {"label": label, "values": values, "chi2": chi2, "penalty": penalty}
    return {**best, "changed": best["label"] != "current", "aic": _aic(best["chi2"], n_data, n_params), "n_data": n_data, "n_params": n_params}


def adopt_time(e, t: float, values: dict, neighbours: dict, winner: str, report: dict) -> None:
    """
    The end of a smoothed fit at t: every model refitted on the finest
    matrix from its smoothed values, its neighbours held (values and
    neighbours by model), then `winner` through the normal pipeline
    (Emis3D._perform_fit: profile, TPF, ranges). `report` is kept in
    bestFits[t]["smooth"].
    """

    def fitter(evalTime: float) -> None:
        setup = e._parametric_setup(evalTime)
        smooth, results = settings(setup.cfg), []
        for model, fit in setup.fits.items():
            _, sigma = _steps(fit, smooth)
            results.append(fit.refine(setup.matrices[-1], values[model], neighbours=neighbours[model], sigma=sigma))
            logger.info("→ %s", results[-1].summary())
        e._adopt_parametric(evalTime, setup, results, winner=winner)

    e._perform_fit(t, cleanup=True, fitter=fitter)
    e.bestFits[t]["smooth"] = dict(report)


# ---------------------------------------------------------------------------
# All the times
# ---------------------------------------------------------------------------


def objective(states: list, sigma: dict, bounds: dict) -> float:
    """What the sweeps minimise for one model: every time's chi2 plus the steps between neighbouring times."""
    total = sum(s["chi2"] for s in states)
    return float(total + sum(step_penalty(a["values"], [b["values"]], sigma, bounds) for a, b in zip(states[:-1], states[1:], strict=True)))


SAME_ARRANGEMENT = 0.25  # two fits within this fraction of the allowed step in every parameter are one arrangement


def same_arrangement(a: dict, b: dict, sigma: dict, bounds: dict) -> bool:
    return all(abs(step_between(n, a[n], b[n], bounds)) <= SAME_ARRANGEMENT * sigma[n] for n in sigma if sigma[n] > 0)


def choose_path(candidates: list, sigma: dict, bounds: dict) -> list:
    """
    One candidate per time (candidates[k] is the list at time k, each with
    values and chi2) with the lowest sum of chi2 and steps between
    neighbouring times: the index chosen at every time.
    """
    cost = [[c["chi2"] for c in candidates[0]]]
    back: list = []
    for k in range(1, len(candidates)):
        row, came = [], []
        for c in candidates[k]:
            through = [cost[-1][i] + step_penalty(c["values"], [prev["values"]], sigma, bounds) for i, prev in enumerate(candidates[k - 1])]
            came.append(int(np.argmin(through)))
            row.append(c["chi2"] + min(through))
        cost.append(row)
        back.append(came)
    path = [int(np.argmin(cost[-1]))]
    for came in reversed(back):
        path.append(came[path[-1]])
    return path[::-1]


def fit_times(times: list, runner, smooth: dict, fine: bool, say=print) -> dict:
    """
    Fit the times together (see the module's text). runner.run(kind, jobs)
    carries out a list of jobs and returns their results in order:

        "search"  (t,)                                                  -> search_time's result
        "update"  (t, model, current, neighbours, starts, level)        -> update_time's result
                  (without neighbours: a local fit on that time's data alone)
        "adopt"   (t, values by model, neighbours by model, winner, report)

    fine: there is a finer matrix than the one searched on. Returns
    {"winner", "reports": {t: ...}, "adopted": the adopt jobs' results,
    "history": {model: the objective after the search, after choosing, and after every sweep}}.
    """
    clock = time.perf_counter()
    n = len(times)

    def stamp() -> str:
        seconds = int(time.perf_counter() - clock)
        return f"{seconds // 60}:{seconds % 60:02d}"

    # --- 1. Every time on its own
    say(f"Fitting {n} times together: searching each on its own")
    searched = runner.run("search", [(t,) for t in times])
    models = list(searched[0])
    sigma = {m: searched[0][m]["sigma"] for m in models}
    bounds = {m: searched[0][m]["bounds"] for m in models}
    # A candidate: an arrangement at one time. chain: the time whose search found it; going: the way it is
    # travelling (0 at its own time, where it sets out both ways)
    lists = {m: [[{"values": dict(found[m]["values"]), "chi2": found[m]["chi2"], "aic": found[m]["aic"], "origin": "own", "fresh": True,
                   "chain": k, "going": 0}] for k, found in enumerate(searched)] for m in models}
    alone = {m: [found[m]["chi2"] for found in searched] for m in models}
    history = {m: [objective([cands[0] for cands in lists[m]], sigma[m], bounds[m])] for m in models}
    say(f"  searched in {stamp()}")

    # --- 2. Every time's arrangement carried outwards, a time at a step, as far as `reach` or until it meets itself
    reach = max(int(smooth.get("reach", DEFAULTS["reach"])), 1)
    most = len(models) * sum(min(reach, k) + min(reach, n - 1 - k) for k in range(n))
    say(f"  spread: each arrangement is carried up to {min(reach, n - 1)} time(s) either way: at most {most} local fits")
    tried = 0
    for _ in range(min(reach, n - 1)):
        jobs, where = [], []
        for m in models:
            for j in range(n):
                for c in lists[m][j]:
                    if not c["fresh"]:
                        continue
                    c["fresh"] = False
                    for step in ((-1, 1) if c["going"] == 0 else (c["going"],)):  # onwards only, never back the way it came
                        k = j + step
                        if not 0 <= k < n or abs(k - c["chain"]) > reach:
                            continue
                        if any(same_arrangement(c["values"], other["values"], sigma[m], bounds[m]) for other in lists[m][k]):
                            continue  # already there: it has met another time's arrangement, which carries on from here
                        jobs.append((times[k], m, c["values"], [], {"own": c["values"]}, "coarse"))
                        where.append((m, k, step, c["chain"]))
        if not jobs:
            break
        gained = 0
        for (m, k, step, chain), res in zip(where, runner.run("update", jobs), strict=True):
            if not any(same_arrangement(res["values"], other["values"], sigma[m], bounds[m]) for other in lists[m][k]):
                lists[m][k].append({"values": dict(res["values"]), "chi2": res["chi2"], "aic": res["aic"], "origin": "earlier" if step > 0 else "later",
                                    "fresh": True, "chain": chain, "going": step})
                gained += 1
        tried += len(jobs)
        say(f"  spread: {len(jobs)} arrangement(s) tried at the next time, {gained} new there; {tried} of at most {most} done ({stamp()})")

    # --- 3. One arrangement per time: the lowest chi2 + steps of all the ways to choose
    state = {}
    for m in models:
        path = choose_path(lists[m], sigma[m], bounds[m])
        state[m] = [{key: v for key, v in lists[m][k][i].items() if key not in ("fresh", "chain", "going")} for k, i in enumerate(path)]
        history[m].append(objective(state[m], sigma[m], bounds[m]))
    taken = sum(s["origin"] != "own" for m in models for s in state[m])
    say(f"  chosen: {taken} of {n * len(models)} fit(s) take an arrangement found at another time")

    def neighbours_of(m: str, k: int) -> list:
        return [state[m][j]["values"] for j in (k - 1, k + 1) if 0 <= j < n]

    def half_sweep(parity: int, level: str, dirty: dict) -> int:
        jobs, where = [], []
        for m in models:
            for k in range(parity, n, 2):
                if not dirty[m][k]:
                    continue
                starts = {"own": state[m][k]["values"]}
                jobs.append((times[k], m, state[m][k]["values"], neighbours_of(m, k), starts, level))
                where.append((m, k))
        moved = 0
        for (m, k), res in zip(where, runner.run("update", jobs), strict=True):
            dirty[m][k] = False
            state[m][k]["aic"] = res["aic"]
            state[m][k]["chi2"] = res["chi2"]
            if res["changed"]:
                moved += 1
                state[m][k]["values"] = dict(res["values"])
                for j in (k - 1, k + 1):  # its neighbours now have something new to answer to
                    if 0 <= j < n:
                        dirty[m][j] = True
        return moved

    # --- 4. Sweeps on the coarsest matrix, until nothing moves
    dirty = {m: [True] * n for m in models}
    sweeps, converged = 0, False
    while sweeps < int(smooth["sweeps"]) and not converged:
        sweeps += 1
        moved = half_sweep(0, "coarse", dirty) + half_sweep(1, "coarse", dirty)
        for m in models:
            history[m].append(objective(state[m], sigma[m], bounds[m]))
        converged = moved == 0
        say(f"  sweep {sweeps}: {moved} fit(s) moved ({stamp()})")
    if not converged:
        say(f"  stopped after {sweeps} sweeps with fits still moving: raise parametric.smooth.sweeps to go on")
    smoothed = {m: [s["chi2"] for s in state[m]] for m in models}

    # --- 5. One model for all the times: the lowest total AIC, on the finest matrix when there is one
    if len(models) > 1 and fine:
        everything = {m: [True] * n for m in models}
        half_sweep(0, "fine", everything)
        half_sweep(1, "fine", everything)
    totals = {m: float(sum(s["aic"] for s in state[m])) for m in models}
    winner = min(models, key=lambda m: totals[m])
    if len(models) > 1:
        say("  total AIC over the times: " + ", ".join(f"{m} {totals[m]:.1f}" for m in sorted(models, key=lambda m: totals[m])) + f" -> {winner}")

    reports = {}
    for k, t in enumerate(times):
        s = state[winner][k]
        reports[t] = {"model": winner, "origin": s["origin"], "chi2_alone": alone[winner][k], "chi2_smoothed": smoothed[winner][k],
                      "penalty": step_penalty(s["values"], neighbours_of(winner, k), sigma[winner], bounds[winner]),
                      "n_data": searched[k][winner]["n_data"], "sweeps": sweeps, "converged": converged, "total_aic": totals}
    say(f"  finishing every time on the finest matrix ({stamp()})")
    adopted = runner.run("adopt", [(t, {m: state[m][k]["values"] for m in models}, {m: neighbours_of(m, k) for m in models}, winner, reports[t])
                                   for k, t in enumerate(times)])
    return {"winner": winner, "reports": reports, "adopted": adopted, "history": history}


def table(reports: dict) -> str:
    """One line per time: where its arrangement came from and what agreeing with its neighbours cost."""
    lines = ["  time          from      chi2/N alone -> together   steps"]
    for t, r in reports.items():
        n = max(int(r["n_data"]), 1)
        lines.append(f"  {t:<12g}  {r['origin']:<8}  {r['chi2_alone'] / n:10.2f} -> {r['chi2_smoothed'] / n:<8.2f}   {r['penalty']:.2f}")
    return "\n".join(lines)
