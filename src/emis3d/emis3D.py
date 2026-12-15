# -*- coding: utf-8 -*-
"""
Main solving routine. The radDist data will be loaded and organized
based on how the program observed each bolometer:

------------------------------------------------------------------------------------------------
synthetic = [
        [ [sig1_1, sig1_2, ..], [sig2_1, sig2_2, ...], ... ],   # injection location 1
        [ [sig1_1, sig1_2, ..], [sig2_1, sig2_2, ...], ... ],   # injection location 2
        [ [sig1_1, sig1_2, ..], [sig2_1, sig2_2, ...], ... ],   # injection location 3,
        ...
]

data = [
        [ [sig1_1, sig1_2, ..], [sig2_1, sig2_2, ...], ... ] # nested list of each bolometer array
]

data_err = [
        [ [sig1_1, sig1_2, ..], [sig2_1, sig2_2, ...], ... ] # nested list of each bolometer array
]

scale = [
           [s1, s2, ...], # Scaling factor for each bolometer based on injection location 1
           [s1, s2, ...], # Scaling factor for each bolometer based on injection location 2
]

This scale array is purely optional and will be set to 1 if not specified. It is used for
some scaling function definitions (such as distance from the injection location for the
helical radDist).
------------------------------------------------------------------------------------------------



The overall minimization function is organized as such:
------------------------------------------------------------------------------------------------
res = ((data - scale_function(params, scale) * synthetic) / error)

If you have multiple injection locations:
res = ((data - scale_function(params_1, scale_1) * synthetic_1) / error) +
      ((data - scale_function(params_2, scale_2) * synthetic_2) / error) + ...

The LMFIT minimzation routine takes care of squaring the residual, that is why we don't do it here
------------------------------------------------------------------------------------------------

Re-organised during the refactor - JLH Aug., 2025


REMINDERS:
1. Make sure that the pre-processed SXR/Bolometer data are in the same units as those when the radDists were created
2. The bolometers have different responsivities with respect to each other! Some pre-analysis of the bolometer data is necessary
in order to scale them relative to each other. Then you should load the processed data in this program.
3. This program uses a right-handed coordinate system (positive phi in counter-clockwise direction when looking down).
So you need to offset your angles by 360 - x from DIII-D coordinates.
4. Cross-calibration between cameras is a separate tool: `emis3d calibrate` (emis3d.calibration).
This is typically done during the current quench, when the radiation is assumed to be axisymmetric. The flag allows for each
bolometer to have indpendent scaling factors, see the example on how to cross-calibrate uncalibrated bolometers.


TODO:
1. Prepare fits -> Write definition to combine multiple locationDependent values together,
see _combine_synthetics_for_fits as a older starting point
2. Give the user the option to use the new error technique or use the error from the data
3. Double check field line tracer with output from MOFAT
4. Add checker to account for different phi values when calculating the total power in _post_process_calculations

Biggest Issues:
1. Find good radDist functions that represent what is going on
    - Add a tomography radDist mapping function (like BOLT?)


BUG:
1. Is the total radiated power calculated correctly?

"""

import os
import contextlib
import difflib
import logging
import pickle
import re
import shutil
import time
import warnings
from pathlib import Path

import dill
import yaml
import numpy as np
import matplotlib.pyplot as plt
from lmfit import report_fit

import emis3d.util_emis3D as Util_emis3D
import emis3d.uncertainty as uncertainty
import emis3d.radDist as radDist_module
from emis3d.globals import RADDIST_FORMAT

logger = logging.getLogger(__name__)
from dataclasses import asdict
from typing import Any
from emis3d.run_config import RunConfig
from emis3d.workspace import Workspace, set_workspace
from emis3d.tokamak import Tokamak
from emis3d.util import (
    config_loader,
    convert_arrays_to_list,
    extract_end_numbers,
    get_filenames_in_directory,
    read_h5,
)
from emis3d.radDistFitting import RadDistFitting
from emis3d.radDist import Helical, HelicalRing
from emis3d import units as data_units

# --- Fit weight assigned to dead / zero-signal channels so the minmizer ignores
# them.

# --- Plot styling
PLOT_COLORS = ["green", "orangered", "blue", "cyan", "magenta"]
PLOT_MARKERS = ["^", "o", "s", "D", "v"]
UNIT_LABELS = {"Power": "[W]", "Radiance": "[W / (m2 sr)]", "Brightness": "[W / m2]"}


class Emis3D:

    def __init__(
        self,
        tokamakName: str | None = None,
        runConfigName: str | None = None,
        initialize: bool = True,
        verbose: bool = False,
        workspace: str | os.PathLike | Workspace | None = None,
    ):
        """
        Main class for running the emis3D program.

        Parameters
        ----------
        tokamakName   : Name of the tokamak (optional if the run config has 'tokamakName')
        runConfigName : Path to a run configuration file, or its name inside the
                        workspace's 'runs' location
        initialize    : When True the standard initialisation pipeline is run
        verbose       : Print extra progress information
        workspace     : Workspace folder or Workspace object; otherwise found from
                        the run config's location, EMIS3D_RUNS_DIR or the
                        user config (see emis3d.workspace)
        """

        # --- Initialize variables
        self.data = {}
        self.info: dict[str, Any] = {}  # filled from the run config by _load_config_file
        self.verbose = verbose
        self._workspace_arg = workspace
        self.ws: Workspace | None = workspace if isinstance(workspace, Workspace) else None
        self.run_config_path: Path | None = None
        self._results_path: Path | None = None

        # Configure logging level for the whole 'main' package
        if verbose:
            logging.getLogger("emis3d").setLevel(logging.DEBUG)

        if initialize:
            self._initialize(tokamakName=tokamakName, runConfigName=runConfigName)

    # ------------------------------------------------------------------
    # Initialization
    # ------------------------------------------------------------------

    def _initialize(self, tokamakName: str | None = None, runConfigName: str | None = None) -> None:
        """Load configuration, bolometer data and radDists."""
        if runConfigName is None:
            raise ValueError("runConfigName is required to initialise Emis3D")

        Util_emis3D.print_intro()
        self._load_config_file(tokamakName=tokamakName, runConfigName=runConfigName)
        self._load_bolometer_data()
        self._create_master_channel_order()
        if self.config is not None and self.config.solver == "parametric":
            self.data.setdefault("synthetic", {"locIndependent": {}, "locDependent": {}})  # filled per time by the fit
            if self.config.scale_def.lower() == "step":
                # the fitted step is built into each time's winner (a self-contained radDist), so the
                # pipeline only evaluates it
                self.info["scale_def"] = "constant"
            self._convert_data_units()
        else:
            self._load_radDists()
            self._convert_data_units()  # to the unit of the library just loaded
            self._prune_channel_order_to_radDists()

    def eval_times(self) -> list[float]:
        """Evaluation times from the run config's tstart, tend and Nt (RunConfig.eval_times)."""
        config = getattr(self, "config", None)
        return config.eval_times() if config is not None else []

    def _perform_fits(self, evalTime: float | None = None, cleanup: bool | None = None, after_each=None) -> list[float]:
        """
        Prepare the data, fit every radDist and post-process (best fit,
        profile, TPF, ranges).

        evalTime   : one time; by default every time from the run config
                     (tstart, tend, Nt; see eval_times)
        cleanup    : after each time, keep only the best fit's candidate
                     (_cleanup_fits) to free memory. Default: on when looping
                     over the config's times, off for a single evalTime.
        after_each : optional callable(time), called when a time is finished,
                     e.g. self._save_checkpoint so an interrupted run keeps
                     the times it finished (pipeline.run does this)

        Returns the times fitted.
        """
        from emis3d import progress

        bar = progress.current()  # the run's progress line, if it has one (pipeline.run)
        if evalTime is not None:
            bar.begin(f"t = {float(evalTime):g}")
            self._perform_fit(float(evalTime), cleanup=bool(cleanup))
            if after_each is not None:
                after_each(float(evalTime))
            bar.done()
            return [float(evalTime)]

        times = self.eval_times()
        if not times:
            raise ValueError("No evaluation times: set tstart (and tend, Nt) in the run config, or pass evalTime")
        for k, t in enumerate(times, start=1):
            logger.info("→ Time %d of %d: %s", k, len(times), t)
            bar.begin(f"t = {t:g}")
            self._perform_fit(t, cleanup=True if cleanup is None else cleanup)
            if after_each is not None:
                after_each(t)
            bar.done()
        return times

    def _perform_fit(self, evalTime: float, cleanup: bool = False, fitter=None) -> None:
        """
        Prepare, fit and post-process one evaluation time. fitter: what makes
        the parametric candidate, in place of _fit_parametric (emis3d.smooth
        brings a fit made together with the other times).
        """
        t_start = time.time()
        keep = self._keep_best()
        parametric = self.config is not None and self.config.solver == "parametric"
        next_best: list = []
        try:
            if parametric:
                (fitter or self._fit_parametric)(evalTime)
                if keep > 1:  # the other models, each through the pipeline as the best is; it ends with the best adopted again
                    next_best = self._next_best_parametric(evalTime, keep)
            t_start = self._evaluate(evalTime, t_start=t_start)
            if keep > 1 and not parametric:
                next_best = self._next_best_library(evalTime, keep)
        finally:
            getattr(self, "_parametric_adopted", {}).pop(evalTime, None)
        if keep > 1:
            self.bestFits[evalTime]["next_best"] = next_best
            for row, entry in zip(self.ranking(evalTime), self.kept_fits(evalTime), strict=True):  # what each figure's title says of its fit
                entry.update(rank=row["rank"], kept=len(next_best) + 1, delta_aic=row["delta_aic"])
            logger.info("→ The %d best fits at t=%s, by AIC:\n%s", len(next_best) + 1, evalTime, self.ranking_table(evalTime))
        logger.info(f"→ Post-processing done in {time.time() - t_start:.2f} seconds")

        if cleanup:
            self._cleanup_fits(evalTime=evalTime)

    def _evaluate(self, evalTime: float, t_start: float | None = None, announce: bool = True) -> float:
        """
        The candidates of evalTime through the pipeline: prepared, fitted and
        post-processed (best fit, profile, TPF, ranges), which leaves the
        result in bestFits[evalTime]. announce: False for a fit that is not
        the best (the others of keep_best), which is not reported as it.
        Returns when the post-processing started, for the timing in the log.
        """
        t_start = time.time() if t_start is None else t_start
        # a composite's toroidal shapes are inside it: the pipeline uses a constant scale for it
        override = getattr(self, "_scale_override", {}).get(evalTime)
        saved = {k: self.info[k] for k in ("scale_def", "vary_peak_rad_location")}
        if override:  # a parametric winner carries its toroidal profile: evaluate it, fit no other
            self.info["scale_def"] = override
            self.info["vary_peak_rad_location"] = False
        try:
            self._prepare_fits(evalTime=evalTime)
            self._minimize_radDists(evalTime=evalTime)
            if announce:
                logger.info(f"→ Fitting done in {time.time() - t_start:.2f} seconds")

            t_start = time.time()
            self._post_process_fit_arrangement(evalTime=evalTime, announce=announce)
            self._post_process_bolo_locations(evalTime=evalTime)
            self._post_process_calculations(evalTime=evalTime)
            self._post_process_uncertainty(evalTime=evalTime)  # needs the other candidates
            self._parametric_ranges(evalTime=evalTime)
        finally:
            self.info.update(saved)
        return t_start

    # ------------------------------------------------------------------
    # The best fits of a time, not only the best (keep_best)
    # ------------------------------------------------------------------

    def _warn_at_bounds(self) -> bool:
        """Whether a fitted parameter that ends at a bound is warned about (the run config's warn_at_bounds; it is recorded either way)."""
        return bool((self.info or {}).get("warn_at_bounds", True))

    def _keep_best(self) -> int:
        """How many of the best fits of each time are kept (the run config's keep_best; 1: the best alone)."""
        return max(1, int((self.info or {}).get("keep_best", 1) or 1))

    def _next_best_parametric(self, evalTime: float, keep: int) -> list:
        """
        The fitted models after the best one at evalTime, best first, up to
        keep - 1 of them: each is made the pipeline's candidate in turn
        (_adopt_parametric) and evaluated as the best is (_evaluate), so it
        has its own model signals, profile, TPF and ranges. Called between
        the parametric fit and the best model's own evaluation; the best is
        adopted again at the end, so that evaluation finds everything as the
        fit left it. A model that cannot be evaluated is left out with a
        warning: the best fit does not depend on it.
        """
        setup, results, winner = self._parametric_adopted[evalTime]
        order = [winner] + [r.model for r in sorted(results, key=lambda r: r.aic) if r.model != winner]
        entries = []
        try:
            for model in order[1:keep]:
                rank = len(entries) + 2
                logger.info("→ Fit %d of the %d kept at t=%s: %s", rank, min(keep, len(order)), evalTime, model)
                try:
                    self._adopt_parametric(evalTime, setup, results, winner=model, announce=False)
                    self._evaluate(evalTime, announce=False)
                except Exception as exc:  # noqa: BLE001 - one model's figure must not cost the run its best fit
                    logger.warning("The %s model at t=%s is not among the fits kept: it could not be evaluated (%s: %s)", model, evalTime, type(exc).__name__, exc)
                    continue
                entry = self.bestFits.pop(evalTime)
                entry["rank"] = rank
                entries.append(entry)
        finally:
            getattr(self, "bestFits", {}).pop(evalTime, None)
            self._adopt_parametric(evalTime, setup, results, winner=winner, announce=False)
        return entries

    def _next_best_library(self, evalTime: float, keep: int) -> list:
        """
        The radDists after the best one at evalTime, best first, up to
        keep - 1 of them, each arranged as the best is (model signals by
        camera, the radDist rebuilt, profile and TPF). Called after the best
        fit's post-processing and before _cleanup_fits. They have no ranges:
        the best fit's ranges already cover the radDists that fit nearly as
        well.
        """
        fits_t = self.fits[evalTime]
        scores = np.asarray(fits_t["scores"], dtype=float)
        best = self.bestFits[evalTime]
        order = [int(i) for i in np.argsort(scores, kind="stable") if np.isfinite(scores[i]) and "fit" in fits_t.get(int(i), {}) and int(i) != best["bestFitID"]]
        entries = []
        try:
            for fit_id in order[: keep - 1]:
                self._post_process_fit_arrangement(evalTime, fitID=fit_id, announce=False)
                self._post_process_bolo_locations(evalTime)
                self._post_process_calculations(evalTime)
                entry = self.bestFits[evalTime]
                entry["rank"] = len(entries) + 2
                entries.append(entry)
        finally:
            self.bestFits[evalTime] = best
        return entries

    def kept_fits(self, evalTime: float) -> list:
        """The fits kept at evalTime, best first: the best fit, then its next_best (keep_best in the run config)."""
        best = self.bestFits[evalTime]
        return [best, *best.get("next_best", [])]

    @staticmethod
    def _fit_label(entry: dict) -> str:
        """What a kept fit is, in a few words: the parametric model, or the radDist's folder and file."""
        if "parametric" in entry:
            return str(entry["parametric"].model)
        info = entry.get("radDistInfo", {})
        path = info.get("radDistPath")
        return Path(path).parent.name + "/" + Path(path).stem if path else str(info.get("distType", ""))

    @staticmethod
    def _fit_aic(entry: dict) -> float:
        """The score a kept fit is ranked by: the parametric fit's AIC (every fitted parameter counted), or the radDist fit's."""
        if "parametric" in entry:
            return float(entry["parametric"].aic)
        return Util_emis3D.fit_score(entry["fit"]) if "fit" in entry else float("nan")

    def ranking(self, evalTime: float) -> list:
        """One row per fit kept at evalTime, best first: {rank, label, chi2_per_n, aic, delta_aic, n_params, at_bounds}."""
        kept = self.kept_fits(evalTime)
        best_aic = self._fit_aic(kept[0])
        rows = []
        for k, entry in enumerate(kept, start=1):
            if "parametric" in entry:
                r = entry["parametric"]
                chi2_per_n, n_params = r.chi2 / max(r.n_data, 1), int(r.n_params)
            else:
                fit = entry["fit"]
                chi2_per_n, n_params = float(fit.chisqr) / max(int(fit.ndata), 1), int(fit.nvarys)
            rows.append({"rank": k, "label": self._fit_label(entry), "chi2_per_n": float(chi2_per_n), "aic": self._fit_aic(entry),
                         "delta_aic": self._fit_aic(entry) - best_aic, "n_params": n_params, "at_bounds": list(entry.get("at_bounds", []))})
        return rows

    def ranking_table(self, evalTime: float) -> str:
        """The fits kept at evalTime as text, best first: chi2/N, AIC, its difference from the best, parameters fitted."""
        rows = self.ranking(evalTime)
        width = max([len(r["label"]) for r in rows] + [3])
        lines = [f"{'#':>3s}  {'fit':{width}s} {'chi2/N':>7s} {'AIC':>9s} {'dAIC':>7s} {'k':>3s}"]
        for r in rows:
            lines.append(f"{r['rank']:3d}  {r['label']:{width}s} {r['chi2_per_n']:7.2f} {r['aic']:9.1f} {r['delta_aic']:7.1f} {r['n_params']:3d}"
                         + ("  ! at bounds" if r["at_bounds"] else ""))
        return "\n".join(lines)

    def _fit_parametric(self, evalTime: float) -> None:
        """
        Fit the run config's parametric model (emis3d.parametric) to the data
        at evalTime through the geometry matrices, then make the fitted
        shape the single candidate for the normal pipeline (observed through
        the finest matrix), so the profile, TPF, ranges, figures and saving
        work as for a library fit. The fit itself is kept in
        self.parametric[evalTime] and copied into bestFits later.
        """
        from emis3d.parametric import CompositeFit

        from emis3d import progress

        setup = self._parametric_setup(evalTime)
        cfg, results = setup.cfg, []
        bar, n_models = progress.current(), len(setup.fits)
        for k, (model, fit) in enumerate(setup.fits.items()):
            logger.info("→ Parametric fit (%s) at t=%s through %s", model, evalTime, ", ".join(setup.names))
            start = fit.start_from({r.model: r for r in results}) if isinstance(fit, CompositeFit) else None
            what = f"{model} ({k + 1}/{n_models} models)" if n_models > 1 else model
            bar.within(k / n_models, what)
            result = fit.search(seed=int(cfg.get("seed", 0)), maxiter=int(cfg.get("maxiter", 60)), popsize=int(cfg.get("popsize", 12)),
                                progress=lambda text: logger.info(text), start=start,
                                tick=lambda share, k=k, what=what: bar.within((k + share) / n_models, what))
            logger.info("→ %s", result.summary())
            results.append(result)
        self._adopt_parametric(evalTime, setup, results)

    def _parametric_setup(self, evalTime: float, only=None):
        """
        The fit objects of the run config's parametric models for the data at
        evalTime (emis3d.parametric.ParametricFit and CompositeFit), not yet
        fitted: single models first, then composites (which start from their
        components fitted alone). `only` keeps the models named. Returns a
        namespace: cfg, names and matrices (coarsest first), fits and
        templates by model.
        """
        from types import SimpleNamespace

        from emis3d.parametric import CompositeFit, ParametricFit

        cfg = self.config.parametric
        names, matrices = self._parametric_matrices()

        # --- Only channels with a row in every matrix can be modelled. Channels in
        # the data files but not in the machine's camera configs (left out on
        # purpose, e.g. broken) are dropped with a warning, as the library path
        # does; a whole camera missing from the matrix is an error.
        in_every = set.intersection(*(set(G.channels) for G in matrices))
        for ii, bolo in enumerate(self.channel_order["bolometer_order"]):
            if not in_every & set(self.channel_order["channel_list"][ii]):
                raise ValueError(f"camera {bolo} has no channels in the geometry matrices {names}; rebuild them with it "
                                 f"(emis3d build-matrix {self.info['tokamakName']} --resolution <name>, without --cameras or including {bolo})")
        self._prune_channel_order(in_every, "the geometry matrices")

        self._check_time_in_data(evalTime)
        self._prepare_data_for_fit(evalTime=evalTime)
        data = {}
        for ii, bolo in enumerate(self.channel_order["bolometer_order"]):
            vals = self.fitData[evalTime]["boloData"][bolo]
            errs = self.fitData[evalTime]["boloData_error"][bolo]
            for tag, v, err in zip(self.channel_order["channel_list"][ii], vals, errs, strict=True):
                data[tag] = (float(v), float(err))

        # --- Fit every listed model and composite; the best by AIC becomes the candidate
        composites = cfg.get("composites") or {}
        vary_peak = bool(self.info.get("vary_peak_rad_location", False))
        peak_max = float(self.info.get("peak_shift_max_degrees", 180.0))
        floor = bool(self.info.get("toroidal_floor", False))
        templates, fits = {}, {}
        # single models first: a composite starts from its components fitted alone
        ordered = [m for m in cfg["models"] if m not in composites] + [m for m in cfg["models"] if m in composites]
        for model in (m for m in ordered if only is None or m in only):
            if model in composites:
                cdef = composites[model]
                comps = []
                for comp in cdef["components"]:
                    t = self._parametric_template(comp["model"], cfg, names, matrices, comp.get("fixed") or {})
                    comps.append((comp["name"], comp["model"], t, comp.get("bounds"), comp.get("fixed")))
                fit = CompositeFit(model, comps, matrices, data, self.config.scale_def, float(self.info["injectionLocation"]),
                                   shared_toroidal=bool(cdef.get("shared_toroidal", False)), supersample=cfg.get("supersample"),
                                   a_bounds=self.config.amplitude_bounds(), b_bounds=self.config.decay_bounds(),
                                   vary_peak=vary_peak, peak_shift_max_degrees=peak_max, toroidal_floor=floor)
                template = comps[0][2]
            else:
                fixed = (cfg.get("fixed") or {}).get(model) or {}
                template = self._parametric_template(model, cfg, names, matrices, fixed)
                fit = ParametricFit(model, template, matrices, data, self.config.scale_def, float(self.info["injectionLocation"]),
                                    bounds=(cfg.get("bounds") or {}).get(model), fixed=fixed, supersample=cfg.get("supersample"),
                                    a_bounds=self.config.amplitude_bounds(), b_bounds=self.config.decay_bounds(),
                                    vary_peak=vary_peak, peak_shift_max_degrees=peak_max, toroidal_floor=floor)
            fit.warn_at_bounds = self._warn_at_bounds()
            templates[model] = template
            fits[model] = fit
        return SimpleNamespace(cfg=cfg, names=names, matrices=matrices, fits=fits, templates=templates)

    def _adopt_parametric(self, evalTime: float, setup, results: list, winner: str | None = None, announce: bool = True) -> None:
        """
        Make one fitted model the single candidate of the normal pipeline at
        evalTime: the one with the lowest AIC, or `winner` (emis3d.smooth
        chooses one model for all its times; keep_best takes the others in
        turn, with announce False so the comparison is logged once).
        `results` holds every fitted model's result (ParametricResult),
        `setup` the fit objects they came from (_parametric_setup).
        """
        from emis3d.parametric import CompositeFit, comparison_table

        cfg, matrices, templates, fits = setup.cfg, setup.matrices, setup.templates, setup.fits
        results = sorted(results, key=lambda r: r.aic)
        result = next(r for r in results if r.model == winner) if winner else results[0]
        if announce:  # what keep_best needs to evaluate the other models (_next_best_parametric), until the time is finished
            if not hasattr(self, "_parametric_adopted"):
                self._parametric_adopted = {}
            self._parametric_adopted[evalTime] = (setup, results, result.model)
        fits[result.model]._apply(result.values)  # its template at its own result, whatever was fitted after it
        template = templates[result.model]
        best_fit = fits[result.model]
        if not hasattr(self, "_parametric_fits"):
            self._parametric_fits = {}
        self._parametric_fits[evalTime] = best_fit
        # The winner, single model or composite, as one self-contained radDist: its shape, toroidal
        # profile (decay, peak location, floor, step amplitudes) and amplitudes all come from the
        # parametric fit. The pipeline then only evaluates it (constant scale, no peak shift), so no
        # second toroidal fit is laid over the model's own
        fitted_template = template
        template = radDist_module.Composite(best_fit, result.values, config={
            "tokamakName": self.info["tokamakName"], "units": "Brightness", "injectionLocation": float(self.info["injectionLocation"]),
            "eqFileName": cfg.get("equilibrium"), "saveRunsDirectoryName": "parametric", "numBins": 100, "rayMethod": "matrix"})
        if not isinstance(best_fit, CompositeFit) and getattr(best_fit, "field_aligned", False):
            template.info["phi_source"] = fitted_template.info.get("phi_source")  # the figure shows its source plane
        if not hasattr(self, "_scale_override"):
            self._scale_override = {}
        self._scale_override[evalTime] = "constant"
        if announce:
            logger.info("→ Models at t=%s, best first:\n%s", evalTime, comparison_table(results))
        # The best model's template holds its fitted shape (each fit leaves its template at its result)
        if not hasattr(self, "parametric"):
            self.parametric = {}
        if not hasattr(self, "parametric_models"):
            self.parametric_models = {}
        self.parametric[evalTime] = result
        self.parametric_models[evalTime] = results

        # --- The fitted shape as the normal pipeline's single candidate
        if not hasattr(self, "_parametric_radDist"):
            self._parametric_radDist = {}
        self._parametric_radDist[evalTime] = template
        template.calc_radiated_power()
        template.observe_with_matrix(matrices[-1])
        template._get_observed_phi_loc()
        template.info["radDistFormat"] = RADDIST_FORMAT
        template.info["parametric"] = {"model": result.model, "values": result.values, "stderr": result.stderr, "at_bounds": result.at_bounds,
                                       "compared": {r.model: {"aic": r.aic, "chi2": r.chi2} for r in results}}
        candidate = RadDistFitting()
        candidate.info.update(template.info)
        candidate.data = template.data
        candidate._load_ok = True
        candidate._map_signals()
        self.data["synthetic"] = {"locIndependent": {0: candidate}, "locDependent": {}}

    def _parametric_matrices(self) -> tuple[list, list]:
        """The names and the geometry matrices of the run config's parametric block, coarsest first."""
        from emis3d.geometry import cached_matrix, matrix_path

        names = self.config.parametric.get("matrices") or ["medium"]
        matrices = []
        for name in names:
            path = matrix_path(self.ws, self.info["tokamakName"], name)
            if not path.is_file():
                raise FileNotFoundError(f"no geometry matrix {name!r} for {self.info['tokamakName']} at {path}; "
                                        f"build it with: emis3d build-matrix {self.info['tokamakName']} --resolution {name}")
            matrices.append(cached_matrix(path))
        return names, matrices

    def _parametric_map_paths(self, cfg: dict, names: list, matrices: list) -> list[str]:
        """The field-line mapping of each matrix for this run's field-aligned models (built and cached when missing or stale)."""
        from emis3d.fieldline_map import get_or_build

        paths = []
        for name, G in zip(names, matrices, strict=True):
            _, mpath = get_or_build(self.ws, G, self.info["tokamakName"], name, cfg["equilibrium"], float(self.info["injectionLocation"]),
                                    transits=int(cfg.get("transits", 1)), substeps=int(cfg.get("substeps", 2)),
                                    psi_max=cfg.get("psi_max"), progress=lambda text: logger.info(text))
            paths.append(str(mpath))
        return paths

    def _build_parametric_mappings(self) -> None:
        """
        Build now the field-line mappings the listed models need, where they
        are missing or stale. pipeline.run calls this before it starts worker
        processes for the times: each would otherwise trace the same field
        lines and write the same file.
        """
        from emis3d.parametric import MODELS

        cfg = self.config.parametric
        composites = cfg.get("composites") or {}
        models = {comp["model"] for name in cfg["models"] if name in composites for comp in composites[name]["components"]}
        models |= {name for name in cfg["models"] if name not in composites}
        if any(MODELS.get(model, {}).get("field_aligned") and not MODELS[model].get("traced") for model in models):
            self._parametric_map_paths(cfg, *self._parametric_matrices())

    def _parametric_template(self, model: str, cfg: dict, names: list, matrices: list, fixed: dict):
        """A model's radDist template for the parametric search (its field-line mappings built once and cached)."""
        import emis3d.radDist as radDist_module
        from emis3d.geometry import matrix_path
        from emis3d.parametric import MODELS

        spec = MODELS[model]
        template_cfg = {
            "distType": spec["distType"], "tokamakName": self.info["tokamakName"], "units": "Brightness",
            "injectionLocation": float(self.info["injectionLocation"]), "eqFileName": cfg.get("equilibrium"),
            "saveRunsDirectoryName": "parametric", "rayMethod": "matrix", "matrixPath": str(matrix_path(self.ws, self.info["tokamakName"], names[-1])),
            "BOLOMETER_PROPS": {"pixelSamples": 1, "seed": 0}, "numBins": 100,
        }
        # A starting shape (the middle of each default range), so the template builds
        template_cfg.update({k: (b[0] + b[1]) / 2 for k, b in spec["params"].items() if b})
        if spec.get("source"):
            template_cfg["source"] = spec["source"]
        if spec.get("source") == "spray":
            import dataclasses

            if self.injector is None:
                raise ValueError(f"the {model} model needs the run config's injector: (an injector in {self.info['tokamakName']}'s settings)")
            template_cfg["injector"] = dataclasses.asdict(self.injector)
        template_cfg.update(fixed or {})
        if spec.get("traced"):  # its field line is traced at every trial: the turns to follow, and no mapping
            template_cfg["numTransits"] = int(cfg.get("transits", 1))
        elif spec.get("field_aligned"):
            paths = self._parametric_map_paths(cfg, names, matrices)
            template_cfg["mapPath"], template_cfg["mapPaths"] = paths[-1], paths
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return radDist_module.from_info({**template_cfg, "startR": template_cfg.get("startR", 0.0), "startZ": template_cfg.get("startZ", 0.0)})

    @staticmethod
    def _mark_ranges_unavailable(best: dict, why: str) -> None:
        """Ranges that cannot be computed are reported as unavailable, not as a zero-width interval around the best fit."""
        ranges = best.get("ranges")
        if ranges is None:
            return
        ranges["unavailable"] = why
        for key in ("total", "statistical"):
            for q in ("tpf", "total_power"):
                ranges.get(key, {}).pop(q, None)
        ranges.pop("profile_band", None)
        logger.warning("Ranges unavailable: %s", why)

    def _parametric_ranges(self, evalTime: float) -> None:
        """
        For a parametric fit, the TPF, total-power and profile ranges come from
        the parametric fit's own covariance: shape, toroidal parameters
        (decay, source plane, step amplitudes) and amplitudes together. Each
        draw's toroidal power profile is re-evaluated through the model's
        voxel fields (on the finest matrix) and mapped onto the pipeline's
        profile by its ratio to the best fit's, so the best fit is reproduced
        exactly. The pipeline's own ranges only see an overall amplitude
        (and, for some models, a decay) with the shape held fixed.
        """
        result = getattr(self, "parametric", {}).get(evalTime)
        fit = getattr(self, "_parametric_fits", {}).get(evalTime)
        best = self.bestFits.get(evalTime, {}) if hasattr(self, "bestFits") else {}
        if result is None or fit is None or "ranges" not in best:
            return
        if result.fit is None or getattr(result.fit, "covar", None) is None:
            # (sample_parameters would return copies of the best fit: a zero-width range that reads as certainty)
            self._mark_ranges_unavailable(best, "the parametric fit's covariance could not be computed (often: parameters on their bounds)")
            return
        cfg = uncertainty.UncertaintyConfig.from_info(self.info)
        n = int(min(cfg.n_samples, 300))  # each draw re-evaluates the model: a few ms each
        samples, flags = uncertainty.sample_parameters(result.fit, n, np.random.default_rng(cfg.seed))
        if not samples:
            for flag in flags:
                logger.info("Parametric ranges at t=%s: %s", evalTime, flag)
            self._mark_ranges_unavailable(best, "the parametric fit's covariance could not be computed (often: parameters on their bounds)")
            return
        G = fit.matrices[-1]
        P_best_sec = fit.sector_profile(G, result.values)
        fit._apply(result.values)  # leave the templates at the best fit

        rad = best["radiation_distribution"]
        phi = np.asarray(rad["phi"], dtype=float)
        P_best = np.asarray(rad["total_power"], dtype=float)
        sec_phi = np.concatenate([G.grid.phi_centers - 2.0 * np.pi, G.grid.phi_centers, G.grid.phi_centers + 2.0 * np.pi])
        floor = 1e-9 * max(float(np.max(np.abs(P_best_sec))), 1e-300)
        total_best = float(rad.get("quantities", {}).get("total_power", np.mean(P_best) * 2.0 * np.pi))
        profiles, tpf, total = [], [], []
        for smp in samples:
            values = {**result.values, **{k: float(v) for k, v in smp.items()}}
            P_sec = fit.sector_profile(G, values)
            ratio = np.where(np.abs(P_best_sec) > floor, P_sec / np.where(np.abs(P_best_sec) > floor, P_best_sec, 1.0), 1.0)
            P = P_best * np.interp(phi % (2.0 * np.pi), sec_phi, np.tile(ratio, 3))
            if not np.isfinite(P).all() or P.mean() <= 0:
                continue
            profiles.append(P)
            tpf.append(P.max() / P.mean())
            total.append(total_best * P.mean() / P_best.mean())
        fit._apply(result.values)
        if not profiles:
            return

        def entry(v, best_value):
            v = np.asarray(v)
            out = {"median": float(np.median(v)), "n": int(v.size)}
            for c in cfg.intervals:
                lo, hi = np.percentile(v, [50 * (1 - c), 50 * (1 + c)])
                out[f"{int(round(100 * c))}%"] = (float(min(lo, best_value)), float(max(hi, best_value)))
            return out

        ranges = best["ranges"]
        best_tpf = float(P_best.max() / P_best.mean()) if P_best.mean() > 0 else float("nan")
        for key in ("total", "statistical"):
            ranges[key]["tpf"] = entry(tpf, best_tpf)
            ranges[key]["total_power"] = entry(total, total_best)
        prof = np.asarray(profiles)
        band = {"phi": phi, "median": np.median(prof, axis=0)}
        for c in (0.68, 0.95):
            lo, hi = np.percentile(prof, [50 * (1 - c), 50 * (1 + c)], axis=0)
            band[f"{int(round(100 * c))}%"] = (np.minimum(lo, P_best), np.maximum(hi, P_best))
        ranges["profile_band"] = band
        ranges["note"] = "parametric fit: TPF, total power and profile ranges from the fit's covariance (shape, toroidal parameters and amplitudes)"
        for flag in flags:
            logger.info("Parametric ranges at t=%s: %s", evalTime, flag)

    @staticmethod
    def _apply_fitted_step(radDist, toroidal: dict) -> None:
        """
        Build a fitted step scale into a radDist: every toroidal segment of its
        signals, and its toroidal power profile, is multiplied by the relative
        amplitude of the nearest camera location (normalized to the largest).
        The pipeline then treats it with a constant scale, so the profile, TPF,
        ranges and figure show the step.
        """
        locs = np.deg2rad(np.asarray(toroidal["locations_deg"], dtype=float))
        amps = np.asarray(toroidal["amplitudes"], dtype=float)
        amps = amps / amps.max() if amps.max() > 0 else np.ones_like(amps)

        def factor(phi):
            phi = np.asarray(phi, dtype=float)
            gap = np.abs((phi[..., None] - locs + np.pi) % (2.0 * np.pi) - np.pi)
            return amps[np.argmin(gap, axis=-1)]

        units = radDist.info["units"]
        for name in radDist.info["emissionNames"]:
            sig, phis = radDist.data[units][name], radDist.data["observed_phi_loc"][name]
            for cam in sig:
                sig[cam] = [list(np.asarray(v, dtype=float) * factor(p)) for v, p in zip(sig[cam], phis[cam], strict=True)]
            prof = radDist.data["toroidalRadiatedPower"][name]
            prof["P_pol"] = list(np.asarray(prof["P_pol"], dtype=float) * factor(prof["phi_array"]))
            if "P_total" in prof:
                prof["P_total"] = float(np.mean(prof["P_pol"]) * 2.0 * np.pi)

    # ------------------------------------------------------------------
    # Configuration / data loading
    # ------------------------------------------------------------------

    def _load_config_file(
        self,
        tokamakName: str | None = None,
        runConfigName: str | None = None,
        pathFileName: str | os.PathLike | None = None,
    ) -> None:
        """
        Loads the YAML configuration file for the given tokamak

        Either supply ``pathFileName`` directly, or supply both
        ``tokamakName`` and ``runConfigName`` to have the path constructed
        automatically.
        """

        ws_arg = self._workspace_arg
        if pathFileName is not None:
            config_path = Path(pathFileName).expanduser()
        elif runConfigName is None:
            raise ValueError("runConfigName or pathFileName is required to load a config file")
        elif Path(str(runConfigName)).expanduser().is_file():
            config_path = Path(str(runConfigName)).expanduser()
        else:
            # --- A name inside the workspace's runs location
            pre = ws_arg if isinstance(ws_arg, Workspace) else Workspace.resolve(workspace=ws_arg)
            config_path = pre.path("runs", tokamak=tokamakName) / runConfigName

        if not config_path.is_file():
            raise FileNotFoundError(f"Config file not found: {config_path}")

        raw = config_loader(str(config_path), verbose=self.verbose)

        if raw is None:
            raise RuntimeError(f"Could not load the configuration file: {config_path}")

        # --- Validate, and fill in defaults for every configuration option
        try:
            self.config = RunConfig.from_dict(raw)
        except (TypeError, ValueError) as e:
            raise ValueError(f"Invalid run config {config_path}: {e}") from e

        self.info = asdict(self.config)

        # --- A time range that will not be fitted as it reads (tend without Nt)
        time_problem = self.config.time_grid_problem()
        if time_problem:
            logger.warning("Evaluation times: %s", time_problem)

        tokamakName = tokamakName or self.info.get("tokamakName")
        if tokamakName is None:
            raise ValueError("tokamakName must be given, or set in the run config")

        # --- Resolve the workspace from the run config's location and 'paths:' block
        self.run_config_path = config_path.resolve()
        if isinstance(ws_arg, Workspace):
            self.ws = ws_arg
        else:
            self.ws = Workspace.resolve(
                workspace=ws_arg,
                run_config=self.run_config_path,
                run_paths=self.info.get("paths"),
            )
        set_workspace(self.ws)  # tokamaks and radDists built later use the same locations

        # --- The SPI injector, if the run names one: its toroidal angle is the injection location
        self.injector = None
        if self.info.get("injector"):
            from emis3d.injector import machine_injectors

            injectors = machine_injectors(self.ws, tokamakName)
            name = self.info["injector"]
            if name not in injectors:
                raise ValueError(f"injector {name!r} is not in {tokamakName}'s settings (INJECTORS: {sorted(injectors) or 'none'})")
            self.injector = injectors[name]
            given = raw.get("injectionLocation")
            if given is not None and abs(((float(given) - self.injector.phi_deg + 180.0) % 360.0) - 180.0) > 0.5:
                raise ValueError(f"injectionLocation {given} does not match injector {name}'s phi_deg {self.injector.phi_deg:g} "
                                 "(give one or the other, in Emis3D coordinates)")
            self.info["injectionLocation"] = self.injector.phi_deg
            if not self.injector.verified:
                logger.warning("Injector %s: UNVERIFIED geometry%s", name, f" ({self.injector.note})" if self.injector.note else "")

        # --- Can the cameras determine the toroidal profile? (more free parameters than points they sample)
        if self.config is not None:
            from emis3d.diagnostic import camera_angles

            problem = self.config.toroidal_identifiability(camera_angles(self.ws, tokamakName), float(self.info["injectionLocation"]))
            if problem:
                logger.warning("Toroidal profile: %s", problem)

        self.info["tokamakName"] = tokamakName
        self.info["runConfigName"] = runConfigName

    def _load_radDists(self) -> None:
        """
        Loads each radDist within the directories listed in the config file:
        radDistDirectories_LocIndependent, and radDistDirectories_LocDependent.
        """

        if self.verbose:
            logger.debug("Loading radDists")

        # --- Initialise synthetic signal arrays
        self.data.update({"synthetic": {"locDependent": {}, "locIndependent": {}}})
        self.files = []

        if not self.info:
            raise RuntimeError("Load a run config before loading radDists")
        loc_indep = list(self.info.get("radDistDirectories_LocIndependent") or [])
        loc_dep = list(self.info.get("radDistDirectories_LocDependent") or [])
        if not (loc_indep or loc_dep):
            raise RuntimeError("No radDist folders in the run config: set " "radDistDirectories_LocIndependent and/or radDistDirectories_LocDependent")

        base = self._workspace().path("raddists", tokamak=self.info["tokamakName"])

        # --- Location independent radDists
        count_ = 0
        for dir_ in loc_indep:
            for rd in self._load_radDist_folder(base, dir_, "radDistDirectories_LocIndependent"):
                self.data["synthetic"]["locIndependent"][count_] = rd
                count_ += 1

        # --- Location dependent radDists
        for ii, dir_ in enumerate(loc_dep):
            loaded = self._load_radDist_folder(base, dir_, "radDistDirectories_LocDependent")
            self.data["synthetic"]["locDependent"][f"loc_{ii}"] = dict(enumerate(loaded))

        if self.verbose:
            logger.debug("Done loading radDists")

    @staticmethod
    def _load_radDist_folder(base: Path, dir_: str, key: str) -> list:
        """
        Every radDist under base/dir_. Raises if the folder is missing or
        nothing in it loads; skips (with a warning) individual files that fail.
        """
        folder = base / dir_
        if not folder.is_dir():
            available = sorted(str(p.relative_to(base)) for p in base.glob("**/") if p != base) if base.is_dir() else []
            close = difflib.get_close_matches(str(dir_), available, n=3, cutoff=0.5)
            hint = f" Did you mean: {', '.join(close)}?" if close else ""
            listing = f" Folders in {base}: {available[:10]}" if available else f" ({base} does not exist)"
            raise FileNotFoundError(f"radDist folder '{dir_}' (from {key}) not found: {folder}.{hint}{listing}")

        files = get_filenames_in_directory(str(folder))
        if not files:
            raise FileNotFoundError(f"radDist folder '{dir_}' (from {key}) has no radDist files: {folder}")

        loaded, failures = [], []
        for file_ in files:
            try:
                rd = RadDistFitting(radDistPath=file_)
                if not rd._load_ok:
                    raise ValueError(rd.load_error or "could not be read")
                loaded.append(rd)
            except (OSError, ValueError, KeyError, TypeError) as e:
                failures.append(f"{file_}: {e}")
                warnings.warn(f"Skipping radDist {file_}: {e}", stacklevel=2)
                logger.warning("Skipping radDist %s: %s", file_, e)

        if not loaded:
            shown = "\n  ".join(failures[:3])
            raise RuntimeError(f"None of the {len(files)} files in radDist folder '{dir_}' loaded. First errors:\n  {shown}")
        logger.info("Loaded %d radDists from %s (%d skipped)", len(loaded), folder, len(failures))
        return loaded

    def _load_bolometer_data(self) -> None:
        """
        Load pre-calibrated SXR/bolometer data from the workspace's
        'measurements' location. ``dataFileName`` in the run config is relative
        to it (or absolute).
        """

        if not self.info or "BOLOMETERS" not in self.info:
            raise RuntimeError("No BOLOMETERS found in the config file")

        self.data["observed"] = {}
        for bolo_ in self.info["BOLOMETERS"]:
            pathFileName = str(
                self._workspace().path(
                    "measurements",
                    tokamak=self.info["tokamakName"],
                    shot=self.info.get("shot"),
                )
                / self.info["BOLOMETERS"][bolo_]["dataFileName"]
            )
            if not os.path.isfile(pathFileName):
                raise FileNotFoundError(f"Bolometer data file not found: {pathFileName}")

            logger.debug("Loading bolometer data: %s", pathFileName)

            temp_ = read_h5(pathFileName)

            for ii, ch_ in enumerate(temp_["channelOrder"]):
                temp_["channelOrder"][ii] = ch_.decode("utf-8")

            temp_["DATA_CALIBRATED"] *= self.info["BOLOMETERS"][bolo_].get("scalingFactor", 1.0)

            # --- The errors saved with the data (use_data_errors), scaled like the data
            if "DATA_CALIBRATED_ERROR" in temp_:
                saved_error = np.asarray(temp_["DATA_CALIBRATED_ERROR"], dtype=float)
                if saved_error.shape != np.shape(temp_["DATA_CALIBRATED"]):
                    if self.info.get("use_data_errors"):
                        raise ValueError(f"{pathFileName}: DATA_CALIBRATED_ERROR has shape {saved_error.shape}, but DATA_CALIBRATED {np.shape(temp_['DATA_CALIBRATED'])}")
                    del temp_["DATA_CALIBRATED_ERROR"]
                else:
                    temp_["DATA_CALIBRATED_ERROR"] = np.abs(saved_error * self.info["BOLOMETERS"][bolo_].get("scalingFactor", 1.0))
            elif self.info.get("use_data_errors"):
                raise ValueError(f"use_data_errors: {pathFileName} has no DATA_CALIBRATED_ERROR (scripts/process_bolometer_data.py saves it with errors: {{save: true}})")

            # --- Bad channels: listed under badChannels, or zero for the whole
            # shot (the DIII-D saver zeroes channels it was told are bad)
            chans = list(temp_["channelOrder"])
            listed = set(self.info["BOLOMETERS"][bolo_].get("badChannels", []))
            unknown = listed - set(chans)
            if unknown:
                raise ValueError(f"badChannels for {bolo_} are not in its data file: {sorted(unknown)}")
            zero = {ch for ch, row in zip(chans, np.asarray(temp_["DATA_CALIBRATED"])) if np.all(row == 0)}
            if zero - listed:
                logger.warning(
                    "%s: channels %s are zero for the whole shot and are treated as bad; " "list them under badChannels to silence this",
                    bolo_,
                    sorted(zero - listed),
                )
            temp_["badChannels"] = listed | zero

            self.data["observed"][bolo_] = temp_

    # A time-fitting worker loads the same files as the run that started it, which has said this already
    warn_data_units = True

    def _model_units(self) -> str | None:
        """
        The quantity the synthetic signals are in: Brightness with the
        parametric solver, otherwise what the library's radDists were made
        in (None when they are not all in the same one, or none is loaded).
        """
        config = getattr(self, "config", None)
        if config is not None and config.solver == "parametric":
            return "Brightness"
        synth = self.data.get("synthetic", {})
        radDists = list(synth.get("locIndependent", {}).values())
        for group in synth.get("locDependent", {}).values():
            radDists += list(group.values())
        found = {rd.info.get("units") for rd in radDists}
        return found.pop() if len(found) == 1 else None

    def _channel_etendues(self, bolo: str, channels: list, wanted: str) -> np.ndarray:
        """Each channel's etendue [m2 sr] from the finest geometry matrix (NaN: the channel has no row in it)."""
        config = getattr(self, "config", None)
        if config is None or config.solver != "parametric":
            raise ValueError(f"{bolo}: {wanted} takes each channel's etendue, which solver: library does not have. "
                             "Make the library in the unit of the data (units: in the library config), or use solver: parametric")
        _, matrices = self._parametric_matrices()
        by_tag = dict(zip(matrices[-1].channels, np.asarray(matrices[-1].etendues, dtype=float), strict=True))
        return np.array([by_tag.get(str(c), np.nan) for c in channels], dtype=float)

    def _convert_data_units(self) -> None:
        """
        Bring each camera's data from the unit the run config gives its file
        (data_units, for the run or in the camera's BOLOMETERS entry) to the
        unit of the models, errors included (emis3d.units). Without
        data_units the numbers are left as they are, as before, and a file
        whose own label (DATA_CALIBRATED_UNITS, which the DIII-D saver
        writes) names another unit is warned about. What was done is kept in
        self.data_units, by camera.
        """
        target = self._model_units()
        self.data_units = {}
        for bolo_, obs in self.data.get("observed", {}).items():
            entry = self.info["BOLOMETERS"][bolo_] or {}
            file_name = os.path.basename(str(entry.get("dataFileName", bolo_)))
            declared = entry.get("data_units", self.info.get("data_units"))
            try:
                label = data_units.parse(np.asarray(obs["DATA_CALIBRATED_UNITS"]).item()) if "DATA_CALIBRATED_UNITS" in obs else None
            except ValueError:
                label = None  # a label this does not read says nothing either way
            record = {"declared": None, "file_label": label.text if label else None, "units": target, "factor": None}
            self.data_units[bolo_] = record

            if declared is None:
                if label is not None and target is not None and self.warn_data_units and not label.same_as(data_units.DataUnit(target, 1.0, target)):
                    constant = "" if data_units.needs_etendue(label, target) else f" (a factor of {data_units.factor(label, target):.4g} in the radiated power)"
                    logger.warning("%s: %s says its data are in %s, but they are read as %s [%s], the unit of the models%s. "
                                   "Give the files' unit in the run config to have them converted: data_units: '%s'",
                                   bolo_, file_name, label.label, target, data_units.SI_UNIT[target], constant, label.text)
                continue

            unit = data_units.parse(declared)
            record["declared"] = unit.text
            if target is None:
                raise ValueError(f"data_units: the library's radDists are not all in the same unit, so there is no one unit to bring the data ({unit.label}) to")
            if label is not None and self.warn_data_units and not label.same_as(unit):
                logger.warning("%s: %s says its data are in %s; the run config says %s, which is used", bolo_, file_name, label.label, unit.label)
            etendue = None
            if data_units.needs_etendue(unit, target):
                etendue = self._channel_etendues(bolo_, list(obs["channelOrder"]), f"converting its data from {unit.label} to {target}")
                missing = {str(c) for c, e in zip(obs["channelOrder"], etendue, strict=True) if not np.isfinite(e) or e <= 0}
                etendue = np.where(np.isfinite(etendue) & (etendue > 0), etendue, np.nan)
                obs["badChannels"] = set(obs.get("badChannels", set())) | missing  # no etendue, no value in the models' unit
            by = data_units.factor(unit, target, etendue)
            record["factor"] = by if np.ndim(by) == 0 else np.asarray(by, dtype=float)
            by = by if np.ndim(by) == 0 else np.asarray(by, dtype=float)[:, None]
            obs["DATA_CALIBRATED"] = np.asarray(obs["DATA_CALIBRATED"], dtype=float) * by
            if "DATA_CALIBRATED_ERROR" in obs:
                obs["DATA_CALIBRATED_ERROR"] = np.abs(np.asarray(obs["DATA_CALIBRATED_ERROR"], dtype=float) * by)
            shown = f"x {record['factor']:.4g}" if np.ndim(record["factor"]) == 0 else "by each channel's etendue"
            logger.info("%s: data in %s, brought to %s [%s] (%s)", bolo_, unit.label, target, data_units.SI_UNIT[target], shown)

    def units_summary(self) -> dict:
        """
        The units of a run's numbers, for its results: the fitted signals,
        the radiated power, and what the run config gave each camera's data.
        The power is in watts only when the data's unit is known, so a
        camera without data_units is named.
        """
        cameras = getattr(self, "data_units", {}) or {}
        target = self._model_units()
        unstated = sorted(name for name, rec in cameras.items() if rec["declared"] is None)
        power = "W" if not unstated else f"W if the files of {', '.join(unstated)} are in {data_units.SI_UNIT.get(target, 'the unit of the models')} (data_units is not given for them)"
        return {"signals": f"{target} [{data_units.SI_UNIT[target]}]" if target in data_units.SI_UNIT else None, "total_power": power,
                "data_units": {name: rec["declared"] for name, rec in cameras.items()},
                "file_labels": {name: rec["file_label"] for name, rec in cameras.items() if rec["file_label"]}}

    def _create_master_channel_order(self) -> None:
        """
        Build a master channel list from the loaded bolometer data.
        All radDists and raw data will be ordered to match this list.

        List is of the format:
        [[bolo1_1, bolo1_2, ...], [bolo2_1, bolo2_2, ...], ...]
        """

        if not self.info or "BOLOMETERS" not in self.info:
            raise RuntimeError("No BOLOMETERS found in the config file")

        self.channel_order = {
            "bolometer_order": [],
            "channel_list": [],
        }

        for bolo in self.data["observed"]:
            self.channel_order["bolometer_order"].append(bolo)
            self.channel_order["channel_list"].append(list(self.data["observed"][bolo]["channelOrder"]))

    def _prune_channel_order_to_radDists(self) -> None:
        """
        Delete master-order channels that are absent from the radDist synthetic
        data, so nothing is passed to the minimizer for them.
        """

        if not hasattr(self, "data") or "synthetic" not in self.data:
            return

        # --- Gather every loaded radDist
        radDists = []
        synth = self.data["synthetic"]
        for loc in synth.get("locDependent", {}):
            for number_ in synth["locDependent"][loc]:
                radDists.append(synth["locDependent"][loc][number_])
        for number_ in synth.get("locIndependent", {}):
            radDists.append(synth["locIndependent"][number_])

        if not radDists:
            return

        # --- Channels available in EVERY radDist (intersection)
        available = None
        for radD in radDists:
            if not getattr(radD, "_load_ok", True) or not hasattr(radD, "data_maps"):
                continue
            radD_avail = None
            for emissionName in radD.info["emissionNames"]:
                keys = set(radD.data_maps[emissionName]["data"].keys())
                radD_avail = keys if radD_avail is None else radD_avail & keys
            if radD_avail is None:
                continue
            available = radD_avail if available is None else available & radD_avail

        if available is None:
            return
        self._prune_channel_order(available, "the radDist synthetic data")

    def _prune_channel_order(self, available: set, source: str) -> list:
        """
        Drop data channels that are not in `available` (channels the model can
        predict: in the radDists, or rows of the geometry matrix), dropping
        emptied bolometers and keeping bolometer_order parallel to
        channel_list. Returns the dropped channels; logs a warning naming them.
        """
        dropped = []
        new_channel_list = []
        new_bolometer_order = []
        for ii, bolo_chans in enumerate(self.channel_order["channel_list"]):
            kept = [ch for ch in bolo_chans if ch in available]
            dropped.extend([ch for ch in bolo_chans if ch not in available])
            if kept:
                new_channel_list.append(kept)
                new_bolometer_order.append(self.channel_order["bolometer_order"][ii])

        self.channel_order["channel_list"] = new_channel_list
        self.channel_order["bolometer_order"] = new_bolometer_order

        if dropped:
            logger.warning(
                "Dropped %d channel(s) absent from %s; they will not be passed to the minimizer: %s",
                len(dropped),
                source,
                ", ".join(str(ch) for ch in dropped),
            )
        return dropped

    # ------------------------------------------------------------------
    # Fit preparation
    # ------------------------------------------------------------------

    def _average_observed_data(self, arrayName: str = "", evalTime: float | None = None) -> list:
        """
        Average SXR/bolometer data over a window [evalTime-dt, evalTime+dt].

        Returns a flat list of averaged channel values, or zeros if evalTime
        is None or dt is not configured.
        """

        if evalTime is None:
            return [0] * self.data["observed"][arrayName]["NUM_CHANNELS"]

        time_ = self.data["observed"][arrayName]["TIME"]

        if not self.info or self.info["dt"] is None:
            raise ValueError("Set dt (the averaging half-width) in the run config")

        dt_ = self.info["dt"]
        start = np.abs(time_ - (evalTime - dt_)).argmin()
        end = np.abs(time_ - (evalTime + dt_)).argmin()

        # --- Average the data, include endpoint to prevent errors when dt is too small.
        # A channel with no valid samples stays NaN and is treated as bad.
        window = np.asarray(self.data["observed"][arrayName]["DATA_CALIBRATED"][:, start : end + 1], dtype=float)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            vals = np.nanmean(window, axis=1)

        return convert_arrays_to_list(vals)

    def _channel_noise(self, arrayName: str, evalTime: float) -> np.ndarray | None:
        """
        Per-channel noise of the averaged signal at evalTime: the standard
        deviation of the raw samples in the run config's noise_window (a quiet
        period), divided by sqrt(number of samples averaged). None without a
        noise_window.
        """
        window = self.info.get("noise_window")
        if not window:
            return None
        obs = self.data["observed"][arrayName]
        time_ = np.asarray(obs["TIME"], dtype=float)
        quiet = (time_ >= window[0]) & (time_ <= window[1])
        if quiet.sum() < 3:
            raise ValueError(f"noise_window {window} holds fewer than 3 samples for {arrayName}")
        std = np.nanstd(np.asarray(obs["DATA_CALIBRATED"], dtype=float)[:, quiet], axis=1, ddof=1)

        dt_ = self.info["dt"]
        start = np.abs(time_ - (evalTime - dt_)).argmin()
        end = np.abs(time_ - (evalTime + dt_)).argmin()
        return std / np.sqrt(end - start + 1)

    def _data_error(self, arrayName: str, evalTime: float) -> np.ndarray | None:
        """
        Per-channel error of the averaged signal at evalTime from the error
        traces saved with the data (DATA_CALIBRATED_ERROR), for the run
        config's use_data_errors: their root mean square over the averaging
        window [t - dt, t + dt]. It is not divided by sqrt(number of samples):
        the traces usually come from filtered data (their neighbouring
        samples are not independent) and include what filtering removed,
        which averaging does not reduce. A channel without a saved error
        (NaN) gets 0 here, so its floor stays the run's. None when
        use_data_errors is off.
        """
        if not self.info.get("use_data_errors"):
            return None
        obs = self.data["observed"][arrayName]
        time_ = np.asarray(obs["TIME"], dtype=float)
        dt_ = self.info["dt"]
        start = np.abs(time_ - (evalTime - dt_)).argmin()
        end = np.abs(time_ - (evalTime + dt_)).argmin()
        window = np.asarray(obs["DATA_CALIBRATED_ERROR"], dtype=float)[:, start : end + 1]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            rms = np.sqrt(np.nanmean(window**2, axis=1))
        return np.nan_to_num(rms, nan=0.0, posinf=0.0)

    def _prepare_data_for_fit(self, evalTime: float) -> None:
        """
        Average and organise observed data for the minimization fit.

        Creates
        -------
        self.fitData[evalTime]['observed']       : Averaged calibrated data
        self.fitData[evalTime]['observed_error'] : Error estimates
        """

        if not hasattr(self, "fitData"):
            self.fitData = {}

        # NOTE:
        """
        - Observed is what is used in the minimization process, it is a set of
          nested list, the same way that self.channel_order['channel_list'] is organized
        - Bolo data is organzied to make plotting easier since it is a dict of each bolometer.
        """

        self.fitData[evalTime] = {
            "observed": [],
            "observed_error": [],
            "boloData": {},
            "boloData_error": {},
            "boloChannels": {},  # the channel names of boloData, camera by camera (_fit_channel_names)
        }

        # --- Average and map the data to a dict
        data_, noise_, bad_ = {}, {}, set()
        for bolo_ in self.data["observed"]:
            obs = self.data["observed"][bolo_]
            temp = self._average_observed_data(arrayName=bolo_, evalTime=evalTime)
            data_.update(dict(zip(obs["channelOrder"], temp)))
            noise = self._channel_noise(bolo_, evalTime)
            saved = self._data_error(bolo_, evalTime)  # the errors saved with the data (use_data_errors)
            if saved is not None:
                noise = saved if noise is None else np.maximum(noise, saved)
            if noise is not None:
                noise_.update(dict(zip(obs["channelOrder"], noise)))
            bad_ |= set(obs.get("badChannels", ()))

        self.fitData[evalTime]["dataMap"] = data_

        # --- The error floor is a fraction of a peak: each camera's own (default), so arrays with
        # different signal levels all count, or the peak over every camera (error_floor_scope: global)
        def peak_of(chans):
            vals = [data_[ch] for ch in chans if ch not in bad_ and np.isfinite(data_[ch])]
            return max(vals, default=0.0)

        global_peak = peak_of([ch for bolo_ in self.channel_order["channel_list"] for ch in bolo_])
        scope = str(self.info.get("error_floor_scope", "camera"))

        for ii, bolo_chans in enumerate(self.channel_order["channel_list"]):
            bolo_name = self.channel_order["bolometer_order"][ii]
            settings = (self.info.get("BOLOMETERS") or {}).get(bolo_name) or {}
            temp = [data_[ch] for ch in bolo_chans]
            noise = [noise_[ch] for ch in bolo_chans] if noise_ else None
            err = Util_emis3D.channel_error(
                self.info["error_definition"],
                temp,
                peak_of(bolo_chans) if scope == "camera" else global_peak,
                floor=float(settings.get("error_floor", self.info["error_floor"])),
                relative=float(settings.get("error_relative", self.info["error_relative"])),
                noise=noise,
            )
            # --- Bad or missing channels are left out of the fit
            out = np.array([ch in bad_ or not np.isfinite(data_[ch]) for ch in bolo_chans])
            err[out] = np.inf
            temp_e = err.tolist()

            self.fitData[evalTime]["observed"].append(temp)
            self.fitData[evalTime]["observed_error"].append(temp_e)

            # --- Temp is a nested list of bolometers [[Bolo1-1, Bolo1-2, ...], [Bolo2-1, Bolo2-2], etc.]
            bolo_name = self.channel_order["bolometer_order"][ii]
            self.fitData[evalTime]["boloData"][bolo_name] = temp
            self.fitData[evalTime]["boloData_error"][bolo_name] = temp_e
            self.fitData[evalTime]["boloChannels"][bolo_name] = list(bolo_chans)

        if self.verbose:
            logger.debug("→ Observed data prepared for fitting")

    def _fitted_data_peak(self, evalTime: float) -> float:
        """
        The largest signal among the channels in the fit at evalTime: finite
        data with a finite error. Bad channels (listed under badChannels, zero
        or NaN for the whole shot; they carry an infinite error) are left out,
        as they are from the residual and from the error floor's peak. The
        synthetic signals are normalized to this value, and the amplitude's
        bounds are relative to it, so a bad channel's reading must not set it.
        """
        peak = -np.inf
        data = self.fitData[evalTime]
        for vals, errs in zip(data["observed"], data["observed_error"], strict=True):
            v, e = np.asarray(vals, dtype=float), np.asarray(errs, dtype=float)
            use = np.isfinite(v) & np.isfinite(e) & (e > 0)
            if use.any():
                peak = max(peak, float(v[use].max()))
        if not np.isfinite(peak) or peak <= 0.0:
            raise ValueError(f"No channel in the fit has a positive signal at t={evalTime}: nothing to fit (check the data, badChannels and the time)")
        return peak

    def _prepare_synthetic_for_fits(self, evalTime: float) -> None:
        """Prepare and parameterise every radDist for the minimization."""

        print_minor_error = True

        def print_error(radD):
            logger.info("")
            logger.warning("-" * 10 + "MINOR ERROR" + "-" * 10)
            logger.warning(f"Channels: {radD.info['ERROR CHANNELS']}were not found in the radDist, they will be ignored")
            logger.warning("-" * 31 + "\n")
            logger.info("")

        logger.debug("→ Preparing synthetic data for fitting")

        # --- Scale the synthetic data to observed for better fitting: to the peak of
        # the channels in the fit (bad and missing channels are not part of it)
        max_data_val = self._fitted_data_peak(evalTime)

        # --- The step scale has one amplitude per camera location
        step_locations = self._step_locations()

        if self.info is not None:

            # --- Arrange and create parameters for the location dependent data
            for loc in self.data["synthetic"]["locDependent"]:
                for number_ in self.data["synthetic"]["locDependent"][loc]:
                    radD = self.data["synthetic"]["locDependent"][loc][number_]
                    radD.prepare_for_fits(
                        self.channel_order["channel_list"],
                        data_max=max_data_val,
                    )

                    radD.create_parameters(
                        enable_dphi_scaling=self.info["enable_dphi_scaling"],
                        vary_peak_rad_location=self.info["vary_peak_rad_location"],
                        scale_def=self.info["scale_def"],
                        peak_shift_max_degrees=self.info["peak_shift_max_degrees"],
                        a_bounds=self.config.amplitude_bounds() if self.config else None,
                        b_bounds=self.config.decay_bounds() if self.config else None,
                        toroidal_floor=bool(self.info.get("toroidal_floor", False)),
                        step_locations=step_locations,
                    )
                    if "ERROR CHANNELS" in radD.info and print_minor_error:
                        print_error(radD)
                        print_minor_error = False

            # --- Arrange and create parameters for the location independent data
            for number_ in self.data["synthetic"]["locIndependent"]:
                radD = self.data["synthetic"]["locIndependent"][number_]
                radD.prepare_for_fits(self.channel_order["channel_list"], data_max=max_data_val)
                radD.create_parameters(
                    enable_dphi_scaling=self.info["enable_dphi_scaling"],
                    vary_peak_rad_location=self.info["vary_peak_rad_location"],
                    scale_def=self.info["scale_def"],
                    peak_shift_max_degrees=self.info["peak_shift_max_degrees"],
                    a_bounds=self.config.amplitude_bounds() if self.config else None,
                    b_bounds=self.config.decay_bounds() if self.config else None,
                    toroidal_floor=bool(self.info.get("toroidal_floor", False)),
                    step_locations=step_locations,
                )

                if "ERROR CHANNELS" in radD.info and print_minor_error:
                    print_error(radD)
                    print_minor_error = False

        if self.verbose:
            logger.debug("→ Done preparing synthetic data for fit")

    def _step_locations(self) -> list | None:
        """
        For scale_def "step": the toroidal angles [rad, sorted, in [0, 2 pi)] of
        the cameras with a channel in the fit, from the machine's camera
        configs. The step scale has one amplitude per location. (The angles a
        radDist was observed at will not do: a radDist built through a
        geometry matrix has one per toroidal sector.) None for other scales.
        """
        if not self.info or str(self.info.get("scale_def", "")).lower() != "step":
            return None
        from emis3d.diagnostic import camera_channels

        used = {ch for group in self.channel_order["channel_list"] for ch in group}
        cameras = camera_channels(self._workspace(), self.info["tokamakName"])
        locations = Util_emis3D.unique_locations(np.deg2rad(phi) for phi, tags in cameras.values() if used & set(tags))
        if not locations:
            raise ValueError(f"scale_def step: none of {self.info['tokamakName']}'s camera configs lists a channel of the fit, so the cameras' toroidal locations are unknown")
        return locations

    def _build_synthetic_dict(self, radDist_, locDependence: str, number, location=None) -> dict:
        """
        Helper: build the synthetic_dict entry shared by both locIndependent
        and locDependent radDist loops in _prepare_fits.
        """
        if location is None:
            source = self.data["synthetic"][locDependence][number]
        else:
            source = self.data["synthetic"][locDependence][location][number]

        in_ = {}
        if radDist_.info is not None:
            in_ = radDist_.info
        else:
            raise AttributeError("Self.info should not be none!")

        synthetic_dict = {
            "info": in_,
            "paramName": radDist_.fitSynthetic["params"]["paramName"],
            "injectionLocation": source.info["injectionLocation"],
            "injectionLocation_rad": np.deg2rad(source.info["injectionLocation"]),
            "emissionNames": radDist_.info["emissionNames"],
        }
        if "step_locations" in radDist_.fitSynthetic:  # the step scale's camera locations (create_parameters)
            synthetic_dict["step_locations"] = radDist_.fitSynthetic["step_locations"]

        for emissionName in radDist_.info["emissionNames"]:
            synthetic_dict[emissionName] = {
                "scaleSynth": radDist_.fitSynthetic[emissionName]["scaleSynth"],
                "observed_phi_loc": radDist_.fitSynthetic[emissionName]["observed_phi_loc"],
                "data": radDist_.fitSynthetic[emissionName]["data"],
                "data_error": radDist_.fitSynthetic[emissionName]["data_error"],
            }

            # --- Toroidal radiated-power profile, used by the helical endpoint
            # continuity constraint (Util_emis3D.helical_endpoint_penalty)
            tor_power = radDist_.data["toroidalRadiatedPower"][emissionName]
            synthetic_dict[emissionName]["phi_array"] = tor_power["phi_array"]
            synthetic_dict[emissionName]["P_pol"] = tor_power["P_pol"]

        return synthetic_dict

    def _check_time_in_data(self, evalTime: float) -> None:
        """The averaging window [t - dt, t + dt] must lie within every camera's data."""
        dt_ = self.info.get("dt") or 0.0
        for name, obs in self.data.get("observed", {}).items():
            time_ = np.asarray(obs["TIME"], dtype=float)
            if evalTime - dt_ < time_.min() or evalTime + dt_ > time_.max():
                raise ValueError(
                    f"t = {evalTime} (dt = {dt_}) is outside {name}'s data, "
                    f"which runs from {time_.min():g} to {time_.max():g}"
                )

    def _prepare_fits(self, evalTime: float) -> None:
        """
        Organise data and synthetic signals into self.fits[evalTime] in
        preparation for _minimize_radDists.
        """

        if self.verbose:
            logger.debug("→ Preparing data for fitting")

        self._check_time_in_data(evalTime)
        self._prepare_data_for_fit(evalTime=evalTime)
        self._prepare_synthetic_for_fits(evalTime=evalTime)

        if self.verbose:
            logger.debug("→ Arranging radDists for fitting")

        if not hasattr(self, "fits"):
            self.fits = {}

        # --- Initialize the fitting dictionary
        self.fits[evalTime] = {}
        fitCount = -1

        # --- Location-independent radDists
        for number in self.data["synthetic"]["locIndependent"]:
            fitCount += 1
            radDist_ = self.data["synthetic"]["locIndependent"][number]

            self.fits[evalTime][fitCount] = {
                "info": {
                    "radDists": {
                        "locationdependence": "locIndependent",
                        "radDistNumber": number,
                        "location": None,
                    }
                },
                "parameters": radDist_.fitSynthetic["params"]["params"],
                "synthetic_dict": self._build_synthetic_dict(radDist_, "locIndependent", number),
            }

        # --- Location-dependent radDists
        for loc_ in self.data["synthetic"]["locDependent"]:
            for number in self.data["synthetic"]["locDependent"][loc_]:
                fitCount += 1
                radDist_ = self.data["synthetic"]["locDependent"][loc_][number]

                self.fits[evalTime][fitCount] = {
                    "info": {
                        "radDists": {
                            "locationdependence": "locDependent",
                            "radDistNumber": number,
                            "location": loc_,
                        }
                    },
                    "parameters": radDist_.fitSynthetic["params"]["params"],
                    "synthetic_dict": self._build_synthetic_dict(radDist_, "locDependent", number, location=loc_),
                }

        num_fits = len(self.fits[evalTime])
        if self.info is not None:
            self.info["numFits"] = num_fits
        # --- Ranking score per fit (Util_emis3D.fit_score, lower is better)
        self.fits[evalTime]["scores"] = np.full(num_fits, np.inf)

    # ------------------------------------------------------------------
    # Minimization
    # ------------------------------------------------------------------

    def _minimize_radDists(self, evalTime: float) -> None:
        """
        Fit every candidate radDist in self.fits[evalTime] (Util_emis3D.fit_radDist,
        with the run config's fit_method) and record its score (fit_score: AIC).
        With numProcessorsFitting > 1 the fits run in worker processes
        (Util_emis3D.FitPool), reused for later evaluation times; call close()
        when done to stop them early.
        """
        data_dict = self.fitData[evalTime]
        jobs = [
            (
                ii,
                self.fits[evalTime][ii]["parameters"],
                data_dict,
                self.fits[evalTime][ii]["synthetic_dict"],
                self.info["scale_def"],
                self.info["helical_endpoint_weight"],
                self.info["fit_method"],
            )
            for ii in self.fits[evalTime]
            if isinstance(ii, int)
        ]

        workers = int(self.info.get("numProcessorsFitting", 1) or 1)
        pool = getattr(self, "_fit_pool", None)
        if pool is None or pool.workers != workers:
            self.close()
            pool = Util_emis3D.FitPool(workers)
            self._fit_pool = pool

        from emis3d import progress

        bar = progress.current()
        errors = []
        # (a parametric run has one candidate here, its fitted shape: its progress is the models', reported by _fit_parametric)
        for ii, fit, error in pool.map(jobs, tick=(lambda k, n: bar.within(k / n, f"{k}/{n} radDists")) if len(jobs) > 1 else None):
            if fit is None:
                self.fits[evalTime]["scores"][ii] = np.inf
                errors.append((ii, error))
                continue
            self.fits[evalTime][ii]["fit"] = fit
            self.fits[evalTime]["scores"][ii] = Util_emis3D.fit_score(fit)

        if errors:
            shown = "; ".join(f"fit {ii}: {err}" for ii, err in errors[:3])
            logger.warning("%d of %d fits failed at t=%s (%s)", len(errors), len(jobs), evalTime, shown)

    def close(self) -> None:
        """Stop the fitting worker processes, if any were started."""
        pool = getattr(self, "_fit_pool", None)
        if pool is not None:
            pool.close()
        self._fit_pool = None

    # ------------------------------------------------------------------
    # Post-processing
    # ------------------------------------------------------------------

    def _rebuild_radDist(
        self,
        evalTime: float,
        locationDependence: str = "locIndependent",
        radDistNumber: int = 0,
        location=None,
        bestFit: bool = False,
    ):
        """
        Rebuild a radDist object from stored info so it can be plotted.
        """

        if bestFit:
            if self.info is not None:
                d_ = self.bestFits[evalTime]["info"]["radDists"]
                locationDependence = d_["locationdependence"]
                radDistNumber = d_["radDistNumber"]
                location = d_["location"]

        # --- Gather the radDist information
        if location is None:
            rad_ = self.data["synthetic"][locationDependence][radDistNumber]
        else:
            rad_ = self.data["synthetic"][locationDependence][location][radDistNumber]

        info = rad_.info

        # --- Create the radDist (any type, simulation radDists included). A parametric
        # fit's radDist already exists (a composite cannot be rebuilt from its settings)
        fitted = getattr(self, "_parametric_radDist", {}).get(evalTime)
        if fitted is not None and str(fitted.info.get("distType")) == str(info.get("distType")):
            radDist_ = fitted
        else:
            radDist_ = radDist_module.from_info(info)

        # --- Update the information
        if radDist_.info is not None:
            radDist_.info.update(info)

        # --- Update the data
        radDist_.data = dict(rad_.data)

        # --- Build the tokamak
        if radDist_.info is None:
            raise RuntimeError("the rebuilt radDist has no settings")
        radDist_._build_tokamak(
            tokamakName=radDist_.info["tokamakName"],
            mode="Build",
            reflections=False,
            eqFileName=radDist_.info["eqFileName"],
        )

        # --- Build the field line, if it is a helical distribution
        if isinstance(radDist_, Helical) or isinstance(radDist_, HelicalRing):
            radDist_.setFieldLine()

        return radDist_

    def _post_process_fit_arrangement(self, evalTime: float, fitID: int | None = None, announce: bool = True) -> None:
        """
        Identify the best fit and reorganise synthetic data by bolometer.

        fitID: arrange this fit instead of the best one (keep_best: the
        radDists after the best); it is left in bestFits[evalTime] in the
        same form. announce: False for a fit that is not the best, which is
        neither printed as the best fit nor warned about.
        """

        # --- Find the best fit
        scores = np.asarray(self.fits[evalTime]["scores"], dtype=float)
        if not np.any(np.isfinite(scores)):
            raise RuntimeError(f"Every fit failed at t={evalTime}; see the warnings above for the errors")
        bestFitID = int(np.argmin(scores)) if fitID is None else int(fitID)

        # --- Print the results of the best fit
        if announce:
            print("\n-----------Best Fit-----------")
            report_fit(self.fits[evalTime][bestFitID]["fit"])
            print("------------------------------\n")

        # --- Store the best fit
        if not hasattr(self, "bestFits"):
            self.bestFits = {}

        self.bestFits[evalTime] = self.fits[evalTime][bestFitID]

        # --- Fitted parameters on their bounds (a, b, peak shift): the shape the fit wants may be out of reach
        from emis3d.parametric import at_bounds

        fitted = self.bestFits[evalTime]["fit"].params
        flags = at_bounds({n: fitted[n].value for n in fitted if fitted[n].vary},
                          {n: (fitted[n].min, fitted[n].max) for n in fitted if fitted[n].vary and np.isfinite(fitted[n].min) and np.isfinite(fitted[n].max)})
        self.bestFits[evalTime]["at_bounds"] = flags
        for flag in flags if announce and self._warn_at_bounds() else []:
            logger.warning("Best fit at t=%s: %s (widen it in the run config's bounds, or consider other radDists)", evalTime, flag)
        if getattr(self, "parametric", {}).get(evalTime) is not None:
            self.bestFits[evalTime]["parametric"] = self.parametric[evalTime]
            self.bestFits[evalTime]["parametric_models"] = self.parametric_models[evalTime]
            self.bestFits[evalTime]["at_bounds"] = list(self.parametric[evalTime].at_bounds)
        self.bestFits[evalTime]["bestFitID"] = bestFitID

        # --- First multiply the synthetic data by the fit parameters
        data_ = Util_emis3D.residual(
            self.bestFits[evalTime]["fit"].params,
            None,
            self.bestFits[evalTime]["synthetic_dict"],
            self.info["scale_def"],
            residual=False,
        )

        # --- Arrange each set in a dictionary based on the bolometer channel name
        self.bestFits[evalTime]["synthData"] = {}
        for emissionName in self.bestFits[evalTime]["synthetic_dict"]["emissionNames"]:
            self.bestFits[evalTime]["synthData"][emissionName] = {}
            temp_dict = {}
            # --- Map each data point to the correct channel
            for ii in range(len(self.channel_order["channel_list"])):
                temp_dict.update(
                    dict(
                        zip(
                            self.channel_order["channel_list"][ii],
                            data_[emissionName][ii],
                        )
                    )
                )

            # --- Loop over the bolometer and channels to build the lists
            for ii, bolo_ in enumerate(self.channel_order["bolometer_order"]):
                self.bestFits[evalTime]["synthData"][emissionName][bolo_] = [temp_dict[ch] for ch in self.channel_order["channel_list"][ii]]

        # --- Grab the radDist info and store it
        locdependence = self.fits[evalTime][bestFitID]["info"]["radDists"]["locationdependence"]
        radDistNumber = self.fits[evalTime][bestFitID]["info"]["radDists"]["radDistNumber"]
        loc_ = self.fits[evalTime][bestFitID]["info"]["radDists"]["location"]

        if loc_ is not None:
            self.bestFits[evalTime]["radDistInfo"] = self.data["synthetic"][locdependence][loc_][radDistNumber].info
        else:
            self.bestFits[evalTime]["radDistInfo"] = self.data["synthetic"][locdependence][radDistNumber].info

        # --- Rebuild the radDist
        self.bestFits[evalTime]["radDist"] = self._rebuild_radDist(
            evalTime=evalTime,
            bestFit=True,
        )

    def _post_process_bolo_locations(self, evalTime: float) -> None:
        """Extracts each bolometer phi location from the radDist, stores it under self.info['bolometer_phis']"""

        # --- Only run if self._post_process_fit_arrangement() has been run
        if not hasattr(self, "bestFits"):
            logger.info("Please run self._post_process_fit_arrangement() before " "self._post_process_calculations()")
            return

        # --- Only run if the radDist has been created
        if not "radDist" in self.bestFits[evalTime]:
            logger.info("Please run self._post_process_fit_arrangement() before " "self._post_process_calculations()")
            return

        # --- Extract bolometer phi locations
        bolo_phi = []
        chan_list = {chan for sublist in self.channel_order["channel_list"] for chan in sublist}
        for bolo_ in self.bestFits[evalTime]["radDist"].tokamak.bolometers:
            # A camera is used if any of its channels is in the fit. (This used to
            # compare the camera NAME with channel names, which never matched, so
            # the list was always empty.)
            if chan_list & set(bolo_.info.get("CHANNEL_TAGS", [])):
                bolo_phi.append(bolo_.info["CAMERA_POSITION_R_Z_PHI"][2])

        if not self.info:
            self.info = {}

        # Remove duplications
        bolo_phi_unique = list(set(bolo_phi))

        # Convert to radians
        bolo_phi_unique = np.deg2rad(np.array(bolo_phi_unique))
        self.bestFits[evalTime]["bolometer_phi_locations"] = bolo_phi_unique

    def _post_process_calculations(self, evalTime: float) -> None:
        """
        Toroidal radiated-power profile and peaking factor (TPF) of the best fit.

        Uses uncertainty.toroidal_profile, the same function that produces the
        uncertainty ranges, so the best-fit numbers and the ranges agree. The
        profile is evaluated at the fitted peak location itself (as in the fit's
        residual), no grid sample is removed, and the toroidal mean is the mean
        over the uniform periodic grid (review issue 5).
        """

        if not hasattr(self, "bestFits") or evalTime not in self.bestFits:
            raise RuntimeError("Run _post_process_fit_arrangement() before _post_process_calculations()")

        best = self.bestFits[evalTime]
        params = best["fit"].params.valuesdict()
        synth = best["synthetic_dict"]
        scale_def = self.info["scale_def"]
        bolo_phi_locs = best.get("bolometer_phi_locations")

        prof = uncertainty.toroidal_profile(params, synth, scale_def, bolo_phi_locs)
        quantities, _ = uncertainty.derived_quantities(
            params,
            synth,
            scale_def,
            bolo_phi_locs,
            window_deg=uncertainty.UncertaintyConfig.from_info(self.info).window_deg,
        )

        rad_distribution = {
            "phi": prof["phi"],
            "total_power": prof["total_power"],
            "peak_emission": prof["mu"],
            "toroidal_peaking_factor": quantities["tpf"],
            "quantities": quantities,
        }
        for name, comp in prof["per_emission"].items():
            rad_distribution[name] = {
                "phi": prof["phi"],
                "multiplication_factor": comp["multiplication_factor"],
                "total_power": comp["power"],
            }
        best["radiation_distribution"] = rad_distribution

    def _post_process_uncertainty(self, evalTime: float) -> None:
        """
        Ranges for TPF, total power, peak location and the other quantities in
        uncertainty.QUANTITIES, from parameter covariance, near-equivalent
        radDists and (optionally) camera calibration. Must run before
        _cleanup_fits, which deletes the other candidate fits.

        Stores bestFits[evalTime]['ranges'] (see UncertaintyResult.as_dict).
        """
        cfg = uncertainty.UncertaintyConfig.from_info(self.info)
        if not cfg.enabled:
            return

        fits_t = self.fits[evalTime]
        scores = np.asarray(fits_t["scores"], dtype=float)
        order = [int(i) for i in np.argsort(scores) if np.isfinite(scores[i]) and "fit" in fits_t.get(int(i), {})]
        if not order:
            raise RuntimeError(f"No successful fits at t={evalTime}; cannot compute ranges")

        candidates = [(i, fits_t[i]["fit"], fits_t[i]["synthetic_dict"]) for i in order[: cfg.max_candidates]]

        result = uncertainty.propagate(
            candidates,
            self.fitData[evalTime],
            self.info["scale_def"],
            self.channel_order["bolometer_order"],
            cfg,
            bolo_phi_locs=self.bestFits[evalTime].get("bolometer_phi_locations"),
            helical_endpoint_weight=self.info["helical_endpoint_weight"],
        )
        self.bestFits[evalTime]["ranges"] = result.as_dict()
        logger.info("Ranges at t=%s (total):\n%s", evalTime, uncertainty.format_summary(result))
        for cid, fl in result.flags.items():
            logger.warning("Fit %s: %s", cid, "; ".join(fl))

    # ------------------------------------------------------------------
    # Cleanup / persistence
    # ------------------------------------------------------------------

    def _cleanup_fits(self, evalTime: float) -> None:
        """Delete non-best-fit entries from self.fits to reclaim memory."""

        if self.verbose:
            logger.debug(f"→ Deleting bad fits for = {evalTime:.4f} ms")

        # --- Delete the bad fits to save memory
        if hasattr(self, "fits") and evalTime in self.fits:
            best_id = self.bestFits[evalTime]["bestFitID"]
            for ii in list(self.fits[evalTime].keys()):
                if isinstance(ii, int) and ii != best_id:
                    del self.fits[evalTime][ii]

    def _workspace(self) -> Workspace:
        """The resolved workspace; set when a run config is loaded."""
        if self.ws is None:
            raise RuntimeError("No workspace yet: load a run config first")
        return self.ws

    def _results_dir(self) -> Path:
        """
        Folder for this run's results: a new folder per run
        ({run_dir}/results/{run_id} by default) holding a copy of the run
        config and provenance.yaml.
        """
        if self._results_path is not None:
            return self._results_path
        if self.ws is None or not self.info:
            raise RuntimeError("Load a run config before saving results")

        fields: dict[str, Any] = {
            "tokamak": self.info.get("tokamakName"),
            "shot": self.info.get("shot"),
        }
        if self.run_config_path is not None:
            fields["run"] = self.run_config_path.stem
            fields["run_dir"] = str(self.run_config_path.parent)
        out = self.ws.results_dir(**fields)

        prov = self.ws.provenance(run_config=self.run_config_path, **fields)
        with open(out / "provenance.yaml", "w") as fh:
            yaml.safe_dump(prov, fh, sort_keys=False)
        if self.run_config_path is not None:
            shutil.copy2(self.run_config_path, out / "run_config.yaml")

        self._results_path = out
        logger.info("Results folder: %s", out)
        return out

    @staticmethod
    def _dump_atomic(pathFileName: Path, data) -> None:
        """
        Write a results file under a temporary name, then rename it: an
        interrupted save leaves no half-written file.

        The standard pickler writes it when it can, and dill only what the
        standard one refuses (a lambda, a function defined inside another).
        Both write the same format, which dill.load (_load_bestFits) reads,
        but dill's pickler runs in Python and walks the tokamak's scene
        object by object: about 1 s per time for a machine with 200
        channels, against 0.04 s. That second was paid after every time
        (_save_checkpoint) and again for every time in the final save.
        """
        tmp = pathFileName.with_name(f".{pathFileName.name}.{os.getpid()}.tmp")
        try:
            with open(tmp, "wb") as f:
                pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
        except (pickle.PicklingError, AttributeError, TypeError):
            with open(tmp, "wb") as f:
                dill.dump(data, f)
        os.replace(tmp, pathFileName)

    def _checkpoint_dir(self) -> Path:
        """Folder of the per-time checkpoints (_save_checkpoint), inside the run's results folder."""
        return self._results_dir() / "checkpoints"

    def _save_checkpoint(self, evalTime: float) -> Path | None:
        """
        Save one finished time on its own: results/<run_id>/checkpoints/
        <shot>_bestFits_<time>.dill, in the format of _save_bestFits (so
        _load_bestFits reads it, or the whole folder). A run that stops part
        of the way through keeps the times it finished. _save_bestFits
        removes the checkpoints once the complete file is written.
        """
        if not self.info or "shot" not in self.info or "tokamakName" not in self.info:
            return None
        folder = self._checkpoint_dir()
        folder.mkdir(parents=True, exist_ok=True)
        pathFileName = folder / f"{self.info['shot']}_bestFits_{evalTime:.4f}.dill"
        self._dump_atomic(pathFileName, {"fit_data": {evalTime: self.fitData[evalTime]}, "bestFits": {evalTime: self.bestFits[evalTime]}})
        logger.debug(f"→ Checkpoint saved to: {pathFileName}")
        return pathFileName

    def _save_bestFits(self) -> Path | None:
        """
        Serialise bestFits and fitData to a dill file (written under a
        temporary name and renamed). Removes the per-time checkpoints of
        _save_checkpoint, which this file replaces. Returns the file's path.

        Beside it, with the same name and the extension .json, the results
        are written as plain numbers (emis3d.results): parameters, chi-square,
        each camera's data and model, the toroidal profile, TPF and ranges.
        """

        if not self.info or "shot" not in self.info or "tokamakName" not in self.info:
            return None

        keys = list(self.bestFits.keys())
        if len(keys) > 1:
            t_min = np.min(keys)
            t_max = np.max(keys)
            filename = f"{self.info['shot']}_bestFits_{t_min:.4f}_to_{t_max:.4f}.dill"
        else:
            filename = f"{self.info['shot']}_bestFits_{keys[0]:.4f}.dill"

        pathFileName = self._results_dir() / filename

        self._dump_atomic(pathFileName, {"fit_data": self.fitData, "bestFits": self.bestFits})
        logger.debug(f"→ Best fits and fitData saved to: {pathFileName}")
        shutil.rmtree(self._checkpoint_dir(), ignore_errors=True)  # every time is in the file just written

        # --- The same results as plain numbers, readable without Emis3D (emis3d.results)
        from emis3d.results import write_summary

        write_summary(self, pathFileName.with_suffix(".json"))
        return pathFileName

    def _load_bestFits(self, path: str | os.PathLike = "") -> None:
        """
        Load bestFits and fitData from a previously saved dill file, or from
        every dill file in a folder (the checkpoints of an interrupted run:
        results/<run_id>/checkpoints).
        """

        self.bestFits = {}
        self.fitData = {}

        files = sorted(Path(path).glob("*.dill")) if Path(path).is_dir() else [path]
        if not files:
            raise FileNotFoundError(f"No .dill files in {path}")
        for file_ in files:
            self._add_results(file_)

    def _add_results(self, filename: str | os.PathLike) -> None:
        """Add the times of one results file (a checkpoint, or a complete file) to bestFits and fitData."""
        with open(filename, "rb") as f:
            temp = dill.load(f)
        if not hasattr(self, "bestFits"):
            self.bestFits = {}
        if not hasattr(self, "fitData"):
            self.fitData = {}
        if not isinstance(temp, dict):
            return
        for key in list(temp.keys()):
            for evalTime in temp[key]:
                if key == "fit_data":
                    self.fitData[evalTime] = temp[key][evalTime]
                elif key == "bestFits":
                    self.bestFits[evalTime] = temp[key][evalTime]

    # ------------------------------------------------------------------
    # Plotting
    # ------------------------------------------------------------------

    def _plot_bestFit(self, evalTime: float | None = None, save: bool = False) -> None:
        """
        Best-fit figure for evalTime, or for every fitted time when evalTime is
        not given (one figure, or PNG with save=True, per time).
        """
        if evalTime is None:
            if not getattr(self, "bestFits", None):
                logger.info("No best fits yet: run _perform_fits() first")
                return
            for t in sorted(self.bestFits):
                self._plot_time(t, save=save)
            return
        self._plot_time(evalTime, save=save)

    def _plot_time(self, evalTime: float, save: bool = False) -> None:
        """
        The figures of one time: the best fit's and, with keep_best in the
        run config, one of the same kind for each of the next best fits
        (<shot>_<time>_fit02_<what it is>.png, ...) and one that sets them
        all side by side (<shot>_<time>_compared.png).
        """
        drawn = bool(self.info) and hasattr(self, "bestFits")  # as _plot_bestFit_one: without them there is nothing to draw
        others = (self.bestFits[evalTime].get("next_best") or []) if drawn else []
        if not others:
            self._plot_bestFit_one(evalTime, save=save)
            return
        tokamaks: dict = {}  # the machine is built once for the figures of this time
        self._plot_bestFit_one(evalTime, save=save, tokamaks=tokamaks)
        for entry in others:
            with self._shown_as_best(evalTime, entry):
                self._plot_bestFit_one(evalTime, save=save, tokamaks=tokamaks)
        self._plot_kept_fits(evalTime, save=save, tokamaks=tokamaks)

    @contextlib.contextmanager
    def _shown_as_best(self, evalTime: float, entry: dict):
        """One of the kept fits in the best fit's place while its figure is drawn: every panel reads bestFits[evalTime]."""
        held = self.bestFits[evalTime]
        self.bestFits[evalTime] = entry
        try:
            yield entry
        finally:
            self.bestFits[evalTime] = held

    def _figure_tokamak(self, eqFileName, tokamaks: dict | None = None):
        """The machine the figures are drawn over, with its cameras; one per equilibrium when a dict is given to keep them in."""
        tok = (tokamaks or {}).get(eqFileName)
        if tok is None:
            tok = Tokamak(tokamakName=self.info["tokamakName"], mode="Build", reflections=False, eqFileName=eqFileName, loadBolometers=True)
            if tokamaks is not None:
                tokamaks[eqFileName] = tok
        return tok

    def _plot_cross_section_panel(self, f, ax, tok, evalTime: float, box: bool = True, colorbar: bool = True) -> None:
        """
        The radDist's cross-section at the injector (or at a rotated helical
        model's source plane), with the SPI spray and, with box, the fitted
        parameters.
        """
        best = self.bestFits[evalTime]
        tok._plot_first_wall(ax)
        inj = float(best["synthetic_dict"]["injectionLocation"])
        where = "At the injector"
        if best["radDist"].info.get("phi_source") is not None:  # a rotated helical source plane
            inj = float(best["radDist"].info["phi_source"])
            where = "At the source plane"
        cf = best["radDist"].plotCrossSection(phi=np.deg2rad(inj), ax=ax)
        if cf is not None and colorbar:
            f.colorbar(cf, ax=ax, label="emissivity [arb.]", shrink=0.85)
        model = best["parametric"].model if "parametric" in best else best["radDist"].info.get("distType", "")
        ax.set_title(f"{where} ({inj:.1f}°): {model}", fontsize=10)
        ax.set_xlabel("R [m]")
        ax.set_ylabel("z [m]")
        if box:  # the fitted parameters in a box inside the panel (a title this long ran into the figure's)
            ax.text(0.02, 0.02, self._wrapped_description(evalTime), transform=ax.transAxes, fontsize=6.5, va="bottom", ha="left",
                    family="monospace", bbox={"boxstyle": "round,pad=0.3", "fc": "white", "ec": "0.6", "alpha": 0.8}, zorder=10)
        # the SPI spray, in the injector's poloidal plane
        spi = getattr(self, "injector", None)
        if spi is not None:
            g = getattr(tok, "gfile", None)
            R_ax, Z_ax = (float(g.rmagx), float(g.zmagx)) if g is not None else (float(np.mean(ax.get_xlim())), 0.0)
            same_plane = abs(((inj - spi.phi_deg + 180.0) % 360.0) - 180.0) < 1.0
            spi.plot(ax, R_ax, Z_ax, label=f"{spi.name}" + ("" if same_plane else f" (its plane, {spi.phi_deg:g}°)"))
            ax.legend(loc="upper right", fontsize=7, framealpha=0.8)

    def _plot_kept_fits(self, evalTime: float, save: bool = False, tokamaks: dict | None = None) -> None:
        """
        The fits kept at one time (keep_best) side by side, best on the left:
        a column for each, with its cross-section at the injector, each
        camera's signals with its model, and its toroidal profile. The
        column's title gives its rank, what it is, chi2/N and how far its AIC
        is from the best. For choosing which structures are worth fitting.
        """
        if not self.info or not hasattr(self, "bestFits"):
            return
        kept, rows = self.kept_fits(evalTime), self.ranking(evalTime)
        cameras = self._plotted_cameras(evalTime)
        n_rows = len(cameras) + 2
        f = plt.figure(figsize=(max(4.2 * len(kept), 9.0), 3.9 * n_rows + 1.6))
        gs = f.add_gridspec(n_rows, len(kept), height_ratios=[1.35] + [1.0] * (n_rows - 1), hspace=0.42, wspace=0.3)
        for col, (entry, row) in enumerate(zip(kept, rows, strict=True)):
            with self._shown_as_best(evalTime, entry):
                tok = self._figure_tokamak(entry["radDistInfo"]["eqFileName"], tokamaks)
                units_label = UNIT_LABELS.get(entry["radDist"].info["units"], "[arb]")
                ax = f.add_subplot(gs[0, col])
                self._plot_cross_section_panel(f, ax, tok, evalTime, box=False, colorbar=False)
                where = ax.get_title().split(":")[0]
                head = f"#{row['rank']}  {row['label']}\nχ²/N = {row['chi2_per_n']:.2f}   " + ("best" if col == 0 else f"ΔAIC = +{row['delta_aic']:.1f}")
                ax.set_title(head + ("\nAT BOUNDS" if row["at_bounds"] else "") + f"\n{where.lower()}", fontsize=9,
                             color="C3" if row["at_bounds"] else "k")
                for jj, camera in enumerate(cameras, start=1):
                    self._plot_signal_panel(f.add_subplot(gs[jj, col]), camera, evalTime, units_label, legend=(col == 0 and jj == 1))
                self._plot_tpf_panel(f.add_subplot(gs[-1, col]), evalTime, tok=tok)
        height = f.get_figheight()  # the margins in inches, whatever the number of cameras: the columns' titles have four lines
        f.suptitle(f"{self.info['tokamakName']} {self.info['shot']}   t = {evalTime:g}   the {len(kept)} best fits, by AIC", fontsize=13, y=1.0 - 0.3 / height)
        f.subplots_adjust(left=min(0.06, 0.25 / len(kept)), right=0.985, top=1.0 - 1.55 / height, bottom=0.5 / height)
        if save:
            if "shot" in self.info and "tokamakName" in self.info:
                img_dir = self._results_dir() / "images"
                os.makedirs(img_dir, exist_ok=True)
                f.savefig(img_dir / f"{self.info['shot']}_{evalTime:.4f}_compared.png", dpi=100, format="png")
            plt.close(f)
        else:
            plt.show()

    def _plot_bestFit_one(self, evalTime: float, save: bool = False, tokamaks: dict | None = None) -> None:
        """
        Best-fit figure for one time. One column per camera (chords over the
        best radDist, signals with the fitted model, residuals), and a last
        column with the radDist's cross-section at the injector and the
        toroidal profile with its ranges. Saved as PNG in the run's results.
        """
        logger.debug("→ Plotting the best fit")

        if not self.info:
            return
        if not hasattr(self, "bestFits"):
            logger.info("Please run _post_process_fit_arrangement() and _post_process_calculations() before _plot_bestFit()")
            return

        best = self.bestFits[evalTime]
        tok = self._figure_tokamak(best["radDistInfo"]["eqFileName"], tokamaks)

        bolometerGroups = self._plotted_cameras(evalTime)
        units_label = UNIT_LABELS.get(best["radDist"].info["units"], "[arb]")
        ncol = len(bolometerGroups) + 1

        f = plt.figure(figsize=(5.0 * ncol, 11.5))
        # Two rows of panels with room for titles between them; the lower row
        # of each column is split again into signals and a residual strip
        gs = f.add_gridspec(2, ncol, height_ratios=[3.0, 3.2], hspace=0.32, wspace=0.3)

        for jj, boloGroupName in enumerate(bolometerGroups):
            # --- Chords over the best radDist at the camera's toroidal location
            self._plot_chord_panel(f.add_subplot(gs[0, jj]), tok, boloGroupName, evalTime)
            # --- Signals and the fitted model, residuals underneath
            lower = gs[1, jj].subgridspec(2, 1, height_ratios=[2.3, 0.9], hspace=0.06)
            ax_sig = f.add_subplot(lower[0])
            ax_res = f.add_subplot(lower[1], sharex=ax_sig)
            self._plot_signal_panel(ax_sig, boloGroupName, evalTime, units_label, legend=(jj == 0), resid_ax=ax_res)

        # --- The best radDist's cross-section at the injector, with a colorbar
        self._plot_cross_section_panel(f, f.add_subplot(gs[0, -1]), tok, evalTime)

        # --- Toroidal profile with its ranges, below it
        self._plot_tpf_panel(f.add_subplot(gs[1, -1]), evalTime, tok=tok)

        title = self._figure_title(evalTime)
        f.suptitle(title, fontsize=12)
        n_lines = title.count("\n") + 1
        f.subplots_adjust(left=0.05, right=0.97, top=min(0.92, 0.955 - 0.028 * n_lines), bottom=0.06)  # room for every title line

        if save:
            if "shot" in self.info and "tokamakName" in self.info:
                filename = f"{self.info['shot']}_{evalTime:.4f}.png"
                if int(best.get("rank", 1)) > 1:  # one of the next best fits (keep_best): beside the best fit's figure, in their order
                    what = re.sub(r"[^A-Za-z0-9_.-]+", "-", self._fit_label(best)).strip("-")[:80]
                    filename = f"{self.info['shot']}_{evalTime:.4f}_fit{int(best['rank']):02d}_{what}.png"
                img_dir = self._results_dir() / "images"
                os.makedirs(img_dir, exist_ok=True)
                out_path = img_dir / filename
                f.savefig(out_path, dpi=100, format="png")
                logger.debug(f"→ Figure saved to {out_path}")
            # --- Saved figures are closed, so long runs do not accumulate them
            plt.close(f)
        else:
            plt.show()

    def _plotted_cameras(self, evalTime: float) -> list:
        """
        The run config's cameras that are in the fit at evalTime, in the
        config's order: the figure has a column for each. A camera none of
        whose channels the radDists (or the geometry matrices) have is dropped
        from the fit when they are loaded (_prune_channel_order), so it has
        neither data nor a model to draw; asking for its panel used to stop
        the figure with a KeyError.
        """
        fitted = self.fitData[evalTime]["boloData"]
        cameras = [name for name in self.info["BOLOMETERS"] if name in fitted]
        left_out = [name for name in self.info["BOLOMETERS"] if name not in fitted]
        if left_out:
            logger.warning("Not in the figure at t=%s: %s (no channels in the fit)", evalTime, ", ".join(left_out))
        return cameras

    def _figure_title(self, evalTime: float) -> str:
        """Shot, time, chosen radDist and how it was fitted, so a saved PNG describes itself."""
        best = self.bestFits[evalTime]
        path = best.get("radDistInfo", {}).get("radDistPath")
        chosen = Path(path).parent.name + "/" + Path(path).stem if path else best.get("radDistInfo", {}).get("distType", "")
        score = self._fit_aic(best)  # what the fits are ranked by: a parametric model's own AIC, every fitted parameter counted
        if "parametric" in best:
            chosen = f"{best['parametric'].model} model (parametric, {len(best.get('parametric_models', []))} compared)"
        which = "best radDist"
        if int(best.get("rank", 1)) > 1:  # keep_best: one of the fits after the best
            which = f"fit {best['rank']} of the {best.get('kept', '?')} kept (ΔAIC = +{float(best.get('delta_aic', np.nan)):.1f} from the best)"
        elif int(best.get("kept", 1)) > 1:
            which = f"best of the {best['kept']} fits kept"
        title = (
            f"{self.info['tokamakName']} {self.info['shot']}   t = {evalTime:g}   {which}: {chosen}\n"
            f"scale_def: {self.config.scale_def if 'parametric' in best and self.config else self.info['scale_def']}   errors: {self.info['error_definition']}   "
            f"fit: {self.info['fit_method']}   AIC = {score:.1f}"
        )
        if best.get("at_bounds"):
            import textwrap

            title += "\n" + "\n".join(textwrap.wrap("AT BOUNDS: " + "; ".join(best["at_bounds"]), width=150))
        return title

    def _wrapped_description(self, evalTime: float, width: int = 38) -> str:
        """The best fit's parameters, one component per paragraph, wrapped for a box inside the panel."""
        import textwrap

        text = self._raddist_description(evalTime)
        paragraphs = [p.strip() for p in text.split(" | ")]
        return "\n".join("\n".join(textwrap.wrap(p, width=width, subsequent_indent="  ")) for p in paragraphs if p)

    def _raddist_description(self, evalTime: float) -> str:
        """The chosen shape's parameters, from its class's SAVE_KEYS, and its start position."""
        best = self.bestFits[evalTime]
        rd = best.get("radDist")
        info = best.get("radDistInfo", {})
        if info.get("composite_description"):
            return str(info["composite_description"])
        parts = []
        for key, label in getattr(rd, "SAVE_KEYS", ()):
            if info.get(key) is not None:
                v = info[key]
                parts.append(f"{label} {v:g}" if isinstance(v, (int, float)) else f"{label} {v}")
        if "startR" in info and "startZ" in info:
            parts.append(f"at R {float(info['startR']):.2f}, z {float(info['startZ']):.2f} m")
        return ", ".join(parts)

    def _camera_phis(self, evalTime: float, tok=None) -> list:
        """
        (camera, toroidal angle in degrees) for each camera in the fit, from
        the tokamak's camera configs; falls back to the unnamed locations from
        _post_process_bolo_locations.
        """
        tok = tok if tok is not None else getattr(self.bestFits[evalTime].get("radDist"), "tokamak", None)
        fitted = self.fitData.get(evalTime, {}).get("boloChannels") if hasattr(self, "fitData") else None
        if fitted:  # the channels in this time's fit, saved with it
            used = {ch for group in fitted.values() for ch in group}
        else:
            used = {ch for group in self.channel_order["channel_list"] for ch in group} if self.channel_order else set()
        out = {}
        if tok is not None and getattr(tok, "bolometers", None):
            for bolo in tok.bolometers:
                if used & set(bolo.info.get("CHANNEL_TAGS", [])):
                    out.setdefault(bolo.group_name, float(bolo.info["CAMERA_POSITION_R_Z_PHI"][2]))
            return sorted(out.items(), key=lambda kv: kv[1])
        locs = self.bestFits[evalTime].get("bolometer_phi_locations")
        return [("", float(np.rad2deg(p))) for p in np.atleast_1d(locs)] if locs is not None else []

    def _plot_chord_panel(self, ax, tok, boloGroupName: str, evalTime: float) -> None:
        """Plots the first wall, one camera's chords and the radDist cross-section
        at that camera's toroidal location
        """

        tok._plot_first_wall(ax)
        n_chords = sum(len(b.info.get("CHANNEL_TAGS", [])) for b in tok.bolometers if b.group_name == boloGroupName)
        tok._plot_bolometers(ax, boloGroupName, label_every=1 if n_chords <= 12 else 5)

        # Loop over each bolometer to find one that has the same group name
        # This is needed to get the phi location
        phi = None
        for bolo_ in tok.bolometers:
            if bolo_.group_name == boloGroupName:
                phi = tok.get_ave_bolometer_tor_loc(boloGroupName=bolo_.group_name)
                if phi is not None:
                    self.bestFits[evalTime]["radDist"].plotCrossSection(phi=np.deg2rad(phi), ax=ax)
                break

        ax.set_title(boloGroupName if phi is None else f"{boloGroupName} (φ = {phi:.1f}°)")
        ax.set_xlabel("R [m]")
        ax.set_ylabel("z [m]")

    def _plot_signal_panel(
        self, ax, boloName: str, evalTime: float, units_label: str, legend: bool, resid_ax=None
    ) -> None:
        """
        One camera's signals, the fitted model and (with resid_ax) the
        residuals (data - model) / sigma underneath. Channels left out of the
        fit (bad, dead or missing: infinite error) are drawn hollow. The title
        gives the camera's chi-square per channel.
        """
        data = np.asarray(self.fitData[evalTime]["boloData"][boloName], dtype=float)
        err = np.asarray(self.fitData[evalTime]["boloData_error"][boloName], dtype=float)
        channels = self._channel_numbers(boloName, evalTime)
        used = np.isfinite(err) & np.isfinite(data) & (err > 0)

        ax.errorbar(channels[used], data[used], yerr=err[used], marker="s", ms=5, c="black", linestyle="none", label="data")
        if np.any(~used):
            ax.plot(channels[~used], np.nan_to_num(data[~used]), marker="s", ms=6, mfc="none", mec="black",
                    linestyle="none", label="not fitted")

        # --- Fitted emission components (only when there is more than one) and their total
        synth = self.bestFits[evalTime]["synthData"]
        total = np.zeros(data.size)
        for jj, emissionName in enumerate(synth):
            em = np.asarray(synth[emissionName][boloName], dtype=float)
            total += em
            if len(synth) > 1:
                ax.plot(channels, em, marker=PLOT_MARKERS[jj % len(PLOT_MARKERS)], color=PLOT_COLORS[jj % len(PLOT_COLORS)],
                        label=f"{emissionName}")
        ax.plot(channels, total, color="purple", label="model" if len(synth) == 1 else "total", linewidth=2.5)

        # --- y-limit from the fitted channels and the model
        vals = np.concatenate((data[used] + err[used], total)) if np.any(used) else total
        ymax = np.nanmax(vals) if vals.size else np.nan
        if np.isfinite(ymax) and ymax > 0:
            ax.set_ylim(0, float(ymax) * 1.05)

        # --- Fit quality of this camera
        r = (data[used] - total[used]) / err[used]
        title = boloName
        if r.size:
            title += f"   χ²/N = {np.sum(r**2) / r.size:.2f}  ({r.size} channels)"
        ax.set_title(title, fontsize=10)
        ax.set_ylabel(f"Emission {units_label}")
        if legend:
            ax.legend(fontsize=8)

        if resid_ax is None:
            ax.set_xlabel("Channel Number")
            return

        # --- Residual strip: within +-1 sigma is shaded, +-2 sigma dotted
        ax.tick_params(labelbottom=False)
        resid_ax.axhspan(-1, 1, color="0.9", lw=0)
        for y in (-2, 2):
            resid_ax.axhline(y, color="0.6", linestyle=":", lw=0.8)
        resid_ax.axhline(0, color="purple", lw=1.0)
        resid_ax.plot(channels[used], r, marker="o", ms=4, color="black", linestyle="none")
        lim = max(3.0, float(np.nanmax(np.abs(r))) * 1.15) if r.size else 3.0
        resid_ax.set_ylim(-lim, lim)
        resid_ax.set_ylabel("(data − model)/σ", fontsize=8)
        resid_ax.set_xlabel("Channel Number")

    def _plot_tpf_panel(self, ax, evalTime: float, tok=None) -> None:
        """
        Toroidal radiation profile with its 68%/95% ranges, plotted against the
        toroidal angle from the injector (so the peak is in the middle), with
        the cameras' locations marked: the profile is measured there and
        modelled in between. TPF and total power, with ranges, in the title.
        """
        best = self.bestFits[evalTime]
        rad = best["radiation_distribution"]
        ranges = best.get("ranges")
        inj = float(best["synthetic_dict"]["injectionLocation"])

        def from_injector(deg):
            return (np.asarray(deg, dtype=float) - inj + 180.0) % 360.0 - 180.0

        x = from_injector(np.rad2deg(rad["phi"]))
        order = np.argsort(x)
        x = x[order]
        y = np.asarray(rad["total_power"], dtype=float)[order]

        y_max = np.nanmax(y)
        band = ranges.get("profile_band") if ranges is not None else None
        if band is not None:
            y_max = max(y_max, np.nanmax(band["95%"][1]))
        scale = np.floor(np.log10(y_max)) if np.isfinite(y_max) and y_max > 0 else 0.0
        norm = 10.0**scale

        if band is not None:
            for level, colour in (("95%", "0.85"), ("68%", "0.65")):
                lo = np.asarray(band[level][0])[order] / norm
                hi = np.asarray(band[level][1])[order] / norm
                ax.fill_between(x, lo, hi, color=colour, lw=0, label=f"profile {level} range")
        ax.plot(x, y / norm, color="black", linewidth=2.0, label="best fit")

        # --- Cameras: where the profile is measured (cameras at one angle share a marker)
        at_angle = {}
        for name, phi in self._camera_phis(evalTime, tok=tok):
            at_angle.setdefault(round(phi % 360.0, 3), []).append(name)
        for phi, names in sorted(at_angle.items()):
            name = ", ".join(n for n in names if n)
            xc = float(from_injector(phi))
            ax.axvline(xc, color="tab:blue", linestyle=":", lw=1.2)
            if name:
                # label on the inside of the line near the left edge, so it is not cut off
                ha = "left" if xc < -170.0 else "right"
                ax.text(xc, 0.98, f" {name} ", rotation=90, ha=ha, va="top", fontsize=8, color="tab:blue",
                        transform=ax.get_xaxis_transform())

        # --- Peak: at the injector unless its location was fitted
        x_peak = float(from_injector(np.rad2deg(rad["peak_emission"]) % 360.0))
        ax.axvline(x_peak, linestyle="dashed", color="tab:red")
        ax.text(x_peak, 0.02, " peak", ha="left", va="bottom", fontsize=9, color="tab:red",
                transform=ax.get_xaxis_transform())

        ax.set_xlim(-180, 180)
        ax.set_xticks(np.arange(-180, 181, 60))
        ax.set_ylim(bottom=0)
        ax.set_xlabel(f"toroidal angle from the injector at {inj:.1f}° [deg]")
        ax.set_ylabel(f"radiated power per radian [$10^{{{int(scale)}}}$ arb.]")

        title = f"TPF {rad['toroidal_peaking_factor']:.2f}"
        P_tot = rad.get("quantities", {}).get("total_power")
        if ranges is not None and "tpf" in ranges["total"]:
            lo, hi = ranges["total"]["tpf"]["68%"]
            title += f" (68%: {lo:.2f}–{hi:.2f})"
        elif ranges is not None and ranges.get("unavailable"):
            title += " (range unavailable)"
        if P_tot is not None:
            title += f"\ntotal power {P_tot:.3g}"
            if ranges is not None and "total_power" in ranges["total"]:
                lo, hi = ranges["total"]["total_power"]["68%"]
                title += f" (68%: {lo:.3g}–{hi:.3g})"
        ax.set_title(title, fontsize=10)
        ax.legend(fontsize=8, loc="lower center", framealpha=0.9)

    def _fit_channel_names(self, evalTime: float, boloName: str) -> list | None:
        """
        The names of a camera's channels in the fit at evalTime, in the order
        of its data (fitData[evalTime]["boloData"][boloName]).

        They are saved with the data (_prepare_data_for_fit), because this
        object's channel order need not be the one the data were fitted
        with: it is cut down to the channels the radDists or the geometry
        matrices have when a fit is made here, and stays whole in an object
        that only reads fits made elsewhere (a results file, or the worker
        processes of pipeline.run).

        Results saved before the names were kept fall back on this object's
        channel order when it has as many channels as the data; None when it
        does not, as nothing then says which channels the data are.
        """
        fit = self.fitData[evalTime]
        names = (fit.get("boloChannels") or {}).get(boloName)
        order = getattr(self, "channel_order", None)
        if names is None and order is not None and boloName in order["bolometer_order"]:
            names = order["channel_list"][order["bolometer_order"].index(boloName)]
        if names is None and boloName in (getattr(self, "data", None) or {}).get("observed", {}):
            names = self.data["observed"][boloName]["channelOrder"]
        return list(names) if names is not None and len(names) == len(fit["boloData"][boloName]) else None

    def _channel_numbers(self, boloName: str, evalTime: float) -> np.ndarray:
        """
        True channel numbers of a camera's data at evalTime, from the names
        of the channels in that fit (_fit_channel_names), so that channels
        left out of the fit do not shift the numbering. Falls back to 1..N
        positions for names without trailing digits, and for results that do
        not say which channels they hold.
        """
        chan_names = self._fit_channel_names(evalTime, boloName)
        if chan_names is None:
            n = len(self.fitData[evalTime]["boloData"][boloName])
            logger.warning("%s at t=%s: the results do not name their %d channels and this run's data have another number; "
                           "numbering them 1 to %d in the figure", boloName, evalTime, n, n)
            return np.arange(1, n + 1)

        numbers = []
        for jj, chan in enumerate(chan_names):
            num_ = extract_end_numbers(str(chan))
            numbers.append(int(num_) if num_ is not None else jj + 1)

        return np.array(numbers)

    # ------------------------------------------------------------------
    # Placeholder / future work
    # ------------------------------------------------------------------

    def _combine_synthetics_for_fits(self, evalTime: float) -> None:
        """
        Combines radDists from up to two injection locations iteravely

        """

        pass

        """
        Do something like this:

        def combine_dicts(a, b=None):
            c = {}
            counter = 0

            if b is None:
                # Only loop over a
                for a_key in a.keys():
                    c[counter] = {
                        "index a": a_key,
                        "data a": a[a_key]["data"]
                    }
                    counter += 1
            else:
                # Loop over all permutations of a and b
                for a_key, b_key in itertools.product(a.keys(), b.keys()):
                    c[counter] = {
                        "index a": a_key,
                        "index b": b_key,
                        "data a": a[a_key]["data"],
                        "data b": b[b_key]["data"]
                    }
                    counter += 1
            return c
        """
