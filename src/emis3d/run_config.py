# emis3d/run_config.py
"""
Run configuration: loads and validates the YAML file that describes one
Emis3D analysis (which data, which radDists, how to fit them).

Every key in the file must be a field below; unknown keys are an error, so a
typo cannot silently fall back to a default. Angles are in degrees, times in
the units of the measurement files. File paths are relative to the
workspace locations shown by `emis3d paths`.
"""

from dataclasses import dataclass, field, fields

import numpy as np
from emis3d.globals import SCALE_DEFINITIONS, ERROR_DEFINITIONS, FIT_METHODS, SOLVERS, AMPLITUDE_BOUNDS, DECAY_BOUNDS
from emis3d.units import parse as parse_unit


@dataclass
class RunConfig:
    # --- What is being analysed
    BOLOMETERS: dict  # cameras to fit: name -> {dataFileName, scalingFactor (default 1), badChannels (default []),
    #                     error_floor, error_relative, data_units (override the run-wide values for that camera)}
    shot: int  # shot number; also used in result file names and path templates
    tokamakName: str | None = None  # machine, e.g. "JET"; selects machines/, measurements/, raddists/, equilibria/

    # --- Candidate radiation distributions, folders relative to <raddists>/<tokamak>
    radDistDirectories_LocIndependent: list = field(default_factory=list)  # e.g. elongated rings
    radDistDirectories_LocDependent: list = field(default_factory=list)  # e.g. helical; combined per injector
    injectionLocation: float = 0.0  # injector angle [deg]; must match the radDists' (the fit uses theirs; plots use this)
    # An SPI injector from the machine settings' INJECTORS block: its toroidal angle sets injectionLocation
    # (which, if also given, must agree), and its spray is drawn on the figures
    injector: str | None = None

    # --- Times: Nt evenly spaced evaluation times from tstart to tend, inclusive
    # (see eval_times; tstart alone, or tend == tstart, gives one time)
    tstart: float | None = None  # first evaluation time, in the units of the measurement files
    tend: float | None = None  # last evaluation time (default: tstart)
    Nt: int | None = None  # number of evaluation times from tstart to tend (default: 1)
    dt: float | None = None  # averaging half-width: data are averaged over [t - dt, t + dt]

    # --- Toroidal shape of the radiation (how emission falls off away from the injector)
    scale_def: str = "linear"  # "linear", "exponential", "constant" or "step"
    enable_dphi_scaling: bool = True  # fit the fall-off (b); False keeps b fixed and fits only the amplitude
    vary_peak_rad_location: bool = False  # fit the radiation peak's toroidal location instead of assuming the injector's:
    #   library solver: the toroidal scale's peak moves (the radDists' structure is fixed);
    #   parametric helical model: the source plane rotates (phi_source), the whole structure with it
    peak_shift_max_degrees: float = 180.0  # how far the fitted peak may move from the injector [deg]
    # A toroidally uniform floor under the peaked profile (exponential and linear): a * g(dphi) + c, with
    # c >= 0 solved with the amplitude; compared by AIC against the same model without it
    toroidal_floor: bool = False
    helical_endpoint_weight: float = 1.0  # ties clockwise/counterclockwise helical endpoints; 0 = off; helical only

    # --- Channel errors (util_emis3D.channel_error). floor_relative:
    # sigma^2 = (error_floor * peak)^2 + (error_relative * signal)^2, with the
    # floor raised per channel to the noise measured in noise_window, if given,
    # and to the error saved with the data, with use_data_errors
    error_definition: str = "floor_relative"  # or "constant", "poisson", "exponential"
    error_floor: float = 0.05  # additive error, as a fraction of the peak signal
    error_relative: float = 0.05  # relative error, as a fraction of each channel's signal
    # What the error floor is a fraction of: "camera" (each camera's own peak: arrays with different signal
    # levels, e.g. SXR and bolometers, all count) or "global" (the peak over every camera: a dim camera
    # gets floors as large as its signals and drops out of the fit)
    error_floor_scope: str = "camera"
    noise_window: list | None = None  # [t_start, t_end], a quiet period before the event
    # floor_relative: also raise each channel's floor to the error saved with the data
    # (DATA_CALIBRATED_ERROR in the measurement files, as scripts/process_bolometer_data.py and the
    # DIII-D saver write it), taken over the averaging window. Every data file must have it
    use_data_errors: bool = False
    # The unit of the measurement files (emis3d.units): a quantity in SI, "Brightness" [W/m2, the line-integrated
    # emissivity], "Radiance" [W/(m2 sr), the foil power over the etendue] or "Power" [W, on the foil], or the unit
    # itself with its prefix: "W/m2", "kW/m2", "W/cm2", "W/(m2 sr)", "mW", ... The data are converted to the unit of
    # the models when they are loaded (brightness = 4 pi radiance = 4 pi power / etendue). A camera's own data_units,
    # in its BOLOMETERS entry, replaces this one for that camera. Not given: the files are taken to be in the unit of
    # the models already (W/m2 with solver: parametric; the library's units with solver: library)
    data_units: str | None = None

    # --- Fitting
    fit_method: str = "least_squares"  # or "differential_evolution" (global, slower; for a fitted peak location)
    # Processes fitting at once (emis3d run, scripts/run_emis3D.py). solver: library: they share the radDists
    # of a time. solver: parametric: each fits a whole time, so this many times are fitted at once
    numProcessorsFitting: int = 1
    # How many of the best fits of each time are kept (1: the best alone). The others, "next_best" in the
    # results, are saved with the best and each has its own figure, with one figure comparing them all.
    # To see which radiation structures fit a time: one time (tstart alone), keep_best: 10 and, with
    # solver: parametric, every model and composite worth trying in parametric.models (each is one fit);
    # with solver: library these are the best radDists. `emis3d run RUN --times T --best 10` does the same
    keep_best: int = 1

    # --- What a run says while it works
    # false: no warning for each fitted parameter that ends at a bound ("ring fit: startR at its lower bound ...",
    # "Best fit at t=...: ..."). A survey of many models (keep_best) has dozens. The fits are still marked: "at bounds"
    # stays in the saved results, the tables printed at the end and the figures' titles
    warn_at_bounds: bool = True
    # A progress line: how many times are fitted, what is being fitted now, the time taken and roughly what is left.
    # Redrawn in place on a terminal; in a log file, one line a minute. `emis3d run --no-progress` turns it off too
    progress: bool = True

    # --- Optional blocks
    paths: dict = field(default_factory=dict)  # override workspace locations for this run (see emis3d.workspace)
    uncertainty: dict = field(default_factory=dict)  # TPF and other ranges (see emis3d.uncertainty.UncertaintyConfig)
    # --- How the fit is solved: "library" fits every radDist in the radDistDirectories;
    # "parametric" fits each model's parameters through geometry matrices (the parametric block)
    solver: str = "library"
    # Bounds of the amplitude a (relative to the data's peak) and the toroidal decay b, both
    # solvers: {a: [lo, hi], b: [lo, hi]}; defaults in emis3d.globals (AMPLITUDE_BOUNDS, DECAY_BOUNDS)
    bounds: dict = field(default_factory=dict)
    # The parametric solver (emis3d.parametric): {models: [ring, shell, asymshell, helical, tube],
    #  matrices: [low, medium], equilibrium: <g-file>, bounds: {model: {param: [lo, hi]}},
    #  fixed: {model: {param: value}}, maxiter, popsize, seed, supersample,
    #  transits, substeps, psi_max (the helical model's field-line mapping),
    #  smooth: {step: 0.1, steps: {param: fraction}, sweeps: 20, reach: 5} (the times fitted together, each parameter
    #  allowed about that fraction of its range between neighbouring times, so structures do not jump; reach: how many
    #  times away each time's arrangement is tried, which sets most of the cost: see emis3d.smooth)}
    parametric: dict = field(default_factory=dict)

    def __post_init__(self):
        # Check for valid scale definitions
        if self.scale_def not in SCALE_DEFINITIONS:
            raise ValueError(f"Unknown scale_def: {self.scale_def!r}")
        # Check for valid error definitions
        # (case-insensitive, like Util_emis3D.signal_error)
        if self.error_definition.lower() not in ERROR_DEFINITIONS:
            hint = {
                "inverse": "use 'constant': it has the same shape, and the overall error scale changes neither the fit nor its ranking",
                "inverse square": "it is now called 'poisson'",
            }.get(self.error_definition.lower(), f"choose from {ERROR_DEFINITIONS}")
            raise ValueError(f"Unknown error_definition {self.error_definition!r}: {hint}")
        if self.fit_method not in FIT_METHODS:
            raise ValueError(f"Unknown fit_method: {self.fit_method!r}; choose from {FIT_METHODS}")
        if self.data_units is not None:
            try:
                parse_unit(self.data_units)
            except ValueError as e:
                raise ValueError(f"data_units: {e}") from None
        for name in ("warn_at_bounds", "progress"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be true or false, got {getattr(self, name)!r}")
        if isinstance(self.keep_best, bool) or not isinstance(self.keep_best, int) or self.keep_best < 1:
            raise ValueError(f"keep_best must be a whole number >= 1 (how many of the best fits of each time are kept), got {self.keep_best!r}")
        if self.error_floor < 0 or self.error_relative < 0:
            raise ValueError("error_floor and error_relative must be >= 0")
        if self.error_floor_scope not in ("camera", "global"):
            raise ValueError(f"error_floor_scope must be camera or global, got {self.error_floor_scope!r}")
        if not isinstance(self.use_data_errors, bool):
            raise ValueError("use_data_errors must be true or false")
        if self.use_data_errors and self.error_definition.lower() != "floor_relative":
            raise ValueError(f"use_data_errors needs error_definition floor_relative (it raises that model's floor), not {self.error_definition!r}")
        if self.error_definition.lower() == "floor_relative" and self.error_floor == 0 and self.noise_window is None and not self.use_data_errors:
            raise ValueError("floor_relative needs error_floor > 0, a noise_window or use_data_errors, or near-zero channels get zero error")
        if self.noise_window is not None and (len(self.noise_window) != 2 or self.noise_window[0] >= self.noise_window[1]):
            raise ValueError("noise_window must be [t_start, t_end] with t_start < t_end")
        for name, bolo in self.BOLOMETERS.items():
            bad = (bolo or {}).get("badChannels", [])
            if not isinstance(bad, list):
                raise ValueError(f"BOLOMETERS.{name}.badChannels must be a list of channel names")
            for key in ("error_floor", "error_relative"):
                v = (bolo or {}).get(key)
                if v is not None and not (isinstance(v, (int, float)) and v >= 0):
                    raise ValueError(f"BOLOMETERS.{name}.{key} must be a number >= 0")
            if (bolo or {}).get("data_units") is not None:
                try:
                    parse_unit(bolo["data_units"])
                except ValueError as e:
                    raise ValueError(f"BOLOMETERS.{name}.data_units: {e}") from None
            unknown = sorted(set(bolo or {}) - {"dataFileName", "scalingFactor", "badChannels", "error_floor", "error_relative", "data_units"})
            if unknown:
                raise ValueError(f"BOLOMETERS.{name}: unknown key(s) {unknown}; it takes dataFileName, scalingFactor, badChannels, error_floor, error_relative, data_units")
        # --- Uncertainty block: known options, calibration for configured cameras only
        from emis3d.uncertainty import UncertaintyConfig

        unc = UncertaintyConfig.from_info({"uncertainty": self.uncertainty})
        unknown_cams = set(unc.calibration) - set(self.BOLOMETERS)
        if unknown_cams:
            raise ValueError(f"uncertainty.calibration lists cameras not in BOLOMETERS: {sorted(unknown_cams)}")
        # --- Evaluation times
        if self.tstart is None and (self.tend is not None or self.Nt is not None):
            raise ValueError("tend and Nt need tstart")
        if self.tstart is not None and self.tend is not None and self.tend < self.tstart:
            raise ValueError(f"tend ({self.tend}) is before tstart ({self.tstart})")
        if self.Nt is not None and (int(self.Nt) != self.Nt or self.Nt < 1):
            raise ValueError(f"Nt must be a whole number >= 1, got {self.Nt}")
        # --- The solver, and what it needs
        if self.solver not in SOLVERS:
            raise ValueError(f"solver must be one of {SOLVERS}, got {self.solver!r}")
        self._check_bounds()
        if not isinstance(self.toroidal_floor, bool):
            raise ValueError("toroidal_floor must be true or false")
        if self.toroidal_floor and self.scale_def.lower() not in ("exponential", "linear"):
            raise ValueError(f"toroidal_floor needs scale_def exponential or linear (with {self.scale_def!r} "
                             "there is no peak for a floor to sit under)")
        if self.injector is not None and not (isinstance(self.injector, str) and self.injector):
            raise ValueError(f"injector must be the name of an injector in the machine settings, got {self.injector!r}")
        if self.solver == "parametric":
            self._check_parametric()
        elif not (self.radDistDirectories_LocDependent or self.radDistDirectories_LocIndependent):
            raise ValueError("solver: library needs radDistDirectories_LocIndependent or _LocDependent (or use solver: parametric)")

    def _check_bounds(self) -> None:
        unknown = sorted(set(self.bounds) - {"a", "b"})
        if unknown:
            raise ValueError(f"bounds takes a and b, not {unknown} (model parameters go under parametric.bounds)")
        for k, v in self.bounds.items():
            if not (isinstance(v, (list, tuple)) and len(v) == 2 and all(isinstance(x, (int, float)) for x in v) and v[0] < v[1]):
                raise ValueError(f"bounds.{k} must be [low, high] with low < high, got {v!r}")
        if "a" in self.bounds and self.bounds["a"][0] < 0:
            raise ValueError("bounds.a must not go below 0")

    def amplitude_bounds(self) -> tuple[float, float]:
        """Bounds of the amplitude a: the config's, else AMPLITUDE_BOUNDS."""
        return tuple(self.bounds.get("a", AMPLITUDE_BOUNDS))  # type: ignore[return-value]

    def decay_bounds(self) -> tuple[float, float]:
        """Bounds of the toroidal decay b: the config's, else DECAY_BOUNDS for the scale_def."""
        default = DECAY_BOUNDS.get(self.scale_def.lower(), DECAY_BOUNDS["exponential"])
        return tuple(self.bounds.get("b", default))  # type: ignore[return-value]

    @staticmethod
    def _check_smooth(block) -> None:
        """parametric.smooth: the times fitted together (emis3d.smooth). Absent or false: every time on its own."""
        if block is None or block is False:
            return

        def fraction(value) -> bool:
            return not isinstance(value, bool) and isinstance(value, (int, float)) and 0 < value <= 1

        if not isinstance(block, dict):
            raise ValueError("parametric.smooth must be a block, e.g. smooth: {step: 0.1} (leave it out to fit every time on its own)")
        unknown = sorted(set(block) - {"step", "steps", "sweeps", "reach"})
        if unknown:
            raise ValueError(f"Unknown parametric.smooth options {unknown}; the block takes ['reach', 'step', 'steps', 'sweeps']")
        if "step" in block and not fraction(block["step"]):
            raise ValueError(f"parametric.smooth.step must be a fraction above 0 and at most 1 (the allowed change of a parameter between "
                             f"neighbouring times, as a fraction of its range), got {block['step']!r}")
        steps = block.get("steps") or {}
        if not isinstance(steps, dict) or not all(isinstance(k, str) and fraction(v) for k, v in steps.items()):
            raise ValueError(f"parametric.smooth.steps must give fractions by parameter name, e.g. {{spray_s: 0.05}}, got {steps!r}")
        for key, what in (("sweeps", "the most refitting sweeps"), ("reach", "how many times away an arrangement is tried")):
            value = block.get(key, 1)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"parametric.smooth.{key} ({what}) must be a whole number of at least 1, got {value!r}")

    def _check_parametric(self) -> None:
        from emis3d.parametric import MODELS

        p = self.parametric
        if not p:
            raise ValueError("solver: parametric needs a parametric block (models, matrices, ...)")
        allowed = {"models", "matrices", "equilibrium", "bounds", "fixed", "maxiter", "popsize", "seed", "supersample",
                   "transits", "substeps", "psi_max", "composites", "smooth"}
        unknown = sorted(set(p) - allowed)
        if unknown:
            hint = " (use models: [ring], a list)" if "model" in unknown else ""
            raise ValueError(f"Unknown parametric options {unknown}{hint}; the block takes {sorted(allowed)}")
        composites = self._check_composites(p.get("composites") or {}, MODELS)
        models = p.get("models")
        if not isinstance(models, list) or not models:
            raise ValueError(f"parametric.models must be a list of models to fit and compare, from {sorted(MODELS)} or parametric.composites")
        bad = sorted(set(models) - set(MODELS) - set(composites))
        if bad:
            raise ValueError(f"parametric.models: unknown model(s) {bad}; choose from {sorted(MODELS)} or the composites {sorted(composites)}")
        matrices = p.get("matrices") or ["medium"]
        if not isinstance(matrices, list) or not all(isinstance(m, str) for m in matrices):
            raise ValueError("parametric.matrices must be a list of matrix names (coarsest first), e.g. [low, medium]")
        self._check_smooth(p.get("smooth"))
        for key in ("bounds", "fixed"):
            block = p.get(key) or {}
            stray = sorted(set(block) - set(MODELS))
            if stray:
                raise ValueError(f"parametric.{key} is per model ({sorted(MODELS)}): {{ring: {{sigma_R: ...}}}}; "
                                 f"{stray} are not models (a and b go under the top-level bounds)")
            for model, params in block.items():
                names = set(MODELS[model]["params"])
                extra = sorted(set(params or {}) - names)
                if extra:
                    raise ValueError(f"parametric.{key}.{model} names {extra}, which the {model} model does not have ({sorted(names)})")
                if key == "bounds":
                    for name, v in (params or {}).items():
                        if not (isinstance(v, (list, tuple)) and len(v) == 2 and v[0] < v[1]):
                            raise ValueError(f"parametric.bounds.{model}.{name} must be [low, high] with low < high, got {v!r}")
        from emis3d.parametric import NEEDS_EQUILIBRIUM

        used = [m for m in models if m in MODELS] + [c["model"] for m in models if m in composites for c in composites[m]["components"]]
        from emis3d.parametric import NEEDS_INJECTOR

        spray = sorted({m for m in used if m in NEEDS_INJECTOR})
        if spray and not self.injector:
            raise ValueError(f"the {', '.join(spray)} model needs injector: (an SPI injector from the machine settings)")
        needing = sorted({m for m in used if m in NEEDS_EQUILIBRIUM})
        if needing and not p.get("equilibrium"):
            raise ValueError(f"parametric.equilibrium (a g-file name) is required for the {', '.join(needing)} model(s)")
        if self.scale_def.lower() not in ("constant", "exponential", "linear", "step"):
            raise ValueError("the parametric solver supports scale_def constant, exponential, linear or step")

    @staticmethod
    def _check_composites(composites, MODELS) -> dict:
        """
        parametric.composites: {name: {components: [{model, name, bounds, fixed}], shared_toroidal}}.
        Two or more components, distinct identifier names, known models, and bounds and fixed values
        only for parameters the component's model has (plus decay / phi_source / phi_peak bounds).
        """
        if not isinstance(composites, dict):
            raise ValueError("parametric.composites must map composite names to {components: [...], shared_toroidal: ...}")
        for cname, cdef in composites.items():
            where = f"parametric.composites.{cname}"
            if cname in MODELS:
                raise ValueError(f"{where}: the name is a model's; choose another")
            if not isinstance(cdef, dict) or not isinstance(cdef.get("components"), list):
                raise ValueError(f"{where} needs components: a list of {{model, name}}")
            extra = sorted(set(cdef) - {"components", "shared_toroidal"})
            if extra:
                raise ValueError(f"{where}: unknown key(s) {extra}; it takes components and shared_toroidal")
            if not isinstance(cdef.get("shared_toroidal", False), bool):
                raise ValueError(f"{where}.shared_toroidal must be true or false")
            comps = cdef["components"]
            if len(comps) < 2:
                raise ValueError(f"{where} needs at least two components")
            seen = set()
            for k, comp in enumerate(comps):
                cw = f"{where}.components[{k}]"
                if not isinstance(comp, dict) or "model" not in comp or "name" not in comp:
                    raise ValueError(f"{cw} needs model and name")
                extra = sorted(set(comp) - {"model", "name", "bounds", "fixed"})
                if extra:
                    raise ValueError(f"{cw}: unknown key(s) {extra}; it takes model, name, bounds, fixed")
                if comp["model"] not in MODELS:
                    raise ValueError(f"{cw}: unknown model {comp['model']!r}; choose from {sorted(MODELS)}")
                if not str(comp["name"]).isidentifier() or comp["name"] in seen:
                    raise ValueError(f"{cw}: name must be a distinct identifier (letters, digits, _), got {comp['name']!r}")
                seen.add(comp["name"])
                params = set(MODELS[comp["model"]]["params"])
                for key in ("bounds", "fixed"):
                    allowed_keys = params | ({"decay", "phi_source", "phi_peak"} if key == "bounds" else set())
                    stray = sorted(set(comp.get(key) or {}) - allowed_keys)
                    if stray:
                        raise ValueError(f"{cw}.{key} names {stray}, which the {comp['model']} model does not have ({sorted(params)})")
                for name, v in (comp.get("bounds") or {}).items():
                    if not (isinstance(v, (list, tuple)) and len(v) == 2 and v[0] < v[1]):
                        raise ValueError(f"{cw}.bounds.{name} must be [low, high] with low < high, got {v!r}")
        return composites

    def toroidal_unknowns(self) -> list[str]:
        """
        The toroidal profile's free parameters per radDist: its amplitude, the
        decay (exponential and linear, when fitted), the floor, and the peak's
        location (vary_peak_rad_location). The step scale has one amplitude
        per camera location, exactly as many as it can determine.
        """
        s = self.scale_def.lower()
        if s in ("constant", "step"):
            return ["a"] if s == "constant" else []
        if self.solver == "parametric" and not self._fits_axisymmetric():
            return []  # field-aligned structures make their own toroidal profile (and carry it in their poloidal pattern)
        out = ["a"]
        if self.enable_dphi_scaling or self.solver == "parametric":
            out.append("b")
        if self.toroidal_floor:
            out.append("c (floor)")
        if self.vary_peak_rad_location:
            out.append("peak location")
        return out

    def _fits_axisymmetric(self) -> bool:
        """Whether a parametric run fits any axisymmetric model (alone or as a composite component)."""
        from emis3d.parametric import MODELS

        p = self.parametric or {}
        comps = p.get("composites") or {}
        used = [m for m in p.get("models", []) if m in MODELS] + [c["model"] for m in p.get("models", []) if m in comps
                                                                   for c in comps[m]["components"]]
        return any(not MODELS[m].get("field_aligned") for m in used if m in MODELS)

    def toroidal_points(self, camera_angles: dict, injection_deg: float) -> list[float]:
        """
        The points of the toroidal profile the cameras sample. With the peak at
        the injector the profile is symmetric about it, so cameras the same
        angle away on either side sample the same point: the points are the
        distinct distances from the injector. With a fitted peak location they
        are the distinct camera angles.
        """
        angles = [float(camera_angles[c]) % 360.0 for c in self.BOLOMETERS if c in camera_angles]
        if self.vary_peak_rad_location:
            return sorted({round(a, 1) for a in angles})
        return sorted({round(abs((a - injection_deg + 180.0) % 360.0 - 180.0), 1) for a in angles})

    def toroidal_identifiability(self, camera_angles: dict, injection_deg: float | None = None) -> str | None:
        """
        A warning when the toroidal profile has more free parameters than
        points the cameras sample (camera_angles: {camera: phi [deg]}), else None.
        """
        inj = float(self.injectionLocation if injection_deg is None else injection_deg)
        points = self.toroidal_points(camera_angles, inj)
        unknowns = self.toroidal_unknowns()
        if points and len(unknowns) > len(points):
            where = (f"camera angles {', '.join(f'{p:g}' for p in points)} deg" if self.vary_peak_rad_location
                     else f"{', '.join(f'{p:g}' for p in points)} deg from the injector")
            return (f"the toroidal profile has {len(unknowns)} free parameters ({', '.join(unknowns)}) but the cameras sample "
                    f"only {len(points)} point(s) of it ({where}): they cannot all be determined at one time; drop one "
                    "(toroidal_floor, vary_peak_rad_location, or fix b) or add a camera at another distance from the injector")
        return None

    def eval_times(self) -> list[float]:
        """
        Evaluation times from tstart, tend and Nt: Nt evenly spaced times from
        tstart to tend, inclusive. tstart alone, or tend == tstart, gives one
        time (whatever Nt is). Times are rounded to 1e-9 so they can be used as
        dictionary keys (run.bestFits[50.951]). Empty if tstart is not set.
        """
        if self.tstart is None:
            return []
        tend = self.tstart if self.tend is None else self.tend
        if tend == self.tstart:
            return [float(self.tstart)]
        n = int(self.Nt) if self.Nt is not None else 1
        return [float(t) for t in np.round(np.linspace(self.tstart, tend, n), 9)]

    def time_grid_problem(self) -> str | None:
        """
        A message when tend lies after tstart but Nt is 1 (its default):
        eval_times then gives tstart alone, and the rest of the range is
        not fitted. None when the times are as they read. Emis3D logs it as
        a warning when the config is loaded, and `emis3d check` reports it.
        """
        if self.tstart is None or self.tend is None or self.tend == self.tstart:
            return None
        if (int(self.Nt) if self.Nt is not None else 1) > 1:
            return None
        nt = "Nt is not set (it defaults to 1)" if self.Nt is None else "Nt is 1"
        return (f"tend ({self.tend}) is after tstart ({self.tstart}) but {nt}: only t = {self.tstart} is fitted. "
                "Set Nt to the number of times from tstart to tend (inclusive), or remove tend")

    @classmethod
    def from_dict(cls, d: dict) -> "RunConfig":
        known = {f.name for f in fields(cls)}
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"Unknown run-config keys: {sorted(unknown)}")
        return cls(**d)
