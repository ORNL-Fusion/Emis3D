"""
tests/test_progress.py

What a run says while it works: the progress line (emis3d.progress, the run
config's `progress`, `emis3d run --no-progress`) and the switch for the
warnings about parameters at their bounds (the run config's warn_at_bounds).
"""

import io
import logging
import sys
from types import SimpleNamespace

import numpy as np
import pytest

import emis3d.pipeline as pipeline
from emis3d import progress
from emis3d.cli import main
from emis3d.pipeline import run
from emis3d.progress import Progress, clock, current
from emis3d.run_config import RunConfig
from emis3d.util_emis3D import FitPool
from test_parallel_times import PARAMETRIC, numbers, parametric_workspace
from test_parametric import RUN as MINIMAL

RUN = {**MINIMAL, "radDistDirectories_LocIndependent": ["rings"]}
TWO_MODELS = {**PARAMETRIC, "models": ["ring", "tube"]}


class Terminal(io.StringIO):
    """A stream that says it is a terminal, and can show what one would display."""

    def isatty(self) -> bool:
        return True

    def screen(self) -> list:
        lines, row, col = [[]], 0, 0
        for ch in self.getvalue():
            if ch == "\r":
                col = 0
            elif ch == "\n":
                row, col = row + 1, 0
                lines.append([])
            else:
                lines[row][col:col + 1] = ch
                col += 1
        return ["".join(line).rstrip() for line in lines]

    def frames(self) -> list:
        return [f.rstrip() for f in self.getvalue().split("\r") if f.startswith("[")]


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


# ---------------------------------------------------------------------------
# The line
# ---------------------------------------------------------------------------

def test_clock():
    assert clock(0) == "0:00:00" and clock(75.4) == "0:01:15" and clock(3 * 3600 + 62) == "3:01:02"


def test_the_line_counts_steps_and_part_steps():
    now = Clock()
    bar = Progress(4, stream=io.StringIO(), clock_now=now)
    assert bar.line() == "[....................]   0%  time 1/4 | 0:00:00 elapsed"
    bar.begin("t = 10.2")
    now.t = 30.0
    bar.within(0.5, "ring (1/2 models)")
    assert bar.portion() == 0.125
    assert bar.line() == "[##..................]  12%  time 1/4 | t = 10.2: ring (1/2 models) | 0:00:30 elapsed, about 0:03:30 left"
    bar.done()
    assert bar.portion() == 0.25 and "time 2/4" in bar.line() and "ring" not in bar.line()
    bar.done(3)
    assert bar.line().startswith("[####################] 100%  time 4/4") and "left" not in bar.line()
    bar.within(0.7)                                                             # nothing lies beyond the last step
    assert bar.portion() == 1.0


def test_the_time_left_waits_until_there_is_something_to_go_on():
    now = Clock()
    bar = Progress(100, stream=io.StringIO(), clock_now=now)
    bar.done()
    now.t = 60.0
    assert "left" not in bar.line()                                             # 1% done: too little to scale up
    bar.done(9)
    now.t = 3.0
    assert "left" not in bar.line()                                             # three seconds in
    now.t = 100.0
    assert bar.line().endswith("0:01:40 elapsed, about 0:15:00 left")


def test_on_a_terminal_the_line_is_redrawn_in_place_and_removed_at_the_end():
    now, term = Clock(), Terminal()
    with Progress(2, stream=term, clock_now=now) as bar:
        assert bar.in_place and current() is bar
        bar.begin("t = 1")
        for k in range(1, 6):                                                   # reports closer together than the redraw interval are not all drawn
            now.t += 0.05
            bar.within(k / 5)
        assert len(term.frames()) == 2
        bar.done()
        bar.begin("t = 2")
        now.t += 1.0
        bar.within(0.5, "a longer description of what it is doing")
        bar.within(0.5, "short")                                                # too soon to be drawn
        now.t += 1.0
        bar.within(0.6, "short")
        assert term.screen()[-1].endswith("t = 2: short | 0:00:02 elapsed")     # the longer line's end is wiped
    assert "\n" not in term.getvalue() and term.screen() == [""]                # one line throughout, and nothing left of it
    assert current() is not bar


def test_what_is_printed_meanwhile_goes_above_the_line(monkeypatch):
    out, err = Terminal(), Terminal()
    monkeypatch.setattr(sys, "stdout", out)
    monkeypatch.setattr(sys, "stderr", err)
    now = Clock()
    with Progress(3, stream=err, clock_now=now) as bar:
        bar.begin("t = 1")
        print("a result")                                                       # stdout
        assert logging.lastResort.stream is sys.stderr                          # logging's default handler writes to whatever sys.stderr is now
        sys.stderr.write("a warning\n")
        print("part of a line, ", end="", file=sys.stderr)
        now.t += 5.0
        bar.within(0.5)                                                         # waits: the line is not finished
        print("and its end", file=sys.stderr)
        shown = err.screen()
        assert shown[:2] == ["a warning", "part of a line, and its end"] and shown[2].startswith("[###.................]  17%  time 1/3 | t = 1")
    assert out.getvalue() == "a result\n"
    assert err.screen() == ["a warning", "part of a line, and its end", ""]
    assert sys.stdout is out and sys.stderr is err                              # put back


def test_elsewhere_a_line_is_written_now_and_then():
    now, log = Clock(), io.StringIO()
    with Progress(3, stream=log, clock_now=now) as bar:
        assert not bar.in_place
        saved = (sys.stdout, sys.stderr)
        bar.begin("t = 1")
        for _ in range(50):
            now.t += 1.0
            bar.within(0.5)
        assert log.getvalue() == ""                                             # under a minute: nothing
        now.t += 15.0
        bar.done()
        now.t += 30.0
        bar.begin("t = 2")                                                      # too soon after the last
        now.t += 40.0
        bar.within(0.5, "ring")
        assert (sys.stdout, sys.stderr) == saved                                # nothing is redirected
    assert log.getvalue().splitlines() == [
        "progress: [#######.............]  33%  time 2/3 | t = 1 | 0:01:05 elapsed, about 0:02:10 left",
        "progress: [##########..........]  50%  time 2/3 | t = 2: ring | 0:02:15 elapsed, about 0:02:15 left",
        "progress: done in 0:02:15"]


def test_a_short_run_s_log_is_left_alone():
    now, log = Clock(), io.StringIO()
    with Progress(2, stream=log, clock_now=now) as bar:
        bar.begin("t = 1")
        now.t = 20.0
        bar.done(2)
    assert log.getvalue() == ""


def test_a_failed_run_does_not_say_done():
    now, log = Clock(), io.StringIO()
    with pytest.raises(RuntimeError), Progress(2, stream=log, clock_now=now) as bar:
        now.t = 90.0
        bar.done()
        raise RuntimeError("the fit failed")
    assert log.getvalue().count("progress:") == 1 and "done in" not in log.getvalue()
    assert not isinstance(current(), Progress)


def test_a_new_stage_counts_from_its_own_start():
    now = Clock()
    bar = Progress(3, stream=io.StringIO(), clock_now=now)
    bar.done(3)
    now.t = 100.0
    bar.restart(10, "local fit", "fitting the times together")
    assert bar.line() == "[....................]   0%  local fit 1/10 | fitting the times together | 0:01:40 elapsed"
    now.t = 120.0
    bar.done(5)
    assert bar.line().endswith("| 0:02:00 elapsed, about 0:00:20 left")           # the stage's own pace, the run's elapsed time


def test_with_nothing_active_reports_are_dropped():
    silent = current()
    assert not isinstance(silent, Progress)
    silent.begin("t = 1")
    silent.within(0.5, "ring")
    silent.refresh()
    silent.restart(3, "search")
    silent.done()


# ---------------------------------------------------------------------------
# The settings
# ---------------------------------------------------------------------------

def test_both_are_on_unless_set():
    cfg = RunConfig.from_dict(RUN)
    assert cfg.progress is True and cfg.warn_at_bounds is True
    cfg = RunConfig.from_dict({**RUN, "progress": False, "warn_at_bounds": False})
    assert cfg.progress is False and cfg.warn_at_bounds is False


@pytest.mark.parametrize("name", ["progress", "warn_at_bounds"])
@pytest.mark.parametrize("value", ["no", 0, None])
def test_they_are_true_or_false(name, value):
    with pytest.raises(ValueError, match=f"{name} must be true or false"):
        RunConfig.from_dict({**RUN, name: value})


class Fake:
    """Enough of an Emis3D object for pipeline.run: three times, each reporting as the real one does."""

    info: dict = {}

    def __init__(self, runConfigName=None, workspace=None):
        self.info = dict(type(self).info)
        self.active = []

    def eval_times(self):
        return [1.0, 2.0, 3.0]

    def _perform_fits(self, evalTime=None, cleanup=None, after_each=None):
        for t in self.eval_times() if evalTime is None else [evalTime]:
            bar = current()
            self.active.append(bar)
            bar.begin(f"t = {t:g}")
            bar.done()

    def close(self):
        pass


def test_run_makes_the_line_unless_told_not_to(monkeypatch):
    monkeypatch.setattr("emis3d.emis3D.Emis3D", Fake)
    monkeypatch.setattr(Fake, "info", {})
    e = run("run.yaml", plots=False, save=False)
    assert all(isinstance(bar, Progress) for bar in e.active) and e.active[0].total == 3 and e.active[0].finished == 3
    assert not isinstance(current(), Progress)                                  # over when the run is

    e = run("run.yaml", plots=False, save=False, times=[1.0, 2.0])              # the times given, one call each
    assert len(e.active) == 2 and e.active[0] is e.active[1] and e.active[0].total == 2 and e.active[0].finished == 2

    e = run("run.yaml", plots=False, save=False, progress=False)
    assert not any(isinstance(bar, Progress) for bar in e.active)
    monkeypatch.setattr(Fake, "info", {"progress": False})                      # the run config's
    e = run("run.yaml", plots=False, save=False)
    assert not any(isinstance(bar, Progress) for bar in e.active)
    e = run("run.yaml", plots=False, save=False, progress=True)                 # run's own word comes first
    assert all(isinstance(bar, Progress) for bar in e.active)


def test_shared_times_have_the_line_only_on_a_terminal(monkeypatch):
    # workers on the times, and the times fitted together, print a line for each time or stage themselves
    e = SimpleNamespace(info={}, eval_times=lambda: [1.0, 2.0])
    monkeypatch.setattr(sys, "stderr", io.StringIO())
    assert isinstance(pipeline._progress_line(e, None, None, shared=False), Progress)
    assert pipeline._progress_line(e, None, None, shared=True) is None
    monkeypatch.setattr(sys, "stderr", Terminal())
    assert isinstance(pipeline._progress_line(e, None, None, shared=True), Progress)
    assert pipeline._progress_line(e, None, False, shared=True) is None


def test_the_run_command_has_no_progress(monkeypatch):
    seen = {}

    def fake_run(config, **kwargs):
        seen.update(kwargs)
        return SimpleNamespace(bestFits={}, _results_dir=lambda: "results")

    monkeypatch.setattr(pipeline, "run", fake_run)
    assert main(["run", "run.yaml"]) == 0 and seen["progress"] is None          # the run config's
    assert main(["run", "run.yaml", "--no-progress"]) == 0 and seen["progress"] is False


# ---------------------------------------------------------------------------
# What reports
# ---------------------------------------------------------------------------

def test_the_fit_pool_reports_each_job(monkeypatch):
    monkeypatch.setattr("emis3d.util_emis3D._fit_job", lambda job: (job, "fit", None))
    ticks = []
    assert FitPool(1).map([0, 1, 2], tick=lambda k, n: ticks.append((k, n))) == [(0, "fit", None), (1, "fit", None), (2, "fit", None)]
    assert ticks == [(1, 3), (2, 3), (3, 3)]
    assert FitPool(1).map([0, 1]) == [(0, "fit", None), (1, "fit", None)]       # and none is needed


def test_as_completed_gives_every_future_and_calls_back_while_waiting():
    from concurrent.futures import ThreadPoolExecutor
    import time

    calls = []
    with ThreadPoolExecutor(2) as pool:
        futures = [pool.submit(time.sleep, 0.15), pool.submit(time.sleep, 0.01)]
        got = list(pipeline._as_completed(futures, lambda: calls.append(1), every=0.02))
    assert set(got) == set(futures) and got[0] is futures[1] and len(calls) >= 3


def test_the_joint_fit_s_jobs_are_counted(monkeypatch):
    monkeypatch.setitem(pipeline._SmoothRunner.JOBS, "search", lambda t: {"time": t})
    now, term = Clock(), Terminal()
    with Progress(4, stream=term, clock_now=now) as bar:
        out = pipeline._SmoothRunner().run("search", [(1.0,), (2.0,), (3.0,)])
        assert out == [{"time": 1.0}, {"time": 2.0}, {"time": 3.0}]
        assert (bar.total, bar.unit, bar.finished, bar.label) == (3, "search", 3, "fitting the times together")
    assert any("search 2/3 | fitting the times together" in frame for frame in term.frames())


def one_time(root, **config):
    return parametric_workspace(root, parametric=TWO_MODELS, tstart=10.0, tend=10.0, Nt=1, **config)


def test_a_parametric_run_reports_its_models_and_generations(tmp_path, monkeypatch):
    seen = []
    real = Progress.within

    def within(self, fraction, detail=None):
        seen.append((round(float(fraction), 3), detail))
        real(self, fraction, detail)

    monkeypatch.setattr(Progress, "within", within)
    quiet = run(one_time(tmp_path / "quiet"), workspace=tmp_path / "quiet", plots=False, save=False, progress=False)
    assert seen == []
    e = run(one_time(tmp_path / "shown"), workspace=tmp_path / "shown", plots=False, save=False)
    shares = [s for s, _ in seen]
    assert shares == sorted(shares) and shares[0] == 0.0 and shares[-1] == 1.0  # it only goes forward
    ring = [s for s, d in seen if d == "ring (1/2 models)"]
    tube = [s for s, d in seen if d == "tube (2/2 models)"]
    assert len(ring) + len(tube) == len(seen) and len(ring) > 3 and len(tube) > 3   # every generation, not only the models' ends
    assert max(ring) == 0.5 and min(tube) == 0.5 and 0.45 in ring                # a model's search is nine tenths of it
    a, b = numbers(e)[10.0], numbers(quiet)[10.0]                               # watching changes nothing
    assert a[0] == b[0] and a[1] == b[1] and a[2] == b[2] and np.array_equal(a[3], b[3]) and a[4] == b[4] and a[5] == b[5]


def test_bounds_warnings_can_be_turned_off_and_the_fits_stay_marked(tmp_path, caplog):
    tight = {**TWO_MODELS, "bounds": {"ring": {"startR": [1.2, 1.3]}}}           # the truth is outside: the fit ends on the bound

    def fit(root, **config):
        caplog.clear()
        cfg = parametric_workspace(root, parametric=tight, tstart=10.0, tend=10.0, Nt=1, **config)
        with caplog.at_level(logging.WARNING, logger="emis3d"):
            e = run(cfg, workspace=root, plots=False, save=False, progress=False)
        return e, [r.getMessage() for r in caplog.records if " at its " in r.getMessage()]

    e, warned = fit(tmp_path / "warned")
    assert any(m.startswith("ring fit: startR at its") and "widen the bound" in m for m in warned)
    marks = {r.model: r.at_bounds for r in e.bestFits[10.0]["parametric_models"]}
    assert any("startR" in flag for flag in marks["ring"])

    e, warned = fit(tmp_path / "silent", warn_at_bounds=False)
    assert warned == []
    assert {r.model: r.at_bounds for r in e.bestFits[10.0]["parametric_models"]} == marks   # the same fits, marked the same
    assert e.bestFits[10.0]["at_bounds"] == list(e.bestFits[10.0]["parametric"].at_bounds)


def test_the_library_fit_s_bounds_warning_follows_the_setting():
    from emis3d.emis3D import Emis3D

    e = Emis3D(initialize=False)
    e.info = {}
    assert e._warn_at_bounds() is True
    e.info = {"warn_at_bounds": False}
    assert e._warn_at_bounds() is False
    assert progress.current() is not None
