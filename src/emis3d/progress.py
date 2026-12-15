"""
emis3d/progress.py

A run's progress on one line:

    [#########...........]  45%  time 3/6 | t = 10.2: helical_psi (2/4 models) | 0:01:10 elapsed, about 0:01:25 left

pipeline.run makes one Progress for the run (the run config's `progress`,
on by default; `emis3d run --no-progress`) and makes it the active one; the
code that does the work reports to whatever is active, through current():

    bar = current()
    bar.begin("t = 10.2")            a step starts (a time)
    bar.within(0.4, "ring (1/4)")    how far into the step, and what it is doing
    bar.done()                       the step is finished
    bar.refresh()                    nothing new, but the clock has moved on

With no active Progress (a library call, a worker process), current() is one
that does nothing, so the callers need no checks.

On a terminal the line is redrawn in place, on stderr, and anything the
program prints or logs meanwhile appears above it. Anywhere else (a log
file, a batch job, a notebook) nothing is redrawn: a full line is written
at most every PLAIN_INTERVAL seconds, so a long run's log shows where it is
and a short one's is left alone.

The time left is the time taken so far scaled by what is left, and is
shown once there is enough to go on. Steps are not equally long (a
composite model takes longer than a single one), so it is a rough figure.
"""

from __future__ import annotations

import shutil
import sys
import time

REDRAW_INTERVAL = 0.2   # seconds between redraws on a terminal
PLAIN_INTERVAL = 60.0   # seconds between lines anywhere else
BAR_WIDTH = 20


def clock(seconds: float) -> str:
    """Seconds as h:mm:ss."""
    seconds = max(0, int(round(seconds)))
    return f"{seconds // 3600}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"


class _Above:
    """
    Stands in for sys.stdout or sys.stderr while a bar is drawn on a
    terminal: what is written goes above the bar, which is cleared first and
    drawn again once the line is complete.
    """

    def __init__(self, stream, bar: Progress):
        self._stream, self._bar = stream, bar

    def write(self, text: str) -> int:
        if not text:
            return 0
        self._bar._clear()
        written = self._stream.write(text)
        self._bar._held = not text.endswith("\n")  # part of a line: the bar waits for its end
        if not self._bar._held:
            self._bar._draw(force=True)
        return written

    def flush(self) -> None:
        self._stream.flush()

    def __getattr__(self, name):
        return getattr(self._stream, name)


class Progress:
    """
    The progress of `total` steps of one kind (unit: "time"), each of which
    can report how far into it the work is. See the module's text.

    stream   : where it is written (default: stderr)
    in_place : redraw one line (default: when the stream is a terminal);
               otherwise write a line now and then
    """

    def __init__(self, total: int, unit: str = "time", stream=None, in_place: bool | None = None,
                 redraw_interval: float = REDRAW_INTERVAL, plain_interval: float = PLAIN_INTERVAL, clock_now=time.monotonic):
        self.total, self.unit = max(int(total), 0), unit
        self.stream = sys.stderr if stream is None else stream
        self.in_place = bool(getattr(self.stream, "isatty", lambda: False)()) if in_place is None else bool(in_place)
        self.redraw_interval, self.plain_interval, self._now = float(redraw_interval), float(plain_interval), clock_now
        self.finished, self.fraction, self.label, self.detail = 0, 0.0, "", ""
        self._started = self._now()
        self._stage_started = self._started
        self._last_write = self._started if not self.in_place else -float("inf")
        self._drawn, self._held, self._wrote_plain, self._closed = 0, False, False, False
        self._saved_streams: tuple | None = None

    # --- what the work reports --------------------------------------------
    def begin(self, label: str = "") -> None:
        """A step starts; label says which (e.g. "t = 10.2")."""
        self.label, self.detail, self.fraction = str(label), "", 0.0
        self._draw()

    def within(self, fraction: float, detail: str | None = None) -> None:
        """How far into the current step the work is (0 to 1), and what it is doing."""
        self.fraction = min(max(float(fraction), 0.0), 1.0)
        if detail is not None:
            self.detail = str(detail)
        self._draw()

    def done(self, steps: int = 1) -> None:
        """The current step is finished (or `steps` of them)."""
        self.finished = min(self.finished + int(steps), self.total) if self.total else self.finished + int(steps)
        self.fraction, self.detail = 0.0, ""
        self._draw(force=self.in_place)

    def refresh(self) -> None:
        """Nothing new, but time has passed: the line is drawn again if it is due (while waiting for worker processes)."""
        self._draw()

    def restart(self, total: int, unit: str, label: str = "") -> None:
        """A new stage with its own steps (the joint fit's: searching, trying arrangements, finishing)."""
        self.total, self.unit, self.finished, self.fraction = max(int(total), 0), unit, 0, 0.0
        self.label, self.detail = str(label), ""
        self._stage_started = self._now()
        self._draw(force=self.in_place)

    # --- the line -----------------------------------------------------------
    def portion(self) -> float:
        """The share of the steps that is done, part steps included."""
        if not self.total:
            return 0.0
        return min((self.finished + (self.fraction if self.finished < self.total else 0.0)) / self.total, 1.0)

    def line(self) -> str:
        share = self.portion()
        filled = int(round(BAR_WIDTH * share))
        going = min(self.finished + 1, self.total)
        parts = [f"[{'#' * filled}{'.' * (BAR_WIDTH - filled)}] {100 * share:3.0f}%  {self.unit} {going}/{self.total}"]
        what = self.label + (": " if self.label and self.detail else "") + self.detail
        if what:
            parts.append(what)
        elapsed, staged = self._now() - self._started, self._now() - self._stage_started
        timing = f"{clock(elapsed)} elapsed"
        if 0.02 <= share < 1.0 and staged >= 5.0:
            timing += f", about {clock(staged * (1.0 - share) / share)} left"
        parts.append(timing)
        return " | ".join(parts)

    def _draw(self, force: bool = False) -> None:
        if self._closed or self._held:
            return
        now = self._now()
        if self.in_place:
            if not force and now - self._last_write < self.redraw_interval:
                return
            text = self.line()[: max(shutil.get_terminal_size((100, 24)).columns - 1, 20)]
            self.stream.write("\r" + text + " " * max(self._drawn - len(text), 0) + "\r")
            self._drawn = len(text)
        else:
            if now - self._last_write < self.plain_interval:
                return
            self.stream.write("progress: " + self.line() + "\n")
            self._wrote_plain = True
        self.stream.flush()
        self._last_write = now

    def _clear(self) -> None:
        if self.in_place and self._drawn:
            self.stream.write("\r" + " " * self._drawn + "\r")
            self.stream.flush()
            self._drawn = 0

    # --- being the active one -------------------------------------------------
    def __enter__(self) -> Progress:
        global _ACTIVE
        _ACTIVE = self
        if self.in_place:  # what is printed or logged meanwhile goes above the line
            self._saved_streams = (sys.stdout, sys.stderr)
            sys.stdout, sys.stderr = _Above(sys.stdout, self), _Above(sys.stderr, self)
        return self

    def __exit__(self, *exc) -> None:
        global _ACTIVE
        if self._saved_streams is not None:
            sys.stdout, sys.stderr = self._saved_streams
            self._saved_streams = None
        self.close(failed=exc[0] is not None)
        _ACTIVE = None

    def close(self, failed: bool = False) -> None:
        """The end: the line is removed from the terminal, and a log that has progress lines gets a last one."""
        if self._closed:
            return
        self._held = False
        self._clear()
        if not self.in_place and self._wrote_plain and not failed:
            self.stream.write(f"progress: done in {clock(self._now() - self._started)}\n")
            self.stream.flush()
        self._closed = True


class _Silent:
    """What current() gives when nothing is active: every report is accepted and dropped."""

    in_place = False

    def begin(self, label: str = "") -> None:
        pass

    def within(self, fraction: float, detail: str | None = None) -> None:
        pass

    def done(self, steps: int = 1) -> None:
        pass

    def refresh(self) -> None:
        pass

    def restart(self, total: int, unit: str, label: str = "") -> None:
        pass


_ACTIVE: Progress | None = None
_SILENT = _Silent()


def current():
    """The run's Progress, or one that does nothing."""
    return _ACTIVE if _ACTIVE is not None else _SILENT
