"""Per-stage wall-clock timing for a render.

Usage: `begin()` at the start of a photo, `finish()` at the end -> one summary line.
Functions are instrumented with `wrap(globals(), {"fn_name": "stage"})` at the bottom of
their module (no behaviour change; a no-op when no timer is active). Stages named
`retouch.x` are children of `retouch` and are printed in brackets so totals are not double
counted. Values accumulate, so a function called twice (e.g. the matte) reports the sum
and the call count.
"""
import functools
import logging
import threading
import time
from contextlib import contextmanager

log = logging.getLogger("timing")
_tl = threading.local()
_last: dict = {}


def begin() -> None:
    _tl.t = {"t0": time.perf_counter(), "s": {}}


def _add(name: str, dt: float) -> None:
    t = getattr(_tl, "t", None)
    if t is None:
        return
    tot, n = t["s"].get(name, (0.0, 0))
    t["s"][name] = (tot + dt, n + 1)


@contextmanager
def stage(name: str):
    t0 = time.perf_counter()
    try:
        yield
    finally:
        _add(name, time.perf_counter() - t0)


def timed(name: str):
    def deco(fn):
        @functools.wraps(fn)
        def inner(*a, **k):
            t0 = time.perf_counter()
            try:
                return fn(*a, **k)
            finally:
                _add(name, time.perf_counter() - t0)
        return inner
    return deco


def wrap(g: dict, mapping: dict) -> None:
    """Instrument module-level functions: wrap(globals(), {"_subject_alpha": "retouch.matte"})."""
    for fn, name in mapping.items():
        g[fn] = timed(name)(g[fn])


def finish(label: str = "") -> dict:
    """Close the timer, log one summary line, return {stage: seconds, 'total': s}."""
    t = getattr(_tl, "t", None)
    _tl.t = None
    if t is None:
        return {}
    s = t["s"]
    total = time.perf_counter() - t["t0"]
    out = {k: round(v[0], 2) for k, v in s.items()}
    out["total"] = round(total, 2)
    top = [(k, v) for k, v in s.items() if "." not in k]
    parts = []
    for k, (v, n) in sorted(top, key=lambda kv: -kv[1][0]):
        kids = [(c, cv) for c, cv in s.items() if c.startswith(k + ".")]
        kid = ""
        if kids:
            kid = " [" + " ".join(f"{c.split('.', 1)[1]} {cv[0]:.1f}s" + (f"x{cv[1]}" if cv[1] > 1 else "")
                                   for c, cv in sorted(kids, key=lambda x: -x[1][0])) + "]"
        parts.append(f"{k} {v:.1f}s{kid}")
    log.info("timing%s: %s | total %.1fs", f" {label}" if label else "", " ".join(parts), total)
    _last.clear()
    _last.update(out)
    return out


def last() -> dict:
    """Timings of the most recently finished render (for the decision log)."""
    return dict(_last)


def snapshot() -> dict:
    """Stage seconds accumulated so far in the active render ({} if none) — for the decision log."""
    t = getattr(_tl, "t", None)
    if t is None:
        return {}
    out = {k: round(v[0], 2) for k, v in t["s"].items()}
    out["elapsed"] = round(time.perf_counter() - t["t0"], 2)
    return out
