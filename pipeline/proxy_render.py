"""Fast "proxy" render for the interactive editor.

Same develop + retouch code as a final render, but at ~1600 px, with the matte / developed
image caches doing the heavy lifting, no generative fill, and nothing published: the JPEG goes
to previews/<id>.edit.jpg. Target: a slider change shows a new image in about 2 s.
"""
import json
import logging
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from . import db, timing
from .config import CONFIG
from .develop import develop
from .overrides import apply_overrides, background_overridden, force_keep_background
from .redo import _DEFAULT_ANALYSIS, _DEFAULT_RETOUCH, _find_raw
from .retouch import retouch

log = logging.getLogger("proxy")
PROXY_EDGE = 1600
_LOCK = threading.Lock()     # retouch() keeps per-render module state: one proxy render at a time


def edit_path(photo_id: int) -> Path:
    return CONFIG.previews / f"{photo_id}.edit.jpg"


def render_proxy(photo_id: int, overrides: dict | None = None, edge: int = PROXY_EDGE) -> tuple[Path, dict]:
    """Render photo `photo_id` with `overrides` at `edge` px. Returns (jpeg path, timings)."""
    with _LOCK:
        return _render(photo_id, overrides, edge)


def _render(photo_id, overrides, edge):
    timing.begin()
    conn = db.connect(CONFIG.db_path)
    try:
        row = conn.execute("SELECT * FROM photos WHERE id = ?", (photo_id,)).fetchone()
    finally:
        conn.close()
    if row is None:
        raise RuntimeError(f"#{photo_id} not found")
    analysis = json.loads(row["analysis_json"]) if row["analysis_json"] else json.loads(json.dumps(_DEFAULT_ANALYSIS))
    analysis["retouch"] = {**_DEFAULT_RETOUCH, **analysis.get("retouch", {})}
    apply_overrides(analysis, overrides)
    if not background_overridden(overrides):
        force_keep_background(analysis)
    bg = analysis["retouch"].get("background") or {}
    if bg.get("action") == "replace":            # generative: final render only
        bg["action"] = "keep"
    analysis["develop"]["render_edge"] = edge
    raw = _find_raw(row)
    if raw is None:
        raise RuntimeError(f"RAW for {row['filename']} not found")
    aj = json.dumps(analysis)
    work = CONFIG.work / "proxy"
    work.mkdir(parents=True, exist_ok=True)
    tiff = develop(raw, aj, work)
    out = retouch(tiff, aj, None, proxy=True, cache_tag=f"p{photo_id}")
    dest = edit_path(photo_id)
    with timing.stage("encode"):
        from .output import _to_jpeg
        tmp = dest.with_suffix(".tmp.jpg")
        _to_jpeg(out, tmp, 88)
        tmp.replace(dest)
    for f in {tiff, out}:               # the devcache keeps its own hardlink to the developed image
        Path(f).unlink(missing_ok=True)
    t = timing.finish(f"proxy #{photo_id}")
    return dest, t
