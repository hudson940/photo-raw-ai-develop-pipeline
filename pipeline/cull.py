"""Burst / near-duplicate culling suggestions:  python -m pipeline.cull --ids 881-970 [--selected]

Frames shot within --window seconds whose perceptual hashes are within --hamming bits are one
burst; the sharpest frame (variance of the Laplacian, measured on the face when one is found,
else the whole frame) is suggested as the keeper. This only PRINTS suggestions — it never
selects, deselects or deletes anything. (Eyes-open is not judged: the face detector gives
landmarks but not eye state.)
"""
import argparse
import logging
from pathlib import Path

import cv2
import numpy as np

from . import db
from .config import CONFIG
from .redo import _parse_id_spec
from .shoot import capture_times

log = logging.getLogger("cull")


def dhash(gray: np.ndarray, size: int = 8) -> int:
    s = cv2.resize(gray, (size + 1, size), interpolation=cv2.INTER_AREA)
    bits = (s[:, 1:] > s[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def sharpness(gray: np.ndarray, face: tuple | None) -> float:
    if face is not None:
        x, y, w, h = (int(v) for v in face)
        crop = gray[max(0, y):y + h, max(0, x):x + w]
        if crop.size > 400:
            gray = crop
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def bursts(items: list[dict], window: float = 10.0, max_hamming: int = 10) -> list[list[dict]]:
    """items: {id, t, hash}. Consecutive frames close in time AND similar in hash form a burst."""
    items = sorted(items, key=lambda x: (x["t"], x["id"]))
    groups: list[list[dict]] = []
    for it in items:
        if groups and it["t"] - groups[-1][-1]["t"] <= window and hamming(it["hash"], groups[-1][-1]["hash"]) <= max_hamming:
            groups[-1].append(it)
        else:
            groups.append([it])
    return [g for g in groups if len(g) > 1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ids")
    ap.add_argument("--selected", action="store_true")
    ap.add_argument("--window", type=float, default=10.0, help="max seconds between frames of a burst")
    ap.add_argument("--hamming", type=int, default=10, help="max dHash bit difference (of 64)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    conn = db.connect(CONFIG.db_path)
    want = set(_parse_id_spec(args.ids)) if args.ids else None
    rows = [r for r in conn.execute("SELECT id, path, preview_path, selected FROM photos").fetchall()
            if (want is None or r["id"] in want) and (not args.selected or r["selected"])]
    from .preview import make_preview
    from .retouch import _detect_faces
    times = capture_times([Path(r["path"]) for r in rows])
    items = []
    for r in rows:
        pv = Path(r["preview_path"]) if r["preview_path"] else None
        if pv is None or not pv.exists():
            try:
                pv = make_preview(Path(r["path"]))
            except Exception:    # noqa: BLE001
                continue
        bgr = cv2.imread(str(pv))
        if bgr is None:
            continue
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        fs = _detect_faces(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255)
        f = max(fs, key=lambda f: f.w) if fs else None
        items.append({"id": r["id"], "t": times.get(Path(r["path"]), 0.0), "hash": dhash(gray),
                      "sharp": sharpness(gray, (f.x, f.y, f.w, f.h) if f else None), "sel": r["selected"]})
    groups = bursts(items, args.window, args.hamming)
    print(f"{len(items)} photos -> {len(groups)} bursts of near-duplicates (suggestions only)")
    for g in groups:
        best = max(g, key=lambda x: x["sharp"])
        print("  burst: " + "  ".join(f"#{x['id']}({x['sharp']:.0f}{'*' if x is best else ''}{'✓' if x['sel'] else ''})" for x in g)
              + f"   -> keep #{best['id']}")
    print("(* = sharpest, ✓ = currently selected; nothing was changed)")


if __name__ == "__main__":
    main()
