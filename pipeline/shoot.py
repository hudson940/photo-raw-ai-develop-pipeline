"""Shoot-level analysis: one VLM call per outfit/set-up instead of one per photo.

A shoot has one subject, one studio and a few outfits. Photos are grouped by capture time
(EXIF) plus a cheap visual signature (colour histogram of the preview). One representative per
group goes to the vision model; its *semantic* fields (is_portrait, gender, skin_type, clothing
colour, intensity, background) are inherited by the rest. Numbers that depend on the individual
frame (exposure, subject_exposure) are never inherited — those stay deterministic per photo.

  python -m pipeline.shoot --selected --ids 881-970            # show the groups (no model call)
  python -m pipeline.shoot --selected --ids 881-970 --analyze  # + analyse each representative
  python -m pipeline.shoot ... --analyze --apply               # + write inherited analysis to the DB
"""
import argparse
import copy
import json
import logging
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np

from . import db
from .config import CONFIG
from .redo import _parse_id_spec

log = logging.getLogger("shoot")

# retouch fields a whole outfit/set-up shares; everything else stays per photo
INHERIT_RETOUCH = ("is_portrait", "gender", "skin_type", "intensity", "background",
                   "skin_smoothing", "remove_blemishes", "hair_texture", "hair_shimmer", "hair_defrizz")
INHERIT_CLOTHING = ("color",)


def capture_times(paths: list[Path]) -> dict[Path, float]:
    """EXIF DateTimeOriginal (epoch s) for every file, in one exiftool call; mtime fallback."""
    out = {p: p.stat().st_mtime for p in paths if p.exists()}
    if not out:
        return out
    try:
        res = subprocess.run(["exiftool", "-json", "-d", "%s", "-DateTimeOriginal", *map(str, out)],
                             capture_output=True, text=True, timeout=120)
        for rec in json.loads(res.stdout or "[]"):
            v = rec.get("DateTimeOriginal")
            if v:
                out[Path(rec["SourceFile"])] = float(v)
    except Exception as exc:     # noqa: BLE001 - mtime is a fine fallback
        log.warning("exiftool capture times failed (%s); using file mtime", exc)
    return out


def signature(preview: Path) -> np.ndarray | None:
    """Normalised 8x4x4 HSV histogram of a small copy — outfit/set colour, not content."""
    img = cv2.imread(str(preview))
    if img is None:
        return None
    img = cv2.resize(img, (160, int(160 * img.shape[0] / img.shape[1])), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0, 1, 2], None, [8, 4, 4], [0, 180, 0, 256, 0, 256]).flatten()
    return (h / max(h.sum(), 1)).astype(np.float32)


def _dist(a: np.ndarray, b: np.ndarray) -> float:
    return float(cv2.compareHist(a, b, cv2.HISTCMP_BHATTACHARYYA))


def group_photos(items: list[dict], gap_s: float = 900.0, thr: float = 0.40) -> list[list[dict]]:
    """items: {id, t, sig}. A new group starts at a time gap > gap_s or when the signature moves
    more than `thr` (Bhattacharyya) away from the running group mean."""
    items = sorted(items, key=lambda x: (x["t"], x["id"]))
    groups: list[list[dict]] = []
    mean = None
    for it in items:
        if groups and it["t"] - groups[-1][-1]["t"] <= gap_s and (
                it["sig"] is None or mean is None or _dist(it["sig"], mean) <= thr):
            groups[-1].append(it)
            sigs = [x["sig"] for x in groups[-1] if x["sig"] is not None]
            mean = np.mean(sigs, axis=0).astype(np.float32) if sigs else None
        else:
            groups.append([it])
            mean = it["sig"]
    return groups


def representative(group: list[dict]) -> dict:
    """The member closest to the group's mean signature."""
    sigs = [g["sig"] for g in group if g["sig"] is not None]
    if not sigs:
        return group[len(group) // 2]
    mean = np.mean(sigs, axis=0).astype(np.float32)
    return min((g for g in group if g["sig"] is not None), key=lambda g: _dist(g["sig"], mean))


def inherit(rep_analysis: dict, member_analysis: dict | None) -> dict:
    """Member analysis with the shared semantic fields taken from the representative. A member
    without an analysis gets the representative's, with the per-photo exposure zeroed."""
    out = copy.deepcopy(member_analysis) if member_analysis else copy.deepcopy(rep_analysis)
    rr, mr = rep_analysis.get("retouch", {}), out.setdefault("retouch", {})
    if member_analysis is None:
        out["develop"]["exposure_ev"] = 0.0
        mr["subject_exposure"] = 0.0
        mr["background_exposure"] = 0.0
    for k in INHERIT_RETOUCH:
        if k in rr:
            mr[k] = copy.deepcopy(rr[k])
    cl = mr.setdefault("clothing", {})
    for k in INHERIT_CLOTHING:
        if k in (rr.get("clothing") or {}):
            cl[k] = rr["clothing"][k]
    out["confidence"] = rep_analysis.get("confidence", out.get("confidence"))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ids", help="photo ids, e.g. 881-970 or 881,885")
    ap.add_argument("--selected", action="store_true", help="only photos marked selected")
    ap.add_argument("--gap", type=float, default=900, help="seconds between photos that split a group")
    ap.add_argument("--thr", type=float, default=0.40, help="colour-signature distance that splits a group")
    ap.add_argument("--analyze", action="store_true", help="run the vision model on each representative")
    ap.add_argument("--per-group", action="store_true",
                    help="keep gender/skin_type per group (default: one shoot-wide majority vote, one subject)")
    ap.add_argument("--apply", action="store_true", help="write the inherited analysis to the DB (needs --analyze)")
    ap.add_argument("--force", action="store_true", help="also overwrite members that already have an AI analysis")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)-8s %(message)s", datefmt="%H:%M:%S")

    conn = db.connect(CONFIG.db_path)
    rows = conn.execute("SELECT id, path, preview_path, analysis_json, analysis_source, selected FROM photos").fetchall()
    want = set(_parse_id_spec(args.ids)) if args.ids else None
    rows = [r for r in rows if (want is None or r["id"] in want) and (not args.selected or r["selected"])]
    if not rows:
        raise SystemExit("no photos match")
    from .preview import make_preview
    times = capture_times([Path(r["path"]) for r in rows])
    items, byid = [], {}
    for r in rows:
        pv = Path(r["preview_path"]) if r["preview_path"] else None
        if pv is None or not pv.exists():
            pv = make_preview(Path(r["path"]))
        items.append({"id": r["id"], "t": times.get(Path(r["path"]), 0.0), "sig": signature(pv), "pv": pv})
        byid[r["id"]] = r
    groups = group_photos(items, args.gap, args.thr)
    print(f"{len(items)} photos -> {len(groups)} groups")
    plan = []
    for n, g in enumerate(groups, 1):
        rep = representative(g)
        span = (g[-1]["t"] - g[0]["t"]) / 60
        print(f"  group {n}: {len(g):>2} photos  {time.strftime('%H:%M', time.localtime(g[0]['t']))}"
              f" (+{span:.0f} min)  rep #{rep['id']}  ids {[x['id'] for x in g]}")
        plan.append((g, rep))
    if not args.analyze:
        return

    import anthropic
    from .analysis import analyze_preview
    client = anthropic.Anthropic()
    results = []
    for n, (g, rep) in enumerate(plan, 1):
        t = time.time()
        results.append(json.loads(analyze_preview(rep["pv"], client).model_dump_json()))
        print(f"  group {n} rep #{rep['id']}: {time.time() - t:.0f}s", end="")
        rp = results[-1]["retouch"]
        print(f" gender={rp.get('gender')} skin={rp.get('skin_type')} cloth={(rp.get('clothing') or {}).get('color')}"
              f" portrait={rp.get('is_portrait')} conf={results[-1]['confidence']}", flush=True)
    if not args.per_group and len(results) > 1:      # one subject: vote, weighted by group size
        for field in ("gender", "skin_type"):
            tally: dict = {}
            for (g, _), res in zip(plan, results):
                v = res["retouch"].get(field)
                if v and v not in ("unknown", "auto"):
                    tally[v] = tally.get(v, 0) + len(g)
            if tally:
                win = max(tally, key=tally.get)
                print(f"  shoot-wide {field}: {win}  {tally}")
                for res in results:
                    res["retouch"][field] = win
    done = 0
    for (g, rep), res in zip(plan, results):
        if not args.apply:
            continue
        with conn:
            for it in g:
                r = byid[it["id"]]
                if r["analysis_source"] == "override":
                    continue
                if r["analysis_json"] and r["analysis_source"] == "ai" and not args.force and it["id"] != rep["id"]:
                    continue
                member = json.loads(r["analysis_json"]) if r["analysis_json"] else None
                merged = res if it["id"] == rep["id"] else inherit(res, member)
                conn.execute("UPDATE photos SET analysis_json = ?, confidence = ?, analysis_source = ?, updated_at = ?"
                             " WHERE id = ?", (json.dumps(merged), merged.get("confidence"),
                                               "ai" if it["id"] == rep["id"] else "shoot", time.time(), it["id"]))
                done += 1
    if args.apply:
        print(f"updated {done} photos (no renders queued; use redo to render)")


if __name__ == "__main__":
    main()
