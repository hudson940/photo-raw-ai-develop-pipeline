"""Compare vision models on a fixed photo set:  python -m pipeline.eval_models

For each model (LM Studio / any Anthropic-compatible endpoint) on ~20 photos it records the
JSON validity rate, latency, agreement with labels on the semantic fields (is_portrait, gender,
skin_type), and how far the model's exposure numbers are from a deterministic skin meter.
Labels: hand labels for the 40th-birthday shoot (ids 881-970, selected=1: one woman, low-key
studio) and pseudo-labels from data/decision_log.jsonl (earlier analyses) for the rest.

  env -u ANTHROPIC_BASE_URL python -m pipeline.eval_models --models qwen3-vl-8b-instruct,google/gemma-4-e4b
  python -m pipeline.eval_models --n 10 --ids 904,909 --models ...     # explicit ids

Paid / remote model (3.6): name the endpoint and the *environment variable that holds the key*
(the key itself is never printed or logged; this tool only reads the variable you name):
  MY_KEY=... python -m pipeline.eval_models --models <paid-model-id> \
      --base-url https://api.anthropic.com --api-key-env MY_KEY --n 20
Models listed before `--base-url`-less runs use the default local endpoint; to compare local and
paid in one table, run both and compare the printed summaries / the JSON files.
"""
import argparse
import json
import logging
import time
from pathlib import Path

import cv2
import numpy as np

from .config import CONFIG
from . import db

SHOOT_RANGE = (881, 970)
SHOOT_LABEL = {"is_portrait": True, "gender": "female"}


def _skin_meter_ev(preview: Path) -> float | None:
    """Deterministic exposure need: EV to bring the median skin luminance to ~0.5 (linear)."""
    img = cv2.imread(str(preview))
    if img is None:
        return None
    ycc = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
    y, cr, cb = ycc[..., 0], ycc[..., 1], ycc[..., 2]
    m = (cr >= 133) & (cr <= 176) & (cb >= 77) & (cb <= 127) & (y > 40)
    if m.mean() < 0.004:
        return None
    lin = (float(np.median(y[m])) / 255.0) ** 2.2
    return float(np.clip(np.log2(0.5 / max(lin, 1e-3)), -2.5, 2.5))


def _log_labels() -> dict[int, dict]:
    out: dict[int, dict] = {}
    p = CONFIG.root / "decision_log.jsonl"
    if not p.exists():
        return out
    for line in p.read_text().splitlines():
        try:
            d = json.loads(line)
            rp = (d.get("analysis") or {}).get("retouch") or {}
        except ValueError:
            continue
        if "is_portrait" in rp:
            out[int(d["photo_id"])] = {"is_portrait": bool(rp["is_portrait"]),
                                       "skin_type": rp.get("skin_type")}
    return out


def pick_photos(conn, n: int, ids: list[int] | None) -> list[tuple[int, Path, dict]]:
    labels = _log_labels()
    rows = {r["id"]: r for r in conn.execute(
        "SELECT id, path, preview_path, selected FROM photos")}
    chosen: list[int]
    if ids:
        chosen = [i for i in ids if i in rows]
    else:
        shoot = sorted(i for i, r in rows.items()
                       if SHOOT_RANGE[0] <= i <= SHOOT_RANGE[1] and r["selected"])
        other = sorted(i for i in rows if i in labels and i not in shoot and rows[i]["preview_path"])
        k = n // 2
        pick = lambda xs, m: [xs[int(j * len(xs) / m)] for j in range(m)] if xs else []   # evenly spaced
        chosen = pick(shoot, min(k, len(shoot))) + pick(other, min(n - k, len(other)))
    res = []
    for i in chosen:
        pv = Path(rows[i]["preview_path"]) if rows[i]["preview_path"] else None
        if pv is not None and not pv.exists():
            pv = CONFIG.previews / pv.name
        if pv is None or not pv.exists():      # e.g. selected shoot frames: build/reuse the upright preview
            from .preview import make_preview
            try:
                pv = make_preview(Path(rows[i]["path"]))
            except Exception:    # noqa: BLE001
                continue
        lab = dict(SHOOT_LABEL) if SHOOT_RANGE[0] <= i <= SHOOT_RANGE[1] else dict(labels.get(i, {}))
        res.append((i, pv, lab))
    return res


def run_model(model: str, photos, client=None) -> dict:
    from . import analysis
    CONFIG.__dict__["model"] = model
    rows = []
    for i, pv, lab in photos:
        t = time.time()
        r = {"id": i, "label": lab, "meter_ev": _skin_meter_ev(pv)}
        try:
            a = analysis.analyze_preview(pv, client)
            r.update(ok=True, s=round(time.time() - t, 1), is_portrait=a.retouch.is_portrait,
                     gender=a.retouch.gender, skin_type=a.retouch.skin_type,
                     exposure_ev=a.develop.exposure_ev, subject_exposure=a.retouch.subject_exposure,
                     confidence=a.confidence)
        except Exception as exc:   # noqa: BLE001 - a failed call is data
            r.update(ok=False, s=round(time.time() - t, 1), err=str(exc)[:160])
        rows.append(r)
        print(f"  {model} #{i}: " + (f"{r['s']}s ok" if r["ok"] else f"FAIL {r['err'][:80]}"), flush=True)
    return {"model": model, "rows": rows}


def summarize(res: dict) -> dict:
    rows = res["rows"]
    ok = [r for r in rows if r["ok"]]

    def agree(field):
        c = [(r[field] == r["label"][field]) for r in ok if field in r["label"] and r["label"][field] not in (None, "auto")]
        return f"{sum(c)}/{len(c)}" if c else "-"

    dist = [abs(r["exposure_ev"] + r["subject_exposure"] - r["meter_ev"]) for r in ok if r["meter_ev"] is not None]
    lat = sorted(r["s"] for r in ok)
    return {
        "model": res["model"], "valid": f"{len(ok)}/{len(rows)}",
        "p50_s": lat[len(lat) // 2] if lat else None, "max_s": lat[-1] if lat else None,
        "is_portrait": agree("is_portrait"), "gender": agree("gender"), "skin_type": agree("skin_type"),
        "exp_vs_meter_ev": round(float(np.mean(dist)), 2) if dist else None,
        "flat_exposure": f"{sum(1 for r in ok if abs(r['exposure_ev']) + abs(r['subject_exposure']) < 0.01)}/{len(ok)}",
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default=CONFIG.model, help="comma-separated model ids")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--ids", help="comma-separated photo ids instead of the default sample")
    ap.add_argument("--base-url", help="Anthropic-compatible endpoint for these models (default: the configured one)")
    ap.add_argument("--api-key-env", help="name of the environment variable holding the API key for --base-url")
    ap.add_argument("--out", help="write full per-photo results here (JSON)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)
    conn = db.connect(CONFIG.db_path)
    photos = pick_photos(conn, args.n, [int(x) for x in args.ids.split(",")] if args.ids else None)
    print(f"{len(photos)} photos; models: {args.models}")
    client = None
    if args.base_url:
        import os
        import anthropic
        key = os.environ.get(args.api_key_env or "", "")
        if not key:
            raise SystemExit(f"--base-url needs --api-key-env naming a set environment variable (got {args.api_key_env!r})")
        client = anthropic.Anthropic(base_url=args.base_url, api_key=key)
        CONFIG.__dict__["escalation_model"] = ""         # evaluate the named model alone, no cascade
    results = [run_model(m.strip(), photos, client) for m in args.models.split(",") if m.strip()]
    sums = [summarize(r) for r in results]
    cols = ["model", "valid", "p50_s", "max_s", "is_portrait", "gender", "skin_type", "exp_vs_meter_ev", "flat_exposure"]
    print("\n| " + " | ".join(cols) + " |\n|" + "---|" * len(cols))
    for s in sums:
        print("| " + " | ".join(str(s[c]) for c in cols) + " |")
    out = Path(args.out or CONFIG.root / "eval" / f"models_{time.strftime('%Y%m%d_%H%M%S')}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": sums, "results": results}, indent=1, default=str))
    print(f"\nfull results: {out}")


if __name__ == "__main__":
    main()
