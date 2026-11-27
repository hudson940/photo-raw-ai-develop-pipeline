# Speed & model-usage notes (branch perf/fast-renders)

All numbers measured on the workstation (RX 7800 XT, 12 cores, LM Studio local models). Same photos before/after.

## Render / editor
| Item | Before | After |
|---|---|---|
| Redo of a CR3 at 2048 px (#909) | 17.5 s (matte 16.2 s) | **1.2 s** (matte cache hit) |
| Editor change -> new image | full queued render | **~0.5 s warm** (+400 ms debounce); cold first matte 0.7 s with u2net (15.9 s birefnet) |
| `--reanalyze` batch of 4 | 83 s | **54 s** (analysis of N+1 overlaps render of N) |
| Develop (decode) at 2048 px | 0.3 s | 0.0 s on a repeat (devcache) |

* `timing:` log line + `decision_log.jsonl` "timing" per render (0.1).
* Matte cached by (model + hash of its 1600 px input) in `data/masks/` (1.2); proxy renders use `PIPELINE_REMBG_MODEL_PREVIEW` (u2net_human_seg), finals keep `PIPELINE_REMBG_MODEL` (1.6). Masks agree IoU 0.92 on a low-key frame, larger differences on the edge band.
* Proxy: `previews/<stem>.proxy.jpg` 2048 px at ingest (1.1); `POST /api/photos/<id>/proxy` (1.4); `data/previews/<id>.edit.jpg`, never published.
* 1.5 prepare/apply split: `_prepare` (load, erase, faces, matte, gender, skin masks) is cached in process for small renders, `_retouch` applies the per-change ops. Output pixel-identical to before; repeat proxy render 0.68 s -> 0.51 s (the heavy parts were already mostly cached on disk, so the gain is modest).
* GPU (1.7): onnxruntime 1.27 here has only CPU(+Azure) providers - no ROCm/MIGraphX build; torch 2.10+rocm6.3 does see the 7800 XT; OpenCV has no OpenCL. Matte stays on CPU; `PIPELINE_ORT_PROVIDER` is configurable and falls back to CPU.
* 1.3 guided-filter matte upsample: `PIPELINE_MATTE_GUIDED_RADIUS` (default 6, 0 = off). +0.3 s at 26 MP; on a low-key frame the matte changes by only 0.0004 on average, so no visible difference there; it matters more on hair/fabric edges against lighter backdrops.

## Models (eval: `python -m pipeline.eval_models`)
* A call is ~500 output tokens (~85 tok/s): image size only moves ~1 s, reasoning effort and prompt order made no difference on the instruct model. Default analysis image is now 1024 px (`PIPELINE_ANALYSIS_EDGE`): p50 8.4 s -> 6.9 s.
* qwen3-vl-8b-instruct: 20/20 valid JSON, p50 ~7 s, is_portrait 20/20, gender 10/10 on the shoot. Always returns exposure 0.0 (so numbers are metered, not asked).
* gemma-4-e4b: 20/20 valid, p50 12 s, skin_type disagrees with old labels (labels are pseudo-labels from earlier models).
* qwen3.6-vl-reap-26b-a3b: 20-33 s; 3/12 malformed replies before the retry fix, 12/12 after. qwen3.6-27b-mtp: >17 min on one frame (unusable on 17 GB).
* Semantics from the VLM, numbers from code: exposure is metered deterministically (`_auto_meter`, 2.6); gender/skin_type voted shoot-wide (2.3).

## Shoot level (2.3) and QA (2.9)
* 55 photos -> 9 groups -> 9 analyses (~1 min) instead of 55. `python -m pipeline.shoot --selected --ids 881-970 [--analyze [--apply]]`.
* QA flags (skin clipped / too dark-bright, halo, no face) -> "needs review" badge; shoot: 915 flagged (skin clipped 4.6 %).
* Face detection on upright previews: 55/55 found, no false positives (the earlier misses were the sideways previews).

## Paid API (3.6)
Measured failure rate of the local default on the 55-photo shoot: 0 invalid replies (8B), 0 low-confidence (<0.6) and 0 "portrait but no face" among the 9 group representatives, so the cascade (`PIPELINE_ESCALATION_MODEL`, off by default) would have made **0 calls** on this shoot. The local models were not the bottleneck once the input was upright and exposure became deterministic. Reasonable use of a paid model: low-confidence escalations and hero photos only, with `PIPELINE_ESCALATION_MONTHLY_CAP` and `data/escalations.jsonl` per-call logging. Per-shoot cost at the 9-representative scale would be on the order of cents; not measured here (no paid key used).

## Generative preview (2.8), verified live
ComfyUI on this workstation (SD1.5 + FLUX.1 Fill Q8), sandboxed #909 erase of the left softbox: **proxy (SD1.5) 12.8 s** first time, **FLUX final 105.6 s** for the generative step; an identical request is served from `data/cache/inpaint/` in ~0.1 s. With ComfyUI down the proxy falls back to the content-aware fill. FLUX needs the LM Studio model unloaded (`lms unload --all`); the 8B (9.7 GB) plus SD1.5 fits in 17 GB.

## No-face fallback (3.3)
When the VLM says portrait but no face is detected, the head is estimated from the matte (top slice of the subject bbox); tiny blobs and wide tops are refused, gender is never classified on it, and QA flags "face estimated from silhouette". On this shoot every frame has a detected face, so this is a safety net (checked with the detector forced off on 909/915/891).

## Exposure meter check on all 55 shoot photos (2.6)
Sandboxed proxy renders, QA `skin_p50` (median skin luminance of the finished frame; 0.40 = mid-tone target):

| Mode | skin_p50 median | p10 - p90 | mean \|p50 - 0.40\| | skin clipped |
|---|---|---|---|---|
| no lift | 0.32 | 0.19 - 0.42 | 0.101 | 0/55 |
| **auto-meter** | 0.38 | 0.31 - 0.45 | **0.045** | 5/55 |
| my earlier manual lifts | 0.37 | 0.23 - 0.57 | 0.119 | 8/55 |

The meter is much tighter than the hand-tuned preview-based lifts it replaces (the earlier correlation of ~0.1 was against *those* lifts, which turn out to be the noisier reference). Caveat: the metric measures the same quantity the meter targets, so it shows consistency, not taste. 6 frames end up slightly farther from 0.40 than with no lift (894, 897, 911, 913, 917, 954: bright faces being lowered or clamped); none is flagged "too dark". 5 frames are flagged for clipped skin (highlights) and deserve a look in the gallery.

## Not done / needs the owner
* Paid-model comparison (3.6): see the next section. The cascade, the monthly cap and the per-call log are ready (`PIPELINE_ESCALATION_*`); the local default would have escalated 0 of the 9 shoot representatives.
* Deploying this branch is the owner's decision.

## Paid-model test (3.6): deepseek-chat vs local qwen3-vl-8b, 6 shoot frames (885, 891, 909, 913, 915, 926)
Run with the owner's DeepSeek key via `eval_models --base-url https://api.deepseek.com/anthropic --api-key-env ...` (1024 px previews; the key was read from the environment, never printed). A known-content image canary (blue field, yellow square top-left, red circle) was described correctly first, so the endpoint does pass images now (an earlier note said it dropped them).

| | deepseek-chat | qwen3-vl-8b (local) |
|---|---|---|
| valid JSON | 6/6 | 6/6 |
| latency | **2.8 s** p50 | 6.9-10 s |
| is_portrait / gender | 6/6 / 6/6 | 6/6 / 6/6 |
| skin_type | "medium" on all 6 | olive x5, tan x1 |
| exposure numbers | non-flat (+0.1..+0.3 EV, subject up to +0.5) | always 0.0 |
| confidence | 0.75-0.85 | 0.90-0.95 |

Reading: no semantic gain over the local 8B (same gender/portrait answers), but 2-3x faster. Its exposure numbers are not trustworthy: for #913, where the deterministic meter measures a *bright* face (lowered by 0.42 EV), it asks for +0.5 subject exposure - the wrong direction. That supports keeping numbers metered by code. A paid model is a reasonable speed option or a low-confidence escalation target (`PIPELINE_ESCALATION_MODEL` + `PIPELINE_ESCALATION_BASE_URL`), not needed for accuracy on this shoot. Sample is small (6 frames, one shoot); per-call cost was not measured.
