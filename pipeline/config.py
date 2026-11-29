"""Central configuration. Every value can be overridden via environment variable.

A `.env` file in the project root (KEY=VALUE lines) is loaded first — the
standard place for ANTHROPIC_API_KEY so the pipeline works from any shell,
cron job, or systemd unit. Real environment variables take precedence.
"""

import os
from dataclasses import dataclass, field
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _load_dotenv(path: Path = _PROJECT_ROOT / ".env") -> None:
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip("'\""))


_load_dotenv()

RAW_EXTENSIONS = {
    ".cr2", ".cr3", ".nef", ".nrw", ".arw", ".srf", ".sr2",
    ".dng", ".raf", ".orf", ".rw2", ".pef", ".srw", ".3fr",
    ".erf", ".kdc", ".mos", ".mrw", ".x3f", ".iiq",
}
# Camera JPGs run through the same pipeline (preview -> gate -> analysis -> develop ->
# retouch); develop just skips the RAW decode and Kelvin white balance (baked in).
JPEG_EXTENSIONS = {".jpg", ".jpeg"}
SOURCE_EXTENSIONS = RAW_EXTENSIONS | JPEG_EXTENSIONS


def is_jpeg(path) -> bool:
    return Path(path).suffix.lower() in JPEG_EXTENSIONS


def _env_path(name: str, default: Path) -> Path:
    return Path(os.environ.get(name, str(default))).expanduser()


@dataclass
class Config:
    root: Path = field(default_factory=lambda: _env_path("PIPELINE_ROOT", _PROJECT_ROOT / "data"))

    # Work-queue database. Empty -> SQLite file under `root` (pipeline.db, the default,
    # zero-config for single-node local use). Set a PostgreSQL URL to run the shared
    # metadata store in Postgres instead (recommended for the Docker/multi-container
    # deployment so webui + worker talk to one durable DB):
    #   PIPELINE_DATABASE_URL=postgresql://user:pass@host:5432/photoraw
    # DATABASE_URL is accepted as a fallback for the same value.
    database_url: str = (os.environ.get("PIPELINE_DATABASE_URL")
                         or os.environ.get("DATABASE_URL", "")).strip()

    # AI analysis
    model: str = os.environ.get("PIPELINE_MODEL", "deepseek-v4-flash")
    confidence_threshold: float = float(os.environ.get("PIPELINE_CONFIDENCE_THRESHOLD", "0.6"))
    preview_long_edge: int = int(os.environ.get("PIPELINE_PREVIEW_LONG_EDGE", "1536"))
    # persistent per-photo proxy (made at ingest from the free embedded JPEG): quality gate, editor
    # previews, face/matte work read this instead of decoding the RAW
    # developed-image cache (work/devcache): a retouch-only change re-uses the developed TIFF
    # instead of re-decoding the RAW. Only renders at <= this long edge are cached (0 = off);
    # total size is capped, oldest entries evicted first.
    develop_cache_max_edge: int = int(os.environ.get("PIPELINE_DEVELOP_CACHE_MAX_EDGE", "2560"))
    develop_cache_mb: int = int(os.environ.get("PIPELINE_DEVELOP_CACHE_MB", "2048"))
    # long edge of the image sent to the vision model. Measured on qwen3-vl-8b: 1536 -> 1024 px
    # saves ~1.2 s/call with no change in the semantic fields; most of a call is the ~500 JSON tokens
    analysis_edge: int = int(os.environ.get("PIPELINE_ANALYSIS_EDGE", "1024"))
    # deterministic per-photo exposure meter (no AI): lifts/lowers the subject so the face core
    # sits at a sensible linear luminance. The VLM is told to leave subject_exposure at 0, so
    # without this low-key shoots came out too dark. gain < 1 keeps it a gentle correction.
    camera_tone: bool = os.environ.get("PIPELINE_CAMERA_TONE", "1") not in ("0", "false", "no")  # match RAW decode to the camera preview tone
    auto_meter: bool = os.environ.get("PIPELINE_AUTO_METER", "1") not in ("0", "false", "no")
    auto_meter_target: float = float(os.environ.get("PIPELINE_AUTO_METER_TARGET", "0.20"))       # linear
    auto_meter_target_lowkey: float = float(os.environ.get("PIPELINE_AUTO_METER_TARGET_LOWKEY", "0.16"))
    auto_meter_gain: float = float(os.environ.get("PIPELINE_AUTO_METER_GAIN", "0.35"))
    # model cascade: the fast model answers first; a doubtful answer (invalid, low confidence, or
    # is_portrait with no face found) is re-asked of the escalation model. "" = cascade off.
    # The escalation model can be a bigger local model, or a paid API via an Anthropic-compatible
    # endpoint (ESCALATION_BASE_URL + the env var named by ESCALATION_API_KEY_ENV).
    escalation_model: str = os.environ.get("PIPELINE_ESCALATION_MODEL", "")
    escalation_base_url: str = os.environ.get("PIPELINE_ESCALATION_BASE_URL", "")
    escalation_api_key_env: str = os.environ.get("PIPELINE_ESCALATION_API_KEY_ENV", "")
    escalation_min_confidence: float = float(os.environ.get("PIPELINE_ESCALATION_MIN_CONFIDENCE", "0.6"))
    escalation_monthly_cap: int = int(os.environ.get("PIPELINE_ESCALATION_MONTHLY_CAP", "200"))
    # onnxruntime providers for the rembg matte, comma-separated, first available wins, CPU is
    # always the fallback. Measured here (1.7): only CPU is installed in onnxruntime 1.27 (no ROCm /
    # MIGraphX build), so "cpu" is the only working value today; torch+ROCm itself works on the GPU.
    ort_provider: str = os.environ.get("PIPELINE_ORT_PROVIDER", "cpu")
    # refine the (<=1600px) matte against the full-resolution image with a guided filter so its
    # edges (hair, fabric) follow real image edges instead of a bilinear upsample. 0 = off. On by
    # default (6) as the plan asks: +0.3 s at 26 MP, mean matte change 0.0004 on a low-key frame.
    matte_guided_radius: int = int(os.environ.get("PIPELINE_MATTE_GUIDED_RADIUS", "6"))
    matte_guided_eps: float = float(os.environ.get("PIPELINE_MATTE_GUIDED_EPS", "1e-3"))
    proxy_long_edge: int = int(os.environ.get("PIPELINE_PROXY_LONG_EDGE", "2048"))
    # Big enough that a local reasoning model (Qwen3-VL etc.) can "think" and still answer.
    canary_max_tokens: int = int(os.environ.get("PIPELINE_CANARY_MAX_TOKENS", "1024"))
    # How hard the analysis model should reason: off | low | medium | high. Lower = faster.
    # On the Anthropic API this caps the thinking-token budget; on local OpenAI/Anthropic-
    # compatible servers (LM Studio/Qwen) it is sent as `reasoning_effort`. Defaults low so
    # local reasoning models don't burn time on long chains of thought for a structured task.
    reasoning_effort: str = os.environ.get("PIPELINE_REASONING_EFFORT", "low")
    # When True, the analysis preview has its background masked to neutral gray so the model
    # bases automatic exposure / white balance / color on the SUBJECT, not the background.
    analyze_subject_only: bool = os.environ.get("PIPELINE_ANALYZE_SUBJECT_ONLY", "").lower() in ("1", "true", "yes")
    # When True, the analysis preview shows only the SKIN (everything else masked gray) so the
    # model meters exposure on the skin — avoids over-exposing skin in low-key / bright-skin scenes.
    analyze_skin_exposure: bool = os.environ.get("PIPELINE_ANALYZE_SKIN_EXPOSURE", "").lower() in ("1", "true", "yes")

    # Web UI uploads (RAW files dropped into the inbox through the browser)
    max_upload_mb: int = int(os.environ.get("PIPELINE_MAX_UPLOAD_MB", "200"))

    # Watcher / worker behavior
    scan_interval_s: float = float(os.environ.get("PIPELINE_SCAN_INTERVAL", "5"))
    stable_check_delay_s: float = float(os.environ.get("PIPELINE_STABLE_DELAY", "2"))
    max_attempts: int = int(os.environ.get("PIPELINE_MAX_ATTEMPTS", "3"))
    retry_backoff_base_s: float = float(os.environ.get("PIPELINE_RETRY_BACKOFF", "30"))

    # Stage 4 — develop
    develop_output_bps: int = int(os.environ.get("PIPELINE_DEVELOP_BPS", "16"))
    develop_tiff_compression: str = os.environ.get("PIPELINE_TIFF_COMPRESSION", "zlib")
    # Highlights above this level roll off smoothly toward white instead of hard-clipping
    # (protects bright skin from blowing out). 1.0 disables the rolloff.
    highlight_rolloff_knee: float = float(os.environ.get("PIPELINE_HIGHLIGHT_KNEE", "0.75"))

    # Stage 7 — final delivery
    # q97 + 4:4:4 (no chroma subsampling): smooth studio backdrops and skin gradients band or
    # smear at q90/4:2:0. Files are larger (~2-4 MB at 3120x2080).
    output_jpeg_quality: int = int(os.environ.get("PIPELINE_JPEG_QUALITY", "97"))
    output_jpeg_subsampling: str = os.environ.get("PIPELINE_JPEG_SUBSAMPLING", "4:4:4")
    keep_intermediate_tiffs: bool = os.environ.get("PIPELINE_KEEP_TIFFS", "").lower() in ("1", "true", "yes")
    # RapidRaw `.rrdata` sidecar next to the archived RAW. Off by default (only useful if you
    # open the RAWs in RapidRaw); enable with PIPELINE_WRITE_RRDATA=1.
    write_rrdata: bool = os.environ.get("PIPELINE_WRITE_RRDATA", "").lower() in ("1", "true", "yes")

    # Stage 5-6 — retouch. birefnet-general is much more accurate for people/clothing than
    # u2net (which grays out dark gowns etc.); it's slower (~15s/photo on CPU) but only runs
    # when a mask op is used. Override with PIPELINE_REMBG_MODEL=u2net for speed.
    rembg_model: str = os.environ.get("PIPELINE_REMBG_MODEL", "birefnet-general")
    # matte model for the interactive editor's proxy renders (fast ~0.3 s); "" = same as final
    rembg_model_preview: str = os.environ.get("PIPELINE_REMBG_MODEL_PREVIEW", "u2net_human_seg")

    # Skin-tone warmth bias (-1..1): +ve pushes skin more orange, -ve leaves it yellower. Applied
    # by skin_tone_correction on top of the per-type natural hue target. Defaults to 0 (natural,
    # best-practice color for the skin type); raise it only if you want a warmer/orange look.
    skin_orange_warmth: float = float(os.environ.get("PIPELINE_SKIN_WARMTH", "0"))
    # Skin richness/saturation multiplier applied by skin_tone_correction (1.0 = leave chroma as
    # corrected, >1 = deeper/richer skin color so it doesn't look flat/washed out). Default 1.15.
    skin_saturation: float = float(os.environ.get("PIPELINE_SKIN_SATURATION", "1.15"))
    # Skin luminance lift (0..1) — brighten skin, with extra on lips/cheeks, like the Lightroom
    # Color-Mixer Orange/Red luminance sliders portrait editors use. 0 = no brightening.
    skin_luminance: float = float(os.environ.get("PIPELINE_SKIN_LUMINANCE", "0.45"))
    # Lip enhancement (0..1) — restore/deepen natural lip red + a little richness and definition
    # (skin correction can flatten lip colour). 0 = leave lips alone.
    lip_enhance: float = float(os.environ.get("PIPELINE_LIP_ENHANCE", "0.35"))
    # Skin red flush (0..1) — add healthy red to the skin midtones (cheeks), to match the warm red
    # of the camera's colour rendering that a flat RAW develop loses. 0 = no added red.
    skin_red: float = float(os.environ.get("PIPELINE_SKIN_RED", "0.35"))

    # Auto-levels (opt-in per-layer exposure): meter each region's midtone toward a target
    # and correct through the masks the retouch stage already builds. This is the reliable
    # alternative to asking a vision model to eyeball per-region exposure. Targets are 0-1
    # luminance; 0 disables that layer. Background defaults off (low/high-key is intentional).
    auto_levels_skin_target: float = float(os.environ.get("PIPELINE_AUTO_SKIN_TARGET", "0.72"))
    auto_levels_subject_target: float = float(os.environ.get("PIPELINE_AUTO_SUBJECT_TARGET", "0.5"))
    auto_levels_background_target: float = float(os.environ.get("PIPELINE_AUTO_BG_TARGET", "0"))
    # Per-layer correction is clamped to +/- this many stops so metering can never overcook.
    auto_levels_max_ev: float = float(os.environ.get("PIPELINE_AUTO_MAX_EV", "1.25"))

    # Auto background (--background auto): thresholds for deciding smooth/studio/keep. A backdrop
    # is "neutral" below this Lab chroma; wrinkles are detected when backdrop texture std (0-255)
    # exceeds the threshold. Raise the wrinkle threshold if clean backdrops get smoothed.
    auto_bg_neutral_chroma: float = float(os.environ.get("PIPELINE_AUTOBG_CHROMA", "12"))
    auto_bg_wrinkle_thresh: float = float(os.environ.get("PIPELINE_AUTOBG_WRINKLE", "4.0"))
    # When no --background is given, run 'auto' instead of 'keep': studio backdrops are
    # detected and expanded/cleaned (wrinkles, folds, shoe marks, visible studio around
    # the backdrop); real scenes resolve to keep. 0 restores the old always-keep default.
    # camera JPGs are only published as-is (viewable/downloadable) unless this is on; a redo
    # is what develops/retouches them
    jpeg_auto_process: bool = os.environ.get("PIPELINE_JPEG_AUTO_PROCESS", "0") == "1"
    auto_studio_background: bool = os.environ.get("PIPELINE_AUTO_STUDIO_BG", "1").lower() in ("1", "true", "yes")
    # 'expand' backdrop rebuild: how much of the subject's real cast shadow to keep (0-1),
    # and grain matched to the backdrop (0-2).
    expand_shadow_strength: float = float(os.environ.get("PIPELINE_EXPAND_SHADOW", "0.6"))
    expand_grain: float = float(os.environ.get("PIPELINE_EXPAND_GRAIN", "1.0"))
    # 'expand' refines the extension over walls/softboxes/floor with ComfyUI inpainting (the
    # area is pre-filled deterministically; denoise only adds cloth realism). 0 = deterministic.
    # extra margin (fraction of the long edge) the extension eats into the old cloth edge, so no
    # sliver of softbox/tripod/wall glow survives at the cloth border; the subject and props
    # (kept via the matte) are never touched by it.
    expand_pad: float = float(os.environ.get("PIPELINE_EXPAND_PAD", "0.012"))
    expand_generative: bool = os.environ.get("PIPELINE_EXPAND_GENERATIVE", "1").lower() in ("1", "true", "yes")
    # long-edge cap for the region sent to FLUX Fill (mask bbox + context); bigger OOMs a 16 GB GPU
    comfyui_flux_max_edge: int = int(os.environ.get("PIPELINE_FLUX_MAX_EDGE", "2048"))
    expand_comfy_denoise: float = float(os.environ.get("PIPELINE_EXPAND_COMFY_DENOISE", "0.35"))

    # Authentication (operator UI). When KEYCLOAK_URL is set, the UI requires a login
    # (in-app form -> Keycloak direct-grant -> signed session cookie) and enforces roles
    # (super_admin manages users + sees all photos; editor sees only their own). When it
    # is not set, auth falls back to the optional PIPELINE_WEBUI_PASSWORD (single admin)
    # or, if that is also unset, stays open (local dev). Customer share links are separate.
    keycloak_url: str = os.environ.get("KEYCLOAK_URL", "").rstrip("/")
    keycloak_realm: str = os.environ.get("KEYCLOAK_REALM", "photoraw")
    keycloak_client_id: str = os.environ.get("KEYCLOAK_CLIENT_ID", "photoraw-app")
    keycloak_client_secret: str = os.environ.get("KEYCLOAK_CLIENT_SECRET", "")
    # Signs the stateless session cookie. Set a stable value in prod so sessions survive
    # restarts / multiple webui replicas; a random per-process default is used otherwise.
    session_secret: str = os.environ.get("SESSION_SECRET", "")
    session_ttl_s: int = int(os.environ.get("SESSION_TTL", str(12 * 3600)))

    # Object storage. backend "local" keeps everything under `root` (the default).
    # backend "s3" mirrors the durable artifacts (RAW archive, previews, outputs,
    # thumbnails, erase masks, sidecars) to any S3-compatible service — AWS S3, MinIO,
    # Cloudflare R2, Backblaze B2, DigitalOcean Spaces… — configured by URL + API keys.
    # The local tree then acts as a cache: files are uploaded after being produced and
    # re-downloaded on demand when the cache is cold (e.g. a fresh container).
    storage_backend: str = os.environ.get("PIPELINE_STORAGE", "local")
    s3_endpoint: str = os.environ.get("S3_ENDPOINT_URL", "")
    s3_access_key: str = os.environ.get("S3_ACCESS_KEY", "")
    s3_secret_key: str = os.environ.get("S3_SECRET_KEY", "")
    s3_bucket: str = os.environ.get("S3_BUCKET", "photoraw")
    s3_region: str = os.environ.get("S3_REGION", "")
    s3_prefix: str = os.environ.get("S3_PREFIX", "").strip("/")
    # Client-side (end-to-end) encryption of object-storage payloads. When set, every
    # file is encrypted before upload and decrypted after download, so S3 only ever
    # holds ciphertext. A 32-byte key (base64/hex) is used as-is; anything else is
    # treated as a passphrase and stretched with scrypt. Empty = no encryption.
    # WARNING: losing this key makes every remote-only photo unrecoverable.
    storage_encryption_key: str = os.environ.get("STORAGE_ENCRYPTION_KEY", "").strip()

    # Pre-processing quality gate (pipeline.quality). When on, blurry / badly-exposed
    # photos are detected on the preview BEFORE analysis+develop, parked in 'rejected',
    # and defaulted to not-selected (the operator can still force-process them).
    quality_gate: bool = os.environ.get("PIPELINE_QUALITY_GATE", "1").lower() in ("1", "true", "yes")
    quality_blur_min: float = float(os.environ.get("PIPELINE_QUALITY_BLUR_MIN", "60"))
    quality_dark_max: float = float(os.environ.get("PIPELINE_QUALITY_DARK_MAX", "55"))
    quality_bright_min: float = float(os.environ.get("PIPELINE_QUALITY_BRIGHT_MIN", "205"))
    quality_clip_frac: float = float(os.environ.get("PIPELINE_QUALITY_CLIP_FRAC", "0.30"))

    # ComfyUI (used only for generative background replacement)
    comfyui_url: str = os.environ.get("COMFYUI_URL", "http://127.0.0.1:8188").rstrip("/")
    comfyui_timeout: int = int(os.environ.get("COMFYUI_TIMEOUT", "600"))
    comfyui_checkpoint: str = os.environ.get("COMFYUI_CHECKPOINT", "v1-5-pruned-emaonly.safetensors")
    # inpaint engine: "auto" uses FLUX.1 Fill (GGUF) when ComfyUI has it, else SD1.5 checkpoint
    comfyui_engine: str = os.environ.get("COMFYUI_ENGINE", "auto").lower()
    comfyui_flux_unet: str = os.environ.get("COMFYUI_FLUX_UNET", "flux1-fill-dev-Q8_0.gguf")
    comfyui_flux_t5: str = os.environ.get("COMFYUI_FLUX_T5", "t5xxl_fp16.safetensors")
    skip_retouch: bool = os.environ.get("PIPELINE_SKIP_RETOUCH", "").lower() in ("1", "true", "yes")

    @property
    def inbox(self) -> Path:
        return _env_path("PIPELINE_INBOX", self.root / "inbox")

    @property
    def previews(self) -> Path:
        return self.root / "previews"

    @property
    def output(self) -> Path:
        return self.root / "output"

    @property
    def work(self) -> Path:
        """Scratch space for intermediate 16-bit TIFFs (develop + retouch)."""
        return self.root / "work"

    @property
    def archive(self) -> Path:
        return self.root / "archive"

    @property
    def review(self) -> Path:
        return self.root / "review"

    @property
    def db_path(self) -> Path:
        return self.root / "pipeline.db"

    def ensure_dirs(self) -> None:
        for d in (self.inbox, self.previews, self.output, self.work, self.archive, self.review):
            d.mkdir(parents=True, exist_ok=True)


CONFIG = Config()
