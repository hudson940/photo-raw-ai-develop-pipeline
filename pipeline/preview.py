"""Stage 2: RAW -> downscaled preview JPEG for the AI.

Fast path extracts the embedded JPEG with exiftool; first fallback decodes the
RAW with rawpy (pure pip, no root needed); last resort is darktable-cli.
Output is capped at CONFIG.preview_long_edge.
"""

import logging
import shutil
import subprocess
import tempfile
from pathlib import Path

from PIL import Image, ImageOps

from .config import CONFIG, is_jpeg
from .storage import STORAGE

log = logging.getLogger("preview")

# largest-first: full-size embedded JPEG, then the smaller preview variants
EXIFTOOL_PREVIEW_TAGS = ["JpgFromRaw", "PreviewImage", "OtherImage", "ThumbnailImage"]


class PreviewError(Exception):
    pass


def find_tool(name: str) -> str | None:
    """Resolve a tool on PATH, falling back to ~/.local/bin (user-local installs)."""
    found = shutil.which(name)
    if found:
        return found
    local = Path.home() / ".local" / "bin" / name
    return str(local) if local.exists() else None


def _extract_with_exiftool(raw_path: Path, dest: Path) -> bool:
    exiftool = find_tool("exiftool")
    if exiftool is None:
        return False
    for tag in EXIFTOOL_PREVIEW_TAGS:
        result = subprocess.run(
            [exiftool, "-b", f"-{tag}", str(raw_path)],
            capture_output=True, timeout=60,
        )
        if result.returncode == 0 and len(result.stdout) > 10_000:  # tiny thumbnails are useless
            dest.write_bytes(result.stdout)
            return True
    return False


def _render_with_rawpy(raw_path: Path, dest: Path) -> bool:
    try:
        import rawpy
    except ImportError:
        return False
    try:
        with rawpy.imread(str(raw_path)) as raw:
            rgb = raw.postprocess(use_camera_wb=True, half_size=True, output_bps=8)
        Image.fromarray(rgb).save(dest, "JPEG", quality=92)
        return True
    except Exception as exc:
        log.warning("rawpy could not decode %s: %s", raw_path.name, exc)
        return False


def _render_with_darktable(raw_path: Path, dest: Path) -> bool:
    darktable = find_tool("darktable-cli")
    if darktable is None:
        return False
    result = subprocess.run(
        [
            darktable, str(raw_path), str(dest),
            "--width", str(CONFIG.preview_long_edge),
            "--height", str(CONFIG.preview_long_edge),
            "--core", "--library", ":memory:",
        ],
        capture_output=True, timeout=300,
    )
    if result.returncode != 0:
        log.warning("darktable-cli failed for %s: %s", raw_path.name, result.stderr.decode(errors="replace")[-500:])
    return result.returncode == 0 and dest.exists()


_FLIP_OPS = {3: Image.ROTATE_180, 5: Image.ROTATE_90, 6: Image.ROTATE_270}   # LibRaw flip codes


def _orient_like_raw(img_path: Path, raw_path: Path) -> None:
    """The embedded JPEG of a CR3 has no EXIF orientation (it lives in the RAW container), so
    portrait-held frames came out sideways/upside-down and the AI "corrected" them. Apply the
    same flip rawpy applies when developing, so the preview matches the developed orientation."""
    try:
        with Image.open(img_path) as im:
            if im.getexif().get(0x0112, 1) not in (0, 1):
                return                     # a real EXIF orientation is applied by _downscale
        import rawpy
        with rawpy.imread(str(raw_path)) as raw:
            op = _FLIP_OPS.get(int(raw.sizes.flip))
        if op is None:
            return
        with Image.open(img_path) as im:
            rotated = im.transpose(op)
        rotated.save(img_path, "JPEG", quality=92)
    except Exception as exc:
        log.warning("could not orient preview of %s: %s", raw_path.name, exc)


def _downscale(src: Path, dest: Path) -> None:
    with Image.open(src) as img:
        img = ImageOps.exif_transpose(img)
        img.thumbnail((CONFIG.preview_long_edge, CONFIG.preview_long_edge), Image.LANCZOS)
        img.convert("RGB").save(dest, "JPEG", quality=85)


def proxy_path(raw_path: Path) -> Path:
    return CONFIG.previews / f"{raw_path.stem}.proxy.jpg"


def _write_proxy(src: Path, raw_path: Path) -> None:
    """~2048 px sRGB proxy from an already extracted (and oriented) full-size JPEG."""
    try:
        dest = proxy_path(raw_path)
        with Image.open(src) as img:
            img = ImageOps.exif_transpose(img)
            img.thumbnail((CONFIG.proxy_long_edge, CONFIG.proxy_long_edge), Image.LANCZOS)
            tmp = dest.with_suffix(".tmp.jpg")
            img.convert("RGB").save(tmp, "JPEG", quality=90)
            tmp.replace(dest)
        STORAGE.put(dest)
    except Exception as exc:     # a missing proxy only costs speed, never a render
        log.warning("could not write proxy for %s: %s", raw_path.name, exc)


def ensure_proxy(raw_path: Path) -> Path | None:
    """The photo's persistent proxy, building it (and the preview) when absent."""
    dest = proxy_path(raw_path)
    if dest.exists():
        return dest
    try:
        make_preview(raw_path)
    except Exception as exc:     # noqa: BLE001
        log.warning("no proxy for %s: %s", raw_path.name, exc)
    return dest if dest.exists() else None


def make_preview(raw_path: Path) -> Path:
    """Produce previews/<stem>.jpg for the given RAW (or camera JPG) file."""
    dest = CONFIG.previews / f"{raw_path.stem}.jpg"
    if is_jpeg(raw_path):                    # camera JPG: it *is* the rendering
        try:
            _downscale(raw_path, dest)
        except Exception as exc:
            raise PreviewError(f"Could not read JPG {raw_path}: {exc}") from exc
        _write_proxy(raw_path, raw_path)
        STORAGE.put(dest)
        return dest
    with tempfile.TemporaryDirectory(dir=CONFIG.previews) as tmp_dir:
        # a path that does NOT exist yet — darktable-cli refuses to overwrite
        # an existing file and silently exports to <name>_01.jpg instead
        tmp_path = Path(tmp_dir) / "full.jpg"
        for produce in (_extract_with_exiftool, _render_with_rawpy, _render_with_darktable):
            if produce is _render_with_rawpy:
                log.info("No embedded preview in %s, decoding the RAW directly", raw_path.name)
            if produce(raw_path, tmp_path):
                if produce is _extract_with_exiftool:
                    _orient_like_raw(tmp_path, raw_path)
                _downscale(tmp_path, dest)
                _write_proxy(tmp_path, raw_path)
                STORAGE.put(dest)
                return dest
    raise PreviewError(f"Could not produce a preview for {raw_path}")


from . import timing as _timing  # noqa: E402
_timing.wrap(globals(), {"make_preview": "preview"})


def match_camera_tone(img, raw_path: Path):
    """Give a plain rawpy render the camera's own tone (the look other RAW editors show).

    rawpy applies only a gamma, so shadow-heavy studio frames come out far darker than
    the camera's embedded JPEG / Adobe-style rendering (which is also what the AI judges).
    Histogram-match each channel to the embedded preview and apply that curve at full
    size. Works on uint8 or float [0,1] buffers; histograms are geometry-independent, so
    orientation/size of the preview don't matter. Returns img unchanged if no usable preview."""
    import io
    import numpy as np
    exiftool = find_tool("exiftool")
    if exiftool is None:
        return img
    try:
        data = b""
        for tag in EXIFTOOL_PREVIEW_TAGS[:2]:
            out = subprocess.run([exiftool, "-b", f"-{tag}", str(raw_path)],
                                 capture_output=True, timeout=60).stdout
            if len(out) > 50_000:
                data = out
                break
        if not data:
            return img
        ref = np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))
        is_u8 = img.dtype == np.uint8
        f = img.astype(np.float32) / 255.0 if is_u8 else img
        small = np.clip(f[::4, ::4] * 255.0 + 0.5, 0, 255).astype(np.uint8)
        grid = np.arange(256, dtype=np.float32) / 255.0
        out = np.empty_like(f)
        for c in range(3):
            s = np.bincount(small[..., c].ravel(), minlength=256).cumsum() / small[..., c].size
            r = np.bincount(ref[..., c].ravel(), minlength=256).cumsum() / ref[..., c].size
            lut = np.maximum.accumulate(np.interp(s, r, np.arange(256)) / 255.0).astype(np.float32)
            out[..., c] = np.interp(f[..., c], grid, lut)
        return np.clip(out * 255.0 + 0.5, 0, 255).astype(np.uint8) if is_u8 else out
    except Exception as exc:
        log.warning("camera tone match failed for %s: %s", raw_path.name, exc)
        return img
