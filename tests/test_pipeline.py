"""Offline tests on synthetic data (no models, no network). Run: python -m unittest discover -s tests -v"""
import argparse
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path

import cv2
import numpy as np

from pipeline import retouch as R
from pipeline import shoot, timing
from pipeline.config import CONFIG
from pipeline.overrides import add_override_args, apply_overrides, overrides_from_args


def _face(cx, cy, w):
    return R.Face(cx - w / 2, cy - w / 2, w, w, (cx + w * .2, cy - w * .1), (cx - w * .2, cy - w * .1),
                  (cx + w * .15, cy + w * .25), (cx - w * .15, cy + w * .25))


def _studio(face_val: float, size=400, back=0.01):
    """Black backdrop with a skin-coloured 'face' ellipse; returns img, face-ellipse mask, face."""
    img = np.full((size, size, 3), back, np.float32)
    m = np.zeros((size, size), np.float32)
    cv2.ellipse(m, (size // 2, size // 2), (60, 80), 0, 0, 360, 1.0, -1)
    img[m > 0] = np.array([face_val, face_val * 0.72, face_val * 0.6], np.float32)
    return img, m, _face(size // 2, size // 2, 120)


class SkinHalo(unittest.TestCase):          # 3.4 regression: no grey halo on a black backdrop
    def test_lift_does_not_leak_onto_black(self):
        img, m, _ = _studio(0.45)
        # a feathered skin mask, as the real one: reaches over the black pixels around the face
        mask = cv2.GaussianBlur(cv2.dilate(m, np.ones((41, 41), np.uint8)), (0, 0), 12)
        out = R._brighten_skin(img, mask, 0.8)
        ring = (cv2.dilate(m, np.ones((41, 41), np.uint8)) > 0) & (m == 0)
        self.assertLess(float((out - img)[ring].mean()), 0.01, "black backdrop must stay black")
        self.assertGreater(float((out - img)[m > 0.9].mean()), 0.0, "the face itself still gets lifted")


class AutoMeter(unittest.TestCase):         # 2.6
    def setUp(self):
        self.alpha = np.zeros((400, 400), np.float32)
        cv2.ellipse(self.alpha, (200, 200), (70, 120), 0, 0, 360, 1.0, -1)

    def test_dark_face_lifted_bright_face_lowered(self):
        dark, _, f = _studio(0.12)
        bright, _, _ = _studio(0.95)
        self.assertGreater(R._auto_meter(dark, [f], self.alpha), 0.3)
        self.assertLess(R._auto_meter(bright, [f], self.alpha), -0.1)

    def test_clamped_and_disabled(self):
        black, _, f = _studio(0.02)
        self.assertLessEqual(R._auto_meter(black, [f], self.alpha), 1.0)
        CONFIG.__dict__["auto_meter"] = False
        try:
            self.assertEqual(R._auto_meter(black, [f], self.alpha), 0.0)
        finally:
            CONFIG.__dict__["auto_meter"] = True

    def test_no_face_no_correction(self):
        img, _, _ = _studio(0.1)
        self.assertEqual(R._auto_meter(img, [], self.alpha), 0.0)


class GenderOverride(unittest.TestCase):    # 3.2
    def test_cli_and_apply(self):
        ap = argparse.ArgumentParser()
        add_override_args(ap)
        ov = overrides_from_args(ap.parse_args(["--gender", "female"]))
        a = {"develop": {}, "retouch": {"gender": "male"}}
        apply_overrides(a, ov)
        self.assertEqual(a["retouch"]["gender"], "female")

    def test_web_normalizer_accepts_gender_and_auto_meter(self):
        from pipeline.webui import normalize_overrides
        r = normalize_overrides({"retouch": {"gender": "female", "auto_meter": False}})["retouch"]
        self.assertEqual((r["gender"], r["auto_meter"]), ("female", False))
        self.assertNotIn("gender", (normalize_overrides({"retouch": {"gender": "robot"}}) or {}).get("retouch", {}))


class FaceDetectionDark(unittest.TestCase):  # 3.3: the gamma-lifted pass is wired in
    def test_detect_faces_has_lifted_pass_and_survives_blank_frames(self):
        src = Path(R.__file__).read_text()
        self.assertIn("lifted", src)
        black = np.zeros((300, 300, 3), np.float32)
        self.assertEqual(R._detect_faces(black), [])      # no crash, no false positive on nothing


class MatteCache(unittest.TestCase):        # 1.2
    def test_second_call_hits_cache_and_model_change_misses(self):
        calls = []

        class _Out:                                   # what rembg.remove returns (RGBA PIL image)
            def __init__(self, im):
                self.im = im

            def split(self):
                return self.im.split()

        def fake_remove(pil, session=None):
            calls.append(session)
            from PIL import Image
            a = Image.new("L", pil.size, 255)
            return _Out(Image.merge("RGBA", (a, a, a, a)))

        fake = types.SimpleNamespace(new_session=lambda name, **kw: name, remove=fake_remove)
        old_root = CONFIG.root
        sys.modules["rembg"] = fake
        with tempfile.TemporaryDirectory() as d:
            CONFIG.__dict__["root"] = Path(d)
            R._rembg_sessions.clear()
            try:
                img = np.random.RandomState(0).rand(120, 90, 3).astype(np.float32)
                R._subject_alpha(img)
                R._subject_alpha(img)
                self.assertEqual(len(calls), 1, "second identical call must come from the cache")
                R._subject_alpha(img * 0.5)
                self.assertEqual(len(calls), 2, "different pixels -> new matte")
                CONFIG.__dict__["rembg_model"], prev = "other-model", CONFIG.rembg_model
                R._subject_alpha(img)
                self.assertEqual(len(calls), 3, "different model -> new matte")
                CONFIG.__dict__["rembg_model"] = prev
            finally:
                CONFIG.__dict__["root"] = old_root
                sys.modules.pop("rembg", None)
                R._rembg_sessions.clear()


class Shoot(unittest.TestCase):             # 2.3
    @staticmethod
    def _sig(i):
        v = np.zeros(128, np.float32)
        v[i] = 1.0
        return v

    def test_groups_split_on_gap_and_colour_and_inherit_keeps_exposure(self):
        items = [{"id": 1, "t": 0, "sig": self._sig(0)}, {"id": 2, "t": 60, "sig": self._sig(0)},
                 {"id": 3, "t": 120, "sig": self._sig(100)},        # outfit change
                 {"id": 4, "t": 5000, "sig": self._sig(100)}]       # long gap
        g = shoot.group_photos(items, gap_s=900, thr=0.4)
        self.assertEqual([[x["id"] for x in grp] for grp in g], [[1, 2], [3], [4]])
        rep = {"develop": {"exposure_ev": 0.9}, "confidence": 0.9,
               "retouch": {"gender": "female", "skin_type": "olive", "subject_exposure": 0.8,
                           "clothing": {"color": "white"}}}
        member = {"develop": {"exposure_ev": -0.2}, "confidence": 0.5,
                  "retouch": {"gender": "male", "subject_exposure": 0.1, "clothing": {"color": "red"}}}
        out = shoot.inherit(rep, member)
        self.assertEqual((out["retouch"]["gender"], out["retouch"]["clothing"]["color"]), ("female", "white"))
        self.assertEqual((out["develop"]["exposure_ev"], out["retouch"]["subject_exposure"]), (-0.2, 0.1))
        fresh = shoot.inherit(rep, None)                            # no analysis yet: exposure zeroed
        self.assertEqual((fresh["develop"]["exposure_ev"], fresh["retouch"]["subject_exposure"]), (0.0, 0.0))


class Timing(unittest.TestCase):            # 0.1
    def test_stages_accumulate_and_summarise(self):
        timing.begin()
        with timing.stage("retouch"):
            with timing.stage("retouch.matte"):
                pass
        t = timing.finish("x")
        self.assertIn("retouch", t)
        self.assertIn("retouch.matte", t)
        self.assertIn("total", t)
        self.assertEqual(timing.finish(), {})                       # no active timer -> no-op


class AnalysisRetry(unittest.TestCase):     # parser fix
    def test_retries_once_then_succeeds(self):
        from pipeline import analysis as A
        good = A._json_schema_hint()      # the schema example is itself a valid analysis
        A.PhotoAnalysis.model_validate_json(good)
        replies = iter(["```json {oops", good])
        calls = []

        def create(**kw):
            calls.append(1)
            txt = next(replies)
            return types.SimpleNamespace(stop_reason="end_turn", content=[types.SimpleNamespace(type="text", text=txt)])

        client = types.SimpleNamespace(base_url="http://localhost:1234", messages=types.SimpleNamespace(create=create))
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "a.jpg"
            from PIL import Image
            Image.new("RGB", (64, 64), (90, 90, 90)).save(p)
            res = A.analyze_preview(p, client)
        self.assertEqual(len(calls), 2)
        self.assertIsNotNone(res)


class Cascade(unittest.TestCase):           # 2.5
    def test_low_confidence_escalates_once_and_logs(self):
        from PIL import Image
        from pipeline import analysis as A
        good = json.loads(A._json_schema_hint())
        calls = []

        def fake_with(path, client, model):
            calls.append(model)
            d = json.loads(json.dumps(good))
            d["confidence"] = 0.3 if model == "fast" else 0.9
            return A.PhotoAnalysis.model_validate(d)

        orig, old = A._analyze_with, (CONFIG.model, CONFIG.escalation_model, CONFIG.root)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "a.jpg"
            Image.new("RGB", (64, 64), (90, 90, 90)).save(p)
            A._analyze_with = fake_with
            CONFIG.__dict__.update(model="fast", escalation_model="big", root=Path(d))
            try:
                res = A.analyze_preview(p, object())
                self.assertEqual(calls, ["fast", "big"])
                self.assertAlmostEqual(res.confidence, 0.9)
                self.assertEqual(A._escalations_this_month(), 1)
                calls.clear()
                CONFIG.__dict__["escalation_model"] = ""            # cascade off: fast answer stands
                self.assertAlmostEqual(A.analyze_preview(p, object()).confidence, 0.3)
                self.assertEqual(calls, ["fast"])
            finally:
                A._analyze_with = orig
                CONFIG.__dict__.update(model=old[0], escalation_model=old[1], root=old[2])


class PostRenderQA(unittest.TestCase):      # 2.9
    def _scene(self, halo: float):
        img, face, f = _studio(0.5, back=0.01)
        alpha = cv2.GaussianBlur(face, (0, 0), 2)
        ring = cv2.dilate(face, np.ones((25, 25), np.uint8)) - face
        img[ring > 0] = 0.01 + halo
        return img, alpha, face, f

    def test_halo_flagged_clean_not(self):
        for halo, expect in ((0.0, False), (0.12, True)):
            img, alpha, face, f = self._scene(halo)
            q = R._qa_metrics(img, alpha, face, [f], True)
            self.assertEqual("halo around subject" in q["flags"], expect, q)

    def test_clipped_skin_and_missing_face(self):
        img, alpha, face, f = self._scene(0.0)
        img[face > 0] = 1.0
        self.assertIn("skin clipped", R._qa_metrics(img, alpha, face, [f], True)["flags"])
        self.assertIn("no face found", R._qa_metrics(img, alpha, np.zeros_like(face), [], True)["flags"])


class OrtProvider(unittest.TestCase):       # 1.7
    def test_unavailable_provider_falls_back_to_cpu(self):
        old = CONFIG.ort_provider
        try:
            CONFIG.__dict__["ort_provider"] = "rocm,cuda"
            self.assertEqual(R._ort_providers()[-1], "CPUExecutionProvider")
            CONFIG.__dict__["ort_provider"] = "cpu"
            self.assertEqual(R._ort_providers(), ["CPUExecutionProvider"])
        finally:
            CONFIG.__dict__["ort_provider"] = old


class Cull(unittest.TestCase):              # 2.10
    def test_bursts_by_time_and_hash(self):
        from pipeline import cull
        a, b = 0, (1 << 64) - 1                                   # identical vs completely different hashes
        items = [{"id": 1, "t": 0, "hash": a}, {"id": 2, "t": 3, "hash": a},
                 {"id": 3, "t": 4, "hash": b}, {"id": 4, "t": 100, "hash": a}]
        self.assertEqual([[x["id"] for x in g] for g in cull.bursts(items, 10, 10)], [[1, 2]])
        self.assertEqual(cull.hamming(a, b), 64)


class ProxyGenerative(unittest.TestCase):   # 2.8
    def test_proxy_erase_degrades_to_content_aware_when_comfy_is_down(self):
        img = np.random.RandomState(1).rand(120, 120, 3).astype(np.float32)
        mask = np.zeros((120, 120), np.float32)
        mask[40:60, 40:60] = 1
        R._PROXY = True
        old = CONFIG.comfyui_url
        CONFIG.__dict__["comfyui_url"] = "http://127.0.0.1:9"      # nothing listens here
        try:
            out = R._erase_regions(img, mask, "generative", "")
        finally:
            R._PROXY = False
            CONFIG.__dict__["comfyui_url"] = old
        self.assertEqual(out.shape, img.shape)
        self.assertFalse(np.allclose(out[45:55, 45:55], img[45:55, 45:55]), "hole must be filled")

    def test_final_render_still_raises_without_comfy(self):
        mask = np.zeros((64, 64), np.float32)
        mask[10:20, 10:20] = 1
        old = CONFIG.comfyui_url
        CONFIG.__dict__["comfyui_url"] = "http://127.0.0.1:9"
        try:
            with self.assertRaises(R.RetouchError):
                R._erase_regions(np.zeros((64, 64, 3), np.float32), mask, "generative", "")
        finally:
            CONFIG.__dict__["comfyui_url"] = old


class HeadFallback(unittest.TestCase):      # 3.3
    def test_head_estimated_from_silhouette(self):
        a = np.zeros((600, 400), np.float32)
        cv2.circle(a, (200, 90), 40, 1.0, -1)                      # head
        cv2.rectangle(a, (150, 130), (250, 520), 1.0, -1)          # torso/legs
        f = R._head_from_matte(a)
        self.assertIsNotNone(f)
        self.assertTrue(f.synthetic)
        self.assertLess(abs((f.x + f.w / 2) - 200), 25)
        self.assertLess(f.y, 130)

    def test_no_guess_for_tiny_or_wide_top(self):
        tiny = np.zeros((600, 400), np.float32)
        cv2.circle(tiny, (200, 300), 15, 1.0, -1)
        self.assertIsNone(R._head_from_matte(tiny))
        wide = np.zeros((600, 400), np.float32)
        cv2.rectangle(wide, (20, 100), (380, 500), 1.0, -1)        # arms-out blob, top as wide as the body
        self.assertIsNone(R._head_from_matte(wide))


class PrepareCache(unittest.TestCase):      # 1.5
    def test_heavy_stage_runs_once_for_identical_inputs(self):
        import tifffile
        calls = []
        orig_faces, orig_alpha = R._detect_faces, R._subject_alpha
        R._detect_faces = lambda img: calls.append("faces") or []
        R._subject_alpha = lambda img: calls.append("matte") or np.ones(img.shape[:2], np.float32)
        R._PREP_CACHE.clear()
        try:
            with tempfile.TemporaryDirectory() as d:
                t = Path(d) / "a.tiff"
                tifffile.imwrite(str(t), (np.random.RandomState(0).rand(64, 48, 3) * 65535).astype(np.uint16))
                args = ({"is_portrait": True}, {}, False, True, False, True)
                a = R._prepare(t, *args)
                n1 = len(calls)
                b = R._prepare(t, *args)
                self.assertEqual(len(calls), n1, "second identical prepare must not redo faces/matte")
                b.img[:] = 0                                            # callers may mutate their copy
                self.assertGreater(float(R._prepare(t, *args).img.max()), 0.0)
                R._prepare(t, {"is_portrait": True, "gender": "female"}, {}, False, True, False, True)
                self.assertGreater(len(calls), n1, "a changed gender must re-prepare")
        finally:
            R._detect_faces, R._subject_alpha = orig_faces, orig_alpha
            R._PREP_CACHE.clear()


if __name__ == "__main__":
    unittest.main()
