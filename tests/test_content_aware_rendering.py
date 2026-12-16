import unittest
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from shorts.content_profile import normalize_profile, resolve_layout
from gameclip import compose_layout_filter
from shorts.planning import validate_rendered_clip
from shorts.picker import apply_category_signal_weights

ROOT = Path(__file__).resolve().parents[1]
HAS_FFMPEG = shutil.which("ffmpeg") and shutil.which("ffprobe")


class ContentProfileTests(unittest.TestCase):
    def test_gaming_acceptance_uses_split_only_when_webcam_is_detected(self):
        predicted = normalize_profile({
            "category": "gaming", "layout": "gameplay_split", "confidence": 0.91,
            "reason": "Game HUD and webcam overlay are visible.",
            "evidence": ["persistent game HUD", "webcam overlay near left edge"],
        })
        self.assertFalse(predicted["needs_manual_choice"])
        self.assertEqual(resolve_layout(predicted["category"], predicted["layout"], True), "gameplay_split")
        self.assertEqual(resolve_layout("gaming", predicted["layout"], False), "full_frame")

    def test_non_gaming_acceptance_never_gets_gaming_split(self):
        predicted = normalize_profile({
            "category": "standup", "layout": "portrait_focus", "confidence": 0.88,
            "reason": "One performer on a stage.", "evidence": ["stage", "single performer"],
        })
        layout = resolve_layout(predicted["category"], predicted["layout"])
        self.assertEqual(layout, "portrait_focus")
        self.assertNotEqual(layout, "gameplay_split")

    def test_uncertain_or_invalid_model_output_requires_manual_choice(self):
        self.assertTrue(normalize_profile({"category": "not-a-category", "confidence": 0.99})["needs_manual_choice"])
        self.assertTrue(normalize_profile({"category": "reaction", "confidence": "bad"})["needs_manual_choice"])

    def test_resolver_handles_no_facecam_and_unknown_category_safely(self):
        self.assertEqual(resolve_layout("gaming", None, False), "full_frame")
        self.assertEqual(resolve_layout("nonsense", "gameplay_split", None), "full_frame")

    def test_category_ranking_uses_transcript_for_standup_but_keeps_gaming_baseline(self):
        standup = [
            {"rank": 1, "total_score": 0.8, "signal_scores": {"transcript": 0.1, "visual": 0.95}},
            {"rank": 2, "total_score": 0.7, "signal_scores": {"transcript": 0.9, "visual": 0.1}},
        ]
        adjusted = apply_category_signal_weights(standup, "standup")
        self.assertEqual(adjusted[0]["rank"], 1)
        self.assertEqual(adjusted[0]["signal_scores"]["transcript"], 0.9)
        self.assertEqual(adjusted[0]["category_score_note"], "Category-aware signal mix for standup")
        game = [{"rank": 1, "total_score": 0.8, "signal_scores": {"visual": 0.1}}]
        self.assertIs(apply_category_signal_weights(game, "gaming"), game)
        self.assertNotIn("category_score", game[0])


class LayoutFilterTests(unittest.TestCase):
    def test_full_frame_layout_preserves_source_over_vertical_background(self):
        graph = compose_layout_filter("full_frame", game=(0, 0, 1920, 1080), cam=None)
        self.assertIn("boxblur", graph)
        self.assertIn("scale=1080:1920", graph)
        self.assertNotIn("vstack", graph)

    def test_gameplay_split_layout_stacks_game_and_facecam(self):
        graph = compose_layout_filter(
            "gameplay_split", game=(0, 0, 1920, 1080), cam=(1500, 750, 400, 300),
        )
        self.assertIn("vstack=inputs=2", graph)
        self.assertIn("[g]", graph)
        self.assertIn("[c]", graph)

    def test_non_gaming_layout_rejects_missing_or_invalid_geometry_fallback(self):
        with self.assertRaises(ValueError):
            compose_layout_filter("gameplay_split", game=(0, 0, 1920, 1080), cam=None)
        with self.assertRaises(ValueError):
            compose_layout_filter("unknown", game=(0, 0, 1920, 1080), cam=None)

    def test_video_without_source_audio_can_pass_media_quality_check(self):
        result = subprocess.CompletedProcess(
            args=[], returncode=0,
            stdout=json.dumps({"streams": [{"codec_type": "video", "width": 1080, "height": 1920}],
                               "format": {"duration": "20.0"}}), stderr="",
        )
        from unittest.mock import patch
        with patch("shorts.planning.subprocess.run", return_value=result):
            self.assertTrue(validate_rendered_clip(Path("silent.mp4"), 20.0, require_audio=False)["passed"])
            self.assertFalse(validate_rendered_clip(Path("silent.mp4"), 20.0)["passed"])


@unittest.skipUnless(HAS_FFMPEG, "FFmpeg is required for rendered acceptance checks")
class RenderAcceptanceTests(unittest.TestCase):
    def _source(self, folder: Path, performer_color: str) -> Path:
        source = folder / "synthetic.mp4"
        subprocess.run([
            "ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i",
            "color=c=blue:s=640x360:d=2:r=24", "-f", "lavfi", "-i",
            "sine=frequency=440:duration=2", "-vf",
            f"drawbox=x=240:y=60:w=160:h=240:color={performer_color}:t=fill,"
            "drawbox=x=0:y=0:w=160:h=120:color=yellow:t=fill",
            "-t", "2", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
            str(source),
        ], check=True, capture_output=True)
        return source

    def _render(self, folder: Path, source: Path, layout: str, cam: str | None,
                hook: tuple[float, float] | None = None) -> Path:
        words = folder / "words.json"
        words.write_text("[]", encoding="utf-8")
        output = folder / f"{layout}.mp4"
        command = [
            sys.executable, str(ROOT / "gameclip.py"), "-i", str(source), "-o", str(output),
            "--layout", layout, "--game", "0:0:640:360", "--start", "0", "--dur", "1.5",
            "--words", str(words), "--color-mode", "fixed", "--color", "#FFFFFF",
        ]
        if cam:
            command.extend(["--cam", cam])
        if hook:
            command.extend(["--hook-start", str(hook[0]), "--hook-end", str(hook[1])])
        result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=120)
        self.assertEqual(result.returncode, 0, result.stderr[-2000:])
        qa = validate_rendered_clip(output, 1.5)
        self.assertTrue(qa["passed"], qa["issues"])
        return output

    def test_gaming_acceptance_renders_game_above_detected_camera(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            source = self._source(folder, "red")
            output = self._render(folder, source, "gameplay_split", "0:0:160:120")
            import cv2
            cap = cv2.VideoCapture(str(output))
            try:
                cap.set(cv2.CAP_PROP_POS_MSEC, 500)
                ok, frame = cap.read()
            finally:
                cap.release()
            self.assertTrue(ok)
            top = frame[1000, 540].astype(float)
            bottom = frame[1550, 540].astype(float)
            self.assertGreater(top[0], top[1] + 30)  # blue gameplay panel
            self.assertGreater(bottom[1], bottom[0] + 50)  # yellow camera panel

    def test_standup_acceptance_renders_portrait_without_gaming_split(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            source = self._source(folder, "red")
            output = self._render(folder, source, "portrait_focus", None)
            import cv2
            cap = cv2.VideoCapture(str(output))
            try:
                cap.set(cv2.CAP_PROP_POS_MSEC, 500)
                ok, frame = cap.read()
            finally:
                cap.release()
            self.assertTrue(ok)
            center = frame[960, 540].astype(float)
            self.assertGreater(center[2], center[1] + 50)  # red performer remains centered
            self.assertEqual(frame.shape[:2], (1920, 1080))

    def test_hook_first_full_frame_render_has_no_unconnected_camera_split(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            source = self._source(folder, "red")
            output = self._render(folder, source, "full_frame", None, hook=(0.5, 1.0))
            self.assertTrue(output.is_file())

    def test_hook_first_gameplay_render_consumes_both_split_streams(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            source = self._source(folder, "red")
            output = self._render(
                folder, source, "gameplay_split", "0:0:160:120", hook=(0.5, 1.0),
            )
            self.assertTrue(output.is_file())


if __name__ == "__main__":
    unittest.main()
