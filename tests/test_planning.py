import json
import subprocess
import unittest
from pathlib import Path
from unittest.mock import patch

from shorts.planning import (
    fallback_camera_rect,
    validate_recommended_end,
    validate_rendered_clip,
)


class PlannedCutTests(unittest.TestCase):
    def setUp(self):
        self.options = [{"word": "open.", "end": 23.5}]

    def test_accepts_only_a_listed_word_end_in_duration_range(self):
        accepted = validate_recommended_end(
            23.5, self.options, minimum=15, maximum=30, clip_start=5,
            min_duration=15, max_duration=59,
        )
        self.assertEqual(accepted, 23.5)
        self.assertIsNone(validate_recommended_end(
            23.6, self.options, minimum=15, maximum=30, clip_start=5,
            min_duration=15, max_duration=59,
        ))

    def test_rejects_out_of_range_or_boolean_end(self):
        for proposed in (True, 60.0, 10.0):
            with self.subTest(proposed=proposed):
                self.assertIsNone(validate_recommended_end(
                    proposed, [{"word": "end", "end": float(proposed)}],
                    minimum=10, maximum=60, clip_start=0,
                    min_duration=15, max_duration=59,
                ))


class RenderQualityGateTests(unittest.TestCase):
    @patch("shorts.planning.subprocess.run")
    def test_requires_vertical_video_audio_and_plan_duration(self, run):
        run.return_value = subprocess.CompletedProcess(
            args=[], returncode=0,
            stdout=json.dumps({"streams": [
                {"codec_type": "video", "width": 1080, "height": 1920},
                {"codec_type": "audio"},
            ], "format": {"duration": "20.0"}}), stderr="",
        )
        good = validate_rendered_clip(Path("short.mp4"), 20.0)
        self.assertTrue(good["passed"])

        run.return_value = subprocess.CompletedProcess(
            args=[], returncode=0,
            stdout=json.dumps({"streams": [
                {"codec_type": "video", "width": 1920, "height": 1080},
            ], "format": {"duration": "35.0"}}), stderr="",
        )
        bad = validate_rendered_clip(Path("short.mp4"), 20.0)
        self.assertFalse(bad["passed"])
        self.assertGreaterEqual(len(bad["issues"]), 3)


class CameraFallbackTests(unittest.TestCase):
    def test_no_facecam_fallback_is_centered_and_inside_source(self):
        x, y, width, height = map(int, fallback_camera_rect(1920, 1080).split(":"))
        self.assertEqual((y, height), (0, 1080))
        self.assertLessEqual(abs((x + width // 2) - 960), 1)
        self.assertLessEqual(x + width, 1920)
        self.assertAlmostEqual(width / height, 1080 / 768, places=2)

    def test_invalid_source_dimensions_are_rejected(self):
        with self.assertRaises(ValueError):
            fallback_camera_rect(0, 1080)


if __name__ == "__main__":
    unittest.main()
