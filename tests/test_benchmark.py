"""Exercise the clock benchmark without downloading model weights."""

import unittest
from importlib.util import find_spec
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from tracking.clock import SIZES, get_pose, get_truth
from tracking.visualization.clock import ClockRenderer

DEPENDENCIES = ("onnxruntime", "torchvision", "torch")
if not all(find_spec(name) for name in DEPENDENCIES):
    raise unittest.SkipTest("Install requirements-benchmark.txt")

from tracking.benchmark import (
    Settings, get_clock_box, get_flow_metrics, get_hybrid_box, get_motion_box,
)
from tracking.data_io.benchmark import Evaluator


class BenchmarkTester(unittest.TestCase):
    """Test detector geometry, valid flow support and pair handling."""

    def test_motion_box_uses_current_clock_position(self) -> None:
        """Check both movement axes, including a stationary pan-only pair."""
        for size in SIZES.values():
            for index in (4, 16, 21):
                before = get_pose(index - 1, size)
                after = get_pose(index, size)
                field, _, _ = get_truth(before, after, size)
                expected = None if index == 21 else after.box
                self.assertEqual(get_motion_box(field, 2), expected)

    def test_hybrid_sources(self) -> None:
        """Combine estimates without substituting truth for missing boxes."""
        appearance = (48, 110, 84, 86)
        motion = (50, 112, 88, 88)
        combined, _ = get_hybrid_box(appearance, motion)
        self.assertEqual(combined, (49, 111, 86, 87))
        self.assertEqual(get_hybrid_box(None, motion)[0], motion)
        self.assertEqual(get_hybrid_box(appearance, None)[0], appearance)
        self.assertIsNone(get_hybrid_box(None, None)[0])

    def test_box_round_trip(self) -> None:
        """Recover known boxes from the stride-16 head in both orientations."""
        for size in SIZES.values():
            x, y, width, height = get_pose(4, size).box
            cx, cy = (x + width / 2) / 8, (y + height / 2) / 8
            cell = 6400 + int(cy) * 40 + int(cx)
            row = np.array([cx % 1, cy % 1, np.log(width / 8),
                            np.log(height / 8)], dtype=np.float32)
            actual = get_clock_box(row, cell, size)
            for edge, expected in zip(actual, (x, y, width, height)):
                self.assertLessEqual(abs(edge - expected), 1)

    def test_physical_motion_and_occlusion(self) -> None:
        """Score a translated clock and pan only at corresponding pixels."""
        size = SIZES["landscape"]
        before, after = get_pose(3, size), get_pose(4, size)
        field, valid, clock = get_truth(before, after, size)
        self.assertTrue(np.all(field[clock] == [5, 0]))
        self.assertTrue(np.all(field[~clock] == [1, 0]))
        self.assertFalse(valid[:, -1].any())
        self.assertFalse(valid[before.y + 44, before.x + 88])
        field[~valid] = 100
        metrics = get_flow_metrics(field, before, after, size)
        self.assertEqual(metrics["epe_px"], 0)
        self.assertEqual(metrics["clock_epe_px"], 0)

    def test_pair_decisions(self) -> None:
        """Do not infer across cuts or draw rejected fields as zero flow."""
        settings = Settings("unused", 1, 12, 0.5, 6, 30, 0.35)
        evaluator = Evaluator(settings, Mock(), Mock())
        size = SIZES["portrait"]
        renderer = ClockRenderer(size)
        wall = renderer.get_image(get_pose(11, size))
        cut = renderer.get_image(get_pose(12, size))
        zero = np.zeros((*size[::-1], 2), np.float32)
        with patch("tracking.data_io.benchmark.get_flow",
                   return_value=zero) as predict:
            self.assertEqual(evaluator.get_pair(None, wall, 0)[1]["status"],
                             "first frame")
            self.assertEqual(evaluator.get_pair(wall, cut, 12)[1]["status"],
                             "cut")
            predict.assert_not_called()
            _, good = evaluator.get_pair(cut, cut, 13)
            self.assertEqual(good["status"], "accepted")
            white = Image.new("RGB", size, "white")
            view, bad = evaluator.get_pair(cut, white, 18)
            self.assertIn("rejected", bad["status"])
            self.assertIsNone(bad["motion_xywh"])
            self.assertIn("epe_px", bad)
            self.assertEqual(view.getpixel((100, 100)), (255, 255, 255))
