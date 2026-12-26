"""Check camera compensation, causality and scoring on synthetic scenes."""

import unittest
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

DEPENDENCIES = ("cv2", "onnxruntime", "torchvision", "torch")
if not all(find_spec(name) for name in DEPENDENCIES):
    raise unittest.SkipTest("Install requirements-benchmark.txt")

import cv2

from tracking.data_io.aerial import AerialDetector, get_combined
from tracking.motion import (
    AerialSettings, get_camera_motion, get_mover, is_cut,
)
from tracking.scoring import get_scores


PAN = 2
SETTINGS = AerialSettings(
    threads=1, person_score=0.25, working_short_side=256,
    reference_fps=30, flow_reduction=1, frame_gap=2,
    min_inlier_fraction=0.6, inlier_px=2, min_change=15, min_contrast=25,
    min_box_px=8, max_box_px=130, box_margin_px=0, cut_difference=15,
    flow_scale_px=10, moving_px=3,
)


def get_scene(index: int, speed: int, level: int = 60) -> Image.Image:
    """Pan over textured ground with one warm static and one moving blob."""
    noise = np.random.default_rng(1).normal(level, 12, (256, 400))
    ground = cv2.GaussianBlur(noise.astype(np.float32), (0, 0), 3)
    ground[40:56, 200:216] = 230
    left = 100 + speed * index
    ground[150:170, left:left + 14] = 220
    offset = PAN * index
    view = ground[:, offset:offset + 256].clip(0, 255).astype(np.uint8)
    return Image.fromarray(view).convert("RGB")


def get_pan_flow(_, first: Image.Image, second: Image.Image) -> np.ndarray:
    """Stand in for RAFT, seeing camera motion but not the small mover."""
    field = np.zeros((first.height, first.width, 2), np.float32)
    field[..., 0] = PAN * SETTINGS.frame_gap
    return field


class AerialTester(unittest.TestCase):
    """Exercise the detector with fixed flow instead of model weights."""

    def setUp(self) -> None:
        """Replace both networks with deterministic stand-ins."""
        module = "tracking.data_io.aerial."
        self.enterContext(patch(module + "get_flow", get_pan_flow))
        self.enterContext(patch(module + "get_detection",
                                return_value=(None, None)))

    def detect(self, images: list[Image.Image]) -> list[dict]:
        """Run a new detector over a sequence."""
        detector = AerialDetector(SimpleNamespace(flow=None, detector=None),
                                  SETTINGS)
        return [detector.detect(image, index)[0]
                for index, image in enumerate(images)]

    def test_mover_is_separated_from_warm_background(self) -> None:
        """Box the moving blob although a static one is brighter."""
        record = self.detect([get_scene(i, 6) for i in range(7)])[-1]
        x, y, width, height = record["motion"]
        self.assertAlmostEqual(x + width / 2, 100 + 36 - 12 + 7, delta=4)
        self.assertAlmostEqual(y + height / 2, 160, delta=4)

    def test_pan_without_mover(self) -> None:
        """Camera motion alone must not produce a box."""
        records = self.detect([get_scene(i, 0) for i in range(7)])
        self.assertTrue(all(row["motion"] is None for row in records))
        self.assertEqual(records[-1]["status"], "no bright mover")

    def test_future_frames_do_not_change_results(self) -> None:
        """Give identical decisions for identical prefixes."""
        images = [get_scene(i, 6) for i in range(8)]
        short, full = self.detect(images[:5]), self.detect(images)
        for first, second in zip(short, full):
            self.assertEqual(first["motion"], second["motion"])
            self.assertEqual(first["status"], second["status"])

    def test_cut_discards_history(self) -> None:
        """Never compare frames from different shots."""
        images = [get_scene(i, 6) for i in range(5)]
        images += [get_scene(i, 6, level=150) for i in range(5, 9)]
        records = self.detect(images)
        self.assertEqual(records[5]["status"], "cut")
        self.assertEqual(records[6]["status"], "waiting for history")
        self.assertTrue(all(row["earlier_frame"] >= 5 for row in records[5:]))

    def test_fast_pan_is_not_a_cut(self) -> None:
        """Accept large differences that camera motion explains."""
        first, panned = (np.asarray(get_scene(i, 0).convert("L"))
                         for i in (0, 15))
        other = np.asarray(get_scene(0, 0, level=150).convert("L"))
        self.assertFalse(is_cut(first, panned, 15))
        self.assertTrue(is_cut(first, other, 15))

    def test_lone_mover_is_more_distinct(self) -> None:
        """Separate one person from texture changing in many places."""
        contrast = np.zeros((200, 200), np.float32)
        contrast[40:60, 40:60] = 80
        alone = get_mover(contrast, contrast, SETTINGS)
        contrast[150:170, 150:170] = 70
        several = get_mover(contrast, contrast, SETTINGS)
        self.assertGreater(alone[2], 10)
        self.assertLess(several[2], 1.2)

    def test_camera_motion_scale(self) -> None:
        """Convert half-resolution flow into source-pixel displacement."""
        field = np.full((64, 64, 2), (3, -1), np.float32)
        transform, inliers = get_camera_motion(field, 2, 2)
        point = cv2.perspectiveTransform(np.array([[[50.0, 50.0]]]), transform)
        np.testing.assert_allclose(point[0, 0], (56, 48), atol=1e-3)
        self.assertEqual(inliers, 1)

    def test_scores_count_misses_and_disagreement(self) -> None:
        """Keep missed frames in the denominator and prefer motion."""
        reference = (10, 10, 20, 20)
        scores = get_scores([(reference, reference), (None, reference),
                             ((200, 200, 9, 9), reference)])
        self.assertEqual(scores["labeled_frames"], 3)
        self.assertEqual((scores["predicted"], scores["on_target"]), (2, 1))
        self.assertEqual(get_combined((90, 90, 5, 5), reference),
                         (reference, "Motion only"))
        self.assertEqual(get_combined(reference, None)[0], reference)
