"""Check tracking through rest, concealment, distractors and cuts."""

import unittest
from fractions import Fraction
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

DEPENDENCIES = ("cv2", "onnxruntime", "torchvision", "torch")
if not all(find_spec(name) for name in DEPENDENCIES):
    raise unittest.SkipTest("Install requirements-benchmark.txt")

import av
import cv2
from PIL import Image

from tracking.acquisition import TargetFinder
from tracking.data_io.track import open_movie, verify_movie
from tracking.follower import PersonFollower
from tracking.motion import AerialSettings
from tracking.scaling import (
    adapt_aerial, adapt_follow, get_working_size, scale_box,
)
from tracking.track_state import FollowSettings
from tracking.visualization.track import get_track_view


AERIAL = AerialSettings(
    threads=1, person_score=0.25, working_short_side=256,
    reference_fps=10, flow_reduction=1, frame_gap=5,
    min_inlier_fraction=0.6, inlier_px=2, min_change=15, min_contrast=25,
    min_box_px=8, max_box_px=60, box_margin_px=0, cut_difference=20,
    flow_scale_px=10, moving_px=3,
)
SETTINGS = FollowSettings(
    template_weight=0.4, contrast_weight=0.4, change_weight=0.2,
    min_match=0.5, strong_match=0.65, search_px=16, search_growth_px=1.5,
    max_search_px=40, template_update=0.05, velocity_update=0.2,
    max_prediction_seconds=0.4, reacquire_seconds=3.0, confirm_hits=4,
    confirm_px=20, max_speed_px=3, contrast_ratio=3, switch_px=60,
    seed_hits=3, seed_window=4, seed_score=50,
    min_distinctness=1.8, strong_score=150,
)
FPS = 10
PAN = 2


def get_ground() -> np.ndarray:
    """Create fixed textured terrain."""
    noise = np.random.default_rng(3).normal(80, 40, (240, 420))
    return cv2.GaussianBlur(noise.astype(np.float32), (0, 0), 2)


def get_frame(index: int, person: int | None) -> np.ndarray:
    """Show the terrain under a panning camera, with an optional person."""
    ground = get_ground()
    if person is not None:
        ground[110:130, person:person + 14] = 220
    offset = PAN * index
    return ground[:, offset:offset + 300].clip(0, 255).astype(np.uint8)


def get_record(index: int, motion=None, shot: int = 0, start: int = 0
               ) -> dict:
    """Provide exact camera motion, as measured by the comparison stage."""
    earlier = max(start, index - AERIAL.frame_gap)
    transform = np.eye(3)
    transform[0, 2] = PAN * (index - earlier)
    return dict(frame=index, shot=shot, motion=motion, motion_score=100,
                motion_distinctness=5.0, earlier_frame=earlier,
                transform=transform.tolist(), inlier_fraction=1.0)


class FollowerTester(unittest.TestCase):
    """Follow a warm blob with known positions."""

    def run_track(self, people: list[int | None], movers=None) -> list[dict]:
        """Give motion evidence in the first frames, unless specified."""
        follower = PersonFollower(SETTINGS, AERIAL, FPS)
        first = {i: (people[i] - PAN * i, 110, 14, 20) for i in range(3)}
        movers = first | (movers or {})
        return [follower.update(get_frame(i, person),
                                get_record(i, movers.get(i)))
                for i, person in enumerate(people)]

    def assert_near(self, result: dict, person: int, index: int) -> None:
        """Compare a box with the person's position on screen."""
        self.assertEqual(result["state"], "observed")
        self.assertAlmostEqual(result["box"][0], person - PAN * index, delta=4)

    def test_walk_then_rest_under_moving_camera(self) -> None:
        """Keep the box on a person who stops, without motion evidence."""
        people = [100 + 2 * min(i, 10) for i in range(30)]
        results = self.run_track(people)
        for index in (5, 15, 29):
            self.assert_near(results[index], people[index], index)

    def test_full_concealment_has_no_lasting_box(self) -> None:
        """Predict for 0.4 s only, then report lost without a box."""
        states = self.run_track([100] * 6 + [None] * 12)
        self.assertEqual([row["state"] for row in states[6:10]],
                         ["predicted"] * 4)
        self.assertTrue(all(row["state"] == "lost" and row["box"] is None
                            for row in states[10:]))

    def test_recovery_needs_repeated_reachable_motion(self) -> None:
        """Ignore distant movers and resume after consistent nearby ones."""
        people = [100] * 6 + [None] * 8 + [110] * 6
        far = {i: (260, 20, 14, 20) for i in range(10, 20)}
        self.assertEqual(self.run_track(people, far)[-1]["state"], "lost")
        near = {i: (110 - PAN * i, 110, 14, 20) for i in range(14, 20)}
        results = self.run_track(people, near)
        self.assertEqual(results[16]["state"], "lost")
        self.assert_near(results[17], 110, 17)

    def test_later_frames_do_not_change_results(self) -> None:
        """Give identical results for a truncated sequence."""
        people = [100 + 2 * i for i in range(12)]
        full = self.run_track(people)
        self.assertEqual(self.run_track(people[:7]), full[:7])

    def test_starts_only_after_repeated_strong_motion(self) -> None:
        """Do not trust one sighting, weak motion or the image border."""
        results = self.run_track([100] * 5)
        self.assertEqual([row["state"] for row in results[:3]],
                         ["searching", "searching", "observed"])
        for box, score in [((100, 110, 14, 20), 10), ((0, 110, 14, 20), 100)]:
            finder = TargetFinder(SETTINGS)
            found = [finder.update(box, score, np.eye(3), (240, 300))
                     for _ in range(4)]
            self.assertEqual(found, [None] * 4)

    def test_cut_discards_target(self) -> None:
        """Search again after a cut and give the next target a new number."""
        follower = PersonFollower(SETTINGS, AERIAL, FPS)
        box = (100, 110, 14, 20)
        for index in range(3):
            follower.update(get_frame(0, 100), get_record(index, box))
        self.assertEqual(follower.target_id, 1)
        states = [follower.update(
            get_frame(0, 100), get_record(index, box, shot=1, start=3)
        )["state"] for index in range(3, 6)]
        self.assertEqual(states, ["searching", "searching", "observed"])
        self.assertEqual(follower.target_id, 2)

    def test_settings_adapt_to_other_movies(self) -> None:
        """Keep durations and coordinates consistent across formats."""
        self.assertEqual(adapt_aerial(AERIAL, 20).frame_gap, 10)
        slow = adapt_follow(SETTINGS, 5, 10)
        self.assertEqual((slow.search_px, slow.max_speed_px), (32, 6))
        self.assertEqual(get_working_size((1920, 1080), 720), (1280, 720))
        box = scale_box((300, 200, 40, 60), (1280, 720), (1920, 1080))
        self.assertEqual(box, (450, 300, 60, 90))

    def test_center_is_green(self) -> None:
        """Mark the box center on the exported frame."""
        view = get_track_view(Image.new("RGB", (200, 200)), "observed",
                              (90, 100, 41, 61), 1)
        self.assertEqual(view.getpixel((110, 130)), (0, 255, 0))
        self.assertEqual(view.getpixel((90, 130)), (255, 0, 0))

    def test_ambiguous_motion_does_not_start_a_target(self) -> None:
        """Ignore movers that do not stand out, such as branches."""
        follower = PersonFollower(SETTINGS, AERIAL, FPS)
        for index in range(6):
            record = get_record(index, (100, 110, 14, 20))
            record["motion_distinctness"] = 1.3
            result = follower.update(get_frame(0, 100), record)
        self.assertEqual(result["state"], "searching")

    def test_movie_with_audio_keeps_its_size(self) -> None:
        """Set the picture size before audio starts the output file."""
        folder = Path(self.enterContext(TemporaryDirectory()))
        source, target = folder / "in.mp4", folder / "out.mp4"
        image = Image.new("RGB", (96, 160), "gray")
        with av.open(str(source), "w") as output:
            sound = output.add_stream("aac", rate=8000)
            video = output.add_stream("libx264", rate=10)
            video.width, video.height, video.pix_fmt = 96, 160, "yuv420p"
            samples = av.AudioFrame.from_ndarray(
                np.zeros((1, 8000), np.float32), "fltp", "mono")
            samples.sample_rate, samples.time_base = 8000, Fraction(1, 8000)
            samples.pts = 0
            output.mux(sound.encode(samples))
            output.mux(sound.encode())
            for _ in range(5):
                output.mux(video.encode(av.VideoFrame.from_image(image)))
            output.mux(video.encode())
        with open_movie(source, target, image.size) as (frames, write):
            for frame in frames:
                write(image, frame)
        verify_movie(target, [dict(frame=i, time_ms=100 * i)
                              for i in range(5)], image.size)
