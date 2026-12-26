"""Find and follow one person through movement, rest and partial concealment.

The follower sees only the current frame and earlier frames. It never reads
later frames or manual labels.
"""

import cv2
import numpy as np

from .acquisition import TargetFinder
from .motion import AerialSettings, get_change, get_contrast, get_step
from .review import Box
from .track_state import (
    FollowSettings, Point, Track, get_box_at, get_center, get_patch, move,
)


class PersonFollower:
    """Update a single track once per frame, in order."""

    def __init__(self, settings: FollowSettings, aerial: AerialSettings,
                 fps: float) -> None:
        """Convert time limits to frames for this movie."""
        self.settings, self.aerial = settings, aerial
        self.max_prediction = round(settings.max_prediction_seconds * fps)
        self.max_lost = round(settings.reacquire_seconds * fps)
        self.pixels: dict[int, np.ndarray] = {}
        self.records: dict[int, dict] = {}
        self.track: Track | None = None
        self.gray: np.ndarray | None = None
        self.finder = TargetFinder(settings)
        self.target_id = 0

    def update(self, gray: np.ndarray, record: dict) -> dict:
        """Return the state, box and match score for the current frame."""
        index = record["frame"]
        pixels = cv2.GaussianBlur(gray, (0, 0), 2).astype(np.float32)
        if self.records and record["shot"] != self.records[index - 1]["shot"]:
            self.reset()
        step = np.eye(3) if self.gray is None else get_step(self.gray, gray)
        self.gray = gray
        self.pixels[index], self.records[index] = pixels, record
        self.pixels.pop(index - 2 * self.aerial.frame_gap - 1, None)
        clear = record["motion"] if self.is_clear(record) else None
        found = self.finder.update(clear, record["motion_score"], step,
                                   gray.shape)
        track = self.track
        if track is None or index - track.last_seen > self.max_lost:
            return self.search(pixels, index, found)
        if track.sighting is not None:
            track.sighting = move(track.sighting, step)
        return self.follow(pixels, record, move(track.center, step))

    def is_clear(self, record: dict) -> bool:
        """Accept a mover that stands out, or one of several strong ones."""
        return (record["motion_distinctness"] >= self.settings.min_distinctness
                or record["motion_score"] >= self.settings.strong_score)

    def reset(self) -> None:
        """Drop everything learned before a cut."""
        self.pixels.clear()
        self.records.clear()
        self.finder.clear()
        self.track, self.gray = None, None

    def search(self, pixels: np.ndarray, index: int, found: Box | None
               ) -> dict:
        """Start a new target once motion evidence has been confirmed."""
        self.track = None
        if found is None:
            return dict(state="searching", box=None, score=None)
        center, size = get_center(found), (found[2], found[3])
        self.track = Track(size, get_patch(pixels, center, size),
                           self.get_peak(pixels, center, size), index, center)
        self.target_id += 1
        return dict(state="observed", box=found, score=None)

    def get_local_contrast(
        self, pixels: np.ndarray, center: Point, size: tuple[int, int]
    ) -> np.ndarray:
        """Measure contrast in one region, with enough surroundings."""
        margin = self.aerial.max_box_px
        wide = size[0] + 2 * margin, size[1] + 2 * margin
        area = get_contrast(get_patch(pixels, center, wide), margin)
        return area[margin:-margin, margin:-margin]

    def get_peak(self, pixels: np.ndarray, center: Point,
                 size: tuple[int, int]) -> float:
        """Return the strongest local contrast inside a box."""
        return max(1.0, float(
            self.get_local_contrast(pixels, center, size).max()))

    def is_aligned(self, record: dict) -> bool:
        """Check whether camera motion was measured reliably."""
        return record["inlier_fraction"] >= self.aerial.min_inlier_fraction

    def get_change_map(self, record: dict) -> np.ndarray:
        """Return new brightness relative to the oldest aligned frame."""
        index, earlier = record["frame"], record["earlier_frame"]
        current = self.pixels[index]
        if not self.is_aligned(record) or earlier == index:
            return np.zeros_like(current)
        transform, past = np.array(record["transform"]), earlier
        older = self.records[earlier]
        if self.is_aligned(older):
            transform = np.array(older["transform"]) @ transform
            past = older["earlier_frame"]
        return get_change(current, self.pixels[past], transform)

    def get_match(self, pixels: np.ndarray, change: np.ndarray, center: Point,
                  radius: int) -> tuple[Point, float]:
        """Return the best position near a prediction and its score."""
        track, settings = self.track, self.settings
        width, height = track.size
        side = 2 * radius + 1
        area = get_patch(pixels, center, (side + width - 1, side + height - 1))
        alike = cv2.matchTemplate(area, track.template, cv2.TM_CCOEFF_NORMED)
        bright, new = (
            np.minimum(cv2.blur(source, (5, 5)) / track.contrast, 1)
            for source in (
                self.get_local_contrast(pixels, center, (side, side)),
                get_patch(change, center, (side, side)))
        )
        y, x = np.indices((side, side)) - radius
        nearby = np.exp(-(x ** 2 + y ** 2) / (2 * (radius / 1.5) ** 2))
        score = nearby * (settings.template_weight * alike
                          + settings.contrast_weight * bright
                          + settings.change_weight * new)
        _, best, _, (column, row) = cv2.minMaxLoc(score)
        return center + (column - radius, row - radius), float(best)

    def follow(self, pixels: np.ndarray, record: dict, ground: Point
               ) -> dict:
        """Observe, predict briefly, or report the person as lost."""
        track, index = self.track, record["frame"]
        predicted = ground + track.velocity
        mover = self.get_mover(pixels, record, predicted)
        if mover is not None and self.is_same_place(mover, predicted):
            return self.observe_mover(pixels, index, mover, ground)
        confirmed = self.is_confirmed(
            mover if self.is_clear(record) else None)
        if track.state == "lost":
            if confirmed:
                return self.observe_mover(pixels, index, mover, None)
            track.center = ground
            return dict(state="lost", box=None, score=None)
        missed = index - track.last_seen - 1
        radius = round(min(self.settings.max_search_px,
                           self.settings.search_px
                           + missed * self.settings.search_growth_px))
        center, score = self.get_match(
            pixels, self.get_change_map(record), predicted, radius)
        if confirmed and score < self.settings.strong_match:
            return self.observe_mover(pixels, index, mover, None)
        visible = get_box_at(center, track.size, pixels.shape)
        if score >= self.settings.min_match and visible is not None:
            self.observe(pixels, index, center, ground, score)
            return dict(state="observed", box=visible, score=score)
        return self.miss(index, predicted, pixels.shape)

    def get_mover(self, pixels: np.ndarray, record: dict, expected: Point
                  ) -> Box | None:
        """Return this frame's mover if it could be the same person."""
        track, settings = self.track, self.settings
        box, missed = record["motion"], record["frame"] - track.last_seen
        if box is None or missed > self.max_lost:
            return None
        center = get_center(box)
        reach = settings.switch_px + missed * settings.max_speed_px
        if np.linalg.norm(center - expected) > reach:
            return None
        ratio = self.get_peak(pixels, center, box[2:]) / track.contrast
        limit = settings.contrast_ratio
        return box if 1 / limit <= ratio <= limit else None

    def is_same_place(self, mover: Box, predicted: Point) -> bool:
        """Accept a mover at once only close to a track that is not lost."""
        distance = np.linalg.norm(get_center(mover) - predicted)
        return (self.track.state != "lost"
                and distance <= self.settings.search_px)

    def is_confirmed(self, mover: Box | None) -> bool:
        """Count consecutive sightings that stay together on the ground."""
        track = self.track
        if mover is None:
            track.sighting, track.hits = None, 0
            return False
        center = get_center(mover)
        near = (track.sighting is not None and np.linalg.norm(
            center - track.sighting) <= self.settings.confirm_px)
        track.hits = track.hits + 1 if near else 1
        track.sighting = center
        return track.hits >= self.settings.confirm_hits

    def observe_mover(self, pixels: np.ndarray, index: int, mover: Box,
                      ground: Point | None) -> dict:
        """Take position and size from motion evidence."""
        track, center = self.track, get_center(mover)
        track.size = mover[2], mover[3]
        track.template = get_patch(pixels, center, track.size)
        if ground is None:
            track.velocity, ground = np.zeros(2), center
        self.observe(pixels, index, center, ground, 1.0)
        track.sighting, track.hits = None, 0
        return dict(state="observed", box=mover, score=None)

    def observe(self, pixels: np.ndarray, index: int, center: Point,
                ground: Point, score: float) -> None:
        """Update position and speed; learn appearance only when certain."""
        track, settings = self.track, self.settings
        if track.last_seen == index - 1:
            rate = settings.velocity_update
            track.velocity = (1 - rate) * track.velocity + rate * (
                center - ground)
        track.center, track.last_seen = center, index
        track.state = "observed"
        if score >= settings.strong_match:
            rate = settings.template_update
            patch = get_patch(pixels, center, track.size)
            track.template = (1 - rate) * track.template + rate * patch
            peak = self.get_peak(pixels, center, track.size)
            track.contrast = (1 - rate) * track.contrast + rate * peak

    def miss(self, index: int, predicted: Point, shape: tuple[int, int]
             ) -> dict:
        """Extrapolate for a short time, then stop drawing a box."""
        track = self.track
        track.center = predicted
        box = get_box_at(predicted, track.size, shape)
        if index - track.last_seen <= self.max_prediction and box is not None:
            track.state = "predicted"
            return dict(state="predicted", box=box, score=None)
        track.state, track.velocity = "lost", np.zeros(2)
        return dict(state="lost", box=None, score=None)
