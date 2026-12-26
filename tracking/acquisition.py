"""Start a track automatically from motion that persists over past frames."""

from collections import deque

import numpy as np

from .review import Box
from .track_state import FollowSettings, Point, get_center, move


def is_inside(box: Box, shape: tuple[int, int]) -> bool:
    """Reject boxes cut by the border, where new ground also looks new."""
    x, y, width, height = box
    return (x > 0 and y > 0 and x + width < shape[1]
            and y + height < shape[0])


class TargetFinder:
    """Confirm a mover that keeps reappearing at a consistent place."""

    def __init__(self, settings: FollowSettings) -> None:
        """Remember one optional sighting per frame of the seed window."""
        self.settings = settings
        self.sightings: deque[tuple[Point, float] | None] = deque(
            maxlen=settings.seed_window)

    def clear(self) -> None:
        """Forget all sightings, for example after a cut."""
        self.sightings.clear()

    def update(self, mover: Box | None, score: float, step: np.ndarray,
               shape: tuple[int, int]) -> Box | None:
        """Add this frame's mover and return it once it is confirmed.

        Earlier sightings are carried along with the camera, so a person is
        compared with where he was on the ground.
        """
        carried = [None if item is None else (move(item[0], step), item[1])
                   for item in self.sightings]
        self.sightings.clear()
        self.sightings.extend(carried)
        if mover is None or not is_inside(mover, shape):
            self.sightings.append(None)
            return None
        self.sightings.append((get_center(mover), score))
        return mover if self.is_confirmed() else None

    def is_confirmed(self) -> bool:
        """Follow the path backwards and check its length and strength."""
        place, scores = self.sightings[-1][0], []
        gap = 1
        for item in reversed(self.sightings):
            near = item is not None and np.linalg.norm(
                item[0] - place) <= self.settings.confirm_px * gap
            gap = 1 if near else gap + 1
            if near:
                place = item[0]
                scores.append(item[1])
        return (len(scores) >= self.settings.seed_hits
                and float(np.mean(scores)) >= self.settings.seed_score)
