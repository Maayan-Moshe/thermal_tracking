"""Settings, state and small geometry helpers for following a person."""

from dataclasses import dataclass, field

import cv2
import numpy as np

from .review import Box


type Point = np.ndarray


@dataclass(frozen=True)
class FollowSettings:
    """Weights and limits for matching one person between frames."""

    template_weight: float
    contrast_weight: float
    change_weight: float
    min_match: float
    strong_match: float
    search_px: int
    search_growth_px: float
    max_search_px: int
    template_update: float
    velocity_update: float
    max_prediction_seconds: float
    reacquire_seconds: float
    confirm_hits: int
    confirm_px: int
    max_speed_px: float
    contrast_ratio: float
    switch_px: int
    seed_hits: int
    seed_window: int
    seed_score: float
    min_distinctness: float
    strong_score: float

    def __post_init__(self) -> None:
        """Require ordered thresholds and usable search distances."""
        if not 0 < self.min_match <= self.strong_match:
            raise ValueError("Require 0 < min_match <= strong_match")
        if not 0 < self.search_px <= self.max_search_px:
            raise ValueError("Require 0 < search_px <= max_search_px")
        if self.confirm_hits < 1:
            raise ValueError("confirm_hits must be at least 1")
        if not 1 <= self.seed_hits <= self.seed_window:
            raise ValueError("Require 1 <= seed_hits <= seed_window")


@dataclass
class Track:
    """What is known about the person within one shot."""

    size: tuple[int, int]
    template: np.ndarray
    contrast: float
    last_seen: int
    center: Point
    state: str = "observed"
    velocity: Point = field(default_factory=lambda: np.zeros(2))
    sighting: Point | None = None
    hits: int = 0


def get_center(box: Box) -> Point:
    """Return a box center in continuous pixel coordinates."""
    x, y, width, height = box
    return np.array([x + (width - 1) / 2, y + (height - 1) / 2])


def get_box_at(center: Point, size: tuple[int, int], shape: tuple[int, int]
               ) -> Box | None:
    """Place a box and clip it, or return None when it left the image."""
    left, top = (np.rint(center - (np.array(size) - 1) / 2)).astype(int)
    right = min(shape[1], int(left) + size[0])
    bottom = min(shape[0], int(top) + size[1])
    left, top = max(0, int(left)), max(0, int(top))
    if right - left < 3 or bottom - top < 3:
        return None
    return left, top, right - left, bottom - top


def move(point: Point, transform: np.ndarray) -> Point:
    """Apply a homography to one point."""
    return cv2.perspectiveTransform(point.reshape(1, 1, 2), transform).ravel()


def get_patch(pixels: np.ndarray, center: Point, size: tuple[int, int]
              ) -> np.ndarray:
    """Cut a patch, repeating edge pixels outside the image."""
    return cv2.getRectSubPix(pixels, size, tuple(map(float, center)))
