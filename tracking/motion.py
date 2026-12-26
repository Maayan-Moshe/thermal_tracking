"""Find small bright movers after removing camera motion.

Flow runs from the current frame back to an earlier one, so every measurement
is anchored in the current image and no future frame is used.
"""

from dataclasses import dataclass

import cv2
import numpy as np

from .review import Box


FLOW_STEP = 8
WARP = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP


@dataclass(frozen=True)
class AerialSettings:
    """Parameters for small, bright people seen from a high camera."""

    threads: int
    person_score: float
    working_short_side: int
    reference_fps: float
    flow_reduction: int
    frame_gap: int
    min_inlier_fraction: float
    inlier_px: float
    min_change: float
    min_contrast: float
    min_box_px: int
    max_box_px: int
    box_margin_px: int
    cut_difference: float
    flow_scale_px: float
    moving_px: float

    def __post_init__(self) -> None:
        """Reject values that would silently disable a processing step."""
        if min(self.threads, self.frame_gap, self.min_box_px) < 1:
            raise ValueError("threads, frame_gap and min_box_px must be >= 1")
        if self.flow_reduction not in (1, 2):
            raise ValueError("flow_reduction must be 1 or 2")
        if self.working_short_side < 256 or self.reference_fps <= 0:
            raise ValueError("Invalid working_short_side or reference_fps")
        if self.max_box_px <= self.min_box_px:
            raise ValueError("max_box_px must exceed min_box_px")


@dataclass
class View:
    """One past or current frame and its alignment to an earlier frame."""

    index: int
    pixels: np.ndarray
    earlier: int
    transform: np.ndarray
    inliers: float


def get_points(shape: tuple[int, int]) -> np.ndarray:
    """Return x,y coordinates for every flow pixel."""
    y, x = np.indices(shape, dtype=np.float32)
    return np.stack([x, y], axis=-1)


def get_camera_motion(
    field: np.ndarray, scale: float, tolerance: float
) -> tuple[np.ndarray, float]:
    """Fit a source-pixel homography and return its inlier fraction."""
    start = get_points(field.shape[:2])[::FLOW_STEP, ::FLOW_STEP]
    end = start + field[::FLOW_STEP, ::FLOW_STEP]
    first, second = (((points.reshape(-1, 2) + 0.5) * scale - 0.5)
                     for points in (start, end))
    transform, inliers = cv2.findHomography(first, second, cv2.RANSAC,
                                            tolerance)
    if transform is None:
        return np.eye(3), 0.0
    return transform, float(inliers.mean())


def get_residual(
    field: np.ndarray, transform: np.ndarray, scale: float
) -> np.ndarray:
    """Return forward motion in source pixels with camera motion removed."""
    points = (get_points(field.shape[:2]) + 0.5) * scale - 0.5
    camera = cv2.perspectiveTransform(points.reshape(1, -1, 2), transform)
    return camera.reshape(points.shape) - points - field * scale


def get_contrast(pixels: np.ndarray, max_size: int) -> np.ndarray:
    """Keep bright regions smaller than max_size, relative to surroundings."""
    side = max_size // 2 | 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (side, side))
    return cv2.morphologyEx(pixels, cv2.MORPH_TOPHAT, kernel)


def get_change(
    current: np.ndarray, past: np.ndarray, transform: np.ndarray
) -> np.ndarray:
    """Return brightness that is new after aligning the past frame.

    The local maximum tolerates small alignment errors around bright edges.
    """
    size = current.shape[1], current.shape[0]
    aligned = cv2.warpPerspective(past, transform, size, flags=WARP)
    seen = cv2.warpPerspective(np.ones(past.shape, np.uint8), transform, size,
                               flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
    seen = cv2.erode(seen, np.ones((15, 15), np.uint8),
                     borderType=cv2.BORDER_CONSTANT, borderValue=1)
    change = current - cv2.dilate(aligned, np.ones((7, 7), np.uint8))
    return np.maximum(change, 0) * seen


def get_region(mask: np.ndarray, x: int, y: int) -> np.ndarray:
    """Return the connected part of a mask that contains one pixel."""
    _, regions = cv2.connectedComponents(mask.astype(np.uint8))
    return regions == regions[y, x]


def get_mover(
    change: np.ndarray, contrast: np.ndarray, settings: AerialSettings
) -> tuple[Box | None, float, float]:
    """Center a box on the bright region with the strongest evidence.

    Also return its score and how clearly it exceeds all other changes. The
    region must stay near changed pixels, so that a warm object touching
    the person does not pull the center away.
    """
    valid = ((change >= settings.min_change)
             & (contrast >= settings.min_contrast))
    evidence = np.sqrt(change * contrast) * valid
    _, score, _, (x, y) = cv2.minMaxLoc(evidence)
    if score <= 0:
        return None, 0.0, 0.0
    side = settings.max_box_px // 4 | 1
    changed = (evidence >= 0.3 * score).astype(np.uint8)
    near = cv2.dilate(changed, np.ones((side, side), np.uint8)) > 0
    bright = get_region(contrast >= contrast[y, x] / 2, x, y)
    box = get_centered_box(contrast * (bright & near), settings)
    radius = round(settings.max_box_px * 0.6)
    return box, float(score), get_distinctness(evidence, x, y, radius)


def get_centered_box(weights: np.ndarray, settings: AerialSettings
                     ) -> Box | None:
    """Return a box around the weighted center, or None for a wrong size."""
    rows, columns = np.nonzero(weights)
    mass = weights[rows, columns]
    center = np.array([columns @ mass, rows @ mass]) / mass.sum()
    size = np.array([np.ptp(columns), np.ptp(rows)]) + 1
    if not settings.min_box_px <= size.max() <= settings.max_box_px:
        return None
    size = size + 2 * settings.box_margin_px
    start = np.rint(center - (size - 1) / 2).astype(int)
    end = np.minimum(start + size, weights.shape[::-1])
    start = np.maximum(start, 0)
    left, top, right, bottom = map(int, (*start, *end))
    return left, top, right - left, bottom - top


def get_shift(first: Box, second: Box, transform: np.ndarray) -> float:
    """Return how far a box center moved over the ground, in pixels."""
    centers = [np.array([x + w / 2, y + h / 2]) for x, y, w, h in
               (first, second)]
    aligned = cv2.perspectiveTransform(centers[0].reshape(1, 1, 2), transform)
    return float(np.linalg.norm(aligned.ravel() - centers[1]))


def get_step(previous: np.ndarray, current: np.ndarray) -> np.ndarray:
    """Return camera motion from the previous frame to the current one."""
    start = cv2.goodFeaturesToTrack(previous, 500, 0.01, 15)
    if start is None:
        return np.eye(3)
    end, found, _ = cv2.calcOpticalFlowPyrLK(previous, current, start, None,
                                             winSize=(31, 31), maxLevel=4)
    found = found.ravel() == 1
    if found.sum() < 8:
        return np.eye(3)
    transform, _ = cv2.findHomography(start[found], end[found], cv2.RANSAC, 2)
    return np.eye(3) if transform is None else transform


def is_cut(previous: np.ndarray, current: np.ndarray, limit: float) -> bool:
    """Detect frames that still differ after removing camera motion.

    A fast pan changes many pixels but can be aligned; a cut cannot.
    """
    size = current.shape[1], current.shape[0]
    transform = get_step(previous, current)
    first, second = (cv2.GaussianBlur(image, (0, 0), 3).astype(np.float32)
                     for image in (previous, current))
    seen = cv2.warpPerspective(np.ones_like(first), transform, size) > 0.99
    if seen.mean() < 0.1:
        return True
    aligned = cv2.warpPerspective(first, transform, size)
    return float(np.abs(aligned - second)[seen].mean()) > limit


def get_distinctness(evidence: np.ndarray, x: int, y: int, radius: int
                     ) -> float:
    """Compare the strongest evidence with the strongest elsewhere.

    Branches and alignment errors change in many places at once, while a
    person is usually the only strong change.
    """
    others = evidence.copy()
    cv2.circle(others, (x, y), radius, 0, -1)
    return float(evidence[y, x] / max(1.0, float(others.max())))
