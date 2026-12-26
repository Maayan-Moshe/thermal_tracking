"""Ground truth for a deterministic two-shot clock animation."""

from dataclasses import dataclass

import numpy as np

from .review import Box


FRAME_COUNT = 24
DIAMETER = 88
SIZES = {"landscape": (320, 192), "portrait": (192, 320)}


@dataclass(frozen=True)
class Pose:
    """Screen-space clock origin and background translation in pixels."""

    shot: int
    x: int
    y: int
    pan: int
    degraded: bool

    @property
    def box(self) -> Box:
        """Return the exact clock extent in source coordinates."""
        return self.x, self.y, DIAMETER, DIAMETER


def get_pose(index: int, size: tuple[int, int]) -> Pose:
    """Include a rest, pan, independent translation, cut and contrast loss."""
    shot, tick = divmod(index, FRAME_COUNT // 2)
    x, y = ((length - DIAMETER) // 2 for length in size)
    pan = max(0, tick - 3) * (1 if shot == 0 else -1)
    travel = 4 * max(0, min(tick - 3, 5)) - 10
    x += pan + (travel if shot == 0 else 0)
    y += travel if shot == 1 else 0
    return Pose(shot, x, y, pan, index == 18)


def get_mask() -> np.ndarray:
    """Return the shared circular silhouette used by rendering and scoring."""
    y, x = np.indices((DIAMETER, DIAMETER)) + 0.5
    radius = DIAMETER / 2
    return (x - radius) ** 2 + (y - radius) ** 2 <= radius ** 2


def get_foreground(pose: Pose, size: tuple[int, int]) -> np.ndarray:
    """Mark the clock pixels in the previous frame."""
    mask = np.zeros(size[::-1], dtype=bool)
    mask[pose.y:pose.y + DIAMETER, pose.x:pose.x + DIAMETER] = get_mask()
    return mask


def get_truth(
    before: Pose, after: Pose, size: tuple[int, int]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return forward displacement, valid correspondences and clock mask."""
    if before.shot != after.shot:
        raise ValueError("No correspondence across a cut")
    foreground = get_foreground(before, size)
    pan = after.pan - before.pan
    motion = np.zeros((*foreground.shape, 2), dtype=np.float32)
    motion[..., 0] = pan
    motion[foreground] = after.x - before.x, after.y - before.y
    # Exclude background that moves off-screen or behind the clock.
    columns = np.arange(size[0]) + pan
    hidden = np.roll(get_foreground(after, size), -pan, axis=1)
    valid = foreground | (~hidden & (columns >= 0) & (columns < size[0]))
    return motion, valid, foreground
