"""Adapt settings and coordinates to each movie's size and frame rate.

All pixel settings refer to a working image with a fixed short side, and all
per-frame settings refer to a reference frame rate.
"""

from dataclasses import replace

import numpy as np
from PIL import Image

from .motion import AerialSettings
from .review import Box, Observation
from .track_state import FollowSettings


GRID = 16


def get_working_size(size: tuple[int, int], short_side: int
                     ) -> tuple[int, int]:
    """Return a size with the given short side that also suits RAFT."""
    factor = short_side / min(size)
    width, height = (max(GRID, round(length * factor / GRID) * GRID)
                     for length in size)
    return width, height


def get_working_image(image: Image.Image, short_side: int) -> Image.Image:
    """Resize only when the movie differs from the working size."""
    size = get_working_size(image.size, short_side)
    if size == image.size:
        return image
    return image.resize(size, Image.Resampling.BICUBIC, reducing_gap=3)


def scale_box(box: Box | None, source: tuple[int, int],
              target: tuple[int, int]) -> Box | None:
    """Convert a box between two sizes of the same image."""
    if box is None:
        return None
    factors = np.array(target) / source
    start = np.rint(np.array(box[:2]) * factors).astype(int)
    size = np.maximum(1, np.rint(np.array(box[2:]) * factors)).astype(int)
    start = np.clip(start, 0, np.array(target) - 1)
    size = np.minimum(size, target - start)
    return int(start[0]), int(start[1]), int(size[0]), int(size[1])


def scale_labels(labels: list[Observation], source: tuple[int, int],
                 target: tuple[int, int]) -> list[Observation]:
    """Convert reference boxes without changing any other label data."""
    return [replace(label, box=scale_box(label.box, source, target))
            for label in labels]


def adapt_aerial(settings: AerialSettings, fps: float) -> AerialSettings:
    """Keep the comparison interval constant in seconds."""
    gap = max(1, round(settings.frame_gap * fps / settings.reference_fps))
    return replace(settings, frame_gap=gap)


def adapt_follow(settings: FollowSettings, fps: float, reference: float
                 ) -> FollowSettings:
    """Allow longer steps at low frame rates and more frames at high ones."""
    longer, more = max(1.0, reference / fps), fps / reference
    hits = max(3, round(settings.seed_hits * more))
    return replace(
        settings,
        search_px=round(settings.search_px * longer),
        max_search_px=round(settings.max_search_px * longer),
        confirm_px=round(settings.confirm_px * longer),
        max_speed_px=settings.max_speed_px / more,
        search_growth_px=settings.search_growth_px / more,
        confirm_hits=max(2, round(settings.confirm_hits * more)),
        seed_hits=hits,
        seed_window=max(hits, round(settings.seed_window * more)),
    )
