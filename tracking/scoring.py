"""Score per-frame boxes against manual references, never the reverse."""

import numpy as np

from .geometry import get_iou
from .review import Box, Observation


METHODS = ("appearance", "motion", "hybrid")


def get_center_error(box: Box, reference: Box) -> float:
    """Return the distance between two box centers in pixels."""
    x, y, w, h = box
    a, b, u, v = reference
    return float(np.hypot(x + w / 2 - a - u / 2, y + h / 2 - b - v / 2))


def is_on_target(box: Box, reference: Box) -> bool:
    """Check whether the predicted center lies inside the reference."""
    x, y = box[0] + box[2] / 2, box[1] + box[3] / 2
    a, b, u, v = reference
    return a <= x <= a + u and b <= y <= b + v


def get_scores(pairs: list[tuple[Box | None, Box]]) -> dict:
    """Summarize predictions on boxed frames, counting misses as failures."""
    found = [(box, reference) for box, reference in pairs if box is not None]
    errors = [get_center_error(*pair) for pair in found]
    return {
        "labeled_frames": len(pairs),
        "predicted": len(found),
        "on_target": sum(is_on_target(*pair) for pair in found),
        "iou_at_least_0.5": sum(get_iou(*pair) >= 0.5 for pair in found),
        "center_within_10_px": sum(error <= 10 for error in errors),
        "center_within_20_px": sum(error <= 20 for error in errors),
        "median_center_error_px": float(np.median(errors)) if errors else None,
    }


def get_evaluation(
    records: list[dict], labels: list[Observation], methods: tuple[str, ...]
) -> dict:
    """Break each method down by the subject's own measured movement."""
    boxed = [(row, label.box) for row, label in zip(records, labels)
             if label.box is not None]
    groups = {"all": boxed}
    for state in ("moving", "stationary", "unknown"):
        groups[state] = [pair for pair in boxed
                         if pair[0]["reference_motion"] == state]
    return {
        method: {name: get_scores([(row[method], box) for row, box in group])
                 for name, group in groups.items()}
        for method in methods
    }
