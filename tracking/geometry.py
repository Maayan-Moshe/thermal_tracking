"""Shared box geometry without any model dependency."""

from .review import Box


def get_iou(box: Box | None, reference: Box) -> float:
    """Measure intersection over union, counting misses as zero overlap."""
    if box is None:
        return 0.0
    x, y, w, h = box
    a, b, u, v = reference
    width = max(0, min(x + w, a + u) - max(x, a))
    height = max(0, min(y + h, b + v) - max(y, b))
    overlap = width * height
    return overlap / (w * h + u * v - overlap)
