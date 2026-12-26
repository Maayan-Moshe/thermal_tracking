"""Render the predictions of every compared method on source frames."""

import cv2
import numpy as np
from PIL import Image

from ..scaling import get_working_size, scale_box
from ..scoring import METHODS
from .center import draw_center
from .clock import get_overlay
from .flow import get_diagnostic


def get_views(
    image: Image.Image, record: dict, residual: np.ndarray | None,
    scale: float, short_side: int,
) -> dict[str, Image.Image]:
    """Render predictions only; reference boxes are never drawn here."""
    status = record["status"]
    working = get_working_size(image.size, short_side)
    boxes = {method: scale_box(record[method], working, image.size)
             for method in METHODS}
    if residual is not None:
        residual = cv2.resize(residual, image.size)
    if status in ("cut", "waiting for history", "rejected: irregular flow"):
        residual = None
    score = record["appearance_score"]
    person = "No person" if score is None else f"YOLOX-S {score:.2f}"
    views = {
        "02_appearance": get_overlay(image, boxes["appearance"], person),
        "03_flow": get_diagnostic(image, residual, status, scale),
        "03_motion": get_overlay(image, boxes["motion"],
                                 "MOTION" if boxes["motion"] else status),
        "04_hybrid": get_overlay(image, boxes["hybrid"],
                                 record["hybrid_source"]),
    }
    for stage, box in zip(("02_appearance", "03_motion", "04_hybrid"),
                          boxes.values()):
        if box is not None:
            draw_center(views[stage], box)
    return views
