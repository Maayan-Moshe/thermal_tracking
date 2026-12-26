"""Render original synthetic clock fixtures without review overlays."""

from math import cos, pi, sin

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..clock import DIAMETER, Pose, get_mask
from ..review import Box
from .reference import draw_box


def get_overlay(
    image: Image.Image, box: Box | None, label: str
) -> Image.Image:
    """Show a red box or an explicit no-estimate message on a clean copy."""
    overlay = image.copy()
    if box is not None:
        draw_box(overlay, box, label)
    else:
        ImageDraw.Draw(overlay).text((5, 4), label, fill="white",
                                     stroke_width=1, stroke_fill="black")
    return overlay


def get_views(
    image: Image.Image, appearance: Image.Image, flow: Image.Image, info: dict
) -> dict[str, Image.Image]:
    """Render synchronized estimates separately from diagnostic views."""
    motion = info["motion_xywh"]
    reason = info["status"]
    if reason == "accepted":
        reason = "No distinct dial motion"
    return {
        "02_appearance": appearance,
        "03_motion": get_overlay(image, motion,
                                 "RAFT dial" if motion else reason),
        "04_hybrid": get_overlay(image, info["hybrid_xywh"],
                                 info["hybrid_source"]),
        "03_reference": get_overlay(image, info["reference_xywh"], "GT clock"),
        "03_flow": flow,
    }


def get_face() -> Image.Image:
    """Draw an analog clock with tick marks and three distinct hands."""
    image = Image.new("RGB", (DIAMETER, DIAMETER), "#202020")
    draw = ImageDraw.Draw(image)
    draw.ellipse((5, 5, DIAMETER - 6, DIAMETER - 6), fill="#f9f9f9")
    center = DIAMETER / 2
    font = ImageFont.load_default(size=10)

    def get_point(tick: int, radius: int) -> tuple[float, float]:
        """Convert a minute mark and radius to clock-face coordinates."""
        angle = tick * pi / 30
        return center + radius * sin(angle), center - radius * cos(angle)

    for tick in range(60):
        length = 4 if tick % 5 == 0 else 2
        draw.line((get_point(tick, 37), get_point(tick, 37 - length)), "black")
    for hour in range(1, 13):
        draw.text(get_point(hour * 5, 26), str(hour), fill="black",
                  font=font, anchor="mm")
    for tick, radius, width in [(51, 19, 4), (10, 29, 3), (31, 32, 1)]:
        hand = get_point(tick, 0), get_point(tick, radius)
        draw.line(hand, "black", width)
    draw.ellipse((41, 41, 47, 47), fill="black")
    return image


def get_wall(size: tuple[int, int], shot: int) -> Image.Image:
    """Generate a reproducible textured surface for each camera shot."""
    rng = np.random.default_rng(shot)
    width, height = size
    grain = rng.normal(0, 10, (height, width))
    texture = rng.integers(0, 90, (height // 8, width // 8), dtype=np.uint8)
    pattern = np.asarray(Image.fromarray(texture).resize(size))
    level = 90 if shot == 0 else 30
    return Image.fromarray((grain + pattern + level).clip(0, 255).astype("B"))


class ClockRenderer:
    """Render the fixture from known geometry independently of both models."""

    def __init__(self, size: tuple[int, int]) -> None:
        """Prepare the two backgrounds and the masked clock face."""
        self.walls = [get_wall(size, shot) for shot in (0, 1)]
        self.face = get_face()
        self.mask = Image.fromarray(get_mask())

    def get_image(self, pose: Pose) -> Image.Image:
        """Return an RGB image with optional severe exposure degradation."""
        pixels = np.roll(np.asarray(self.walls[pose.shot]), pose.pan, axis=1)
        image = Image.fromarray(pixels).convert("RGB")
        image.paste(self.face, (pose.x, pose.y), self.mask)
        if pose.degraded:
            image = image.point(lambda value: 210 + value * 0.15)
        return image
