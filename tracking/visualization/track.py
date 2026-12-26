"""Draw tracking states so that they do not depend on color alone."""

from PIL import Image, ImageDraw

from ..review import Box
from .center import draw_center
from .reference import REFERENCE_COLOR, draw_box


DASH = 6


def draw_dashed(image: Image.Image, box: Box) -> None:
    """Outline an extrapolated position with dashes."""
    x, y, width, height = box
    right, bottom = x + width - 1, y + height - 1
    draw = ImageDraw.Draw(image)
    for left in range(x, right + 1, 2 * DASH):
        end = min(right, left + DASH - 1)
        for row in (y, bottom):
            draw.line((left, row, end, row), REFERENCE_COLOR, 2)
    for top in range(y, bottom + 1, 2 * DASH):
        end = min(bottom, top + DASH - 1)
        for column in (x, right):
            draw.line((column, top, column, end), REFERENCE_COLOR, 2)


def get_track_view(image: Image.Image, state: str, box: Box | None,
                   target: int | None) -> Image.Image:
    """Show the state in the corner and a box only when one exists."""
    result = image.copy()
    if state == "predicted" and box is not None:
        draw_dashed(result, box)
    elif box is not None:
        draw_box(result, box, str(target))
    if box is not None:
        draw_center(result, box)
    ImageDraw.Draw(result).text((8, 24), state.upper(), fill="white",
                                font_size=24, stroke_width=2,
                                stroke_fill="black")
    return result
