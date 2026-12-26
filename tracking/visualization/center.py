"""Mark predicted box centers in green."""

from PIL import Image, ImageDraw

from ..review import Box


CENTER_COLOR = (0, 255, 0)
RADIUS = 4


def get_center_pixel(box: Box) -> tuple[int, int]:
    """Return the pixel at the middle of a box."""
    x, y, width, height = box
    return x + (width - 1) // 2, y + (height - 1) // 2


def draw_center(image: Image.Image, box: Box) -> None:
    """Draw a green dot with a dark rim that stays visible on any ground."""
    x, y = get_center_pixel(box)
    edges = x - RADIUS, y - RADIUS, x + RADIUS, y + RADIUS
    ImageDraw.Draw(image).ellipse(edges, fill=CENTER_COLOR, outline="black")
